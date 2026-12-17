"""PyTorch (GPU) versions of the three heavy stages: SRS simulation, sensing
(clock stitching + range-Doppler) and the joint position-velocity search.

Same maths as phy.srs_csi, sense.stitch_clock / sense.rd_map and
sense.localise_rdv, batched over links (and over candidate positions in the
search) so one call does what the NumPy code does in Python loops. Random
numbers are still drawn from the NumPy generator in the same order, so a run is
reproducible across backends. tests/test_gpu.py checks agreement with the
NumPy path on the CPU.
"""
from __future__ import annotations

import numpy as np
import torch

from .scene import Scene, C
from . import phy

try:                                            # the SDK's own GPU clutter filter and window
    from aerial_isac.sensing.torch_ops import (svd_clutter_suppression_torch,
                                               apply_slow_time_window_torch)
except Exception:                               # pragma: no cover
    svd_clutter_suppression_torch = apply_slow_time_window_torch = None


def device(pref: str = "auto") -> torch.device:
    if pref == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(pref)


# ------------------------------------------------------------------ PHY
def srs_csi_links(scene: Scene, t0: float, n_occ: int, rng, dev, links=None):
    """phy.srs_csi for several links at once -> complex64 tensor (L, A, T, K)."""
    r = scene.radio
    links = range(len(scene.ues)) if links is None else links
    k = torch.arange(r.n_tones, device=dev, dtype=torch.float64) - r.n_tones // 2
    f = k * r.tone_spacing
    lam = r.wavelength
    times = t0 + np.arange(n_occ) * r.srs_period_s
    pts = torch.as_tensor(np.stack([phy._scatterers(scene, t, False)[0] for t in times]), device=dev)  # (T,P,3)
    rcs = torch.as_tensor(phy._scatterers(scene, times[0], False)[1], device=dev)
    d_el = torch.as_tensor((np.arange(r.n_rx) - (r.n_rx - 1) / 2) * lam / 2, device=dev)
    rx = torch.as_tensor(scene.gnb, device=dev)
    out = []
    for l in links:
        tx = torch.as_tensor(scene.ues[l], device=dev)
        base = torch.linalg.norm(rx - tx)
        a_los = 1.0 / base
        Rt = torch.linalg.norm(pts - tx, dim=2)
        Rr = torch.linalg.norm(rx - pts, dim=2)
        amp = a_los * torch.sqrt(rcs / (4 * np.pi))[None, :] * base / (Rt * Rr)
        excess = Rt + Rr - base
        coef = amp * torch.exp(-2j * np.pi * excess / lam)
        u_s = (pts - rx) / Rr[..., None]
        u_los = (tx - rx) / base
        st_s = torch.exp(2j * np.pi * torch.einsum("a,tp->atp", d_el, u_s[..., 0]) / lam)
        st_los = torch.exp(2j * np.pi * d_el * u_los[0] / lam)
        D = torch.exp(-2j * np.pi * excess[..., None] / C * f)
        H = a_los * st_los[:, None, None] + torch.einsum("atp,tp,tpk->atk", st_s, coef, D)
        # noise and clock jitter: same NumPy draws, same order as phy.srs_csi
        noise_std = float(a_los) / np.sqrt(2) * 10 ** (-r.snr_los_db / 20)
        shape = tuple(H.shape)
        nz = noise_std * (rng.standard_normal(shape) + 1j * rng.standard_normal(shape))
        H = H + torch.as_tensor(nz, device=dev)
        if r.phase_jitter:
            ph = rng.uniform(-np.pi, np.pi, n_occ)
            to = rng.normal(0, 2e-9, n_occ)
            jit = np.exp(1j * ph)[:, None] * np.exp(-2j * np.pi * np.outer(to, f.cpu().numpy()))
            H = H * torch.as_tensor(jit, device=dev)[None]
        out.append(H.to(torch.complex64))
    return torch.stack(out)


# ------------------------------------------------------------------ sensing
def stitch_clock(H: torch.Tensor, n_delay: int = 1024) -> torch.Tensor:
    """sense.stitch_clock for (L, A, T, K): one correction per link, from the antenna sum."""
    Hs = H.sum(1).to(torch.complex128)                       # (L,T,K)
    L, T, K = Hs.shape
    k = torch.arange(K, device=H.device, dtype=torch.float64) - K // 2
    mag = torch.fft.ifft(Hs, n=n_delay, dim=2).abs()
    cand = torch.as_tensor(np.r_[np.arange(n_delay - 8, n_delay), np.arange(0, 8)], device=H.device)
    i0 = cand[mag[:, :, cand].argmax(2)].to(torch.float64)
    i0 = torch.where(i0 > n_delay // 2, i0 - n_delay, i0)

    def power(d):                                            # d (L,T)
        return (Hs * torch.exp(2j * np.pi * (d / n_delay)[..., None] * k)).sum(2).abs()

    a, b = i0 - 1.0, i0 + 1.0
    g = (np.sqrt(5) - 1) / 2
    for _ in range(40):
        c, d = b - g * (b - a), a + g * (b - a)
        better = power(c) > power(d)
        b = torch.where(better, d, b)
        a = torch.where(better, a, c)
    corr = torch.exp(2j * np.pi * ((0.5 * (a + b)) / n_delay)[..., None] * k)
    tap0 = (Hs * corr).sum(2)
    fac = corr * torch.exp(-1j * torch.angle(tap0))[..., None]
    return H * fac[:, None].to(H.dtype)


def rd_maps(scene: Scene, H: torch.Tensor, n_delay=1024, n_doppler=128, n_clutter=1):
    """sense.rd_map for (L, A, T, K) -> magnitude tensor (L, n_doppler, n_delay)."""
    L, A, T, K = H.shape
    x = H.reshape(L * A, T, K) * torch.hann_window(K, periodic=False, dtype=torch.float32,
                                                   device=H.device)
    x = torch.fft.ifftshift(x, dim=2)
    x, _ = svd_clutter_suppression_torch(x, n_clutter)
    x = apply_slow_time_window_torch(x, "hann")
    x = torch.fft.fftshift(x, dim=2)
    x = torch.fft.ifft(x, n=n_delay, dim=2)
    x = torch.fft.fftshift(torch.fft.fft(x, n=n_doppler, dim=1), dim=1)
    m = x.abs().to(torch.float64) ** 2
    rd = torch.sqrt(m.reshape(L, A, n_doppler, n_delay).mean(1))
    r = scene.radio
    excess_axis = np.arange(n_delay) * C / (n_delay * r.tone_spacing)
    fd = (np.arange(n_doppler) - n_doppler // 2) / (n_doppler * r.srs_period_s)
    return rd, excess_axis, -fd * r.wavelength


# ------------------------------------------------------------------ position search
def localise_rdv(scene: Scene, rd: torch.Tensor, excess_axis, rate_axis, grid=None, n_cand=20,
                 min_rate=0.4, vmax=10.0, dv=0.25, score_min=30.0, drop_worst=1, max_targets=6,
                 cancel_bins=(4, 6), refine_m=1.0, empty_from_m=200.0, q=99.0):
    """sense.localise_rdv with every candidate position scored in one batched call."""
    from .sense import default_grid
    dev = rd.device
    grid = grid or default_grid()
    L, D, R = rd.shape
    p = rd ** 2
    empty = torch.as_tensor(excess_axis >= empty_from_m, device=dev)
    floor = torch.quantile(p[:, :, empty].reshape(L, -1), q / 100, dim=1) + 1e-30
    cur = 10 * torch.log10(p / floor[:, None, None] + 1e-12)                 # (L,D,R)
    ex0, dex = float(excess_axis[0]), float(excess_axis[1] - excess_axis[0])
    ra0, dra = float(rate_axis[0]), float(rate_axis[1] - rate_axis[0])
    gnb = torch.as_tensor(scene.gnb, device=dev)
    ues = torch.as_tensor(scene.ues, device=dev)
    base = torch.linalg.norm(gnb - ues, dim=1)                              # (L,)

    def ex_index(P):                                                        # (...,3) -> (...,L)
        e = (torch.linalg.norm(P[..., None, :] - ues, dim=-1)
             + torch.linalg.norm(gnb - P, dim=-1)[..., None] - base)
        return torch.clamp(torch.round((e - ex0) / dex), 0, R - 1).long()

    Pg = torch.as_tensor(grid.points.reshape(-1, 3), device=dev)
    vox = ex_index(Pg)                                                      # (N,L)
    mov_rows = torch.as_tensor(np.abs(rate_axis) >= min_rate, device=dev)
    vx, vy = np.meshgrid(np.arange(-vmax, vmax + 1e-9, dv), np.arange(-vmax, vmax + 1e-9, dv))
    Vn = np.stack([vx.ravel(), vy.ravel(), np.zeros(vx.size)], 1)
    V = torch.as_tensor(Vn, device=dev)
    bad_v = torch.as_tensor((np.linalg.norm(Vn[:, :2], axis=1) < min_rate / 2)
                            | (np.abs(Vn[:, :2]).max(1) >= vmax - 1e-9), device=dev)
    offs = torch.as_tensor([[dx, dy, dz] for dx in (-refine_m, 0, refine_m)
                            for dy in (-refine_m, 0, refine_m) for dz in (-1.5, 0, 1.5)], device=dev)
    lidx = torch.arange(L, device=dev)
    out = []
    for _ in range(max_targets):
        prof = cur[:, mov_rows].amax(1).clamp(0, 60)                        # (L,R)
        F = prof[lidx, vox].sort(1).values[:, drop_worst:].sum(1)           # (N,)
        cands = []
        for _c in range(n_cand):
            k = int(torch.argmax(F))
            if not torch.isfinite(F[k]) or F[k] <= 0:
                break
            cands.append(Pg[k].clone())
            F[torch.linalg.norm(Pg[:, :2] - Pg[k, :2], dim=1) < 1.5] = -torch.inf
        cands = [c for c in cands if not any(torch.linalg.norm(c[:2] - o["pos_t"][:2]) < 3.0 for o in out)]
        if not cands:
            break
        P = (torch.stack(cands)[:, None, :] + offs[None]).reshape(-1, 3)    # (M,3), loop order kept
        near = torch.minimum(torch.linalg.norm(P[:, None, :] - ues, dim=-1).amin(1),
                             torch.linalg.norm(gnb - P, dim=-1))
        P = P[(P[:, 2] >= 0.3) & (near >= 0.5)]
        if P.shape[0] == 0:
            break
        exi = ex_index(P)                                                   # (M,L)
        u1 = P[:, None, :] - ues
        u1 = u1 / torch.linalg.norm(u1, dim=-1, keepdim=True)
        u2 = (P - gnb) / torch.linalg.norm(P - gnb, dim=-1, keepdim=True)
        G = u1 + u2[:, None, :]                                              # (M,L,3)
        rates = torch.einsum("vc,mlc->mvl", V, G)                            # (M,Nv,L)
        di = torch.clamp(torch.round((rates - ra0) / dra), 0, D - 1).long()
        vals = cur[lidx[None, None, :], di, exi[:, None, :]].clamp(0, 60)    # (M,Nv,L)
        s = vals.sort(2).values[..., drop_worst:].sum(2)
        s[:, bad_v] = -torch.inf
        best = s.max()
        if not torch.isfinite(best) or float(best) / max(L - drop_worst, 1) < score_min:
            break
        m, j = [int(i) for i in (s == best).nonzero()[0]]                  # first in loop order
        keep = torch.argsort(vals[m, j], stable=True)[drop_worst:]
        r_mj = rates[m, j]
        out.append({"pos": P[m].cpu().numpy(), "vel": V[j].cpu().numpy(),
                    "score_db": float(best) / max(L - drop_worst, 1),
                    "links": tuple(int(x) for x in keep.cpu()), "pos_t": P[m]})
        dcan = torch.argmin((torch.as_tensor(rate_axis, device=dev)[None, :] - r_mj[:, None]).abs(), 1)
        for l in range(L):                                                   # cancel on every link
            d0, e0 = int(dcan[l]), int(exi[m, l])
            cur[l, max(d0 - cancel_bins[1], 0):d0 + cancel_bins[1] + 1,
                max(e0 - cancel_bins[0], 0):e0 + cancel_bins[0] + 1] = 0.0
    for o in out:
        o.pop("pos_t")
    return out
