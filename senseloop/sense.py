"""DU-level sensing: SRS channel estimates -> range-Doppler -> detections -> positions.

The range-Doppler map, clutter suppression, CA-CFAR and the bistatic
least-squares position fit come from the NVIDIA Aerial ISAC SDK sensing library
(Apache-2.0). This module adds clock stitching for unsynchronised UEs, the
mapping from map bins to excess path and path rate, and multi-link association.
"""
from __future__ import annotations

import itertools
import os
import sys
from dataclasses import dataclass
import numpy as np

from .scene import Scene, C

_SDK = os.environ.get("AERIAL_ISAC_SRC")
if _SDK and _SDK not in sys.path:
    sys.path.insert(0, _SDK)
from aerial_isac.sensing import rangedoppler as nv_rd          # noqa: E402
from aerial_isac.sensing import peak as nv_peak                # noqa: E402
from aerial_isac.sensing import localization as nv_loc         # noqa: E402


@dataclass
class Detection:
    ue: int
    excess_m: float        # bistatic path minus baseline
    rate_mps: float        # d(path)/dt
    snr_db: float


def stitch_clock(H: np.ndarray, n_delay: int = 1024) -> np.ndarray:
    """Clock correction for (A,T,K) or (T,K). One UE clock, so the correction is
    estimated on the antenna sum and applied to every antenna."""
    if H.ndim == 3:
        corr = _stitch_factor(H.sum(0), n_delay)
        return H * corr[None]
    return H * _stitch_factor(H, n_delay)


def _stitch_factor(H: np.ndarray, n_delay: int = 1024) -> np.ndarray:
    """Remove per-occasion timing offset and common phase using the direct path.

    The direct path dominates every row. Its tone-to-tone phase step gives the
    timing offset; after removing it, the phase of the zero-excess tap of the
    delay profile (the direct path alone, not the row sum) gives the common
    phase. Taking the phase from the tap rather than the whole row keeps the
    target echoes out of the estimate, which otherwise creates mirror-Doppler
    ghosts.
    """
    # Timing: the maximum-likelihood delay of the dominant (direct) path, i.e.
    # the peak of |sum_k H[k] exp(j 2 pi d k / N)| found on a coarse grid and
    # refined by golden-section search. Target echoes sit at other delays, so
    # they barely move this peak (tone-to-tone phase steps, by contrast, are
    # modulated by every echo).
    k = np.arange(H.shape[1]) - H.shape[1] // 2
    # centred tone order, zero-padded at the end: exact magnitude at every delay
    mag = np.abs(np.fft.ifft(H, n=n_delay, axis=1))
    cand = np.r_[np.arange(n_delay - 8, n_delay), np.arange(0, 8)]
    i0 = cand[np.argmax(mag[:, cand], axis=1)]
    i0 = np.where(i0 > n_delay // 2, i0 - n_delay, i0).astype(float)

    def power(rows, d):
        return np.abs((H[rows] * np.exp(2j * np.pi * np.outer(d / n_delay, k))).sum(1))

    rows = np.arange(H.shape[0])
    a, b = i0 - 1.0, i0 + 1.0
    g = (np.sqrt(5) - 1) / 2
    for _ in range(40):
        c, d = b - g * (b - a), a + g * (b - a)
        better = power(rows, c) > power(rows, d)
        b = np.where(better, d, b)
        a = np.where(better, a, c)
    delay_bins = 0.5 * (a + b)
    corr = np.exp(2j * np.pi * np.outer(delay_bins / n_delay, k))
    tap0 = (H * corr).sum(1)              # zero-delay tap = direct path
    return corr * np.exp(-1j * np.angle(tap0))[:, None]


def rd_map(scene: Scene, H: np.ndarray, n_delay=1024, n_doppler=128, clutter="svd", n_clutter=1):
    """Static clutter (direct path + every fixed scatterer) is constant in slow time,
    so it is a rank-1 component; removing more than one singular component also
    removes the strongest moving target."""
    Ha = H if H.ndim == 3 else H[None]
    rd = None
    for Hx in Ha:                                   # non-coherent sum over gNB antennas
        # Hann taper across tones: delay sidelobes of strong echoes from -13 dB to -31 dB.
        Hx = Hx * np.hanning(Hx.shape[1])[None, :]
        # The SDK expects tones in FFT order (DC first); ours are centred.
        m = nv_rd.compute_rd(np.fft.ifftshift(Hx, axes=1), n_delay, n_doppler, clutter, n_clutter,
                             slow_time_window="hann").astype(np.float64) ** 2
        rd = m if rd is None else rd + m
    rd = np.sqrt(rd / len(Ha))
    r = scene.radio
    excess_axis = np.arange(n_delay) * C / (n_delay * r.tone_spacing)
    fd = (np.arange(n_doppler) - n_doppler // 2) / (n_doppler * r.srs_period_s)
    rate_axis = -fd * r.wavelength
    return rd, excess_axis, rate_axis


def detect(scene: Scene, rd, excess_axis, rate_axis, ue: int, pfa=1e-5,
           max_excess_m=120.0, min_rate=0.3):
    power = rd.astype(np.float64) ** 2
    keep = excess_axis <= max_excess_m
    power = power[:, keep]
    guard, train = (2, 3), (4, 6)
    factor = nv_peak.ca_cfar_threshold_factor(guard, train, pfa)
    hit, noise = nv_peak.ca_cfar(power, guard, train, wrap=(True, False), threshold_factor=factor)
    hit &= nv_peak.local_maximum_mask(power, wrap=(True, False))
    out = []
    for d, rbin in zip(*np.nonzero(hit)):
        rate = rate_axis[d]
        if abs(rate) < min_rate:          # zero-Doppler residue after clutter removal
            continue
        snr = 10 * np.log10(power[d, rbin] / max(noise[d, rbin], 1e-30))
        out.append(Detection(ue, float(excess_axis[rbin]), float(rate), float(snr)))
    out.sort(key=lambda x: -x.snr_db)
    return out


@dataclass
class Fix:
    pos: np.ndarray
    rmse: float
    links: tuple
    rates: np.ndarray


def localise(scene: Scene, dets_per_link: list[list[Detection]], max_per_link=4,
             rmse_gate=1.5, z_bounds=(0.0, 30.0)):
    """Try combinations of one detection per link; keep fits with small residual.

    Greedy: best-residual fix first, its detections removed, repeat.
    """
    base = np.linalg.norm(scene.ues - scene.gnb, axis=1)
    pools = [d[:max_per_link] for d in dets_per_link]
    used = [set() for _ in pools]
    fixes = []
    while True:
        best = None
        cands = [[(i, det) for i, det in enumerate(p) if i not in used[l]] for l, p in enumerate(pools)]
        if sum(1 for c in cands if c) < 3:
            break
        for combo in itertools.product(*[c if c else [None] for c in cands]):
            links = [l for l, c in enumerate(combo) if c is not None]
            if len(links) < 3:
                continue
            ranges = np.array([combo[l][1].excess_m + base[l] for l in links])
            tx = scene.ues[links]
            x0 = np.array([0.0, 25.0, 2.0])
            try:
                fit = nv_loc.solve_target_position(tx, scene.gnb, ranges, x0=x0,
                                                   range_mode="bistatic", z_bounds=z_bounds)
            except Exception:
                continue
            rmse = float(fit.rmse)
            if np.isfinite(rmse) and (best is None or rmse < best[0]):
                best = (rmse, fit, combo, links)
        if best is None or best[0] > rmse_gate:
            break
        rmse, fit, combo, links = best
        for l in links:
            used[l].add(combo[l][0])
        rates = np.array([combo[l][1].rate_mps for l in links])
        fixes.append(Fix(np.asarray(fit.position, float), rmse, tuple(links), rates))
    return fixes


def velocity_from_rates(scene: Scene, pos, links, rates):
    """Least-squares velocity from per-link path rates: rate_l = (u_tx + u_rx) . v."""
    rows = []
    for l in links:
        u1 = (pos - scene.ues[l]) / np.linalg.norm(pos - scene.ues[l])
        u2 = (pos - scene.gnb) / np.linalg.norm(pos - scene.gnb)
        rows.append(u1 + u2)
    A = np.array(rows)
    v, *_ = np.linalg.lstsq(A[:, :2], rates, rcond=None)     # horizontal velocity
    return np.array([v[0], v[1], 0.0])


@dataclass
class BPGrid:
    x: np.ndarray
    y: np.ndarray
    z: np.ndarray

    @property
    def points(self):
        Z, Y, X = np.meshgrid(self.z, self.y, self.x, indexing="ij")
        return np.stack([X, Y, Z], -1)                      # (nz, ny, nx, 3)


def default_grid(spacing=0.5):
    return BPGrid(np.arange(-25, 25 + 1e-9, spacing), np.arange(4, 46 + 1e-9, spacing),
                  np.arange(0.5, 16.01, 1.5))


def moving_profile_db(rd, excess_axis, rate_axis, min_rate=0.4, empty_from_m=200.0, q=99.0, clip_db=60.0):
    """Per-range-bin SNR of the strongest moving cell, and the path rate there.

    The noise level is the q-th percentile of the same statistic over range bins
    beyond `empty_from_m`, where no scene object can be, so pure noise maps to
    about 0 dB and only true excess is kept (a CFAR-style floor).
    """
    mov = np.abs(rate_axis) >= min_rate
    sub = rd[mov].astype(float) ** 2
    j = np.argmax(sub, axis=0)
    peak = sub[j, np.arange(sub.shape[1])]
    empty = excess_axis >= empty_from_m
    floor = np.percentile(peak[empty], q) + 1e-30
    prof = 10 * np.log10(peak / floor)
    return np.clip(prof, 0, clip_db), rate_axis[mov][j]


def localise_bp(scene: Scene, maps, grid: BPGrid | None = None, thresh_db=20.0, max_targets=6,
                excl_m=3.0, drop_worst=1, rate_resid_max=0.7, cancel_m=4.0):
    """Back-projection with successive cancellation.

    Each link contributes its moving-target SNR at the voxel's predicted excess
    path; the weakest `drop_worst` links are dropped per voxel, so a target one
    link misses can still be found. The strongest voxel is tested for
    kinematic consistency (one velocity must explain every link's path rate).
    An accepted target is then cancelled: each link's profile is zeroed within
    `cancel_m` of that target's excess path, which removes the ghost shells a
    strong echo forms, before searching again.
    Returns list of (position, fused_db, rates, links, velocity, residual).
    """
    grid = grid or default_grid()
    P = grid.points
    profs, rates_l, exs, idxs = [], [], [], []
    for l, (rd, ex, ra) in enumerate(maps):
        prof, rates = moving_profile_db(rd, ex, ra)
        base = np.linalg.norm(scene.gnb - scene.ues[l])
        excess = (np.linalg.norm(P - scene.ues[l], axis=-1) + np.linalg.norm(scene.gnb - P, axis=-1) - base)
        idx = np.clip(np.interp(excess, ex[:prof.size], np.arange(prof.size)), 0, prof.size - 1)
        profs.append(prof.copy()); rates_l.append(rates); exs.append(ex[:prof.size]); idxs.append(idx)

    def volume():
        parts, rparts = [], []
        for prof, rates, idx in zip(profs, rates_l, idxs):
            lo = np.floor(idx).astype(int); hi = np.minimum(lo + 1, prof.size - 1); w = idx - lo
            parts.append((1 - w) * prof[lo] + w * prof[hi])
            rparts.append(rates[np.rint(idx).astype(int)])
        V = np.stack(parts)
        return V, np.stack(rparts), np.sort(V, axis=0)[drop_worst:].sum(0)

    V, R, fused0 = volume()
    F = fused0.copy()
    out, blocked = [], np.zeros(F.shape, bool)
    for _ in range(4 * max_targets):
        if len(out) >= max_targets:
            break
        Fm = np.where(blocked, -np.inf, F)
        k = np.unravel_index(np.argmax(Fm), Fm.shape)
        if Fm[k] < thresh_db:
            break
        pos = P[k]
        near = np.linalg.norm(P[..., :2] - pos[:2], axis=-1) < excl_m
        keep = np.argsort(V[(slice(None),) + k])[drop_worst:]
        keep = keep[V[(slice(None),) + k][keep] > 0]
        if len(keep) < 3:
            blocked |= near
            continue
        rates = R[(slice(None),) + k][keep]
        links = tuple(int(i) for i in keep)
        v, resid = velocity_fit(scene, pos, links, rates)
        if resid > rate_resid_max:
            blocked |= near
            continue
        out.append((pos.copy(), float(Fm[k]), rates, links, v, resid))
        for l in range(len(profs)):          # cancel this target on every link
            base = np.linalg.norm(scene.gnb - scene.ues[l])
            e = np.linalg.norm(pos - scene.ues[l]) + np.linalg.norm(scene.gnb - pos) - base
            profs[l][np.abs(exs[l] - e) < cancel_m] = 0.0
        V, R, F = volume()
        blocked |= near
    return out, fused0


def velocity_fit(scene: Scene, pos, links, rates):
    """3-D velocity from per-link path rates, and the RMS residual [m/s].

    rate_l = (u_l + g) . v with u_l, g unit vectors from the UE and the gNB to
    the target. With N links and 3 unknowns the residual is a consistency test:
    a ghost formed by unrelated echoes on different links rarely fits one v.
    Horizontal-only fit (2 unknowns) when only three links are available.
    """
    A = []
    for l in links:
        u1 = (pos - scene.ues[l]) / np.linalg.norm(pos - scene.ues[l])
        u2 = (pos - scene.gnb) / np.linalg.norm(pos - scene.gnb)
        A.append(u1 + u2)
    A = np.array(A)
    cols = 3 if len(links) >= 5 else 2
    v, *_ = np.linalg.lstsq(A[:, :cols], rates, rcond=None)
    r = rates - A[:, :cols] @ v
    dof = max(len(links) - cols, 1)
    v3 = np.zeros(3); v3[:cols] = v
    return v3, float(np.sqrt((r ** 2).sum() / dof))


def _link_db(rd, excess_axis, empty_from_m=200.0, q=99.0):
    """RD map in dB above the noise level of empty far ranges."""
    p = rd.astype(float) ** 2
    floor = np.percentile(p[:, excess_axis >= empty_from_m], q) + 1e-30
    return 10 * np.log10(p / floor + 1e-12)


def localise_rdv(scene: Scene, maps, grid: BPGrid | None = None, n_cand=20, min_rate=0.4,
                 vmax=10.0, dv=0.25, score_min=30.0, drop_worst=1, max_targets=6,
                 cancel_bins=(4, 6), refine_m=1.0):
    """Joint position-velocity back-projection (range AND Doppler).

    Stage 1: range-only back-projection gives candidate positions.
    Stage 2: for each candidate (and a small neighbourhood) every horizontal
    velocity on a grid predicts one (excess path, path rate) cell per link;
    the score is the summed per-link SNR at those cells, weakest link(s)
    dropped. A ghost made by unrelated echoes on different links has no
    single velocity that lines them up, so its score stays low.
    Stage 3: greedy acceptance with successive cancellation of the accepted
    target's cells on every link.
    Returns a list of dicts: pos, vel, score_db, links.
    """
    grid = grid or default_grid()
    L = len(maps)
    dbs = [_link_db(rd, ex) for rd, ex, ra in maps]
    exs = [ex for _, ex, _ in maps]
    ras = [ra for _, _, ra in maps]
    nr = dbs[0].shape[1]
    P = grid.points
    vox_ex = []
    for l in range(L):                      # voxel -> excess-bin index, per link (fixed geometry)
        base = np.linalg.norm(scene.gnb - scene.ues[l])
        e = np.linalg.norm(P - scene.ues[l], axis=-1) + np.linalg.norm(scene.gnb - P, axis=-1) - base
        vox_ex.append(np.clip(np.rint(np.interp(e, exs[l][:nr], np.arange(nr))), 0, nr - 1).astype(int))
    mov_rows = [np.abs(ra) >= min_rate for ra in ras]

    def candidates(cur):
        parts = [np.clip(cur[l][mov_rows[l]].max(0), 0, 60)[vox_ex[l]] for l in range(L)]
        F = np.sort(np.stack(parts), 0)[drop_worst:].sum(0)
        cs = []
        for _ in range(n_cand):
            k = np.unravel_index(np.argmax(F), F.shape)
            if not np.isfinite(F[k]) or F[k] <= 0:
                break
            cs.append(P[k].copy())
            F[np.linalg.norm(P[..., :2] - P[k][:2], axis=-1) < 1.5] = -np.inf
        return cs
    vx, vy = np.meshgrid(np.arange(-vmax, vmax + 1e-9, dv), np.arange(-vmax, vmax + 1e-9, dv))
    V = np.stack([vx.ravel(), vy.ravel(), np.zeros(vx.size)], 1)       # (Nv,3)
    moving = np.linalg.norm(V[:, :2], axis=1) >= min_rate / 2
    edge = np.abs(V[:, :2]).max(1) >= vmax - 1e-9
    offs = np.array([[dx, dy, dz] for dx in (-refine_m, 0, refine_m) for dy in (-refine_m, 0, refine_m)
                     for dz in (-1.5, 0, 1.5)])

    def geom(p):
        ex_i, g = [], []
        for l in range(L):
            base = np.linalg.norm(scene.gnb - scene.ues[l])
            e = np.linalg.norm(p - scene.ues[l]) + np.linalg.norm(scene.gnb - p) - base
            ex_i.append(int(round(np.interp(e, exs[l][:nr], np.arange(nr)))))
            g.append((p - scene.ues[l]) / np.linalg.norm(p - scene.ues[l])
                     + (p - scene.gnb) / np.linalg.norm(p - scene.gnb))
        return np.array(ex_i), np.array(g)

    def score(p, cur):
        ex_i, g = geom(p)
        rates = V @ g.T                                                 # (Nv,L)
        vals = np.empty_like(rates)
        for l in range(L):
            ra = ras[l]
            di = np.clip(np.rint(np.interp(rates[:, l], ra[::-1] if ra[0] > ra[-1] else ra,
                                           np.arange(ra.size)[::-1] if ra[0] > ra[-1] else np.arange(ra.size))),
                         0, ra.size - 1).astype(int)
            vals[:, l] = cur[l][di, min(max(ex_i[l], 0), nr - 1)]
        vals = np.clip(vals, 0, 60)
        s = np.sort(vals, 1)[:, drop_worst:].sum(1)
        s[~moving] = -np.inf
        s[edge] = -np.inf                  # a velocity pinned to the grid edge is not a fit
        j = int(np.argmax(s))
        keep = np.argsort(vals[j])[drop_worst:]
        return s[j], V[j], ex_i, rates[j], tuple(int(x) for x in keep)

    cur = [d.copy() for d in dbs]
    out = []
    for _ in range(max_targets):
        best = None
        for c in candidates(cur):
            if any(np.linalg.norm(c[:2] - o['pos'][:2]) < 3.0 for o in out):
                continue
            for o in offs:
                p = c + o
                if p[2] < 0.3 or min(np.linalg.norm(scene.ues - p, axis=1).min(),
                                     np.linalg.norm(scene.gnb - p)) < 0.5:
                    continue                # on top of a radio: geometry undefined
                sc_, v, ex_i, r, links = score(p, cur)
                if best is None or sc_ > best[0]:
                    best = (sc_, p, v, ex_i, r, links)
        if best is None or best[0] / max(L - drop_worst, 1) < score_min:   # mean dB per used link
            break
        sc_, p, v, ex_i, r, links = best
        out.append({"pos": p, "vel": v, "score_db": float(sc_) / max(L - drop_worst, 1), "links": links})
        for l in range(L):                                              # cancel on every link
            ra = ras[l]
            di = int(np.argmin(np.abs(ra - r[l])))
            cur[l][max(di - cancel_bins[1], 0):di + cancel_bins[1] + 1,
                   max(ex_i[l] - cancel_bins[0], 0):ex_i[l] + cancel_bins[0] + 1] = 0.0
    return out
