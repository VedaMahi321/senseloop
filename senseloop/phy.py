"""Synthetic SRS channel estimates and RU-level time samples.

DU level: comb-tone channel estimates H[t, k] for each UE->gNB link, one row per
SRS occasion, the same shape the dApp framework exposes (slots x tones).
RU level: per-OFDM-symbol samples at the strongest moving cell, fast enough to
see rotor micro-Doppler that the SRS rate aliases.

Path model per link and scatterer p:  a_p * exp(-j 2 pi (f_c + f_k) tau_p(t)),
tau_p = (|tx - s_p| + |s_p - rx|) / c, amplitude from the bistatic radar
equation a_p ~ sqrt(sigma_p) / (R_tx R_rx), normalised to the direct path.
"""
from __future__ import annotations

import numpy as np
from .scene import Scene, C


def _path(tx, s, rx):
    return np.linalg.norm(s - tx, axis=-1) + np.linalg.norm(rx - s, axis=-1)


def bistatic_truth(scene: Scene, ue_idx: int, target, t):
    """Excess path (bistatic sum minus baseline) and its rate, for scoring."""
    tx, rx = scene.ues[ue_idx], scene.gnb
    base = np.linalg.norm(rx - tx)
    p = target.pos(t)
    L = _path(tx, p, rx)
    u1 = (p - tx) / np.linalg.norm(p - tx, axis=-1)[..., None]
    u2 = (p - rx) / np.linalg.norm(p - rx, axis=-1)[..., None]
    rate = ((u1 + u2) * target.v).sum(-1)
    return L - base, rate


def _scatterers(scene: Scene, t: float, with_rotors: bool):
    """(positions, amplitudes-before-spreading, radial-extra) for movers + clutter."""
    pts, rcs = [], []
    for tg in scene.targets:
        p = tg.pos(t)
        pts.append(p); rcs.append(tg.rcs_m2)
        if with_rotors and tg.rotor_hz > 0:
            # two blade tips on one rotor, small RCS each
            ang = 2 * np.pi * tg.rotor_hz * t
            for a in (ang, ang + np.pi):
                pts.append(p + tg.blade_len_m * np.array([np.cos(a), np.sin(a), 0.0]))
                rcs.append(tg.rcs_m2 * 0.3)
    pts = np.vstack([np.array(pts), scene.clutter])
    rcs = np.concatenate([np.array(rcs), scene.clutter_rcs])
    return pts, rcs


def srs_csi(scene: Scene, ue_idx: int, t0: float, n_occ: int, rng, with_rotors=False):
    """H[a, t, k] for one link, complex64, shape (n_rx, n_occ, n_tones), centred tone order.

    The UE clock error is common to all gNB antennas."""
    r = scene.radio
    k = np.arange(r.n_tones) - r.n_tones // 2
    f = k * r.tone_spacing
    tx, rx = scene.ues[ue_idx], scene.gnb
    base = np.linalg.norm(rx - tx)
    lam = r.wavelength
    a_los = 1.0 / base
    times = t0 + np.arange(n_occ) * r.srs_period_s
    pts = np.stack([_scatterers(scene, t, with_rotors)[0] for t in times])   # (T,P,3)
    rcs = _scatterers(scene, times[0], with_rotors)[1]                       # (P,)
    Rt = np.linalg.norm(pts - tx, axis=2)
    Rr = np.linalg.norm(rx - pts, axis=2)
    # bistatic radar equation relative to the direct path: sqrt(sigma/4pi) * R_base / (R_tx R_rx)
    amp = a_los * np.sqrt(rcs / (4 * np.pi))[None, :] * base / (Rt * Rr)
    L = Rt + Rr
    excess = L - base                                   # timing referenced to the direct path
    coef = amp * np.exp(-2j * np.pi * excess / lam)     # direct-path carrier phase removed
    # gNB array: element a at x offset a*lambda/2; arrival direction from each source
    d_el = (np.arange(r.n_rx) - (r.n_rx - 1) / 2) * lam / 2
    u_s = (pts - rx) / Rr[..., None]                    # (T,P,3) unit vector gNB->scatterer
    u_los = (tx - rx) / base
    st_s = np.exp(2j * np.pi * np.einsum("a,tp->atp", d_el, u_s[..., 0]) / lam)       # (A,T,P)
    st_los = np.exp(2j * np.pi * d_el * u_los[0] / lam)                                 # (A,)
    D = np.exp(-2j * np.pi * excess[..., None] / C * f)                                 # (T,P,K)
    H = a_los * st_los[:, None, None] + np.einsum("atp,tp,tpk->atk", st_s, coef, D)     # (A,T,K)
    noise_std = a_los / np.sqrt(2) * 10 ** (-r.snr_los_db / 20)
    H += noise_std * (rng.standard_normal(H.shape) + 1j * rng.standard_normal(H.shape))
    if r.phase_jitter:
        # unsynchronised UE clock: random common phase and a small timing offset per occasion
        ph = rng.uniform(-np.pi, np.pi, n_occ)
        to = rng.normal(0, 2e-9, n_occ)
        H *= (np.exp(1j * ph)[:, None] * np.exp(-2j * np.pi * np.outer(to, f)))[None]
    return H.astype(np.complex64), times


def ru_samples(scene: Scene, ue_idx: int, t0: float, dur: float, excess_m: float, rng,
               rate_hz: float = 28_000.0, snr_db: float = 20.0):
    """Slow-time samples at one excess-path cell, at OFDM-symbol rate (RU level).

    Narrowband cell response: every scatterer (body, blade tips, clutter) whose
    excess path is within one resolution cell of `excess_m` contributes
    sqrt(sigma) exp(-j 2 pi L / lambda). Static clutter is removed by
    subtracting the mean (exact for a static scatterer).
    """
    r = scene.radio
    tx, rx = scene.ues[ue_idx], scene.gnb
    base = np.linalg.norm(rx - tx)
    lam = r.wavelength
    cell = C / r.bandwidth
    n = int(dur * rate_hz)
    t = t0 + np.arange(n) / rate_hz
    pts, amp = [], []
    for tg in scene.targets:
        p = tg.pos(t)                                            # (n,3)
        pts.append(p); amp.append(np.full(n, np.sqrt(tg.rcs_m2)))
        if tg.rotor_hz > 0:
            for ph in (0.0, np.pi):
                a = 2 * np.pi * tg.rotor_hz * t + ph
                tip = p + tg.blade_len_m * np.column_stack([np.cos(a), np.sin(a), np.zeros(n)])
                pts.append(tip); amp.append(np.full(n, np.sqrt(0.3 * tg.rcs_m2)))
    for c, s in zip(scene.clutter, scene.clutter_rcs):
        pts.append(np.broadcast_to(c, (n, 3))); amp.append(np.full(n, np.sqrt(s)))
    P = np.stack(pts)                                            # (S,n,3)
    A = np.stack(amp)
    L = np.linalg.norm(P - tx, axis=2) + np.linalg.norm(rx - P, axis=2)
    inside = np.abs(L - base - excess_m) < cell
    x = (A * inside * np.exp(-2j * np.pi * L / lam)).sum(0)
    x = x - x.mean()
    pw = np.mean(np.abs(x) ** 2) + 1e-12
    x += np.sqrt(pw * 10 ** (-snr_db / 10) / 2) * (rng.standard_normal(n) + 1j * rng.standard_normal(n))
    return x, t
