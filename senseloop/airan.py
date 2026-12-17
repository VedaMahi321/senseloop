"""AI-RAN control from sensing: two closed loops driven by ISAC tracks.

1. Sensing-aided beam management. The gNB serves a moving connected car with a
   32-beam codebook. Baseline: an exhaustive sweep every 20 ms. Sensing-aided:
   predict the car's azimuth from its track and probe only 3 beams around it.
   Reported: beam-training overhead and SNR loss against the genie-best beam.
   Assumption: the network knows which sensed track is its own UE (for example
   from the UE's position report); this pairing is not solved here.

2. Predictive blockage handling. A static UE's line-of-sight link is crossed by
   a tracked object. Baseline: react after the SNR drop is detected. Predictive:
   switch to the second transmission point when the predicted track enters the
   link's first Fresnel zone within the look-ahead horizon.
"""
from __future__ import annotations

import numpy as np

from .scene import Scene, C


def ula_gain_db(n_ant, steer_deg, true_deg):
    k = np.arange(n_ant)
    a = np.exp(1j * np.pi * k * np.sin(np.radians(true_deg)))
    w = np.exp(1j * np.pi * k * np.sin(np.radians(steer_deg))) / np.sqrt(n_ant)
    return 20 * np.log10(np.abs(w.conj() @ a) / np.sqrt(n_ant) + 1e-9) + 10 * np.log10(n_ant)


def codebook(n=32, span=120.0):
    return np.linspace(-span / 2, span / 2, n)


def beam_management(scene: Scene, ue_truth, track_states, dt, n_ant=32, step_ms=5.0,
                    sweeps_ms=(20.0, 160.0), probe_ms=20.0, n_probe=3):
    """Beam choice for a moving UE, scored every `step_ms` against the genie-best beam.

    track_states: list of (t, x) with x = [px, py, vx, vy] from the sensing tracker.
    Between sensing frames the track is extrapolated at constant velocity.
    Baselines: exhaustive sweep of the whole codebook every `sweeps_ms`, beam held
    in between. Sensing-aided: every `probe_ms`, probe the `n_probe` beams nearest
    the predicted azimuth and keep the best.
    """
    cb = codebook(n_ant)
    gnb = scene.gnb[:2]
    gains_of = lambda a: np.array([ula_gain_db(n_ant, b, a) for b in cb])
    az = lambda xy: float(np.degrees(np.arctan2(xy[0] - gnb[0], xy[1] - gnb[1])))
    ts = np.array([t for t, _ in track_states]); xs = np.array([x for _, x in track_states])
    t_grid = np.arange(ts[0], ts[-1] + dt, step_ms / 1000)
    out = {}
    base_beam = {sw: None for sw in sweeps_ms}; base_last = {sw: -1e9 for sw in sweeps_ms}
    base_loss = {sw: [] for sw in sweeps_ms}; base_probes = {sw: 0 for sw in sweeps_ms}
    s_beam, s_last, s_loss, s_probes = None, -1e9, [], 0
    for t in t_grid:
        k = max(int(np.searchsorted(ts, t, side="right")) - 1, 0)
        xe = xs[k][:2] + xs[k][2:4] * (t - ts[k])
        g = gains_of(az(ue_truth.pos(t)[:2])); best = g.max()
        for sw in sweeps_ms:
            if t - base_last[sw] >= sw / 1000 - 1e-9:
                base_beam[sw] = int(np.argmax(g)); base_last[sw] = t; base_probes[sw] += len(cb)
            base_loss[sw].append(best - g[base_beam[sw]])
        if t - s_last >= probe_ms / 1000 - 1e-9:
            cand = np.argsort(np.abs(cb - az(xe)))[:n_probe]
            s_beam = int(cand[np.argmax(g[cand])]); s_last = t; s_probes += n_probe
        s_loss.append(best - g[s_beam])
    dur = t_grid[-1] - t_grid[0] + step_ms / 1000
    for sw in sweeps_ms:
        out[f"sweep_{int(sw)}ms"] = {"probes_per_s": base_probes[sw] / dur,
                                    "snr_loss_db_mean": float(np.mean(base_loss[sw])),
                                    "snr_loss_db_p95": float(np.percentile(base_loss[sw], 95))}
    out["sensing_aided"] = {"probes_per_s": s_probes / dur, "snr_loss_db_mean": float(np.mean(s_loss)),
                            "snr_loss_db_p95": float(np.percentile(s_loss, 95))}
    return out


def _fresnel_hit(p, a, b, wavelength, extra=0.5):
    ab = b - a
    s = np.clip(np.dot(p - a, ab) / np.dot(ab, ab), 0, 1)
    q = a + s * ab
    d1, d2 = np.linalg.norm(q - a), np.linalg.norm(b - q)
    r1 = np.sqrt(wavelength * d1 * d2 / max(d1 + d2, 1e-9))
    return np.linalg.norm(p - q) < r1 + extra


def blockage(scene: Scene, trp_pos, ue_pos, blocker_truth, est_states, dt, horizon_s=0.3,
             detect_delay_s=0.04, recover_s=0.02, block_loss_db=20.0, body_m=0.8, step_ms=5.0,
             predict_every_s=None):
    """Outage time of a static street-level link: reactive vs. track-predicted switching.

    Simulated on a `step_ms` grid. The blocker is a point at its true centre plus
    `body_m` of body extent, tested against the first Fresnel zone in 3-D.
    Reactive: the link is down from the start of each blockage until detection
    plus recovery (`detect_delay_s + recover_s`), then served by the second TRP.
    Predictive: at each sensing frame the tracker's constant-velocity forecast
    over `horizon_s` is tested; a predicted crossing switches to the second TRP
    in advance and holds the switch while blocked. The reactive detector keeps
    running underneath, so a blockage the forecast misses costs at most
    `detect_delay_s + recover_s` per run (predictive is never worse than reactive). Switching back happens only
    when the original link is measured clear, not on the forecast.
    """
    lam = scene.radio.wavelength
    a, b = np.asarray(trp_pos, float), np.asarray(ue_pos, float)
    ts = np.array([t for t, _ in est_states]); xs = np.array([x for _, x in est_states])
    h = step_ms / 1000
    t_grid = np.arange(ts[0], ts[-1] + dt, h)
    blocked = np.array([_fresnel_hit(blocker_truth.pos(t), a, b, lam, body_m) for t in t_grid])
    starts = np.flatnonzero(np.diff(np.r_[0, blocked.astype(int)]) == 1)
    out_react = 0.0
    for s0 in starts:
        e = s0
        while e < len(blocked) and blocked[e]:
            e += 1
        out_react += min((e - s0) * h, detect_delay_s + recover_s)
    z = blocker_truth.p0[2]
    switched_until = -1.0
    out_pred = 0.0
    uncovered = 0.0
    early_s = 0.0
    k_last = -1
    for i, t in enumerate(t_grid):
        k = max(int(np.searchsorted(ts, t, side="right")) - 1, 0)
        if k != k_last:                       # a new sensing frame: re-forecast
            k_last = k
            pos = np.r_[xs[k][:2], z]; vel = np.r_[xs[k][2:4], 0.0]
            hits = [tau for tau in np.arange(0, horizon_s + h, h)
                    if _fresnel_hit(pos + vel * (t - ts[k] + tau), a, b, lam, body_m)]
            if hits:
                switched_until = max(switched_until, t + hits[-1] + dt)
        if blocked[i] and switched_until >= t - h:
            switched_until = t + h            # switched: return only once the link is measured clear
        if switched_until >= t and not blocked[i]:
            early_s += h                      # on the second TRP although the link was clear
        if not blocked[i]:
            uncovered = 0.0                   # a new blockage run starts with nothing detected
        elif t > switched_until:
            # Not foreseen: the reactive detector is still running underneath the
            # predictor, so an unforeseen blockage costs at most detect + recover.
            if uncovered < detect_delay_s + recover_s - 1e-12:
                out_pred += h
                uncovered += h
    return {"blocked_time_s": float(blocked.sum() * h),
            "blockage_events": int(len(starts)),
            "reactive_outage_s": float(out_react),
            "predictive_outage_s": float(out_pred),
            "predictive_time_on_second_trp_while_clear_s": float(early_s),
            "loss_if_unhandled_db": block_loss_db}
