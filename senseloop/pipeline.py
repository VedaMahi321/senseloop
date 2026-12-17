"""End-to-end run: RAN sensing -> tracking -> fusion -> AI-RAN -> core exposure.

Every stage is timed and scored against the scene's ground truth.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
import numpy as np

from .scene import Scene, parking_lot
from . import phy, sense, track, fusion, microdoppler, airan, core, metrics


@dataclass
class RunConfig:
    duration_s: float = 6.0
    window: int = 128               # SRS occasions per range-Doppler map
    stride: int = 64                # new occasions per frame
    seed: int = 0
    use_vehicle_radar: bool = True
    md_every_s: float = 0.5
    backend: str = "numpy"          # "numpy" or "torch" (GPU if available; see gpu.py)
    device: str = "auto"


@dataclass
class RunResult:
    config: RunConfig
    frames: list = field(default_factory=list)
    summary: dict = field(default_factory=dict)
    events: list = field(default_factory=list)
    rd_example: tuple | None = None
    md_examples: dict = field(default_factory=dict)
    track_log_net: list = field(default_factory=list)
    track_log_fused: list = field(default_factory=list)


def run(cfg: RunConfig = RunConfig(), scene: Scene | None = None) -> RunResult:
    sc = scene or parking_lot(cfg.seed)
    rng = np.random.default_rng(cfg.seed + 100)
    r = sc.radio
    dt = cfg.stride * r.srs_period_s
    n_links = len(sc.ues)
    buf = [None] * n_links
    trk_net = track.Tracker(dt, q=2.0, r=1.5)
    trk_fus = track.Tracker(dt, q=2.0, r=1.5)
    capif = core.CapifCore()
    expo = core.SensingExposure(capif)
    token = capif.onboard("af-site-safety", (core.SensingExposure.API,))
    expo.subscribe("af-site-safety", token, area=[(-8, 18), (8, 18), (8, 32), (-8, 32)])
    ego = next(t for t in sc.targets if t.kind == "car")
    res = RunResult(cfg)
    cam_log, net_log = [], []
    rotor_tracks: set[int] = set()
    last_md = -1e9
    timing = {"phy_sim": 0.0, "sensing": 0.0, "tracking": 0.0, "fusion": 0.0, "core": 0.0}
    n_frames = int(cfg.duration_s / dt)
    gpu_mod = dev = None
    _sync = lambda: None
    if cfg.backend == "torch":
        import torch
        from . import gpu as gpu_mod
        dev = gpu_mod.device(cfg.device)
        if dev.type == "cuda":
            _sync = torch.cuda.synchronize
    for f_i in range(n_frames):
        t_end = cfg.window * r.srs_period_s + f_i * dt
        t_mid = t_end - cfg.window * r.srs_period_s / 2
        # --- PHY: new SRS occasions per link (simulation, timed separately) ---
        t0 = time.perf_counter()
        if gpu_mod is not None:
            if buf[0] is None:
                buf[0] = gpu_mod.srs_csi_links(sc, 0.0, cfg.window, rng, dev)
            else:
                Hn = gpu_mod.srs_csi_links(sc, t_end - cfg.stride * r.srs_period_s, cfg.stride, rng, dev)
                buf[0] = torch.cat([buf[0][:, :, cfg.stride:], Hn], dim=2)
            _sync()
        else:
            for l in range(n_links):
                if buf[l] is None:
                    H, _ = phy.srs_csi(sc, l, 0.0, cfg.window, rng)
                else:
                    Hn, _ = phy.srs_csi(sc, l, t_end - cfg.stride * r.srs_period_s, cfg.stride, rng)
                    H = np.concatenate([buf[l][:, cfg.stride:], Hn], axis=1)
                buf[l] = H
        timing["phy_sim"] += time.perf_counter() - t0
        # --- DU sensing: stitch, range-Doppler, CFAR, multistatic fix ---
        t0 = time.perf_counter()
        if gpu_mod is not None:
            rd_t, ex_ax, ra_ax = gpu_mod.rd_maps(sc, gpu_mod.stitch_clock(buf[0]))
            if res.rd_example is None and f_i == 10:
                res.rd_example = (rd_t[0].cpu().numpy(), ex_ax, ra_ax)
            fixes = gpu_mod.localise_rdv(sc, rd_t, ex_ax, ra_ax)
            _sync()
        else:
            maps = []
            for l in range(n_links):
                Hs = sense.stitch_clock(buf[l])
                maps.append(sense.rd_map(sc, Hs))
                if res.rd_example is None and f_i == 10 and l == 0:
                    res.rd_example = maps[-1]
            fixes = sense.localise_rdv(sc, maps)
        zs = [fx["pos"] for fx in fixes]
        vs = [fx["vel"] for fx in fixes]
        timing["sensing"] += time.perf_counter() - t0
        # --- vehicle radar (cooperative), converted to the world frame ---
        veh_pts = []
        if cfg.use_vehicle_radar:
            ego_pos = ego.pos(t_mid) + np.r_[rng.normal(0, 1.0, 2), 0]          # GNSS-grade pose
            hd = np.degrees(np.arctan2(ego.v[0], ego.v[1]))
            veh_pts = [fusion.veh_to_world(ego_pos, hd, d) for d in fusion.vehicle_radar(sc, ego, t_mid, rng)]
        # --- tracking: network only, and network + vehicle radar ---
        t0 = time.perf_counter()
        conf_net = trk_net.step(t_mid, zs, vs)
        zf = zs + [np.r_[p, 0.0] for p in veh_pts]
        vf = vs + [np.zeros(3)] * len(veh_pts)
        conf_fus = trk_fus.step(t_mid, zf, vf)
        timing["tracking"] += time.perf_counter() - t0
        # --- camera labels + micro-Doppler (RU level) ---
        t0 = time.perf_counter()
        cams = fusion.camera_frame(sc, t_mid, rng)
        cam_log.append(cams)
        net_log.append((t_mid, [tr for tr in conf_fus]))
        fusion.label_tracks(fusion.associate_camera(sc, conf_fus, cams))
        if t_mid - last_md >= cfg.md_every_s:
            last_md = t_mid
            for tr in conf_fus:
                p3 = np.r_[tr.x[:2], 1.0]
                best_l, ex_best = 0, None
                for l in range(n_links):
                    L = np.linalg.norm(p3 - sc.ues[l]) + np.linalg.norm(sc.gnb - p3)
                    exm = L - np.linalg.norm(sc.gnb - sc.ues[l])
                    if exm > 4 and (ex_best is None or exm < ex_best):
                        best_l, ex_best = l, exm
                if ex_best is None:
                    continue
                x, _ = phy.ru_samples(sc, best_l, t_mid, 0.25, ex_best, rng)
                feat = microdoppler.features(x, 28_000.0, r.wavelength)
                if microdoppler.classify(feat) == "rotor":
                    rotor_tracks.add(tr.tid)
                if len(res.md_examples) < 3:
                    res.md_examples.setdefault(tr.tid, (x, feat))
        timing["fusion"] += time.perf_counter() - t0
        # --- core: exposure events ---
        t0 = time.perf_counter()
        expo.ingest(t_end, conf_fus, frozenset(rotor_tracks), t_sensed=t_mid)
        timing["core"] += time.perf_counter() - t0
        # --- scoring ---
        truth = np.array([tg.pos(t_mid)[:2] for tg in sc.targets])
        est_n = np.array([tr.x[:2] for tr in conf_net]) if conf_net else np.zeros((0, 2))
        est_f = np.array([tr.x[:2] for tr in conf_fus]) if conf_fus else np.zeros((0, 2))
        g_n, g_f = metrics.gospa(est_n, truth), metrics.gospa(est_f, truth)
        res.frames.append({"t": t_mid, "n_fixes": len(fixes), "n_tracks_net": len(conf_net),
                           "n_tracks_fused": len(conf_fus), "gospa_net": g_n[0], "gospa_fused": g_f[0],
                           "missed_net": g_n[2], "false_net": g_n[3], "missed_fused": g_f[2],
                           "false_fused": g_f[3],
                           "err_net": metrics.position_errors(est_n, truth),
                           "err_fused": metrics.position_errors(est_f, truth)})
        res.track_log_net.append((t_mid, [(tr.tid, tr.x.copy()) for tr in conf_net]))
        res.track_log_fused.append((t_mid, [(tr.tid, tr.x.copy(), tr.label) for tr in conf_fus]))
    # --- AI-RAN loops, using the fused car track ---
    car_states = []
    for t, trs in res.track_log_fused:
        if not trs:
            continue
        cp = ego.pos(t)[:2]
        d = [np.linalg.norm(x[:2] - cp) for _, x, _ in trs]
        j = int(np.argmin(d))
        if d[j] < 5:
            car_states.append((t, trs[j][1]))
    bm = airan.beam_management(sc, ego, car_states, dt) if len(car_states) > 2 else {}
    blk = airan.blockage(sc, (-20.0, 25.0, 2.5), (20.0, 25.0, 1.5), ego, car_states, dt) if car_states else {}
    # --- summary ---
    F = res.frames
    errs_n = [e for f in F for e in f["err_net"]]
    errs_f = [e for f in F for e in f["err_fused"]]
    warm = F[len(F) // 6:]
    res.summary = {
        "frames": len(F), "frame_period_s": dt,
        "gospa_net_mean": float(np.mean([f["gospa_net"] for f in warm])),
        "gospa_fused_mean": float(np.mean([f["gospa_fused"] for f in warm])),
        "pos_err_net_median_m": float(np.median(errs_n)) if errs_n else None,
        "pos_err_fused_median_m": float(np.median(errs_f)) if errs_f else None,
        "missed_per_frame_net": float(np.mean([f["missed_net"] for f in warm])),
        "missed_per_frame_fused": float(np.mean([f["missed_fused"] for f in warm])),
        "false_per_frame_net": float(np.mean([f["false_net"] for f in warm])),
        "false_per_frame_fused": float(np.mean([f["false_fused"] for f in warm])),
        "camera_null_test": fusion.null_test(sc, net_log, cam_log),
        "rotor_tracks": sorted(rotor_tracks),
        "beam_management": bm, "blockage": blk,
        "core_events": len(expo.outbox),
        "timing_ms_per_frame": {k: 1e3 * v / len(F) for k, v in timing.items()},
        "backend": cfg.backend if dev is None else f"{cfg.backend}:{dev}",
    }
    res.events = expo.outbox
    return res
