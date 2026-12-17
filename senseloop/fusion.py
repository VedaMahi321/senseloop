"""Multimodal late fusion: network ISAC tracks + camera + a connected vehicle's radar.

* Camera on the gNB pole: bearing-only detections with a class label.
* Connected vehicle (car-1) carries a forward radar and reports range/azimuth
  detections in its own frame over the network; the network knows its pose
  from its own track (cooperative perception).
* Every association is checked against a shuffled-time control, so a match
  rate is reported next to what chance alone would give.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .scene import Scene


@dataclass
class CamDet:
    t: float
    bearing_deg: float
    label: str


@dataclass
class VehDet:
    t: float
    range_m: float
    az_deg: float


LABELS = ("person", "car", "drone")


def camera_frame(scene: Scene, t: float, rng, sigma_deg=1.0, p_miss=0.1, n_false=0.2, p_label=0.9):
    out = []
    cam = scene.camera
    for tg in scene.targets:
        d = tg.pos(t) - cam
        brg = np.degrees(np.arctan2(d[0], d[1]))            # 0 deg = +y (camera axis)
        if abs(brg) > scene.camera_hfov_deg / 2 or rng.random() < p_miss:
            continue
        lab = {"person": "person", "car": "car", "drone": "drone"}[tg.kind]
        if rng.random() > p_label:
            lab = rng.choice([l for l in LABELS if l != lab])
        out.append(CamDet(t, brg + rng.normal(0, sigma_deg), lab))
    for _ in range(rng.poisson(n_false)):
        out.append(CamDet(t, rng.uniform(-45, 45), rng.choice(LABELS)))
    return out


def vehicle_radar(scene: Scene, ego, t: float, rng, rmax=40.0, fov=60.0, sr=0.3, saz=1.5, p_miss=0.15):
    p = ego.pos(t)
    hd = np.degrees(np.arctan2(ego.v[0], ego.v[1]))
    out = []
    for tg in scene.targets:
        if tg is ego:
            continue
        d = tg.pos(t) - p
        rng_m = np.linalg.norm(d[:2])
        az = (np.degrees(np.arctan2(d[0], d[1])) - hd + 180) % 360 - 180
        if rng_m < rmax and abs(az) < fov and rng.random() > p_miss:
            out.append(VehDet(t, rng_m + rng.normal(0, sr), az + rng.normal(0, saz)))
    return out


def veh_to_world(ego_pos, ego_heading_deg, det: VehDet):
    a = np.radians(ego_heading_deg + det.az_deg)
    return ego_pos[:2] + det.range_m * np.array([np.sin(a), np.cos(a)])


def bearing_of(scene: Scene, xy):
    d = np.r_[xy, 0.0] - scene.camera
    return float(np.degrees(np.arctan2(d[0], d[1])))


def associate_camera(scene, tracks, cams, gate_deg=4.0):
    """Nearest-bearing pairing. Returns list of (track, camdet)."""
    pairs, used = [], set()
    for tr in tracks:
        b = bearing_of(scene, tr.x[:2])
        best, bj = gate_deg, None
        for j, c in enumerate(cams):
            if j in used:
                continue
            e = abs((c.bearing_deg - b + 180) % 360 - 180)
            if e < best:
                best, bj = e, j
        if bj is not None:
            used.add(bj)
            pairs.append((tr, cams[bj]))
    return pairs


def null_test(scene, track_log, cam_log, gate_deg=4.0, n_shuffle=200, rng=None):
    """Match rate with true time alignment vs. camera frames shuffled in time."""
    rng = rng or np.random.default_rng(0)
    def rate(order):
        m = n = 0
        for (t, trs), cams in zip(track_log, [cam_log[i] for i in order]):
            n += len(trs)
            m += len(associate_camera(scene, trs, cams, gate_deg))
        return m / max(n, 1)
    k = len(track_log)
    obs = rate(range(k))
    sh = np.array([rate(rng.permutation(k)) for _ in range(n_shuffle)])
    return {"observed": obs, "shuffled_mean": float(sh.mean()),
            "ratio": float(obs / max(sh.mean(), 1e-9)),
            "p_value": float((np.sum(sh >= obs) + 1) / (n_shuffle + 1))}


def label_tracks(pairs, alpha=0.3):
    """Exponential vote on camera labels per track."""
    for tr, c in pairs:
        if tr.label == c.label:
            tr.label_conf = tr.label_conf + alpha * (1 - tr.label_conf)
        elif tr.label_conf < 0.3:
            tr.label, tr.label_conf = c.label, alpha
        else:
            tr.label_conf *= (1 - alpha)
