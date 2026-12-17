"""Scenario: one gNB receiver, several UEs sending SRS, moving targets, static clutter.

All positions are metres in a local frame (x east, y north, z up).
Every target carries its own ground truth, so every later stage can be scored.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np

C = 299_792_458.0


@dataclass
class Radio:
    fc: float = 3.6e9          # carrier, n78
    scs: float = 30e3          # subcarrier spacing
    comb: int = 4              # SRS comb
    n_prb: int = 272           # 100 MHz at 30 kHz
    srs_period_s: float = 1e-3 # one SRS every 2 slots
    snr_los_db: float = 30.0   # per-tone SNR of the direct path
    phase_jitter: bool = True  # unsynchronised clocks: random phase and timing per SRS
    n_rx: int = 4              # gNB receive antennas, half-wavelength ULA along x

    @property
    def wavelength(self) -> float:
        return C / self.fc

    @property
    def n_tones(self) -> int:
        return self.n_prb * 12 // self.comb

    @property
    def tone_spacing(self) -> float:
        return self.scs * self.comb

    @property
    def bandwidth(self) -> float:
        return self.n_tones * self.tone_spacing


@dataclass
class Target:
    name: str
    kind: str                       # "person", "car", "drone"
    p0: np.ndarray                  # position at t=0
    v: np.ndarray                   # constant velocity
    rcs_m2: float
    rotor_hz: float = 0.0           # drone blade rotation rate (micro-Doppler)
    blade_len_m: float = 0.0

    def pos(self, t):
        t = np.asarray(t, dtype=float)
        return self.p0 + np.multiply.outer(t, self.v)


@dataclass
class Scene:
    radio: Radio
    gnb: np.ndarray                         # receiver position
    ues: np.ndarray                         # (N,3) SRS transmitters (known positions)
    targets: list[Target]
    clutter: np.ndarray                     # (M,3) static scatterers
    clutter_rcs: np.ndarray                 # (M,)
    camera: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 6.0]))
    camera_yaw_deg: float = 90.0            # camera looks along +y
    camera_hfov_deg: float = 90.0


def parking_lot(seed: int = 0) -> Scene:
    """A 40 m x 40 m lot: gNB on a pole, four UEs at the corners, three movers."""
    rng = np.random.default_rng(seed)
    gnb = np.array([0.0, 0.0, 8.0])
    ues = np.array([[-18.0, 10.0, 1.5], [18.0, 10.0, 1.5],
                    [-18.0, 38.0, 1.5], [18.0, 38.0, 1.5],
                    [0.0, 44.0, 1.5], [-22.0, 24.0, 1.5]])
    targets = [
        Target("ped-1", "person", np.array([-10.0, 15.0, 1.0]), np.array([1.4, 0.6, 0.0]), 0.5),
        Target("car-1", "car", np.array([12.0, 34.0, 0.8]), np.array([-4.0, -2.0, 0.0]), 10.0),
        Target("uav-1", "drone", np.array([0.0, 20.0, 12.0]), np.array([0.5, 2.0, 0.0]), 0.05,
               rotor_hz=90.0, blade_len_m=0.12),
    ]
    n_clutter = 40
    clutter = np.column_stack([rng.uniform(-25, 25, n_clutter),
                               rng.uniform(5, 45, n_clutter),
                               rng.uniform(0, 4, n_clutter)])
    clutter_rcs = rng.uniform(1.0, 20.0, n_clutter)
    return Scene(Radio(), gnb, ues, targets, clutter, clutter_rcs)
