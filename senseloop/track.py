"""Multi-target tracker: constant-velocity Kalman filter, global-nearest-neighbour
association with a chi-square gate, M-of-N confirmation. Horizontal plane."""
from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np
from scipy.optimize import linear_sum_assignment

GATE_CHI2_2DOF_99 = 9.21


@dataclass
class Track:
    tid: int
    x: np.ndarray                 # [px, py, vx, vy]
    P: np.ndarray
    hits: int = 1
    misses: int = 0
    confirmed: bool = False
    history: list = field(default_factory=list)
    label: str = "unknown"
    label_conf: float = 0.0


class Tracker:
    def __init__(self, dt, q=1.0, r=1.0, confirm=(3, 4), max_miss=4):
        self.dt, self.q, self.r = dt, q, r
        self.confirm, self.max_miss = confirm, max_miss
        self.tracks: list[Track] = []
        self._next = 1
        F = np.eye(4); F[0, 2] = F[1, 3] = dt
        self.F = F
        G = np.array([[dt**2 / 2, 0], [0, dt**2 / 2], [dt, 0], [0, dt]])
        self.Q = q * G @ G.T
        self.H = np.hstack([np.eye(2), np.zeros((2, 2))])
        self.R = r * np.eye(2)

    def step(self, t, zs: list[np.ndarray], vels: list[np.ndarray] | None = None):
        for tr in self.tracks:
            tr.x = self.F @ tr.x
            tr.P = self.F @ tr.P @ self.F.T + self.Q
        n, m = len(self.tracks), len(zs)
        assigned = {}
        if n and m:
            cost = np.full((n, m), 1e6)
            for i, tr in enumerate(self.tracks):
                S = self.H @ tr.P @ self.H.T + self.R
                Si = np.linalg.inv(S)
                for j, z in enumerate(zs):
                    y = z[:2] - self.H @ tr.x
                    d2 = float(y @ Si @ y)
                    if d2 < GATE_CHI2_2DOF_99:
                        cost[i, j] = d2
            ri, ci = linear_sum_assignment(cost)
            assigned = {i: j for i, j in zip(ri, ci) if cost[i, j] < 1e6}
        for i, tr in enumerate(self.tracks):
            if i in assigned:
                z = zs[assigned[i]][:2]
                S = self.H @ tr.P @ self.H.T + self.R
                K = tr.P @ self.H.T @ np.linalg.inv(S)
                tr.x = tr.x + K @ (z - self.H @ tr.x)
                tr.P = (np.eye(4) - K @ self.H) @ tr.P
                tr.hits += 1; tr.misses = 0
            else:
                tr.misses += 1
            if tr.hits >= self.confirm[0]:
                tr.confirmed = True
            tr.history.append((t, tr.x.copy()))
        used = set(assigned.values())
        for j, z in enumerate(zs):
            if j in used:
                continue
            v = vels[j][:2] if vels is not None else np.zeros(2)
            x = np.r_[z[:2], v]
            P = np.diag([self.r, self.r, 4.0, 4.0])
            self.tracks.append(Track(self._next, x, P, history=[(t, x.copy())]))
            self._next += 1
        self.tracks = [tr for tr in self.tracks
                       if tr.misses <= self.max_miss and (tr.confirmed or tr.misses <= 1)]
        return [tr for tr in self.tracks if tr.confirmed]
