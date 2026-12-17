"""Scoring against ground truth: GOSPA, track-level detection, position error."""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment


def gospa(est, truth, c=5.0, p=2, alpha=2):
    """Generalised OSPA (Rahmathullah et al., 2017), alpha=2 form.

    Returns (total, localisation, missed, false) on the p-th power scale.
    """
    est, truth = np.atleast_2d(est), np.atleast_2d(truth)
    m, n = (0 if est.size == 0 else len(est)), (0 if truth.size == 0 else len(truth))
    if m == 0 and n == 0:
        return 0.0, 0.0, 0.0, 0.0
    if m == 0:
        return (c**p / 2 * n) ** (1 / p), 0.0, n, 0
    if n == 0:
        return (c**p / 2 * m) ** (1 / p), 0.0, 0, m
    D = np.linalg.norm(est[:, None, :2] - truth[None, :, :2], axis=2)
    cost = np.minimum(D, c) ** p
    r, k = linear_sum_assignment(cost)
    ok = D[r, k] < c
    loc = float((D[r, k][ok] ** p).sum())
    n_assigned = int(ok.sum())
    missed, false = n - n_assigned, m - n_assigned
    total = (loc + c**p / 2 * (missed + false)) ** (1 / p)
    return float(total), loc, missed, false


def position_errors(est, truth, gate=5.0):
    est, truth = np.atleast_2d(est), np.atleast_2d(truth)
    if est.size == 0 or truth.size == 0:
        return []
    D = np.linalg.norm(est[:, None, :2] - truth[None, :, :2], axis=2)
    r, k = linear_sum_assignment(D)
    return [float(D[i, j]) for i, j in zip(r, k) if D[i, j] < gate]
