"""Run SenseLoop over many seeds and report each metric as mean and 95% interval.

    python examples/multi_seed.py --seeds 0-9 --backend torch --out results/multiseed

Each seed is written to <out>/seed_<n>.json as soon as it finishes, so an interrupted
session (for example a 12-hour notebook limit) loses at most one seed; finished seeds
are skipped on restart. The aggregate goes to <out>/summary.json.
"""
import argparse
import json
import os
import time

import numpy as np
from scipy import stats

from senseloop.pipeline import RunConfig, run

KEYS = ["gospa_net_mean", "gospa_fused_mean", "pos_err_net_median_m", "pos_err_fused_median_m",
        "missed_per_frame_net", "missed_per_frame_fused", "false_per_frame_net", "false_per_frame_fused"]


def seeds_arg(s):
    out = []
    for part in s.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b) + 1)) if b else [int(a)]
    return out


def ci95(x):
    x = np.asarray([v for v in x if v is not None], float)
    if x.size < 2:
        return {"n": int(x.size), "mean": float(x.mean()) if x.size else None}
    h = stats.t.ppf(0.975, x.size - 1) * x.std(ddof=1) / np.sqrt(x.size)
    return {"n": int(x.size), "mean": float(x.mean()), "lo": float(x.mean() - h), "hi": float(x.mean() + h)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=seeds_arg, default=seeds_arg("0-9"))
    ap.add_argument("--duration", type=float, default=6.0)
    ap.add_argument("--stride", type=int, default=64)
    ap.add_argument("--backend", default="torch")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="results/multiseed")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for sd in a.seeds:
        path = os.path.join(a.out, f"seed_{sd}.json")
        if os.path.exists(path):
            continue
        t0 = time.time()
        s = run(RunConfig(duration_s=a.duration, stride=a.stride, seed=sd, backend=a.backend,
                          device=a.device)).summary
        s["wall_s"] = time.time() - t0
        with open(path, "w") as fh:
            json.dump(s, fh, indent=1, default=float)
        print(f"seed {sd}: {s['wall_s']:.0f} s, gospa fused {s['gospa_fused_mean']:.2f}", flush=True)
    rows = [json.load(open(os.path.join(a.out, f))) for f in sorted(os.listdir(a.out)) if f.startswith("seed_")]
    summ = {k: ci95([r.get(k) for r in rows]) for k in KEYS}
    summ["seeds"] = len(rows)
    with open(os.path.join(a.out, "summary.json"), "w") as fh:
        json.dump(summ, fh, indent=1)
    for k in KEYS:
        c = summ[k]
        print(f"{k:28s} {c.get('mean', float('nan')):8.3f}  [{c.get('lo', float('nan')):.3f}, {c.get('hi', float('nan')):.3f}]  n={c['n']}")


if __name__ == "__main__":
    main()
