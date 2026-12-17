"""Per-stage time of one short run on each backend (same seed, same results expected)."""
import json
import sys

from senseloop.pipeline import RunConfig, run

backends = sys.argv[1:] or ["numpy", "torch"]
for b in backends:
    s = run(RunConfig(duration_s=1.0, stride=128, seed=0, backend=b)).summary
    print(b, s["backend"], json.dumps({k: round(v, 1) for k, v in s["timing_ms_per_frame"].items()}),
          "gospa_fused", round(s["gospa_fused_mean"], 4), flush=True)
