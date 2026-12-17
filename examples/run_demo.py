"""Run the end-to-end parking-lot scene and print the scored summary.

    python examples/run_demo.py [--seed 0] [--duration 6] [--save run.pkl]

Needs the NVIDIA Aerial ISAC SDK sensing library (see README).
"""
import argparse
import json
import pickle

from senseloop.pipeline import RunConfig, run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--duration", type=float, default=6.0)
    ap.add_argument("--stride", type=int, default=128)
    ap.add_argument("--no-vehicle-radar", action="store_true")
    ap.add_argument("--save", help="pickle the full RunResult here (for make_figures.py)")
    a = ap.parse_args()
    res = run(RunConfig(duration_s=a.duration, stride=a.stride, seed=a.seed,
                        use_vehicle_radar=not a.no_vehicle_radar))
    print(json.dumps(res.summary, indent=1, default=float))
    if a.save:
        with open(a.save, "wb") as fh:
            pickle.dump(res, fh)


if __name__ == "__main__":
    main()
