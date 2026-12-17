"""Figures for the README from a saved run (pickle written by run_demo.py --save).

    python examples/make_figures.py run.pkl
"""
import pickle
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from senseloop.scene import parking_lot

OUT = Path(__file__).resolve().parents[1] / "figures"


def main(path):
    OUT.mkdir(exist_ok=True)
    r = pickle.load(open(path, "rb"))
    sc = parking_lot(r.config.seed)

    # 1. scene and tracks
    fig, ax = plt.subplots(figsize=(6.5, 6))
    for u in sc.ues:
        ax.plot(u[0], u[1], "^", color="0.4", ms=7)
    ax.plot(*sc.gnb[:2], "s", color="k", ms=9, label="gNB (receiver)")
    tt = np.linspace(0, r.config.duration_s, 200)
    for tg in sc.targets:
        p = np.array([tg.pos(t)[:2] for t in tt])
        ax.plot(p[:, 0], p[:, 1], "-", lw=3, alpha=0.35, label=f"truth: {tg.kind}")
    for name, log, mk in (("network only", r.track_log_net, "x"), ("network + vehicle radar", r.track_log_fused, ".")):
        pts = np.array([trk[1][:2] for _, trks in log for trk in trks]).reshape(-1, 2)
        if len(pts):
            ax.plot(pts[:, 0], pts[:, 1], mk, ms=4, label=f"tracks: {name}")
    ax.plot([], [], "^", color="0.4", label="SRS UEs (transmitters)")
    ax.set(xlabel="x (m)", ylabel="y (m)", title="Parking-lot scene: truth and confirmed tracks")
    ax.set_aspect("equal")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, loc="best")
    fig.tight_layout()
    fig.savefig(OUT / "scene_tracks.png", dpi=150)
    plt.close(fig)

    # 2. GOSPA per frame
    t = [f["t"] for f in r.frames]
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    ax.plot(t, [f["gospa_net"] for f in r.frames], label="network only")
    ax.plot(t, [f["gospa_fused"] for f in r.frames], label="network + vehicle radar")
    ax.set(xlabel="time (s)", ylabel="GOSPA (m)", title="Multi-target tracking error (lower is better)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "gospa.png", dpi=150)
    plt.close(fig)

    # 3. one range-Doppler map
    rd, rng_ax, rate_ax = r.rd_example
    rd = np.abs(np.asarray(rd))
    db = 20 * np.log10(rd / rd.max() + 1e-12)
    n_show = int(np.searchsorted(rng_ax, 80.0))
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    im = ax.imshow(db[:, :n_show], aspect="auto", origin="lower", vmin=-30, vmax=0, cmap="viridis",
                   extent=[rng_ax[0], rng_ax[n_show - 1], rate_ax.min(), rate_ax.max()])
    fig.colorbar(im, ax=ax, label="dB")
    ax.set(xlabel="excess bistatic path (m)", ylabel="bistatic path rate (m/s)",
           title="Range-Doppler map from SRS, one UE link (after clutter removal)")
    fig.tight_layout()
    fig.savefig(OUT / "range_doppler.png", dpi=150)
    plt.close(fig)

    # 4. micro-Doppler: blade-flash estimate per fused track
    cls = {}
    for _, trks in r.track_log_fused:
        for tid, _, c in trks:
            cls.setdefault(tid, c)
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    keys = sorted(r.md_examples)
    ax.bar([f"track {k}\n({cls.get(k, '?')})" for k in keys], [r.md_examples[k][1]["flash_hz"] for k in keys],
           color="0.55")
    for i, k in enumerate(keys):
        ax.text(i, r.md_examples[k][1]["flash_hz"] + 3, f"strength {r.md_examples[k][1]['flash_strength']:.1f}",
                ha="center", fontsize=7)
    ax.axhline(180, color="k", ls="--", lw=0.8, label="drone blade-flash rate in the scene (2 x 90 Hz)")
    ax.set(ylabel="strongest periodic flash (Hz)", title="Micro-Doppler flash estimate per track")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "micro_doppler.png", dpi=150)
    plt.close(fig)
    print("figures written to", OUT)


if __name__ == "__main__":
    main(sys.argv[1])
