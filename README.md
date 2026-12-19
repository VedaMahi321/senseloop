# SenseLoop: an end-to-end 5G/6G ISAC loop on the NVIDIA Aerial ISAC SDK

[![tests](https://github.com/VedaMahi321/senseloop/actions/workflows/tests.yml/badge.svg)](https://github.com/VedaMahi321/senseloop/actions/workflows/tests.yml) [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25416849.svg)](https://doi.org/10.5281/zenodo.25416849)

SenseLoop asks what happens to network sensing *after* the range-Doppler map. It takes uplink SRS channel
estimates from several unsynchronised UEs, turns them into positions with the sensing library of the
[NVIDIA Aerial ISAC SDK](https://github.com/NVIDIA/aerial-isac-sdk), and then carries the result through
tracking, multimodal fusion, two AI-RAN control loops and a privacy-controlled core-network exposure.
Every stage is scored against ground truth.

**Simulation only.** The SRS channel is synthesised (a bistatic multipath model, below); nothing here was measured
over the air.

```mermaid
flowchart LR
  A[SRS channel estimates<br/>6 UEs, unsynchronised] --> B[Clock stitching]
  B --> C[Range-Doppler + clutter removal + CA-CFAR<br/><i>Aerial ISAC SDK</i>]
  C --> D[Multi-link association<br/>bistatic position fit]
  D --> E[CV Kalman + GNN tracking]
  E --> F[Fusion: camera, connected-vehicle radar<br/>shuffled-time null test]
  E --> G[AI-RAN: sensing-aided beams,<br/>predictive blockage]
  F --> H[Core exposure: CAPIF-style auth,<br/>NEF-style events, privacy]
```

## What is in it

| Module | What it does |
|---|---|
| [scene.py](senseloop/scene.py) | 40 x 40 m parking lot: gNB receiver on an 8 m pole (4-antenna ULA), 6 SRS UEs, a person, a car and a two-blade drone, 40 static scatterers. n78, 3.6 GHz, 30 kHz SCS, 272 PRB, comb 4, one SRS per ms. |
| [phy.py](senseloop/phy.py) | Synthetic SRS estimates per link: each path a*exp(-j 2 pi (f_c + f_k) tau_p(t)), bistatic radar-equation amplitudes, random per-SRS phase and timing (no common clock). RU-rate samples for micro-Doppler. |
| [sense.py](senseloop/sense.py) | Clock stitching on the direct path; range-Doppler, SVD clutter removal, CA-CFAR and the bistatic least-squares fit from the SDK; association of detections across links. |
| [track.py](senseloop/track.py) | Constant-velocity Kalman filter with global-nearest-neighbour association. |
| [microdoppler.py](senseloop/microdoppler.py) | Rotor blade-flash estimate from RU-rate samples (the 1 kHz SRS rate aliases rotors). |
| [fusion.py](senseloop/fusion.py) | Late fusion with a pole camera (bearing + class) and a connected car's own radar, each association checked against a shuffled-time control. |
| [airan.py](senseloop/airan.py) | Sensing-aided beam management (3 beams around the predicted azimuth vs a full 32-beam sweep) and predictive blockage switching. |
| [core.py](senseloop/core.py) | Sensing exposure following public 3GPP patterns (CAPIF TS 23.222, NEF events TS 23.502 4.15): token auth, area and quota per AF, positions coarsened to 2 m, rotating pseudonyms, delivery log. Core-network sensing is a Release 20 study; no standardised API is claimed. |
| [metrics.py](senseloop/metrics.py) | GOSPA. |

## Results (seed 0, 6 s, 46 frames of 128 ms)

![scene and tracks](figures/scene_tracks.png)

| | Network sensing only | Network + connected-vehicle radar |
|---|---|---|
| GOSPA, mean (m) | 4.77 | 4.31 |
| Position error of tracked targets, median (m) | 1.09 | 0.75 |
| Missed targets per frame (of 3) | 1.49 | 0.82 |
| False tracks per frame | 0.00 | 0.64 |

| | |
|---|---|
| ![range-Doppler](figures/range_doppler.png) | ![GOSPA](figures/gospa.png) |

**AI-RAN loops** ([results/airan_rerun.json](results/airan_rerun.json); one served car, 5 ms control grid, ideal probing):

| Beam management | Probes per second | Mean SNR loss vs best beam | 95th pct loss |
|---|---|---|---|
| Full sweep every 20 ms | 1,601 | 0.006 dB | 0 dB |
| Full sweep every 160 ms | 204 | 0.51 dB | 4.0 dB |
| Sensing-aided, 3 beams every 20 ms | 150 | 0.006 dB | 0 dB |

In this scene the track picks the same beam as the 20 ms sweep with about 10.7x fewer probes. The pairing between
the served UE and its sensed track is assumed, not solved.

Blockage (a single 0.98 s event): reacting after the SNR drop gives 0.06 s of outage; the predictive switch gives
none, but switches 0.69 s early because the car track sits about 1 m off. One event is not a statistic.

![micro-Doppler](figures/micro_doppler.png)

**Micro-Doppler.** The drone track shows its blade flash at 179 Hz (2 x 90 Hz rotor in the scene), but the flash
strength is no larger than on the car and person tracks, so the rotor classifier did not label it in this run.

**Camera fusion.** Matches between network tracks and camera detections occur at the chance rate of the
shuffled-time control (ratio 0.95, p = 0.90), so the camera adds nothing yet. The test is kept in because it is the
check that a fusion claim would have to pass.

**Run time.** About 9 s per frame for sensing on a laptop CPU with the NumPy path (the multi-link position search is
combinatorial); tracking, fusion and exposure take under 0.1 s per frame.

**PyTorch / GPU backend.** `RunConfig(backend="torch")` runs the SRS simulation, clock stitching, range-Doppler maps
(through the SDK's own torch clutter filter and window) and the position search as batched tensor code
([senseloop/gpu.py](senseloop/gpu.py)), on a GPU if one is present. It reproduces the NumPy path: on an 11-frame run
GOSPA, position error, misses and false tracks are identical, and `tests/test_gpu.py` checks each stage. On the same
laptop CPU it already cuts sensing from 9.4 to 3.7 s per frame and the SRS simulation from 2.3 to 0.9 s. GPU timings
and multi-seed results come from the Kaggle notebook in [kaggle/](kaggle/).

## Things learned on the way

* The SDK's delay transform expects tones in FFT order (DC first). Feeding centred tones distorts the delay profile
  (about -2.7 dB at 100 bins); `np.fft.ifftshift` before the call fixes it.
* With every UE at 1.5 m and a single receiver at 8 m, target height is weakly observable and trades against the
  cross-range coordinate: car fixes are 0.5 to 1 m off, mostly in y. A receiver or UE with vertical aperture, or a
  sub-grid refinement, is the next step.
* The predictive blockage loop needs the reactive detector running underneath; a forecast that ends early otherwise
  turns into an outage worse than reacting.

## Run it

```
pip install -r requirements.txt array-api-compat
git clone https://github.com/NVIDIA/aerial-isac-sdk
export AERIAL_ISAC_SRC=$PWD/aerial-isac-sdk/src      # PowerShell: $env:AERIAL_ISAC_SRC = "..."
python examples/run_demo.py --seed 0 --save run.pkl
python examples/make_figures.py run.pkl
pytest -q                                            # unit checks; GPU-vs-NumPy checks run when torch and the SDK are present
python examples/benchmark.py numpy torch             # time per stage on each backend
python examples/multi_seed.py --seeds 0-9 --backend torch   # mean and 95% interval over seeds
```

## Limits and next steps

Synthetic channel; one scene and one seed reported; a single gNB receiver; frame period 128 ms. Next: sub-grid
position refinement, more seeds and scenes, Sionna RT or Aerial Omniverse Digital Twin channels in place of the
synthetic model, and GPU multi-seed results.

## Licence

MIT, see [LICENSE](LICENSE). The NVIDIA Aerial ISAC SDK is a separate project under Apache-2.0, used as a
dependency and not included here.
