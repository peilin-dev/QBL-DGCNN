# Experiment Details

[Back to README](../README.md)

## Reduction methods and cell features

| ID | Initial sampling | Refinement | Output point | Hard-propagation assignment |
|---|---|---|---|---|
| B0 | Uniform random subset | None | Sampled point | Nearest representative in XYZ |
| B1 | Adaptive voxel grid | None | Voxel centroid | Nearest representative in XYZ |
| B2 | Farthest point sampling (FPS) | None | Sampled point | Nearest representative in XYZ |
| P1 | Uniform random (saliency turned off in reducer) | 4 steps, per-axis `xyzr` soft assignment (`top_r=4`) + 2D grid smoothing (`lattice0=0.15`, `alpha=0`) | Weighted prototype mean | Nearest prototype in normalised `xyzr` space |
| P2 | 50% uniform + 50% saliency-weighted | 4 steps, per-axis `xyzr` soft assignment (`top_r=4`) + 2D grid smoothing (`lattice0=0.15`, `alpha=2.0`) | Weighted prototype mean | Nearest prototype in normalised `xyzr` space |
| P3 | FPS | 4 steps, isotropic XYZ hard assignment (`top_r=1`, no remission, `lattice0=0.0`, `alpha=2.0`) | Medoid (closest member point) | Nearest representative in XYZ |
| P4 | 50% uniform + 50% saliency-weighted | Same 4-step spatial refinement as P3 | Medoid (closest member point) | Nearest representative in XYZ |

All QBL options live in `QBLConfig` inside `reduction.py`. `P3` was picked during an early majority-label oracle check on sequence 00 (frames 100–119, variant `e8`), and `P4` is the matching configuration using QBL's own 50/50 saliency-weighted start instead of FPS (variant `e3`).

Every raw point is mapped to one representative, forming a cell. In `cell7` runs, each representative gets seven extra features computed from the raw points in its cell (`cell_features.py`):

1. `log_count`: `log(1 + count)` of points in the cell
2. `height_std`: standard deviation of `z` in metres
3. `height_range`: `max(z) - min(z)` in metres
4. `radius`: RMS 3D distance from cell points to the representative in metres
5. `remission_mean`: mean remission in the cell
6. `remission_std`: standard deviation of remission in the cell
7. `saliency_mean`: mean voxel surface variation (Pauly et al., 2002) in the cell

The three length columns (`height_std`, `height_range`, `radius`) are scaled together with XYZ during data augmentation, compressed with `log(1 + x)`, standardised using training-split statistics, and clipped to `[-5, 5]`.

Note that `P1` only zeroes out surface variation inside the point reducer; in `cell7` runs, `saliency_mean` is still computed and passed to the network for all seven methods. Ground-truth labels are never used to build representatives or features. During training, each cell takes the majority valid label of its assigned points, and cells with no valid labels are ignored in the loss (`-1`).

## Splits and random seeds

- **Final split (`--split final`)**: every 5th scan from sequences `00`–`07`, `09`, and `10` (3,834 scans) for training, and all 4,071 scans of sequence `08` for full-resolution 19-class validation.
- **Development split (`--split dev`)**: used during method development before running the final queue. It holds out sequence `07` from gradient updates and evaluates on all 1,101 scans of `07` (`make_cache_dev.py --split devval`). Note that the shared coordinate and class-weight file (`train_statistics.json`, sampled every 50th raw frame) did include 22 frames from `07`, whereas `08` never entered any training or normalisation statistics.
- **Why sequence 08 is validation only**: an early ablation on sequence `08` motivated adding the fixed spatial graph to our candidate setup (later checked on `07`). Because of that, sequence `08` cannot be treated as an untouched test set.
- **Seeds**: reduction uses the frame index as its seed, so training seeds `0`, `1`, and `2` share the same cached representatives. The ± values in the table reflect training variation (weight init, batch order, augmentation) rather than resampling noise. Some GPU operations are not bitwise deterministic across runs or hardware, so rebuilding caches from scratch can give slightly different numbers from archived caches.

## The 132-run grid

| Input features | Graph | Methods | Number of models |
|---|---|---|---:|
| `xyzr + cell7` (11 ch) | Fixed spatial `k`-NN | All 7 (`B0`–`B2`, `P1`–`P4`) | 42 |
| `xyzr` (4 ch) | Fixed spatial `k`-NN | All 7 (`B0`–`B2`, `P1`–`P4`) | 42 |
| `xyzr + cell7` (11 ch) | Dynamic feature `k`-NN | All 7 (`B0`–`B2`, `P1`–`P4`) | 42 |
| `xyzr` (4 ch) | Dynamic feature `k`-NN | `P4` only | 6 |

Every group runs 2 budgets (2,048 and 4,096) × 3 seeds = 6 models per method, trained for 20 epochs with Adam (`lr = 1e-3`, cosine schedule, `weight_decay = 1e-4`), batch size 4, `k = 16` neighbours, and inverse-square-root class-weighted cross-entropy. There is no early stopping; the epoch-20 weights are always evaluated.

In the fixed-graph model, the 16-NN graph built on input XYZ in layer 1 is reused in layers 2 and 3. In the dynamic model, layers 2 and 3 rebuild `k`-NN in 64-D feature space.

Every checkpoint is scored twice on full scans:
- **Hard propagation** copies each representative's predicted class to its assigned raw points.
- **Soft propagation** takes the 4 nearest representatives in metric XYZ and blends their softmax probabilities using inverse-distance weights `1 / max(d, 1e-3)`.

## Caches and resuming

- `reproduce.py prepare` builds all `v2` caches under `$QBL_CACHE_ROOT/v2/` directly from raw scans (no earlier caches needed). Standardisation stats for `cell7` are fitted on every 10th cached training frame from `B0` and `P3` (384 frames each) and saved to `results/feature_statistics_2048.json` (for 2,048) and `results/feature_statistics.json` (for 4,096).
- `make_cache_final.py` always reruns `P1` and `P2` from raw scans because their feature-space assignments cannot be reconstructed from XYZ coordinates alone. If an older `$QBL_CACHE_ROOT/formal/` cache happens to be present, `B0, B1, B2, P3` can reuse its representatives.
- Before skipping an existing run folder in `results/formal_v2/`, the queue verifies its config fields, model file, and 4,071-frame evaluation entry. Partial runs without `metrics.json` and `model.pth` restart from epoch 1.
- `run_final_caches.ps1` and `run_final.ps1` are thin wrappers around `reproduce.py prepare` and `reproduce.py train` and accept the same CLI flags.
- `analysis/check_retention.py` computes the `v2` majority-label upper-bound confusion matrices and mixed-cell rates directly from cached `label_hist` arrays. (Cellwise majority voting minimises point classification errors per cell, which does not always maximise class-averaged mIoU.) `make_cache.py`, `oracle_from_cache.py`, and `oracle_study.py` are kept from the earlier `v1` experiments, and `train.py` also provides shared normalisation and soft-propagation helpers.

## Timing, memory, and qualitative plots

Original timing runs were measured on Windows with Python 3.11.5, PyTorch 2.13.0+cu130, NumPy 2.4.6, and an NVIDIA GeForce RTX 3050 Laptop GPU (4 GB). `requirements.txt` uses looser version bounds so the repo is easy to install on other machines, though timings and exact floats will differ across hardware and CUDA versions.

`run_benchmark_final.py` checks that all 132 runs are valid and looks for `FINAL QUEUE DONE` in `logs/final_progress.log`. Filtered `--method` or `--main-only` runs write `SUBSET DONE` instead; once all 132 models are trained, running `python reproduce.py train` with no filters verifies everything and writes `FINAL QUEUE DONE`.

Each of the 42 main checkpoints is timed in its own fresh process (`benchmark_final.py`) at `batch = 1` over 10 warm-up frames and 200 evenly spaced sequence `08` frames:
- Reading `.bin` files from disk into RAM happens before the timer starts.
- Preprocessing (voxel surface variation once per scan, reduction + mapping, `cell7`, normalisation), model inference (H2D copy, forward pass, softmax), and propagation are timed separately with CUDA synchronisation.
- Hard and soft end-to-end totals each count the shared preprocessing + inference prefix once.
- CUDA peak allocated memory, CUDA reserved memory, and Windows process peak working set (`peak_wset`) are recorded separately.

`check_benchmark_final.py` is an optional read-only CPU regression test when checkpoints, caches, and scans are all on disk (otherwise use `smoke_test.py`). Finally, `analysis/scene_eval.py` and `analysis/scene_plot.py` scan the 200 timed frames, pick sequence `08` frame `003971` (the only timed frame with at least 100 points in each of `truck`, `person`, and `pole`), and plot the cell assignments and pole predictions in `results/scenes/`.
