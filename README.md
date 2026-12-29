# QBL-DGCNN

Code for my master's project report at Universiti Teknologi Malaysia (UTM): *A Spectral-Probabilistic Architecture Fusing Quantum-Behaved Lattices and Dynamic Graph Convolutions for Edge-Deployed LiDAR Mapping* (Zeng Peilin, Faculty of Computing).

[中文说明](docs/quickstart-zh.md) · [Experiment details](docs/experiments.md)

When a full SemanticKITTI scan (~120,000 points) has to be reduced to 2,048 or 4,096 points so a small graph network can run on a 4 GB laptop GPU, how much segmentation accuracy is lost at the reduction step, and what actually helps recover it? This codebase compares seven point-reduction methods under the same training setup and separates four parts of the pipeline: how representative points are chosen, whether each representative carries summary statistics of the points mapped to it (`cell7`), whether the EdgeConv graph is fixed in 3D space or rebuilt dynamically in feature space, and how predictions are mapped back to the full scan (hard assignment vs. 4-NN inverse-distance soft interpolation).

Despite the report title, "Quantum-Behaved Lattice" (QBL) is a purely classical method. It combines a 2D self-organising map (SOM) grid update, deterministic annealing, and voxel surface variation (Pauly et al., 2002). No quantum hardware or quantum simulation is used.

## Main results

Full-scan 19-class mIoU (%) across all 4,071 scans of SemanticKITTI sequence 08, using 11 input channels (`xyzr + cell7`) and a fixed spatial graph (`k = 16`). Each entry is the mean ± sample standard deviation over three training seeds (`0, 1, 2`).

| ID | Method | 2,048 hard | 2,048 soft | 4,096 hard | 4,096 soft |
|---|---|---:|---:|---:|---:|
| B0 | Random sampling | 33.66 ± 0.09 | 34.34 ± 0.15 | 35.05 ± 0.20 | 35.88 ± 0.26 |
| B1 | Adaptive voxel centroids | 32.16 ± 0.42 | 33.69 ± 0.51 | 36.41 ± 0.46 | 37.93 ± 0.45 |
| B2 | Farthest point sampling (FPS) | 33.26 ± 0.25 | 34.70 ± 0.22 | 38.20 ± 0.55 | 39.92 ± 0.52 |
| P1 | Original lattice QBL (no saliency in reducer) | 26.11 ± 0.09 | 25.49 ± 0.22 | 27.36 ± 0.15 | 27.08 ± 0.16 |
| P2 | Original lattice QBL | 26.25 ± 0.50 | 25.67 ± 0.51 | 27.95 ± 0.49 | 27.46 ± 0.43 |
| P3 | FPS start + 4-step spatial refinement | 35.27 ± 0.28 | 36.80 ± 0.26 | **40.10 ± 0.89** | **41.75 ± 0.92** |
| P4 | Saliency-mixed start + 4-step spatial refinement | **37.09 ± 0.15** | **38.46 ± 0.15** | 38.43 ± 0.10 | 39.70 ± 0.03 |

*(Note: P1 turns off surface variation only inside the point reducer. In the 11-channel `cell7` models above, the seventh cell feature `saliency_mean` is still present for all seven methods.)*

What stood out from the experiments:

- **Adding the seven cell statistics (`cell7`) improved mIoU in all 84 paired comparisons, with gains ranging from 2.63 to 12.95 percentage points and averaging 7.83 points.** The pairs cover all seven reducers, both budgets, three seeds, and hard and soft propagation with the fixed graph (42 pairs of trained models, each scored twice). For example, `P4` at 2,048 points drops from 37.09% to 28.03% under hard propagation without them.
- Starting from the exact same FPS points as `B2`, `P3` adds four steps of spatial refinement in metric XYZ (hard assignment, saliency-weighted updates, and snapping to the closest real point). With `cell7`, this gives +2.01 mIoU points at 2,048 points and +1.90 points at 4,096 points under hard propagation, and `P3` is ahead of FPS in all 12 paired comparisons. With plain `xyzr` input, the difference is only −0.16 to +0.99 points. Using a 50/50 uniform + saliency start with the same refinement (`P4`) gives the best score at 2,048 points (37.09% hard, 38.46% soft), while `P3` is ahead at 4,096 points (40.10% hard, 41.75% soft).
- The original lattice formulation (`P1` and `P2`, with per-axis `xyzr` scaling, soft feature-space assignment, and 2D grid smoothing) scores below all three baselines. At 2,048 points, about half of its cells contain points from more than one class (49.7% for `P1` and 50.0% for `P2`, against 20.5–22.4% for the baselines).
- None of the configurations runs in real time (100 ms / 10 Hz) on an RTX 3050 Laptop GPU (4 GB). At `batch = 1`, the fastest setup is `B0` at 2,048 points with hard propagation (112.66 ms median per scan); `P4` at 2,048 points takes 296.81 ms (hard) and 392.10 ms (soft).

<img src="docs/images/efficiency.png" width="620" alt="Validation mIoU vs median per-scan time at 2,048 and 4,096 points">

Sequence 08 is used here as a validation set, not a hidden test benchmark. An early check on sequence 08 also prompted testing a fixed spatial graph (later checked on sequence 07 before running the final queue), so treat these numbers as an internal controlled comparison. Absolute mIoU is much lower than that of full-scale LiDAR networks. The model here has ~0.33M parameters and sees only about 1.7% or 3.4% of each scan, but this project did not test how much each factor contributes.

## Pipeline

<img src="docs/images/network.png" width="560" alt="Pipeline from raw scan to representatives, fixed-graph EdgeConv, and full-scan label propagation">

Each representative takes its own `x, y, z, remission` together with seven summary statistics of the raw points assigned to its cell: log point count, height standard deviation, height range, RMS distance to the representative, mean and standard deviation of remission, and mean surface variation. All three EdgeConv layers reuse the 16-neighbour spatial graph built on input XYZ coordinates.

## Quick test without the dataset

With Python 3.11+, you can test the whole code path on CPU using synthetic points before downloading SemanticKITTI. In PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python smoke_test.py
python reproduce.py plan
```

On Linux/macOS, use `source .venv/bin/activate`. If you plan to run real training on GPU, install a CUDA build of PyTorch that matches your driver before `pip install -r requirements.txt`.

`smoke_test.py` runs all seven reducers, cell descriptor extraction, a forward pass of the fixed-graph model (random weights), and both propagation rules on 1,024 synthetic points. `reproduce.py plan` just prints the job commands without reading data.

## Running on SemanticKITTI

Download sequences `00`–`10` (with `velodyne/*.bin` and `labels/*.label`) from SemanticKITTI. Set `SEMANTICKITTI_ROOT` to the `sequences` folder (defaults to `data/sequences`) and `QBL_CACHE_ROOT` to a disk with plenty of free space (defaults to `cache`).

To prepare and train a single configuration (for example `P4`, 2,048 points, seed 0):

```powershell
$env:SEMANTICKITTI_ROOT = "D:\datasets\SemanticKITTI\sequences"
$env:QBL_CACHE_ROOT = "D:\experiments\qbl-cache"

python reproduce.py plan    --method P4 --budget 2048 --seed 0 --main-only
python reproduce.py prepare --method P4 --budget 2048 --seed 0 --main-only
python reproduce.py train   --method P4 --budget 2048 --seed 0 --main-only
python analysis/summarize.py
```

Note that `prepare` and `train` require CUDA. Because the `cell7` normalisation constants are computed from `B0` and `P3` training scans, `prepare` will also build the `B0` and `P3` training caches for that budget. Only run one queue at a time, and start with clean `cache` and `results` folders if you change the dataset or reducer settings.

To run the entire 132-model experiment matrix (42 main runs + 90 ablations):

```powershell
python reproduce.py prepare
python reproduce.py train
python analysis/summarize.py
python analysis/check_retention.py
```

Trained weights (`model.pth`) and evaluation results (`metrics.json`) are saved under `results/formal_v2/`. If a run is interrupted, rerunning the command validates finished folders and skips them. `analysis/summarize.py` recomputes mIoU directly from the saved 19 × 19 confusion matrices and prints a CSV table (`python analysis/summarize.py --pairs` prints the 84 seed-paired `cell7` vs. `xyzr` gains).

To reproduce the `batch = 1` online timing and memory measurements (requires Windows + CUDA and all 132 runs finished) and the qualitative scene plots:

```powershell
python run_benchmark_final.py --check
python run_benchmark_final.py --run
python analysis/scene_eval.py
python analysis/scene_plot.py
```

Timing CSVs and per-model JSON reports go to `results/benchmark_final_v1/`, and the qualitative plots for sequence 08 frame `003971` go to `results/scenes/`. More details on the splits, caches, and timing rules are in [docs/experiments.md](docs/experiments.md).

## Files

| File / folder | Purpose |
|---|---|
| `reproduce.py`, `run_final_caches.ps1`, `run_final.ps1` | Main queue entrypoints for building caches and training models |
| `smoke_test.py` | CPU self-test on synthetic point clouds |
| `common.py` | Path setup, SemanticKITTI reader, and IoU / confusion-matrix helpers |
| `reduction.py`, `methods.py`, `methods_dev.py` | `B0`–`B2` baselines, configurable QBL (`P1`–`P4`), and 50 m cropped variants |
| `cell_features.py`, `make_cache_dev.py`, `make_cache_final.py` | `cell7` descriptors, standardisation, and `v2` cache generation |
| `model.py`, `losses.py`, `train.py`, `train_dev.py` | EdgeConv segmentation model, loss functions, training, and full-scan evaluation |
| `run_benchmark_final.py`, `benchmark_final.py`, `check_benchmark_final.py` | Online `batch = 1` latency/memory benchmark and CPU checks |
| `analysis/` | Confusion-matrix summary, majority-label retention check, and scene plots |
| `make_cache.py`, `oracle_from_cache.py`, `oracle_study.py` | Earlier `v1` cache script and majority-label oracle experiments |

Raw scans, `.npz` caches, checkpoints, per-run logs, and the report document itself are not included in this repository.

## Dataset and licence

SemanticKITTI is distributed separately under its own terms at [semantic-kitti.org](https://www.semantic-kitti.org/) (Behley et al., *SemanticKITTI: A Dataset for Semantic Scene Understanding of LiDAR Sequences*, ICCV 2019). The segmentation backbone is adapted from EdgeConv by Wang et al. (*Dynamic Graph CNN for Learning on Point Clouds*, ACM TOG 2019).

Code in this repository is available under the [MIT License](LICENSE).
