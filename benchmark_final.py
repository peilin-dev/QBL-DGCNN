"""Isolated single-model worker called by run_benchmark_final.py.

Runs online batch-1 timing and peak memory checks on raw sequence 08 scans.
Hard and soft propagation share one online preprocessing and inference pass.
"""
from contextlib import contextmanager
import gc
import platform
import sys
from time import perf_counter

import numpy as np
import psutil
import torch

import cell_features
import common
import methods
import methods_dev
import reduction
import train
from model import DGCNNSeg, count_parameters
import run_benchmark_final as plan


def load_inputs(name, device):
    if name not in plan.MAIN:
        raise ValueError("Expected a formal v2 fixed graph cell7 checkpoint")
    cfg = plan.validate(name)
    budget = cfg["budget"]
    base = plan.read(train.STATS_PATH)
    features = plan.read(common.RESULTS_ROOT / plan.STATS[budget])
    if (features["budget"] != budget or features["split"] != "train" or
            tuple(features["names"]) != cell_features.DESCRIPTOR_NAMES):
        raise ValueError(f"Incompatible descriptor statistics for {budget}")
    for data, size in ((base, 4), (features, 7)):
        if (len(data["mean"]) != size or len(data["std"]) != size or
                not np.isfinite(data["mean"] + data["std"]).all() or min(data["std"]) <= 0):
            raise ValueError("Invalid normalisation statistics")
    weights = plan.TRAIN / name / "model.pth"
    model = DGCNNSeg(in_channels=cfg["input_channels"], k=cfg["k"], dynamic_graph=False)
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=True)
    if count_parameters(model) != cfg["parameters"]:
        raise ValueError(f"Parameter count mismatch for {name}")
    return cfg, base, features, model.to(device).eval()


@contextmanager
def timing_hooks():
    """Instrument just this single-threaded worker. Preserve the training modules.

    Only the final XYZ mapping uses 1-NN. QBL's internal feature-space
    assignments are unchanged. Soft propagation does its own inverse-distance
    search as in train_dev.evaluate. Subtimers are contained in reduction_ms.
    """
    original_xyz = reduction.xyz_mapping
    original_search = reduction.find_voxel_size
    parts = {}

    def nearest(points, representatives, device):
        start = perf_counter()
        answer = original_xyz(points, representatives, device, k=1)
        common.cuda_sync(device)
        parts["xyz_assignment_ms"] = 1000*(perf_counter()-start)
        return answer

    def search(*args, **kwargs):
        start = perf_counter()
        size = original_search(*args, **kwargs)
        parts["voxel_search_ms"] = 1000*(perf_counter()-start)
        return size

    try:
        reduction.xyz_mapping = nearest
        reduction.find_voxel_size = search
        yield parts
    finally:
        reduction.xyz_mapping = original_xyz
        reduction.find_voxel_size = original_search


def online_inputs(points, frame, cfg, base, features, device, parts):
    """Return the same 11 channels as evaluation, from one online reduction."""
    parts.clear()
    method, budget = cfg["method"], cfg["budget"]
    t0 = perf_counter()
    sal = reduction.compute_voxel_spectral_saliency(points[:, :3])
    t1 = perf_counter()
    if method in ("B0", "B1", "B2"):
        result = methods.run(method, points, budget, frame, device)
    else:
        qbl = methods_dev.P4_CONFIG if method == "P4" else methods.FORMAL_METHODS[method]["config"]
        # P1 disables saliency only in the reducer, not in the seventh feature.
        s = np.zeros_like(sal) if method == "P1" else sal
        result = reduction.reduce_qbl(points, budget, frame, device, qbl, saliency=s)
    reps, hard = result["representatives"], result["hard_assignment"]
    del result
    common.cuda_sync(device)
    t2 = perf_counter()
    desc = cell_features.cell_descriptors(points, reps, hard, sal)
    x = np.concatenate((train.normalise(reps, base), cell_features.standardise(desc, features)), axis=1)
    parts["saliency_ms"] = 1000*(t1-t0)
    parts["reduction_ms"] = 1000*(t2-t1)
    parts["cell7_normalisation_ms"] = 1000*(perf_counter()-t2)
    return reps, hard, x


def reset_peak(device):
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def finish_stage(device, start, row, stage):
    common.cuda_sync(device)
    row[stage+"_ms"] = 1000*(perf_counter()-start)
    if device.type == "cuda":
        row[stage+"_peak_allocated_mib"] = torch.cuda.max_memory_allocated(device) / 2**20
        row[stage+"_peak_reserved_mib"] = torch.cuda.max_memory_reserved(device) / 2**20


@torch.no_grad()
def run_frame(points, frame, loaded, device, parts):
    cfg, base, features, model = loaded
    n = len(points)
    row = dict(frame=frame, input_points=n, reduction_fraction=1-cfg["budget"]/n,
               xyz_assignment_ms=0., voxel_search_ms=0.)
    common.cuda_sync(device)
    reset_peak(device)
    start = perf_counter()
    reps, hard, x = online_inputs(points, frame, cfg, base, features, device, parts)
    finish_stage(device, start, row, "preprocessing")
    row.update(parts)
    if (x.shape != (cfg["budget"], 11) or hard.shape != (n,) or
            hard.min() < 0 or hard.max() >= len(x) or not np.isfinite(x).all()):
        raise ValueError(f"Invalid online inputs on frame {frame}")
    if ("xyz_assignment_ms" in parts) != (cfg["method"] not in ("P1", "P2")):
        raise ValueError("Unexpected assignment path")

    reset_peak(device)
    start = perf_counter()
    inputs = torch.from_numpy(x.astype(np.float32, copy=False)).T.unsqueeze(0).to(device)
    probs = torch.softmax(model(inputs)[0].T, dim=1)
    finish_stage(device, start, row, "inference")
    del inputs

    reset_peak(device)
    start = perf_counter()
    hard_labels = probs.argmax(dim=1).cpu().numpy()[hard]
    finish_stage(device, start, row, "hard")
    reset_peak(device)
    start = perf_counter()
    soft_labels = train.soft_propagate(points[:, :3], reps[:, :3], probs, device).cpu().numpy()
    finish_stage(device, start, row, "soft")
    if not torch.isfinite(probs).all().item():
        raise ValueError(f"Non-finite probabilities on frame {frame}")
    for tag, labels in (("hard", hard_labels), ("soft", soft_labels)):
        if labels.shape != (n,) or labels.min() < 0 or labels.max() >= common.NUMBER_OF_CLASSES:
            raise ValueError(f"Invalid {tag} predictions on frame {frame}")
        row["total_"+tag+"_ms"] = row["preprocessing_ms"] + row["inference_ms"] + row[tag+"_ms"]
    return row, hard_labels, soft_labels


def peak_summary(samples, tag, peak_rss):
    def peak(stage, kind):
        return max(r[f"{stage}_peak_{kind}_mib"] for r in samples)
    stages = ("preprocessing", "inference", tag)
    return dict(inference_peak_allocated_mib=peak("inference", "allocated"),
                pipeline_peak_allocated_mib=max(peak(s, "allocated") for s in stages),
                worker_peak_reserved_mib=max(peak(s, "reserved") for s in
                                             ("preprocessing", "inference", "hard", "soft")),
                worker_peak_wset_mib=peak_rss)


def measure(name):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; no fallback to CPU for reported results")
    device = torch.device("cuda:0")
    inputs_sha256 = plan.dependencies(name)
    loaded = load_inputs(name, device)
    cfg, _, _, model = loaded
    gpu = torch.cuda.get_device_properties(device)
    env = dict(gpu=gpu.name, vram_bytes=gpu.total_memory, torch=str(torch.__version__),
               cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
               numpy=np.__version__, python=platform.python_version(),
               system=platform.platform(), cpu=platform.processor(), threads=torch.get_num_threads())
    if cfg["device"] != gpu.name:
        raise RuntimeError(f"Expected {cfg['device']}, got {gpu.name}")
    samples = []
    gc.collect()
    torch.cuda.empty_cache()
    started = plan.now()
    with timing_hooks() as parts:
        for i, frame in enumerate(plan.FRAMES):
            # Raw scan in CPU memory. No labels, precomputed features or representatives.
            raw = common.sequence_path("08") / "velodyne" / f"{frame:06d}.bin"
            points = np.fromfile(raw, dtype=np.float32).reshape(-1, 4)
            row, _, _ = run_frame(points, frame, loaded, device, parts)
            if i < plan.WARMUP:
                continue
            samples.append(row)
            if len(samples) % 25 == 0:
                print(plan.now(), name, f"measured {len(samples)}/{plan.MEASURED}", flush=True)
    peak_rss = psutil.Process().memory_info().peak_wset / 2**20
    report = dict(
        schema=plan.SCHEMA, name=name, started=started, finished=plan.now(),
        environment=env, inputs_sha256=inputs_sha256, model_config=plan.JOBS[name],
        checkpoint_bytes=(plan.TRAIN/name/"model.pth").stat().st_size,
        parameters=count_parameters(model), sequence="08", batch_size=1,
        reduction_seed="frame index", warmup_frames=list(plan.FRAMES[:plan.WARMUP]),
        timed_frames=len(samples), raw_scan_disk_io_included=False,
        protocol="FP32; CUDA-synchronised wall time. Preprocessing includes saliency, "
                 "reduction and assignment, cell7 and normalisation. Inference includes "
                 "H2D, fixed graph forward and softmax. Both labels returned to CPU. "
                 "Hard and soft totals include their shared prefix once. Assignment and "
                 "voxel-search subtimers are nested. P1/P2 mapping is internal to reduction. "
                 "GPU allocated peaks are per path. Reserved memory is shared across paths "
                 "and includes PyTorch allocator caching. Working set is "
                 "the peak for this isolated worker, including loading, warmup and both paths.",
        mapping="feature space" if cfg["method"] in ("P1", "P2") else "XYZ 1-NN",
        miou_source="formal_v2 checkpoint evaluation, full 4071 frames (not timed subset)",
        miou_pct={t: 100*cfg["evaluation"][t]["mean_iou"] for t in ("hard", "soft")},
        peaks={t: peak_summary(samples, t, peak_rss) for t in ("hard", "soft")},
        latency={k: {q: val for q, val in plan.stats([r[k] for r in samples]).items()
                     if q != "pct_at_most_100ms" or k.startswith("total_")}
                 for k in samples[0] if k.endswith("_ms")},
        mean_reduction_fraction=float(np.mean([r["reduction_fraction"] for r in samples])),
        samples=samples)
    plan.check_report(report, name)
    return report


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in plan.MAIN:
        raise SystemExit("Use run_benchmark_final.py --after-pid PID or --run")
    name = sys.argv[1]
    plan.require_done()
    if plan.audit() or plan.report_path(name).exists():
        raise SystemExit("Incomplete queue or report already present")
    plan.atomic_json(plan.report_path(name), measure(name))
