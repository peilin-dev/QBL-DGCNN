"""Caches with cell statistics, stored in the v2/ folder.

The "formal cache" below is the earlier cache written by make_cache.py, which
has no cell statistics.

Each frame is saved as <root>/<budget>/<method>/<split>/<seq>/<frame>.npz with
  representatives float32 [M, 4]
  rep_labels      int16   [M]      majority label of the cell
  descriptors     float32 [M, 7]   cell statistics (cell_features.py)
  label_hist      uint16  [M, 19]  label counts of the cell (for soft labels)
  hard            uint16  [N]      point -> representative (devval / val only)
  saliency_s, reduction_s, assignment_s  float32 (0 when taken from the formal cache)

Splits
  train   sequences 00-07, 09-10, every 5th frame (the frames of the formal cache)
  devval  sequence 07, every frame (development validation, docs/experiments.md)
  val     sequence 08, every frame (final experiment only)

Where the formal cache (make_cache.py) already holds the frame of a method,
its representatives (and for val its hard assignment) are reused, so the v2
file describes exactly the same reduction. The assignment of train frames is
not stored there; it is recomputed as "nearest representative in xyz", which
is the rule of B0, B1, B2, P3 and P4 (P1 and P2 assign in feature space and
are refused). Otherwise the reduction is run with seed = frame index, as in
the formal cache.

Existing valid files are skipped, so the script can be stopped and resumed.
Nothing in the formal cache is modified.

Usage
  python make_cache_dev.py --split train  --methods B0 P3 --budget 4096 --device cpu
  python make_cache_dev.py --split devval --methods P3 P4 --budget 4096
  python make_cache_dev.py --feature-statistics --methods B0 P3 --budget 4096
"""

import argparse
import json
from datetime import datetime
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

import cell_features
import common
import make_cache
import methods_dev
import reduction

V2_CACHE_ROOT = common.CACHE_ROOT / "v2"
DEV_SEQUENCE = "07"
SPLITS = ("train", "devval", "val")
MAX_LABEL_MISMATCH = 0.005      # share of representatives per frame


def frames_of(split):
    if split == "train":
        return list(make_cache.frames_for("train", 5))
    if split == "devval":
        return [(DEV_SEQUENCE, f) for f in range(common.number_of_frames(DEV_SEQUENCE))]
    if split == "val":
        return list(make_cache.frames_for("val", 1))
    raise ValueError(split)


def v2_file(root, budget, method, split, seq, frame):
    return Path(root) / str(budget) / method / split / seq / f"{frame:06d}.npz"


def is_valid(path, budget, split):
    try:
        with np.load(path) as c:
            ok = (c["representatives"].shape == (budget, 4)
                  and c["descriptors"].shape == (budget, len(cell_features.DESCRIPTOR_NAMES))
                  and c["label_hist"].shape == (budget, common.NUMBER_OF_CLASSES)
                  and c["rep_labels"].shape == (budget,))
            if split != "train":
                ok = ok and int(c["hard"].max()) < budget
            return bool(ok)
    except Exception:
        return False


def build(method, budget, split, seq, frame, device, formal_root):
    """Return (payload, source, number of majority labels that differ from the formal cache)."""
    points, labels = common.read_frame(seq, frame)
    timing = {"saliency": 0.0, "reduction": 0.0, "assignment": 0.0}
    formal_labels, hard, source = None, None, "reduced"
    formal = (make_cache.cache_file(formal_root, budget, method, seq, frame)
              if split in ("train", "val") else None)
    if formal is not None and formal.exists():
        with np.load(formal) as c:
            reps = c["representatives"].astype(np.float32)
            formal_labels = c["rep_labels"].astype(np.int64)
            if "hard" in c.files:
                hard = c["hard"].astype(np.int64)
        if hard is None:
            if method not in methods_dev.XYZ_ASSIGNED:
                raise ValueError(f"{method}: the formal train cache has no assignment and "
                                 "it cannot be recomputed in xyz for this method")
            mapped, _, _ = reduction.xyz_mapping(points, reps, device, k=1)
            hard = mapped.cpu().numpy().astype(np.int64)
        source = "formal"
    else:
        result = methods_dev.run(method, points, budget, frame, device)
        reps, hard, timing = result["representatives"], result["hard_assignment"], result["timing"]
    if hard.shape[0] != points.shape[0]:
        raise ValueError(f"assignment does not match the scan: {method} {seq}/{frame:06d}")

    saliency = reduction.compute_voxel_spectral_saliency(points[:, :3])
    histogram = cell_features.label_histogram(labels, hard, budget)
    rep_labels = cell_features.majority_from_histogram(histogram)
    mismatch = 0
    if formal_labels is not None:
        mismatch = int((rep_labels != formal_labels).sum())
        if mismatch > MAX_LABEL_MISMATCH * budget:
            raise ValueError(f"{method} {seq}/{frame:06d}: {mismatch} majority labels differ "
                             "from the formal cache; the recomputed assignment is not the stored one")
        rep_labels = formal_labels          # keep exactly the labels of the formal cache
    payload = {
        "representatives": reps.astype(np.float32),
        "rep_labels": rep_labels.astype(np.int16),
        "descriptors": cell_features.cell_descriptors(points, reps, hard, saliency),
        "label_hist": np.minimum(histogram, 65535).astype(np.uint16),
        "saliency_s": np.float32(timing["saliency"]),
        "reduction_s": np.float32(timing["reduction"]),
        "assignment_s": np.float32(timing["assignment"]),
    }
    if split != "train":
        payload["hard"] = hard.astype(np.uint16)
    return payload, source, mismatch


def feature_statistics(root, budget, method_ids, stride=1):
    """Fixed constants for standardising the descriptors (one set for all methods).

    Uses every 10th train frame of the listed methods (with a debug stride:
    every frame of the strided list).
    """
    if cell_features.STATS_PATH.exists():
        print(f"{cell_features.STATS_PATH} already exists; it is not overwritten")
        return
    parts, used = [], {}
    step = 10 if stride == 1 else 1
    for method in method_ids:
        files = [v2_file(root, budget, method, "train", s, f)
                 for s, f in frames_of("train")[::stride]][::step]
        missing = [p for p in files if not p.exists()]
        if missing:
            raise FileNotFoundError(f"{len(missing)} v2 train caches of {method} missing, e.g. {missing[0]}")
        for path in files:
            with np.load(path) as c:
                parts.append(cell_features.compress(c["descriptors"]))
        used[method] = len(files)
    values = np.concatenate(parts).astype(np.float64)
    stats = {
        "names": list(cell_features.DESCRIPTOR_NAMES),
        "transform": "log(1 + x) on columns 1-3, then (x - mean) / std, clipped to +-5",
        "mean": values.mean(axis=0).tolist(),
        "std": (values.std(axis=0) + 1e-6).tolist(),
        "budget": budget, "frames_per_method": used, "split": "train",
        "created": datetime.now().isoformat(timespec="seconds"),
    }
    cell_features.STATS_PATH.parent.mkdir(parents=True, exist_ok=True)
    cell_features.STATS_PATH.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"saved {cell_features.STATS_PATH}")
    for name, mean, std in zip(stats["names"], stats["mean"], stats["std"]):
        print(f"  {name:<16} mean {mean:8.4f}  std {std:8.4f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=SPLITS)
    parser.add_argument("--methods", nargs="+", required=True)
    parser.add_argument("--budget", type=int, required=True)
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--cache-root", type=Path, default=V2_CACHE_ROOT)
    parser.add_argument("--formal-root", type=Path, default=make_cache.DEFAULT_CACHE_ROOT)
    parser.add_argument("--feature-statistics", action="store_true")
    parser.add_argument("--threads", type=int, default=None, help="CPU threads for torch")
    parser.add_argument("--limit", type=int, default=None, help="debug: first N frames")
    parser.add_argument("--stride", type=int, default=1, help="debug: every N-th frame of the split")
    parser.add_argument("--low-priority", action="store_true")
    args = parser.parse_args()
    if args.low_priority:
        import psutil
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    if args.threads:
        torch.set_num_threads(args.threads)
    unknown = [m for m in args.methods if m not in methods_dev.ALL_IDS]
    if unknown:
        raise ValueError(f"unknown methods {unknown}")
    if args.feature_statistics:
        cell_features.select_budget(args.budget)
        feature_statistics(args.cache_root, args.budget, args.methods, args.stride)
        return
    if not args.split:
        raise ValueError("--split is required")
    device = torch.device(args.device)

    frame_list = frames_of(args.split)[::args.stride]
    if args.limit:
        frame_list = frame_list[:args.limit]
    print(f"{args.split}: {len(frame_list)} frames, budget {args.budget}, methods {args.methods}, "
          f"device {args.device}", flush=True)

    for method in args.methods:
        counts = {"formal": 0, "reduced": 0, "skipped": 0}
        mismatches = 0
        start = perf_counter()
        for i, (seq, frame) in enumerate(frame_list):
            path = v2_file(args.cache_root, args.budget, method, args.split, seq, frame)
            if path.exists() and is_valid(path, args.budget, args.split):
                counts["skipped"] += 1
            else:
                payload, source, mismatch = build(method, args.budget, args.split, seq, frame,
                                                  device, args.formal_root)
                counts[source] += 1
                mismatches += mismatch
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_suffix(".tmp.npz")
                np.savez_compressed(tmp, **payload)
                tmp.replace(path)
            if i % 200 == 0:
                print(f"{method} {seq}/{frame:06d} ({i + 1}/{len(frame_list)}) "
                      f"{(perf_counter() - start) / 60:.1f} min", flush=True)
        manifest = {
            "split": args.split, "budget": args.budget, "frames": len(frame_list),
            "description": methods_dev.describe(method), "written": counts,
            "majority_labels_differing_from_formal_cache": mismatches,
            "complete": bool(args.stride == 1 and not args.limit),
            "device": args.device, "finished": datetime.now().isoformat(timespec="seconds"),
        }
        out = args.cache_root / str(args.budget) / method / args.split / "manifest.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print(f"{method} {args.split} done in {(perf_counter() - start) / 60:.1f} min: {counts}, "
              f"label mismatches {mismatches}", flush=True)


if __name__ == "__main__":
    main()
