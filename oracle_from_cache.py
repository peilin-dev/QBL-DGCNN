"""Earlier diagnostic for the caches of make_cache.py. The reported comparison
uses analysis/check_retention.py.

Oracle scores on the validation split, computed from the reduction caches.

Oracle labelling (same rule as oracle_study.py): every representative takes the
majority label of the original points mapped to it (stored in the cache as
rep_labels); that label is propagated back through the cached hard assignment
and scored on the full scan. No network is involved, so the result measures
only what reduction + hard propagation can keep (the "reduction mapping loss"
of the error decomposition).

Extra descriptive statistics per method:
  - share of representatives whose mapped points are all unlabelled
  - share of representatives per horizontal-range band and per class
  - oracle accuracy and mIoU per range band
  - reconstruction error (point -> its representative, metres)

CPU only. Reads the caches and the dataset, writes
  results/oracle_val08/<budget>.json and <budget>.csv

Usage
  python oracle_from_cache.py --budget 4096
  python oracle_from_cache.py --budget 2048 --methods B0 B1 B2 P1
"""

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path
from time import perf_counter

import numpy as np

import common
from make_cache import DEFAULT_CACHE_ROOT, cache_file

BAND_EDGES = (10.0, 20.0, 30.0, 50.0)          # horizontal range, metres
BAND_NAMES = ("0-10", "10-20", "20-30", "30-50", "50+")
NB = len(BAND_NAMES)
NC = common.NUMBER_OF_CLASSES


def new_state():
    return {
        "confusion": np.zeros((NC, NC), np.int64), "missed": 0,
        "band_confusion": np.zeros((NB, NC, NC), np.int64),
        "band_missed": np.zeros(NB, np.int64),
        "band_error_sum": np.zeros(NB, np.float64),
        "frame_error": [],
        "rep_band": np.zeros(NB, np.int64),
        "rep_band_unlabelled": np.zeros(NB, np.int64),
        "rep_class": np.zeros(NC, np.int64),
    }


def clean(value):
    """JSON has no NaN; use None."""
    if value is None or np.isnan(value):
        return None
    return float(value)


def band_metrics(confusion, missed):
    if confusion.sum() + missed == 0:
        return {"oracle_accuracy": None, "oracle_miou": None, "evaluated_classes": 0}
    m = common.metrics_from_confusion(confusion, missed)
    return {"oracle_accuracy": clean(m["accuracy"]), "oracle_miou": clean(m["mean_iou"]),
            "evaluated_classes": m["evaluated_classes"]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--budget", type=int, required=True)
    parser.add_argument("--methods", nargs="+", default=["B0", "B1", "B2", "P1", "P2", "P3"])
    parser.add_argument("--cache-root", type=Path, default=DEFAULT_CACHE_ROOT)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--limit", type=int, default=None, help="debug: first N frames")
    parser.add_argument("--tag", default=None, help="output name (default: the budget)")
    parser.add_argument("--low-priority", action="store_true",
                        help="run below normal priority (other jobs are running)")
    args = parser.parse_args()
    if args.low_priority:
        import psutil
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)

    frames = [(seq, f) for seq in common.VALIDATION_SEQUENCES
              for f in range(0, common.number_of_frames(seq), args.stride)]
    if args.limit:
        frames = frames[:args.limit]
    print(f"budget {args.budget}, methods {args.methods}, {len(frames)} frames", flush=True)

    state = {m: new_state() for m in args.methods}
    points_all = np.zeros(NB, np.int64)
    points_labelled = np.zeros(NB, np.int64)
    class_points = np.zeros(NC, np.int64)
    start = perf_counter()

    for i, (seq, frame) in enumerate(frames):
        points, labels = common.read_frame(seq, frame)
        xyz = points[:, :3]
        band = np.digitize(np.hypot(xyz[:, 0], xyz[:, 1]), BAND_EDGES)
        labelled = labels >= 0
        points_all += np.bincount(band, minlength=NB)
        points_labelled += np.bincount(band[labelled], minlength=NB)
        class_points += np.bincount(labels[labelled], minlength=NC)

        for m in args.methods:
            with np.load(cache_file(args.cache_root, args.budget, m, seq, frame)) as c:
                reps = c["representatives"]
                rep_labels = c["rep_labels"].astype(np.int64)
                hard = c["hard"].astype(np.int64)
            if hard.shape[0] != labels.shape[0] or reps.shape[0] != args.budget:
                raise ValueError(f"cache does not match the scan: {m} {seq}/{frame:06d}")
            st = state[m]
            pred = rep_labels[hard]
            st["missed"] += common.update_confusion(st["confusion"], pred, labels)
            ok = labelled & (pred >= 0)
            code = (band[ok] * NC + labels[ok]) * NC + pred[ok]
            st["band_confusion"] += np.bincount(
                code, minlength=NB * NC * NC).reshape(NB, NC, NC)
            st["band_missed"] += np.bincount(band[labelled & (pred < 0)], minlength=NB)
            error = np.linalg.norm(xyz - reps[hard, :3], axis=1)
            st["frame_error"].append(float(error.mean()))
            st["band_error_sum"] += np.bincount(band, weights=error, minlength=NB)
            rep_band = np.digitize(np.hypot(reps[:, 0], reps[:, 1]), BAND_EDGES)
            st["rep_band"] += np.bincount(rep_band, minlength=NB)
            st["rep_band_unlabelled"] += np.bincount(rep_band[rep_labels < 0], minlength=NB)
            st["rep_class"] += np.bincount(rep_labels[rep_labels >= 0], minlength=NC)

        if i % 200 == 0:
            print(f"{seq}/{frame:06d} ({i + 1}/{len(frames)}) "
                  f"{(perf_counter() - start) / 60:.1f} min", flush=True)

    n_frames = len(frames)
    results, rows = [], []
    for m in args.methods:
        st = state[m]
        # the band tables must add up to the overall confusion matrix
        assert (st["band_confusion"].sum(axis=0) == st["confusion"]).all()
        assert int(st["band_missed"].sum()) == st["missed"]
        overall = common.metrics_from_confusion(st["confusion"], st["missed"])
        rep_total = int(st["rep_band"].sum())
        bands = {}
        for b, name in enumerate(BAND_NAMES):
            bands[name] = {
                **band_metrics(st["band_confusion"][b], int(st["band_missed"][b])),
                "point_share": float(points_all[b] / points_all.sum()),
                "labelled_point_share": float(points_labelled[b] / points_labelled.sum()),
                "representative_share": float(st["rep_band"][b] / rep_total),
                "unlabelled_share_of_representatives_in_band": (
                    float(st["rep_band_unlabelled"][b] / st["rep_band"][b])
                    if st["rep_band"][b] else None),
                "mean_error_m": (
                    float(st["band_error_sum"][b] / points_all[b]) if points_all[b] else None),
            }
        record = {
            "method": m, "budget": args.budget, "frames": n_frames,
            "oracle_accuracy": overall["accuracy"],
            "oracle_miou": overall["mean_iou"],
            "evaluated_classes": overall["evaluated_classes"],
            "missed_point_share": float(st["missed"] / points_labelled.sum()),
            "unlabelled_representative_share":
                float(st["rep_band_unlabelled"].sum() / rep_total),
            "reconstruction_error_m": float(np.mean(st["frame_error"])),
        }
        results.append({
            **record,
            "class_iou": overall["class_iou"],
            "representatives_per_frame_by_class": {
                common.CLASS_NAMES[c]: float(st["rep_class"][c] / n_frames) for c in range(NC)},
            "bands": bands,
            "confusion": st["confusion"].tolist(),
            "missed": int(st["missed"]),
        })
        rows.append({
            **record,
            **{f"iou_{k}": v for k, v in overall["class_iou"].items()},
            **{f"miou_{name}": bands[name]["oracle_miou"] for name in BAND_NAMES},
            **{f"rep_share_{name}": bands[name]["representative_share"] for name in BAND_NAMES},
        })

    meta = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "budget": args.budget, "sequences": list(common.VALIDATION_SEQUENCES),
        "stride": args.stride, "frames": n_frames, "methods": args.methods,
        "cache_root": str(args.cache_root), "band_edges_m": list(BAND_EDGES),
        "labelled_points": int(points_labelled.sum()), "all_points": int(points_all.sum()),
        "point_share_by_band": {
            n: float(points_all[b] / points_all.sum()) for b, n in enumerate(BAND_NAMES)},
        "labelled_point_share_by_band": {
            n: float(points_labelled[b] / points_labelled.sum())
            for b, n in enumerate(BAND_NAMES)},
        "labelled_point_share_by_class": {
            common.CLASS_NAMES[c]: float(class_points[c] / class_points.sum())
            for c in range(NC)},
        "numpy": np.__version__,
    }
    out_dir = common.RESULTS_ROOT / "oracle_val08"
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = args.tag or str(args.budget)
    out_json = out_dir / f"{tag}.json"
    out_json.write_text(json.dumps({"meta": meta, "results": results}, indent=2),
                        encoding="utf-8")
    with (out_dir / f"{tag}.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print(f"done in {(perf_counter() - start) / 60:.1f} min -> {out_json}")
    print(f"{'method':<7}{'acc':>8}{'mIoU':>8}{'unlab.reps':>12}{'error m':>9}")
    for r in results:
        print(f"{r['method']:<7}{r['oracle_accuracy']:>8.4f}{r['oracle_miou']:>8.4f}"
              f"{r['unlabelled_representative_share']:>12.4f}{r['reconstruction_error_m']:>9.3f}")


if __name__ == "__main__":
    main()
