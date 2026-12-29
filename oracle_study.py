"""Oracle study of reduction variants (no DGCNN training).

Oracle labelling: every representative takes the majority label of the
original points mapped to it; that label is propagated back through the hard
assignment and scored on the full scan. This measures how much semantic
information the reduction keeps, independent of network training.

Tuning uses training-sequence frames only (default: sequence 00 frames
100-119, the pilot validation frames). Sequence 08 is never used here.

Usage
  python oracle_study.py --tag round1 --variants random voxel fps qbl_orig ...
Outputs results/oracle_study/<tag>.json and .csv
"""

import argparse
import csv
import json
from time import perf_counter

import numpy as np
import torch

import common
import reduction
from reduction import QBLConfig

ORIG = QBLConfig()

# One change at a time relative to the original QBL (ORIG).
VARIANTS = {
    "qbl_orig": ORIG,
    # a: assignment rule / medoid output
    "a_xyz_assign": ORIG.with_(final_assign="xyz"),
    "a_medoid": ORIG.with_(output="medoid"),
    # f: feature scaling
    "f_iso_r1": ORIG.with_(feature_mode="isotropic", remission_weight=1.0),
    "f_iso_r01": ORIG.with_(feature_mode="isotropic", remission_weight=0.1),
    "f_iso_r0": ORIG.with_(feature_mode="isotropic", remission_weight=0.0),
    # b: initialisation
    "b_voxel_init": ORIG.with_(init="voxel"),
    "b_fps_init": ORIG.with_(init="fps"),
    # g: lattice topology
    "g_spatial_lattice": ORIG.with_(lattice_order="spatial"),
    # c: assignment hardness and lattice schedule
    "c1_hard_no_lattice": ORIG.with_(top_r=1, lattice0=0.0),
    "c2_anneal_to_hard": ORIG.with_(t1=0.01, lattice1=0.0),
    "c3_no_lattice": ORIG.with_(lattice0=0.0),
    # d: spectral weight
    "d_alpha0": ORIG.with_(alpha=0.0),
    "d_alpha5": ORIG.with_(alpha=5.0),
}


def register_combinations():
    """Round-2 combinations chosen from the single-change round-1 results.

    Round 1 showed the largest single gains from isotropic xyz scaling without
    remission (f_iso_r0), xyz final assignment and medoid output; hard
    assignment without lattice also helped. Medoid output implies xyz
    assignment in reduce_qbl, so the combinations use medoid.
    The ctrl_* variants run zero QBL iterations: they measure whether QBL
    refinement adds anything beyond its initialisation.
    """
    iso0 = dict(feature_mode="isotropic", remission_weight=0.0)
    m = dict(output="medoid", **iso0)
    hard = dict(top_r=1, lattice0=0.0)
    anneal = dict(t1=0.01, lattice1=0.0)
    VARIANTS.update({
        "e1_iso0_xyz": ORIG.with_(final_assign="xyz", **iso0),
        "e2_iso0_medoid": ORIG.with_(**m),
        "e3_iso0_medoid_hard": ORIG.with_(**m, **hard),
        "e4_iso0_medoid_anneal": ORIG.with_(**m, **anneal),
        "e5_iso0_medoid_voxel": ORIG.with_(init="voxel", **m),
        "e6_iso0_medoid_voxel_hard": ORIG.with_(init="voxel", **m, **hard),
        "e7_iso0_medoid_fps": ORIG.with_(init="fps", **m),
        "e8_iso0_medoid_fps_hard": ORIG.with_(init="fps", **m, **hard),
        "e9_iso0_medoid_voxel_spatial_anneal": ORIG.with_(
            init="voxel", lattice_order="spatial", **m, **anneal),
        "e10_iso0_medoid_fps_spatial_anneal": ORIG.with_(
            init="fps", lattice_order="spatial", **m, **anneal),
        "e11_iso01_medoid_voxel_hard": ORIG.with_(
            init="voxel", output="medoid", feature_mode="isotropic",
            remission_weight=0.1, **hard),
        "ctrl_voxel_iter0_medoid": ORIG.with_(init="voxel", iterations=0, **m),
        "ctrl_fps_iter0_medoid": ORIG.with_(init="fps", iterations=0, **m),
        # Round 3: spectral term removed from the two best round-2 configs
        "e6_alpha0": ORIG.with_(init="voxel", alpha=0.0, **m, **hard),
        "e8_alpha0": ORIG.with_(init="fps", alpha=0.0, **m, **hard),
    })


register_combinations()


def run_method(name, points, budget, seed, device, saliency, saliency_seconds):
    if name in reduction.METHODS:
        return reduction.METHODS[name](points, budget, seed, device)
    config = VARIANTS[name]
    result = reduction.reduce_qbl(points, budget, seed, device, config, saliency)
    result["timing"]["saliency"] = saliency_seconds
    return result


def summarise(values):
    values = np.asarray(values)
    return {
        "median": float(np.median(values)),
        "p95": float(np.percentile(values, 95)),
        "mean": float(values.mean()),
    }


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", required=True)
    parser.add_argument("--variants", nargs="+", required=True)
    parser.add_argument("--budgets", nargs="+", type=int, default=[2048, 4096])
    parser.add_argument("--sequence", default="00")
    parser.add_argument("--frames", nargs="+", type=int,
                        default=list(range(100, 120)))
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.sequence in common.VALIDATION_SEQUENCES:
        raise ValueError("Tuning must not use the validation sequence")
    for name in args.variants:
        if name not in reduction.METHODS and name not in VARIANTS:
            raise ValueError(f"Unknown variant {name}")

    device = torch.device("cuda")
    out_dir = common.RESULTS_ROOT / "oracle_study"
    out_dir.mkdir(parents=True, exist_ok=True)

    state = {
        (b, v): {"confusion": np.zeros((19, 19), np.int64), "missed": 0,
                 "error": [], "total": [], "saliency": [], "reduction": [],
                 "assignment": []}
        for b in args.budgets for v in args.variants
    }

    # Warm-up pass on the first frame (not recorded)
    points, _ = common.read_frame(args.sequence, args.frames[0])
    sal = reduction.compute_voxel_spectral_saliency(points[:, :3])
    for b in args.budgets:
        for v in args.variants:
            run_method(v, points, b, args.seed, device, sal, 0.0)

    for frame in args.frames:
        points, labels = common.read_frame(args.sequence, frame)
        start = perf_counter()
        sal = reduction.compute_voxel_spectral_saliency(points[:, :3])
        sal_seconds = perf_counter() - start
        for b in args.budgets:
            for v in args.variants:
                seed = args.seed + frame
                r = run_method(v, points, b, seed, device, sal, sal_seconds)
                reps, assign = r["representatives"], r["hard_assignment"]
                rep_labels = common.majority_labels(labels, assign, b)
                st = state[(b, v)]
                st["missed"] += common.update_confusion(
                    st["confusion"], rep_labels[assign], labels)
                st["error"].append(float(np.linalg.norm(
                    points[:, :3] - reps[assign, :3], axis=1).mean()))
                t = r["timing"]
                uses_saliency = v in VARIANTS and (
                    VARIANTS[v].alpha > 0 or VARIANTS[v].init == "saliency")
                sal_t = t["saliency"] if uses_saliency else 0.0
                st["saliency"].append(sal_t)
                st["reduction"].append(t["reduction"])
                st["assignment"].append(t["assignment"])
                st["total"].append(sal_t + t["reduction"] + t["assignment"])
        print(f"frame {frame:06d} done", flush=True)

    rows, full = [], []
    for b in args.budgets:
        for v in args.variants:
            st = state[(b, v)]
            m = common.metrics_from_confusion(st["confusion"], st["missed"])
            record = {
                "variant": v, "budget": b,
                "oracle_miou": m["mean_iou"], "oracle_accuracy": m["accuracy"],
                "evaluated_classes": m["evaluated_classes"],
                "reconstruction_error_m": float(np.mean(st["error"])),
                "time_total_median_s": summarise(st["total"])["median"],
                "time_total_p95_s": summarise(st["total"])["p95"],
                "time_saliency_median_s": summarise(st["saliency"])["median"],
                "time_reduction_median_s": summarise(st["reduction"])["median"],
                "time_assignment_median_s": summarise(st["assignment"])["median"],
            }
            rows.append(record)
            full.append({**record, "class_iou": m["class_iou"],
                         "config": VARIANTS[v].as_dict() if v in VARIANTS else None})

    meta = {"tag": args.tag, "sequence": args.sequence, "frames": args.frames,
            "seed": args.seed, "gpu": torch.cuda.get_device_name(0),
            "torch": torch.__version__}
    (out_dir / f"{args.tag}.json").write_text(
        json.dumps({"meta": meta, "results": full}, indent=2), encoding="utf-8")
    with (out_dir / f"{args.tag}.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    for r in rows:
        print(f"{r['budget']:>4} {r['variant']:<36} mIoU {r['oracle_miou']:.4f} "
              f"acc {r['oracle_accuracy']:.4f} err {r['reconstruction_error_m']:.3f} m "
              f"t {r['time_total_median_s']*1000:.0f} ms")


if __name__ == "__main__":
    main()
