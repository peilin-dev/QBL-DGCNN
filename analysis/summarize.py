"""Verify v2 scores against the confusion matrices and print a CSV to stdout."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean, stdev
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import run_benchmark_final as plan


def miou(matrix):
    if len(matrix) != 19 or any(len(row) != 19 for row in matrix):
        raise ValueError("Expected a 19 x 19 confusion matrix")
    scores = []
    for i, row in enumerate(matrix):
        union = sum(row) + sum(other[i] for other in matrix) - row[i]
        if union:
            scores.append(row[i] / union)
    if len(scores) != 19:
        raise ValueError("Expected 19 scored classes on the full validation sequence")
    return mean(scores)


def summarize(folder):
    groups = {}
    for name, cfg in plan.JOBS.items():
        path = folder / name / "metrics.json"
        if not path.exists():
            continue
        data = json.loads(path.read_bytes())
        if any(data.get(k) != v for k, v in cfg.items()) or data["evaluation"]["frames"] != 4071:
            raise ValueError(f"Unexpected configuration or incomplete evaluation in {path}")
        evaluation = data["evaluation"]
        for propagation in ("hard", "soft"):
            score = miou(evaluation[propagation + "_confusion"])
            if not math.isclose(score, evaluation[propagation]["mean_iou"], abs_tol=1e-10):
                raise ValueError(f"Inconsistent {propagation} mIoU in {path}")
            key = (cfg["budget"], cfg["method"], cfg["features"], cfg["graph"], propagation)
            groups.setdefault(key, {})[cfg["seed"]] = score * 100
    if not groups:
        raise SystemExit(f"No completed v2 evaluations in {folder}")
    for key, scores in sorted(groups.items()):
        yield (*key, *(scores.get(i, "") for i in plan.SEEDS), len(scores),
               mean(scores.values()), stdev(scores.values()) if len(scores) > 1 else "")


def paired_gains(rows):
    """Gain from the seven cell statistics, paired by method, budget, seed and propagation."""
    seeds = {row[:5]: row[5:8] for row in rows}
    for (budget, method, features, graph, propagation), scores in seeds.items():
        if features != "cell7" or graph != "fixed":
            continue
        plain = seeds.get((budget, method, "xyzr", "fixed", propagation), ("",) * 3)
        for seed, with_stats, without in zip(plan.SEEDS, scores, plain):
            if with_stats != "" and without != "":
                yield budget, method, propagation, seed, without, with_stats, with_stats - without


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=plan.TRAIN, help="Directory of v2 run folders")
    parser.add_argument("--pairs", action="store_true",
                        help="List the paired gains from the cell statistics instead")
    args = parser.parse_args()
    rows = list(summarize(args.root))
    output = csv.writer(sys.stdout, lineterminator="\n")
    if args.pairs:
        pairs = list(paired_gains(rows))
        output.writerow(["budget", "method", "propagation", "seed",
                         "xyzr_pct", "cell7_pct", "gain_points"])
        output.writerows(pairs)
        gains = [pair[-1] for pair in pairs]
        if gains:
            print(f"{sum(g > 0 for g in gains)} of {len(gains)} pairs improve, "
                  f"min {min(gains):.2f}, max {max(gains):.2f}, mean {mean(gains):.2f}",
                  file=sys.stderr)
        sys.exit()
    output.writerow(["budget", "method", "features", "graph", "propagation",
                     "seed0_pct", "seed1_pct", "seed2_pct", "n_seeds", "mean_pct", "sd_pct"])
    output.writerows(rows)
