"""Recover the majority-label propagation confusion matrix from cached counts.
Unused all-zero rows correspond to ignored or empty cells, and rows hold ground
truth. Runs on CPU from cached label histograms without reading raw scan files.
"""

import sys
import os
import json
import time
import csv
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np

P = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(P))
import common

D = common.RESULTS_ROOT / "retention"
root = common.RESULTS_ROOT / "formal_v2"
cache = common.CACHE_ROOT / "v2"
archive = D / "majority"
archive.mkdir(parents=True, exist_ok=True)
means = []


def audit(method, budget, n=4071):
    path = root / f"{method}_{budget}_cell7_ce_hardlab_ep20_fixed_seed0" / "metrics.json"
    data = json.loads(path.read_text(encoding="utf-8"))["evaluation"]
    target = np.asarray(data["hard_confusion"]).sum(1)
    assert len(target) == 19 and target.sum() == 476757723
    cf = np.zeros((19, 19), np.int64)
    max_count = mixed = nvalid = ties = different = 0
    base = cache / str(budget) / method / "val" / "08"
    for f in range(n):
        with np.load(base / f"{f:06d}.npz", allow_pickle=False) as scan:
            h = scan["label_hist"]
            lbl = scan["rep_labels"]
        assert h.shape == (budget, 19) and h.dtype == np.uint16
        max_count = max(max_count, int(h.max()))
        assert max_count < 65535
        majority = h.argmax(1)
        nonzero = h > 0
        count = nonzero.sum(1)
        valid = count > 0
        mixed += int((count > 1).sum())
        nvalid += int(valid.sum())
        ties += int(((h == h.max(1, keepdims=True)).sum(1)[valid] > 1).sum())
        different += int((np.where(valid, majority, -1) != lbl).sum())
        # Transpose is intentional. Each row is an observed label.
        np.add.at(cf.T, majority, h)
    if n == 4071:
        assert np.array_equal(cf.sum(1), target)
    diag = cf.diagonal()
    union = cf.sum(0) + cf.sum(1) - diag
    iou = np.divide(diag, union, out=np.full(19, np.nan), where=union > 0)
    return dict(
        method=method,
        budget=budget,
        frames=n,
        points=int(cf.sum()),
        majority_miou_pct=100 * np.nanmean(iou),
        majority_oa_pct=100 * diag.sum() / cf.sum(),
        mixed_pct_of_labelled_cells=100 * mixed / nvalid,
        mixed=mixed,
        nonempty=nvalid,
        largest_cell_class_count=max_count,
        ties=ties,
        stored_label_mismatches=different,
        confusion=cf.tolist(),
        class_iou=dict(zip(data["hard"]["class_iou"], iou.tolist())),
    )


if __name__ == "__main__":
    t = time.perf_counter()
    if len(sys.argv) > 1:
        print(list(audit("P4", 4096, int(sys.argv[1])).items())[:-2], time.perf_counter() - t)
        raise SystemExit
    for b in [2048, 4096]:
        for m in "B0 B1 B2 P1 P2 P3 P4".split():
            dest = archive / f"{m}_{b}.json"
            row = audit(m, b)
            tmp = dest.with_suffix(".tmp")
            tmp.write_text(json.dumps(row, indent=2), encoding="utf-8")
            tmp.replace(dest)
            means.append({k: v for k, v in row.items() if k not in ("confusion", "class_iou")})
            print(
                f"{time.perf_counter()-t:.1f}s",
                m,
                b,
                round(row["majority_miou_pct"], 3),
                round(row["majority_oa_pct"], 3),
                row["stored_label_mismatches"],
                flush=True,
            )
    with (D / "majority.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=means[0].keys())
        writer.writeheader()
        writer.writerows(means)
