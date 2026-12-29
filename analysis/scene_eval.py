"""Recompute the examples for Figures 4.3 and 4.4. Read the existing validation caches.
This one-frame CPU diagnostic does not change the reported sequence metrics or timing.
"""

import os
import sys
import json
import hashlib
import csv
from pathlib import Path

P = Path(__file__).resolve().parents[1]
D = P / "results" / "scenes"
D.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(P))
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np
import torch

torch.set_num_threads(2)
import benchmark_final as b
import make_cache_dev as c

dev = torch.device("cpu")
seq = "08"
m = 2048
target = dict(truck=3, person=5, pole=17)
assert all(b.common.CLASS_NAMES[v] == k for k, v in target.items())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read_csv(p):
    return list(csv.DictReader(p.open(encoding="utf-8-sig")))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


root = b.common.sequence_path(seq)
timings = read_csv(P / "results" / "benchmark_final_v1" / "per_frame.csv")
idx = sorted(set(int(x["frame"]) for x in timings))
assert len(idx) == 200
select = []
for frame in idx:
    lbl = np.fromfile(root / "labels" / f"{frame:06d}.label", dtype=np.uint32)
    lab = b.common._LEARNING_MAP[lbl & 65535]
    counts = {key: int((lab == i).sum()) for key, i in target.items()}
    select.append(dict(frame=frame, **counts))
write_csv(D / "class_selection.csv", select)
frames = [x["frame"] for x in select if min(x[k] for k in target) >= 100]
assert frames == [3971], frames
f = frames[0]
pts, gt = b.common.read_frame(seq, f)
assert len(gt) == len(pts) == 122519
selected_labels = np.fromfile(root / "labels" / f"{f:06d}.label", dtype=np.uint32)
ids = selected_labels >> 16
assert np.array_equal(gt, b.common._LEARNING_MAP[selected_labels & 65535])
info = {
    "sequence": seq,
    "frame": f,
    "device": "cpu",
    "points": len(gt),
    "valid": int((gt >= 0).sum()),
    "budget": m,
    "torch": str(torch.__version__),
    "inputs": {},
}
out = dict(pts=pts, gt=gt, instance=ids)
rows = []
for method in ["B0", "B2", "P2", "P4"]:
    file = c.v2_file(c.V2_CACHE_ROOT, m, method, "val", seq, f)
    with np.load(file) as z:
        r, d, h = z["representatives"], z["descriptors"], z["hard"].astype(np.int64)
        hist = b.cell_features.label_histogram(gt, h, m)
        assert np.array_equal(hist, z["label_hist"])
        maj = b.cell_features.majority_from_histogram(hist)
        assert np.array_equal(maj, z["rep_labels"])
    info["inputs"][method] = {"cache_sha256": sha(file)}
    for k, t in [("rep", r), ("map", h), ("hist", hist), ("majority", maj)]:
        out[method + "_" + k] = t
    for seed in range(3):
        name = f"{method}_{m}_cell7_ce_hardlab_ep20_fixed_seed{seed}"
        cfg, stats, fs, net = b.load_inputs(name, dev)
        info["inputs"][method][name] = sha(P / "results" / "formal_v2" / name / "model.pth")
        x = torch.from_numpy(
            np.concatenate(
                [b.train.normalise(r, stats), b.cell_features.standardise(d, fs)], axis=1
            )
        ).T.unsqueeze(0)
        assert x.shape == (1, 11, m)
        with torch.no_grad():
            y = net(x)[0].T.softmax(1)
            hard = y.argmax(1).numpy()[h]
            soft = b.train.soft_propagate(pts[:, :3], r[:, :3], y, dev).numpy()
        for rule, pred in [("hard", hard), ("soft", soft)]:
            out[f"{method}_{seed}_{rule}"] = pred.astype(np.int8)
            assert len(pred) == len(gt) and pred.min() >= 0 and pred.max() < 19
            for cls, ci in target.items():
                mask = gt == ci
                rows.append(
                    dict(
                        method=method,
                        seed=seed,
                        rule=rule,
                        label=cls,
                        points=int(mask.sum()),
                        cells=int(np.unique(h[mask]).size),
                        majority_count=int((maj == ci).sum()),
                        majority_correct=int((maj[h][mask] == ci).sum()),
                        correct=int((pred[mask] == ci).sum()),
                        false_positive=int(((gt >= 0) & ~mask & (pred == ci)).sum()),
                    )
                )
        print(method, seed, "checked", flush=True)
np.savez_compressed(D / "scene3971.npz", **out)
write_csv(D / "scene_classes.csv", rows)
(D / "scene_inputs.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
print("complete", info["valid"])
