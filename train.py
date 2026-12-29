"""Train DGCNN on cached representatives and evaluate on the full scans of
sequence 08.

Training protocol:
  * the same DGCNN, optimiser, schedule and augmentation for every method
  * class-weighted cross entropy (weights fixed from the training split)
  * inputs normalised with fixed statistics from the training split
  * augmentation (rotation about z, left-right flip, scaling, jitter) is applied
    to the cached representatives, because running QBL online every epoch is
    too slow on the available GPU
  * a fixed number of epochs; the final-epoch model is evaluated (no checkpoint
    selection on the validation sequence)

Evaluation: predictions on representatives are propagated to every original
point of every frame of sequence 08 by
  hard : the stored hard assignment of the method
  soft : inverse-distance weighting of class probabilities of the 4 nearest
         representatives in xyz (ablation A2)

Usage
  python train.py --method B0 --budget 4096 --seed 0 [--fixed-graph]
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

import common
import make_cache
from model import DGCNNSeg, count_parameters

STATS_PATH = common.RESULTS_ROOT / "train_statistics.json"


# --------------------------------------------------------------------------
# Fixed statistics from the training split
# --------------------------------------------------------------------------

def training_statistics(sample_stride=50):
    if STATS_PATH.exists():
        return json.loads(STATS_PATH.read_text(encoding="utf-8"))
    frames = list(make_cache.frames_for("train", 5))[::sample_stride // 5]
    sums = np.zeros(4)
    squares = np.zeros(4)
    count = 0
    class_counts = np.zeros(common.NUMBER_OF_CLASSES, np.int64)
    for seq, frame in frames:
        points, labels = common.read_frame(seq, frame)
        p = points.astype(np.float64)
        sums += p.sum(axis=0)
        squares += (p * p).sum(axis=0)
        count += p.shape[0]
        valid = labels >= 0
        class_counts += np.bincount(labels[valid], minlength=common.NUMBER_OF_CLASSES)
    mean = sums / count
    std = np.sqrt(squares / count - mean * mean)
    freq = class_counts / class_counts.sum()
    weights = np.where(freq > 0, 1.0 / np.sqrt(np.maximum(freq, 1e-12)), 0.0)
    weights = weights / weights[freq > 0].mean()
    stats = {"frames_used": len(frames), "points_used": int(count),
             "mean": mean.tolist(), "std": std.tolist(),
             "class_counts": class_counts.tolist(), "class_weights": weights.tolist(),
             "weighting": "1/sqrt(frequency), normalised to mean 1"}
    STATS_PATH.parent.mkdir(parents=True, exist_ok=True)
    STATS_PATH.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


def normalise(points, stats):
    """x, y, z share one isotropic scale so the layer-1 kNN graph stays metric
    (per-axis scaling would stretch z by ~14x); remission is standardised."""
    mean = np.asarray(stats["mean"], np.float32)
    std = np.asarray(stats["std"], np.float32)
    xyz_scale = float(np.sqrt(np.mean(std[:3] ** 2)))
    scale = np.array([xyz_scale, xyz_scale, xyz_scale, std[3]], np.float32)
    return (points - mean) / scale


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------

class CachedTrainSet(Dataset):
    def __init__(self, cache_root, budget, method, stats, augment=True, limit=None):
        self.files = [make_cache.cache_file(cache_root, budget, method, s, f)
                      for s, f in make_cache.frames_for("train", 5)]
        if limit:
            self.files = self.files[:limit]
        missing = [f for f in self.files if not f.exists()]
        if missing:
            raise FileNotFoundError(f"{len(missing)} training caches missing, e.g. {missing[0]}")
        self.stats = stats
        self.augment = augment

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        with np.load(self.files[index]) as c:
            points = c["representatives"].astype(np.float32)
            labels = c["rep_labels"].astype(np.int64)
        if self.augment:
            points = augment(points)
        return torch.from_numpy(normalise(points, self.stats)), torch.from_numpy(labels)


def augment(points):
    points = points.copy()
    angle = np.random.uniform(0.0, 2.0 * np.pi)
    c, s = np.cos(angle), np.sin(angle)
    xy = points[:, :2] @ np.array([[c, -s], [s, c]], np.float32).T
    points[:, :2] = xy
    if np.random.rand() < 0.5:
        points[:, 1] = -points[:, 1]
    points[:, :3] *= np.random.uniform(0.95, 1.05)
    points[:, :3] += np.clip(np.random.normal(0.0, 0.01, (points.shape[0], 3)), -0.05, 0.05)
    return points


def worker_init(worker_id):
    np.random.seed((torch.initial_seed() + worker_id) % 2**32)


# --------------------------------------------------------------------------
# Evaluation on full scans
# --------------------------------------------------------------------------

def soft_propagate(points_xyz, reps_xyz, probabilities, device, k=4):
    q = torch.as_tensor(points_xyz, device=device)
    r = torch.as_tensor(reps_xyz, device=device)
    preds = []
    for start in range(0, q.shape[0], 16384):
        d = torch.cdist(q[start:start + 16384], r)
        dist, idx = d.topk(k, dim=1, largest=False)
        w = 1.0 / dist.clamp_min(1e-3)
        w = w / w.sum(dim=1, keepdim=True)
        preds.append((probabilities[idx] * w[..., None]).sum(dim=1).argmax(dim=1))
    return torch.cat(preds)


@torch.no_grad()
def evaluate_full(model, cache_root, budget, method, stats, device, limit=None):
    model.eval()
    hard_conf = np.zeros((19, 19), np.int64)
    soft_conf = np.zeros((19, 19), np.int64)
    frames = list(make_cache.frames_for("val", 1))
    if limit:
        frames = frames[:limit]
    for seq, frame in frames:
        points, labels = common.read_frame(seq, frame)
        with np.load(make_cache.cache_file(cache_root, budget, method, seq, frame)) as c:
            reps = c["representatives"].astype(np.float32)
            hard = c["hard"].astype(np.int64)
        x = torch.from_numpy(normalise(reps, stats)).T.unsqueeze(0).to(device)
        probs = torch.softmax(model(x)[0].T, dim=1)
        rep_pred = probs.argmax(dim=1).cpu().numpy()
        common.update_confusion(hard_conf, rep_pred[hard], labels)
        soft = soft_propagate(points[:, :3], reps[:, :3], probs, device).cpu().numpy()
        common.update_confusion(soft_conf, soft, labels)
    return {"frames": len(frames),
            "hard": common.metrics_from_confusion(hard_conf),
            "soft": common.metrics_from_confusion(soft_conf),
            "hard_confusion": hard_conf.tolist()}


# --------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", required=True)
    parser.add_argument("--budget", type=int, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--fixed-graph", action="store_true", help="ablation A1")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--k", type=int, default=16)
    parser.add_argument("--cache-root", type=Path, default=make_cache.DEFAULT_CACHE_ROOT)
    parser.add_argument("--max-train-batches", type=int, default=None, help="debug")
    parser.add_argument("--train-limit", type=int, default=None, help="debug: first N frames")
    parser.add_argument("--val-limit", type=int, default=None, help="debug")
    parser.add_argument("--tag", default="")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda")
    stats = training_statistics()

    graph = "fixed" if args.fixed_graph else "dynamic"
    name = f"{args.method}_{args.budget}_{graph}_seed{args.seed}{args.tag}"
    out_dir = common.RESULTS_ROOT / "formal" / name
    out_dir.mkdir(parents=True, exist_ok=True)

    dataset = CachedTrainSet(args.cache_root, args.budget, args.method, stats,
                             limit=args.train_limit)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True,
                        num_workers=2, drop_last=True, worker_init_fn=worker_init,
                        generator=torch.Generator().manual_seed(args.seed),
                        persistent_workers=True)
    model = DGCNNSeg(k=args.k, dynamic_graph=not args.fixed_graph).to(device)
    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(stats["class_weights"], dtype=torch.float32, device=device),
        ignore_index=common.IGNORE_LABEL)
    optimiser = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=args.epochs)

    torch.cuda.reset_peak_memory_stats()
    history = []
    start = perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        total, batches = 0.0, 0
        for points, labels in loader:
            points = points.permute(0, 2, 1).to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimiser.zero_grad(set_to_none=True)
            loss = criterion(model(points), labels)
            loss.backward()
            optimiser.step()
            total += loss.item()
            batches += 1
            if args.max_train_batches and batches >= args.max_train_batches:
                break
        scheduler.step()
        history.append({"epoch": epoch, "train_loss": total / max(batches, 1),
                        "elapsed_min": (perf_counter() - start) / 60})
        print(f"{name} epoch {epoch}/{args.epochs} loss {total / max(batches, 1):.4f} "
              f"{(perf_counter() - start) / 60:.1f} min", flush=True)
    train_seconds = perf_counter() - start
    peak_train_mb = torch.cuda.max_memory_allocated() / 1024**2
    torch.save(model.state_dict(), out_dir / "model.pth")

    evaluation = evaluate_full(model, args.cache_root, args.budget, args.method,
                               stats, device, args.val_limit)
    result = {
        "method": args.method, "budget": args.budget, "seed": args.seed,
        "graph": graph, "epochs": args.epochs, "batch_size": args.batch_size,
        "lr": args.lr, "k": args.k, "parameters": count_parameters(model),
        "train_frames": len(dataset), "train_seconds": train_seconds,
        "peak_train_memory_mb": peak_train_mb, "history": history,
        "evaluation": evaluation, "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "debug": bool(args.max_train_batches or args.val_limit or args.train_limit),
    }
    (out_dir / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"{name}: hard mIoU {evaluation['hard']['mean_iou']:.4f} "
          f"soft mIoU {evaluation['soft']['mean_iou']:.4f}", flush=True)


if __name__ == "__main__":
    main()
