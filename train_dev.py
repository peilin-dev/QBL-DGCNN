"""Training script for the reported comparison and the development runs
(see docs/experiments.md). train.py is the earlier script and writes to
results/formal/.

With the default switches this script does what train.py does. Every change
is a separate switch:

  --features xyzr | cell6 | cell7   extra input channels: cell statistics
  --loss ce | ce+lovasz             add the Lovasz-softmax term
  --soft-labels                     label distribution of each cell as target
  --epochs N                        length of the cosine schedule
  --split dev | final               dev  : train on the training sequences
                                           except 07, evaluate on all of 07
                                    final: train on all training sequences,
                                           evaluate on sequence 08

Outputs: results/dev/<name>/ (dev) or results/formal_v2/<name>/ (final), with
metrics.json (configuration, both confusion matrices, loss history) and
model.pth. A finished run is not repeated. Runs with a debug option or on the
CPU are written to results/dev_debug/ instead.

Usage
  python train_dev.py --method P3 --budget 4096 --seed 0
  python train_dev.py --method P3 --budget 4096 --seed 0 --features cell7 --loss ce+lovasz
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

import cell_features
import common
import losses
import make_cache
import make_cache_dev
import train
from model import DGCNNSeg, count_parameters

NC = common.NUMBER_OF_CLASSES


def augment_with_scale(points):
    """The random draws of train.augment in the same order; also returns the scale."""
    points = points.copy()
    angle = np.random.uniform(0.0, 2.0 * np.pi)
    c, s = np.cos(angle), np.sin(angle)
    points[:, :2] = points[:, :2] @ np.array([[c, -s], [s, c]], np.float32).T
    if np.random.rand() < 0.5:
        points[:, 1] = -points[:, 1]
    scale = np.random.uniform(0.95, 1.05)
    points[:, :3] *= scale
    points[:, :3] += np.clip(np.random.normal(0.0, 0.01, (points.shape[0], 3)), -0.05, 0.05)
    return points, float(scale)


def resolve(args, split, seq, frame, needs_v2):
    """v2 cache file; for plain inputs the formal cache holds the same data."""
    path = make_cache_dev.v2_file(args.cache_root, args.budget, args.method, split, seq, frame)
    if path.exists() or needs_v2 or split == "devval":
        return path
    return make_cache.cache_file(args.formal_root, args.budget, args.method, seq, frame)


class CachedSet(Dataset):
    def __init__(self, files, stats, feature_stats, n_desc, soft_labels, augment=True):
        self.files = files
        self.stats = stats
        self.feature_stats = feature_stats
        self.n_desc = n_desc
        self.soft_labels = soft_labels
        self.augment = augment

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        with np.load(self.files[index]) as c:
            points = c["representatives"].astype(np.float32)
            labels = c["rep_labels"].astype(np.int64)
            desc = c["descriptors"][:, :self.n_desc].astype(np.float32) if self.n_desc else None
            hist = c["label_hist"].astype(np.float32) if self.soft_labels else None
        scale = 1.0
        if self.augment:
            if desc is None:
                points = train.augment(points)          # same as train.py
            else:
                points, scale = augment_with_scale(points)
        x = train.normalise(points, self.stats)
        if desc is not None:
            x = np.concatenate(
                [x, cell_features.standardise(desc, self.feature_stats, scale)], axis=1)
        item = [torch.from_numpy(x.astype(np.float32)), torch.from_numpy(labels)]
        if hist is not None:
            total = hist.sum(axis=1, keepdims=True)
            item.append(torch.from_numpy(
                np.divide(hist, total, out=np.zeros_like(hist), where=total > 0)))
        return tuple(item)


@torch.no_grad()
def evaluate(model, frames, files, stats, feature_stats, n_desc, device):
    model.eval()
    hard_conf = np.zeros((NC, NC), np.int64)
    soft_conf = np.zeros((NC, NC), np.int64)
    for (seq, frame), path in zip(frames, files):
        points, labels = common.read_frame(seq, frame)
        with np.load(path) as c:
            reps = c["representatives"].astype(np.float32)
            hard = c["hard"].astype(np.int64)
            desc = c["descriptors"][:, :n_desc].astype(np.float32) if n_desc else None
        x = train.normalise(reps, stats)
        if desc is not None:
            x = np.concatenate([x, cell_features.standardise(desc, feature_stats)], axis=1)
        x = torch.from_numpy(x.astype(np.float32)).T.unsqueeze(0).to(device)
        probs = torch.softmax(model(x)[0].T, dim=1)
        rep_pred = probs.argmax(dim=1).cpu().numpy()
        common.update_confusion(hard_conf, rep_pred[hard], labels)
        soft = train.soft_propagate(points[:, :3], reps[:, :3], probs, device).cpu().numpy()
        common.update_confusion(soft_conf, soft, labels)
    return {"frames": len(frames),
            "hard": common.metrics_from_confusion(hard_conf),
            "soft": common.metrics_from_confusion(soft_conf),
            "hard_confusion": hard_conf.tolist(),
            "soft_confusion": soft_conf.tolist()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", required=True)
    parser.add_argument("--budget", type=int, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--split", choices=["dev", "final"], default="dev")
    parser.add_argument("--features", choices=list(cell_features.FEATURE_SETS), default="xyzr")
    parser.add_argument("--loss", choices=["ce", "ce+lovasz"], default="ce")
    parser.add_argument("--lovasz-weight", type=float, default=1.0)
    parser.add_argument("--soft-labels", action="store_true")
    parser.add_argument("--fixed-graph", action="store_true", help="ablation A1")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--k", type=int, default=16)
    parser.add_argument("--cache-root", type=Path, default=make_cache_dev.V2_CACHE_ROOT)
    parser.add_argument("--formal-root", type=Path, default=make_cache.DEFAULT_CACHE_ROOT)
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--debug-stride", type=int, default=1,
                        help="debug: every N-th frame of the train and evaluation lists")
    parser.add_argument("--stop-after-epochs", type=int, default=None, help="debug")
    parser.add_argument("--max-train-batches", type=int, default=None, help="debug")
    parser.add_argument("--train-limit", type=int, default=None, help="debug: first N frames")
    parser.add_argument("--val-limit", type=int, default=None, help="debug")
    parser.add_argument("--tag", default="")
    args = parser.parse_args()

    n_desc = cell_features.FEATURE_SETS[args.features]
    graph = "fixed" if args.fixed_graph else "dynamic"
    name = (f"{args.method}_{args.budget}_{args.features}_{args.loss.replace('+', '-')}_"
            f"{'softlab' if args.soft_labels else 'hardlab'}_ep{args.epochs}_{graph}_"
            f"seed{args.seed}{args.tag}")
    is_debug = bool(args.max_train_batches or args.val_limit or args.train_limit
                    or args.stop_after_epochs or args.debug_stride != 1
                    or args.device == "cpu")
    # debug runs never share a folder with real runs
    folder = "dev_debug" if is_debug else ("dev" if args.split == "dev" else "formal_v2")
    out_dir = common.RESULTS_ROOT / folder / name
    if (out_dir / "metrics.json").exists() and (out_dir / "model.pth").is_file():
        print(f"{name}: already finished, nothing to do", flush=True)
        return

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)
    stats = train.training_statistics()
    cell_features.select_budget(args.budget)
    feature_stats = cell_features.load_statistics() if n_desc else None
    if n_desc and (feature_stats["budget"] != args.budget or
                   tuple(feature_stats["names"]) != cell_features.DESCRIPTOR_NAMES):
        raise ValueError("Descriptor statistics do not match this point budget or channel order.")
    needs_v2 = bool(n_desc or args.soft_labels)

    every = list(make_cache.frames_for("train", 5))[::args.debug_stride]
    if args.split == "dev":
        train_frames = [f for f in every if f[0] != make_cache_dev.DEV_SEQUENCE]
        eval_split = "devval"
    else:
        train_frames = every
        eval_split = "val"
    eval_frames = make_cache_dev.frames_of(eval_split)[::args.debug_stride]
    if args.train_limit:
        train_frames = train_frames[:args.train_limit]
    if args.val_limit:
        eval_frames = eval_frames[:args.val_limit]
    train_files = [resolve(args, "train", s, f, needs_v2) for s, f in train_frames]
    eval_files = [resolve(args, eval_split, s, f, bool(n_desc)) for s, f in eval_frames]
    for label, files in (("training", train_files), ("evaluation", eval_files)):
        missing = [p for p in files if not p.exists()]
        if missing:
            raise FileNotFoundError(f"{len(missing)} {label} caches missing, e.g. {missing[0]}")
    out_dir.mkdir(parents=True, exist_ok=True)

    dataset = CachedSet(train_files, stats, feature_stats, n_desc, args.soft_labels)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True,
                        num_workers=args.workers, drop_last=True,
                        worker_init_fn=train.worker_init,
                        generator=torch.Generator().manual_seed(args.seed),
                        persistent_workers=args.workers > 0)
    model = DGCNNSeg(in_channels=4 + n_desc, k=args.k,
                     dynamic_graph=not args.fixed_graph).to(device)
    class_weights = torch.tensor(stats["class_weights"], dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=class_weights, ignore_index=common.IGNORE_LABEL)
    optimiser = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=args.epochs)
    use_lovasz = args.loss == "ce+lovasz"

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    history = []
    start = perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        total, total_ce, batches = 0.0, 0.0, 0
        for batch in loader:
            points = batch[0].permute(0, 2, 1).to(device, non_blocking=True)
            labels = batch[1].to(device, non_blocking=True)
            optimiser.zero_grad(set_to_none=True)
            logits = model(points)                                  # [B, 19, M]
            if args.soft_labels:
                target = batch[2].to(device, non_blocking=True).reshape(-1, NC)
                ce = losses.soft_cross_entropy(
                    logits.permute(0, 2, 1).reshape(-1, NC), target, class_weights)
            else:
                ce = criterion(logits, labels)                      # as in train.py
            loss = ce
            if use_lovasz:
                flat = logits.permute(0, 2, 1).reshape(-1, NC)
                y = labels.reshape(-1)
                valid = y >= 0
                loss = ce + args.lovasz_weight * losses.lovasz_softmax(
                    flat[valid].softmax(dim=1), y[valid])
            loss.backward()
            optimiser.step()
            total += loss.item()
            total_ce += ce.item()
            batches += 1
            if args.max_train_batches and batches >= args.max_train_batches:
                break
        scheduler.step()
        history.append({"epoch": epoch, "train_loss": total / max(batches, 1),
                        "train_ce": total_ce / max(batches, 1),
                        "elapsed_min": (perf_counter() - start) / 60})
        print(f"{name} epoch {epoch}/{args.epochs} loss {total / max(batches, 1):.4f} "
              f"ce {total_ce / max(batches, 1):.4f} {(perf_counter() - start) / 60:.1f} min",
              flush=True)
        if args.stop_after_epochs and epoch >= args.stop_after_epochs:
            break
    train_seconds = perf_counter() - start
    peak_mb = torch.cuda.max_memory_allocated() / 1024 ** 2 if device.type == "cuda" else None
    torch.save(model.state_dict(), out_dir / "model.pth")

    evaluation = evaluate(model, eval_frames, eval_files, stats, feature_stats, n_desc, device)
    result = {
        "name": name, "split": args.split, "evaluated_on": eval_split,
        "method": args.method, "budget": args.budget, "seed": args.seed, "graph": graph,
        "features": args.features, "input_channels": 4 + n_desc,
        "loss": args.loss, "lovasz_weight": args.lovasz_weight if use_lovasz else None,
        "soft_labels": bool(args.soft_labels),
        "epochs": args.epochs, "epochs_run": len(history), "batch_size": args.batch_size,
        "lr": args.lr, "k": args.k, "parameters": count_parameters(model),
        "train_frames": len(dataset), "train_seconds": train_seconds,
        "peak_train_memory_mb": peak_mb, "history": history, "evaluation": evaluation,
        "device": (torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"),
        "torch": torch.__version__,
        "debug": is_debug,
    }
    (out_dir / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"{name}: hard mIoU {evaluation['hard']['mean_iou']:.4f} "
          f"soft mIoU {evaluation['soft']['mean_iou']:.4f}", flush=True)


if __name__ == "__main__":
    main()
