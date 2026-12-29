"""Generate reduction caches for the formal experiments.

Train split : sequences 00-07, 09-10, every 5th frame (--stride 5)
Val split   : sequence 08, every frame (--stride 1)

Each frame is saved as <cache_root>/<budget>/<method>/<seq>/<frame>.npz with
  representatives float32 [M, 4]
  rep_labels      int16   [M]   majority label of the mapped original points
  hard            uint16  [N]   (val split only) original point -> representative
  saliency_s, reduction_s, assignment_s  float32

Existing valid files are skipped, so the script can be stopped and resumed.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

import common
import methods

DEFAULT_CACHE_ROOT = common.CACHE_ROOT / "formal"


def frames_for(split, stride):
    sequences = common.TRAIN_SEQUENCES if split == "train" else common.VALIDATION_SEQUENCES
    for seq in sequences:
        for frame in range(0, common.number_of_frames(seq), stride):
            yield seq, frame


def cache_file(root, budget, method, seq, frame):
    return root / str(budget) / method / seq / f"{frame:06d}.npz"


def is_valid(path, budget, split):
    try:
        with np.load(path) as c:
            ok = c["representatives"].shape == (budget, 4)
            if split == "val":
                ok = ok and c["hard"].max() < budget
            return bool(ok)
    except Exception:
        return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["train", "val"], required=True)
    parser.add_argument("--methods", nargs="+", required=True)
    parser.add_argument("--budget", type=int, required=True)
    parser.add_argument("--stride", type=int, default=None)
    parser.add_argument("--cache-root", type=Path, default=DEFAULT_CACHE_ROOT)
    parser.add_argument("--limit", type=int, default=None, help="debug: first N frames")
    args = parser.parse_args()
    stride = args.stride or (5 if args.split == "train" else 1)
    device = torch.device("cuda")

    frame_list = list(frames_for(args.split, stride))
    if args.limit:
        frame_list = frame_list[:args.limit]
    print(f"{args.split}: {len(frame_list)} frames, budget {args.budget}, "
          f"methods {args.methods}", flush=True)

    for method_id in args.methods:
        manifest = {"split": args.split, "stride": stride, "budget": args.budget,
                    "description": methods.describe(method_id), "records": []}
        start_all = perf_counter()
        for i, (seq, frame) in enumerate(frame_list):
            path = cache_file(args.cache_root, args.budget, method_id, seq, frame)
            if path.exists() and is_valid(path, args.budget, args.split):
                continue
            points, labels = common.read_frame(seq, frame)
            r = methods.run(method_id, points, args.budget, frame, device)
            rep_labels = common.majority_labels(labels, r["hard_assignment"], args.budget)
            payload = {
                "representatives": r["representatives"],
                "rep_labels": rep_labels.astype(np.int16),
                "saliency_s": np.float32(r["timing"]["saliency"]),
                "reduction_s": np.float32(r["timing"]["reduction"]),
                "assignment_s": np.float32(r["timing"]["assignment"]),
            }
            if args.split == "val":
                payload["hard"] = r["hard_assignment"].astype(np.uint16)
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, **payload)
            tmp.replace(path)
            if i % 200 == 0:
                elapsed = perf_counter() - start_all
                print(f"{method_id} {seq}/{frame:06d} ({i + 1}/{len(frame_list)}) "
                      f"{elapsed / 60:.1f} min", flush=True)

        # timing summary over all cached frames of this method
        times = []
        for seq, frame in frame_list:
            with np.load(cache_file(args.cache_root, args.budget, method_id, seq, frame)) as c:
                times.append(float(c["saliency_s"] + c["reduction_s"] + c["assignment_s"]))
        manifest["frames"] = len(frame_list)
        manifest["cache_time_median_s"] = float(np.median(times))
        out = args.cache_root / str(args.budget) / method_id / f"manifest_{args.split}.json"
        out.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print(f"{method_id} done: median {manifest['cache_time_median_s']:.3f} s/frame", flush=True)


if __name__ == "__main__":
    main()
