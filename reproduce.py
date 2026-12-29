"""Prepare and run the thesis v2 experiments from a clean checkout."""
import argparse
from datetime import datetime
import os
import subprocess
import sys

import run_benchmark_final as protocol


def selected(args):
    for name, cfg in protocol.JOBS.items():
        if args.method and args.method != cfg["method"]:
            continue
        if args.budget and args.budget != cfg["budget"]:
            continue
        if args.main_only and name not in protocol.MAIN:
            continue
        if args.seed is not None and args.seed != cfg["seed"]:
            continue
        yield name, cfg


def cache_tasks(jobs):
    """Fit descriptor scaling on B0 and P3, even for a single-method study."""
    for budget in sorted({cfg["budget"] for cfg in jobs.values()}, reverse=True):
        methods = {cfg["method"] for cfg in jobs.values() if cfg["budget"] == budget}
        for split in ("train", "val"):
            needed = methods | {"B0", "P3"} if split == "train" else methods
            yield ["make_cache_final.py", "--budget", str(budget), "--split", split,
                   "--methods", *sorted(needed)]
        yield ["make_cache_final.py", "--budget", str(budget), "--feature-statistics",
               "--methods", "B0", "P3"]


def train_task(cfg):
    cmd = ["train_dev.py", "--split", "final", "--method", cfg["method"],
           "--budget", str(cfg["budget"]), "--seed", str(cfg["seed"]),
           "--features", cfg["features"]]
    if cfg["graph"] == "fixed":
        cmd.append("--fixed-graph")
    return cmd


def record(message):
    line = f"{datetime.now().isoformat(timespec='seconds')} {message}"
    print(line, flush=True)
    protocol.QUEUE.parent.mkdir(exist_ok=True)
    with protocol.QUEUE.open("a", encoding="utf-8") as stream:
        print(line, file=stream)


def run(cmd):
    record("RUN " + " ".join(cmd))
    subprocess.run([sys.executable, "-u", *cmd], cwd=protocol.ROOT, check=True)


def preflight():
    import torch
    import common
    import make_cache_dev

    for split, expected in (("train", 3834), ("val", 4071)):
        frames = make_cache_dev.frames_of(split)
        if len(frames) != expected:
            raise SystemExit(f"{split}: expected {expected} scans, found {len(frames)}")
        for seq, frame in frames:
            for folder, suffix in (("velodyne", "bin"), ("labels", "label")):
                file = common.sequence_path(seq) / folder / f"{frame:06d}.{suffix}"
                if not file.is_file():
                    raise SystemExit(f"Missing input: {file}")
    if not torch.cuda.is_available():
        raise SystemExit("Formal jobs require CUDA. For a CPU check, run python smoke_test.py.")


def verify_inputs(jobs):
    import make_cache_dev
    for budget in {cfg["budget"] for cfg in jobs.values()}:
        stats = protocol.ROOT / "results" / protocol.STATS[budget]
        if not stats.exists():
            raise SystemExit(f"Missing {stats.name}. Run the prepare step first.")
        data = protocol.read(stats)
        if data.get("budget") != budget or data.get("frames_per_method") != {"B0": 384, "P3": 384}:
            raise SystemExit(f"Incompatible descriptor statistics: {stats}")
        for method in {c["method"] for c in jobs.values() if c["budget"] == budget}:
            for split, expected in (("train", 3834), ("val", 4071)):
                path = make_cache_dev.V2_CACHE_ROOT / str(budget) / method / split / "manifest.json"
                manifest = protocol.read(path) if path.is_file() else {}
                if not manifest.get("complete") or manifest.get("frames") != expected:
                    raise SystemExit(f"Missing or partial cache: {path}. Run prepare first.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "prepare", "train"))
    parser.add_argument("--method", choices=protocol.METHODS)
    parser.add_argument("--budget", type=int, choices=protocol.BUDGETS)
    parser.add_argument("--seed", type=int, choices=protocol.SEEDS)
    parser.add_argument("--main-only", action="store_true")
    args = parser.parse_args()
    jobs = dict(selected(args))
    print(f"{len(jobs)} model configurations, {sum(n in protocol.MAIN for n in jobs)} main")
    if args.action == "plan":
        for task in cache_tasks(jobs):
            print("python", *task)
        print("First training command: python", *train_task(next(iter(jobs.values()))))
        return

    # Keep relative environment paths consistent across subprocesses.
    for key in ("SEMANTICKITTI_ROOT", "QBL_CACHE_ROOT"):
        if os.environ.get(key):
            os.environ[key] = os.path.abspath(os.path.expanduser(os.environ[key]))
    if "QBL_FEATURE_STATS" in os.environ:
        raise SystemExit("Unset QBL_FEATURE_STATS. The queue selects the file by point budget.")
    preflight()
    if args.action == "prepare":
        for task in cache_tasks(jobs):
            run(task)
        verify_inputs(jobs)
        record("CACHES VERIFIED")
        return

    verify_inputs(jobs)
    full = len(jobs) == len(protocol.JOBS)
    record("FINAL QUEUE START" if full else "SUBSET START")
    for name, cfg in jobs.items():
        if (protocol.TRAIN / name / "metrics.json").exists():
            protocol.validate(name)
            print(f"Verified existing run: {name}")
            continue
        run(train_task(cfg))
        protocol.validate(name)
    record("FINAL QUEUE DONE" if full else "SUBSET DONE")


if __name__ == "__main__":
    main()
