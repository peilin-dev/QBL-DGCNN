"""Time the 42 main models once the full training queue has finished.

Run with the project environment. --check is read-only. --after-pid waits for a
specific live queue. --run resumes a finished queue's benchmark after a reboot.
No torch imports, CUDA calls or training-log polling while the trainer runs.
"""
import argparse
import csv
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
import traceback

import psutil

ROOT = Path(__file__).resolve().parent
TRAIN = ROOT / "results" / "formal_v2"
OUT = ROOT / "results" / "benchmark_final_v1"
LOG = ROOT / "logs" / "benchmark_final.log"
QUEUE = ROOT / "logs" / "final_progress.log"
METHODS = ("B0", "B1", "B2", "P1", "P2", "P3", "P4")
BUDGETS = (2048, 4096)
SEEDS = (0, 1, 2)
WARMUP, MEASURED = 10, 200
FRAMES = tuple(range(0, 4071, 4071 // (WARMUP + MEASURED)))[:WARMUP + MEASURED]
STATS = {2048: "feature_statistics_2048.json", 4096: "feature_statistics.json"}
SCHEMA = "formal_v2_batch1_cell7_v1"


def plan():
    # Exact Cartesian products from run_final.ps1, never count arbitrary folders.
    for features, graph in (("cell7", "fixed"), ("xyzr", "fixed"),
                            ("cell7", "dynamic"), ("xyzr", "dynamic")):
        group = ("P4",) if (features, graph) == ("xyzr", "dynamic") else METHODS
        for seed in SEEDS:
            for budget in BUDGETS:
                for method in group:
                    name = f"{method}_{budget}_{features}_ce_hardlab_ep20_{graph}_seed{seed}"
                    yield name, dict(name=name, method=method, budget=budget, seed=seed,
                                     features=features, graph=graph, split="final",
                                     epochs=20, epochs_run=20, evaluated_on="val",
                                     input_channels=11 if features == "cell7" else 4,
                                     train_frames=3834, k=16, debug=False,
                                     soft_labels=False, loss="ce")


JOBS = dict(plan())
MAIN = [n for n, c in JOBS.items() if c["features"] == "cell7" and c["graph"] == "fixed"]


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dependencies(name):
    budget = JOBS[name]["budget"]
    return {str(p.relative_to(ROOT)): digest(p) for p in
            (TRAIN/name/"model.pth", TRAIN/name/"metrics.json",
             ROOT/"results"/"train_statistics.json", ROOT/"results"/STATS[budget],
             *(ROOT/f for f in ("benchmark_final.py", "run_benchmark_final.py",
                                "cell_features.py", "methods.py", "methods_dev.py",
                                "model.py", "reduction.py", "train.py", "common.py")))}


def commit(tmp, path):
    # On Windows a short-lived read handle (e.g. a status check) may block replace.
    for i in range(8):
        try:
            tmp.replace(path)
            return
        except PermissionError:
            if i == 7:
                raise
            time.sleep(.2)


def atomic_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=1),
                   encoding="utf-8")
    commit(tmp, path)


def log(message):
    with LOG.open("a", encoding="utf-8") as f:
        print(now(), message, file=f, flush=True)


def status(state, **kw):
    atomic_json(OUT/"status.json", dict(state=state, updated=now(), pid=os.getpid(), **kw))


def validate(name, root=TRAIN):
    folder = root/name
    d = read(folder/"metrics.json")
    if (folder/"model.pth").stat().st_size <= 0:
        raise ValueError("empty model " + name)
    for key, expected in JOBS[name].items():
        if d.get(key) != expected:
            raise ValueError(f"{name} has {key}={d.get(key)!r}, expected {expected!r}")
    e = d["evaluation"]
    if e["frames"] != 4071 or any(e[t]["evaluated_classes"] != 19 or
            not 0 <= e[t]["mean_iou"] <= 1 for t in ("hard", "soft")):
        raise ValueError("incomplete evaluation " + name)
    return d


def audit(root=TRAIN):
    missing = []
    for name in JOBS:
        try:
            validate(name, root)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            missing.append(f"{name}: {exc}")
    return missing


def script_args(proc):
    return {Path(a).name.lower() for a in proc.cmdline()[1:] if a.lower().endswith((".py", ".ps1"))}


def competing():
    busy = []
    targets = {"run_final.ps1", "train_dev.py", "train.py", "make_cache.py",
               "make_cache_dev.py", "make_cache_final.py", "benchmark.py",
               "benchmark_final.py"}
    if os.name != "nt":
        # Portable status check. The reported memory benchmark requires Windows.
        for proc in psutil.process_iter():
            try:
                if proc.pid != os.getpid() and targets.intersection(script_args(proc)):
                    busy.append(proc.pid)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
        return busy
    # Enumerating executable paths for thousands of unrelated processes is slow.
    pids = subprocess.check_output(
        ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command",
         "Get-Process -Name python,pythonw,powershell,pwsh -ErrorAction SilentlyContinue | "
         "Select-Object -ExpandProperty Id; exit 0"],
        creationflags=subprocess.CREATE_NO_WINDOW, timeout=60)
    for pid in map(int, pids.split()):
        if pid == os.getpid():
            continue
        try:
            p = psutil.Process(pid)
            if targets.intersection(script_args(p)):
                busy.append(p.pid)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return busy


def require_done(path=QUEUE, since=None):
    rows = path.read_text(encoding="utf-8-sig").strip().splitlines()
    if not rows or not rows[-1].endswith(" FINAL QUEUE DONE"):
        raise RuntimeError("Training paused, interrupted or missing FINAL QUEUE DONE")
    start = next((r for r in reversed(rows) if r.endswith(" FINAL QUEUE START")), None)
    if not start or (since is not None and datetime.fromisoformat(start.split()[0]).timestamp() < since - 2):
        raise RuntimeError("Stale queue completion marker")
    return rows[-1]


def ready(since=None):
    marker = require_done(since=since)
    missing = audit()
    if missing:
        raise RuntimeError(f"{len(missing)} incomplete runs: {missing[:3]}")
    busy = competing()
    if busy:
        raise RuntimeError(f"Other training/benchmark process present: {busy}")
    return marker


def wait_for_runner(pid):
    proc = psutil.Process(pid)
    if proc.name().lower() not in ("powershell.exe", "pwsh.exe") or "run_final.ps1" not in script_args(proc):
        raise RuntimeError(f"PID {pid} is not run_final.ps1")
    started = proc.create_time()
    log(f"WAIT runner={pid} created={datetime.fromtimestamp(started)}; no GPU work until queue exits")
    while proc.is_running():
        status("waiting", training_pid=pid, training_started=started, groups=len(MAIN))
        time.sleep(15)
    log(f"QUEUE EXIT pid={pid}; checking completion, artifacts and active processes")
    return started


def report_path(name):
    return OUT/"groups"/(name+".json")


def check_report(report, name):
    if (report["name"] != name or report["schema"] != SCHEMA or
            report["inputs_sha256"] != dependencies(name) or
            report["warmup_frames"] != list(FRAMES[:WARMUP]) or
            [r["frame"] for r in report["samples"]] != list(FRAMES[WARMUP:])):
        raise ValueError("Incompatible or incomplete measurement: " + name)
    for r in report["samples"]:
        for k, v in r.items():
            if not math.isfinite(v) or v < 0:
                raise ValueError(f"Bad sample {name}: {k}")
        if r["inference_peak_allocated_mib"] <= 0:
            raise ValueError("Missing GPU measurement: " + name)
        for t in ("hard", "soft"):
            total = r["preprocessing_ms"] + r["inference_ms"] + r[t+"_ms"]
            if not math.isclose(total, r["total_"+t+"_ms"]):
                raise ValueError("Unexpected total: " + name)


def write_csv(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    commit(tmp, path)


def stats(values):
    # Linear interpolation, equivalent to numpy.percentile(..., 95).
    v = sorted(values)
    x = (len(v)-1) * .95
    p95 = v[int(x)] + (x-int(x)) * (v[math.ceil(x)]-v[int(x)])
    return dict(mean_ms=statistics.mean(v), median_ms=statistics.median(v), p95_ms=p95,
                pct_at_most_100ms=100*sum(y <= 100 for y in v)/len(v))


def timing_columns(rows, tag):
    columns = stats([r["total_"+tag+"_ms"] for r in rows])
    for stage, label in (("preprocessing", "pre"), ("inference", "inference"), (tag, "propagation")):
        for key, value in stats([r[stage+"_ms"] for r in rows]).items():
            if key.endswith("_ms"):
                columns[label+"_"+key] = value
    return columns


def summarise(reports):
    per_seed, grouped, samples = [], [], []
    for name, report in reports.items():
        c = JOBS[name]
        for r in report["samples"]:
            samples.append(dict(name=name, method=c["method"], budget=c["budget"], seed=c["seed"], **r))
        for t in ("hard", "soft"):
            per_seed.append(dict(name=name, method=c["method"], budget=c["budget"], seed=c["seed"],
                                 propagation=t, miou_4071_pct=report["miou_pct"][t],
                                 **timing_columns(report["samples"], t),
                                 **report["peaks"][t], parameters=report["parameters"],
                                 checkpoint_bytes=report["checkpoint_bytes"]))
    for method in METHODS:
        for b in BUDGETS:
            for t in ("hard", "soft"):
                rows = [r for r in per_seed if (r["method"],r["budget"],r["propagation"]) == (method,b,t)]
                if len(rows) != len(SEEDS):
                    continue
                miou = [r["miou_4071_pct"] for r in rows]
                frames = [s for r in rows for s in reports[r["name"]]["samples"]]
                grouped.append(dict(method=method, budget=b, propagation=t, n_seeds=len(rows),
                                    timed_scans_per_seed=MEASURED, pooled_samples=len(frames),
                                    mean_miou_pct=statistics.mean(miou), sd_miou_pct=statistics.stdev(miou),
                                    parameters=rows[0]["parameters"], checkpoint_bytes_max=max(r["checkpoint_bytes"] for r in rows),
                                    **timing_columns(frames, t), **{k: max(r[k] for r in rows) for k in rows[0]
                                                       if k.endswith("_mib")}))
    write_csv(OUT/"per_seed.csv", per_seed)
    if len(reports) == len(MAIN):
        if len(grouped) != 28 or len(per_seed) != 84 or len(samples) != 8400:
            raise ValueError("Incomplete summary")
        write_csv(OUT/"per_frame.csv", samples)
        write_csv(OUT/"summary.csv", grouped)


def run(after_pid):
    since = wait_for_runner(after_pid) if after_pid is not None else None
    marker = ready(since)
    log(f"READY {marker}; validated 132 training runs; starting {len(MAIN)} groups")
    reports = {}
    for name in MAIN:
        path = report_path(name)
        if not path.exists():
            require_done(since=since)
            busy = competing()
            if busy:
                raise RuntimeError(f"Competing processes: {busy}")
            log(f"START {len(reports)+1}/{len(MAIN)} {name}")
            status("running", current=name, completed=len(reports), groups=len(MAIN))
            # Clean process for per-model peak working set and CUDA allocator state.
            with LOG.open("a", encoding="utf-8") as out:
                subprocess.run([sys.executable, "-B", "-u", "benchmark_final.py", name],
                               cwd=ROOT, stdout=out, stderr=subprocess.STDOUT,
                               env=dict(os.environ, PYTHONIOENCODING="utf-8"), check=True)
        report = read(path)
        check_report(report, name)
        if reports and report["environment"] != next(iter(reports.values()))["environment"]:
            raise ValueError("Cannot pool measurements from different environments")
        reports[name] = report
        log(f"VERIFIED {len(reports)}/{len(MAIN)} {name}")
        summarise(reports)
    status("done", completed=len(reports), summary="summary.csv")
    log("DONE 42/42; summary.csv, per_seed.csv, per_frame.csv and groups/*.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--after-pid", type=int)
    group.add_argument("--run", action="store_true")
    group.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.check:
        missing = audit()
        print(f"{len(JOBS)-len(missing)}/{len(JOBS)} valid; main models: "
              f"{sum(not any(m.startswith(n+':') for m in missing) for n in MAIN)}/{len(MAIN)}")
        print("Competing processes:", competing())
        print("Pending or invalid:", [m.split(":")[0] for m in missing])
        return
    if os.name != "nt":
        parser.error("The benchmark uses Windows peak working set counters. Use --check for validation only.")
    LOG.parent.mkdir(exist_ok=True)
    import msvcrt
    (OUT/"groups").mkdir(parents=True, exist_ok=True)
    with (OUT/"runner.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        try:
            run(args.after_pid)
        except Exception as e:
            status("stopped", reason=str(e))
            log(traceback.format_exc())
            raise


if __name__ == "__main__":
    main()
