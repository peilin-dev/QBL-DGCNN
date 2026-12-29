"""Read-only CPU checks for the automatic benchmark. No real timing results."""
from pathlib import Path
import csv
import tempfile
from unittest.mock import Mock, patch

import numpy as np
import torch

import benchmark_final as bench
import run_benchmark_final as plan
import train_dev
import make_cache_dev


def check_inference(tmp):
    device = torch.device("cpu")
    torch.set_num_threads(1)
    assert len(plan.JOBS) == 132 and len(plan.MAIN) == 42
    for name in plan.MAIN:
        cfg, base, features, model = bench.load_inputs(name, device)
        assert not model.dynamic_graph and not model.training
    print("Strict CPU model loading and stats: 42/42")
    points, labels = bench.common.read_frame("08", 0)
    sal = bench.reduction.compute_voxel_spectral_saliency(points[:, :3])
    for budget in plan.BUDGETS:
        for method in plan.METHODS:
            path = make_cache_dev.v2_file(make_cache_dev.V2_CACHE_ROOT, budget, method, "val", "08", 0)
            with np.load(path) as cache:
                desc = bench.cell_features.cell_descriptors(points, cache["representatives"],
                                                            cache["hard"].astype(np.int64), sal)
                np.testing.assert_array_equal(desc, cache["descriptors"])
    print("Frame 08/000000 cell7 matches cached evaluation inputs: 14/14")
    # A small slice exercises all reducers with a reference from the original API.
    # The reduction seed is always the frame ID. Never write into the real cache.
    pts, truth = points[::83], labels[::83]
    old_xyz = bench.reduction.xyz_mapping
    old_search = bench.reduction.find_voxel_size
    for method in plan.METHODS:
        name = f"{method}_2048_cell7_ce_hardlab_ep20_fixed_seed1"
        cfg, base, features, model = bench.load_inputs(name, device)
        cfg = dict(cfg, budget=128)
        ref = bench.methods_dev.run(method, pts, 128, 0, device)
        with bench.timing_hooks() as parts:
            reps, hard, x = bench.online_inputs(pts, 0, cfg, base, features, device, parts)
            np.testing.assert_array_equal(reps, ref["representatives"])
            assert (reps.shape, hard.shape, x.shape) == ((128,4), (len(pts),), (128,11))
            if method in ("P1", "P2"):
                np.testing.assert_array_equal(hard, ref["hard_assignment"])
            else:
                expected = old_xyz(pts, reps, device, k=1)[0].numpy()
                np.testing.assert_array_equal(hard, expected)
            sal = bench.reduction.compute_voxel_spectral_saliency(pts[:, :3])
            desc = bench.cell_features.cell_descriptors(pts, reps, hard, sal)
            cache = tmp/"tiny.npz"
            np.savez(cache, representatives=reps, descriptors=desc, hard=hard)
            with patch.object(bench.reduction, "compute_voxel_spectral_saliency",
                              wraps=bench.reduction.compute_voxel_spectral_saliency) as calls:
                row, h, s = bench.run_frame(pts, 0, (cfg,base,features,model), device, parts)
                assert calls.call_count == 1
            assert row["total_hard_ms"] > row["inference_ms"]
            assert row["total_soft_ms"] > row["preprocessing_ms"]
        assert bench.reduction.xyz_mapping is old_xyz and bench.reduction.find_voxel_size is old_search
        with patch.object(bench.common, "read_frame", return_value=(pts,truth)):
            result = train_dev.evaluate(model, [("08",0)], [cache], base, features, 7, device)
        for tag, pred in (("hard",h),("soft",s)):
            conf = np.zeros((19,19), dtype=np.int64)
            bench.common.update_confusion(conf,pred,truth)
            np.testing.assert_array_equal(conf,result[tag+"_confusion"])
    print("Seven online reducers, one spectral pass each, both evaluation confusions matched")
    first = bench.load_inputs("B0_2048_cell7_ce_hardlab_ep20_fixed_seed0", device)
    with bench.timing_hooks() as parts:
        _, hard, soft = bench.run_frame(points, 0, first, device, parts)
    assert hard.shape == soft.shape == (len(points),)
    print(f"Full raw scan smoke check: {len(points)} points -> 2048 -> {len(hard)} hard/soft labels")
    assert not torch.cuda.is_initialized()


def check_gates(tmp):
    queue = tmp/"fake.log"
    for end in ("START plain_P4_2048_seed2", "QUEUE PAUSED by user", "plain_P4_2048_seed2 exit 0"):
        queue.write_text("2026-12-18T19:21:51 FINAL QUEUE START\n2026-12-19T13:00:00 "+end+"\n")
        try:
            plan.require_done(queue)
        except RuntimeError:
            continue
        raise AssertionError("Gate incorrectly allowed an incomplete queue")
    queue.write_text("2026-12-18T19:21:51 FINAL QUEUE START\n2026-12-19T13:00:00 FINAL QUEUE DONE\n")
    assert plan.require_done(queue).endswith("FINAL QUEUE DONE")
    marker = plan.require_done(queue)
    with patch.object(plan, "require_done", return_value=marker), patch.object(plan, "competing", return_value=[]):
        with patch.object(plan, "audit", return_value=["missing checkpoint"]):
            try:
                plan.ready()
            except RuntimeError as e:
                assert "incomplete" in str(e)
            else:
                raise AssertionError("Missing checkpoint accepted")
        with patch.object(plan, "audit", return_value=[]):
            assert plan.ready() == marker
            with patch.object(plan, "competing", return_value=[1234]):
                try:
                    plan.ready()
                except RuntimeError as e:
                    assert "process" in str(e)
                else:
                    raise AssertionError("Active training accepted")
    process = Mock()
    process.name.return_value = "powershell.exe"
    process.cmdline.return_value = ["powershell.exe", "-File", "run_final.ps1"]
    process.create_time.return_value = 1
    process.is_running.side_effect = [True, True, False]
    with patch.object(plan.psutil, "Process", return_value=process), patch.object(plan, "OUT", tmp), \
            patch.object(plan, "LOG", tmp/"test.log"), patch.object(plan.time, "sleep") as sleep:
        assert plan.wait_for_runner(123) == 1 and sleep.call_count == 2
        assert plan.read(tmp/"status.json")["state"] == "waiting"
    print("Handoff gates: pending, paused, missing results, busy and success OK")


def check_summary(tmp):
    # Synthetic report rows exist only in the temporary directory.
    reports={}
    for name in plan.MAIN:
        r = dict(name=name, schema=plan.SCHEMA, inputs_sha256=plan.dependencies(name),
                 parameters=1, checkpoint_bytes=1, warmup_frames=list(plan.FRAMES[:plan.WARMUP]),
                 miou_pct=dict(hard=1,soft=2),peaks=dict(hard=dict(test_mib=1),soft=dict(test_mib=2)),
                 samples=[dict(frame=f,preprocessing_ms=1,inference_ms=2,hard_ms=3,soft_ms=4,
                               inference_peak_allocated_mib=1,total_hard_ms=6,total_soft_ms=7)
                          for f in plan.FRAMES[plan.WARMUP:]])
        plan.check_report(r,name)
        reports[name]=r
    (tmp/"groups").mkdir()
    def dummy_worker(cmd, **kwargs):
        name = cmd[-1]
        plan.atomic_json(plan.report_path(name), dict(reports[name], environment={"test": True}))
    with patch.object(plan, "OUT", tmp), patch.object(plan, "LOG", tmp/"test.log"), \
            patch.object(plan,"require_done",return_value="test FINAL QUEUE DONE"), \
            patch.object(plan,"audit",return_value=[]), patch.object(plan,"competing",return_value=[]), \
            patch.object(plan.subprocess, "run", side_effect=dummy_worker) as worker:
        dummy_worker([plan.MAIN[0]])
        plan.run(None)
        assert worker.call_count == 41 and plan.read(tmp/"status.json")["state"] == "done"
        for f, count in (("per_frame",8400),("per_seed",84),("summary",28)):
            with (tmp/(f+".csv")).open(encoding="utf-8-sig",newline="") as stream:
                rows=list(csv.DictReader(stream))
                assert len(rows)==count
        assert all(float(r["median_ms"])==dict(hard=6,soft=7)[r["propagation"]] for r in rows)
    print("Temporary CSV export: 8400 frames, 84 propagation paths, 28 pooled summaries OK")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="qbl_cpu_test_") as folder:
        test_dir = Path(folder)
        check_gates(test_dir)
        check_inference(test_dir)
        check_summary(test_dir)
    print("CPU CHECK PASSED; no benchmark results written, no CUDA context")
