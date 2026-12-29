"""CPU-only integration check. Uses synthetic points and untrained weights."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

import benchmark_final as bench
import cell_features
import common
import make_cache_final
import run_benchmark_final as protocol
from model import DGCNNSeg, count_parameters


def main():
    torch.manual_seed(42)
    torch.set_num_threads(1)
    dev = torch.device("cpu")
    rng = np.random.default_rng(42)
    points = rng.normal(size=(1024, 4)).astype(np.float32)
    points[:, :3] *= [3, 3, 0.6]
    points[:, 3] = rng.random(len(points))
    labels = rng.integers(-1, common.NUMBER_OF_CLASSES, len(points))
    budget = 128
    base = {"mean": points.mean(0), "std": points.std(0)}
    features = {"mean": np.zeros(7), "std": np.ones(7)}
    model = DGCNNSeg(in_channels=11, k=16, dynamic_graph=False).eval()
    assert count_parameters(model) == 333715
    assert len(protocol.JOBS) == 132 and len(protocol.MAIN) == 42

    with TemporaryDirectory() as folder, patch.object(common, "read_frame", return_value=(points, labels)):
        for method in protocol.METHODS:
            payload, source, _ = make_cache_final.build(method, budget, "val", "synthetic", 0, dev, Path(folder))
            assert source == "reduced" and payload["descriptors"].shape == (budget, 7)
            hard = payload["hard"].astype(np.int64)
            assert hard.shape == (len(points),) and hard.max() < budget
            np.testing.assert_array_equal(
                common.majority_labels(labels, hard, budget), payload["rep_labels"])
            assert int(payload["label_hist"].sum()) == int((labels >= 0).sum())

            cfg = {"method": method, "budget": budget}
            with bench.timing_hooks() as parts:
                _, hard_pred, soft_pred = bench.run_frame(points, 0, (cfg, base, features, model), dev, parts)
            assert hard_pred.shape == soft_pred.shape == (len(points),)
            assert np.isfinite(cell_features.standardise(payload["descriptors"], features)).all()
            print(f"{method}: {len(points)} points -> {budget} representatives -> "
                  f"{len(hard_pred)} hard and {len(soft_pred)} soft labels")
    print("CPU smoke test passed. Synthetic inputs only. No accuracy or speed was measured.")


if __name__ == "__main__":
    main()
