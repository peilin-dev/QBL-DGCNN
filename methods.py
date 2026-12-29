"""Method IDs of the comparison and how each one is computed.

  B0  random              uniform random subset
  B1  voxel               adaptive voxel centroids
  B2  fps                 farthest point sampling
  P1  QBL, no spectral    saliency disabled in the reducer
                          (alpha = 0 and uniform initial sampling)
  P2  QBL, full           original lattice refinement with saliency weighting
  P3  QBL, revised        set after the oracle study (see FINAL_P3 below)

The reduction seed of every frame is (frame index), independent of the
training seed, so the three training seeds share the same caches.
"""

import numpy as np

import reduction
from reduction import QBLConfig

ORIG = QBLConfig()

# P3: isotropic xyz without remission, FPS initialisation, hard assignment, no
# lattice smoothing, medoid output, xyz mapping. Chosen for the best
# majority-label mIoU at 4096 points on sequence 00, frames 100-119
# (oracle_study.py, variant e8). See docs/experiments.md.
FINAL_P3 = ORIG.with_(
    feature_mode="isotropic", remission_weight=0.0, init="fps",
    top_r=1, lattice0=0.0, output="medoid",
)

FORMAL_METHODS = {
    "B0": {"kind": "baseline", "name": "random"},
    "B1": {"kind": "baseline", "name": "voxel"},
    "B2": {"kind": "baseline", "name": "fps"},
    "P1": {"kind": "qbl", "config": ORIG.with_(alpha=0.0), "use_saliency": False},
    "P2": {"kind": "qbl", "config": ORIG, "use_saliency": True},
}
if FINAL_P3 is not None:
    FORMAL_METHODS["P3"] = {"kind": "qbl", "config": FINAL_P3, "use_saliency": True}


def run(method_id, points, budget, seed, device):
    spec = FORMAL_METHODS[method_id]
    if spec["kind"] == "baseline":
        return reduction.METHODS[spec["name"]](points, budget, seed, device)
    if spec["use_saliency"]:
        return reduction.reduce_qbl(points, budget, seed, device, spec["config"])
    zeros = np.zeros(points.shape[0], dtype=np.float32)
    return reduction.reduce_qbl(points, budget, seed, device, spec["config"], zeros)


def describe(method_id):
    spec = FORMAL_METHODS[method_id]
    if spec["kind"] == "baseline":
        return {"method": method_id, "baseline": spec["name"]}
    return {"method": method_id, "use_saliency": spec["use_saliency"],
            "config": spec["config"].as_dict()}
