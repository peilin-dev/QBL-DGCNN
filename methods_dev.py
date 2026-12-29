"""P4 and the variants limited to 50 m (see docs/experiments.md).

  P4    QBL with corrected geometry and its own initialisation: isotropic xyz
        without remission, hard assignment, no lattice smoothing, medoid
        output. The initial points come from the saliency-weighted sampling
        of the original QBL. P3 differs only in starting from FPS.
  B1c, B2c, P3c, P4c
        the same method applied only to the points within 50 m of the sensor
        (horizontal range). All original points, including those beyond 50 m,
        are still mapped to their nearest representative for propagation.

B0-B2 and P1-P3 are passed on to methods.py.
"""

from time import perf_counter

import numpy as np

import common
import methods
import reduction

P4_CONFIG = methods.ORIG.with_(
    feature_mode="isotropic", remission_weight=0.0,
    top_r=1, lattice0=0.0, output="medoid",
)
CROP_RADIUS_M = 50.0
CROPPED = {"B1c": "B1", "B2c": "B2", "P3c": "P3", "P4c": "P4"}
ALL_IDS = tuple(methods.FORMAL_METHODS) + ("P4",) + tuple(CROPPED)

# Methods whose stored hard assignment is "nearest representative in xyz".
# Only for these can the assignment be recomputed from the representatives.
XYZ_ASSIGNED = ("B0", "B1", "B2", "P3", "P4") + tuple(CROPPED)


def run(method_id, points, budget, seed, device):
    if method_id in CROPPED:
        inside = np.hypot(points[:, 0], points[:, 1]) <= CROP_RADIUS_M
        if int(inside.sum()) < budget:
            raise ValueError("fewer points inside the crop radius than the budget")
        inner = run(CROPPED[method_id], points[inside], budget, seed, device)
        start = perf_counter()
        hard, top_idx, top_w = reduction.xyz_mapping(points, inner["representatives"], device)
        common.cuda_sync(device)
        timing = dict(inner["timing"])
        timing["assignment_cropped"] = timing["assignment"]
        timing["assignment"] = perf_counter() - start
        return reduction._finish(points, inner["representatives"], hard, top_idx, top_w, timing)
    if method_id == "P4":
        return reduction.reduce_qbl(points, budget, seed, device, P4_CONFIG)
    return methods.run(method_id, points, budget, seed, device)


def describe(method_id):
    if method_id in CROPPED:
        return {"method": method_id, "crop_radius_m": CROP_RADIUS_M,
                "base": describe(CROPPED[method_id])}
    if method_id == "P4":
        return {"method": "P4", "use_saliency": True, "config": P4_CONFIG.as_dict()}
    return methods.describe(method_id)
