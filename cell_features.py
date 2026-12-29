"""Per-representative ("cell") statistics computed from the original points.

Every reduction maps each original point to one representative; the points
mapped to a representative form its cell. The network normally receives only
x, y, z and remission of the representative. The statistics below summarise
what the cell contained at full resolution, so that this information is not
lost in the reduction. They need only the assignment that label propagation
uses anyway, plus (for the last column) the spectral saliency.

Columns (DESCRIPTOR_NAMES)
  0 log_count       log(1 + number of points in the cell)
  1 height_std      standard deviation of z in the cell (m)
  2 height_range    max z - min z in the cell (m)
  3 radius          RMS distance of the cell's points to the representative (m)
  4 remission_mean  mean remission of the cell
  5 remission_std   standard deviation of remission in the cell
  6 saliency_mean   mean spectral saliency (surface variation) of the cell

Feature sets: "xyzr" = no descriptors, "cell6" = columns 0-5, "cell7" = all.
"""

import json
import os
from pathlib import Path

import numpy as np

import common

DESCRIPTOR_NAMES = ("log_count", "height_std", "height_range", "radius",
                    "remission_mean", "remission_std", "saliency_mean")
FEATURE_SETS = {"xyzr": 0, "cell6": 6, "cell7": 7}
LENGTH_COLUMNS = (1, 2, 3)          # metres: scaled together with xyz in augmentation
STATS_PATH = common.RESULTS_ROOT / "feature_statistics.json"


def select_budget(budget):
    """Select the correct file even when running a worker directly."""
    global STATS_PATH
    suffix = "" if budget == 4096 else f"_{budget}"
    default = common.RESULTS_ROOT / f"feature_statistics{suffix}.json"
    STATS_PATH = Path(os.environ.get("QBL_FEATURE_STATS", default)).expanduser()
    return STATS_PATH


CLIP = 5.0


def cell_descriptors(points, representatives, assignment, saliency):
    """points [N, 4], representatives [M, 4], assignment [N] -> float32 [M, 7]."""
    m = representatives.shape[0]
    a = np.asarray(assignment, dtype=np.int64)
    count = np.bincount(a, minlength=m).astype(np.float64)
    safe = np.maximum(count, 1.0)

    def mean(values):
        return np.bincount(a, weights=values, minlength=m) / safe

    z = points[:, 2].astype(np.float64)
    remission = points[:, 3].astype(np.float64)
    z_mean, remission_mean = mean(z), mean(remission)
    z_std = np.sqrt(np.maximum(mean(z * z) - z_mean ** 2, 0.0))
    remission_std = np.sqrt(np.maximum(mean(remission * remission) - remission_mean ** 2, 0.0))
    offsets = points[:, :3].astype(np.float64) - representatives[a, :3]
    radius = np.sqrt(mean((offsets ** 2).sum(axis=1)))
    z_max = np.full(m, -np.inf)
    np.maximum.at(z_max, a, z)
    z_min = np.full(m, np.inf)
    np.minimum.at(z_min, a, z)
    z_range = np.where(count > 0, z_max - z_min, 0.0)
    saliency_mean = mean(np.asarray(saliency, dtype=np.float64))
    return np.column_stack([np.log1p(count), z_std, z_range, radius,
                            remission_mean, remission_std, saliency_mean]).astype(np.float32)


def label_histogram(labels, assignment, number_of_representatives):
    """Counts of the train labels in every cell, int64 [M, 19] (label -1 ignored)."""
    valid = labels >= 0
    code = np.asarray(assignment, dtype=np.int64)[valid] * common.NUMBER_OF_CLASSES + labels[valid]
    return np.bincount(code, minlength=number_of_representatives * common.NUMBER_OF_CLASSES).reshape(
        number_of_representatives, common.NUMBER_OF_CLASSES)


def majority_from_histogram(histogram):
    """Same rule as common.majority_labels (ties -> lowest class, empty -> -1)."""
    result = histogram.argmax(axis=1).astype(np.int64)
    result[histogram.sum(axis=1) == 0] = common.IGNORE_LABEL
    return result


def compress(descriptors, length_scale=1.0):
    """Raw descriptors -> network scale before standardisation.

    Lengths (columns 1-3) are multiplied by the augmentation scale and passed
    through log(1 + x), because cells of sparse regions can be metres wide.
    """
    out = descriptors.astype(np.float32).copy()
    cols = [c for c in LENGTH_COLUMNS if c < out.shape[1]]
    out[:, cols] = np.log1p(out[:, cols] * length_scale)
    return out


def load_statistics():
    if not STATS_PATH.exists():
        raise FileNotFoundError(
            f"{STATS_PATH} is missing: see the preparation instructions in README.md")
    return json.loads(STATS_PATH.read_text(encoding="utf-8"))


def standardise(descriptors, stats, length_scale=1.0):
    """Raw descriptors [M, n] (n = 6 or 7) -> standardised, clipped float32 [M, n]."""
    n = descriptors.shape[1]
    mean = np.asarray(stats["mean"][:n], np.float32)
    std = np.asarray(stats["std"][:n], np.float32)
    return np.clip((compress(descriptors, length_scale) - mean) / std, -CLIP, CLIP)
