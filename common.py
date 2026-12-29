"""Shared paths, SemanticKITTI parsing and segmentation metrics."""

import os
from pathlib import Path

import numpy as np
import torch


PROJECT2_ROOT = Path(__file__).resolve().parent
DATASET_ROOT = Path(os.environ.get("SEMANTICKITTI_ROOT", PROJECT2_ROOT / "data" / "sequences")).expanduser().resolve()
CACHE_ROOT = Path(os.environ.get("QBL_CACHE_ROOT", PROJECT2_ROOT / "cache")).expanduser().resolve()
RESULTS_ROOT = PROJECT2_ROOT / "results"

NUMBER_OF_CLASSES = 19
IGNORE_LABEL = -1

# Raw semantic IDs to zero-based class IDs. Moving classes share the static ID.
RAW_TO_TRAIN = {
    0: -1, 1: -1, 10: 0, 11: 1, 13: 4, 15: 2, 16: 4, 18: 3, 20: 4,
    30: 5, 31: 6, 32: 7, 40: 8, 44: 9, 48: 10, 49: 11, 50: 12, 51: 13,
    52: -1, 60: 8, 70: 14, 71: 15, 72: 16, 80: 17, 81: 18, 99: -1,
    252: 0, 253: 6, 254: 5, 255: 7, 256: 4, 257: 4, 258: 3, 259: 4,
}

CLASS_NAMES = [
    "car", "bicycle", "motorcycle", "truck", "other-vehicle", "person",
    "bicyclist", "motorcyclist", "road", "parking", "sidewalk",
    "other-ground", "building", "fence", "vegetation", "trunk", "terrain",
    "pole", "traffic-sign",
]

TRAIN_SEQUENCES = ("00", "01", "02", "03", "04", "05", "06", "07", "09", "10")
VALIDATION_SEQUENCES = ("08",)

_LEARNING_MAP = np.full(260, IGNORE_LABEL, dtype=np.int64)
for _raw, _train in RAW_TO_TRAIN.items():
    _LEARNING_MAP[_raw] = _train


def sequence_path(sequence):
    return DATASET_ROOT / f"{sequence}"


def number_of_frames(sequence):
    folder = sequence_path(sequence) / "velodyne"
    count = sum(1 for _ in folder.glob("*.bin"))
    if not count:
        raise FileNotFoundError(f"No scans in {folder}. Set SEMANTICKITTI_ROOT to the sequences directory.")
    return count


def read_frame(sequence, frame):
    """Return points [N, 4] float32 and train labels [N] int64 (-1 = ignore)."""
    root = sequence_path(sequence)
    name = f"{frame:06d}"
    points = np.fromfile(root / "velodyne" / f"{name}.bin", dtype=np.float32)
    points = points.reshape(-1, 4)
    raw = np.fromfile(root / "labels" / f"{name}.label", dtype=np.uint32)
    if raw.shape[0] != points.shape[0]:
        raise ValueError(f"Point-label mismatch in {sequence}/{name}")
    labels = _LEARNING_MAP[raw & 0xFFFF]
    return points, labels


def update_confusion(confusion, predictions, labels):
    """confusion[true, predicted] += counts; ignores label -1."""
    predictions = np.asarray(predictions).reshape(-1).astype(np.int64)
    labels = np.asarray(labels).reshape(-1).astype(np.int64)
    valid = (labels >= 0) & (labels < NUMBER_OF_CLASSES) & (predictions >= 0)
    # Predictions of -1 (unlabelled representative) count as a miss.
    missed = (labels >= 0) & (predictions < 0)
    encoded = labels[valid] * NUMBER_OF_CLASSES + predictions[valid]
    confusion += np.bincount(
        encoded, minlength=NUMBER_OF_CLASSES * NUMBER_OF_CLASSES
    ).reshape(NUMBER_OF_CLASSES, NUMBER_OF_CLASSES)
    return int(missed.sum())


def metrics_from_confusion(confusion, missed=0):
    """mIoU over classes with a non-empty union."""
    confusion = confusion.astype(np.float64)
    tp = np.diag(confusion)
    gt = confusion.sum(axis=1)
    pred = confusion.sum(axis=0)
    union = gt + pred - tp
    iou = np.full(NUMBER_OF_CLASSES, np.nan)
    present = union > 0
    iou[present] = tp[present] / union[present]
    total = confusion.sum() + missed
    return {
        "accuracy": float(tp.sum() / max(total, 1)),
        "mean_iou": float(np.nanmean(iou)),
        "class_iou": {
            CLASS_NAMES[c]: (None if np.isnan(iou[c]) else float(iou[c]))
            for c in range(NUMBER_OF_CLASSES)
        },
        "evaluated_classes": int(present.sum()),
    }


def majority_labels(labels, assignment, number_of_representatives):
    """Majority train label of the original points mapped to each representative."""
    valid = labels >= 0
    counts = np.zeros((number_of_representatives, NUMBER_OF_CLASSES), np.int64)
    np.add.at(counts, (assignment[valid], labels[valid]), 1)
    result = counts.argmax(axis=1)
    result[counts.sum(axis=1) == 0] = IGNORE_LABEL
    return result


def cuda_sync(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize()
