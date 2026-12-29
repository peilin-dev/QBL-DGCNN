"""Point reduction methods for Project II.

Baselines
  B0 random   : uniform random subset of real points
  B1 voxel    : adaptive voxel-grid centroids (CPU implementation,
                voxel keys are hashed to 1-D codes so np.unique is much faster;
                output is identical)
  B2 fps      : farthest point sampling on the GPU

QBL (configurable)
  The default QBLConfig implements the original GPU QBL (P2).
  Each field switches one change on or off so that every change can be
  tested in isolation:
    feature_mode     "per_axis" (original: x, y, z, remission each divided by
                     its own std) or "isotropic" (x, y, z share one scale,
                     remission multiplied by remission_weight)
    init             "saliency" (original), "voxel", "fps"
    lattice_order    "index" (original: grid position = initial sample order)
                     or "spatial" (grid rows/columns sorted by x / y)
    lattice1         None (constant lattice strength, original) or a final
                     strength reached by linear decay
    top_r, t1        top_r = 1 gives hard assignment; small t1 anneals the
                     soft assignment towards hard
    output           "mean" (original: weighted average prototype) or
                     "medoid" (prototype snapped to its closest member point)
    final_assign     "feature" (original: nearest prototype in feature space)
                     or "xyz" (nearest representative in metric xyz, the same
                     rule used for the baselines)

Every reducer returns a dict with
  representatives [M, 4] float32 (x, y, z, remission in sensor units)
  hard_assignment [N] int64   original point -> representative
  top_indices / top_weights   [N, k] for soft propagation
  timing          dict of seconds: saliency, reduction, assignment
"""

from dataclasses import asdict, dataclass, replace
from math import ceil, sqrt
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as functional

from common import cuda_sync


# --------------------------------------------------------------------------
# Voxel utilities
# --------------------------------------------------------------------------

def _voxel_codes(xyz, voxel_size, pad=0):
    keys = np.floor(xyz / voxel_size).astype(np.int64)
    keys -= keys.min(axis=0) - pad
    dims = keys.max(axis=0) + 1 + pad
    codes = (keys[:, 0] * dims[1] + keys[:, 1]) * dims[2] + keys[:, 2]
    return codes, keys, dims


def count_voxels(xyz, voxel_size):
    codes, _, _ = _voxel_codes(xyz, voxel_size)
    return np.unique(codes).shape[0]


def find_voxel_size(xyz, target_count, iterations=12):
    """Bisect to find the largest size giving at least the target voxel count."""
    lower, upper = 0.05, 1.0
    while count_voxels(xyz, lower) < target_count:
        lower /= 2.0
    while count_voxels(xyz, upper) >= target_count:
        lower = upper
        upper *= 2.0
    for _ in range(iterations):
        middle = (lower + upper) / 2.0
        if count_voxels(xyz, middle) >= target_count:
            lower = middle
        else:
            upper = middle
    return lower


def voxel_centroids(points, voxel_size):
    codes, _, _ = _voxel_codes(points[:, :3], voxel_size)
    # The codes sort in the same order as (kx, ky, kz), so the voxels keep the
    # order of np.unique(keys, axis=0).
    _, inverse = np.unique(codes, return_inverse=True)
    number = int(inverse.max()) + 1
    counts = np.bincount(inverse, minlength=number)
    centroids = np.column_stack([
        np.bincount(inverse, weights=points[:, f], minlength=number) / counts
        for f in range(points.shape[1])
    ]).astype(np.float32)
    return centroids


def voxel_representatives(points, number_of_points, seed):
    voxel_size = find_voxel_size(points[:, :3], number_of_points)
    centroids = voxel_centroids(points, voxel_size)
    if centroids.shape[0] < number_of_points:
        raise RuntimeError("Adaptive voxel search produced too few voxels")
    if centroids.shape[0] > number_of_points:
        selected = np.random.default_rng(seed).choice(
            centroids.shape[0], size=number_of_points, replace=False
        )
        centroids = centroids[selected]
    return centroids, voxel_size


# --------------------------------------------------------------------------
# Spectral saliency (surface variation, Pauly et al. 2002) over voxels
# --------------------------------------------------------------------------

def compute_voxel_spectral_saliency(xyz, voxel_size=1.0, neighborhood_radius=1):
    """Vectorised voxel surface variation.

    Surface variation lambda_min / (lambda_1 + lambda_2 + lambda_3) of the
    covariance of all points in the (2r+1)^3 neighbouring voxels, robustly
    rescaled to [0, 1] with the 5th / 95th percentiles.
    """
    xyz = np.asarray(xyz, dtype=np.float64)
    codes, keys, dims = _voxel_codes(xyz, voxel_size, pad=neighborhood_radius)
    unique_codes, first, inverse = np.unique(
        codes, return_index=True, return_inverse=True
    )
    unique_keys = keys[first]
    number = unique_codes.shape[0]

    counts = np.bincount(inverse, minlength=number).astype(np.float64)
    sums = np.column_stack([
        np.bincount(inverse, weights=xyz[:, a], minlength=number)
        for a in range(3)
    ])
    second = np.column_stack([
        xyz[:, 0] * xyz[:, 0], xyz[:, 1] * xyz[:, 1], xyz[:, 2] * xyz[:, 2],
        xyz[:, 0] * xyz[:, 1], xyz[:, 0] * xyz[:, 2], xyz[:, 1] * xyz[:, 2],
    ])
    second_sums = np.column_stack([
        np.bincount(inverse, weights=second[:, a], minlength=number)
        for a in range(6)
    ])

    agg_counts = np.zeros_like(counts)
    agg_sums = np.zeros_like(sums)
    agg_second = np.zeros_like(second_sums)
    r = neighborhood_radius
    for dx in range(-r, r + 1):
        for dy in range(-r, r + 1):
            for dz in range(-r, r + 1):
                nk = unique_keys + np.array([dx, dy, dz])
                ncode = (nk[:, 0] * dims[1] + nk[:, 1]) * dims[2] + nk[:, 2]
                pos = np.searchsorted(unique_codes, ncode)
                pos = np.minimum(pos, number - 1)
                found = unique_codes[pos] == ncode
                target = np.nonzero(found)[0]
                source = pos[found]
                agg_counts[target] += counts[source]
                agg_sums[target] += sums[source]
                agg_second[target] += second_sums[source]

    safe = np.maximum(agg_counts, 1.0)
    means = agg_sums / safe[:, None]
    cov = np.zeros((number, 3, 3))
    cov[:, 0, 0] = agg_second[:, 0] / safe
    cov[:, 1, 1] = agg_second[:, 1] / safe
    cov[:, 2, 2] = agg_second[:, 2] / safe
    cov[:, 0, 1] = cov[:, 1, 0] = agg_second[:, 3] / safe
    cov[:, 0, 2] = cov[:, 2, 0] = agg_second[:, 4] / safe
    cov[:, 1, 2] = cov[:, 2, 1] = agg_second[:, 5] / safe
    cov -= means[:, :, None] * means[:, None, :]

    eig = np.clip(np.linalg.eigvalsh(cov), 0.0, None)
    raw = eig[:, 0] / (eig.sum(axis=1) + 1e-12)
    raw[agg_counts < 6] = 0.0
    positive = raw[raw > 0]
    if positive.size:
        lower, upper = np.percentile(positive, [5.0, 95.0])
        voxel_saliency = np.clip((raw - lower) / max(upper - lower, 1e-12), 0, 1)
    else:
        voxel_saliency = np.zeros_like(raw)
    return voxel_saliency[inverse].astype(np.float32)


# --------------------------------------------------------------------------
# Mapping from original points to representatives
# --------------------------------------------------------------------------

def knn_assign(query, reference, k, chunk_size=16384):
    """k nearest reference rows for every query row (torch tensors).

    k = 1 uses min() instead of topk(), which is several times faster and
    returns the same nearest index (ties resolved to the lowest index).
    """
    indices, distances = [], []
    for start in range(0, query.shape[0], chunk_size):
        d = torch.cdist(query[start:start + chunk_size], reference)
        if k == 1:
            dist, idx = d.min(dim=1, keepdim=True)
        else:
            dist, idx = d.topk(k=k, dim=1, largest=False)
        indices.append(idx)
        distances.append(dist)
    return torch.cat(indices), torch.cat(distances)


def xyz_mapping(points, representatives, device, k=4, temperature_m=1.0):
    """Hard (nearest) and top-k soft mapping in metric xyz."""
    q = torch.as_tensor(points[:, :3], dtype=torch.float32, device=device)
    r = torch.as_tensor(representatives[:, :3], dtype=torch.float32, device=device)
    idx, dist = knn_assign(q, r, k)
    weights = torch.softmax(-dist / temperature_m, dim=1)
    return idx[:, 0], idx, weights


def _finish(points, representatives, hard, top_idx, top_w, timing):
    return {
        "representatives": np.asarray(representatives, dtype=np.float32),
        "hard_assignment": hard.cpu().numpy().astype(np.int64),
        "top_indices": top_idx.cpu().numpy().astype(np.int64),
        "top_weights": top_w.cpu().numpy().astype(np.float32),
        "timing": timing,
    }


# --------------------------------------------------------------------------
# Baselines
# --------------------------------------------------------------------------

def reduce_random(points, number_of_points, seed, device):
    start = perf_counter()
    selected = np.random.default_rng(seed).choice(
        points.shape[0], size=number_of_points, replace=False
    )
    reps = points[selected].astype(np.float32)
    reduction = perf_counter() - start
    start = perf_counter()
    hard, idx, w = xyz_mapping(points, reps, device)
    cuda_sync(device)
    assignment = perf_counter() - start
    return _finish(points, reps, hard, idx, w, {
        "saliency": 0.0, "reduction": reduction, "assignment": assignment,
    })


def reduce_voxel(points, number_of_points, seed, device):
    start = perf_counter()
    reps, _ = voxel_representatives(points, number_of_points, seed)
    reduction = perf_counter() - start
    start = perf_counter()
    hard, idx, w = xyz_mapping(points, reps, device)
    cuda_sync(device)
    assignment = perf_counter() - start
    return _finish(points, reps, hard, idx, w, {
        "saliency": 0.0, "reduction": reduction, "assignment": assignment,
    })


def farthest_point_indices_loop(xyz_tensor, number_of_points, seed):
    """Reference FPS (plain Python loop)."""
    n = xyz_tensor.shape[0]
    generator = torch.Generator().manual_seed(int(seed))
    farthest = torch.randint(n, (1,), generator=generator).to(xyz_tensor.device)[0]
    selected = torch.empty(number_of_points, dtype=torch.long, device=xyz_tensor.device)
    distance = torch.full((n,), float("inf"), device=xyz_tensor.device)
    for i in range(number_of_points):
        selected[i] = farthest
        d = (xyz_tensor - xyz_tensor[farthest]).square().sum(dim=1)
        distance = torch.minimum(distance, d)
        farthest = distance.argmax()
    return selected


def farthest_point_indices(xyz_tensor, number_of_points, seed, unroll=32):
    """FPS with the same steps as the loop version, replayed as a CUDA graph.

    One graph holds `unroll` FPS steps; replaying it removes the Python and
    kernel-launch overhead that dominates the loop version on the GPU.
    """
    device = xyz_tensor.device
    if device.type != "cuda":
        return farthest_point_indices_loop(xyz_tensor, number_of_points, seed)
    n = xyz_tensor.shape[0]
    generator = torch.Generator().manual_seed(int(seed))
    far = torch.randint(n, (1,), generator=generator).to(device)
    selected = torch.zeros(number_of_points, dtype=torch.long, device=device)
    distance = torch.full((n,), float("inf"), device=device)
    step = torch.zeros(1, dtype=torch.long, device=device)
    xyz = xyz_tensor.contiguous()

    def body():
        selected.index_copy_(0, step, far)
        d = (xyz - xyz.index_select(0, far)).square().sum(dim=1)
        torch.minimum(distance, d, out=distance)
        far.copy_(distance.argmax().view(1))
        step.add_(1)

    # step 0 runs eagerly on a side stream (also serves as warm-up)
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        body()
    torch.cuda.current_stream().wait_stream(side)

    remaining = number_of_points - 1
    replays, tail = divmod(remaining, unroll)
    if replays:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(unroll):
                body()
        for _ in range(replays):
            graph.replay()
    for _ in range(tail):
        body()
    return selected


def reduce_fps(points, number_of_points, seed, device):
    cuda_sync(device)
    start = perf_counter()
    xyz = torch.as_tensor(points[:, :3], dtype=torch.float32, device=device)
    selected = farthest_point_indices(xyz, number_of_points, seed)
    reps = points[selected.cpu().numpy()].astype(np.float32)
    cuda_sync(device)
    reduction = perf_counter() - start
    start = perf_counter()
    hard, idx, w = xyz_mapping(points, reps, device)
    cuda_sync(device)
    assignment = perf_counter() - start
    return _finish(points, reps, hard, idx, w, {
        "saliency": 0.0, "reduction": reduction, "assignment": assignment,
    })


# --------------------------------------------------------------------------
# QBL
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class QBLConfig:
    iterations: int = 4
    top_r: int = 4
    alpha: float = 2.0
    beta: float = 1.0
    t0: float = 1.0
    t1: float = 0.25
    sigma0: float = 1.5
    sigma1: float = 0.5
    lattice0: float = 0.15
    lattice1: float | None = None
    learning_rate: float = 0.8
    feature_mode: str = "per_axis"
    remission_weight: float = 1.0
    init: str = "saliency"
    lattice_order: str = "index"
    output: str = "mean"
    final_assign: str = "feature"
    chunk_size: int = 16384

    def with_(self, **changes):
        return replace(self, **changes)

    def as_dict(self):
        return asdict(self)


def _sparse_assign(features, prototypes, top_r, temperature, beta, chunk_size):
    idx, dist = knn_assign(features, prototypes, top_r, chunk_size)
    weights = torch.softmax(-beta * dist / max(temperature, 1e-6), dim=1)
    return idx, weights, dist[:, 0]


def _lattice_smooth(prototypes, sigma):
    """Gaussian smoothing on a sqrt(M) x sqrt(M) grid."""
    m, f = prototypes.shape
    side = ceil(sqrt(m))
    radius = max(1, ceil(2.0 * sigma))
    c = torch.arange(-radius, radius + 1, dtype=prototypes.dtype, device=prototypes.device)
    yy, xx = torch.meshgrid(c, c, indexing="ij")
    kernel = torch.exp(-(xx.square() + yy.square()) / (2.0 * sigma * sigma))
    kernel = kernel / kernel.sum()
    grid = torch.zeros(side * side, f, dtype=prototypes.dtype, device=prototypes.device)
    mask = torch.zeros(side * side, 1, dtype=prototypes.dtype, device=prototypes.device)
    grid[:m] = prototypes
    mask[:m] = 1.0
    grid = grid.transpose(0, 1).reshape(1, f, side, side)
    mask = mask.transpose(0, 1).reshape(1, 1, side, side)
    smoothed = functional.conv2d(
        grid, kernel.view(1, 1, *kernel.shape).repeat(f, 1, 1, 1),
        padding=radius, groups=f,
    )
    norm = functional.conv2d(mask, kernel.view(1, 1, *kernel.shape), padding=radius)
    smoothed = smoothed / norm.clamp_min(1e-8)
    return smoothed.reshape(f, side * side).transpose(0, 1)[:m]


def _spatial_lattice_order(raw_xyz):
    """Order prototypes so grid rows follow x and columns follow y."""
    m = raw_xyz.shape[0]
    side = ceil(sqrt(m))
    by_x = torch.argsort(raw_xyz[:, 0])
    order = []
    for row in range(side):
        block = by_x[row * side:(row + 1) * side]
        if block.numel() == 0:
            break
        order.append(block[torch.argsort(raw_xyz[block, 1])])
    return torch.cat(order)


def reduce_qbl(points, number_of_points, seed, device, config=QBLConfig(),
               saliency=None):
    """Configurable QBL. The default configuration is P2."""
    timing = {"saliency": 0.0, "reduction": 0.0, "assignment": 0.0}
    if saliency is None:
        start = perf_counter()
        saliency = compute_voxel_spectral_saliency(points[:, :3])
        timing["saliency"] = perf_counter() - start

    cuda_sync(device)
    start = perf_counter()
    cfg = config
    p = torch.as_tensor(points, dtype=torch.float32, device=device)
    s = torch.as_tensor(saliency, dtype=torch.float32, device=device)
    n = p.shape[0]

    mean = p.mean(dim=0)
    std = p.std(dim=0).clamp_min(1e-3)
    if cfg.feature_mode == "per_axis":
        scale = std
    elif cfg.feature_mode == "isotropic":
        xyz_scale = torch.sqrt(std[:3].square().mean())
        scale = torch.stack([
            xyz_scale, xyz_scale, xyz_scale,
            std[3] / max(cfg.remission_weight, 1e-6),
        ])
    else:
        raise ValueError(cfg.feature_mode)
    features = (p - mean) / scale
    if cfg.feature_mode == "isotropic" and cfg.remission_weight == 0.0:
        features[:, 3] = 0.0

    # ---- initialisation ------------------------------------------------
    if cfg.init == "saliency":
        generator = torch.Generator(device=device)
        generator.manual_seed(int(seed))
        uniform = torch.full_like(s, 1.0 / len(s))
        sal_prob = s + 0.05
        sal_prob = sal_prob / sal_prob.sum()
        init_idx = torch.multinomial(
            0.5 * uniform + 0.5 * sal_prob, number_of_points,
            replacement=False, generator=generator,
        )
        prototypes = features[init_idx].clone()
    elif cfg.init == "voxel":
        reps, _ = voxel_representatives(points, number_of_points, seed)
        prototypes = (torch.as_tensor(reps, device=device) - mean) / scale
        if cfg.feature_mode == "isotropic" and cfg.remission_weight == 0.0:
            prototypes[:, 3] = 0.0
    elif cfg.init == "fps":
        init_idx = farthest_point_indices(p[:, :3], number_of_points, seed)
        prototypes = features[init_idx].clone()
    else:
        raise ValueError(cfg.init)

    if cfg.lattice_order == "spatial":
        raw = prototypes * scale + mean
        prototypes = prototypes[_spatial_lattice_order(raw[:, :3])].contiguous()
    elif cfg.lattice_order != "index":
        raise ValueError(cfg.lattice_order)

    history = []
    for it in range(cfg.iterations):
        progress = it / max(cfg.iterations - 1, 1)
        temperature = cfg.t0 * (cfg.t1 / cfg.t0) ** progress
        sigma = cfg.sigma0 * (cfg.sigma1 / cfg.sigma0) ** progress
        if cfg.lattice1 is None:
            lattice = cfg.lattice0
        else:
            lattice = cfg.lattice0 + (cfg.lattice1 - cfg.lattice0) * progress

        top_idx, top_w, nearest = _sparse_assign(
            features, prototypes, cfg.top_r, temperature, cfg.beta, cfg.chunk_size
        )
        agg_w = top_w * (1.0 + cfg.alpha * s[:, None])
        flat_idx = top_idx.reshape(-1)
        flat_w = agg_w.reshape(-1)
        repeated = features[:, None, :].expand(-1, cfg.top_r, -1).reshape(-1, features.shape[1])
        sums = torch.zeros_like(prototypes)
        weight_sums = torch.zeros(number_of_points, dtype=features.dtype, device=device)
        sums.index_add_(0, flat_idx, repeated * flat_w[:, None])
        weight_sums.index_add_(0, flat_idx, flat_w)
        updated = sums / weight_sums[:, None].clamp_min(1e-8)
        empty = weight_sums <= 1e-8
        if empty.any():
            score = (0.25 + s) * nearest
            updated[empty] = features[score.topk(int(empty.sum())).indices]
        if lattice > 0.0:
            updated = (1.0 - lattice) * updated + lattice * _lattice_smooth(updated, sigma)
        prototypes = (1.0 - cfg.learning_rate) * prototypes + cfg.learning_rate * updated
        history.append({
            "iteration": it + 1, "temperature": temperature, "sigma": sigma,
            "lattice": lattice, "mean_nearest_distance": float(nearest.mean()),
            "empty_prototypes": int(empty.sum()),
        })

    # ---- output representatives ----------------------------------------
    top_idx, top_w, nearest = _sparse_assign(
        features, prototypes, cfg.top_r, cfg.t1, cfg.beta, cfg.chunk_size
    )
    hard = top_idx[:, 0]
    if cfg.output == "mean":
        reps_t = prototypes * scale + mean
    elif cfg.output == "medoid":
        # closest member point of every prototype (feature-space distance)
        min_d = torch.full((number_of_points,), float("inf"), device=device)
        min_d = min_d.scatter_reduce(0, hard, nearest, reduce="amin")
        is_min = nearest == min_d[hard]
        candidates = torch.nonzero(is_min).squeeze(1)
        medoid = torch.full((number_of_points,), -1, dtype=torch.long, device=device)
        medoid[hard[candidates]] = candidates
        missing = medoid < 0
        if missing.any():
            taken = torch.zeros(n, dtype=torch.bool, device=device)
            taken[medoid[~missing]] = True
            score = nearest.masked_fill(taken, -1.0)
            medoid[missing] = score.topk(int(missing.sum())).indices
        reps_t = p[medoid]
    else:
        raise ValueError(cfg.output)
    cuda_sync(device)
    timing["reduction"] = perf_counter() - start

    start = perf_counter()
    reps = reps_t.cpu().numpy().astype(np.float32)
    if cfg.final_assign == "xyz" or cfg.output == "medoid":
        hard, top_idx, top_w = xyz_mapping(points, reps, device)
    elif cfg.final_assign != "feature":
        raise ValueError(cfg.final_assign)
    cuda_sync(device)
    timing["assignment"] = perf_counter() - start

    result = _finish(points, reps, hard, top_idx, top_w, timing)
    result["history"] = history
    return result


METHODS = {
    "random": reduce_random,
    "voxel": reduce_voxel,
    "fps": reduce_fps,
}
