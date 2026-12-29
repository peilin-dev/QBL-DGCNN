"""Caches for the reported comparison (docs/experiments.md).

Same files and checks as make_cache_dev.py, with one difference for P1 and P2:
their reduction is run again for every frame, on both splits, instead of being
taken from the earlier cache of make_cache.py (the "formal cache").

Why: the cell statistics need the point -> representative assignment. The
formal train cache does not store it, and P1 and P2 assign in feature space,
so it cannot be recomputed in xyz (make_cache_dev.py refuses them). Running
the reduction again with the same seed does not reproduce the stored result
on the GPU. In a check on several frames, 0.1-1.3 % of the representatives
moved by more than 1 cm on most of them, but on some frames
the run diverged (P2 4096 01/000455: 1 % moved, one by 27.8 m; P1 2048
05/002605: 37 % moved, up to 72.7 m). Mixing stored representatives with a
rerun's assignment is therefore not safe. Instead, P1 and P2 get a fresh,
self-consistent reduction for the final experiment (representatives,
assignment and majority labels all from the same run, seed = frame index).
These are new reductions of the same methods, not the ones of results/formal/;
the final experiment uses them for P1 and P2 with and without the statistics.

All other methods: as in make_cache_dev.py (B0, B1, B2, P3 reuse the formal
representatives; P4 has no formal cache and is reduced here).

Usage (same arguments as make_cache_dev.py)
  python make_cache_final.py --split train --methods P1 P2 --budget 4096
  python make_cache_final.py --split val --methods B0 B1 B2 P1 P2 P3 P4 --budget 2048

Feature statistics use a separate file per point budget. See README.md.
"""

from pathlib import Path

import make_cache_dev

RERUN = ("P1", "P2")
NO_FORMAL_CACHE = Path(__file__).parent / "_no_formal_cache_for_P1_P2"

_build_dev = make_cache_dev.build


def build(method, budget, split, seq, frame, device, formal_root):
    if method in RERUN:
        # make_cache_dev.build reduces the frame when no formal file exists
        return _build_dev(method, budget, split, seq, frame, device, NO_FORMAL_CACHE)
    return _build_dev(method, budget, split, seq, frame, device, formal_root)


make_cache_dev.build = build

if __name__ == "__main__":
    if NO_FORMAL_CACHE.exists():
        raise RuntimeError(f"{NO_FORMAL_CACHE} must not exist")
    make_cache_dev.main()
