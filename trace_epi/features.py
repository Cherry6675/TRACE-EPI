from typing import Tuple

import numpy as np


def build_csr_neighbors(n: int, src: np.ndarray, dst: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    order = np.argsort(src, kind="stable")
    src_sorted, dst_sorted = src[order], dst[order]
    counts = np.bincount(src_sorted, minlength=n)
    offsets = np.zeros(n + 1, dtype=np.int64)
    offsets[1:] = np.cumsum(counts)
    return offsets, dst_sorted.astype(np.int64, copy=False)


def monte_carlo_diffusion(
    n: int,
    src: np.ndarray,
    dst: np.ndarray,
    steps: int,
    walkers: int,
    seed: int,
) -> np.ndarray:
    """估计惰性随机游走的返回概率，输出为 [n, steps]。"""
    rng = np.random.default_rng(seed)
    offsets, neighbors = build_csr_neighbors(n, src, dst)
    degree = offsets[1:] - offsets[:-1]
    origins = np.repeat(np.arange(n, dtype=np.int64), walkers)
    current = origins.copy()
    returns = np.zeros((n, steps), dtype=np.float32)

    for step in range(steps):
        deg = degree[current]
        move = (rng.random(current.size) >= 0.5) & (deg > 0)
        moving = np.flatnonzero(move)
        if moving.size:
            positions = offsets[current[moving]] + (rng.random(moving.size) * deg[moving]).astype(np.int64)
            current[moving] = neighbors[positions]

        returns[:, step] = (current == origins).reshape(n, walkers).mean(axis=1)

    return returns
