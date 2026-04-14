"""
Steiner point generation strategies.

Strategy A: K-Means centroids — cluster the data and use centroids as Steiner points.
Strategy B: Sample-pair midpoints — sample random pairs, compute midpoints.

Both strategies produce synthetic "highway" points that improve graph navigability
by creating shortcuts in the Vamana proximity graph.
"""

import numpy as np
from typing import Tuple


# ==============================================================================
# Strategy A: K-Means Centroids
# ==============================================================================

def kmeans_plus_plus_init(data: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """K-means++ initialization for better initial centroids.

    Args:
        data: (n, d) array
        k: number of centroids
        rng: numpy random generator

    Returns:
        (k, d) array of initial centroids
    """
    n, d = data.shape
    centroids = np.empty((k, d), dtype=np.float32)

    # First centroid: random
    centroids[0] = data[rng.integers(n)]

    for i in range(1, k):
        # Compute distance from each point to nearest existing centroid
        dists = np.min(
            np.sum((data[:, np.newaxis, :] - centroids[np.newaxis, :i, :]) ** 2, axis=2),
            axis=1
        )
        # Sample proportional to squared distance
        probs = dists / dists.sum()
        centroids[i] = data[rng.choice(n, p=probs)]

    return centroids


def mini_batch_kmeans(data: np.ndarray, k: int,
                      batch_size: int = 1024,
                      n_iter: int = 100,
                      seed: int = 42) -> np.ndarray:
    """Mini-Batch K-Means clustering (no sklearn dependency).

    Args:
        data: (n, d) array of base points
        k: number of clusters (= number of Steiner points to generate)
        batch_size: mini-batch size per iteration
        n_iter: number of iterations
        seed: random seed

    Returns:
        (k, d) array of cluster centroids (the Steiner points)
    """
    rng = np.random.default_rng(seed)
    n, d = data.shape

    # Initialize centroids with k-means++ (on a subsample for speed)
    if n > 10000:
        subsample_idx = rng.choice(n, size=10000, replace=False)
        init_data = data[subsample_idx]
    else:
        init_data = data

    centroids = kmeans_plus_plus_init(init_data, k, rng)
    counts = np.ones(k, dtype=np.float32)  # per-centroid update counts

    for it in range(n_iter):
        # Sample a mini-batch
        batch_idx = rng.choice(n, size=min(batch_size, n), replace=False)
        batch = data[batch_idx]

        # Assign each point in batch to nearest centroid
        # Do this in chunks to avoid memory blowup
        chunk_size = 256
        assignments = np.empty(len(batch), dtype=np.int64)
        for start in range(0, len(batch), chunk_size):
            end = min(start + chunk_size, len(batch))
            chunk = batch[start:end]
            # (chunk_size, 1, d) - (1, k, d) -> (chunk_size, k)
            dists = np.sum((chunk[:, np.newaxis, :] - centroids[np.newaxis, :, :]) ** 2, axis=2)
            assignments[start:end] = np.argmin(dists, axis=1)

        # Update centroids with running mean
        for i in range(len(batch)):
            c = assignments[i]
            counts[c] += 1
            lr = 1.0 / counts[c]
            centroids[c] = (1 - lr) * centroids[c] + lr * batch[i]

    return centroids.astype(np.float32)


def generate_kmeans_steiner(data: np.ndarray, num_steiner: int,
                            seed: int = 42) -> np.ndarray:
    """Generate Steiner points via k-means centroids.

    Args:
        data: (n, d) base dataset
        num_steiner: number of Steiner points to generate

    Returns:
        (num_steiner, d) array of Steiner points
    """
    print(f"  Generating {num_steiner} k-means Steiner points...")
    centroids = mini_batch_kmeans(data, k=num_steiner, seed=seed)
    print(f"  Done. Centroid norms: mean={np.linalg.norm(centroids, axis=1).mean():.2f}")
    return centroids


# ==============================================================================
# Strategy B: Sample-Pair Midpoints
# ==============================================================================

def generate_midpoint_steiner(data: np.ndarray, num_steiner: int,
                              seed: int = 42) -> np.ndarray:
    """Generate Steiner points as midpoints of random point pairs.

    Args:
        data: (n, d) base dataset
        num_steiner: number of Steiner points to generate

    Returns:
        (num_steiner, d) array of Steiner points
    """
    print(f"  Generating {num_steiner} midpoint Steiner points...")
    rng = np.random.default_rng(seed)
    n = len(data)

    idx_a = rng.integers(0, n, size=num_steiner)
    idx_b = rng.integers(0, n, size=num_steiner)

    # Avoid self-pairs
    mask = idx_a == idx_b
    idx_b[mask] = (idx_b[mask] + 1) % n

    midpoints = ((data[idx_a] + data[idx_b]) / 2.0).astype(np.float32)

    # Stats
    pair_dists = np.linalg.norm(data[idx_a] - data[idx_b], axis=1)
    print(f"  Done. Pair distances: mean={pair_dists.mean():.2f}, "
          f"std={pair_dists.std():.2f}")
    return midpoints


# ==============================================================================
# Combined Steiner Generation
# ==============================================================================

STEINER_CONFIGS = {
    'km-5':  ('kmeans', 0.05),
    'km-10': ('kmeans', 0.10),
    'km-20': ('kmeans', 0.20),
    'km-50': ('kmeans', 0.50),
    'mp-5':  ('midpoint', 0.05),
    'mp-10': ('midpoint', 0.10),
    'mp-20': ('midpoint', 0.20),
    'mp-50': ('midpoint', 0.50),
}


def generate_steiner(data: np.ndarray, method: str, num_steiner: int,
                     seed: int = 42) -> np.ndarray:
    """Dispatch to the appropriate Steiner generation method.

    Args:
        data: (n, d) base dataset
        method: 'kmeans' or 'midpoint'
        num_steiner: number of Steiner points

    Returns:
        (num_steiner, d) Steiner points
    """
    if method == 'kmeans':
        return generate_kmeans_steiner(data, num_steiner, seed)
    elif method == 'midpoint':
        return generate_midpoint_steiner(data, num_steiner, seed)
    else:
        raise ValueError(f"Unknown Steiner method: {method}")


if __name__ == '__main__':
    # Quick test
    rng = np.random.default_rng(0)
    data = rng.normal(0, 1, (1000, 32)).astype(np.float32)

    km = generate_kmeans_steiner(data, 100)
    assert km.shape == (100, 32)
    assert km.dtype == np.float32

    mp = generate_midpoint_steiner(data, 100)
    assert mp.shape == (100, 32)
    assert mp.dtype == np.float32

    print("\nAll steiner_points self-tests passed!")
