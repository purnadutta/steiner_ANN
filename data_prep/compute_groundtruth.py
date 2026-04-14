"""
Compute brute-force exact K nearest neighbors for a query set.

Ground truth is ALWAYS computed against the original base data only
(no Steiner points). This file is shared across all experiment configs.

Output format: .ibin (ParlayANN ground truth format)
  Header: [num_queries (uint32), k (uint32)]
  Body:   num_queries * k int32 indices
  Footer: num_queries * k float32 distances
"""

import argparse
import numpy as np
import os
import sys
import struct

sys.path.insert(0, os.path.dirname(__file__))
from fbin_utils import read_fbin


def compute_groundtruth(base: np.ndarray, queries: np.ndarray,
                        k: int) -> tuple:
    """Compute exact k-NN via brute force.

    Args:
        base: (n, d) base points
        queries: (nq, d) query points
        k: number of nearest neighbors

    Returns:
        (indices, distances) where:
            indices: (nq, k) int32 array of neighbor indices
            distances: (nq, k) float32 array of distances
    """
    n, d = base.shape
    nq = queries.shape[0]

    indices = np.empty((nq, k), dtype=np.int32)
    distances = np.empty((nq, k), dtype=np.float32)

    # Process in chunks to manage memory
    chunk_size = 100
    for start in range(0, nq, chunk_size):
        end = min(start + chunk_size, nq)
        q_chunk = queries[start:end]  # (chunk, d)

        # Compute all pairwise distances: (chunk, n)
        # ||q - b||^2 = ||q||^2 + ||b||^2 - 2*q.b
        q_norms = np.sum(q_chunk ** 2, axis=1, keepdims=True)  # (chunk, 1)
        b_norms = np.sum(base ** 2, axis=1, keepdims=True).T   # (1, n)
        dists = q_norms + b_norms - 2 * q_chunk @ base.T       # (chunk, n)

        # Clamp numerical errors
        dists = np.maximum(dists, 0.0)

        # Get top-k (argpartition is O(n) per query, faster than full sort)
        if k < n:
            top_k_idx = np.argpartition(dists, k, axis=1)[:, :k]
        else:
            top_k_idx = np.argsort(dists, axis=1)[:, :k]

        # Sort the top-k by distance
        for i in range(end - start):
            sorted_order = np.argsort(dists[i, top_k_idx[i]])
            indices[start + i] = top_k_idx[i][sorted_order]
            distances[start + i] = np.sqrt(dists[i, top_k_idx[i][sorted_order]])

        if (start // chunk_size) % 5 == 0:
            print(f"  Processed {end}/{nq} queries...")

    return indices, distances


def write_groundtruth(path: str, indices: np.ndarray, distances: np.ndarray) -> None:
    """Write ground truth in ParlayANN's .ibin format.

    ParlayANN expects:
      [num_queries (uint32)] [k (uint32)]
      [num_queries * k int32 indices]
      [num_queries * k float32 distances]
    """
    nq, k = indices.shape
    with open(path, 'wb') as f:
        f.write(struct.pack('<II', nq, k))
        f.write(indices.astype(np.int32).tobytes())
        f.write(distances.astype(np.float32).tobytes())
    print(f"  Wrote ground truth to {path}: {nq} queries, k={k}")


def main():
    parser = argparse.ArgumentParser(
        description='Compute brute-force ground truth for ANN evaluation')
    parser.add_argument('--base', type=str, required=True,
                        help='Path to base.fbin')
    parser.add_argument('--queries', type=str, required=True,
                        help='Path to queries.fbin')
    parser.add_argument('--k', type=int, default=10,
                        help='Number of nearest neighbors (default: 10)')
    parser.add_argument('--output', type=str, required=True,
                        help='Output path for ground truth file')
    args = parser.parse_args()

    print(f"Loading base from {args.base}...")
    base = read_fbin(args.base)
    print(f"  Loaded {base.shape[0]} points, {base.shape[1]} dimensions")

    print(f"Loading queries from {args.queries}...")
    queries = read_fbin(args.queries)
    print(f"  Loaded {queries.shape[0]} queries, {queries.shape[1]} dimensions")

    print(f"Computing {args.k}-NN ground truth (brute force)...")
    indices, distances = compute_groundtruth(base, queries, args.k)

    # Sanity checks
    assert np.all(indices >= 0) and np.all(indices < base.shape[0])
    assert np.all(distances[:, 0] <= distances[:, -1])  # sorted
    print(f"  Distance stats: min={distances.min():.4f}, "
          f"mean={distances.mean():.4f}, max={distances.max():.4f}")

    write_groundtruth(args.output, indices, distances)


if __name__ == '__main__':
    main()
