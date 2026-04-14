"""
Generate a synthetic clustered dataset for the Steiner points experiment.

Creates a Gaussian mixture model with n_clusters clusters in d dimensions.
Clustered data benefits more from Steiner points than uniform random data
because there is real structure for the Steiner points to exploit.

Outputs:
  - base.fbin:    Base dataset (n points, d dimensions)
  - queries.fbin: Query points (n_queries points, d dimensions)
"""

import argparse
import numpy as np
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from fbin_utils import write_fbin


def generate_clustered_data(n: int, d: int, n_clusters: int,
                            cluster_std: float = 1.0,
                            seed: int = 42) -> np.ndarray:
    """Generate clustered data from a Gaussian mixture model.

    Args:
        n: Total number of points
        d: Dimensionality
        n_clusters: Number of Gaussian clusters
        cluster_std: Standard deviation within each cluster
        seed: Random seed for reproducibility

    Returns:
        Array of shape (n, d), dtype float32
    """
    rng = np.random.default_rng(seed)

    # Place cluster centers spread out in the space
    # Centers are sampled from N(0, 10) so clusters are well-separated
    centers = rng.normal(0, 10, size=(n_clusters, d)).astype(np.float32)

    # Assign each point to a random cluster
    assignments = rng.integers(0, n_clusters, size=n)

    # Generate points around their assigned cluster centers
    data = np.empty((n, d), dtype=np.float32)
    for i in range(n):
        c = assignments[i]
        data[i] = centers[c] + rng.normal(0, cluster_std, size=d).astype(np.float32)

    # Shuffle so cluster order is random
    rng.shuffle(data)
    return data


def generate_queries(data: np.ndarray, n_queries: int,
                     noise_std: float = 0.5,
                     seed: int = 123) -> np.ndarray:
    """Generate query points by perturbing random base points.

    This ensures queries are in similar regions as the data,
    making the search problem meaningful (not searching for
    points in empty space).

    Args:
        data: Base dataset, shape (n, d)
        n_queries: Number of queries to generate
        noise_std: How much to perturb the base points
        seed: Random seed

    Returns:
        Array of shape (n_queries, d), dtype float32
    """
    rng = np.random.default_rng(seed)
    n, d = data.shape

    # Pick random base points to perturb
    indices = rng.integers(0, n, size=n_queries)
    queries = data[indices].copy()

    # Add small noise
    queries += rng.normal(0, noise_std, size=(n_queries, d)).astype(np.float32)
    return queries


def main():
    parser = argparse.ArgumentParser(
        description='Generate synthetic clustered dataset for Steiner experiment')
    parser.add_argument('--n', type=int, default=10000,
                        help='Number of base points (default: 10000)')
    parser.add_argument('--d', type=int, default=128,
                        help='Dimensionality (default: 128)')
    parser.add_argument('--n_queries', type=int, default=1000,
                        help='Number of query points (default: 1000)')
    parser.add_argument('--n_clusters', type=int, default=8,
                        help='Number of Gaussian clusters (default: 8)')
    parser.add_argument('--cluster_std', type=float, default=1.0,
                        help='Std dev within clusters (default: 1.0)')
    parser.add_argument('--out_dir', type=str, required=True,
                        help='Output directory for .fbin files')
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    print(f"Generating {args.n} base points in {args.d}D "
          f"with {args.n_clusters} clusters...")
    data = generate_clustered_data(
        args.n, args.d, args.n_clusters, args.cluster_std)

    print(f"Generating {args.n_queries} query points...")
    queries = generate_queries(data, args.n_queries)

    base_path = os.path.join(args.out_dir, 'base.fbin')
    query_path = os.path.join(args.out_dir, 'queries.fbin')

    write_fbin(base_path, data)
    write_fbin(query_path, queries)

    # Print some stats
    print(f"\nDataset statistics:")
    print(f"  Base:    mean norm = {np.linalg.norm(data, axis=1).mean():.2f}, "
          f"std = {np.linalg.norm(data, axis=1).std():.2f}")
    print(f"  Queries: mean norm = {np.linalg.norm(queries, axis=1).mean():.2f}, "
          f"std = {np.linalg.norm(queries, axis=1).std():.2f}")

    # Quick sanity: average pairwise distance (sample)
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(data), size=(1000, 2))
    dists = np.linalg.norm(data[idx[:, 0]] - data[idx[:, 1]], axis=1)
    print(f"  Sample pairwise distances: mean={dists.mean():.2f}, "
          f"std={dists.std():.2f}, min={dists.min():.2f}, max={dists.max():.2f}")


if __name__ == '__main__':
    main()
