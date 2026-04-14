# Steiner Points for Graph-Based ANN Search

Investigating whether inserting **Steiner points** (synthetic "highway" nodes) into a dataset before building a [Vamana/DiskANN](https://github.com/microsoft/DiskANN) graph index can reduce the number of distance computations needed to achieve a given recall level.

Built on top of [ParlayANN](https://github.com/cmuparlay/ParlayANN) (CMU's parallel ANN library).

## Idea

Standard graph-based ANN indices (Vamana, HNSW, etc.) build a proximity graph over the dataset and search it via greedy/beam search. Adding well-placed synthetic points can create "shortcuts" in the graph, letting beam search reach the correct neighborhood faster with fewer distance computations.

Two Steiner point generation strategies are compared:

- **K-Means centroids** — run k-means with large k on the base data, insert centroids
- **Midpoints** — sample random pairs from the base data, insert their midpoints

Each strategy is tested at 4 ratios (5%, 10%, 20%, 50% of base size) against a no-Steiner baseline.

## Project Structure

```
data_prep/
  generate_dataset.py      # Clustered Gaussian mixture data generator
  steiner_points.py        # K-means centroid & midpoint Steiner generators
  build_augmented.py       # Concatenate base + Steiner, write .fbin files
  compute_groundtruth.py   # Brute-force exact KNN for ground truth
  fbin_utils.py            # Read/write ParlayANN .fbin/.ibin formats

parlayann_patch/
  neighborsTime_steiner.C  # Adds -n_base CLI arg to ParlayANN main
  neighbors_steiner.h      # Threads n_base through ANN() calls
  check_nn_recall_steiner.h # Filters Steiner points from search results before recall computation

scripts/
  setup.sh                 # Copies patches into ParlayANN and builds
  run_experiment.sh        # Full pipeline: data gen → build → query → CSV

analysis/
  plot_results.py          # Generates recall vs distance-computation plots
```

## Prerequisites

- C++17 compiler (clang++ or g++)
- Python 3.8+ with NumPy
- [ParlayANN](https://github.com/cmuparlay/ParlayANN) cloned alongside this repo

## Quick Start

```bash
# 1. Clone ParlayANN into this directory
git clone --recursive https://github.com/cmuparlay/ParlayANN.git

# 2. Apply patches and build Vamana
bash scripts/setup.sh

# 3. Smoke test (2K points, 3 configs)
bash scripts/run_experiment.sh --small

# 4. Full experiment (10K points, 9 configs)
bash scripts/run_experiment.sh

# 5. Plot results
python3 analysis/plot_results.py --results_dir results
```

## macOS ARM (Apple Silicon) Notes

The patches include fixes for building ParlayANN on Apple Silicon:
- Removes x86-specific compiler flags (`-mcx16`, `-march=native`)
- Guards `#include <x86intrin.h>` with architecture checks
- Wraps `MADV_HUGEPAGE` (Linux-only) with `#ifdef`

## Key Metric

The primary comparison metric is **average distance computations vs recall@10**. ParlayANN already tracks distance computations internally (`full_dist_cmps` in beam search). The patch adds a `-n_base` parameter so that Steiner point indices are filtered out of search results before computing recall — queries are answered using only real data points.
