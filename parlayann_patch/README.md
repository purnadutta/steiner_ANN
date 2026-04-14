# ParlayANN Patches for Steiner Point Experiment

## Overview

These patches modify ParlayANN to support Steiner point filtering during recall computation.

### What changes

1. **`neighborsTime.C`** — Add `-n_base` CLI argument to specify where real data ends and Steiner points begin.
2. **`check_nn_recall.h`** — Filter Steiner indices (>= n_base) from search results before computing recall. Distance computations are NOT affected (we still count all of them including traversal through Steiner nodes).

### How to apply

```bash
cd ParlayANN
# Apply the patch
git apply ../parlayann_patch/steiner_filter.patch

# Or manually copy the modified files:
cp ../parlayann_patch/check_nn_recall_steiner.h algorithms/utils/check_nn_recall.h
cp ../parlayann_patch/neighborsTime_steiner.C algorithms/bench/neighborsTime.C
```

### Key design decision

Steiner points participate fully in the graph:
- They are connected during index build
- They are traversed during beam search (distance computations to/from them are counted)
- They are only filtered from the **final result set** before recall is checked

This means the distance computation count reflects the TRUE cost of search (including all Steiner traversals), while recall measures accuracy on real data only.
