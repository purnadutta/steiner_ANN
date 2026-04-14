#!/bin/bash
# ============================================================
# Setup: Apply Steiner patches to ParlayANN and build
# ============================================================
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT_DIR="$(dirname "$SCRIPT_DIR")"
PARLAYANN_DIR="${ROOT_DIR}/ParlayANN"
PATCH_DIR="${ROOT_DIR}/parlayann_patch"

echo "=== Applying Steiner point patches to ParlayANN ==="

# Backup originals
echo "Backing up original files..."
cp "${PARLAYANN_DIR}/algorithms/utils/check_nn_recall.h" \
   "${PARLAYANN_DIR}/algorithms/utils/check_nn_recall.h.orig"
cp "${PARLAYANN_DIR}/algorithms/bench/neighborsTime.C" \
   "${PARLAYANN_DIR}/algorithms/bench/neighborsTime.C.orig"
cp "${PARLAYANN_DIR}/algorithms/vamana/neighbors.h" \
   "${PARLAYANN_DIR}/algorithms/vamana/neighbors.h.orig"

# Apply patches
echo "Copying patched files..."
cp "${PATCH_DIR}/check_nn_recall_steiner.h" \
   "${PARLAYANN_DIR}/algorithms/utils/check_nn_recall.h"
cp "${PATCH_DIR}/neighborsTime_steiner.C" \
   "${PARLAYANN_DIR}/algorithms/bench/neighborsTime.C"
cp "${PATCH_DIR}/neighbors_steiner.h" \
   "${PARLAYANN_DIR}/algorithms/vamana/neighbors.h"

echo "Patches applied successfully."

# Build
echo ""
echo "=== Building ParlayANN Vamana ==="
cd "${PARLAYANN_DIR}/algorithms/vamana"
make clean 2>/dev/null || true
make
echo ""
echo "=== Build complete ==="
echo "Binary: ${PARLAYANN_DIR}/algorithms/vamana/neighbors"
ls -la neighbors
