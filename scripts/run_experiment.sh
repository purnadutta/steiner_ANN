#!/bin/bash
# ============================================================
# Run the full Steiner point experiment
#
# This script:
#   1. Generates the synthetic dataset
#   2. Computes ground truth
#   3. Builds augmented datasets with Steiner points
#   4. For each config: builds Vamana graph, queries, collects results
#   5. Results are written as CSVs that the plotting script reads
#
# Usage:
#   bash scripts/run_experiment.sh [--small]  # --small for quick test
# ============================================================
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT_DIR="$(dirname "$SCRIPT_DIR")"
DATA_DIR="${ROOT_DIR}/data"
RESULTS_DIR="${ROOT_DIR}/results"
DATA_PREP="${ROOT_DIR}/data_prep"
VAMANA_BIN="${ROOT_DIR}/ParlayANN/algorithms/vamana/neighbors"

# ============ PARAMETERS ============
N=10000          # Number of base points
D=128            # Dimensionality
N_QUERIES=1000   # Number of queries
N_CLUSTERS=8     # Gaussian mixture clusters
K=10             # k-NN to retrieve

# Vamana build parameters
R=64             # Degree bound
L_BUILD=128      # Beam width for build
ALPHA=1.2        # Pruning parameter
NUM_PASSES=2     # Build passes

# Steiner configs to run
CONFIGS=("baseline" "km-5" "km-10" "km-20" "km-50" "mp-5" "mp-10" "mp-20" "mp-50")

# Quick test mode
if [[ "$1" == "--small" ]]; then
    echo "=== QUICK TEST MODE ==="
    N=2000
    N_QUERIES=200
    CONFIGS=("baseline" "km-10" "mp-10")
fi

# ============ SETUP ============
mkdir -p "${DATA_DIR}" "${RESULTS_DIR}"

if [ ! -f "${VAMANA_BIN}" ]; then
    echo "ERROR: Vamana binary not found at ${VAMANA_BIN}"
    echo "Run 'bash scripts/setup.sh' first to build ParlayANN"
    exit 1
fi

# ============ STEP 1: Generate Dataset ============
echo ""
echo "============================================"
echo "STEP 1: Generating dataset (${N} points, ${D}D, ${N_CLUSTERS} clusters)"
echo "============================================"
python3 "${DATA_PREP}/generate_dataset.py" \
    --n ${N} --d ${D} \
    --n_queries ${N_QUERIES} \
    --n_clusters ${N_CLUSTERS} \
    --out_dir "${DATA_DIR}"

# ============ STEP 2: Compute Ground Truth ============
echo ""
echo "============================================"
echo "STEP 2: Computing ground truth (brute force ${K}-NN)"
echo "============================================"
python3 "${DATA_PREP}/compute_groundtruth.py" \
    --base "${DATA_DIR}/base.fbin" \
    --queries "${DATA_DIR}/queries.fbin" \
    --k ${K} \
    --output "${DATA_DIR}/groundtruth"

# ============ STEP 3: Build Augmented Datasets ============
echo ""
echo "============================================"
echo "STEP 3: Building augmented datasets with Steiner points"
echo "============================================"
python3 "${DATA_PREP}/build_augmented.py" \
    --base "${DATA_DIR}/base.fbin" \
    --out_dir "${DATA_DIR}" \
    --configs ${CONFIGS[@]}

# ============ STEP 4: Build & Query Each Config ============
echo ""
echo "============================================"
echo "STEP 4: Running Vamana build + query for each config"
echo "============================================"

for CONFIG in "${CONFIGS[@]}"; do
    echo ""
    echo ">>> Config: ${CONFIG} <<<"

    DATA_FILE="${DATA_DIR}/${CONFIG}.fbin"
    GRAPH_FILE="${DATA_DIR}/graph_${CONFIG}.bin"
    RES_FILE="${RESULTS_DIR}/results_${CONFIG}.csv"

    if [ ! -f "${DATA_FILE}" ]; then
        echo "  WARNING: ${DATA_FILE} not found, skipping"
        continue
    fi

    # Determine n_base for this config
    if [[ "${CONFIG}" == "baseline" ]]; then
        N_BASE=0  # 0 means no Steiner filtering
    else
        N_BASE=${N}  # Real base points are indices [0, N)
    fi

    echo "  Building Vamana graph (R=${R}, L=${L_BUILD}, alpha=${ALPHA})..."
    ${VAMANA_BIN} \
        -R ${R} -L ${L_BUILD} -alpha ${ALPHA} \
        -num_passes ${NUM_PASSES} \
        -data_type float -dist_func Euclidian \
        -base_path "${DATA_FILE}" \
        -graph_outfile "${GRAPH_FILE}" \
        2>&1 | tee "${RESULTS_DIR}/build_${CONFIG}.log"

    echo "  Querying with ground truth (n_base=${N_BASE})..."
    ${VAMANA_BIN} \
        -R ${R} -L ${L_BUILD} -alpha ${ALPHA} \
        -data_type float -dist_func Euclidian \
        -base_path "${DATA_FILE}" \
        -graph_path "${GRAPH_FILE}" \
        -query_path "${DATA_DIR}/queries.fbin" \
        -gt_path "${DATA_DIR}/groundtruth" \
        -res_path "${RES_FILE}" \
        -n_base ${N_BASE} \
        -verbose \
        2>&1 | tee "${RESULTS_DIR}/query_${CONFIG}.log"

    echo "  Results written to ${RES_FILE}"
done

echo ""
echo "============================================"
echo "STEP 5: All experiments complete!"
echo "============================================"
echo "Results in: ${RESULTS_DIR}/"
ls -la "${RESULTS_DIR}/"*.csv 2>/dev/null || echo "  (no CSV files found)"
echo ""
echo "Now run: python3 analysis/plot_results.py --results_dir ${RESULTS_DIR}"
