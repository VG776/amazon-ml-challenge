#!/usr/bin/env bash
# ==============================================================================
# Amazon ML Challenge 2026 - V5 Full 2M S1 Training & Execution Pipeline
# For execution on HPC Cluster (32 Cores, 128 GB RAM, CUDA GPU)
# ==============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "=============================================================================="
echo "AMAZON ML CHALLENGE 2026 - V5 FULL 2M PIPELINE EXECUTION ON HPC"
echo "Host: $(hostname)"
echo "Date: $(date)"
echo "Working Directory: $PWD"
echo "=============================================================================="

# Ensure directories exist
mkdir -p configs outputs models output

# Preflight check: Python environment
echo -e "\n[0/4] Checking Python Environment & Hardware..."
python -c "
import sys, lightgbm, duckdb, polars, sklearn, scipy
print(f'Python: {sys.version}')
print(f'LightGBM: {lightgbm.__version__}')
print(f'DuckDB: {duckdb.__version__}')
print(f'Polars: {polars.__version__}')
"

# Step 1: V5 Blocking on 2M S1 Entities (16 passes: Union 5 + Adaptive TF-IDF X/Y)
if [ ! -f configs/train_s1_ids_2M.parquet ]; then
    echo "configs/train_s1_ids_2M.parquet not found. Auto-generating 2M training split..."
    python src/train_lgbm_v5.py --dry-run
fi

echo -e "\n=============================================================================="
echo "[1/4] Running V5 Blocking on ~2.2M Training Entities..."
echo "=============================================================================="
python src/blocking_v4.py \
    --train-s1 configs/train_s1_ids_2M.parquet \
    --output outputs/train_candidate_pairs_2M.tsv \
    --threads 32

echo "Candidate blocking complete. Artifact: outputs/train_candidate_pairs_2M.tsv"

# Step 2: V5 Pairwise Feature Engineering (66 Features)
echo -e "\n=============================================================================="
echo "[2/4] Generating 66 Pairwise Features for 2M Candidates..."
echo "=============================================================================="
python src/features_v4.py \
    --candidates outputs/train_candidate_pairs_2M.tsv \
    --s1-ids configs/train_s1_ids_2M.parquet \
    --output outputs/train_pair_features_v4_2M.parquet \
    --threads 32

echo "Feature generation complete. Artifact: outputs/train_pair_features_v4_2M.parquet"

# Step 3: Train LightGBM V5 Pairwise Model on 2.2M scale
echo -e "\n=============================================================================="
echo "[3/4] Training LightGBM V5 Model on 2.2M S1 Candidates (GPU / 32 threads)..."
echo "=============================================================================="
python src/train_lgbm_v5.py \
    --sample-size 2200000 \
    --device cuda \
    --threads 32 \
    --rounds 2500

echo "Training complete. Model Artifact: models/lgbm_pairwise_v5.txt"

# Step 4: Tune Threshold on Validation Split
echo -e "\n=============================================================================="
echo "[4/4] Tuning Threshold on V5 Validation Features..."
echo "=============================================================================="
python src/tune_threshold_v4.py \
    --model models/lgbm_pairwise_v5.txt \
    --val-parquet outputs/val_pair_features_v4.parquet

echo "Threshold tuning complete. Config: models/threshold_v4.json"

# Step 5: Test Inference (Optional / Next step)
echo -e "\n=============================================================================="
echo "HPC PIPELINE EXECUTION FINISHED SUCCESSFULLY!"
echo "To run test inference on the 1.73M test set, execute:"
echo "  python src/infer_test_v5.py --threads 32"
echo "  python utils/validate_submission.py --matching output/matching_results.tsv --candidate output/candidate_pairs.tsv --test-dir dataset/test"
echo "=============================================================================="
