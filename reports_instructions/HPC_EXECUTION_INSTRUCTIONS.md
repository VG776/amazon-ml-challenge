# HPC EXECUTION INSTRUCTIONS — V5 Full 2M Training & Inference

**For**: HPC operator running the training/inference pipeline  
**Prerequisite**: Agent has completed all coding + local validation (50k val)  
**Hardware**: 32 cores, 128GB RAM, CUDA GPU  
**Expected runtime**: ~12 hours total

---

## 📦 PRE-FLIGHT CHECKLIST (Verify Before Starting)

```bash
# 1. Confirm all agent-modified files exist
ls -la src/features_v4.py src/blocking_v4.py src/fallback_retrieval.py \
       src/train_lgbm_v5.py src/infer_test_v5.py

# 2. Confirm 2M training config exists
ls -la configs/train_s1_ids_2M.parquet

# 3. Verify GPU + LightGBM CUDA support
python -c "
import lightgbm as lgb
import numpy as np
d = lgb.Dataset(np.zeros((100, 10)), label=np.zeros(100))
lgb.train({'device': 'gpu', 'verbose': -1, 'num_threads': 4}, d, num_boost_round=1)
print('GPU OK')
"

# 4. Check disk space (need ~50GB for intermediates)
df -h /path/to/amazon-ml-challenge

# 5. Verify dataset paths
ls -la dataset/train/reference.parquet dataset/train/targets.parquet dataset/test/
```

**All checks must pass. If any fail, contact agent before proceeding.**

---

## 🚀 EXECUTION SEQUENCE (Run in Order, Wait for Each to Complete)

### STEP 1: Blocking on Full 2M S1 (~2-3 hours)

```bash
cd /path/to/amazon-ml-challenge

# Run blocking on ALL 2.2M S1 entities
python src/blocking_v4.py \
    --train-s1 configs/train_s1_ids_2M.parquet \
    --output outputs/train_candidate_pairs_2M.tsv \
    --targets dataset/train/targets.parquet \
    --reference dataset/train/reference.parquet

# Verify output
wc -l outputs/train_candidate_pairs_2M.tsv
# Should be ~20-40M lines (candidate pairs)
head -5 outputs/train_candidate_pairs_2M.tsv
```

**Expected**: `blocking_v4_report.json` created with candidate statistics.

---

### STEP 2: Features on 2M Candidates (~2-3 hours)

```bash
# Generate features for training pairs
python src/features_v4.py \
    --candidates outputs/train_candidate_pairs_2M.tsv \
    --output outputs/train_pair_features_v4_2M.parquet \
    --targets dataset/train/targets.parquet \
    --reference dataset/train/reference.parquet

# Verify output
python -c "
import polars as pl
df = pl.read_parquet('outputs/train_pair_features_v4_2M.parquet')
print(f'Rows: {len(df):,}')
print(f'Cols: {df.width}')
print(f'Features: {[c for c in df.columns if c not in [\"s1_id\", \"cand_id\", \"label\"]]}')
print(f'Label dist: {df[\"label\"].value_counts()}')
"
```

**Expected**: ~20-40M rows, 64+ feature columns, `num_blocking_passes` max ≥ 10.

---

### STEP 3: Train V5 Model on 2M (~6-8 hours)

```bash
# Train LightGBM on full 2M scale
python src/train_lgbm_v5.py \
    --sample-size 2200000 \
    --device cuda \
    --threads 32 \
    --train-parquet outputs/train_pair_features_v4_2M.parquet \
    --val-parquet outputs/val_pair_features_v4.parquet \
    --model-out models/lgbm_pairwise_v5.txt \
    --model-pkl models/lgbm_pairwise_v5.pkl \
    --importance-out outputs/phase10_feature_importance.json

# Verify model artifacts
ls -la models/lgbm_pairwise_v5.txt models/lgbm_pairwise_v5.pkl
# .txt should be > 50MB
head -20 models/lgbm_pairwise_v5.txt
```

**Critical**: This script MUST close DuckDB connection before loading feature matrix (staged memory). If OOM occurs, see Troubleshooting below.

---

### STEP 4: Threshold Tuning (Run Locally After Model Copy)

**Copy model back to local machine first**, then run:

```bash
# On LOCAL machine (not HPC):
python src/tune_threshold_v4.py \
    --model models/lgbm_pairwise_v5.txt \
    --val-parquet outputs/val_pair_features_v4.parquet \
    --out-threshold models/threshold_v4.json \
    --out-calibrator models/calibrator_v4.pkl

# Verify threshold ≠ 0.64 (V3 fallback)
cat models/threshold_v4.json
```

**Expected**: `threshold` ≈ 0.60-0.65, `macro_f05` ≥ 0.86.

---

### STEP 5: Test Inference on 1.73M (~2-3 hours)

```bash
# Back on HPC: copy threshold_v4.json + calibrator_v4.pkl to models/
# Then run full test inference
python src/infer_test_v5.py \
    --model models/lgbm_pairwise_v5.txt \
    --threshold models/threshold_v4.json \
    --calibrator models/calibrator_v4.pkl \
    --test-dir dataset/test \
    --targets dataset/train/targets.parquet \
    --reference dataset/train/reference.parquet \
    --output-matching outputs/matching_results.tsv \
    --output-candidates outputs/candidate_pairs.tsv

# Verify outputs
wc -l outputs/matching_results.tsv
# Must be 1,732,545 (header + 1,732,544 test entities)

wc -l outputs/candidate_pairs.tsv
# Should be ~66M lines
```

---

### STEP 6: Validate Submission Format

```bash
# Can run on HPC or local
python utils/validate_submission.py \
    --matching outputs/matching_results.tsv \
    --candidate outputs/candidate_pairs.tsv \
    --test-dir dataset/test

# Must output: "Validation PASSED" with zero errors
```

---

## 📋 COMPLETE COPY-PASTE COMMAND BLOCK

```bash
#!/bin/bash
set -euo pipefail

cd /path/to/amazon-ml-challenge

echo "========== STEP 1: Blocking 2M S1 =========="
python src/blocking_v4.py \
    --train-s1 configs/train_s1_ids_2M.parquet \
    --output outputs/train_candidate_pairs_2M.tsv \
    --targets dataset/train/targets.parquet \
    --reference dataset/train/reference.parquet

echo "========== STEP 2: Features 2M Candidates =========="
python src/features_v4.py \
    --candidates outputs/train_candidate_pairs_2M.tsv \
    --output outputs/train_pair_features_v4_2M.parquet \
    --targets dataset/train/targets.parquet \
    --reference dataset/train/reference.parquet

echo "========== STEP 3: Train V5 Model =========="
python src/train_lgbm_v5.py \
    --sample-size 2200000 \
    --device cuda \
    --threads 32 \
    --train-parquet outputs/train_pair_features_v4_2M.parquet \
    --val-parquet outputs/val_pair_features_v4.parquet \
    --model-out models/lgbm_pairwise_v5.txt \
    --model-pkl models/lgbm_pairwise_v5.pkl \
    --importance-out outputs/phase10_feature_importance.json

echo "========== STEP 4: Threshold Tuning (RUN LOCALLY) =========="
echo "COPY models/lgbm_pairwise_v5.txt to local, then run:"
echo "python src/tune_threshold_v4.py --model models/lgbm_pairwise_v5.txt --val-parquet outputs/val_pair_features_v4.parquet"
echo "Then copy models/threshold_v4.json and models/calibrator_v4.pkl back to HPC"

echo "========== STEP 5: Test Inference =========="
python src/infer_test_v5.py \
    --model models/lgbm_pairwise_v5.txt \
    --threshold models/threshold_v4.json \
    --calibrator models/calibrator_v4.pkl \
    --test-dir dataset/test \
    --targets dataset/train/targets.parquet \
    --reference dataset/train/reference.parquet \
    --output-matching outputs/matching_results.tsv \
    --output-candidates outputs/candidate_pairs.tsv

echo "========== STEP 6: Validate =========="
python utils/validate_submission.py \
    --matching outputs/matching_results.tsv \
    --candidate outputs/candidate_pairs.tsv \
    --test-dir dataset/test

echo "========== DONE =========="
```

---

## ⚠️ TROUBLESHOOTING

### OOM During Training (Step 3)
If `train_lgbm_v5.py` OOMs:

```bash
# Option A: Reduce max_bin and min_data_in_bin (edit train_lgbm_v5.py)
# params['max_bin'] = 127
# params['min_data_in_bin'] = 5

# Option B: Use CPU with more threads (slower but fits RAM)
# --device cpu --threads 32

# Option C: Chunked training (if train_lgbm_v5.py supports --chunk-size)
# --chunk-size 5000000

# Option D: Sample to 1.5M as last resort
# --sample-size 1500000
```

### Blocking/Features Too Slow
- Ensure DuckDB `max_memory='96GB'` and `threads=32` in code
- Check `PRAGMA threads=32;` is executed
- Monitor with `htop` — should use all 32 cores

### GPU Not Used
```bash
# Verify LightGBM built with GPU
python -c "import lightgbm as lgb; print(lgb.__version__); print('GPU:', lgb.basic._LIB_LIGHTGBM)"
# If GPU not detected, reinstall: pip install lightgbm --install-option=--gpu
# Or: conda install -c conda-forge lightgbm
```

### Disk Full
```bash
# Clean intermediates after each step if needed
# After Step 1: keep train_candidate_pairs_2M.tsv
# After Step 2: can delete train_candidate_pairs_2M.tsv if space critical
# After Step 3: keep model artifacts
```

---

## 📁 EXPECTED ARTIFACTS AFTER COMPLETION

| File | Size (approx) | Description |
|------|---------------|-------------|
| `outputs/train_candidate_pairs_2M.tsv` | 2-4 GB | 2M S1 candidate pairs |
| `outputs/train_pair_features_v4_2M.parquet` | 8-15 GB | Feature matrix |
| `models/lgbm_pairwise_v5.txt` | 50-100 MB | Trained model |
| `models/lgbm_pairwise_v5.pkl` | 50-100 MB | Pickled model |
| `models/threshold_v4.json` | < 1 KB | Tuned threshold |
| `models/calibrator_v4.pkl` | < 1 MB | Isotonic calibrator |
| `outputs/matching_results.tsv` | 80-100 MB | Final predictions |
| `outputs/candidate_pairs.tsv` | 800 MB - 1 GB | Test candidates |

---

## ✅ SUCCESS CRITERIA

| Checkpoint | Command | Expected |
|------------|---------|----------|
| Blocking done | `wc -l outputs/train_candidate_pairs_2M.tsv` | > 15M lines |
| Features done | `python -c "import polars as pl; print(len(pl.read_parquet('outputs/train_pair_features_v4_2M.parquet')))"` | > 15M rows |
| Model trained | `ls -la models/lgbm_pairwise_v5.txt` | > 50 MB |
| Threshold tuned | `cat models/threshold_v4.json` | `"threshold": 0.6x`, `"macro_f05": > 0.86` |
| Inference done | `wc -l outputs/matching_results.tsv` | 1,732,545 |
| Validation | `python utils/validate_submission.py ...` | **PASSED** |

---

## 🆘 ESCALATION

If any step fails or produces unexpected results:

1. **Save all logs** (stdout/stderr)
2. **Note exact error message and step**
3. **Contact agent** with:
   - Which step failed
   - Full error traceback
   - `blocking_v4_report.json` / `features_v4_report.json` if available
   - GPU memory usage (`nvidia-smi`) and RAM usage (`free -h`)

**Do not proceed to next step until current step passes verification.**

---

## 📞 CONTACT

Agent: [your contact method]  
Expected completion: ~12 hours from Step 1 start  
Submission deadline: TODAY