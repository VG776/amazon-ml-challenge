# AGENT EXECUTION PROMPT — Implement V5 Full 2M Pipeline

**Read and execute**: `/Users/saatwik/Documents/Amazon_ml_challenge/amazon-ml-challenge/reports_instructions/final_execution_plan_v5.md`

---

## YOUR ROLE: CODE ONLY

You are the **coding agent**. You write ALL code. You do NOT run training/inference at scale.

| You (Agent) | HPC (Separate) |
|-------------|----------------|
| Write/modify Python files | Run blocking on 2M S1 |
| Run LOCAL validation checks (50k val) | Run features on 2M candidates |
| Verify candidate recall ≥ 85% | Train LightGBM on 2M (19.9M+ pairs) |
| Create config files | Run test inference on 1.73M |
| Hand off code to HPC | Generate submission files |

---

## FILES YOU MUST CREATE / MODIFY (In Order)

### 1. `src/features_v4.py` — FIX PROVENANCE (PRIORITY 0)
**Current bug**: Only computes 4/14 pass provenance flags (C, S, E, W). Missing: F, H, I, J, M, P, Q, R, U, V.

**Action**: Add 10 SQL blocks + LEFT JOINs in final query (lines 461-526). Mirror `blocking_v4.py` pass logic exactly.

```python
# For EACH missing pass (F, H, I, J, M, P, Q, R, U, V):
# 1. CREATE OR REPLACE TABLE pass_{k}_prov AS
#    SELECT c.s1_id, c.cand_id FROM raw_candidates c
#    INNER JOIN active_s1 s ON c.s1_id = s.entity_id
#    INNER JOIN targets t ON c.cand_id = t.entity_id
#    WHERE s.country = t.country AND <pass-specific key match>
#
# 2. In final pairs query, add:
#    LEFT JOIN pass_{k}_prov p{k} ON c.s1_id = p{k}.s1_id AND c.cand_id = p{k}.cand_id
#    CASE WHEN p{k}.s1_id IS NOT NULL THEN 1 ELSE 0 END AS blocked_by_pass_{k}
```

**Reference**: `blocking_v4.py` lines for each pass key formulation.

---

### 2. `src/fallback_retrieval.py` — CREATE NEW (PRIORITY 1)
**Purpose**: Adaptive TF-IDF fallback for low-candidate S1 entities.

```python
"""
Adaptive TF-IDF Retrieval for Low-Candidate S1 Entities
- Fits char_wb n-gram TF-IDF per country on ALL targets (offline, once)
- At blocking time: only S1 with ≤5 Union 5 candidates get fallback
- Budget: 0→30, 1-2→20, 3-5→15, 6-10→10, >10→0
- Guardrail: cosine ≥ 0.65 + (postal_compatible OR addr_jaccard > 0.3)
"""

class AdaptiveTFIDFFallback:
    def __init__(self, targets_df, country_col='country'):
        # Fit TF-IDF vectorizers per country on targets.norm_name and targets.norm_addr
        # analyzer='char_wb', ngram_range=(3,5), sublinear_tf=True
        # max_features: India=80K, US=60K, France=30K, default=50K
        pass
    
    def get_fallback_candidates(self, s1_row, union5_candidates, max_budget):
        # Returns list of (cand_id, score, pass_type) for name + addr fallback
        pass
```

**Must expose**: `build_indexes(targets_parquet_path)` and `query_fallback(s1_id, s1_country, s1_norm_name, s1_norm_addr, current_cand_count)`

---

### 3. `src/blocking_v4.py` — ADD PASS X/Y INTEGRATION
**Location**: After Union 5 computed, before export.

```python
# After line where union5_candidates is created:
# 1. Compute per-S1 candidate counts
# 2. Initialize AdaptiveTFIDFFallback (load or build indexes)
# 3. For each S1 with count ≤ 5:
#      fallback_pairs = fallback.query_fallback(...)
#      union5_candidates = union5_candidates.union(fallback_pairs)
# 4. Add blocked_by_pass_x, blocked_by_pass_y columns
# 5. Deduplicate on (s1_id, cand_id)
```

**Critical**: Reuse the same streaming export pattern (pre-sort + Arrow batch) — do NOT revert to STRING_AGG.

---

### 4. `src/features_v4.py` — ADD PASS X/Y FEATURES
**Two additions**:
1. **Provenance flags** for Pass X and Y (same pattern as Task 1 fix)
2. **6 continuous TF-IDF features**:
   - `tfidf_name_cosine`, `tfidf_name_rank`, `tfidf_name_gap`
   - `tfidf_addr_cosine`, `tfidf_addr_rank`, `tfidf_addr_gap`

Compute these by joining against the TF-IDF fallback results stored during blocking.

---

### 5. `src/train_lgbm_v5.py` — CREATE NEW (from v4)
**Key changes from `train_lgbm_v4.py`**:
- `--sample-size 2200000` (full 2.2M S1)
- Load `configs/train_s1_ids_2M.parquet`
- **Staged memory**: Close DuckDB connection BEFORE loading feature matrix
- **Chunked training option**: If OOM risk, use LightGBM's `Dataset` streaming or Dask
- Parameters optimized for 2M scale (may need more trees, adjusted learning rate)

```python
# Critical memory staging:
con = duckdb.connect()
# ... blocking + features generation ...
con.close()  # MUST close before loading 2M feature matrix

# Then load features and train
import lightgbm as lgb
# train with device='gpu', num_threads=32
```

---

### 6. `src/infer_test_v5.py` — CREATE NEW (from v4)
**Key changes from `infer_test_v4.py`**:
- Load `models/lgbm_pairwise_v5.txt` (V5 model)
- Load `models/threshold_v4.json` (tuned on V5 validation)
- Full 1.73M test inference
- Same streaming export pattern

---

### 7. `configs/train_s1_ids_2M.parquet` — CREATE
```python
import polars as pl
s1 = pl.read_parquet('dataset/train/reference.parquet')
s1.select('entity_id').write_parquet('configs/train_s1_ids_2M.parquet')
```

---

## LOCAL VALIDATION CHECKS YOU MUST RUN

After each major change, run THESE locally (50k validation only):

```bash
# 1. After provenance fix (Task 0):
python -c "from src.blocking_v4 import run_blocking_v4; run_blocking_v4()"
python -c "from src.features_v4 import generate_candidate_features_v4; generate_candidate_features_v4()"
python -c "
import polars as pl
df = pl.read_parquet('outputs/val_pair_features_v4.parquet')
print('max passes:', df['num_blocking_passes'].max())
print('features:', df.width)
assert df['num_blocking_passes'].max() >= 8, 'Provenance fix failed'
"

# 2. After TF-IDF Pass X/Y (Tasks 1-3):
python -c "from src.blocking_v4 import run_blocking_v4; run_blocking_v4()"
# Check blocking_v4_report.json for candidate recall ≥ 85%
python -c "from src.features_v4 import generate_candidate_features_v4; generate_candidate_features_v4()"
python -c "
import polars as pl
df = pl.read_parquet('outputs/val_pair_features_v4.parquet')
print('max passes:', df['num_blocking_passes'].max())
print('features:', df.width)
assert df['num_blocking_passes'].max() >= 10, 'X/Y provenance missing'
"

# 3. Create 2M config:
python -c "
import polars as pl
s1 = pl.read_parquet('dataset/train/reference.parquet')
s1.select('entity_id').write_parquet('configs/train_s1_ids_2M.parquet')
print(f'Total S1 entities: {len(s1)}')
assert len(s1) > 2_000_000, 'Expected ~2.2M S1 entities'
"
```

**STOP if any check fails. Do not proceed.**

---

## WHAT YOU DO NOT DO

- ❌ Run blocking on 2M S1 (HPC does this)
- ❌ Run features on 2M candidates (HPC does this)
- ❌ Train LightGBM on 2M (HPC does this)
- ❌ Run test inference on 1.73M (HPC does this)
- ❌ Write documentation / markdown / reports
- ❌ Modify `normalize.py`, `tune_threshold_v4.py`, `validate_submission.py` (already correct)

---

## HANDOFF TO HPC

When all 6 files are coded and local validation passes, create a **HPC run script**:

```bash
# Create run_on_hpc.sh
cat > run_on_hpc.sh << 'EOF'
#!/bin/bash
cd /path/to/amazon-ml-challenge

# 1. Blocking on 2M S1
python src/blocking_v4.py --train-s1 configs/train_s1_ids_2M.parquet --output outputs/train_candidate_pairs_2M.tsv

# 2. Features on 2M candidates
python src/features_v4.py --candidates outputs/train_candidate_pairs_2M.tsv --output outputs/train_pair_features_v4_2M.parquet

# 3. Train V5 model
python src/train_lgbm_v5.py --sample-size 2200000 --device cuda --threads 32

# 4. Threshold tuning (run locally after model copied back)
# python src/tune_threshold_v4.py --model models/lgbm_pairwise_v5.txt

# 5. Test inference
# python src/infer_test_v5.py
EOF
chmod +x run_on_hpc.sh
```

---

## SUCCESS CRITERIA FOR YOU (AGENT)

| Checkpoint | Command | Must Pass |
|------------|---------|-----------|
| Provenance fix | `df['num_blocking_passes'].max()` | ≥ 8 |
| TF-IDF recall | `blocking_v4_report.json` | candidate recall ≥ 85% |
| X/Y provenance | `df['num_blocking_passes'].max()` | ≥ 10 |
| Feature count | `df.width` | ≥ 64 features |
| 2M config | `len(pl.read_parquet('configs/train_s1_ids_2M.parquet'))` | > 2,000,000 |
| All syntax | `python -m py_compile src/*.py` | Zero errors |

---

## EXECUTION ORDER

1. Fix `features_v4.py` provenance → run local validation
2. Create `fallback_retrieval.py` → integrate in `blocking_v4.py` → add X/Y features in `features_v4.py` → run local validation
3. Create `train_lgbm_v5.py` and `infer_test_v5.py`
4. Create `configs/train_s1_ids_2M.parquet`
5. Create `run_on_hpc.sh` handoff script
6. **Stop. Hand off to HPC.**

---

## START NOW

Begin with **Task 0: Fix `features_v4.py` provenance flags**. This is the single highest-leverage fix — everything downstream depends on it.

Read `src/features_v4.py` and `src/blocking_v4.py` first to understand the exact pass key formulations, then add the 10 missing pass provenance blocks.