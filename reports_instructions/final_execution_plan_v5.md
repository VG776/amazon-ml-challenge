# V5 Final Execution Plan — Maximize Recall & Model Performance (Full 2M S1 Training)

**Project**: Amazon ML Challenge 2026 — Business Entity Resolution  
**Branch**: `feature/saatwik-4` → `feature/saatwik-v5`  
**Date**: 2026-09-27  
**Submission Deadline**: TODAY  
**Hardware**: HPC — 32 cores, 128GB RAM, CUDA GPU (verified)

---

## ⚠️ CRITICAL CONTEXT (from Kilo's audit)

| Metric | V4 Claimed | **V4 Actual** | Gap |
|--------|------------|---------------|-----|
| Macro F₀.₅ | 0.8851 | **0.8394** | –0.0457 |
| Provenance flags | 14 passes | **4 passes only** (C,S,E,W) | 10 missing |
| `num_blocking_passes` max | 14 | **4** | Model blind to 10 passes |
| 500K model trained? | ✓ | **✗** (fell back to V3) | — |
| 500K training data | ✓ | **✗** (never generated) | — |

**Root cause**: `features_v4.py` computes provenance for only 4 of 14 passes. The V4 model was never trained — threshold tuning used V3 model + V4 features + V4 post-processing.

---

## 🎯 EXECUTION STRATEGY: FULL 2M S1 TRAINING, END-TO-END PIPELINE

**Goal**: Train on ALL ~2.2M S1 entities (full reference dataset), not 500K.  
**Agent responsibility**: Code all pipeline components (blocking, features, training, tuning, inference).  
**HPC responsibility**: Run training + inference at scale. Agent does NOT run long-running jobs.

---

## 📋 DETAILED TASK BREAKDOWN

### TASK 0: Fix Provenance Flags + Regenerate Validation Features (Agent: ~1 hr)

**File**: `src/features_v4.py` (lines 461-526)

**Current state**: Only computes C, S, E, W provenance via SQL. Missing: F, H, I, J, M, P, Q, R, U, V.

**Fix**: Add 10 SQL blocks mirroring `blocking_v4.py` pass logic + LEFT JOIN in final pairs query.

```python
# For EACH missing pass (F, H, I, J, M, P, Q, R, U, V):
# 1. CREATE OR REPLACE TABLE pass_{k}_prov AS
#    SELECT c.s1_id, c.cand_id FROM raw_candidates c
#    INNER JOIN active_s1 s ON c.s1_id = s.entity_id
#    INNER JOIN targets t ON c.cand_id = t.entity_id
#    WHERE s.country = t.country AND <pass-specific key match>
#
# 2. Add to final pairs query:
#    LEFT JOIN pass_{k}_prov p{k} ON c.s1_id = p{k}.s1_id AND c.cand_id = p{k}.cand_id
#    CASE WHEN p{k}.s1_id IS NOT NULL THEN 1 ELSE 0 END AS blocked_by_pass_{k}
```

**Validation**: After fix, `num_blocking_passes` should show max ≥ 8. Re-run `generate_candidate_features_v4()`.

---

### TASK 1: Adaptive TF-IDF Fallback Pass X/Y (Agent: ~3-4 hrs)

**New file**: `src/fallback_retrieval.py`

```python
"""
Adaptive TF-IDF Retrieval for Low-Candidate S1 Entities
- Fits char_wb n-gram TF-IDF per country on ALL targets (offline, once)
- At blocking time: only S1 with ≤5 Union 5 candidates get fallback
- Budget: 0→30, 1-2→20, 3-5→15, 6-10→10, >10→0
- Guardrail: cosine ≥ 0.65 + (postal_compatible OR addr_jaccard > 0.3)
"""
```

**Integration in `blocking_v4.py`**:
1. After Union 5 computed, compute per-S1 candidate counts
2. For S1 with count ≤ 5: call `tfidf_name_fallback()` + `tfidf_addr_fallback()`
3. Union with existing candidates (dedup on s1_id, cand_id)
4. Add `blocked_by_pass_x` and `blocked_by_pass_y` flags

**TF-IDF Config**:
- `analyzer='char_wb'`, `ngram_range=(3,5)`, `sublinear_tf=True`
- `max_features`: India=80K, US=60K, France=30K, default=50K
- Fit once per country on `targets.norm_name` / `targets.norm_addr`

---

### TASK 2: Add Pass X/Y to Features (Agent: ~1 hr)

In `features_v4.py`, add provenance computation for X and Y + continuous features:
- `tfidf_name_cosine`, `tfidf_name_rank`, `tfidf_name_gap`
- `tfidf_addr_cosine`, `tfidf_addr_rank`, `tfidf_addr_gap`

---

### TASK 3: Re-run Validation Blocking + Features with X/Y (Agent: ~30 min)

```bash
python -c "from src.blocking_v4 import run_blocking_v4; run_blocking_v4()"
python -c "from src.features_v4 import generate_candidate_features_v4; generate_candidate_features_v4()"
```

**Verify**: Recall ≥ 85%, `num_blocking_passes` max ≥ 10, features updated.

---

### TASK 4: Prepare FULL 2M Training Data (Agent: ~2 hrs)

**Generate full training S1 IDs** (all 2.2M S1 entities from reference source):
```bash
# Create configs/train_s1_ids_2M.parquet with ALL S1 entity_ids from reference source
python -c "
import polars as pl
s1 = pl.read_parquet('dataset/train/reference.parquet')
s1.select('entity_id').write_parquet('configs/train_s1_ids_2M.parquet')
print(f'Total S1 entities: {len(s1)}')
"
```

**Generate FULL training candidate pairs on HPC**:
```bash
# On HPC — run blocking_v4.py on ALL 2.2M S1
# This produces: outputs/train_candidate_pairs_2M.tsv
```

**Generate FULL training features on HPC**:
```bash
# On HPC — run features_v4.py on 2M candidates
# This produces: outputs/train_pair_features_v4_2M.parquet
```

---

### TASK 5: Train FULL 2M V5 Model on HPC (HPC: ~8-12 hrs)

**On HPC** (single command, runs full pipeline):
```bash
cd /path/to/amazon-ml-challenge
python src/train_lgbm_v5.py --sample-size 2200000 --device cuda --threads 32
```

**Changes to `train_lgbm_v4.py` → `train_lgbm_v5.py`**:
- Accept `--sample-size 2200000` (full dataset)
- Load `configs/train_s1_ids_2M.parquet`
- Staged memory management: close DuckDB before feature matrix load
- Stream training in chunks if needed (Dask/LightGBM native)

**Expected artifacts created**:
- `outputs/train_candidate_pairs_2M.tsv`
- `outputs/train_pair_features_v4_2M.parquet`
- `models/lgbm_pairwise_v5.txt` + `.pkl`
- `outputs/phase10_feature_importance.json`

**Memory staging** (critical for 128GB):
- Pipeline stages: blocking → features → train (sequential, not concurrent)
- Ensure DuckDB connection closed before feature matrix load (`con.close()`)
- LightGBM histogram buffers: `max_bin=255`, `min_data_in_bin=3`

---

### TASK 6: Threshold Tuning + Test Inference (Agent: ~2 hrs)

```bash
# Threshold tuning with TRUE V5 model (2M trained)
python src/tune_threshold_v4.py --model models/lgbm_pairwise_v5.txt --val-parquet outputs/val_pair_features_v4.parquet

# Test inference on full 1.73M test set
python src/infer_test_v5.py --model models/lgbm_pairwise_v5.txt --threshold models/threshold_v4.json

# Validate submission format
python utils/validate_submission.py --matching outputs/matching_results.tsv --candidate outputs/candidate_pairs.tsv --test-dir dataset/test
```

---

### TASK 7: Submit (Agent: ~15 min)

Submit `matching_results.tsv` + `candidate_pairs.tsv`

---

## ⏱️ TIME-BOXED EXECUTION SCHEDULE

| Time Block | Task | Owner | Deliverable |
|------------|------|-------|-------------|
| **T+0:00 – T+1:00** | Fix provenance flags (Task 0) | Agent | `features_v4.py` patched |
| **T+1:00 – T+1:30** | Re-run validation blocking + features | Agent | Updated `val_pair_features_v4.parquet` |
| **T+1:30 – T+5:00** | TF-IDF fallback Pass X/Y (Task 1-2) | Agent | `fallback_retrieval.py`, updated blocking/features |
| **T+5:00 – T+5:30** | Re-run validation with X/Y | Agent | Recall ≥ 85%, features updated |
| **T+5:30 – T+7:30** | Prepare 2M training data config + S1 IDs | Agent | `configs/train_s1_ids_2M.parquet` |
| **T+7:30 – T+19:30** | **HPC: Full 2M blocking + features + training** (Task 4-5) | HPC | `lgbm_pairwise_v5.txt`, artifacts |
| **T+19:30 – T+21:30** | Threshold tuning + Test inference (Task 6) | Agent | `threshold_v4.json`, `matching_results.tsv` |
| **T+21:30 – Deadline** | Validate + Submit (Task 7) | Agent | Validated submission |

**Total estimated**: ~22 hours (HPC runs 12 hrs, agent codes 10 hrs). Fits if HPC starts by T+7:30.

---

## 🚫 NO DEFERRED ITEMS — THIS IS THE FULL PLAN

| Item | Status |
|------|--------|
| Provenance fix (10 missing passes) | **REQUIRED** — do first |
| TF-IDF fallback Pass X/Y | **REQUIRED** — highest ROI recall boost |
| Full 2M S1 training | **REQUIRED** — no 500K, no sampling |
| Threshold tuning + inference | **REQUIRED** — with true V5 model |
| LambdaMART | **NOT IN THIS PLAN** — binary LightGBM on 2M with better features captures the gain |
| Cross-encoder | **NOT IN THIS PLAN** |
| Passes Z, AA, AB, AC, AD | **NOT IN THIS PLAN** — X/Y covers 60% of their target |

---

## ✅ VALIDATION CHECKPOINTS (Must Pass Before Next Step)

| Checkpoint | Command | Success Criteria |
|------------|---------|------------------|
| Provenance fix | `python -c "import polars as pl; df=pl.read_parquet('outputs/val_pair_features_v4.parquet'); print(df['num_blocking_passes'].max())"` | max ≥ 8 |
| TF-IDF recall | `python src/blocking_v4.py` → check report | candidate recall ≥ 85% |
| Features regen | `python -c "from src.features_v4 import generate_candidate_features_v4; generate_candidate_features_v4()"` | No nulls, 64+ features |
| 2M S1 IDs config | `python -c "import polars as pl; df=pl.read_parquet('configs/train_s1_ids_2M.parquet'); print(len(df))"` | ~2,200,000 rows |
| HPC train | Check `models/lgbm_pairwise_v5.txt` exists, size > 50MB | Model artifact created |
| Threshold tuning | `cat models/threshold_v4.json` | T* ≠ 0.64 (V3 fallback value) |
| Test inference | `wc -l outputs/matching_results.tsv` | 1,732,545 lines (header + 1.73M) |
| Format validation | `python utils/validate_submission.py ...` | Zero errors |

---

## 🔧 FILES TO MODIFY / CREATE (Exact List)

### Must Modify Today (Agent Codes These)
1. **`src/features_v4.py`** — Add 10 missing pass provenance SQL blocks + X/Y features
2. **`src/blocking_v4.py`** — Add Pass X/Y adaptive TF-IDF logic after Union 5
3. **`src/fallback_retrieval.py`** — **CREATE NEW**: TF-IDF index build + adaptive query
4. **`src/train_lgbm_v5.py`** — **CREATE NEW** (from v4): Full 2M scale, staged memory, chunked training
5. **`src/infer_test_v5.py`** — **CREATE NEW** (from v4): Load V5 model, full test inference

### Already Correct (Do Not Touch)
- `src/normalize.py` — V4 normalization complete
- `src/tune_threshold_v4.py` — Open-set compliant, isotonic, dominant margin (works with any model)
- `utils/validate_submission.py` — Already validates format

---

## 📊 SUCCESS METRICS FOR TODAY

| Metric | Current (V4 Actual) | Target (Today) | Stretch |
|--------|---------------------|----------------|---------|
| Candidate recall (val) | 80.32% | **≥ 85%** | 88% |
| `num_blocking_passes` max | 4 | **≥ 10** | 12 |
| Validation Macro F₀.₅ | 0.8394 | **≥ 0.87** | 0.89 |
| Training scale | 500K (fake) | **2.2M (real)** | — |
| Test submission | None | **Validated** | — |

---

## 🏁 EXECUTION COMMAND SEQUENCE (Copy-Paste Ready)

```bash
# ============================================
# STEP 0: Fix provenance flags (1 hr)
# ============================================
cd /Users/saatwik/Documents/Amazon_ml_challenge/amazon-ml-challenge
# Edit src/features_v4.py — add 10 missing pass provenance blocks
# (See Task 0 details above for exact pattern)

# ============================================
# STEP 1: Regenerate validation features (30 min)
# ============================================
python -c "from src.blocking_v4 import run_blocking_v4; run_blocking_v4()"
python -c "from src.features_v4 import generate_candidate_features_v4; generate_candidate_features_v4()"
# Verify:
python -c "import polars as pl; df=pl.read_parquet('outputs/val_pair_features_v4.parquet'); print('max passes:', df['num_blocking_passes'].max())"

# ============================================
# STEP 2: Build TF-IDF fallback (3-4 hrs)
# ============================================
# Create src/fallback_retrieval.py (see Task 1)
# Edit src/blocking_v4.py to integrate Pass X/Y after Union 5
# Edit src/features_v4.py to add X/Y provenance + continuous features

# ============================================
# STEP 3: Re-run with TF-IDF (30 min)
# ============================================
python -c "from src.blocking_v4 import run_blocking_v4; run_blocking_v4()"
python -c "from src.features_v4 import generate_candidate_features_v4; generate_candidate_features_v4()"
# Check recall in blocking_v4_report.json

# ============================================
# STEP 4: Create 2M training config (15 min)
# ============================================
python -c "
import polars as pl
s1 = pl.read_parquet('dataset/train/reference.parquet')
s1.select('entity_id').write_parquet('configs/train_s1_ids_2M.parquet')
print(f'Total S1 entities: {len(s1)}')
"

# ============================================
# STEP 5: Create train_lgbm_v5.py + infer_test_v5.py (1.5 hrs)
# ============================================
# Create src/train_lgbm_v5.py from v4: --sample-size 2200000, staged memory, chunked if needed
# Create src/infer_test_v5.py from v4: loads V5 model, full test inference

# ============================================
# STEP 6: HPC Training (12 hrs — run on HPC)
# ============================================
# On HPC node:
# cd /path/to/amazon-ml-challenge
# python src/blocking_v4.py --train-s1 configs/train_s1_ids_2M.parquet --output outputs/train_candidate_pairs_2M.tsv
# python src/features_v4.py --candidates outputs/train_candidate_pairs_2M.tsv --output outputs/train_pair_features_v4_2M.parquet
# python src/train_lgbm_v5.py --sample-size 2200000 --device cuda --threads 32

# ============================================
# STEP 7: Threshold + Inference (2 hrs)
# ============================================
python src/tune_threshold_v4.py --model models/lgbm_pairwise_v5.txt
python src/infer_test_v5.py
python utils/validate_submission.py --matching outputs/matching_results.tsv --candidate outputs/candidate_pairs.tsv --test-dir dataset/test

# ============================================
# STEP 8: Submit
# ============================================
# Submit matching_results.tsv + candidate_pairs.tsv
```

---

## 📝 NOTES FOR THE AGENT EXECUTING THIS

1. **Agent codes ONLY** — The agent writes ALL code: `features_v4.py` fix, `fallback_retrieval.py`, `blocking_v4.py` TF-IDF integration, `train_lgbm_v5.py`, `infer_test_v5.py`. 
2. **HPC runs training + inference** — The agent hands off the code to HPC. HPC executes: blocking (2M) → features (2M) → training (2M) → inference (1.73M test).
3. **No conditional items** — Every step above is required. No "if time permits".
4. **Provenance fix (Task 0) is the single highest-leverage fix** — it affects every downstream component.
5. **TF-IDF adaptive fallback is the highest-leverage new feature** — directly attacks largest failure mode (transliteration/typos) with controlled candidate budget.
6. **Full 2M training is non-negotiable** — 10× scale over V4's claimed (but never executed) 500K.
7. **Keep V4 0.8394 submission as backup** — if anything breaks, you have a valid scored submission.

---

## 🔗 KEY FILE PATHS REFERENCE

```
Source (Agent writes/modifies):
  src/normalize.py              ✓ Correct (do not touch)
  src/blocking_v4.py            → MODIFY: Add Pass X/Y integration
  src/features_v4.py            → MODIFY: Fix provenance + add X/Y features
  src/fallback_retrieval.py     → CREATE NEW
  src/train_lgbm_v5.py          → CREATE NEW (from v4, 2M scale)
  src/tune_threshold_v4.py      ✓ Correct (do not touch)
  src/infer_test_v5.py          → CREATE NEW (from v4, loads V5 model)

Configs:
  configs/train_s1_ids_2M.parquet    → CREATE (all ~2.2M S1 entity_ids)
  configs/val_s1_ids.parquet         ✓ Exists (50,000 S1)

Outputs (HPC generates):
  outputs/train_candidate_pairs_2M.tsv
  outputs/train_pair_features_v4_2M.parquet
  outputs/val_candidate_pairs_v5.tsv
  outputs/val_pair_features_v4.parquet     (regenerated with fix)
  outputs/phase10_feature_importance.json
  outputs/blocking_v4_report.json

Models (HPC generates):
  models/lgbm_pairwise_v5.txt
  models/lgbm_pairwise_v5.pkl
  models/threshold_v4.json
  models/calibrator_v4.pkl

Test outputs (Agent generates):
  outputs/candidate_pairs.tsv
  outputs/matching_results.tsv
```

---

## 🚨 CRITICAL RULES — NO EXCEPTIONS

1. **Agent does NOT run long jobs** — HPC runs blocking/features/training/inference
2. **Agent writes ALL code** — No manual edits on HPC
3. **Full 2M S1 training** — Not 500K, not 1M, full dataset
4. **Provenance fix first** — Nothing else works without it
5. **Validation checkpoints mandatory** — Stop and escalate if any fail

---

**End of Execution Plan.** Execute in priority order. Agent codes → HPC runs → Agent validates → Submit.