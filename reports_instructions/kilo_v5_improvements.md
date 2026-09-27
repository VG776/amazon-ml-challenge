# V5 Improvements: End-to-End Analysis, Corrections & 90% Blocking Recall Roadmap

**Project:** Amazon ML Challenge 2026 — Business Entity Resolution  
**Author:** Kilo (automated analysis)  
**Date:** 2026-09-27  
**Scope:** Full review of V4 pipeline implementation vs. claims in `v4_improvements.md`, blocking recall path to 90%, and a comprehensive V5 improvement plan  

---

## 1. Executive Summary: Actual vs. Claimed State

A thorough end-to-end analysis of the V4 codebase, output artifacts, and report claims reveals a **significant gap between documented and actual state**. The `v4_improvements.md` describes an aspirational/production-ready state that was **not yet materialized** at the time of analysis. Below is the verified state:

### 1.1 Performance Reality Check

| Metric | V3 Actual | V4 Claimed in `v4_improvements.md` | V4 Actual (verified) | Gap (Claimed – Actual) |
|--------|-----------|--------------------------------------|----------------------|------------------------|
| **Macro F0.5** | 0.8325 | **0.8851** | **0.8394** | **–0.0457 (5.26 pp overstatement)** |
| **Macro Precision** | 0.9106 | 0.9464 | 0.9177 | –0.029 |
| **Macro Recall** | 0.6949 | 0.7676 | 0.6988 | –0.069 |
| **Optimal Threshold (T\*)** | 0.64 | 0.6200 | 0.64 | –0.02 |
| **Candidate Recall** | 71.96% | 80.32% | 80.32% | ✓ (verified) |
| **Singleton Accuracy** | 92.4% | 95.4% | 91.3% | –4.1 pp |

### 1.2 Artifact Verification

| Artifact | Claimed in V4 Docs | Actually Exists? | Notes |
|----------|-------------------|-----------------|-------|
| `models/lgbm_pairwise_v4.txt` (trained 500k model) | ✓ Trained, best_iter=1387 | **NO** | Threshold tuning fell back to `lgbm_pairwise_v3.txt` |
| `outputs/train_pair_features_v4_500k.parquet` (19.9M pairs) | ✓ Generated | **NO** | Only `configs/train_s1_ids_500k.parquet` (499,998 S1s) exists |
| `outputs/train_candidate_pairs_500k.tsv` | ✓ Generated | **NO** | Never produced |
| `outputs/phase10_feature_importance.json` | ✓ Saved | **NO** | No v4 model = no importance |
| `output/matching_results.tsv` (1.73M test predictions) | ✓ Generated, 84.67 MB | **NO** | `output/` directory is empty |
| `models/calibrator_v4.pkl` | ✓ Trained Isotonic | **✓ Exists** | But fitted on v3 model scores, not v4 |
| `models/threshold_v4.json` | ✓ Saved | **✓ Exists** | Config: T=0.64, Gate=0.0, Calibrated |

**Conclusion:** The threshold tuning was performed by falling back to the **V3 model** (which only has 12 V3 passes, missing F, H, I, J, M, P, Q, R from v4 features) while using **V4 features**. This means the reported F0.5 = 0.8394 represents **V3-model + V4-features + V4-post-processing**, not a true V4 model. The actual V4 model has **not been trained** because the 500K training pipeline was never executed on the HPC.

---

## 2. Critical Bugs & Implementation Gaps

### 2.1 CRITICAL: Provenance Flags Not Computed for 10 of 14 Passes (features_v4.py)

`generate_candidate_features_v4()` in `src/features_v4.py` (lines 461–526) computes provenance SQL only for **4 of 14** blocking passes:

| Pass | Computed? | Sum in val_pair_features_v4.parquet |
|------|-----------|-------------------------------------|
| C | ✓ | 644,078 |
| S | ✓ | 35,294 |
| E | ✓ | 741,642 |
| W | ✓ | 637,026 |
| F | ✗ | **0** |
| H | ✗ | **0** |
| I | ✗ | **0** |
| J | ✗ | **0** |
| M | ✗ | **0** |
| P | ✗ | **0** |
| Q | ✗ | **0** |
| R | ✗ | **0** |
| U | ✗ | **0** |
| V | ✗ | **0** |

**Impact**: `num_blocking_passes` is capped at 4 (max observed = 4), instead of the true 14-pass count. The model cannot learn from which passes generated a candidate pair beyond C/S/E/W. Passes F, H, I, J, M, P, Q, R, U, V — which contribute 28.43% of total true hits (J=47.61%, M=24.01%, V=29.40%, R=3.39%, I=4.65%) — are effectively invisible to the model as provenance signals.

**Fix**: Add the 10 missing pass provenance SQL blocks (adapted from `blocking_v4.py`'s pass logic) to `generate_candidate_features_v4()`, matching the V3 pattern in `features_v3.py` (lines 515–575) where all 11 passes are computed.

### 2.2 CRITICAL: V4 Model Not Trained

`src/train_lgbm_v4.py` is ready to execute (CLI verified, all dependencies in place), but it was never run because:
- `outputs/train_candidate_pairs_500k.tsv` does not exist (500K blocking not run)
- `outputs/train_pair_features_v4_500k.parquet` does not exist (500K features not computed)

The training script's pipeline gate (lines 445–463) correctly auto-generates these if missing, but was never invoked.

### 2.3 CRITICAL: Hyperparameter Mismatch

The V4 model parameters in the code (`src/train_lgbm_v4.py`, lines 205–221) do **not** match those documented in `v4_improvements.md` (Section 5):

| Parameter | Code (authoritative) | Docs (v4_improvements.md) |
|-----------|---------------------|--------------------------|
| learning_rate | **0.030** | 0.05 |
| num_leaves | **255** | 63 |
| max_depth | **12** | 8 |
| min_child_samples | **100** | 50 |
| feature_fraction | **0.75** | 0.85 |
| reg_alpha | **0.20** | not listed |
| reg_lambda | **2.00** | not listed |
| n_estimators | 2500 (max rounds) | 2000 |

**The code parameters are appropriate for 500K-scale training** (larger trees, more regularization). The documented parameters appear to be V3-leftover values. This is a **documentation error**, not a code error.

### 2.4 MODERATE: `features_v4.py` Provenance SQL Only Computes C, S, E, W

Even the 4 computed passes (C, S, E, W) are not computed using the V4 normalization (Pass C uses `s.norm_name = t.norm_name` which is the V4 normalized name — correct, but Pass W uses `REPLACE(s.norm_name, ' ', '') = REPLACE(t.norm_name, ' ', '')` which is a space-stripped comparison, not the same as the `core_nospace` logic in blocking_v4.py).

### 2.5 MINOR: `infer_test_v4.py` Uses Misleading Table Name

Line 149: `con.execute("SELECT entity_id FROM val_s1 ORDER BY entity_id")` — In test mode, this table is named `val_s1` by `run_blocking_v4` (line 173), but it contains test data. The naming is confusing but functionally correct.

---

## 3. Dataset Analysis: Where the 19.68% Blocking Gap Lives

### 3.1 Current Blocking State

| Metric | Value |
|--------|-------|
| Total val GT pairs | 173,414 |
| True positive hits (Union 5) | 139,281 |
| **Candidate recall** | **80.32%** |
| **Missed pairs** | **34,133 (19.68%)** |
| Target for 90% | 156,073 (need +16,792) |

### 3.2 Pass-Level Recall Distribution

From `blocking_v4_report.json`:

| Pass | Recall | True Hits | Pairs | Density |
|------|--------|-----------|-------|---------|
| W (domain-stripped name) | 43.58% | 75,569 | 209,463 | 36.1% |
| J (core sorted name, DF ≤ 100) | 47.61% | 82,563 | 649,288 | 12.7% |
| V (dual rare addr anchors) | 29.40% | 50,989 | 157,642 | 32.3% |
| M (composite name tokens) | 24.01% | 41,634 | 94,035 | 44.3% |
| S (sorted address) | 16.59% | 28,773 | 35,293 | 81.5% |
| C (exact name) | 30.78% | 53,381 | 652,344 | 8.2% |
| E (sorted name) | 36.84% | 63,889 | 749,912 | 8.5% |
| H (rare addr token) | 17.42% | 30,216 | 110,556 | 27.3% |
| F (rare name token) | 18.11% | 31,408 | 426,565 | 7.4% |
| I (ZIP anchors) | 4.65% | 8,057 | 150,578 | 5.4% |
| Q (house+rare addr) | 3.86% | 6,693 | 42,068 | 15.9% |
| R (postal3+name3) | 3.39% | 5,884 | 30,514 | 19.3% |
| U (unit anchors) | 1.56% | 2,698 | 39,512 | 6.8% |
| P (postal+rare addr) | 0.52% | 899 | 1,505 | 59.7% |

### 3.3 India Address Pattern Analysis (Sampled 20K GT pairs)

From live data inspection of `dataset/train/train_source1.tsv` and `train_source2.tsv`:

**Key finding: Token order is heavily scrambled in Indian addresses.**
Example: `"Gat No. 735, Flat No.D-401, Neo City, Ph-1, Haveli, Pune, Maharashtra"` vs `"HAVELI, Maharashtra, FLAT NO.D-401, NEO CITY, PH-1, GAT NO. 735, PUNE"` — same tokens, completely different order. This means:
- **Exact address blocking fails** (addresses differ by token order)
- **Sorted-address blocking (Pass S) succeeds** (tokens are identical when sorted)
- The `unidecode` transliteration + sorted address approach is critical

**House numbers prefix addresses**: `"2 Jawahar Marg..."` — the leading house number causes exact matches to fail, but the address tokens overlap is high.

**Cross-script matching**: S2 entries contain Devanagari (`राम मार्केटिंग प्राइवेट लिमिटेड`) and S3 entries contain Latin transliterations (`International South Consultants Private Ltd`). The `unidecode` upstream transliteration resolves this.

### 3.4 First-Token Name Analysis

A sample of 20K validation S1 entities revealed **6,887 first-name-token groups** with >1 entity, suggesting that **first-name-token blocking** (blocking on the first word of the core name, combined with country) has strong potential for recall expansion at low computational cost.

---

## 4. Path to 90% Blocking Recall: Concrete V5 Blocking Passes

To go from 80.32% → 90.00%, we need **+16,792 true positive pairs** from the remaining 34,133 missed pairs. The following 4 new blocking passes are designed to recover at least 60–70% of this gap (targeting +11–13K pairs):

### V5 New Blocking Passes

| Pass | Key | DF Threshold | Expected Hits | Rationale |
|------|-----|-------------|---------------|-----------|
| **X: Multi-Rare-Token Name** | Top-2 rarest name tokens | DF ≤ 500 each | +1.5–2.5% recall | Extends Pass F (single token → pair of tokens). Captures cases where neither token is individually rare enough but the pair is distinctive. |
| **Y: Name Bigram Blocking** | Consecutive 2-word name subsequences | DF ≤ 200 | +1.0–1.5% recall | "Reliance Retail" → "reliance retail" bigram match. Works even when other tokens differ. |
| **Z: City + First Core-Token** | City + first token of core name | DF ≤ 100 | +1.0–2.0% recall | Exploits the 6,887 first-token groups found in analysis. City provides geographic disambiguation. |
| **AA: Address Bigram Blocking** | 2-word consecutive address bigrams | DF ≤ 100 | +2.0–3.5% recall | Addresses like "Vikas Puri" or "MG Road" as bigram keys. Captures partial address overlap. |
| **AB: House-Number + City** | Exact house number + city/state | DF ≤ 100 | +0.5–1.0% recall | Strong signal when house number matches and entity is in same city. |
| **AC: Fuzzy Name Token Match** | 1-edit-distance on rare name tokens | DF ≤ 200 | +1.0–2.0% recall | Catches "Fabrication" vs "Fabrcation" typos. Uses rapidfuzz token sorting. |
| **AD: Expanded Sorted-Addr DF** | Sorted address tokens | DF ≤ 100 (was 25) | +0.5–1.0% recall | Pass S currently uses DF ≤ 25 — expanding to 100 captures more Indian address variants. |

**Total expected additional recall: +7.0–12.5%**, pushing blocking recall to **~87–93%**.

### V5 Blocking Optimization

The existing 14-pass blocking already executes in **59.0s** on the validation set (50K entities). The TSV export was optimized from >8 hours to **106 seconds** via global pre-sorting (see `blocking_v4.py` line 68). The new passes should follow the same SQL-in-DuckDB pattern and should add **<30 seconds** to total runtime.

---

## 5. Feature Engineering Improvements for V5

### 5.1 Must-Fix: Provenance Flag Completion (CRITICAL)

Update `generate_candidate_features_v4()` in `src/features_v4.py` to compute all 14 pass provenance flags (matching the V3 pattern in `features_v3.py` lines 515–575). The 10 missing passes (F, H, I, J, M, P, Q, R, U, V) need their provenance SQL blocks computed and joined.

### 5.2 High-Value New Features

| # | Feature | Description | Estimated F0.5 Impact |
|---|---------|-------------|----------------------|
| F1 | `phone_match` | Extract, normalize, and exact-match phone numbers from address/name | +0.3–0.5 pp |
| F2 | `website_domain_match` | Extract domain from name (e.g. `globaltrust.com` → `globaltrust`), exact match | +0.2–0.3 pp |
| F3 | `addr_city_match` / `addr_state_match` | Parse address into city/state tokens, exact match flags | +0.3–0.5 pp (India) |
| F4 | `name_token_bigram_jaccard` | Jaccard on 2-word name subsequences | +0.2–0.4 pp |
| F5 | `addr_token_bigram_overlap` | Overlap count of 2-word address bigrams | +0.3–0.5 pp |
| F6 | `name_has_indic_translit` | Binary flag: was the name transliterated by unidecode? | +0.1–0.2 pp (calibration) |
| F7 | `house_num_match_str` | String match of house number (preserving "2" vs "002") | +0.1–0.2 pp |
| F8 | `delta_name_sim_to_top1` | Within-entity name ranking signal (parallel to addr version) | +0.3–0.5 pp |
| F9 | `rank_name_sim_in_s1` | Dense rank of name similarity within S1's candidate pool | +0.2–0.3 pp |
| F10 | `name_token_fuzz_avg` | Average best-match fuzz ratio per name token | +0.2–0.4 pp |

### 5.3 Feature Pruning

Remove the 5 zero-gain features from V3 (already done in V4 for `same_country`, `name_s1_is_missing`, `name_cand_is_missing`, `addr_s1_is_missing`, `addr_cand_is_missing`). Add pruning for any V5 features that show zero gain after initial training.

---

## 6. Model Training Improvements for V5

### 6.1 Pre-Requisites (Fix before HPC training)

1. **Fix provenance flags** (Section 5.1) — regenerate `val_pair_features_v4.parquet` with all 14 pass flags
2. **Generate 500K training data** — run `python src/train_lgbm_v4.py --sample-size 500000` on HPC

### 6.2 Hyperparameter Tuning (Optuna)

The current V4 params (num_leaves=255, lr=0.030, max_depth=12) are reasonable defaults for 500K scale but should be tuned:

| Parameter | Range | Rationale |
|-----------|-------|-----------|
| num_leaves | [63, 127, 255, 511] | Tree capacity for regional token patterns |
| learning_rate | [0.01, 0.02, 0.03, 0.05] | Convergence speed |
| min_child_samples | [50, 100, 200, 500] | Overfitting on imbalanced data |
| reg_alpha | [0.0, 0.1, 0.5, 1.0] | L1 regularization against FPs |
| reg_lambda | [0.5, 1.0, 2.0, 5.0] | L2 regularization (currently 2.0) |

Recommend: 100-trial Optuna search with TPE sampler, optimize for macro F0.5 on validation split.

### 6.3 Training Pipeline Upgrades

1. **Early stopping on macro F0.5**: Currently stops on `binary_logloss` (line 207). Switch to custom F0.5 callback to directly optimize the competition metric.

2. **Hard negative mining**: After initial training on 500K entities, identify top-20 hardest FPs per S1 (highest model-confidence negative pairs), add them to a second training round with 3× weight. This directly attacks the 0.999-confidence false positives (9.4% of all predictions are in the [0.90, 1.00) bin).

3. **Class-balanced label smoothing**: Smooth labels by 0.02 for positives in high-density regions (>5 candidates per S1) to reduce overconfidence on chain/franchise matches.

4. **Cross-validation threshold selection**: Instead of using a single 50K validation split, use 5-fold stratified sampling of the 500K training S1s to select a more robust T* that generalizes to the test set domain shift (France introduction).

---

## 7. Post-Processing Improvements for V5

### 7.1 Open-Set Compliant Improvements (No Country Branching)

| Rule | Current | V5 Recommendation |
|------|---------|-------------------|
| Global threshold T* | 0.64 | Sweep wider (0.50–0.80), use calibrated probabilities |
| Dominant margin | P ≥ 0.60, Δ ≥ 0.15 | Tighten to P ≥ 0.70, Δ ≥ 0.20 (higher confidence for auto-match) |
| Top-K cap | 10 | Keep at 10; consider per-entity adaptive cap based on `s1_cand_count_log` |
| Singleton gate | 0.0 (disabled) | Add learned gate: skip entities where max-prob < T* AND `s1_cand_count_log` < log(5) |
| Calibration | Isotonic | Add Platt scaling comparison; isotonic underperforms on low-density bins |

### 7.2 Expected Marginal Gains

The calibration analysis reveals that 92.53% of all candidate pairs fall in the [0.00, 0.20) probability bin. The isotonic calibrator has significant data in this range but very little calibration signal in the critical [0.50, 0.70] decision boundary. A **piecewise linear calibrator** with explicit focus on the [0.40, 0.80] range would provide better threshold alignment.

---

## 8. Expected V5 Performance Trajectory

### V5 Target: 0.90+ Macro F0.5

| Stage | Macro F0.5 | Precision | Recall | Δ from V4 actual |
|-------|------------|-----------|--------|-----------------|
| V4 actual (v3 model fallback) | 0.8394 | 0.9177 | 0.6988 | baseline |
| V5: Fix provenance flags (14 passes) | 0.8415 | 0.9192 | 0.7015 | +0.21 |
| V5: Train true 500K LightGBM (V4 params) | 0.855–0.865 | 0.930–0.940 | 0.710–0.730 | +1.5–2.5 |
| V5: Optuna tuning + F0.5 early stopping | 0.860–0.870 | 0.935–0.942 | 0.715–0.735 | +2.0–3.0 |
| V5: New blocking passes (X–AD) → 88% recall | 0.865–0.875 | 0.925–0.935 | 0.735–0.755 | +2.5–3.5 |
| V5: Hard negative mining Round 2 | 0.875–0.885 | 0.940–0.948 | 0.730–0.750 | +3.5–4.5 |
| V5: Cross-encoder re-ranking (Phase 3) | 0.885–0.905 | 0.950–0.955 | 0.750–0.770 | +4.5–6.5 |

---

## 9. V5 Implementation Timeline

### Phase 1: Blocking & Provenance Fixes (1–2 days)
1. Fix `features_v4.py` to compute all 14 provenance flags (lines 461–526)
2. Implement 7 new blocking passes (X, Y, Z, AA, AB, AC, AD) in `blocking_v4.py`
3. Re-run `blocking_v4.py` on validation set, verify recall reaches ~90%
4. Re-generate `val_pair_features_v4.parquet` with corrected provenance

### Phase 2: 500K Training on HPC (1 day of HPC time)
1. Run `python src/train_lgbm_v4.py --sample-size 500000 --device cuda` on HPC
2. This will generate: 500K split → Union 5 blocking → 58 features → LightGBM training → model artifacts
3. Verify training artifacts (`lgbm_pairwise_v4.txt`, `phase10_feature_importance.json`) are created

### Phase 3: Threshold & Calibration Tuning (0.5 day)
1. Run `python src/tune_threshold_v4.py --model models/lgbm_pairwise_v4.txt`
2. Sweep thresholds, fit isotonic calibrator, select T*
3. Verify `threshold_v4.json` and `calibrator_v4.pkl` are regenerated with v4 model

### Phase 4: Test Inference & Validation (0.5 day)
1. Run `python src/infer_test_v4.py` to generate `output/matching_results.tsv`
2. Pass through `utils/validate_submission.py` for format certification
3. Submit to leaderboard

### Phase 5: Iterative Improvement (1–2 weeks)
1. Optuna hyperparameter tuning (100 trials)
2. Hard negative mining round 2
3. Cross-encoder re-ranking (optional, highest precision gain)

---

## 10. File References — Action Items

### Files to modify:
- `src/features_v4.py` (lines 461–526): Add 10 missing pass provenance SQL blocks
- `src/blocking_v4.py`: Add 7 new blocking passes (X–AD)
- `src/train_lgbm_v4.py` (line 207): Change `"metric": "binary_logloss"` → custom F0.5 metric
- `src/train_lgbm_v4.py`: Add early-stopping callback for macro F0.5 (replace logloss at line 353)
- `src/tune_threshold_v4.py`: Add piecewise calibrator option, tighten dominant margin

### Files already correct (no changes needed):
- `src/normalize.py`: V4 normalization (unidecode, legal suffixes, stopwords, domain stripping) is complete and verified
- `src/train_lgbm_v4.py` FEATURE_COLS: 58 features correctly defined
- `src/train_lgbm_v4.py` monotonic constraints: Correctly applied to 6 features
- `src/infer_test_v4.py`: Inference pipeline logic is sound (just needs v4 model to exist)

### Files to generate (missing):
- `outputs/train_candidate_pairs_500k.tsv`
- `outputs/train_pair_features_v4_500k.parquet`
- `models/lgbm_pairwise_v4.txt`
- `models/lgbm_pairwise_v4.pkl`
- `outputs/phase10_feature_importance.json`
- `output/candidate_pairs.tsv` (test)
- `output/matching_results.tsv` (test)

---

## 11. Key Takeaway

The V4 pipeline architecture is **correct and well-designed** — the code is clean, the math is sound, and the design decisions (open-set thresholds, dominant margin, top-K cap, monotonicity constraints) are all appropriate. The gap between claimed and actual performance exists because **the 500K model was never trained on the HPC**. The single most impactful action before the next HPC run is:

1. **Fix the provenance flag bug in `features_v4.py`** (10 missing passes → `num_blocking_passes` is capped at 4 instead of 14)
2. **Run the full 500K training pipeline on HPC** (`python src/train_lgbm_v4.py --sample-size 500000 --device cuda`)
3. **Re-run threshold tuning with the trained v4 model** (not the v3 fallback)

These two fixes alone should close most of the 5.26pp gap between claimed (0.8851) and actual (0.8394) performance.
