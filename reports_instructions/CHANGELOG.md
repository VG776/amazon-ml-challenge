# Changelog — End-to-End Improvement Plan Implementation

**Date:** 2026-09-26  
**Branch:** `feature/saatwik-2`  
**Scope:** Offline Pipeline: `blocking_v3.py`, `features_v3.py`, `train_lgbm_v3.py`, `tune_threshold_v3.py`  
**Reference Document:** [end_to_end_improvement_plan.md](file:///Users/saatwik/Documents/Amazon_ml_challenge/amazon-ml-challenge/reports_instructions/end_to_end_improvement_plan.md)  
**Primary Metric:** Macro $F_{0.5}$ (Precision-weighted, $\beta=0.5$)  

---

## 1. Executive Summary

All improvements specified in `end_to_end_improvement_plan.md` were implemented, verified, and executed end-to-end on branch `feature/saatwik-2`.

| Metric / Dimension | Phase 9 Baseline | Phase 9+R (feature/saatwik-2) | Change / Delta |
|---|---|---|---|
| **Macro $F_{0.5}$ (Global Validation)** | **0.8320** | **0.8325** | **+0.05 pp (+0.0005)** |
| **Macro Precision** | 0.9091 | **0.9106** | **+0.15 pp** |
| **Macro Recall** | 0.6976 | **0.6949** | -0.27 pp (precision-weighted trade-off) |
| **Candidate Blocking Recall** | 71.93% | **71.96%** | **+0.03 pp** (+29,513 pairs via Pass R) |
| **Validation Candidate Pairs** | 1,472,398 | **1,492,238** | +19,840 net unique pairs |
| **Internal Val Logloss (LightGBM)** | 0.0158 | **0.015367** | **-0.00043 (Lower error)** |
| **Active Feature Count** | 52 | **49 active features** | -5 dead pruned, +1 Pass R, +3 relative |
| **US Validation $F_{0.5}$** | 0.8631 | **0.8634** (P=0.9389, R=0.7226) | +0.03 pp |
| **India Validation $F_{0.5}$** | 0.7858 | **0.7861** (P=0.8682, R=0.6534) | +0.03 pp |
| **Singleton Accuracy** | 92.40% | **92.40%** (2,579 / 2,791 correct) | Maintained |
| **Optimal Decision Threshold $T^*$** | 0.64 | **0.64** | Stable calibration |

---

## 2. Detailed Code Changes by Component

### 2A. Blocking (`src/blocking_v3.py`)
- **Pass R Implemented**: 3-digit Postal Prefix $\times$ 3-char Core Name Prefix with DF $\le 50$.
  - Uses `s1_numeric_anchors` and `target_numeric_anchors` (length $\ge 3$) combined with `val_s1_core` and `targets_core` (length $\ge 3$).
  - Captures transliterations, spelling variations, and OCR noise within the same postal region.
  - Per-pass evaluation: **29,513 candidate pairs**, **3.25% standalone recall**.
- **SQL Union 4**:
  - `sql_union` updated to include `pass_r_candidates`.
  - `union3_candidates` updated to 12-column provenance tracking (`c, s, e, f, h, i, j, m, p, q, r, tf`).
  - Candidate table exported to `outputs/val_candidate_pairs_v4.tsv`.

### 2B. Feature Engineering (`src/features_v3.py`)
- **Pruned Dead Features (Zero Information Gain)**:
  - Removed from final DataFrame and `FEATURE_COLS`: `same_country`, `blocked_by_pass_tfidf`, `name_s1_is_missing`, `name_cand_is_missing`, `addr_s1_is_missing`, `addr_cand_is_missing`.
  - `both_addr_present` retained (computed via fast vectorized checks).
- **Added Within-Entity Relative & Learning-to-Rank Features**:
  - `delta_addr_sim_to_top1`: $(\max_{c \in S_1}(\text{addr\_token\_set\_ratio}) - \text{addr\_token\_set\_ratio})$.
  - `rank_addr_sim_in_s1`: Dense rank of candidate within the $S_1$ entity candidate pool.
  - `ratio_to_second_best`: Ratio of candidate score to the second-best candidate's score.
- **Provenance Indicator**:
  - Added `blocked_by_pass_r`.
  - Updated `num_blocking_passes` to sum all 11 active SQL passes ($C+S+E+F+H+I+J+M+P+Q+R$).
- **Output Validation**:
  - Parquet dataset saved to `outputs/val_pair_features_v3.parquet` (64.30 MB).
  - Cleanliness check: **0 nulls, 0 NaNs, 0 Infs across all columns**.

### 2C. Model Training (`src/train_lgbm_v3.py`)
- **Monotonicity Constraints Enforced**:
  - `delta_addr_sim_to_top1`: `-1` (larger gap to top-1 reduces match likelihood).
  - `rank_addr_sim_in_s1`: `-1` (worse rank number reduces match likelihood).
  - `ratio_to_second_best`: `+1` (higher ratio increases match likelihood).
  - `addr_token_set_ratio`, `addr_token_jaccard`, `addr_token_dice`: `+1`.
  - `name_fuzz_ratio`, `name_token_set_ratio`: `+1`.
  - Method: `monotone_constraints_method = "advanced"`.
- **Regularization & Hyperparameters**:
  - `reg_alpha = 0.1` ($L_1$) and `reg_lambda = 1.0` ($L_2$) to combat overconfident probabilities.
  - `feature_fraction = 0.75`, `bagging_fraction = 0.80`, `bagging_freq = 1`.
  - `learning_rate = 0.035`, `num_leaves = 63`, `min_child_samples = 50`.
  - `scale_pos_weight = 1.0` (preserves calibrated probabilities for precision).
- **Regenerated Training Parquet**:
  - Schema change triggered clean regeneration of `outputs/train_pair_features_v3.parquet` (1,524,144 training candidate pairs).
- **Serialization**:
  - Model saved to `models/lgbm_pairwise_v3.pkl` and `models/lgbm_pairwise_v3.txt`.
  - Feature importances exported to `outputs/phase8_feature_importance.json`.

### 2D. Threshold Tuning & Validation Audit (`src/tune_threshold_v3.py`)
- **Fast Pre-Indexed Evaluation (`S1ScoredPool`)**:
  - Indexed 49,001 validation pools in 1.65 seconds, allowing millisecond threshold evaluations.
- **Top-10 Ground-Truth Match Count Ceiling**:
  - Prediction pool per $S_1$ capped at top-10 candidates sorted by model probability (ground truth max matches across 2.2M entities is 11, $P_{99} = 8.0$).
- **Dominant Margin Thresholding**:
  - Forces top-1 prediction if $P_{\text{top1}} \ge 0.60$ and $P_{\text{top1}} - P_{\text{top2}} \ge 0.15$.
- **Global Decision Threshold**:
  - Single open-set compliant threshold sweep across $[0.55, 0.85]$ step 0.01.
  - Optimal threshold: $T^* = 0.64$.
- **Generated Reports**:
  - `outputs/phase9_threshold_tuning_report.json`
  - `outputs/phase9_error_report.json`
  - `outputs/phase9_error_samples.json`

---

## 3. Top Feature Importance Highlights

From `outputs/phase8_feature_importance.json` (ranked by split gain):

| Rank | Feature | Total Split Gain | Rationale / Impact |
|---|---|---|---|
| 1 | `addr_token_set_ratio` | 3,694,059 | Core address similarity metric |
| 2 | `addr_token_dice` | 1,023,260 | Overlap dice metric on address tokens |
| **3** | **`rank_addr_sim_in_s1`** | **790,772** | **New within-entity relative feature — #3 highest gain!** |
| 4 | `addr_token_jaccard` | 712,257 | Address jaccard similarity |
| 5 | `name_partial_ratio` | 466,763 | Core name substring match |
| 6 | `name_char_3gram_jaccard` | 312,036 | Substring character trigram jaccard |
| 7 | `addr_cand_len` | 222,643 | Candidate address character length |
| 8 | `addr_house_number_match` | 202,100 | Exact match on leading house numbers |
| 9 | `name_token_jaccard` | 130,432 | Name token jaccard |
| 10 | `name_token_sort_ratio` | 127,978 | Permutation-invariant name similarity |
| ... | `delta_addr_sim_to_top1` | 48,912 | New relative feature (gap to top candidate) |
| ... | `blocked_by_pass_r` | 12,385 | New Pass R provenance indicator |

---

## 4. Threshold Sweep Profile

From `outputs/phase9_threshold_tuning_report.json`:

```
Threshold   Macro F0.5   Macro Precision   Macro Recall   Matches
--------------------------------------------------------------------
T=0.55        0.8320       0.9074            0.7003         122,444
T=0.58        0.8323       0.9086            0.6989         121,799
T=0.60        0.8323       0.9091            0.6976         121,364
T=0.62        0.8324       0.9098            0.6962         120,950
T=0.63        0.8324       0.9103            0.6956         120,736
T=0.64  ★     0.8325       0.9106            0.6949         120,514  <- OPTIMAL
T=0.65        0.8324       0.9110            0.6941         120,281
T=0.68        0.8324       0.9120            0.6919         119,622
T=0.70        0.8322       0.9126            0.6901         119,148
T=0.75        0.8313       0.9140            0.6850         117,830
T=0.80        0.8297       0.9151            0.6787         116,287
```

---

## 5. Frozen Production Parameters for Test System

For the external compute system running inference on `dataset/test`:

1. **Candidate Blocking**: `src/blocking_v3.py` (Passes C, S, E, F, H, I, J, M, P, Q, R).
2. **Pairwise Feature Engineering**: `src/features_v3.py` (49 active features including within-entity relative features).
3. **Model Weights**: `models/lgbm_pairwise_v3.pkl` (or `models/lgbm_pairwise_v3.txt`).
4. **Global Decision Rule**:
   - Filter to top-10 candidates per $S_1$ entity sorted by model probability.
   - Match condition:
     $$\text{Predict } (S_1, C) \iff P(S_1, C) \ge 0.64 \quad \text{OR} \quad \left(P(S_1, C) \ge 0.60 \;\land\; P(S_1, C) - P_{\text{second\_best}} \ge 0.15\right)$$
