# End-to-End Improvement Plan — Amazon ML Challenge 2026

**Project:** Amazon ML Challenge 2026 — Business Entity Resolution  
**Scope:** Offline Pipeline: Blocking (`blocking_v3.py`), Features (`features_v3.py`), Training (`train_lgbm_v3.py`), and Threshold Tuning & Validation Audit (`tune_threshold_v3.py`). *(Test inference on `dataset/test` is executed on external compute using these frozen deliverables).*  
**Target Metric:** **Macro $F_{0.5}$** (Precision weighted ~2.4× to ~2.9× more than Recall: $\beta=0.5$).  
**Execution Horizon:** ~1 Day Rapid Sprint.

---

## 1. Full Improvements Inventory (All Prior & New Items)

### 1A. Blocking Passes (`src/blocking_v3.py`)
| Pass | Mechanism & Key | Purpose |
|---|---|---|
| **Pass C** | Exact Normalized Business Name | Core exact name matches |
| **Pass S** | Sorted Address Tokens (DF $\le 25$) | Recovers street-token permutations |
| **Pass E** | Sorted Name Tokens (DF $\le 50$) | Permuted name words |
| **Pass F** | Rare Name Token (DF $\le 25$) | Unique identifying words in business names |
| **Pass H** | Rare Address Token (DF $\le 100$) | Specific street / building tokens |
| **Pass I** | Numeric Anchor (ZIP/PIN code, leading-zero bug fixed) | Postal region anchors |
| **Pass J** | Stripped Core Name (Corporate suffixes removed, DF $\le 50$) | High-density core name matches |
| **Pass M** | Composite Rare (Rare Name + Rare Address, DF $\le 200$) | High-precision dual-anchor matches |
| **Pass P** | Postal Code Prefix + Rare Address Token | Cross-format local address recovery |
| **Pass Q** | House Number + Rare Address Token | Exact street number anchoring |
| **Pass R** *(New)* | 3-digit Postal Prefix + 3-char Core Name Prefix (DF $\le 50$) | Fast SQL catch for typos/transliterations |
| **Pass TF-IDF** | Top-15 cosine $\ge 0.65$ fallback for $S_1$ with $\le 3$ candidates | Fallback for OCR/transliteration misses |

---

### 1B. Feature Engineering (`src/features_v3.py`)
1. **Provenance Features**:
   - Indicator flags for all active blocking passes: `blocked_by_pass_c`, `blocked_by_pass_s`, `blocked_by_pass_e`, `blocked_by_pass_f`, `blocked_by_pass_h`, `blocked_by_pass_i`, `blocked_by_pass_j`, `blocked_by_pass_m`, `blocked_by_pass_p`, `blocked_by_pass_q`, `blocked_by_pass_r`, `blocked_by_pass_tfidf`, plus `num_blocking_passes`.
2. **Metadata Features**:
   - `cand_is_s2`, `s1_cand_count_log`. *(Dead feature `same_country` pruned)*.
3. **Name Similarity Features**:
   - `name_exact_match`, `name_fuzz_ratio`, `name_partial_ratio`, `name_token_sort_ratio`, `name_token_set_ratio`.
   - `name_jaro_winkler`, `name_levenshtein_sim`.
   - Character n-gram Jaccard/Dice (2-gram, 3-gram), Token Jaccard/Dice.
   - `name_token_count_diff`, `name_length_diff`, `name_length_ratio`.
   - `name_prefix_match`, `name_prefix_ratio`, `name_core_token_overlap`.
   - `shared_rare_token_count`.
4. **Address & Component Similarity Features**:
   - `addr_exact_match`, `addr_fuzz_ratio`, `addr_token_sort_ratio`, `addr_token_set_ratio`.
   - `addr_jaro_winkler`, `addr_token_jaccard`, `addr_token_dice`.
   - `addr_num_token_overlap`, `both_has_numbers`, `both_numeric_anchors_match`.
   - `addr_house_number_match`: Exact match on leading house numbers.
   - `both_addr_present`.
   - Component & Structure Features: Landmark token match (`opp`, `near`, `behind`), Postal/PIN prefix match (3-digit, 4-digit).
5. **Within-Entity Relative & Learning-to-Rank Features** *(New Priority)*:
   - `delta_addr_sim_to_top1`: $(\max_{c \in S_1}(\text{addr\_token\_set\_ratio}) - \text{addr\_token\_set\_ratio})$.
   - `rank_addr_sim_in_s1`: Dense rank of candidate within $S_1$ pool by address similarity.
   - `ratio_to_second_best`: Ratio of top-1 address similarity to top-2 similarity per $S_1$.
6. **Pruned Dead Features**:
   - Remove zero-gain features: `same_country`, `blocked_by_pass_tfidf` (if disabled), `name_s1_is_missing`, `name_cand_is_missing`, `addr_s1_is_missing`.

---

### 1C. Classifier Training & Regularization (`src/train_lgbm_v3.py`)
1. **Objective & Calibration**:
   - `objective: binary`, `metric: binary_logloss`.
   - **`scale_pos_weight = 1.0`** (Rebalancing to 11 is rejected because precision is weighted 2× more than recall in $F_{0.5}$).
2. **Monotonicity Constraints**:
   - Enforce `monotone_constraints = +1` on: `addr_token_set_ratio`, `addr_token_jaccard`, `addr_token_dice`, `name_fuzz_ratio`, `name_token_set_ratio`. Higher similarity must never decrease match probability.
3. **Regularization & Hyperparameters**:
   - `learning_rate = 0.035`, `num_leaves = 63`, `min_child_samples = 50`.
   - `feature_fraction = 0.75`, `bagging_fraction = 0.80`, `bagging_freq = 1`.
   - Regularization: `reg_alpha = 0.1` ($L_1$), `reg_lambda = 1.0` ($L_2$) to eliminate $0.999+$ overconfident false positives.
   - `early_stopping_rounds = 50` on internal validation set.
4. **Serialization**:
   - Export `models/lgbm_pairwise_v3.pkl` (binary format, immune to Windows CRLF line-ending drift) and `models/lgbm_pairwise_v3.txt`.
   - Export `outputs/phase8_feature_importance.json`.

---

### 1D. Threshold Tuning, Outlier Capping & Validation Audit (`src/tune_threshold_v3.py`)
1. **Single Global Decision Threshold**:
   - Strictly open-set compliant (NO `if country == 'US' / 'India'`).
   - Fine-grained sweep $T \in [0.55, 0.85]$ step 0.01 on 50k validation $S_1$ entities.
2. **Dominant Margin Thresholding**:
   - Predict candidate $i$ if:
     $P_i \ge T^* \quad \text{OR} \quad (P_i \ge 0.60 \;\text{AND}\; P_i - P_{\text{second\_best}} \ge 0.15)$.
   - Recovers high-confidence isolated true matches without admitting noisy clusters.
3. **Ground-Truth Match Count Ceiling (Chain Outlier Suppression)**:
   - Ground truth max matches across 2.2M entities is **11** ($P_{99} = 8.0$).
   - Cap predictions per $S_1$ to top 8–10 candidates sorted by predicted probability.
   - Prevents multi-branch franchise false-positive explosions (which caused up to 157 matches in raw inference).
4. **Comprehensive Validation Audits**:
   - Produce full sub-segment performance reports (US vs. India, singletons vs. non-singletons, S2 vs. S3 targets).
   - Generate:
     - `outputs/phase9_threshold_tuning_report.json`
     - `outputs/phase9_error_report.json`
     - `outputs/phase9_error_samples.json`

---

## 2. Step-by-Step Execution Sequence for Agent

```mermaid
graph TD
    A[Step 1: blocking_v3.py] -->|11 Pareto SQL Passes + Pass R| B[outputs/val_candidate_pairs_v4.tsv]
    B --> C[Step 2: features_v3.py]
    C -->|52+ Features + Relative Ranks| D[outputs/val_pair_features_v3.parquet]
    D --> E[Step 3: train_lgbm_v3.py]
    E -->|Monotonicity + L1/L2 Regularization| F[models/lgbm_pairwise_v3.pkl]
    F --> G[Step 4: tune_threshold_v3.py]
    G -->|Global T* + Margin + Top-10 Cap| H[Validation Reports & Optimal Parameters]
    H --> I[Step 5: Deliverable Handoff for Test Inference System]
```

1. **Execute Step 1 (Blocking)**:
   - Add Pass R to `src/blocking_v3.py`.
   - Run blocking script on validation set. Verify recall $\ge 72\%$ and export candidate TSV.
2. **Execute Step 2 (Features)**:
   - Update `src/features_v3.py` and `src/train_lgbm_v3.py` with within-entity relative features and pruned dead features.
   - Generate validation feature parquet. Verify 0 NaNs, 0 Infs, 0 Nulls.
3. **Execute Step 3 (Training)**:
   - Train LightGBM with monotonicity constraints and $L_1/L_2$ regularization.
   - Verify early stopping and serialize both `.pkl` and `.txt` models.
4. **Execute Step 4 (Tuning & Validation Audit)**:
   - Run threshold sweep, margin rule, and top-10 cap in `src/tune_threshold_v3.py`.
   - Verify overall Macro $F_{0.5}$, US/India segment metrics, and singleton accuracy.
   - Save full audit JSON reports.
5. **Step 5 (Handoff Artifacts)**:
   - Document optimal parameters ($T^*$, margin gap, top-K cap) in `reports_instructions/HANDOFF.md` for the test inference system.
