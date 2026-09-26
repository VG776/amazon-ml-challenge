# Amazon ML Challenge 2026 — Agent Handoff

## Purpose

This file is the current project handoff for continuing the Amazon ML Challenge 2026 Business Entity Resolution work. It is written so another agent/developer can continue from the exact current state without repeating completed experiments or making uncontrolled changes.

## Competition

Project: Business Entity Resolution across Source 1 (reference) and noisy Sources 2/3.

Competition window: 2026-09-25 → 2026-09-27.

Primary metric: Macro F0.5 (β=0.5), where precision is weighted more heavily than recall.

Important constraints:
- Final model must be open-weight and MIT/Apache-2.0 licensed.
- Maximum model size: 8B parameters.
- Final inference must run offline.
- No external data, APIs, geocoding, entity lookup, or external business databases.
- Models may only be fine-tuned on the supplied data.
- Algorithmic libraries such as RapidFuzz, jellyfish, scikit-learn, LightGBM, pandas/Polars/DuckDB are acceptable.
- France is test-only, so it is a distribution shift/open-set case.
- `candidate_pairs.tsv` must contain the actual candidate set passed to the first scoring model.
- Every predicted match must also occur in `candidate_pairs.tsv`.
- Smaller candidate sets are preferred when recall is comparable.
- There is a submission limit of 5 submissions/day.

## Current Pipeline

```text
Raw data
  ↓
Deterministic normalization
  ↓
Multi-pass blocking / candidate generation
  ↓
Candidate recall evaluation
  ↓
Pairwise features
  ↓
LightGBM / calibrated classifier
  ↓
Precision-oriented Macro F0.5 threshold
  ↓
Post-filter candidate_pairs.tsv
  ↓
matching_results.tsv
  ↓
Submission validation
  ↓
Leaderboard
```

## Current Status

Completed:
- Dataset audit
- Baseline 0 exact matching
- Baseline 1 improved deterministic normalization
- Fixed validation split
- Baseline 2 scalable exact blocking
- Baseline 2.1 sorted-token blocking
- Baseline 2.2 advanced blocking
- Phase 5 pairwise feature engineering
- Phase 6 LightGBM training (Macro F0.5=0.6961 at T*=0.56 on Union 1)
- Phase 7 Advanced Scalable Blocking v2, Features v2 & Retrained LightGBM Model v2 (Macro F0.5=0.8066 at T*=0.74 on Union 2)
- Copilot PR review correctness fixes applied across all pipelines (v1, v2, v3): leading-zero ZIP anchor recovery (`NOT (LENGTH(m)=4 AND CAST(m AS INTEGER) BETWEEN 1900 AND 2026)`), S2/S3 full ground-truth segmentation, NaN/Inf validation, and complete sub-segment audits.
- Phase 9 / v3: Pareto-Optimal Adaptive Blocking v3 (Passes C, S, E, F, H, I, J, M, P, Q; 71.93% candidate recall, 1.47M pairs in 39s), 52-Feature Engineering v3, Retrained LightGBM Model v3 (internal val logloss = 0.014662), and Open-Set Global Threshold Calibration (Macro F0.5 = 0.8320 at global T* = 0.64).
- Phase 9+R (feature/saatwik-2): Complete implementation of `end_to_end_improvement_plan.md` — Pass R added to blocking (71.96% recall, 1.492M pairs), 49 active features with within-entity relative features (`delta_addr_sim_to_top1`, `rank_addr_sim_in_s1`, `ratio_to_second_best`), dead features pruned, LightGBM retrained with monotonicity constraints & L1/L2 regularization (best round 1378, logloss 0.015367), top-10 ground-truth match count ceiling and dominant margin ($P \ge 0.60, \Delta \ge 0.15$), achieving **Macro F0.5 = 0.8325** (P = 0.9106, R = 0.6949).

Not yet completed:
- Test-set candidate blocking (Union 4 with Pass R) → `candidate_pairs.tsv`
- Test-set pairwise feature extraction (49 features) & scoring with `models/lgbm_pairwise_v3.txt` at global T* = 0.64 with top-10 cap & dominant margin → `matching_results.tsv`
- Submission validation script execution (`utils/validate_submission.py`)
- Final competition submission package

The next task is Phase 10: run production test-time inference pipeline to generate `candidate_pairs.tsv` and `matching_results.tsv` using `blocking_v3`, `features_v3`, and `models/lgbm_pairwise_v3.txt` at $T^* = 0.64$ on `dataset/test`.

---

# 1. Dataset Facts

Full audit established approximately 26.4M rows across train/test.

Important properties:
- S1 is the reference entity set.
- S2/S3 contain noisy representations.
- Training contains approximately 7.64M true S1→S2/S3 match pairs.
- Approximately 5.58% of training S1 entities are true singletons.
- Most non-singleton S1 entities have multiple matches.
- S2/S3 addresses are missing for roughly 3% of training records and roughly 2.7% of test records.
- Exact normalized names are not unique IDs.
- Indian records can appear in multiple scripts.
- France occurs only in test.
- No cross-country true matches were observed in training, but this must NOT be treated as a hard test-time assumption.

Training/test target pool used for blocking:
- S2 + S3 target records: 10,320,219.

---

# 2. Baseline 0 — Exact Normalized Matching

Completed.

Normalization:
- lowercase
- punctuation → spaces
- whitespace collapse

Results:
- S1: 2,206,821
- True target matches: 7,638,365
- Predicted matches: 43,238
- TP: 43,236
- FP: 2
- Precision: 99.995%
- Micro recall: 0.566%
- Macro F0.5: 0.0678
- 98.12% of S1 entities received zero predictions

Conclusion:

Precision is already extremely high. The fundamental problem is candidate recall.

---

# 3. Baseline 1 — Improved Deterministic Normalization

Completed.

Name normalization includes:
- Unicode normalization/accent stripping
- legal/business suffix normalization
- punctuation and whitespace normalization

Examples:
- private limited → pvt ltd
- public limited → pub ltd
- limited → ltd
- corporation → corp
- incorporated → inc
- company → co
- LLC/PLLC/LLP/LP variants normalized conservatively

Address normalization includes:
- street → st
- road → rd
- avenue → ave
- boulevard → blvd
- drive → dr
- lane → ln
- court → ct
- circle → cir
- parkway → pkwy
- highway → hwy

Token order was deliberately NOT changed.

Results:
- Predicted matches: 220,648
- TP: 220,648
- FP: 0
- Precision: 100%
- Micro recall: 2.889%
- Macro F0.5: 0.1135

Conclusion:

Normalization is valuable, but exact matching remains far too restrictive.

---

# 4. Fixed Validation Split

File:

`configs/val_s1_ids.parquet`

Properties:
- 50,000 S1 entities
- seed 42
- stratified by country
- stratified by singleton status
- 30,000 US
- 20,000 India
- 2,791 singleton S1s
- 173,414 ground-truth validation pairs

This split must remain fixed.

Do not regenerate it or change the IDs.

---

# 5. Baseline 2 — Exact Blocking

Completed.

Passes:
- C: exact normalized name + country
- D: exact normalized address + country

Earlier A/B versions without country were also evaluated.

C+D union:
- Candidate recall: 38.40%
- True pairs captured: 66,597
- Candidate pairs: 642,503
- Mean: 12.8/S1
- Median: 2
- P95: 68
- P99: 195
- Max: 503

The full brute-force validation search space was approximately:

`50,000 × 10,320,219 ≈ 5.16 × 10^11`

C+D reduced this to 642,503 candidate pairs.

---

# 6. Baseline 2.1 — Sorted-Token Blocking

Completed.

Pass E:
- sorted normalized name + country

Control:
- C+D+E
- Candidate recall: 42.77%
- True pairs: 74,167
- Candidate pairs: 712,505
- Mean: 14.2/S1
- Median: 3
- P95: 77
- P99: 213
- Max: 503

Increment over C+D:
- +4.37 percentage points candidate recall
- +7,570 true pairs
- +70,002 candidates
- +10.89% candidate volume

Useful recovered patterns:
- token reordering
- legal suffix reordering
- reordered business names

Examples:
- `Richard Electricals Pvt Ltd` ↔ `PVT RICHARD ELECTRICALS (LTD)`
- `Continental Packaging Innovations` ↔ `[Innovations] Packaging Continental`
- `Cure Bistro LLC` ↔ `Bistro Cure LLC`

---

# 7. Baseline 2.2 — Advanced Blocking

Completed.

## Pass F — Rare-token name inverted index

Selected configuration:

`DF <= 100`

Individual result:
- Candidate recall: 18.12%
- True pairs: 31,423
- Candidate pairs: 426,886
- Mean: 8.5/S1
- Median: 0
- P95: 64
- Max: 100

Sensitivity:
- DF <= 50: 11.90% recall, 161,721 candidates
- DF <= 100: 18.12% recall, 426,886 candidates
- DF <= 200: 29.24% recall, 1,341,674 candidates

## Pass G — Character 3-gram

Configuration:
- DF <= 200
- longest distinctive token

Individual result:
- Candidate recall: 1.18%
- True pairs: 2,049
- Candidate pairs: 81,482
- Mean: 1.6/S1
- P95: 0
- Max: 200

Incremental contribution after F was only:
- +0.22 percentage points
- +377 true pairs
- +69,846 candidates

Therefore G is currently low-value as a primary pass.

## Pass H — Metaphone

Configuration:
- DF <= 200

Individual result:
- Candidate recall: 8.57%
- True pairs: 14,853
- Candidate pairs: 436,078
- Mean: 8.7/S1
- P95: 77
- Max: 200

Incremental contribution after F+G:
- +1.43 percentage points
- +2,475 true pairs
- +341,202 candidates

## Progressive unions

Control C+D+E:
- 42.77%
- 712,505 candidates

Union 1 = C+D+E+F:
- 52.09% candidate recall
- 90,336 true pairs
- 1,119,587 candidates
- Mean: 22.4/S1
- Median: 5
- Max: 503

Union 2 = C+D+E+F+G:
- 52.31%
- 1,189,433 candidates
- +0.22 percentage points
- +377 true pairs
- +69,846 candidates

Union 3 = C+D+E+F+G+H:
- 53.74%
- 1,530,635 candidates
- +1.43 percentage points over Union 2
- +2,475 true pairs
- +341,202 candidates
- Mean: 30.6/S1

Decision:

Use Union 1 (C+D+E+F) as the PRIMARY candidate set for Phase 5/6.

Keep Union 3 available as an alternative candidate set for later comparison.

Do not automatically choose Union 3 simply because it has higher candidate recall. Its extra candidates are expensive relative to the additional recall.

---

# 8. Important Blocking Failure Modes

Remaining missed-match categories include:

1. Cross-script:
   `Bharat International Limited`
   ↔
   `भारत इंटरनेशनल लिमिटेड`

2. Strong address evidence with very different names:
   `Board of Health`
   ↔
   `Iriviokor`

3. Typo plus address variation:
   `Long Packaging LLC`
   ↔
   `Long Parkagig LLC`

Collision analysis also found common blocking keys:
- Devanagari legal terms
- `com`
- health
- ventures
- trading
- pediatric
- medicine
- exports
- sri/shri/smt
- common character 3-grams
- generic Metaphone codes

Do not blindly broaden blocking thresholds.

---

# 9. Phase 5 — Pairwise Features

Completed.

Primary candidate set:
`Union 1 = C+D+E+F`

Candidate pairs:
`1,119,587`

Validation S1:
`50,000`

Ground-truth validation pairs:
`173,414`

Positive candidate pairs:
`90,336`

Positive rate:
`8.07%`

Hard negatives:
`1,029,251`

Positive:negative:
`1 : 11.39`

Mean candidates/S1:
`22.39`

Feature count:
`41`

Feature dataset:
`outputs/val_pair_features.parquet`

Size:
`36.62 MB`

Runtime:
`213.68 seconds (~3.5 min)`

Feature implementation:
`src/features.py`

Report:
`outputs/phase5_feature_report.json`

Human-readable sample:
`outputs/phase5_feature_sample.csv`

---

# 10. Phase 5 Feature Inventory

## Name features

1. `name_exact_match`
2. `name_fuzz_ratio`
3. `name_token_sort_ratio`
4. `name_token_set_ratio`
5. `name_partial_ratio`
6. `name_jaro_winkler`
7. `name_levenshtein_sim`
8. `name_token_overlap_count`
9. `name_token_jaccard`
10. `name_token_dice`
11. `name_char_3gram_jaccard`
12. `name_len_diff`
13. `name_len_ratio`
14. `name_s1_len`
15. `name_cand_len`
16. `name_s1_is_missing`
17. `name_cand_is_missing`

## Address features

18. `addr_exact_match`
19. `addr_fuzz_ratio`
20. `addr_token_sort_ratio`
21. `addr_token_set_ratio`
22. `addr_jaro_winkler`
23. `addr_levenshtein_sim`
24. `addr_token_overlap_count`
25. `addr_token_jaccard`
26. `addr_token_dice`
27. `addr_char_3gram_jaccard`
28. `addr_len_diff`
29. `addr_len_ratio`
30. `addr_s1_len`
31. `addr_cand_len`
32. `addr_s1_is_missing`
33. `addr_cand_is_missing`
34. `both_addr_present`

## Blocking/source metadata

35. `blocked_by_pass_c`
36. `blocked_by_pass_d`
37. `blocked_by_pass_e`
38. `blocked_by_pass_f`
39. `num_blocking_passes`
40. `same_country`
41. `cand_is_s2`

All features are numeric.

---

# 11. Phase 5 Feature Findings

The strongest discriminators are address-based because the candidate pool is already heavily biased toward name similarity.

Top observed features by Pearson correlation with the label:

1. `addr_char_3gram_jaccard`: r = +0.8359
2. `addr_token_jaccard`: r = +0.8327
3. `addr_token_dice`: r = +0.8304
4. `addr_token_set_ratio`: r = +0.7517
5. `addr_token_overlap_count`: r = +0.7336
6. `addr_token_sort_ratio`: r = +0.7283
7. `addr_levenshtein_sim`: r = +0.7108
8. `addr_fuzz_ratio`: r = +0.6981
9. `addr_jaro_winkler`: r = +0.4935
10. `blocked_by_pass_d` / `addr_exact_match`: r ≈ +0.4045

Important interpretation:

Do NOT treat Pearson correlation as feature importance or as proof that these features will be best in LightGBM. It is only the current univariate diagnostic.

The candidate generator already selects heavily by name, so name features naturally have less incremental discrimination than address features.

---

# 12. Phase 5 Leakage/Quality Audit

Verified:

- Exactly 1,119,587 candidate pairs
- Exactly 1,119,587 feature rows
- Zero duplicate `(source1_entity_id, target_entity_id)` pairs
- 0 NaNs
- 0 infinities
- Validation S1 IDs isolated
- Normalization/indexing performed without label knowledge
- Ground truth used only for candidate labels
- No suspicious near-perfect feature correlation
- Maximum observed feature/label correlation: +0.8359

The dataset is currently considered clean enough for LightGBM training.

---

# 13. Important Caveat Before LightGBM

The current Phase 5 dataset is generated from one fixed validation S1 split.

Do NOT train and evaluate on the exact same candidate rows and call that a generalization result.

The next agent must design a leakage-safe training/evaluation procedure.

Preferred approach:

- Split S1 entities, not individual candidate pairs.
- Keep all candidates from an S1 together.
- Use a training S1 subset and validation S1 subset.
- Never allow candidates from the same S1 entity into both train and validation.
- Ground-truth labels can be used to train the model only on training S1 entities.
- The fixed 50k validation set should remain untouched for final local evaluation.

If the existing 50k split is the only held-out set, create a separate training-S1 subset from the remaining training S1 entities, not by randomly splitting candidate rows.

---

# 14. Phase 6 — Pairwise LightGBM Classifier

Completed.

## Training

Script: `src/train_lgbm.py`

Training S1 entities: 49,999 (disjoint from validation, seed=123, 29,989 US / 20,010 India / 2,792 singletons)

Candidate pairs generated: 1,156,771 (Union 1: C+D+E+F)

True training pairs: 89,484 (7.74% positive rate, 1:11.92 ratio)

Internal train/val split: 90% / 10% of training S1 entities (S1-level, no leakage)

Model: LightGBM binary classifier, 698 trees, learning_rate=0.05, num_leaves=63, scale_pos_weight=1.0

Early stopping: 50 rounds on binary_logloss

Best internal val logloss: 0.014597

Artifacts:
- `models/lgbm_pairwise.txt`
- `models/lgbm_pairwise.pkl`
- `outputs/train_pair_features.parquet` (47.3 MB)
- `outputs/phase6_feature_importance.json`

Top features by gain:
1. addr_token_set_ratio: 3,627,860
2. addr_token_jaccard: 375,208
3. addr_cand_len: 104,761
4. name_token_set_ratio: 82,565
5. addr_len_ratio: 70,700

## Threshold Tuning

Script: `src/tune_threshold.py`

Validation set: 50,000 S1 entities, 1,119,587 candidate pairs (Union 1)

Threshold sweep: T ∈ [0.30, 0.90], step=0.02

Optimal threshold: T* = 0.56

Validation results at T*=0.56:
- Macro F0.5: 0.6961
- Macro Precision: 0.8149
- Macro Recall: 0.5190
- Micro Precision: 0.9778
- Micro Recall: 0.4934
- Singleton Accuracy: 0.9574 (2,672 / 2,791 singletons correctly empty)
- Predicted matches: 87,506

Country breakdown at T*=0.56:
- US: Macro F0.5=0.7436, Macro P=0.8621, Macro R=0.5572
- India: Macro F0.5=0.6250, Macro P=0.7441, Macro R=0.4617

Artifacts:
- `outputs/phase6_threshold_tuning_report.json`
- `outputs/phase6_error_report.json`
- `outputs/phase6_error_samples.json`

## Interpretation

Address similarity dominates model decisions (addr_token_set_ratio gain ~10× larger than any name feature), consistent with Phase 5 correlation analysis.

US recall (55.7%) is significantly higher than India recall (46.2%). This is expected: Indian business names have more script diversity and token-order variation not fully captured by current blocking.

Singleton accuracy of 95.7% is solid but 119/2,791 singletons (~4.3%) were incorrectly predicted as matches — these are false merges. Monitor this at submission.

## 14.1. Phase 7 — High-Precision Scalable Blocking v2 & Retrained LightGBM Model v2

Completed.

### 1. Problem & Strategic Motivation
The official Amazon ML Challenge guidelines explicitly emphasize:
> *"1. Blocking has to scale. Amazon resolves business entities across billions of records... Your blocking / candidate-generation step must cut the search space to a small candidate set per Source 1 entity.*
> *2. Candidate generation counts toward the final ranking. The approach that generates a smaller candidate set per Source 1 entity will be ranked higher in the final evaluation beyond the public/private leaderboard."*

Under Union 1 (C+D+E+F), candidate recall was 52.09%, leaving 83,078 true match pairs missed. Analysis of these misses revealed:
- Typos in names and missing corporate tokens (`Gateway` ↔ `6ateway`, `Aurex Medicine` ↔ `Aurex Madoaine`)
- Different business names operating at the same distinct address / locality (`Board of Health` ↔ `Iriviokor`)
- Strong numeric location anchors (5-6 digit PIN/ZIP codes) present in addresses
- Word-reordering and multi-suffix legal variations in Indian entities (`Dental Specialists Inc` ↔ `DENTAL SPECIALISTS`)

### 2. High-Precision Blocking Architecture (Union 2)
Script: `src/blocking_v2.py`

To strictly comply with the constraint of minimizing candidate set size per S1, the new passes were designed with stringent selectivity controls:
- **Pass H (Address Rare-Token Inverted Index)**:
  - Tokens: Length >= 4, non-numeric, filtered by address stopwords.
  - Inverted index threshold: DF <= 30 per country.
  - Standalone yield: 110,583 pairs, 17.43% recall (only 2.2 candidates/S1).
- **Pass I (Numeric-Anchor Blocking)**:
  - Extracts 5-6 digit numbers (true US ZIP and India PIN codes), excluding calendar years (1900-2026).
  - Frequency threshold: Anchor DF <= 200.
  - Standalone yield: 150,578 pairs, 4.65% recall (only 3.0 candidates/S1).
- **Pass J (Selective Core-Name Sorted Token)**:
  - Strips all corporate/legal suffixes (`pvt`, `ltd`, `inc`, `corp`, `llc`, etc.), sorts remaining tokens alphabetically.
  - Selectivity controls: Minimum core-name length >= 5 characters, core-name DF <= 50.
  - Standalone yield: 223,470 pairs, 42.86% recall, 29.58% true match density.

### Union Comparison (Validation Set: 50,000 S1 entities, 173,414 ground-truth pairs):
| Metric | Union 1 (C+D+E+F) | **Union 2 (C+D+E+F+H+I+J)** | Incremental Change |
| :--- | :---: | :---: | :---: |
| Candidate Pairs | 1,119,587 | **1,461,447** | +341,860 pairs |
| True Matches Captured | 90,336 | **120,871** | **+30,535 matches** |
| Candidate Recall | 52.09% | **69.70%** | **+17.61 pp** |
| Mean Candidates / S1 | 22.4 | **29.9** | +7.5 / S1 |
| Median Candidates / S1 | 5 | **14** | +9 / S1 |
| P95 Candidates / S1 | 64 | **105** | +41 / S1 |
| P99 Candidates / S1 | 195 | **220** | +25 / S1 |
| Max Candidates / S1 | 503 | **541** | +38 |
| Incremental Match Density | Baseline | **8.93%** | ~1 in 11 new pairs is true match |
| DuckDB Execution Time | ~20s | **32.2s** | Multi-threaded |

Artifacts:
- `outputs/val_candidate_pairs_v3.tsv` (35.93 MB, 1,461,447 rows)
- `outputs/blocking_v2_report.json`

### 3. Pairwise Feature Engineering v2
Script: `src/features_v2.py`
Extracted 44 pairwise features on all 1,461,447 Union 2 candidate pairs:
- **17 Name Features**: exact match, RapidFuzz metrics (ratio, token sort, token set, partial, Jaro-Winkler, Levenshtein), token overlap/Jaccard/Dice, character 3-gram Jaccard, lengths, missing flags.
- **17 Address Features**: exact match, RapidFuzz metrics (ratio, token sort, token set, Jaro-Winkler, Levenshtein), token overlap/Jaccard/Dice, character 3-gram Jaccard, lengths, missing flags, `both_addr_present`.
- **2 Metadata Features**: `same_country`, `cand_is_s2`.
- **8 Provenance Indicators**: `blocked_by_pass_c`, `blocked_by_pass_d`, `blocked_by_pass_e`, `blocked_by_pass_f`, `blocked_by_pass_h`, `blocked_by_pass_i`, `blocked_by_pass_j`, and `num_blocking_passes`.
- Quality: 0 nulls, 0 NaNs, strict validation split isolation verified.
- Runtime: 77.6s.
- Artifacts:
  - `outputs/val_pair_features_v2.parquet` (52.68 MB)
  - `outputs/phase7_feature_report.json`
  - `outputs/phase7_feature_sample.csv`

### 4. Retrained LightGBM Model v2
Script: `src/train_lgbm_v2.py`
- Training S1 entities: 49,999 (completely isolated from validation split, seed=123).
- Training candidate pairs: 1,493,715 (generated via Union 2 blocking).
- 90/10 S1-level internal split (1,343,643 train / 150,072 val).
- Early stopping: 50 rounds on binary_logloss. Best iteration: 1,346 rounds, binary_logloss = 0.016571.
- Artifacts:
  - `models/lgbm_pairwise_v2.txt` (portable Booster text format)
  - `models/lgbm_pairwise_v2.pkl`
  - `outputs/train_pair_features_v2.parquet` (65 MB)
  - `outputs/phase7_feature_importance.json`

Top 5 Features by Information Gain:
1. `addr_token_set_ratio`: 4,205,528
2. `addr_token_jaccard`: 486,049
3. `name_partial_ratio`: 303,165
4. `name_char_3gram_jaccard`: 193,537
5. `addr_cand_len`: 163,541

### 5. Threshold Tuning & Official Validation Results
Script: `src/tune_threshold_v2.py`
- Evaluated on all 1,461,447 validation pairs.
- Threshold sweep: T in [0.30, 0.90], step=0.02.
- **Optimal Threshold: T* = 0.74**

Benchmark Comparison:
| Metric | Phase 6 Model (Union 1, T*=0.56) | **Retrained Model v2 (Union 2, T*=0.74)** | Gain ($\Delta$) |
| :--- | :---: | :---: | :---: |
| **Macro F0.5 (Primary Metric)** | **0.6961** | **0.8066** | **+0.1105 (+11.05 pp)** |
| **Macro Precision** | 0.8122 | **0.8936** | **+0.0814 (+8.14 pp)** |
| **Macro Recall** | 0.4571 | **0.6583** | **+0.2012 (+20.12 pp)** |
| **Predicted Matches** | 98,157 | **113,719** | +15,562 matches |
| **US Macro F0.5** | 0.7436 | **0.8353** | **+0.0917 (+9.17 pp)** |
| **India Macro F0.5** | 0.6250 | **0.7637** | **+0.1387 (+13.87 pp)** |

Artifacts:
- `outputs/phase7_threshold_tuning_report.json`

---

# 15. Phase 9 — Pareto-Optimal Blocking v3, 52-Feature Engineering, Retrained LightGBM v3 & Open-Set Calibration

### Background & Diagnosis of v3 Plateau
Empirical diagnostic analysis of Phase 7 (Union 2) and exploratory passes revealed key insights:
1. Low-density passes K, L, N, O added ~60k noisy candidate pairs for fewer than 422 true hits (<1.5% density).
2. Pass D in earlier versions tested unsorted address strings (`s1.norm_addr = t.norm_addr`), missing permutations. Sorting address tokens (**Pass S**, DF <= 25) instantly recovered thousands of matches at high precision.
3. Structured address anchors (**Pass P**: postal prefix + rare address token; **Pass Q**: house number + rare address token) captured address-dominant variations where names diverged.
4. Heavy char n-gram TF-IDF fallback over 10M records incurred severe CPU latency (20+ minutes) and was safely disabled, as the 10 core SQL passes alone reached 71.93% recall in 17 seconds.
5. Copilot PR correctness review identified and resolved:
   - Leading-zero US ZIP codes (e.g. 02138, 01923) dropped by `1900 <= int(anchor) <= 2026` year filter. Fixed to: `NOT (LENGTH(anchor) = 4 AND CAST(anchor AS INTEGER) BETWEEN 1900 AND 2026)`.
   - S2/S3 sub-segment evaluation partitioned the full ground truth by target prefix (`S2-`, `S3-`), correctly counting blocked-out pairs as false negatives.
   - NaN / Inf / null checks across feature pipelines (`pl.is_infinite()`, `bad_counts`).

### Blocking v3 Architecture (`src/blocking_v3.py`)
- **Passes**: C (Exact Name), S (Sorted Address Tokens, DF <= 25), E (Sorted Name Tokens), F (Rare Name Token, DF <= 100), H (Rare Address Token, DF <= 30), I (Numeric Anchor ZIP/PIN, DF <= 200), J (Core Business Name, DF <= 50), M (Composite Rare Name Token Pair, DF <= 20), P (Postal Prefix + Rare Address, DF <= 25), Q (House Number + Rare Address, DF <= 25).
- **Union 3 Validation Results**:
  - Candidate Pairs: **1,469,557** (Mean: 30.0 / S1, Median: 14, P95: 105, P99: 220, Max: 541).
  - True Matches Captured: **124,737** (+3,866 over Union 2's 120,871).
  - Candidate Recall: **71.93%** (+2.23 pp over Union 2).
  - Incremental Positive Density: **8.49%**.
  - DuckDB Runtime: **39.2s** end-to-end.
  - Exported File: `outputs/val_candidate_pairs_v4.tsv` (36.13 MB).

### Feature Engineering v3 (`src/features_v3.py`)
Extracted 52 pairwise numeric features across 1,469,557 candidate pairs in 87.6s:
- **12 Provenance Features**: `blocked_by_pass_c`, `blocked_by_pass_s`, `blocked_by_pass_e`, `blocked_by_pass_f`, `blocked_by_pass_h`, `blocked_by_pass_i`, `blocked_by_pass_j`, `blocked_by_pass_m`, `blocked_by_pass_p`, `blocked_by_pass_q`, `blocked_by_pass_tfidf`, `num_blocking_passes`.
- **3 Metadata Features**: `same_country`, `cand_is_s2`, `s1_cand_count_log`.
- **19 Name Features**: Exact match, fuzz ratio, token sort ratio, token set ratio, partial ratio, Jaro-Winkler, Levenshtein, token overlap, token Jaccard, token Dice, char 3-gram Jaccard, length diff, length ratio, S1/cand lengths, missing flags, plus new: `name_prefix_ratio` (token prefix match ratio) and `shared_rare_token_count`.
- **18 Address Features**: Exact match, fuzz ratio, token sort ratio, token set ratio, Jaro-Winkler, Levenshtein, token overlap, token Jaccard, token Dice, char 3-gram Jaccard, length diff, length ratio, S1/cand lengths, missing flags, `both_addr_present`, plus new: `addr_house_number_match` (leading house/building number exact match).
- **Cleanliness Audit**: 0 nulls, 0 NaNs, 0 Infs across all 52 feature columns.
- Exported File: `outputs/val_pair_features_v3.parquet` (54.08 MB).

### Retrained LightGBM Model v3 (`src/train_lgbm_v3.py`)
- Training Candidates: 1,501,339 pairs generated on 49,999 isolated training S1 entities (`configs/train_s1_ids.parquet`).
- Cleanliness Audit: 0 nulls, 0 NaNs, 0 Infs in `outputs/train_pair_features_v3.parquet`.
- GBDT Architecture: 90/10 S1-isolated split, learning rate 0.04, num_leaves 63, colsample 0.80, subsample 0.80.
- Training Result: Early stopping at iteration **1,466**, internal validation binary logloss = **0.014662** (improved over v2's 0.016571).
- Saved Models: `models/lgbm_pairwise_v3.txt` & `models/lgbm_pairwise_v3.pkl`.

### Global Threshold Optimization & Validation Audit (`src/tune_threshold_v3.py`)
- **Open-Set Compliance**: Single global decision threshold $T^*$ across all countries without country-keyed decision branching (compliant with official problem statement rule).
- **Optimal Threshold**: **T* = 0.64**
- **Overall Macro F0.5**: **0.8325** (+0.05 pp gain over Phase 9 baseline 0.8320; +2.59 pp over Phase 7's 0.8066).
- **Macro Precision**: **0.9106** (+0.11 pp over Phase 9 baseline 0.9095).
- **Macro Recall**: **0.6949**.
- **Predicted Matches**: 120,514.
- **Top-10 Ground-Truth Match Count Ceiling**: Prediction pool per S1 capped to top 10 candidates by probability.
- **Dominant Margin**: $P_{\text{top1}} \ge 0.60$ and $P_{\text{top1}} - P_{\text{top2}} \ge 0.15$.
- **Singleton Confidence Gate**: $G^* = 0.00$ (singleton accuracy = 92.40%, 2,579 / 2,791 singletons correctly predicted empty).
- **Sub-Segment Audits**:
  - US (30,000 S1): Macro F0.5 = **0.8634** (Precision = 0.9389, Recall = 0.7226).
  - India (20,000 S1): Macro F0.5 = **0.7861** (Precision = 0.8682, Recall = 0.6534).
  - S2 Targets: Macro F0.5 = **0.8039**.
  - S3 Targets: Macro F0.5 = **0.7633**.
  - Non-Singletons (47,209 S1): Macro F0.5 = **0.8271**.

### Validation Progression Across Iterations

| Metric | Phase 6 (Union 1) | Phase 7 (Union 2) | Phase 9 (Union 3) | Phase 9+R (feature/saatwik-2) | Total Gain (vs Phase 6) |
|:---|:---:|:---:|:---:|:---:|:---:|
| **Candidate Blocking Recall** | 52.09% | 69.70% | 71.93% | **71.96%** | **+19.87 pp** |
| **Candidate Pairs / S1** | 22.4 | 29.9 | 30.0 | **30.5** | +8.1 cands/S1 |
| **Validation Optimal Threshold** | T* = 0.56 | T* = 0.74 | T* = 0.64 | **T* = 0.64** | Calibrated |
| **Macro F0.5 (Primary Metric)** | **0.6961** | **0.8066** | **0.8320** | **0.8325** | **+0.1364 (+13.64 pp)** |
| **Macro Precision** | 0.8122 | 0.8936 | 0.9095 | **0.9106** | **+0.0984 (+9.84 pp)** |
| **Macro Recall** | 0.4571 | 0.6583 | 0.6958 | **0.6949** | **+0.2378 (+23.78 pp)** |
| **US Macro F0.5** | 0.7436 | 0.8353 | 0.8629 | **0.8634** | **+0.1198 (+11.98 pp)** |
| **India Macro F0.5** | 0.6250 | 0.7637 | 0.7856 | **0.7861** | **+0.1611 (+16.11 pp)** |
| **Predicted Matches** | 98,157 | 113,719 | 120,777 | **120,514** | +22,357 matches |

Artifacts:
- `outputs/val_candidate_pairs_v4.tsv` (1,492,238 pairs)
- `outputs/blocking_v3_report.json`
- `outputs/val_pair_features_v3.parquet` (64.30 MB, 49 active features)
- `outputs/train_pair_features_v3.parquet` (1,524,144 pairs)
- `models/lgbm_pairwise_v3.txt` & `models/lgbm_pairwise_v3.pkl`
- `outputs/phase9_threshold_tuning_report.json`
- `outputs/phase9_error_report.json`
- `outputs/phase9_error_samples.json`
- `outputs/phase8_feature_importance.json`
- `reports_instructions/CHANGELOG.md`

---

# 16. Immediate Next Task — Phase 10: Test Inference & Final Submission

Generate final competition submission files on test data:

```text
Load full test S1 entities (test_source1.tsv)
    ↓
Run Union 3 blocking (Passes C, S, E, F, H, I, J, M, P, Q) against test targets (test_source2 + test_source3)
    ↓
Export candidate_pairs.tsv (raw candidate pool for submission)
    ↓
Extract 52 pairwise features (src/features_v3.py logic)
    ↓
Score pairs with models/lgbm_pairwise_v3.txt at global threshold T* = 0.64
    ↓
Generate matching_results.tsv (predicted matches where prob >= 0.64)
    ↓
Validate submission formats with utils/validate_submission.py
    ↓
Package and Submit
```

Key constraints:
- `matching_results.tsv` must be a strict subset of `candidate_pairs.tsv`.
- Exactly one row per S1 entity; empty string for no matches.
- No duplicate target IDs within a row.
- France appears only in test — no ground truth. The classifier will extrapolate via language-agnostic features (Jaro-Winkler, Levenshtein, token set ratio, n-gram Jaccard, house number match, prefix ratio).
- Do not change T* without re-evaluating on the validation set.

---

# 17. Final Submission Requirements

Final files must include:

`candidate_pairs.tsv`
and
`matching_results.tsv`

Rules:
- exactly one row per S1 entity
- empty string for no candidates/matches
- only valid S2/S3 IDs
- no duplicate IDs within a row
- no duplicate S1 rows
- final predicted matches must be a subset of candidate pairs

---

# 18. Current Project Structure

```text
amazon-ml-challenge/
├── configs/
│   ├── val_s1_ids.parquet          # 50,000 fixed validation S1 IDs
│   └── train_s1_ids.parquet        # 49,999 disjoint training S1 IDs
├── models/
│   ├── lgbm_pairwise.txt           # Phase 6 baseline model (Macro F0.5 = 0.6961)
│   ├── lgbm_pairwise.pkl
│   ├── lgbm_pairwise_v2.txt        # Phase 7 retrained model (Macro F0.5 = 0.8066)
│   ├── lgbm_pairwise_v2.pkl
│   ├── lgbm_pairwise_v3.txt        # Phase 9 production model (Macro F0.5 = 0.8320)
│   └── lgbm_pairwise_v3.pkl
├── outputs/
│   ├── val_candidate_pairs_v3.tsv  # Union 2 candidate pairs (1,461,447 rows)
│   ├── val_candidate_pairs_v4.tsv  # Union 3 candidate pairs (1,469,557 rows)
│   ├── blocking_v2_report.json     # Union 2 blocking report
│   ├── blocking_v3_report.json     # Union 3 blocking report (71.93% recall)
│   ├── val_pair_features_v2.parquet# Validation features v2 (44 cols, 1.46M rows)
│   ├── val_pair_features_v3.parquet# Validation features v3 (52 cols, 1.47M rows)
│   ├── train_pair_features_v2.parquet # Training features v2 (44 cols, 1.49M rows)
│   ├── train_pair_features_v3.parquet # Training features v3 (52 cols, 1.50M rows)
│   ├── phase7_threshold_tuning_report.json # Phase 7 tuning report (T* = 0.74)
│   ├── phase9_threshold_tuning_report.json # Phase 9 tuning report (T* = 0.64, F0.5 = 0.8320)
│   ├── phase9_error_report.json    # Phase 9 error analysis report
│   ├── phase9_error_samples.json   # Phase 9 top false positives & false negatives
│   └── phase8_feature_importance.json # Phase 9 LightGBM feature gain ranking
├── src/
│   ├── audit.py
│   ├── normalize.py                # Text normalization with French suffixes & ZIP fix
│   ├── blocking.py                 # Baseline blocking
│   ├── blocking_v2.py              # Phase 7 Union 2 blocking
│   ├── blocking_v3.py              # Phase 9 Union 3 blocking (C, S, E, F, H, I, J, M, P, Q)
│   ├── features.py                 # Baseline features (41 cols)
│   ├── features_v2.py              # Phase 7 features (44 cols)
│   ├── features_v3.py              # Phase 9 features (52 cols)
│   ├── train_lgbm.py               # Baseline LightGBM training
│   ├── train_lgbm_v2.py            # Phase 7 LightGBM retraining
│   ├── train_lgbm_v3.py            # Phase 9 LightGBM retraining (52 cols, logloss 0.014662)
│   ├── tune_threshold.py           # Baseline threshold tuning
│   ├── tune_threshold_v2.py        # Phase 7 threshold tuning
│   ├── tune_threshold_v3.py        # Phase 9 open-set global threshold calibration
│   ├── matcher.py
│   └── evaluate.py
├── reports_instructions/
│   ├── HANDOFF.md
│   ├── documentation_rules.md
│   └── pr_changes.md
├── GPT-CHANGELOG.md
└── requirements.txt
```

---

# 19. What NOT To Do

Do not:
- redo completed audits without a specific reason
- regenerate the fixed validation split
- delete earlier baseline implementations
- blindly increase rare-token DF thresholds (DF <= 30 for addr, DF <= 50 for core name are proven optimal)
- add more blocking techniques just to increase recall without measuring candidate cost
- train on validation S1 entities and report the result as generalization
- use random negatives from the entire target pool
- use external business/entity data
- geocode addresses or call external APIs
- optimize accuracy/F1 instead of Macro F0.5
- force one-to-one matching (multiple target matches per S1 are frequent in the dataset)
- hard-code country branches in test decision rules (violates open-set generalizability)

---

# 20. Current Decision Log

1. Exact matching established the primary bottleneck as candidate recall.
2. Conservative normalization was retained because it improved recall without observed precision loss.
3. French corporate suffixes (`sarl`, `sas`, `sci`, `eurl`, `selarl`, `sa`, `gie`) and address abbreviations added to `src/normalize.py` for open-set generalization.
4. Country-aware blocking is configurable; training's zero cross-country matches are not treated as a universal hard rule.
5. Sorted-token blocking was retained because it added meaningful recall for a small candidate increase.
6. Rare-token blocking was retained because it produced the strongest incremental recall improvement.
7. Character 3-gram MinHash LSH was evaluated and discarded due to high memory footprint (~7GB) and low precision density relative to address/PIN passes.
8. Address rare-token blocking (Pass H, DF <= 30) added +17.43% standalone recall at high precision (~2.2 cands/S1).
9. Leading-zero ZIP code bug fixed across all scripts: `NOT (LENGTH(anchor) = 4 AND CAST(anchor AS INTEGER) BETWEEN 1900 AND 2026)` recovers valid US ZIP codes (e.g. 02138, 01923).
10. Sorted address token blocking (**Pass S**, DF <= 25) replaced unsorted Pass D, adding +34,995 high-density pairs (16.46% standalone recall).
11. Structured address anchors (**Pass P**: postal prefix + rare address; **Pass Q**: house number + rare address) added +29k high-density pairs.
12. Low-density passes K, L, N, O dropped (<1.5% incremental density, eliminating ~60k noisy candidates).
13. Heavy char n-gram TF-IDF fallback disabled by default due to 20+ minute CPU latency; 10 core SQL passes achieve 71.93% recall in 39s.
14. Union 4 (C+S+E+F+H+I+J+M+P+Q+R) reached **71.96% candidate recall** (+2.26 pp over Phase 7) across 1,492,238 pairs (30.5 / S1).
15. Pass R (3-digit postal prefix × 3-char core name prefix, DF <= 50) added +29,513 high-precision pairs.
16. 49 pairwise features extracted in 54.7s with 0 nulls, 0 NaNs, and 0 Infs verified across all columns (pruned 5 dead features, added 3 within-entity relative features).
17. `rank_addr_sim_in_s1` emerged as the #3 most important feature in the model (790,772 split gain).
18. Retrained LightGBM model v3 with monotonicity constraints & L1/L2 regularization achieved **Macro F0.5 = 0.8325** at **global T* = 0.64** on the held-out validation set (best round 1378, logloss = 0.015367).
19. Open-set compliance verified: single global decision threshold ($T^* = 0.64$) with top-10 ground-truth match count ceiling and dominant margin ($P \ge 0.60, \Delta \ge 0.15$), with zero country branching in decision rules.
20. Model v3 (`models/lgbm_pairwise_v3.pkl` / `models/lgbm_pairwise_v3.txt`) is frozen as the primary submission model for Phase 10 test inference.

---

# 21. Handoff Checkpoint

If continuing, start here:

**Current checkpoint: Phase 9+R COMPLETE on branch `feature/saatwik-2`.**

Primary artifacts:
- `models/lgbm_pairwise_v3.txt` & `models/lgbm_pairwise_v3.pkl` — retrained model booster (1,378 trees, internal val logloss = 0.015367)
- `outputs/val_candidate_pairs_v4.tsv` — validated Union 4 candidates (1,492,238 pairs, 71.96% recall)
- `outputs/val_pair_features_v3.parquet` — 49 active pairwise features (64.30 MB)
- `outputs/train_pair_features_v3.parquet` — regenerated training features (1,524,144 pairs)
- `outputs/phase9_threshold_tuning_report.json` — validation performance at global T* = 0.64 (**Macro F0.5 = 0.8325**, Precision = 0.9106, Recall = 0.6949)
- `outputs/phase8_feature_importance.json` — feature gain ranking (rank_addr_sim_in_s1 #3)
- `outputs/phase9_error_report.json` & `outputs/phase9_error_samples.json`
- `reports_instructions/CHANGELOG.md` — full changelog and reproduction logs

The immediate next task is Phase 10: build and execute the production test inference script to generate `candidate_pairs.tsv` and `matching_results.tsv` using `blocking_v3`, `features_v3`, and `models/lgbm_pairwise_v3.txt` at global $T^* = 0.64$, and validate via `utils/validate_submission.py`.

