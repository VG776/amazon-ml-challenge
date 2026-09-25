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
- Phase 6 LightGBM training (Macro F0.5=0.6961 at T*=0.56)

Not yet completed:
- Final candidate post-filtering → `candidate_pairs.tsv`
- Final `matching_results.tsv` generation
- Submission validation
- Competition submission
- Final documentation package

The next task is Phase 7: generate the final submission files (`candidate_pairs.tsv` + `matching_results.tsv`) using the trained LightGBM model at T*=0.56.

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

## Immediate Next Task — Phase 7

Generate final submission files.

```text
Load full test S1 entities
    ↓
Run Union 1 blocking (C+D+E+F) on test data
    ↓
Extract 41 pairwise features
    ↓
Score with models/lgbm_pairwise.txt at T*=0.56
    ↓
Generate candidate_pairs.tsv (blocked candidates)
    ↓
Generate matching_results.tsv (predicted matches)
    ↓
Validate submission format
    ↓
Submit
```

Key constraints:
- `matching_results.tsv` must be a strict subset of `candidate_pairs.tsv`.
- One row per S1 entity; empty string for no matches.
- No cross-S1-duplicate target IDs within a row.
- France appears only in test — no ground truth. The classifier will extrapolate.
- Do not change T* without re-evaluating on the validation set.

---

# 15. Thresholding Requirements

After obtaining validation probabilities:

- Sweep a range of thresholds.
- For each threshold construct predicted match sets per S1.
- Calculate Macro F0.5 per S1.
- Track precision, recall, F0.5.
- Track singleton precision separately.
- Track number of predicted matches per S1.
- Track S1s with zero predictions.
- Track S1s with multiple predictions.
- Evaluate whether a single global threshold is adequate.

Remember:

Macro F0.5 is not simply micro F0.5 over all pairs.

Multiple matches per S1 are allowed.

Do not force one-to-one matching.

---

# 16. Final Submission Requirements

Final files must eventually include:

`matching_results.tsv`

and

`candidate_pairs.tsv`

Rules:
- exactly one row per S1 entity
- empty string for no candidates/matches
- only valid S2/S3 IDs
- no duplicate IDs within a row
- no duplicate S1 rows
- final predicted matches must be a subset of final candidates

The final candidate file must be the POST-FILTER candidate set actually supplied to the scorer, not an earlier oversized blocking union.

---

# 17. Current Project Structure

Expected structure:

```text
amazon-ml-challenge/
├── data/
│   ├── raw/
│   └── processed/
├── src/
│   ├── audit.py
│   ├── normalize.py
│   ├── blocking.py
│   ├── features.py
│   ├── matcher.py
│   └── evaluate.py
├── notebooks/
├── outputs/
├── configs/
└── requirements.txt
```

Important current files:

- `configs/val_s1_ids.parquet`
- `src/normalize.py`
- `src/blocking.py`
- `src/features.py`
- `src/matcher.py`
- `src/evaluate.py`
- `outputs/val_pair_features.parquet`
- `outputs/phase5_feature_report.json`
- `outputs/phase5_feature_sample.csv`
- `outputs/baseline_2_2_blocking_report.json`
- `outputs/baseline_2_2_collision_report.json`
- `outputs/val_candidate_pairs_v2_2.tsv`

---

# 18. What NOT To Do

Do not:
- redo completed audits without a specific reason
- regenerate the fixed validation split
- delete earlier baseline implementations
- blindly increase rare-token DF thresholds
- add more blocking techniques just to increase recall without measuring candidate cost
- train on validation S1 entities and report the result as generalization
- use random negatives from the entire target pool
- use external business/entity data
- geocode addresses
- call external APIs
- use hosted LLMs
- introduce embeddings before classical methods are measured
- optimize accuracy/F1 instead of Macro F0.5
- force one-to-one matching
- overwrite raw fields during normalization

---

# 19. Current Decision Log

1. Exact matching established the primary bottleneck as candidate recall.
2. Conservative normalization was retained because it improved recall without observed precision loss.
3. Country-aware blocking is configurable; training's zero cross-country matches are not treated as a universal hard rule.
4. Sorted-token blocking was retained because it added meaningful recall for a small candidate increase.
5. Rare-token blocking was retained because it produced the strongest incremental recall improvement.
6. Character 3-gram blocking is currently low-value as a standalone incremental pass.
7. Metaphone is retained as an optional supplementary pass, not the primary candidate generator.
8. Union 1 (C+D+E+F) is the primary candidate set for pairwise scoring.
9. Address similarity is currently the strongest discriminative feature family because name-based blocking creates many name-collision negatives.
10. Phase 5 passed structural and leakage checks and is ready for LightGBM.

---

# 20. Handoff Checkpoint

If continuing tomorrow, start here:

**Current checkpoint: Phase 6 COMPLETE.**

First inspect:
- `outputs/phase6_threshold_tuning_report.json` — full sweep results
- `outputs/phase6_error_report.json` — country/source breakdown at T*
- `outputs/phase6_error_samples.json` — top-10 FP / top-10 FN
- `outputs/phase6_feature_importance.json` — LightGBM feature gain ranking
- `models/lgbm_pairwise.txt` — portable model (load with `lgb.Booster(model_file=...)`)

The immediate task is Phase 7: generate `candidate_pairs.tsv` and `matching_results.tsv` for submission.

Do not retrain the model or change T* before generating the first submission.

Use `src/train_lgbm.py` for retraining if needed. Use `src/tune_threshold.py` to re-evaluate any threshold change.
