# Project Changelog — Amazon ML Challenge 2026

Chronological record of meaningful project milestones, decisions, and state transitions.

---

### [2026-09-25] Milestone 0: Environment Setup & Dataset Audit
- Profiled all 26,436,001 records across train and test splits using DuckDB (`src/audit.py`).
- Identified 7,638,365 true match pairs in train ground truth (mean 3.46 matches/entity, 5.58% singletons).
- Identified open-set test domain shift: France (~15% of test data, 0 in train).
- Discovered 0 cross-country matches in training.
- Discovered ~3.3% missing addresses in S2 and S3 target records.

### [2026-09-25] Milestone 1: Baseline 0 — Basic Exact Match
- Implemented basic normalization (lowercase, punctuation-to-space, collapse whitespace) in `src/normalize.py`.
- Exact join on `country`, `norm_name`, and `norm_addr` in `src/matcher.py`.
- Evaluated on full training set (2,206,821 S1 vs 10,320,219 targets).
- Results: Macro F0.5 = 0.0830 | Micro Precision = 100.0% | Micro Recall = 1.309% (99,983 true matches, 0 false positives).
- Artifact: `outputs/baseline_exact_report.json`.

### [2026-09-25] Milestone 2: Baseline 1 — Normalized Exact Match
- Added NFKD diacritic/accent stripping, conservative legal suffix standardization (`pvt ltd`, `corp`, `inc`, `llc`), and street abbreviations (`rd`, `st`, `ave`, `ln`).
- Results: Macro F0.5 = 0.1135 (+36.7% gain) | Micro Precision = 100.0% | Micro Recall = 2.889% (220,648 true matches, 0 false positives).
- Recovered 120,665 true matches with zero false merges.
- Artifact: `outputs/baseline_normalized_report.json`.

### [2026-09-25] Milestone 3: Baseline 2 — Scalable Multi-Key Blocking
- Established fixed, stratified 50,000 S1 validation holdout (`configs/val_s1_ids.parquet`, seed=42, 173,414 true pairs).
- Evaluated individual passes: Pass A (Exact Name, 29.64% recall), Pass B (Exact Addr, 11.60% recall), Pass C (Name + Country), Pass D (Addr + Country).
- UNION (Pass C + D): Candidate recall jumped to 38.40% (66,597 hits), 642,503 candidate pairs (mean 12.85 cands/S1).
- Search space reduction: 99.99988% (reduced 516B brute-force pairs to 642k).
- Artifacts: `outputs/val_candidate_pairs.tsv`, `outputs/baseline_2_blocking_report.json`.

### [2026-09-25] Milestone 4: Baselines 2.1 & 2.2 — Advanced Multi-Pass Blocking
- **Baseline 2.1 (Sorted-Token Name — Pass E)**:
  - Alphabetically sorted normalized tokens (`src/normalize.py`).
  - Candidate Recall: 42.77% (+4.37% gain, 74,167 hits across 712,505 pairs).
- **Baseline 2.2 (Rare Token — Pass F, 3-Gram — Pass G, Metaphone — Pass H)**:
  - Pass F (Rare-token name, DF <= 100): 18.12% standalone recall, 426,886 pairs.
  - Pass G (3-Gram, DF <= 200): 1.18% standalone recall (+0.22% incremental).
  - Pass H (Metaphone, DF <= 200): 8.57% standalone recall (+1.43% incremental).
  - Primary Candidate Set selected: **Union 1 (Passes C + D + E + F)**.
  - Candidate Recall: **52.09%** (90,336 true hits, 1,119,587 pairs, mean 22.4 cands/S1).
- Artifacts: `outputs/baseline_2_2_blocking_report.json`, `outputs/baseline_2_2_collision_report.json`.

### [2026-09-26] Milestone 5: Phase 5 — Pairwise Feature Engineering
- Extracted 41 numeric features for all 1,119,587 candidate pairs in Union 1 (`src/features.py`).
- 17 Name features, 17 Address features, 7 Provenance/metadata features.
- Audit: 0 NaNs, 0 duplicate pairs, strict S1 validation isolation verified.
- Finding: Address similarity features have highest correlation ($r \approx 0.8359$ for `addr_char_3gram_jaccard`) to resolve name collisions.
- Aligned `val_candidate_pairs_v2_2.tsv` to export Union 1 (1.12M pairs), ensuring 1:1 match with feature parquet.
- Artifacts: `outputs/val_pair_features.parquet` (36.62 MB), `outputs/phase5_feature_report.json`, `outputs/phase5_feature_sample.csv`, `outputs/val_candidate_pairs_v2_2.tsv`.
- Pinned `lightgbm>=4.0.0` in `requirements.txt`.

### [2026-09-26] Milestone 6: Phase 6 — Pairwise LightGBM Training & Threshold Optimization
- Created `src/train_lgbm.py`: S1-isolated training split (49,999 entities, seed=123), Union 1 blocking, 41-feature extraction, LightGBM training.
- Training set: 1,156,771 candidate pairs, 89,484 positives (7.74%), 1:11.92 class ratio.
- Model: LightGBM, 698 trees (early stopping at 50 rounds), binary_logloss=0.014597.
- Created `src/tune_threshold.py`: threshold sweep T∈[0.30,0.90] step=0.02 on the 50k held-out val set.
- **Optimal threshold: T*=0.56  |  Macro F0.5=0.6961** (Macro P=0.8149, Macro R=0.5190).
- Micro Precision=0.9778, Micro Recall=0.4934. Singleton Accuracy=0.9574. Predicted matches=87,506.
- Country breakdown: US Macro F0.5=0.7436, India Macro F0.5=0.6250.
- Top feature by gain: `addr_token_set_ratio` (gain 3.6M, ~10× higher than next feature).
- Artifacts: `models/lgbm_pairwise.txt`, `outputs/train_pair_features.parquet`, `outputs/phase6_threshold_tuning_report.json`, `outputs/phase6_error_report.json`, `outputs/phase6_error_samples.json`, `outputs/phase6_feature_importance.json`.

### [Pending] Milestone 7: Phase 7 — Submission File Generation
- Generate `candidate_pairs.tsv` + `matching_results.tsv` for test data using model at T*=0.56.
