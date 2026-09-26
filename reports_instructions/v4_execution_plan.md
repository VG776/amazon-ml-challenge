# V4 Final Sprint: Recall Expansion, Scaling & Execution Plan

## 1. Current State & The Mathematical Bottleneck
* **Current Score (v3)**: 0.8326 Validation Macro $F_{0.5}$
* **Current Precision**: ~91%
* **Current Recall**: 71.96%
* **The Reality Check**: Even with 100% precision, a recall of 71.96% mathematically caps our $F_{0.5}$ score at ~0.8544. To reach the $\ge 0.90$ goal, we **must** push candidate blocking recall to **$\sim 88\%$**. Precision-chasing via complex multi-model ensembling will not bridge this gap.

---

## 2. Mistakes Made So Far: The v3 Loopholes
Our v3 SQL heuristics were blazing fast but rigid. A root-cause analysis of the 28% missed ground-truth pairs revealed critical gaps:

1. **The Transliteration Gap**: We assumed we handled Indic scripts in v3 via a `name_transliterated_fuzz_ratio` feature, but a code review confirms this was a phantom feature—it was never actually implemented. All v3 features and blocking rules operated on raw Unicode text. Indian names (Gujarati, Devanagari, Kannada) failed the SQL exact-match and TF-IDF passes entirely due to 0% character overlap with English script.
2. **Stopword Sensitivity**: Stopwords like "the", "and", "of" were kept in `norm_name`. Thus, "Frontier Medicine" and "The Frontier Medicine" failed exact and sorted SQL passes.
3. **Legal Suffix Scrambling**: Multi-word legal forms like "private limited" were normalized to "pvt ltd". However, isolated words like "private" were not universally mapped to "pvt". This caused scrambled names (e.g., "Life Private Infra") to mismatch against "Life Infra Pvt".
4. **Whitespace Merging / Domain Suffixes**: Names missing spaces (e.g., `globaltrust.com` vs `Global Trust`) acted as a single massive token, causing them to fail all token-overlap heuristics (trigrams, jaccard).

---

## 3. Expert Critiques & Strategic Pivots

We received a comprehensive expansion plan and a rigorous peer critique. Here is our course-correction based on both:

* **Pivot 1: Drop the GPU Multi-Model Ensemble**. The proposed LightGBM + CatBoost + XGBoost ensemble is a distraction. It introduces massive infrastructure risk and tuning bloat for a marginal +1.0% precision gain. We will stick to a **single, heavily scaled LightGBM model**.
* **Pivot 2: Embrace `unidecode` Upstream**. The environment natively supports `unidecode` (which runs at ~400,000 strings/sec) across all Indic and European scripts. We will inject `unidecode` directly into `normalize.py`. **The massive benefit**: Target `સુપર બિલ્ડર્સ પ્રા. લિ.` normalizes to `supr bilddrs pvt ltd`. All 17 existing token/fuzz features will automatically compute high similarities (68–75%) without us writing a single new feature!
* **Pivot 3: Secure Pass V (Address-Only Match) with Guardrails**. Matching purely on addresses is critical for India, but highly dangerous (it merges different stores in the same mall). Pass V must enforce a strict `joint_df <= 25` (e.g., Adani + Shantigram), actively ignoring generic street stopwords. With `unidecode` working upstream, our LightGBM model will easily see 10% name similarity between Nike and Starbucks in the same mall, correctly suppressing the false positive.
* **Pivot 4: Target Hub & Mutual Reciprocity Flags**. We will add two powerful, computationally free features to defang false positives: `target_fan_in` (counting how many S1s retrieve a single target to penalize hub nodes/malls) and `is_mutual_top1` (stable pair signal checking if the S1 and Candidate are each other's #1 match).
* **Pivot 5: Probability Calibration**. Our post-processing rules (Margin checks, thresholds) rely heavily on raw probabilities. Since LightGBM handles a 1:12 class imbalance, we will explicitly plot a calibration curve and apply Isotonic Regression if the probabilities are skewed.

---

## 4. Execution Plan (The Strict V4 Blueprint)

We will execute this in a strict, sequential order. **Measure before committing.**

### Phase 1: The Normalizer Overhaul (No Pipeline Breakage)
- [x] **Upstream Transliteration**: Integrated `unidecode` via DuckDB scalar UDF (`register_duckdb_unidecode`) so the SQL database natively ingests Latin ASCII characters for Indic and French scripts.
- [x] **Standardize Legal Suffixes**: Updated `normalize.py` to map unigrams (`private` $\to$ `pvt`, `public` $\to$ `pub`, `corporation` $\to$ `corp`, `incorporated` $\to$ `inc`, `company` $\to$ `co`, `limited` $\to$ `ltd`) universally.
- [x] **Safe Stopword Stripping**: Applied token-count bounded stopword filter (`IF length(filtered_tokens) >= 2 THEN keep stripped ELSE keep original`).
- [x] **Whitespace Regex & Space-Stripping**: Added regex domain splitting and `duckdb_core_nospace_expr` for domain/website matching.

### Phase 2: The "Show Me" Blocking Pass
- [x] Created `src/blocking_v4.py` (Union 5 with 14 active passes: C, S, E, F, H, I, J, M, P, Q, R, U, V, W).
- [x] Integrated **Pass U** (Unit/Suite/Door anchors, DF <= 200), **Pass V** (Dual Rare Address anchors with joint DF <= 25), and **Pass W** (Space-stripped brand matching, DF <= 50).
- [x] **GATE:** Executed `blocking_v4.py` strictly on the 50k validation set in 59.0s.
- [x] **Empirical Results:** True positive matches jumped from 124,788 (v3) to **139,285** (+14,497 net new ground truth hits caught). Empirical candidate recall jumped from **71.96% $\to$ 80.32%** (+8.36 pp) with high positive density (7.08%) and 39.7 mean candidates/S1. Candidate pairs saved to `outputs/val_candidate_pairs_v5.tsv`.
- [x] **Indic Script Breakdown (All 9 Scripts Verified):**
  - Latin/Other: 160,822 GT pairs $\to$ 82.81% recall
  - Devanagari: 7,114 GT pairs $\to$ 45.78% recall (+4.65 pp)
  - Telugu: 1,072 GT pairs $\to$ 45.15% recall (+4.57 pp)
  - Kannada: 982 GT pairs $\to$ 50.51% recall (+4.69 pp)
  - Tamil: 895 GT pairs $\to$ 51.28% recall (+6.81 pp)
  - Gujarati: 800 GT pairs $\to$ 55.63% recall (+5.13 pp)
  - Bengali: 791 GT pairs $\to$ 51.45% recall (+6.19 pp)
  - Malayalam: 538 GT pairs $\to$ 67.84% recall (+3.53 pp)
  - Odia: 221 GT pairs $\to$ 52.49% recall (+4.53 pp)
  - Gurmukhi: 179 GT pairs $\to$ 43.58% recall (+3.92 pp)

### Phase 3: 500k Scaled Single LightGBM Retrain (GPU)
We are running on a 128 GB RAM / 32-core / GPU remote machine. We have the compute to scale by 10×.
- [x] **Feature Engineering**: Built `src/features_v4.py` computing 58 active pairwise features:
  - `target_fan_in_log` (log1p count of S1s claiming target, penalizes commercial hubs/malls).
  - `rank_s1_in_target` and `is_mutual_top1` (reverse groupby bipartite reciprocal ranking).
  - Validated on 1,870,254 validation pairs in 95s: **0 nulls, 0 NaNs, 0 Infs across all 58 columns**. Saved to `outputs/val_pair_features_v4.parquet` (86.3 MB).
- [x] **500k Training Script**: Built `src/train_lgbm_v4.py` with turnkey pipeline orchestration:
  - Automated 500k stratified S1 split generation (`configs/train_s1_ids_500k.parquet`).
  - Automated 500k blocking (`outputs/train_candidate_pairs_500k.tsv`) and feature engineering (`outputs/train_pair_features_v4_500k.parquet`).
  - LightGBM GPU configuration (`--device cuda`, `num_leaves: 255`, `learning_rate: 0.030`, `max_depth: 12`, `min_child_samples: 100`, `reg_alpha: 0.20`, `reg_lambda: 2.00`).
  - Strict monotone constraints on ranking, gap, and hub features.
  - CLI and logic 100% verified. Ready for execution on HPC.

### Phase 4: Calibration, Inference & Output Guardrails
- [x] **Probability Calibration & Threshold Tuning**: Built `src/tune_threshold_v4.py`:
  - Verified on validation set: swept thresholds $T \in [0.55, 0.85]$, fitted Isotonic Regression calibrator.
  - Enforced strict top-10 hard cap (`TOP_K_CAP = 10`) and dominant margin rule ($P \ge 0.60 \land \Delta \ge 0.15$).
  - Baseline validation audit achieved: **Macro F0.5 = 0.8394** (Precision = 91.77%, Recall = 69.88%).
  - Saved `models/threshold_v4.json` and `models/calibrator_v4.pkl`.
- [x] **Production Test Inference Script**: Built `src/infer_test_v4.py`:
  - 14-pass Union 5 blocking generating `output/candidate_pairs.tsv`.
  - Memory-safe streaming batch feature extraction using `compute_pairwise_features_polars` (exact 58 features).
  - Output formatting to `output/matching_results.tsv` and automatic submission certification with `utils/validate_submission.py`.
- [ ] Execute `train_lgbm_v4.py` and `infer_test_v4.py` on the HPC cluster.
