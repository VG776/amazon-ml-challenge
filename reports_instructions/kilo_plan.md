# Kilo Plan — End-to-End Analysis & Improvement Roadmap

**Project:** Amazon ML Challenge 2026 — Business Entity Resolution
**Date:** 2026-09-26
**Analysis scope:** Full codebase review (all `src/`, `outputs/`, `configs/`, `models/`, `reports_instructions/`, problem statement)
**Current best validation:** Macro F₀.₅ = **0.8142** (Union 3 blocking, T* = 0.60, LightGBM v3)

---

## 1. Current Pipeline Architecture (as-built)

```
Raw data (26.4M records)
  ↓
src/normalize.py — deterministic normalization (accent strip, suffix standardization, street abbrev)
  ↓
src/blocking.py → blocking_v2.py → blocking_v3.py — multi-pass blocking in DuckDB
  ↓
src/features.py → features_v2.py → features_v3.py — 50 pairwise similarity features
  ↓
src/train_lgbm.py → train_lgbm_v2.py → train_lgbm_v3.py — LightGBM binary classifier
  ↓
src/tune_threshold_v* — grid sweep T∈[0.30, 0.90] to maximize macro F₀.₅
  ↓
outputs/ — candidate_pairs.tsv + matching_results.tsv (NOT YET GENERATED for test)
```

### Measured progression on the fixed 50k validation split (173,414 true pairs)

| Milestone | Blocking | Candidate Recall | Macro F₀.₅ | Macro P | Macro R | T* |
|---|---|---|---|---|---|---|
| Baseline 0 | Exact name+addr+country | — | 0.0830 | 1.00 | 0.013 | — |
| Baseline 1 | Normalized exact | — | 0.1135 | 1.00 | 0.029 | — |
| Baseline 2.2 | Union 1 (C+D+E+F) | 52.09% | — | — | — | — |
| Phase 6 | LightGBM + Union 1 | 52.09% | 0.6961 | 0.815 | 0.519 | 0.56 |
| Phase 7 | LightGBM v2 + Union 2 (+H+I+J) | 69.70% | 0.8066 | 0.894 | 0.658 | 0.74 |
| Phase 8 / v3 (current best) | LightGBM v3 + Union 3 (+K+L+M+N+O) | 70.25% | 0.8142 | 0.896 | 0.675 | 0.60 |

**Country breakdown at current best:** US Macro F₀.₅ = 0.8433 | India Macro F₀.₅ = 0.7705 (7.3pp gap).

---

## 2. Root-Cause Analysis: Why Gains Are Stalling

### 2.1 The v3 gain is threshold-driven, not quality-driven
The jump from 0.8066 → 0.8142 came almost entirely from **lowering T* from 0.74 → 0.60**, not from better candidate quality. From `outputs/phase8_threshold_tuning_report.json`: F₀.₅ peaks at 0.60, but precision is essentially flat (0.8964 at T=0.60 vs 0.8936 at T=0.74). The model compensates for noisier candidate pools (introduced by low-density passes K, L, N, O) by accepting more borderline positives. This is fragile and will not generalize to the unseen France distribution.

### 2.2 Candidate recall ceiling — the fundamental bottleneck
**70.25% candidate recall means ~51,600 true matches on validation are entirely unreachable** by the classifier. No model tuning can recover pairs never generated as candidates. The v3 passes collectively recovered only +950 new true pairs (incremental density 1.51%).

### 2.3 New blocking passes are net-negative (passes K, L, N, O)
From `outputs/blocking_v3_report.json`, incremental analysis over Union 2:

| Pass | Δ Pairs | Δ Hits | Incremental Density | Verdict |
|---|---|---|---|---|
| K (2nd rare name) | +39,639 | +155 | **0.39%** | DROP |
| L (2nd rare addr) | +16,986 | +231 | **1.36%** | DROP |
| M (rare addr pairs) | +2,242 | +529 | **23.6%** | KEEP & EXTEND |
| N (adaptive fallback) | +3,137 | +23 | **0.73%** | DROP |
| O (postal+rare addr) | +1,003 | +13 | **1.3%** | DROP |

Passes K, L, N, O add 60,765 pairs (4.3% volume) for only 422 true hits (0.19pp recall). They expand the candidate pool while contributing negligible signal.

### 2.4 Model ignores new pass provenance flags
From `outputs/phase8_feature_importance.json`:
- `blocked_by_pass_m`: gain = **709** (ranked 52/50)
- `blocked_by_pass_k`: gain = **134** (worst)
- `blocked_by_pass_l`: gain = **543**
- `blocked_by_pass_n`: gain = **2,857**
- `blocked_by_pass_o`: gain = **2,767**

Compare to `num_blocking_passes`: gain = **44,911** (rank 11). The model uses the *count* of passes but ignores *which* passes fired. Binary flags carry no retrieval-strength signal, so the model cannot distinguish a high-quality Pass-M match from a low-quality Pass-K match.

### 2.5 Feature imbalance: address dominates, name underutilized
Top 5 features by gain: `addr_token_set_ratio` (2.90M), `addr_token_jaccard` (1.80M), `name_partial_ratio` (340K), `name_char_3gram_jaccard` (173K), `addr_cand_len` (160K). Address features account for ~70% of total gain. Several features have **zero gain** (`same_country`, `name_s1_is_missing`, `name_cand_is_missing`, `addr_s1_is_missing`) — wasted computation.

### 2.6 India gap: cross-script and multi-suffix weaknesses
India lags US by 7.3pp. Blocking passes rely on token-level matching in Latin script, but ~7,000 Indian entities span Devanagari ↔ Latin transliteration mismatches that token-level passes cannot catch. The `name_char_3gram_jaccard` feature helps (gain 173K) but the blocking stage itself never generates candidates for these pairs.

### 2.7 Heavy tail in candidate generation
Mean 31.2 cands/S1 is acceptable, but **P99 = 221 and Max = 541** mean a handful of entities generate enormous candidate lists. This creates inference bottlenecks and injects noise (low-similarity candidates that drag down per-entity precision).

### 2.8 No test inference pipeline exists
Despite `HANDOFF.md` stating Phase 7 is complete and Phase 8 (test inference) is next, there is **no `src/inference_test.py`**. The `candidate_pairs.tsv` and `matching_results.tsv` required for submission have not been generated. This is the critical path blocker.

---

## 3. Improvement Recommendations

### Blocking / Candidate Generation (primary lever for recall)

#### A. Drop passes K, L, N, O — keep only Pareto-efficient passes
Remove the four <2%-density passes. This reduces candidate volume by ~4% while removing the noise that forced threshold lowering. The pipeline becomes Union 2 + Pass M only.

#### B. Add character n-gram TF-IDF fallback (adaptive, low-candidate S1 only) — HIGHEST IMPACT
The largest failure modes (typos, transliteration, cross-script, token reorder) are all n-gram resilient. Implement a **script-agnostic** TF-IDF on `char_wb` n-grams (3–5) fitted on the full target pool per country, invoked only for S1 entities with ≤5 candidates after Union 2 + Pass M. Budget: top-25 per low-candidate S1. Directly addresses the ~32K–40K unreachable validation pairs.

#### C. Extend Pass M pattern with structured address composites
Pass M (rare address token pairs, 23.6% density) is the only efficient v3 pass. Add:
- **Postal-prefix + rare address token** (first 3 digits of ZIP/PIN + DF≤30 token)
- **House number + rare address token** (street number anchor + rare token)
- **Postal code + rare street/locality token** (DF≤25)

These target address-dominant/name-divergent failures with high precision.

#### D. Fix multi-token rare retrieval with stricter DF + dedup (if re-adding K/L pattern)
Tighten DF threshold from ≤50 to ≤20, and deduplicate so the same (s1, candidate) pair from multiple overlapping tokens keeps only the rarest match. Eliminates the volume inflation that killed K's density.

#### E. Cross-script / transliteration robustness
- Build **dual indexes**: one on accent-stripped Latin, one preserving original Unicode.
- Add Unicode-block-aware tokenization (Devanagari tokens generate Devanagari 3-grams; Latin generates Latin 3-grams). Purely algorithmic (no external transliteration service), compliant with fair-play rules.

### Classifier / Features (secondary lever for precision)

#### F. Add per-pass continuous features (rank, score, gap, token-df)
Replace binary `blocked_by_pass_{k}` flags with:
- `pass_{k}_rank`: rank of candidate within that pass for the S1
- `pass_{k}_score`: raw retrieval score (TF-IDF cosine, token overlap)
- `pass_{k}_score_gap`: gap to next candidate in same pass
- `pass_{k}_token_df`: document frequency of matching key

The model already uses `num_blocking_passes` effectively (gain 44,911). Continuous per-pass signals unlock the discrimination the binary flags lack.

#### G. Switch to LambdaMART (learning-to-rank)
Train `LGBMRanker(objective="lambdarank", metric="ndcg")` grouped by S1 entity, optimizing NDCG@5. This models the **multi-match-per-S1** structure directly rather than independent binary classification.

#### H. Impute missing-address features from name similarity
When `addr_cand_is_missing = 1` (~3% of targets), address features are zero (no signal). Impute: `addr_fuzz_ratio = name_fuzz_ratio * 0.5`, `addr_token_jaccard = name_token_jaccard * 0.4`, etc. Gives the model a fallback signal.

#### I. Add high-value features from error analysis
| Feature | Rationale |
|---|---|
| `name_prefix_match` (first 2–3 tokens) | Trade-name matching; catches abbreviation variants |
| `addr_house_number_match` | Exact street number is a strong location anchor |
| `name_acronym_match` | UGC ↔ "Urology Global Clinic" — initials vs expanded form |
| `shared_rare_token_count` | Count of rare tokens in common (stronger than single-token) |
| `candidate_count_log` | log(1 + candidates for S1) — blocking confidence proxy |
| `pass_score_max` | Max retrieval score across all passes — strongest evidence signal |

### Threshold Calibration

#### J. Per-country thresholds (quick win, +0.5–1pp expected)
From the threshold sweep data:
- US F₀.₅ peaks around T≈0.62 (P=0.926, R=0.696)
- India F₀.₅ peaks around T≈0.68 (P=0.853, R=0.643)

Set **US: T*=0.62, India: T*=0.68, France: T*=0.68** (conservative default). Narrows both the India gap and the over-conservatism at a single global threshold.

#### K. Singleton-aware threshold
Train a lightweight auxiliary detector using S1-only features (`name_uniqueness`, `candidate_count`, `country`). When P(singleton) > 0.8, raise threshold to 0.85+ or force empty prediction. Current singleton accuracy is 93.5% — the 6.5% false merges cost ~135 validation entities a full 1.0→0.0 swing under macro-averaging.

### Architecture / Process

#### L. Two-stage cascade: fast filter → precise ranker
- **Stage 1**: Shallow LightGBM (50 trees) on cheap features (exact flags, token overlap, blocking passes, country) — reduces 1.5M → ~200K candidates (keep 99% recall).
- **Stage 2**: Full LambdaMART + per-pass continuous features on survivors only.
- **Benefit**: 7× faster inference; enables more complex Stage 2 features without cost.

#### M. Build the test inference pipeline (`src/inference_test.py`) — CRITICAL PATH
No code exists to generate `candidate_pairs.tsv` and `matching_results.tsv` from test data. Must:
1. Run Union 2 + Pass M blocking on test S1 × (test S2 + test S3)
2. Compute 50 features on test candidate pairs
3. Score with `models/lgbm_pairwise_v3.txt`
4. Apply per-country thresholds
5. Export both TSVs and validate with `utils/validate_submission.py`

#### N. Out-of-fold threshold calibration
Currently the threshold is tuned on a single 50k validation split. Use S1-level cross-validation (multiple splits or bootstrap) to get confidence intervals on T*. Prevents overfitting the threshold to one lucky split — critical given the 5 submissions/day limit.

---

## 4. Prioritized Action Plan (Next 48h)

| Priority | Task | Expected ΔF₀.₅ | Effort | Risk |
|---|---|---|---|---|
| **1** | Build `src/inference_test.py` — test blocking → features → scoring → export | Required for any submission | 3h | Low |
| **2** | Per-country thresholds (US=0.62, India=0.68, France=0.68) | +0.005–0.010 | 30m | Low |
| **3** | Drop passes K, L, N, O; keep M; rebuild as "Union 2.5" | +0.003 (less noise) | 3h | Low |
| **4** | Character n-gram TF-IDF adaptive fallback (low-candidate S1 only) | +0.02–0.03 | 4h | Medium |
| **5** | Structured address passes (postal+rare token, house+rare token) | +0.01–0.02 | 3h | Low |
| **6** | Per-pass continuous features (rank, score, gap, token-df) | +0.01–0.015 | 2h | Low |
| **7** | LambdaMART ranker (group by S1, optimize NDCG@5) | +0.01–0.02 | 4h | Medium |
| **8** | Singleton detector + high threshold | +0.005 (precision) | 2h | Low |
| **9** | Impute missing-address features from name similarity | +0.003–0.005 | 1h | Low |
| **10** | Two-stage cascade (fast filter → precise ranker) | speed +0.005 indirect | 4h | Medium |

---

## 5. Key Metric Targets

| Metric | Current (v3) | Target (next iteration) |
|---|---|---|
| Macro F₀.₅ (validation) | 0.8142 | **0.835+** |
| Candidate recall | 70.25% | **73%+** |
| India F₀.₅ gap (vs US) | 7.3pp | **≤3pp** |
| Singleton accuracy | 93.5% | **≥96%** |
| Mean candidates/S1 | 31.2 | **≤30** (after dropping K,L,N,O) |
| P99 candidates/S1 | 221 | **≤150** (adaptive budget) |

---

## 6. Critical Risks & Constraints Checklist

- **France (test-only, ~15% of test):** Must use language-agnostic features only. TF-IDF char n-grams and script-agnostic token handling are France-safe. Must be stress-tested.
- **8B parameter limit:** LightGBM model is ~9MB; MiniLM cross-encoder (33M params) is within limits but NOT needed yet — classical improvements above should yield stronger gains.
- **5 submissions/day:** Use local validation F₀.₅ as the gate before any leaderboard upload.
- **Submission format:** Both files must have exactly one row per test S1 entity; `matching_results.tsv` must be a strict subset of `candidate_pairs.tsv`. Run `utils/validate_submission.py` before any upload.
- **No external data/APIs:** All proposed improvements (TF-IDF, char n-grams, Unicode block detection) use only the supplied data. TF-IDF vocabulary is built from the supplied S2/S3 test records — which the Q&A explicitly permits as unsupervised corpus statistics.
- **Model license:** LightGBM is Apache-2.0. Any neural model must be MIT/Apache-2.0 and ≤8B params.

---

## 7. Artifact Registry (current state)

### Core scripts (`src/`)
- `audit.py` — full dataset audit (26.4M records, DuckDB)
- `normalize.py` — deterministic normalization (accent, suffix, street abbrev)
- `blocking.py` / `blocking_v2.py` / `blocking_v3.py` — multi-pass blocking
- `features.py` / `features_v2.py` / `features_v3.py` — 50 pairwise features
- `train_lgbm.py` / `train_lgbm_v2.py` / `train_lgbm_v3.py` — LightGBM training
- `tune_threshold.py` / `tune_threshold_v2.py` / `tune_threshold_v3.py` — threshold sweep
- `evaluate.py` — official macro F₀.₅ calculation engine
- `matcher.py` — baseline exact matching (Baselines 0 & 1)
- **`inference_test.py` — MISSING (must be created)**

### Models (`models/`)
- `lgbm_pairwise.txt` / `.pkl` — Phase 6 (F₀.₅ = 0.6961)
- `lgbm_pairwise_v2.txt` / `.pkl` — Phase 7 (F₀.₅ = 0.8066)
- `lgbm_pairwise_v3.txt` / `.pkl` — Phase 8 (F₀.₅ = 0.8142) — **current best**

### Outputs (`outputs/`)
- `val_candidate_pairs_v3.tsv` — Union 2 candidates for validation (1,461,447 pairs)
- `val_candidate_pairs_v4.tsv` — Union 3 candidates for validation (1,524,451 pairs)
- `val_pair_features_v3.parquet` — Validation features
- `train_pair_features_v3.parquet` — Training features
- `phase8_threshold_tuning_report.json` — Threshold sweep (T*=0.60, F₀.₅=0.8142)
- `phase8_feature_importance.json` — Feature gain ranking
- `phase8_feature_report.json` — Feature engineering report
- `phase8_feature_sample.csv` — Sample feature rows
- `blocking_v3_report.json` — Blocking pass analysis
- `phase6_error_report.json` / `phase6_error_samples.json` — Error analysis (Phase 6)
- `phase7_feature_importance.json` — Phase 7 feature importance
- **`matching_results.tsv` — MISSING (must be generated)**
- **`candidate_pairs.tsv` — MISSING (must be generated)**

### Configs (`configs/`)
- `val_s1_ids.parquet` — 50,000 fixed validation S1 IDs (seed=42, stratified)
- `train_s1_ids.parquet` — 49,999 disjoint training S1 IDs (seed=123)

### Documentation (`reports_instructions/`)
- `HANDOFF.md` — full project handoff
- `Comprehensive_End_to_End_Report.md` — Phase 7 technical report
- `Phase1_Baselines_and_Strategy_Report.md` — Baseline analysis
- `suggested_changes.md` — blocking recall improvement plan (post-v3)
- `nemotron_suggestions.md` — AI-generated improvement recommendations
- `documentation_rules.md` — documentation standards
- `Project Context (2).md` — project context and Q&A clarifications

---

## 8. Immediate Next Step

The single most critical gap is that **`src/inference_test.py` does not exist**. The entire v3 pipeline (trained model, threshold, features, blocking) is dead weight until a test inference script generates the two required TSV files and they pass `utils/validate_submission.py`. Build this first, then layer on the blocking/classifier improvements in priority order above.
