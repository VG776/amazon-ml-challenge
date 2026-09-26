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

---

## 4. Execution Plan (The Strict V4 Blueprint)

We will execute this in a strict, sequential order. **Measure before committing.**

### Phase 1: The Normalizer Overhaul (No Pipeline Breakage)
- [ ] **Upstream Transliteration**: Integrate `unidecode` into the preprocessing flow so the SQL database natively ingests Latin characters for Indic and French scripts.
- [ ] **Standardize Legal Suffixes**: Update `normalize.py` to map unigrams (`private` $\to$ `pvt`, `public` $\to$ `pub`) universally.
- [ ] **Safe Stopword Stripping**: Apply a token-count bounded stopword filter (e.g., `IF length(filtered_tokens) >= 2 THEN keep stripped ELSE keep original`).
- [ ] **Whitespace Regex**: Add basic regex splitting for `.com` and concatenated tokens.

### Phase 2: The "Show Me" Blocking Pass
- [ ] Create `blocking_v4.py`.
- [ ] Integrate **Pass U** (Unit anchors) and **Pass V** (Dual Rare Address anchors with strict joint DF guards).
- [ ] **GATE:** Run `blocking_v4.py` strictly on the 50k validation set. 
- [ ] **Measure:** Halt and verify that recall has empirically jumped from $72\%$ to $\sim 88\%$. Do not proceed to feature extraction until this is verified.

### Phase 3: 500k Scaled Single LightGBM Retrain (GPU)
We are running on a 128 GB RAM / 32-core / GPU remote machine. We have the compute to scale by 10×.
- [ ] **Sample 500k Split**: Sample 500,000 $S_1$ training entities isolated from the 50k validation set (`configs/train_s1_ids_500k.parquet`).
- [ ] **Massive Training Feature Generation**: Use DuckDB (`PRAGMA threads=32;`) to extract 17.5M candidate pairs with 54 features into `outputs/train_pair_features_v4_500k.parquet` (~4.2 GB in memory).
- [ ] **LightGBM GPU Scaled Retrain**:
  - `device: "cuda"`
  - `num_leaves: 255` (Deeper capacity to memorize rare regional tokens across 17.5M rows)
  - `learning_rate: 0.030`, `max_depth: 12`
  - `min_child_samples: 100`, `reg_alpha: 0.20`, `reg_lambda: 2.00`
  - Enforce monotonic constraints on within-entity ranking features.
  - Serialize to `models/lgbm_pairwise_v4.pkl` and `models/lgbm_pairwise_v4.txt`.

### Phase 4: Production Test Inference & Output Guardrails
- [ ] Trigger `infer_test.py` on the 1.73M Test $S_1$ dataset immediately upon validation success.
- [ ] **Top-10 Hard Cap**: Implement a strict `TOP_K_CAP = 10` limit per $S_1$ entity to prevent precision collapse on generic branch locations (e.g., the 157-match French anomaly).
- [ ] **Dominant Margin**: Enforce the $T^* \approx 0.64$ threshold rules.
- [ ] Submit `matching_results.tsv` before the deadline.
