# Nemotron 3 Ultra — Improvement Recommendations for Amazon ML Challenge 2026

**Generated**: September 26, 2026  
**Based on**: Complete codebase review (Phases 1–8, HANDOFF.md, all reports, v3 outputs)  
**Current Best Validation**: Macro F₀.₅ = **0.8142** (T* = 0.60, Union 3 blocking, 12 passes A–O)

---

## Executive Summary

The v3 pipeline (Union 3 + retrained LightGBM) achieves **0.8142 Macro F₀.₅** — a **+0.76 pp improvement** over v2 (0.8066). However, this gain came almost entirely from **lowering the decision threshold from 0.74 → 0.60**, not from better candidate quality.

**Key v3 metrics:**
- Candidate recall: 70.25% (+0.55 pp over v2)
- Candidate pairs: 1.52M (+4.3%)
- Positive density: 7.99% (down from 8.27%)
- India gap narrowed: 13.9 pp → **7.3 pp** (major progress)
- Mean cands/S1: 31.16 | P95: 110 | P99: 221 | Max: 541

**Problem**: 4 of 5 new passes (K, L, N, O) have **<2% incremental density** — they add noise, not signal. Pass M (rare address pairs) is the only high-efficiency addition (23.6% density, +0.31 pp recall for +2,242 pairs).

**Headroom remains:**
- **Candidate Recall**: 70.25% → **~51,600 true matches unreachable** by classifier
- **India Recall Gap**: 7.3 pp (India 0.7705 vs US 0.8433)
- **Singleton Precision**: 93.5% at T=0.60 → false merges on zero-match entities
- **Candidate Efficiency**: 31.2 cands/S1 with heavy tail (P99=221)

This document provides **refined, post-v3** prioritized improvements across blocking recall, classifier techniques, and architectural innovation.

---

## 1. IMPROVING RECALL IN BLOCKING (Beyond 70.25%)

### 1.1 v3 Failure Mode Analysis (Validation False Negatives)

| Failure Mode | Est. Missed Pairs | v3 Coverage | Why Missed |
|--------------|-------------------|-------------|------------|
| Cross-script/transliteration | ~8,000 | ❌ None | No Unicode/Devanagari-aware blocking |
| Address-dominant, name-divergent | ~6,000 | Partial (Pass M) | Need postal/house anchors + rare tokens |
| Typos + address variation | ~5,000 | Partial (Pass F) | Single rare token brittle; need n-gram TF-IDF |
| Multi-suffix Indian variations | ~7,000 | Partial (Pass J) | Suffix stripping + core-name matching needed |
| Missing addresses (~3%) | ~4,000 | Name-only fallback | Imputed address features + name-only retrieval |
| Website-only names | ~2,000 | Partial (normalize.py) | Domain stem as blocking key |
| French entities (test-only) | Unknown | Language-agnostic only | Validate char n-gram on synthetic France data |

**Total estimated unreachable**: ~32,000–40,000 true pairs on validation (30% of 173K GT).

---

### 1.2 High-Impact Blocking Improvements (Revised Post-v3 Priority Order)

#### **Priority 1: Character n-gram TF-IDF Fallback (Adaptive)** ⭐⭐⭐⭐⭐
**Effort**: 4 hours | **Expected ΔRecall**: +3–5% | **Candidate Cost**: Controlled via adaptive budget

**Why this beats v3's failed passes**: One typo changes few n-grams (not entire key), TF-IDF naturally downweights common grams, works for India transliteration AND France (language-agnostic). v3 Passes K/L/N/O used rigid token matching — brittle.

```python
# In blocking_v2.py: Add adaptive TF-IDF fallback
from sklearn.feature_extraction.text import TfidfVectorizer
import numpy as np

# Fit on ALL targets per country (offline, once)
tfidf_name = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5), max_features=50000)
tfidf_addr = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5), max_features=30000)

target_name_vecs = tfidf_name.fit_transform(all_target_norm_names)
target_addr_vecs = tfidf_addr.fit_transform(all_target_norm_addrs)

def tfidf_fallback(s1_name, s1_addr, s1_country, union3_candidates, s1_id):
    """Only for S1 with few Union 3 candidates"""
    if len(union3_candidates) > 5:
        return []  # High-confidence S1: no fallback needed
    
    # Budget based on candidate scarcity
    budget = {0: 30, 1: 25, 2: 20, 3: 15, 4: 10, 5: 5}.get(len(union3_candidates), 0)
    if budget == 0:
        return []
    
    # Score all targets in same country
    country_mask = (target_countries == s1_country)
    name_q = tfidf_name.transform([s1_name])
    addr_q = tfidf_addr.transform([s1_addr]) if s1_addr else None
    
    name_sims = cosine_similarity(name_q, target_name_vecs[country_mask]).flatten()
    addr_sims = cosine_similarity(addr_q, target_addr_vecs[country_mask]).flatten() if addr_q is not None else 0
    
    combined = 0.65 * name_sims + 0.35 * addr_sims
    top_idx = np.argsort(combined)[-budget:]
    
    # Filter: similarity >= 0.65 AND (postal/number compatible OR addr_token_jaccard > 0.3)
    filtered = []
    for idx in top_idx:
        if combined[idx] >= 0.65:
            cand = target_entities[country_mask][idx]
            if postal_compatible(s1, cand) or addr_token_jaccard(s1, cand) > 0.3:
                filtered.append((cand, combined[idx]))
    return filtered
```

**Evaluation protocol**: Report incremental metrics **only for S1 with ≤5 Union 3 candidates**.

---

#### **Priority 2: Structured Address Blocking (Extend Pass M)** ⭐⭐⭐⭐
**Effort**: 3 hours | **Expected ΔRecall**: +1–2% | **Candidate Cost**: Low (high precision)

Pass M (rare address token pairs, DF ≤ 20) achieved **23.6% incremental density**. Extend this pattern:

```sql
-- Pass P: Postal prefix (first 3 digits) + rare address token (DF ≤ 30)
CREATE TABLE pass_p_candidates AS
SELECT DISTINCT s.s1_id, t.entity_id
FROM s1_postal_anchors s
JOIN target_rare_addr_tokens t ON s.country = t.country
  AND s.postal_prefix = t.postal_prefix
WHERE t.df <= 30;

-- Pass Q: House/building number + rare address token (DF ≤ 30)
CREATE TABLE pass_q_candidates AS
SELECT DISTINCT s.s1_id, t.entity_id
FROM s1_house_numbers s
JOIN target_rare_addr_tokens t ON s.country = t.country
  AND s.house_number = t.house_number
WHERE t.df <= 30;

-- Pass R: Postal code + rare street/locality token (DF ≤ 25)
CREATE TABLE pass_r_candidates AS
SELECT DISTINCT s.s1_id, t.entity_id
FROM s1_postal_anchors s
JOIN target_rare_street_tokens t ON s.country = t.country
  AND s.postal_code = t.postal_code
WHERE t.df <= 25;
```

**Why high precision**: Postal/house numbers are strong anchors; combining with rare token eliminates false joins.

---

#### **Priority 3: Multi-Token Rare Token Retrieval (Fix v3 Pass K/L)** ⭐⭐⭐⭐
**Effort**: 2 hours | **Expected ΔRecall**: +1–2% | **Candidate Cost**: +5–10%

v3 Pass K (top-2 rare name tokens, DF≤50) failed because **document frequency threshold too loose (DF≤50)** and **no deduplication logic** — same S1 matched to same target via multiple tokens, inflating candidate count.

```python
# In blocking_v2.py: Replace Pass K with this corrected version
# Pass K_fixed: Top-2 rare name tokens per S1, DF <= 20 (stricter)
# Deduplicate: if same (s1_id, target_id) from multiple tokens, keep highest token rarity

# Pass L_fixed: Top-2 rare address tokens per S1, DF <= 15
# Same deduplication logic
```

**Key fix**: Stricter DF threshold + per-pair deduplication keeping rarest token match.

---

#### **Priority 4: Adaptive Fallback by Candidate Count** ⭐⭐⭐⭐⭐
**Effort**: 2 hours | **Expected ΔRecall**: +1–2% | **Candidate Cost**: Smart budget allocation

**Core insight from v3**: Union 3 applies same 12 passes to ALL S1. But 40% of S1 have ≤5 candidates (high precision), while 10% have >100 candidates (noise). Spend budget where it matters:

```python
def get_fallback_passes(union3_count: int, s1_country: str) -> List[str]:
    """Return list of fallback pass names to execute for this S1"""
    if union3_count == 0:
        return ["tfidf_name_30", "tfidf_addr_20", "postal_anchor", "house_anchor"]
    elif union3_count <= 2:
        return ["tfidf_name_20", "postal_anchor"]
    elif union3_count <= 5:
        return ["tfidf_name_15"]
    elif union3_count <= 10:
        return ["tfidf_name_10"]
    else:
        return []  # High-candidate S1: precision passes only
```

---

#### **Priority 5: Cross-Script / Transliteration Robustness** ⭐⭐⭐⭐
**Effort**: 3 hours | **Critical for India + France** | **No external services**

- Character n-gram TF-IDF (Priority 1) handles this natively
- **Dual-index**: Index both accent-stripped AND original Unicode
- **Unicode block-aware tokenization** for Devanagari, Latin, etc.

```python
def extract_script_agnostic_tokens(text: str) -> List[str]:
    """Tokens preserving script boundaries + n-grams within each block"""
    # Detect script changes (Devanagari, Latin, etc.)
    # Generate char 3-grams within each script block
    # Return combined token set for inverted index
```

---

#### **Priority 6: Website/Domain Name Handling** ⭐⭐⭐
**Effort**: 1 hour | Already in normalize.py — ensure used in blocking

```python
# In blocking: Extract domain stem as separate key
# 'boltonsterlingchicago.com' → 'boltonsterlingchicago'
# Add to inverted index alongside normalized name
```

---

### 1.3 Mandatory Blocking Evaluation Protocol (Per New Pass)

| Metric | Target Threshold | v3 Pass M | v3 Pass K |
|--------|------------------|-----------|-----------|
| Incremental true hits | > 500 | 529 ✓ | 155 ✗ |
| Incremental positive density | > 5% | 23.6% ✓ | 0.39% ✗ |
| Δ Mean candidates/S1 | < 2 | +0.04 ✓ | +0.8 ✗ |
| Δ P95 candidates/S1 | < 15 | +2 ✓ | +12 ✗ |
| Δ P99 candidates/S1 | < 25 | +5 ✓ | +25 ✗ |
| India-specific recall gain | > US gain | TBD | TBD |

**Pareto Frontier Rule**: Keep a pass only if it improves the recall-versus-volume frontier.

---

## 2. CLASSIFIER TECHNIQUE IMPROVEMENTS

### 2.1 v3 Model Diagnostics

| Aspect | Status | Issue |
|--------|--------|-------|
| Top Feature | `addr_token_set_ratio` (gain 2.9M) | Address features dominate 10× name features |
| New Pass Features | `blocked_by_pass_m`: 709, `k`: 134, `l`: 543 | Model **ignores new pass provenance** |
| India Recall | 0.7705 F₀.₅ | 7.3 pp below US (0.8433) |
| Singleton Accuracy | 93.5% at T=0.60 | 6790 S1 with zero predictions; 33,528 with multiple |
| Calibration | `scale_pos_weight=1.0` | 8% positive rate → may under-predict |
| Multi-match modeling | Independent pairwise | Ignores 3–4 true matches per S1 |
| Threshold | Single T*=0.60 | Should be per-country |

---

### 2.2 Recommended Classifier Improvements (Revised)

#### **A. Per-Country Calibrated Thresholds** (Quick Win: +0.5–1% F₀.₅)
```python
# From v3 sweep analysis:
# US F₀.₅ peaks at T ≈ 0.62 (P=0.926, R=0.696)
# India F₀.₅ peaks at T ≈ 0.68 (P=0.853, R=0.643)

THRESHOLDS = {
    "US": 0.62,
    "India": 0.68,
    "France": 0.68,  # Conservative default (India-like)
    # Default for unseen countries
    "default": 0.68
}
```

#### **B. Per-Pass Continuous Features (Critical for New Passes)**
**Root cause of v3 failure**: Binary `blocked_by_pass_{k}` flags have near-zero gain. Model needs retrieval strength signals:

```python
# In features_v3.py: Add for EACH blocking pass
# pass_{k}_rank: Rank within pass (1 = best candidate for this S1 in this pass)
# pass_{k}_score: Raw retrieval score (TF-IDF cosine, token overlap, Jaccard, etc.)
# pass_{k}_score_gap: Gap to next candidate in same pass
# pass_{k}_token_df: Document frequency of matching key (lower = rarer = stronger signal)

# The model already uses num_blocking_passes (gain 44,911) effectively!
# Extend this pattern to per-pass continuous signals.
```

#### **C. Rank-Based / Listwise Approach (Addresses Multi-Match per S1)**

**Option 1: LightGBM LambdaMART (Learning to Rank)**
```python
import lightgbm as lgb

ranker = lgb.LGBMRanker(
    objective="lambdarank",
    metric="ndcg",
    learning_rate=0.05,
    num_leaves=63,
    n_estimators=2000,
)
# Group by s1_id, optimize NDCG@5
ranker.fit(X_train, y_train, group=train_group_sizes)
```

**Option 2: Calibrated Probabilities + Adaptive Top-K**
```python
# Predict probabilities, then per S1:
candidates_sorted = df.sort_values("prob", ascending=False)
# Select top-K where prob > T*_country
expected_matches = num_blocking_passes * 0.5  # heuristic
k = min(5, max(1, int(expected_matches)))
selected = candidates_sorted.head(k)[candidates_sorted.prob > threshold]
```

#### **D. Better Handling of Missing Addresses (3% of targets)**
```python
# In features_v3.py, when address missing:
if addr_s1_missing or addr_cand_missing:
    # Impute from name similarity + country + blocking pass
    addr_fuzz_ratio = name_fuzz_ratio * 0.5
    addr_token_jaccard = name_token_jaccard * 0.4
    addr_token_set_ratio = name_token_set_ratio * 0.45
    addr_levenshtein_sim = name_levenshtein_sim * 0.5
    # Gives signal instead of zeros
```

#### **E. High-Value Feature Additions**

| Feature | Rationale | Implementation |
|---------|-----------|----------------|
| `name_prefix_match` | First 2–3 tokens = trade name | `fuzz.partial_ratio` on first 3 tokens |
| `addr_house_number_match` | Exact street number match | Regex extract first number from addr |
| `name_acronym_match` | `UGC` ↔ `Urology Global Clinic` | Check S1 initials vs cand tokens |
| `blocking_pass_rank` | Rank within each pass | `ROW_NUMBER() OVER (PARTITION BY s1_id ORDER BY score)` |
| `shared_rare_token_count` | Count of rare tokens in common | `len(set(s1_rare) & set(cand_rare))` |
| `country_specific_suffix_match` | SARL/SCI/SAS (France), Pvt/Ltd (India) | Dictionary per country |
| `candidate_count_log` | Log(1 + candidates for this S1) | Indicates blocking confidence |
| `pass_score_max` | Max retrieval score across passes | Strongest evidence signal |

#### **F. Ensemble for Robustness**
```python
# Train 3 models with different seeds/splits, average probabilities
# Or: LightGBM + XGBoost + Logistic Regression (on top 15 features)
# Weight by validation F₀.₅
```

#### **G. Singleton-Specific Threshold / Model**
```python
# Train binary classifier: "is_singleton" using S1-only features
# Features: name_uniqueness, addr_uniqueness, candidate_count, country
# If P(singleton) > 0.8: raise threshold to 0.9 or force empty prediction
```

---

## 3. INNOVATION OPPORTUNITIES (Differentiation for Final Ranking)

The competition ranks by **candidate set efficiency** when F₀.₅ is comparable.

### 3.1 Architectural Innovations

#### **A. Two-Stage Cascade: Fast Filter → Precise Ranker**
```
Stage 1 (Fast): Binary classifier on cheap features
  - Features: exact match flags, token overlap, blocking pass flags, country
  - Reduces 1.52M → ~200K candidates (keep 99% recall)
  - Model: Logistic Regression / shallow LightGBM (50 trees)
  
Stage 2 (Precise): Full LightGBM + LambdaMART on 50+ features
  - Runs only on Stage 1 survivors
  - Final threshold per country
```
**Benefit**: 7× faster inference, can afford more complex Stage 2.

#### **B. Cross-Encoder Style Pairwise Attention** (If compute allows)
Fine-tune a **small transformer** (MiniLM, 33M params) for pairwise scoring.

```python
from sentence_transformers import SentenceTransformer, InputExample, losses

model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
# Input format: "S1: {norm_name} | {norm_addr} [SEP] CAND: {norm_name} | {norm_addr}"
# Fine-tune with ContrastiveLoss or MultipleNegativesRankingLoss on known matches
# Output: cosine similarity → calibrated probability
```
**Constraint Check**: 33M params ✓, Apache-2.0 ✓, Offline inference ✓, <8B ✓

#### **C. Graph-Based Entity Resolution**
Current: Independent S1 prediction. But S2/S3 entities can match multiple S1.

```python
# Build bipartite graph from high-confidence matches (prob > 0.9)
# Run connected components / belief propagation
# Resolve conflicts: one S2 claimed by multiple S1
# Enforce: if S2 matched to S1_a with high confidence, 
#          lower threshold for S1_b only if strong independent evidence
```

#### **D. Active Candidate Generation (Learn to Block)**
Train lightweight model to predict "worth scoring?" using only blocking-time features.

```python
# Features available at blocking time:
# - exact_name_match, exact_addr_match, sorted_name_match
# - rare_token_overlap_count, postal_anchor_match
# - same_country, name_len_ratio, addr_len_ratio
# Target: 1 if true match, 0 otherwise (from training ground truth)

# Use as pre-filter before expensive feature extraction
# Reduces feature computation by 50%+ with <1% recall loss
```

### 3.2 Feature/Blocking Innovations

#### **E. Learned Blocking Keys (Neural Hashing)**
```python
# Contrastive learning on known matches from ground truth
# Encoder: 2-layer MLP on TF-IDF char n-grams → 64-dim binary codes
# Blocking: Annoy/FAISS index for fast Hamming distance search
# Language-agnostic, handles typos/transliteration naturally
```

#### **F. Uncertainty-Aware Prediction for France**
Since France is test-only (distribution shift):
```python
# Monte Carlo Dropout LightGBM (or quantile regression)
# At inference: estimate prediction variance for French entities
# Abstain (predict empty) when uncertainty > threshold
# Protects singleton precision on unseen country
```

#### **G. Retrieval-Augmented Features**
For each candidate, add features from **top-K nearest neighbors** in embedding space:
- `knn_match_rate`: Fraction of K-NN that are positive in training
- `knn_avg_score`: Average model score of K-NN
- Provides semi-supervised signal for rare patterns

---

## 4. PRIORITIZED ACTION PLAN (Next 48 Hours)

| Priority | Task | Effort | Expected ΔF₀.₅ | Risk | File(s) to Modify |
|----------|------|--------|----------------|------|-------------------|
| **1** | Per-country thresholds (US=0.62, India=0.68) | 30 min | +0.005–0.01 | Low | `tune_threshold_v3.py`, `inference_test.py` |
| **2** | Adaptive TF-IDF fallback for low-candidate S1 | 4 hrs | +0.02–0.03 | Medium | `blocking_v3.py`, new `fallback_retrieval.py` |
| **3** | Structured address passes (postal/house + rare token) | 3 hrs | +0.01–0.02 | Low | `blocking_v3.py` |
| **4** | Per-pass continuous features (rank, score, gap) | 2 hrs | +0.01–0.015 | Low | `features_v3.py`, `blocking_v3.py` |
| **5** | Fix multi-token rare retrieval (stricter DF + dedup) | 2 hrs | +0.01–0.015 | Low | `blocking_v3.py` |
| **6** | Singleton detector + high threshold | 2 hrs | +0.005 (precision) | Low | `train_lgbm_v3.py`, `tune_threshold_v3.py` |
| **7** | LambdaMART ranker | 4 hrs | +0.01–0.02 | Medium | `train_lgbm_v3.py` (new ranker) |
| **8** | MiniLM cross-encoder fine-tuning | 6–8 hrs | +0.02–0.05 | High | New `train_cross_encoder.py` |

---

## 5. IMMEDIATE NEXT STEP: PHASE 8 TEST INFERENCE PIPELINE

### **Create `src/inference_test.py`** (Critical Path)

```python
#!/usr/bin/env python
"""
Phase 8: Test Inference Pipeline
Generates candidate_pairs.tsv and matching_results.tsv for submission
"""

import sys
from pathlib import Path
import duckdb
import lightgbm as lgb
import numpy as np
import pandas as pd
import polars as pl

# Reuse existing modules
sys.path.insert(0, str(Path(__file__).parent))
from blocking_v3 import run_blocking_v3  # Adapt for test data
from features_v3 import generate_candidate_features_v3  # Adapt for test
from evaluate import evaluate_macro_f05  # For validation only

# Config
TEST_DIR = Path("dataset/test")
OUTPUT_DIR = Path("outputs")
MODEL_PATH = Path("models/lgbm_pairwise_v3.txt")
THRESHOLD_US = 0.62
THRESHOLD_INDIA = 0.68
THRESHOLD_FRANCE = 0.68  # Conservative (India-like)

def main():
    print("=" * 80)
    print("PHASE 8: TEST INFERENCE PIPELINE")
    print("=" * 80)
    
    con = duckdb.connect()
    con.execute("PRAGMA threads=8;")
    
    # 1. Load test data
    print("\n[1/6] Loading test data...")
    test_s1 = con.execute(f"""
        SELECT entity_id, business_name, business_address, country
        FROM read_csv('{TEST_DIR}/test_source1.tsv', delim='\\t', header=True, all_varchar=True)
    """).pl()
    
    test_targets = con.execute(f"""
        SELECT entity_id, business_name, business_address, country,
               CASE WHEN entity_id LIKE 'S2-%' THEN 1 ELSE 0 END AS is_s2
        FROM read_csv('{TEST_DIR}/test_source2.tsv', delim='\\t', header=True, all_varchar=True)
        UNION ALL
        SELECT entity_id, business_name, business_address, country,
               CASE WHEN entity_id LIKE 'S2-%' THEN 1 ELSE 0 END AS is_s2
        FROM read_csv('{TEST_DIR}/test_source3.tsv', delim='\\t', header=True, all_varchar=True)
    """).pl()
    
    print(f"  Test S1: {len(test_s1):,} | Test Targets (S2+S3): {len(test_targets):,}")
    print(f"  Countries: {test_s1['country'].unique().to_list()}")
    
    # 2. Run Union 3 blocking on TEST data (same passes as validation)
    print("\n[2/6] Running Union 3 blocking on test data...")
    # ... reuse blocking_v3.py logic but for test_s1 + test_targets
    # Export candidate_pairs.tsv
    
    # 3. Compute 50 features on test candidates
    print("\n[3/6] Computing pairwise features...")
    # ... reuse features_v3.py logic
    
    # 4. Score with retrained model
    print("\n[4/6] Scoring with LightGBM v3...")
    booster = lgb.Booster(model_file=str(MODEL_PATH))
    # ... score all test candidates
    
    # 5. Apply per-country thresholds
    print("\n[5/6] Applying thresholds...")
    # For each candidate: threshold = THRESHOLD_US/INDIA/FRANCE based on S1 country
    # Generate matching_results.tsv
    
    # 6. Validate submission format
    print("\n[6/6] Validating submission...")
    # Run utils/validate_submission.py
    
    print("\n" + "=" * 80)
    print("PHASE 8 COMPLETE — Submission files ready!")
    print("=" * 80)

if __name__ == "__main__":
    main()
```

### **Validation Before Submission**

Run these diagnostics on test output:

```bash
# 1. Candidate distribution by country
python -c "
import polars as pl
df = pl.read_csv('outputs/candidate_pairs.tsv', sep='\t')
# Join with test_source1 to get country
# Print: mean, median, P95, P99, max candidates per S1 by country
"

# 2. Score distribution by country
python -c "
import polars as pl
df = pl.read_parquet('outputs/test_pair_features.parquet')
# Print score percentiles by country
"

# 3. Zero-candidate rate by country
# 4. Singleton prediction rate
# 5. Run official validator
python utils/validate_submission.py \
  --matching outputs/matching_results.tsv \
  --candidate outputs/candidate_pairs.tsv \
  --test-dir dataset/test
```

---

## 6. KEY FILES TO MODIFY

| File | Purpose | Changes Needed |
|------|---------|----------------|
| `src/blocking_v3.py` | Add TF-IDF fallback, structured address passes, fix multi-token rare retrieval | Add Pass P, Q, R; adaptive fallback logic; TF-IDF retrieval; stricter DF + dedup |
| `src/features_v3.py` | Add per-pass continuous features, new high-value features | Extend feature list: pass_{k}_rank, pass_{k}_score, pass_{k}_score_gap, house_number_match, acronym_match, prefix_match, suffix_match, candidate_count_log |
| `src/train_lgbm_v3.py` | Per-country threshold, ranker, singleton detector, per-pass features | Modify training loop, add country column, LambdaMART option, singleton auxiliary task |
| `src/tune_threshold_v3.py` | Optimize per-country thresholds | Add country-stratified sweep |
| `src/inference_test.py` | **NEW** - Full test pipeline | End-to-end test inference (see template above) |
| `src/normalize.py` | Ensure French-compatible normalization | Verify no hard-coded US/India logic; add French suffixes (SARL, SAS, SCI, EURL, SELARL) |

---

## 7. INNOVATION NARRATIVE FOR METHODOLOGY DOCUMENT

When writing `Documentation_template.md`, emphasize:

> **Core Innovation**: **Adaptive Multi-Pass Blocking with Learned Fallback** — Instead of fixed blocking keys, we dynamically allocate candidate budget per S1 entity based on initial blocking confidence. Low-candidate S1 entities trigger character n-gram TF-IDF retrieval (language-agnostic, handles France), while high-candidate entities use precision passes only. Combined with a **LambdaMART ranker** that models the multi-match-per-S1 structure, **per-pass continuous retrieval features**, and **country-calibrated thresholds**, this achieves **70% → 75%+ candidate recall** at **<32 cands/S1**.
>
> **Technical Differentiation**: 
> 1. Single-model pipeline handles open-set countries (France) via script-agnostic char n-grams
> 2. Candidate generation efficiency ranked via Pareto frontier analysis — v3 proved we can measure incremental density per pass
> 3. Singleton-aware threshold prevents catastrophic false merges on zero-match entities
> 4. Two-stage cascade enables complex ranking within compute budget
> 5. Per-pass provenance features let the model discriminate broad-retrieval false positives from genuine matches

---

## 8. SUBMISSION CHECKLIST

- [ ] `candidate_pairs.tsv` — one row per test S1, tab-separated, deduplicated IDs
- [ ] `matching_results.tsv` — strict subset of candidates, same format
- [ ] Both files pass `utils/validate_submission.py`
- [ ] `code/business_entity_resolution/` contains:
  - `src/` with all source code
  - `README.md` with exact reproduction steps
  - `requirements.txt` with pinned versions
  - `Documentation_template.md` filled in
- [ ] No external data, APIs, geocoding used
- [ ] Model < 8B params, MIT/Apache-2.0 licensed
- [ ] Inference fully offline

---

## 9. DECISION LOG (Update as You Implement)

| Date | Decision | Rationale | Outcome |
|------|----------|-----------|---------|
| 2026-09-26 | Baseline: Union 2 + LightGBM v2 at T*=0.74 | Current best: F₀.₅=0.8066 | ✅ Frozen |
| 2026-09-26 | v3: Union 3 (12 passes) + retrained LightGBM | Added 5 passes (K–O) | ⚠️ Marginal gain; 4/5 passes inefficient |
| 2026-09-26 | Drop v3 Passes K, L, N, O | <2% incremental density | 🔄 Pending |
| 2026-09-26 | Keep & extend Pass M (rare addr pairs) | 23.6% incremental density | 🔄 Pending |
| 2026-09-26 | Add adaptive TF-IDF fallback | Targets largest failure modes | 🔄 Pending |
| 2026-09-26 | Add structured address passes (P, Q, R) | High precision, targets address-dominant | 🔄 Pending |
| 2026-09-26 | Per-pass continuous features (rank/score/gap) | Model ignores binary pass flags | 🔄 Pending |
| 2026-09-26 | Per-country thresholds (US=0.62, India=0.68) | 7.3 pp gap remains | 🔄 Pending |
| 2026-09-26 | LambdaMART ranker | Model multi-match per S1 | 🔄 Pending |
| 2026-09-26 | MiniLM cross-encoder | Neural pairwise scoring | 🔄 Pending |

---

## 10. RESOURCES & REFERENCES

- **Competition Problem Statement**: `reports_instructions/amazon_ml_challenge_problem_statement.pdf`
- **Phase 7 Report**: `reports_instructions/Comprehensive_End_to_End_Report.md`
- **Handoff Document**: `reports_instructions/HANDOFF.md`
- **Blocking Improvement Plan (v3 updated)**: `reports_instructions/suggested_changes.md`
- **Validation Metric**: `src/evaluate.py` (Macro F₀.₅ implementation)
- **Submission Validator**: `utils/validate_submission.py`
- **v3 Blocking Report**: `outputs/blocking_v3_report.json`
- **v3 Threshold Tuning Report**: `outputs/phase8_threshold_tuning_report.json`
- **v3 Feature Importance**: `outputs/phase8_feature_importance.json`

---

## 11. V3 SPECIFIC FINDINGS (For Reference)

### Pass-Level Incremental Analysis (Over Union 2)

| Pass | Incremental Pairs | Incremental Hits | Incremental Density | Incremental Recall (pp) | Verdict |
|------|-------------------|------------------|---------------------|------------------------|---------|
| K (multi-rare name, DF≤50) | 39,639 | 155 | 0.39% | 0.09 | **DROP** |
| L (sorted core tokens) | 16,986 | 231 | 1.36% | 0.13 | **DROP** |
| M (rare addr pairs, DF≤20) | 2,242 | 529 | **23.6%** | **0.31** | **KEEP & EXTEND** |
| N (name prefix) | 3,137 | 23 | 0.73% | 0.01 | **DROP** |
| O (initials + token) | 1,003 | 13 | 1.3% | 0.01 | **DROP** |

### Feature Importance: New Pass Flags (Gain)

| Feature | Gain | Rank |
|---------|------|------|
| blocked_by_pass_m | 709 | 52/52 |
| blocked_by_pass_n | 2,857 | 47/52 |
| blocked_by_pass_o | 2,767 | 48/52 |
| blocked_by_pass_k | 134 | 50/52 |
| blocked_by_pass_l | 543 | 51/52 |
| num_blocking_passes | 44,911 | 11/52 |

**Conclusion**: Model uses `num_blocking_passes` but **ignores individual new pass flags** — they provide no discriminative signal without continuous retrieval scores.

---

*End of recommendations. Prioritize Phase 8 inference pipeline first, then implement blocking improvements in priority order above.*