# Blocking Recall Improvement Plan — Updated with v3 Analysis

## Goal

Increase candidate recall above the current **70.25%** (v3 Union 3) without materially inflating the candidate set. Evaluate each addition by pairwise and macro candidate recall, incremental positive density, and mean/P95/P99 candidates per Source 1 entity.

## V3 Performance Summary (Union 3: 12 passes A–O)

| Metric | Union 2 (v2) | Union 3 (v3) | Delta |
|--------|-------------|-------------|-------|
| Candidate pairs | 1,461,446 | 1,524,451 | +63,005 (+4.3%) |
| True hits | 120,871 | 121,821 | +950 (+0.79%) |
| Candidate recall | 69.70% | 70.25% | **+0.55 pp** |
| Positive density | 8.27% | 7.99% | -0.28 pp |
| Mean cands/S1 | 29.9 | 31.16 | +1.26 |
| P95 cands/S1 | ~110* | 110 | — |
| P99 cands/S1 | ~220* | 221 | — |
| Max cands/S1 | ~540* | 541 | — |

*Union 2 tail stats from HANDOFF.md baseline.

**Threshold & Classifier (v3):**
- Optimal threshold dropped from **0.74 → 0.60**
- Macro F₀.₅: **0.8142** (vs 0.8066 v2 = **+0.76 pp**)
- US F₀.₅: 0.8433 | India F₀.₅: 0.7705
- India gap narrowed: **7.3 pp** (was 13.9 pp in v2)

## Why v3 Performance Barely Improved

### 1. **Low Incremental Density of New Passes**
Only **Pass M** (rare address token pairs, DF ≤ 20) shows strong incremental efficiency:
- Pass M: +2,242 pairs, +529 hits, **23.6% density**, +0.31 pp recall ✓
- Pass L: +16,986 pairs, +231 hits, **1.36% density**, +0.13 pp recall ✗
- Pass K: +39,639 pairs, +155 hits, **0.39% density**, +0.09 pp recall ✗
- Pass N: +3,137 pairs, +23 hits, **0.73% density**, +0.01 pp recall ✗
- Pass O: +1,003 pairs, +13 hits, **1.3% density**, +0.01 pp recall ✗

**Passes K, L, N, O add noise without proportional signal** — they expand the candidate set 4.3% but recover <1% more true matches.

### 2. **New Pass Features Not Leveraged by Model**
Feature importance (gain) for new blocking flags:
- `blocked_by_pass_m`: 709 | `blocked_by_pass_n`: 2,857 | `blocked_by_pass_o`: 2,767
- `blocked_by_pass_k`: 134 | `blocked_by_pass_l`: 543

Compare to top features: `addr_token_set_ratio` (2.9M), `name_partial_ratio` (340K). The model **ignores pass provenance** for the new passes — it cannot distinguish high-quality vs. low-quality new candidates.

### 3. **Threshold Drop Compensates for Weak Blocking**
The F₀.₅ gain (+0.76 pp) came almost entirely from **lowering the decision threshold from 0.74 to 0.60**, not from better candidate quality. This increases recall at the cost of precision (macro precision dropped from ~0.90 to ~0.896). The model is being asked to discriminate in a noisier candidate pool.

### 4. **India Gap Narrowed But Still Large**
India F₀.₅ improved from ~0.74 to 0.7705, but **7.3 pp gap remains**. The new passes (K=multi-token name, L=sorted core tokens, M=rare addr pairs) help India somewhat, but cross-script/transliteration and multi-suffix Indian variations remain uncovered.

### 5. **Candidate Explosion Risk**
P99=221 and Max=541 candidates/S1 means **heavy tail entities** will dominate compute at inference. With 50K test S1 records, a few hundred S1 with >200 candidates each adds significant scoring overhead.

---

## Revised Recommended Changes (Post-v3)

### 1. Drop or Redesign Low-Efficiency Passes (K, L, N, O)

**Action**: Remove Pass K (multi-token rare name, DF≤50) and Pass L (sorted core tokens) — they contribute 56K pairs for only 386 hits (0.69% density). 

**Alternative**: Replace with **character n-gram TF-IDF fallback** (Priority 3 in nemotron_suggestions.md) — targets the same failure modes (typos, transliteration, token reorder) with controllable candidate budget.

### 2. Keep and Extend Pass M (Structured Address Pairs)

Pass M is the only v3 pass with **strong incremental density (23.6%)**. Expand this pattern:
- Add `postal_prefix + rare_address_token` (DF ≤ 30)
- Add `house_number + rare_address_token` (DF ≤ 30)
- Add `postal_code + rare_street_token` (DF ≤ 25)

These target address-dominant/name-divergent failures with high precision.

### 3. Add Adaptive Fallback by Candidate Count (Critical)

Current v3 uses **fixed Union 3** for all S1. Implement adaptive budget:

```python
def get_fallback_passes(union3_candidate_count: int) -> List[str]:
    if union3_candidate_count == 0:
        return ["tfidf_name_20", "tfidf_addr_20", "postal_anchor", "house_anchor"]
    elif union3_candidate_count <= 2:
        return ["tfidf_name_15", "postal_anchor"]
    elif union3_candidate_count <= 5:
        return ["tfidf_name_10"]
    else:
        return []  # No fallback for high-candidate S1
```

This spends candidate budget where blocking fails most (low-candidate S1), preserving efficiency.

### 4. Fix Classifier to Use Pass Provenance

**Root cause**: New pass flags have near-zero gain because the model sees them as sparse binary indicators without retrieval strength context.

**Add per-pass continuous features**:
- `pass_{k}_rank`: Rank within pass (1 = best match in that pass)
- `pass_{k}_score`: Raw retrieval score (TF-IDF cosine, token overlap, etc.)
- `pass_{k}_score_gap`: Gap to next candidate in same pass
- `num_blocking_passes`: Already exists (gain 44,911) — model uses this!

The model already uses `num_blocking_passes` effectively. Extend this pattern to per-pass scores.

### 5. Per-Country Thresholds (Quick Win)

v3 already shows different optimal thresholds by country. Formalize:
- US: T* ≈ 0.62 (from sweep, US Macro F₀.₅ peaks here)
- India: T* ≈ 0.68 (more conservative, higher precision needed)
- France: T* ≈ 0.68 (use India threshold as conservative default)

### 6. Target Remaining Failure Modes

| Failure Mode | v3 Coverage | Still Misses | Solution |
|--------------|-------------|--------------|----------|
| Cross-script/transliteration | ❌ | ~8,000 | Char n-gram TF-IDF + Unicode block tokens |
| Address-dominant, name-divergent | Pass M helps | ~4,000 | Postal/house anchors + rare addr tokens |
| Typos + address variation | Partial (Pass F) | ~3,000 | Char n-gram TF-IDF (name + addr) |
| Multi-suffix Indian | Partial (Pass J) | ~5,000 | Suffix dictionary + core-name blocking |
| Missing addresses (~3%) | Name-only fallback | ~4,000 | Imputed address features + name-only TF-IDF |
| France (test-only) | Language-agnostic only | Unknown | Validate TF-IDF on France-like synthetic data |

---

## Candidate Budget & Pass-Selection Rules (Revised)

**Pareto Frontier Rule (Strict)**: A pass stays only if it improves the recall-vs-volume frontier **incrementally over the current best union**.

| Pass | Incremental Density | Verdict |
|------|---------------------|---------|
| A (exact name) | ~100% | Keep (foundation) |
| B (exact addr) | ~100% | Keep |
| C (sorted name tokens) | ~15% | Keep |
| D (sorted addr tokens) | ~12% | Keep |
| E (rare name token 1) | ~8% | Keep |
| F (rare name token 2) | ~5% | Keep |
| G (postal anchor) | ~6% | Keep |
| H (rare addr token 1) | ~7% | Keep |
| I (rare addr token 2) | ~5% | Keep |
| J (core name sorted) | ~4% | Keep |
| **K (multi-rare name)** | **0.39%** | **DROP** |
| **L (sorted core tokens)** | **1.36%** | **DROP** |
| **M (rare addr pairs)** | **23.6%** | **KEEP & EXTEND** |
| **N (name prefix)** | **0.73%** | **DROP** |
| **O (initials + token)** | **1.3%** | **DROP** |

**Target for next iteration**: 72%+ candidate recall at ≤32 mean cands/S1, P99 ≤ 180.

---

## Required Diagnostics Before Next Iteration

Classify missed true pairs by:
- [ ] Country (US vs India vs synthetic France)
- [ ] Source partition (S2 vs S3)
- [ ] Missing-address status
- [ ] Name/address length buckets
- [ ] Match cardinality per S1
- [ ] Singleton vs non-singleton S1
- [ ] Candidate-count bucket before fallback
- [ ] Failure pattern: typo, token reorder, suffix variation, numeric mismatch, transliteration

Run this analysis on **validation false negatives** before designing Pass P+.

---

## Validation & Release Safeguards

- Assess rapid experiments on frozen validation split
- Tune decision thresholds on out-of-fold predictions (not single holdout)
- Generate test candidates only at inference; never use test labels
- Ensure `candidate_pairs.tsv`: one row per test S1, deduplicated comma-separated IDs
- Ensure `matching_results.tsv` ⊆ `candidate_pairs.tsv`
- Run official validator: `python utils/validate_submission.py ...`

---

## Evaluation Protocol for Each New Pass

| Metric | Minimum Threshold |
|--------|-------------------|
| Incremental true hits | > 500 |
| Incremental positive density | > 5% |
| Δ Mean candidates/S1 | < 2 |
| Δ P95 candidates/S1 | < 15 |
| Δ P99 candidates/S1 | < 25 |
| India-specific recall gain | > US gain (close 7.3 pp gap) |
| France stress test | No candidate explosion |

Only retain passes on the Pareto frontier.

---

## Recommended Experiment Order (Next)

1. **Character n-gram TF-IDF fallback** (name + address, top-20, cos ≥ 0.65) — targets largest failure modes
2. **Adaptive fallback budget** by candidate count — smart allocation
3. **Structured address passes**: postal_prefix+rare_token, house_number+rare_token — high precision
4. **Per-pass continuous features** (rank, score, gap) — unlock model discrimination
5. **Per-country calibrated thresholds** — quick F₀.₅ win
6. **LambdaMART ranker** — model multi-match per S1 structure
7. **MiniLM cross-encoder** — neural pairwise scoring for final boost

---

## Constraints Checklist

- [ ] Use only supplied training/test data; no web lookup, APIs, geocoding, external business data
- [ ] Keep inference offline
- [ ] Treat country as open-set string label; no hard-coded US/India logic
- [ ] Preserve France compatibility via general normalization & retrieval
- [ ] One row per test S1 in `candidate_pairs.tsv`
- [ ] Final matches ⊆ candidates
- [ ] Do not force one-to-one matching
- [ ] Control broad fallback to protect singleton precision