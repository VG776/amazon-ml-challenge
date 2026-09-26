# PR Changes — Copilot Review Fixes

**Generated**: September 26, 2026  
**Source**: GitHub Copilot code review (Lite effort)  
**Files affected**: 6 source files in `src/`

---

## Summary of Findings

| Severity | Count | Description |
|----------|-------|-------------|
| 🟡 Medium | 3 | Correctness bugs affecting metrics and recall |
| 🟢 Low | 3 | Stale documentation and overstated audit claims |

---

## Required Changes by File

---

### 1. `src/normalize.py` — Leading-Zero ZIP Anchor Bug (Medium)

**Problem**: Year filter `1900 <= int(n) <= 2026` incorrectly drops valid US ZIP codes with leading zeros (e.g., `02138` → `2138` filtered as "year").

**Locations**:
- Line 276: `extract_numeric_anchors()` Python function
- Line 321: `duckdb_numeric_anchor_expr()` DuckDB SQL expression

**Fix**:
```python
# Line 276 - Python: only filter 4-digit strings that are years
return [n for n in nums if not (len(n) == 4 and 1900 <= int(n) <= 2026)]

# Line 321 - DuckDB: check string length before casting
WHERE (LENGTH(m) != 4) OR (CAST(m AS INTEGER) < 1900 OR CAST(m AS INTEGER) > 2026)
```

**Impact**: Recovers valid US matches in Northeast (02138, 06511, 07001, etc.) currently lost in Pass I blocking.

---

### 2. `src/blocking_v2.py` — Leading-Zero ZIP + Stale Figures (Medium + Low)

**Problem A (Medium)**: Pass I anchor extraction (lines 266, 275, 281) uses same buggy year filter as `normalize.py`.

**Fix**: Apply same DuckDB fix as above to all three locations.

**Problem B (Low)**: Lines 17–21 contain hardcoded stale results:
```
- 1,171,906 candidate pairs
- 62.93% recall
```
Actual current metrics (from `outputs/blocking_v3_report.json` Union 2 baseline):
```
- 1,461,447 candidate pairs
- 69.70% recall
- Mean 29.9, P95 110, P99 221
```

**Fix**: Delete lines 17–21 or replace with:
```python
# Current metrics: see outputs/blocking_v3_report.json → union2_baseline
```

---

### 3. `src/features_v2.py` — NaN/Inf Validation + Docstring (Medium + Low)

**Problem A (Medium)**: No NaN/Inf validation after feature computation (after line ~398). Silent corruption risk.

**Fix**: Add before writing parquet:
```python
# After feature computation, before creating DataFrame
feature_matrix = np.column_stack([...all features...])
assert np.all(np.isfinite(feature_matrix)), "NaN/Inf detected in features"
# Or log and replace:
feature_matrix = np.nan_to_num(feature_matrix, nan=0.0, posinf=1.0, neginf=0.0)
```

**Problem B (Low)**: Docstring (lines 4–5) claims:
> Extracts 45 features... (Passes C, D, E, F, G, H, I, J)

**Reality**: 44 features, no Pass G.

**Fix**: Update docstring:
> Extracts 44 features (34 text/string similarity + 2 metadata + 8 provenance flags) for all candidate pairs produced by blocking_v2 (Passes C, D, E, F, H, I, J).

---

### 4. `src/tune_threshold.py` — S2/S3 Segment Metrics Bug (Medium)

**Problem**: Lines 209–226 build segment ground truth by intersecting with candidate IDs:
```python
cand_ids_by_s1 = cand_df.groupby("source1_entity_id")["target_entity_id"].apply(set).to_dict()
for s1_id, cids in cand_ids_by_s1.items():
    seg_gt[s1_id] = truth_dict.get(s1_id, set()) & cids   # ❌ Drops blocked-out true matches
    seg_pred[s1_id] = preds_dict.get(s1_id, set()) & cids
```

**Consequences**:
- S1 entities with **zero S2 candidates** omitted entirely from S2 segment
- True matches **not in candidate set** (blocked out) removed from ground truth
- Macro F₀.₅ for S2/S3 only scores entities that had candidates → inflated metrics

**Fix**: Evaluate ALL 50k validation S1s per segment using target prefix (`S2-` vs `S3-`):
```python
def _segment_gt_pred(cand_df, preds_dict, truth_dict, target_prefix: str):
    """target_prefix: 'S2-' or 'S3-'"""
    s1_ids = set(truth_dict.keys())
    seg_gt = {}
    seg_pred = {}
    for sid in s1_ids:
        # Ground truth: only targets matching prefix
        seg_gt[sid] = {tid for tid in truth_dict[sid] if tid.startswith(target_prefix)}
        # Predictions: only from this segment
        seg_pred[sid] = {tid for tid in preds_dict.get(sid, set()) if tid.startswith(target_prefix)}
    return seg_gt, seg_pred

# Usage:
s2_gt, s2_pred = _segment_gt_pred(s2_cands, preds_best, ground_truth, "S2-")
s3_gt, s3_pred = _segment_gt_pred(s3_cands, preds_best, ground_truth, "S3-")
```

---

### 5. `src/tune_threshold_v2.py` — Overstated Audit Docstring (Low)

**Problem**: Docstring (lines 4–6) promises:
> Conducts sub-segment audit (US vs India, singletons vs non-singletons, S2 vs S3).

**Actual `main()`**: Only computes US/India metrics (lines 156–165). No singleton audit, no S2/S3 audit.

**Fix Options**:

**Option A (Quick)**: Narrow docstring to match implementation:
> Conducts sub-segment audit (US vs India).

**Option B (Complete)**: Add missing audits — copy logic from `tune_threshold.py:188–226`:
```python
# Singleton audit
singleton_gt = {sid: truth for sid, truth in ground_truth.items() if len(truth) == 0}
# ... evaluate_macro_f05(singleton_gt, singleton_preds)

# S2/S3 audit (use fixed logic from tune_threshold.py fix above)
```

---

### 6. `src/train_lgbm_v2.py` — No Changes Needed

**Status**: `FEATURE_COLS` (lines 70–100) correctly lists 44 features matching the 7 provenance flags (C, D, E, F, H, I, J) + count + 2 metadata + 17 name + 17 address.

**Note**: This file is correct; the docstring mismatch is only in `features_v2.py`.

---

## Priority Order & Effort

| Priority | File | Issue | Effort | Impact |
|----------|------|-------|--------|--------|
| **1** | `normalize.py` | Leading-zero ZIP fix (2 locations) | 15 min | Recovers valid US matches |
| **2** | `blocking_v2.py` | Leading-zero ZIP fix (3 locations) + stale figures | 15 min | Recovers valid US matches + doc accuracy |
| **3** | `tune_threshold.py` | S2/S3 segment evaluation fix | 30 min | Corrects reported per-source metrics |
| **4** | `features_v2.py` | NaN/Inf validation + docstring fix | 20 min | Prevents silent corruption + doc accuracy |
| **5** | `tune_threshold_v2.py` | Docstring fix (Option A) or add audits (Option B) | 10–45 min | Doc accuracy / audit completeness |

---

## Validation After Fixes

Run these to verify:

```bash
# 1. Re-run blocking v2 to confirm ZIP anchors work
python3 src/blocking_v2.py
# Check Pass I candidate count increases (especially US)

# 2. Re-run features v2 to confirm no NaN/Inf
python3 src/features_v2.py
# Should complete without assertion error

# 3. Re-run threshold tuning v1 to verify S2/S3 metrics
python3 src/tune_threshold.py
# Check phase6_error_report.json has S2/S3 metrics with all S1s

# 4. Quick sanity: check US ZIP codes with leading zeros now generate anchors
python3 -c "
from src.normalize import extract_numeric_anchors
test = '123 main st cambridge ma 02138'
print(extract_numeric_anchors(test))  # Should include '02138'
"
```

---

## Related Files (Context)

- `outputs/blocking_v3_report.json` — Current Union 2 baseline metrics (source of truth)
- `outputs/phase8_threshold_tuning_report.json` — v3 threshold tuning with S2/S3 audits (implemented correctly)
- `src/evaluate.py` — `evaluate_macro_f05` implementation (used by all tuning scripts)

---

## Notes

- The v3 pipeline (`blocking_v3.py`, `features_v3.py`, `train_lgbm_v3.py`, `tune_threshold_v3.py`) already has correct S2/S3 audit logic (see `tune_threshold_v3.py` — it evaluates per-country, not per-source). Apply the same pattern to v1/v2 scripts.
- The ZIP anchor fix is the highest-impact change — it directly affects recall on US entities.
- No changes needed to `train_lgbm.py`, `train_lgbm_v2.py`, `blocking.py`, `evaluate.py`.

---

*End of PR changes. Apply in priority order above.*