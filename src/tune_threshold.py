"""
Phase 6: Macro F0.5 Threshold Tuning and Error Analysis.

Steps:
  1. Load val_pair_features.parquet (1,119,587 candidate pairs over 50k S1 entities).
  2. Score all pairs with the trained LightGBM model.
  3. Sweep thresholds T in [0.30, 0.90] step 0.02 to find T* maximising Macro F0.5.
  4. Conduct sub-segment audit (singletons, US vs India, S2 vs S3).
  5. Export top-10 false positives + top-10 false negatives.
  6. Save full report to outputs/phase6_threshold_tuning_report.json.
  7. Save error samples to outputs/phase6_error_samples.json.
  8. Save error summary to outputs/phase6_error_report.json.

Usage:
    python3 src/tune_threshold.py
"""

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd

SRC_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from evaluate import compute_f05_per_entity, evaluate_macro_f05

DATA_DIR = PROJECT_ROOT / "dataset" / "train"
CONFIG_DIR = PROJECT_ROOT / "configs"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

VAL_FEATURES_FILE = OUTPUT_DIR / "val_pair_features.parquet"
MODEL_TXT_FILE = PROJECT_ROOT / "models" / "lgbm_pairwise.txt"
TUNING_REPORT_FILE = OUTPUT_DIR / "phase6_threshold_tuning_report.json"
ERROR_REPORT_FILE = OUTPUT_DIR / "phase6_error_report.json"
ERROR_SAMPLES_FILE = OUTPUT_DIR / "phase6_error_samples.json"

# The 41 features (must match train_lgbm.py ordering exactly)
FEATURE_COLS: List[str] = [
    "name_exact_match", "name_fuzz_ratio", "name_token_sort_ratio", "name_token_set_ratio",
    "name_partial_ratio", "name_jaro_winkler", "name_levenshtein_sim",
    "name_token_overlap_count", "name_token_jaccard", "name_token_dice",
    "name_char_3gram_jaccard", "name_len_diff", "name_len_ratio",
    "name_s1_len", "name_cand_len", "name_s1_is_missing", "name_cand_is_missing",
    "addr_exact_match", "addr_fuzz_ratio", "addr_token_sort_ratio", "addr_token_set_ratio",
    "addr_jaro_winkler", "addr_levenshtein_sim",
    "addr_token_overlap_count", "addr_token_jaccard", "addr_token_dice",
    "addr_char_3gram_jaccard", "addr_len_diff", "addr_len_ratio",
    "addr_s1_len", "addr_cand_len", "addr_s1_is_missing", "addr_cand_is_missing",
    "both_addr_present",
    "blocked_by_pass_c", "blocked_by_pass_d", "blocked_by_pass_e", "blocked_by_pass_f",
    "num_blocking_passes", "same_country", "cand_is_s2",
]

THRESHOLD_MIN = 0.30
THRESHOLD_MAX = 0.90
THRESHOLD_STEP = 0.02


# ---------------------------------------------------------------------------
# Ground truth loading
# ---------------------------------------------------------------------------

def load_val_ground_truth(val_s1_ids: Set[str]) -> Dict[str, Set[str]]:
    """
    Builds ground truth dict: s1_id -> set of true target IDs.
    Singletons are represented as empty sets.
    All 50,000 validation S1 IDs are keys (including singletons).
    """
    gt_file = DATA_DIR / "train_ground_truth.tsv"
    gt_df = pd.read_csv(gt_file, sep="\t", dtype=str, na_filter=False)

    ground_truth: Dict[str, Set[str]] = {sid: set() for sid in val_s1_ids}

    for _, row in gt_df.iterrows():
        s1_id = row["source1_entity_id"]
        if s1_id not in val_s1_ids:
            continue
        matched = row.get("matched_entity_ids", "")
        if matched and matched.strip():
            for cid in matched.split(","):
                cid = cid.strip()
                if cid:
                    ground_truth[s1_id].add(cid)

    return ground_truth


def load_val_s1_metadata() -> pd.DataFrame:
    """
    Loads country info for the 50k validation S1 entities.
    Returns DataFrame with columns: entity_id, country.
    """
    val_ids_df = pd.read_parquet(CONFIG_DIR / "val_s1_ids.parquet")
    s1_df = pd.read_csv(
        DATA_DIR / "train_source1.tsv", sep="\t", dtype=str, na_filter=False,
        usecols=["entity_id", "country"]
    )
    return s1_df[s1_df["entity_id"].isin(val_ids_df["entity_id"].values)]


# ---------------------------------------------------------------------------
# Threshold sweep
# ---------------------------------------------------------------------------

def build_predictions_at_threshold(
    df: pd.DataFrame, proba_col: str, threshold: float
) -> Dict[str, Set[str]]:
    """
    For each S1 entity, collects all target_entity_ids with probability >= threshold.
    """
    above = df[df[proba_col] >= threshold]
    preds: Dict[str, Set[str]] = {}
    for row in above[["source1_entity_id", "target_entity_id"]].itertuples(index=False):
        sid = row.source1_entity_id
        tid = row.target_entity_id
        if sid not in preds:
            preds[sid] = set()
        preds[sid].add(tid)
    return preds


def sweep_thresholds(
    df: pd.DataFrame,
    ground_truth: Dict[str, Set[str]],
    proba_col: str = "prob",
) -> Tuple[List[Dict], float, float]:
    """
    Sweeps thresholds and returns:
        - list of per-threshold metric dicts
        - T* (best threshold)
        - best Macro F0.5
    """
    thresholds = np.arange(THRESHOLD_MIN, THRESHOLD_MAX + 1e-9, THRESHOLD_STEP)
    results = []
    best_f05 = -1.0
    best_T = THRESHOLD_MIN

    for T in thresholds:
        T = round(float(T), 4)
        preds = build_predictions_at_threshold(df, proba_col, T)
        metrics = evaluate_macro_f05(ground_truth, preds)
        metrics["threshold"] = T
        results.append(metrics)
        mf05 = metrics["macro_f05"]
        if mf05 > best_f05:
            best_f05 = mf05
            best_T = T
        print(
            f"  T={T:.2f}  Macro F0.5={mf05:.4f}  "
            f"Macro P={metrics['macro_precision']:.4f}  "
            f"Macro R={metrics['macro_recall']:.4f}  "
            f"Predicted={metrics['num_predicted_matches']:,}"
        )

    return results, best_T, best_f05


# ---------------------------------------------------------------------------
# Error analysis
# ---------------------------------------------------------------------------

def run_error_analysis(
    df: pd.DataFrame,
    ground_truth: Dict[str, Set[str]],
    val_s1_meta: pd.DataFrame,
    proba_col: str,
    best_T: float,
) -> Tuple[Dict, Dict]:
    """
    Runs sub-segment audit at T* and exports error samples.

    Returns:
        (error_report dict, error_samples dict)
    """
    print(f"\n[4/4] Error analysis at T*={best_T:.2f}...")

    preds_best = build_predictions_at_threshold(df, proba_col, best_T)
    country_map: Dict[str, str] = dict(zip(val_s1_meta["entity_id"], val_s1_meta["country"]))

    # --- Sub-segment: Country ---
    us_gt: Dict[str, Set[str]] = {}
    india_gt: Dict[str, Set[str]] = {}
    us_preds: Dict[str, Set[str]] = {}
    india_preds: Dict[str, Set[str]] = {}

    for s1_id, truth in ground_truth.items():
        country = country_map.get(s1_id, "")
        if country == "US":
            us_gt[s1_id] = truth
            us_preds[s1_id] = preds_best.get(s1_id, set())
        elif country == "India":
            india_gt[s1_id] = truth
            india_preds[s1_id] = preds_best.get(s1_id, set())

    us_metrics = evaluate_macro_f05(us_gt, us_preds)
    india_metrics = evaluate_macro_f05(india_gt, india_preds)

    print(f"  US    Macro F0.5={us_metrics['macro_f05']:.4f}  P={us_metrics['macro_precision']:.4f}  R={us_metrics['macro_recall']:.4f}")
    print(f"  India Macro F0.5={india_metrics['macro_f05']:.4f}  P={india_metrics['macro_precision']:.4f}  R={india_metrics['macro_recall']:.4f}")

    # --- Sub-segment: S2 vs S3 targets ---
    # Build per-S1 sets using target prefix (S2- / S3-) on FULL ground truth
    # to avoid omitting S1s with zero candidates or blocked-out true matches.

    def _segment_gt_pred(truth_dict, preds_dict, target_prefix: str):
        """Evaluate ALL validation S1s for a target source (S2- or S3-)."""
        seg_gt: Dict[str, Set[str]] = {}
        seg_pred: Dict[str, Set[str]] = {}
        for s1_id, truth in truth_dict.items():
            seg_gt[s1_id] = {tid for tid in truth if tid.startswith(target_prefix)}
            seg_pred[s1_id] = {tid for tid in preds_dict.get(s1_id, set()) if tid.startswith(target_prefix)}
        return seg_gt, seg_pred

    s2_gt, s2_pred = _segment_gt_pred(ground_truth, preds_best, "S2-")
    s3_gt, s3_pred = _segment_gt_pred(ground_truth, preds_best, "S3-")
    s2_metrics = evaluate_macro_f05(s2_gt, s2_pred) if s2_gt else {}
    s3_metrics = evaluate_macro_f05(s3_gt, s3_pred) if s3_gt else {}

    # --- Overall metrics at T* ---
    overall = evaluate_macro_f05(ground_truth, preds_best)

    # --- Qualitative error samples ---
    # Need per-pair ground-truth for FP/FN lookup
    # FP: high-probability pairs predicted match but wrong
    prob_thresh = df[proba_col] >= best_T
    predicted_match = df[prob_thresh].copy()
    true_match = df[df["label"] == 1].copy()

    fp_df = predicted_match[predicted_match["label"] == 0].copy()
    fn_df = true_match[~(true_match["source1_entity_id"].isin(preds_best) &
                          true_match.apply(
                              lambda r: r["target_entity_id"] in preds_best.get(r["source1_entity_id"], set()),
                              axis=1
                          ))].copy()

    fp_df = fp_df.sort_values(proba_col, ascending=False).head(10)
    fn_df = fn_df.sort_values(proba_col, ascending=False).head(10)

    fp_samples = fp_df[["source1_entity_id", "target_entity_id", proba_col]].to_dict(orient="records")
    fn_samples = fn_df[["source1_entity_id", "target_entity_id", proba_col]].to_dict(orient="records")

    error_samples = {
        "threshold": best_T,
        "top10_false_positives": fp_samples,
        "top10_false_negatives": fn_samples,
    }

    error_report = {
        "threshold_star": best_T,
        "overall": {k: (float(v) if isinstance(v, (np.floating, float)) else int(v))
                    for k, v in overall.items()},
        "by_country": {
            "US": {k: (float(v) if isinstance(v, (np.floating, float)) else int(v))
                   for k, v in us_metrics.items()},
            "India": {k: (float(v) if isinstance(v, (np.floating, float)) else int(v))
                      for k, v in india_metrics.items()},
        },
        "by_target_source": {
            "S2": {k: (float(v) if isinstance(v, (np.floating, float)) else int(v))
                   for k, v in s2_metrics.items()} if s2_metrics else {},
            "S3": {k: (float(v) if isinstance(v, (np.floating, float)) else int(v))
                   for k, v in s3_metrics.items()} if s3_metrics else {},
        },
        "singleton_accuracy": float(overall.get("singleton_accuracy", 0.0)),
        "singleton_count": int(overall.get("singleton_count", 0)),
    }

    return error_report, error_samples


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 90)
    print("PHASE 6: MACRO F0.5 THRESHOLD TUNING & ERROR ANALYSIS")
    print("=" * 90)
    t_total = time.time()

    # 1. Load model
    print(f"\nLoading model from {MODEL_TXT_FILE}...")
    if not MODEL_TXT_FILE.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_TXT_FILE}\n"
            "Run  python3 src/train_lgbm.py  first."
        )
    booster = lgb.Booster(model_file=str(MODEL_TXT_FILE))
    print("  Model loaded.")

    # 2. Load validation features
    print(f"\nLoading validation features from {VAL_FEATURES_FILE}...")
    val_df = pd.read_parquet(VAL_FEATURES_FILE)
    print(f"  Loaded {len(val_df):,} candidate pairs across {val_df['source1_entity_id'].nunique():,} S1 entities.")

    # 3. Inference
    print("\n[1/4] Running inference on validation candidates...")
    X_val = val_df[FEATURE_COLS].values.astype(np.float32)
    probs = booster.predict(X_val, num_iteration=booster.best_iteration)
    val_df["prob"] = probs.astype(np.float32)
    print(f"  Probabilities: min={probs.min():.4f}  max={probs.max():.4f}  mean={probs.mean():.4f}")

    # 4. Load ground truth (50k val S1)
    print("\n[2/4] Loading validation ground truth...")
    val_s1_ids_df = pd.read_parquet(CONFIG_DIR / "val_s1_ids.parquet")
    val_s1_ids = set(val_s1_ids_df["entity_id"].values)
    ground_truth = load_val_ground_truth(val_s1_ids)
    n_singletons = sum(1 for v in ground_truth.values() if len(v) == 0)
    n_non_singletons = len(ground_truth) - n_singletons
    print(f"  Ground truth: {len(ground_truth):,} S1 entities  ({n_singletons:,} singletons, {n_non_singletons:,} non-singletons)")

    # 5. Threshold sweep
    print(f"\n[3/4] Sweeping thresholds T ∈ [{THRESHOLD_MIN:.2f}, {THRESHOLD_MAX:.2f}] step={THRESHOLD_STEP}...")
    sweep_results, best_T, best_f05 = sweep_thresholds(val_df, ground_truth, proba_col="prob")

    print(f"\n  *** OPTIMAL THRESHOLD T* = {best_T:.2f}  |  Macro F0.5 = {best_f05:.4f} ***")

    # Save tuning report
    def _jsonify(obj):
        if isinstance(obj, (np.floating, float)):
            return float(obj)
        if isinstance(obj, (np.integer, int)):
            return int(obj)
        return obj

    tuning_report = {
        "threshold_star": best_T,
        "best_macro_f05": float(best_f05),
        "sweep": [
            {k: _jsonify(v) for k, v in row.items()}
            for row in sweep_results
        ],
    }
    with open(TUNING_REPORT_FILE, "w") as f:
        json.dump(tuning_report, f, indent=2)
    print(f"\n  Saved threshold tuning report to {TUNING_REPORT_FILE}")

    # 6. Error analysis
    val_s1_meta = load_val_s1_metadata()
    error_report, error_samples = run_error_analysis(
        val_df, ground_truth, val_s1_meta, "prob", best_T
    )

    with open(ERROR_REPORT_FILE, "w") as f:
        json.dump(error_report, f, indent=2)
    with open(ERROR_SAMPLES_FILE, "w") as f:
        json.dump(error_samples, f, indent=2)
    print(f"  Saved error report to {ERROR_REPORT_FILE}")
    print(f"  Saved error samples to {ERROR_SAMPLES_FILE}")

    # Final summary
    overall = error_report["overall"]
    print(f"\n{'=' * 90}")
    print(f"PHASE 6 TUNING COMPLETE  ({time.time() - t_total:.1f}s total)")
    print(f"  Optimal threshold T*  : {best_T:.2f}")
    print(f"  Macro F0.5            : {best_f05:.4f}")
    print(f"  Macro Precision       : {overall.get('macro_precision', 0.0):.4f}")
    print(f"  Macro Recall          : {overall.get('macro_recall', 0.0):.4f}")
    print(f"  Micro Precision       : {overall.get('micro_precision', 0.0):.4f}")
    print(f"  Micro Recall          : {overall.get('micro_recall', 0.0):.4f}")
    print(f"  Singleton Accuracy    : {overall.get('singleton_accuracy', 0.0):.4f}")
    print(f"  Predicted matches     : {overall.get('num_predicted_matches', 0):,}")
    print("=" * 90)


if __name__ == "__main__":
    main()
