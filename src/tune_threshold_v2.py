"""
Phase 7 / v2: Macro F0.5 Threshold Tuning and Validation Audit.

Evaluates the retrained LightGBM model on the Union 2 validation candidate set (1,461,447 pairs).
Sweeps thresholds T in [0.30, 0.90] to find T* maximizing Macro F0.5.
Conducts sub-segment audit (US vs India, singletons vs non-singletons, S2 vs S3).
"""

import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
import polars as pl

SRC_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from evaluate import evaluate_macro_f05
from train_lgbm_v2 import FEATURE_COLS

DATA_DIR = PROJECT_ROOT / "dataset" / "train"
CONFIG_DIR = PROJECT_ROOT / "configs"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
MODELS_DIR = PROJECT_ROOT / "models"

VAL_FEATURES_FILE = OUTPUT_DIR / "val_pair_features_v2.parquet"
MODEL_TXT_FILE = MODELS_DIR / "lgbm_pairwise_v2.txt"
TUNING_REPORT_FILE = OUTPUT_DIR / "phase7_threshold_tuning_report.json"
ERROR_REPORT_FILE = OUTPUT_DIR / "phase7_error_report.json"
ERROR_SAMPLES_FILE = OUTPUT_DIR / "phase7_error_samples.json"

THRESHOLD_MIN = 0.30
THRESHOLD_MAX = 0.90
THRESHOLD_STEP = 0.02


def load_val_ground_truth(val_s1_ids: Set[str]) -> Dict[str, Set[str]]:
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
    val_ids_df = pd.read_parquet(CONFIG_DIR / "val_s1_ids.parquet")
    s1_df = pd.read_csv(
        DATA_DIR / "train_source1.tsv", sep="\t", dtype=str, na_filter=False,
        usecols=["entity_id", "country"]
    )
    return s1_df[s1_df["entity_id"].isin(val_ids_df["entity_id"].values)]


def build_predictions_at_threshold(
    df: pd.DataFrame, proba_col: str, threshold: float
) -> Dict[str, Set[str]]:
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
    thresholds = np.arange(THRESHOLD_MIN, THRESHOLD_MAX + 1e-9, THRESHOLD_STEP)
    results = []
    best_f05 = -1.0
    best_T = THRESHOLD_MIN

    print(f"\n{'Threshold':<11} {'Macro F0.5':<12} {'Macro Precision':<17} {'Macro Recall':<14} {'Matches':<10}")
    print("-" * 68)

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
            f"T={T:.2f}        {mf05:<12.4f} {metrics['macro_precision']:<17.4f} "
            f"{metrics['macro_recall']:<14.4f} {metrics['num_predicted_matches']:,}"
        )

    return results, best_T, best_f05


def main():
    print("=" * 90)
    print("PHASE 7 / THRESHOLD TUNING & METRICS EVALUATION")
    print(f"Validation features: {VAL_FEATURES_FILE}")
    print(f"Model: {MODEL_TXT_FILE}")
    print("=" * 90)

    # 1. Load validation features
    t0 = time.time()
    val_pl = pl.read_parquet(VAL_FEATURES_FILE)
    print(f"\n[1/4] Loaded {len(val_pl):,} candidate pairs in {time.time() - t0:.2f}s.")

    # 2. Score with trained model
    print("\n[2/4] Scoring candidate pairs with retrained LightGBM model...")
    t0 = time.time()
    booster = lgb.Booster(model_file=str(MODEL_TXT_FILE))
    X_val = val_pl.select(FEATURE_COLS).to_numpy().astype(np.float32)
    scores = booster.predict(X_val)
    print(f"  Scoring completed in {time.time() - t0:.2f}s. Score range: [{scores.min():.4f}, {scores.max():.4f}]")

    val_df = pd.DataFrame({
        "source1_entity_id": val_pl["source1_entity_id"].to_numpy(),
        "target_entity_id": val_pl["target_entity_id"].to_numpy(),
        "cand_is_s2": val_pl["cand_is_s2"].to_numpy(),
        "label": val_pl["label"].to_numpy(),
        "prob": scores,
    })

    # 3. Load ground truth
    print("\n[3/4] Loading validation ground truth (50,000 entities)...")
    val_s1_meta = load_val_s1_metadata()
    val_s1_ids = set(val_s1_meta["entity_id"].values)
    ground_truth = load_val_ground_truth(val_s1_ids)

    # 4. Sweep thresholds
    print("\n[4/4] Sweeping thresholds T in [0.30, 0.90] to maximize Macro F0.5...")
    sweep_results, best_T, best_f05 = sweep_thresholds(val_df, ground_truth, proba_col="prob")

    best_metrics = [r for r in sweep_results if r["threshold"] == best_T][0]

    # Sub-segment: Country
    preds_best = build_predictions_at_threshold(val_df, "prob", best_T)
    country_map: Dict[str, str] = dict(zip(val_s1_meta["entity_id"], val_s1_meta["country"]))
    us_gt = {sid: truth for sid, truth in ground_truth.items() if country_map.get(sid) == "US"}
    india_gt = {sid: truth for sid, truth in ground_truth.items() if country_map.get(sid) == "India"}
    us_preds = {sid: preds_best.get(sid, set()) for sid in us_gt}
    india_preds = {sid: preds_best.get(sid, set()) for sid in india_gt}

    us_metrics = evaluate_macro_f05(us_gt, us_preds)
    india_metrics = evaluate_macro_f05(india_gt, india_preds)

    # Sub-segment: Target Source (S2 vs S3)
    def _segment_gt_pred(truth_dict, preds_dict, target_prefix: str):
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

    # Sub-segment: Singletons vs Non-singletons
    singleton_gt = {sid: set() for sid, truth in ground_truth.items() if len(truth) == 0}
    singleton_preds = {sid: preds_best.get(sid, set()) for sid in singleton_gt}
    singleton_metrics = evaluate_macro_f05(singleton_gt, singleton_preds)

    nonsingleton_gt = {sid: truth for sid, truth in ground_truth.items() if len(truth) > 0}
    nonsingleton_preds = {sid: preds_best.get(sid, set()) for sid in nonsingleton_gt}
    nonsingleton_metrics = evaluate_macro_f05(nonsingleton_gt, nonsingleton_preds)

    print("\n" + "=" * 90)
    print(f"OPTIMAL THRESHOLD FOUND: T* = {best_T:.2f}")
    print(f"  Overall Validation Macro F0.5 : {best_f05:.4f}")
    print(f"  Overall Validation Precision  : {best_metrics['macro_precision']:.4f}")
    print(f"  Overall Validation Recall     : {best_metrics['macro_recall']:.4f}")
    print(f"  Total Predicted Matches       : {best_metrics['num_predicted_matches']:,}")
    print("-" * 90)
    print(f"  US    (30,000 S1): Macro F0.5 = {us_metrics['macro_f05']:.4f}  (P = {us_metrics['macro_precision']:.4f}, R = {us_metrics['macro_recall']:.4f})")
    print(f"  India (20,000 S1): Macro F0.5 = {india_metrics['macro_f05']:.4f}  (P = {india_metrics['macro_precision']:.4f}, R = {india_metrics['macro_recall']:.4f})")
    print(f"  S2 Targets:        Macro F0.5 = {s2_metrics.get('macro_f05', 0.0):.4f}")
    print(f"  S3 Targets:        Macro F0.5 = {s3_metrics.get('macro_f05', 0.0):.4f}")
    print(f"  Singletons:        Accuracy   = {singleton_metrics.get('singleton_accuracy', 0.0):.4f}")
    print(f"  Non-Singletons:    Macro F0.5 = {nonsingleton_metrics.get('macro_f05', 0.0):.4f}")
    print("=" * 90)

    # Save tuning report
    tuning_report = {
        "best_threshold": best_T,
        "best_macro_f05": best_f05,
        "best_metrics": best_metrics,
        "us_metrics": us_metrics,
        "india_metrics": india_metrics,
        "s2_metrics": s2_metrics,
        "s3_metrics": s3_metrics,
        "singleton_metrics": singleton_metrics,
        "nonsingleton_metrics": nonsingleton_metrics,
        "sweep_results": sweep_results,
    }
    with open(TUNING_REPORT_FILE, "w", encoding="utf-8") as f:
        json.dump(tuning_report, f, indent=2)
    print(f"\nSaved tuning report to {TUNING_REPORT_FILE}")

    # Save error report
    error_report = {
        "threshold": best_T,
        "overall": best_metrics,
        "by_country": {"US": us_metrics, "India": india_metrics},
        "by_target_source": {"S2": s2_metrics, "S3": s3_metrics},
        "by_cardinality": {"singletons": singleton_metrics, "non_singletons": nonsingleton_metrics},
    }
    with open(ERROR_REPORT_FILE, "w", encoding="utf-8") as f:
        json.dump(error_report, f, indent=2)
    print(f"Saved error report to {ERROR_REPORT_FILE}")

    # Save qualitative error samples
    prob_thresh = val_df["prob"] >= best_T
    predicted_match = val_df[prob_thresh].copy()
    true_match = val_df[val_df["label"] == 1].copy()

    fp_df = predicted_match[predicted_match["label"] == 0].copy()
    fn_df = true_match[~(true_match["source1_entity_id"].isin(preds_best) &
                          true_match.apply(
                              lambda r: r["target_entity_id"] in preds_best.get(r["source1_entity_id"], set()),
                              axis=1
                          ))].copy()

    fp_df = fp_df.sort_values("prob", ascending=False).head(10)
    fn_df = fn_df.sort_values("prob", ascending=False).head(10)

    error_samples = {
        "threshold": best_T,
        "top10_false_positives": fp_df[["source1_entity_id", "target_entity_id", "prob"]].to_dict(orient="records"),
        "top10_false_negatives": fn_df[["source1_entity_id", "target_entity_id", "prob"]].to_dict(orient="records"),
    }
    with open(ERROR_SAMPLES_FILE, "w", encoding="utf-8") as f:
        json.dump(error_samples, f, indent=2)
    print(f"Saved error samples to {ERROR_SAMPLES_FILE}")


if __name__ == "__main__":
    main()
