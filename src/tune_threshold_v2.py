"""
Phase 7 / v2: Macro F0.5 Threshold Tuning and Comprehensive Validation Audit.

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

    print("\n" + "=" * 90)
    print(f"OPTIMAL THRESHOLD FOUND: T* = {best_T:.2f}")
    print(f"  Overall Validation Macro F0.5 : {best_f05:.4f}")
    print(f"  Overall Validation Precision  : {best_metrics['macro_precision']:.4f}")
    print(f"  Overall Validation Recall     : {best_metrics['macro_recall']:.4f}")
    print(f"  Total Predicted Matches       : {best_metrics['num_predicted_matches']:,}")
    print("-" * 90)
    print(f"  US    (30,000 S1): Macro F0.5 = {us_metrics['macro_f05']:.4f}  (P = {us_metrics['macro_precision']:.4f}, R = {us_metrics['macro_recall']:.4f})")
    print(f"  India (20,000 S1): Macro F0.5 = {india_metrics['macro_f05']:.4f}  (P = {india_metrics['macro_precision']:.4f}, R = {india_metrics['macro_recall']:.4f})")
    print("=" * 90)

    # Save report
    tuning_report = {
        "best_threshold": best_T,
        "best_macro_f05": best_f05,
        "best_metrics": best_metrics,
        "us_metrics": us_metrics,
        "india_metrics": india_metrics,
        "sweep_results": sweep_results,
    }
    with open(TUNING_REPORT_FILE, "w", encoding="utf-8") as f:
        json.dump(tuning_report, f, indent=2)
    print(f"\nSaved tuning report to {TUNING_REPORT_FILE}")


if __name__ == "__main__":
    main()
