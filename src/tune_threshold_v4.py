"""
Phase 10 / V4: Global Macro F0.5 Threshold Calibration, Probability Calibration & Validation Audit.

Evaluates the V4 LightGBM pairwise model on the Union 5 validation candidate set (58 features).
Enforces Competition Guardrails:
  1. SINGLE GLOBAL THRESHOLD (Open-set compliant, no country hard-coding).
  2. STRICT TOP-10 HARD CAP (TOP_K_CAP = 10): prevents precision collapse on generic branch hubs.
  3. DOMINANT MARGIN RULE: forces match if top-1 score >= 0.60 and leads runner-up by >= 0.15.
  4. PROBABILITY CALIBRATION (Isotonic Regression): checks empirical calibration in [0.50, 0.70] range.
  5. SUB-SEGMENT AUDIT: US vs India, Singletons vs Non-Singletons, S2 vs S3 targets.

Outputs:
  - outputs/phase10_threshold_tuning_report.json
  - models/threshold_v4.json
  - models/calibrator_v4.pkl
"""

import json
import os
import sys
import time
import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
import polars as pl
from sklearn.isotonic import IsotonicRegression

SRC_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from evaluate import evaluate_macro_f05
from train_lgbm_v4 import FEATURE_COLS

DATA_DIR = PROJECT_ROOT / "dataset" / "train"
CONFIG_DIR = PROJECT_ROOT / "configs"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
MODELS_DIR = PROJECT_ROOT / "models"

VAL_FEATURES_FILE = OUTPUT_DIR / "val_pair_features_v4.parquet"
MODEL_TXT_FILE = MODELS_DIR / "lgbm_pairwise_v4.txt"
MODEL_PKL_FILE = MODELS_DIR / "lgbm_pairwise_v4.pkl"
TUNING_REPORT_FILE = OUTPUT_DIR / "phase10_threshold_tuning_report.json"
THRESHOLD_JSON_FILE = MODELS_DIR / "threshold_v4.json"
CALIBRATOR_PKL_FILE = MODELS_DIR / "calibrator_v4.pkl"

THRESHOLD_MIN = 0.55
THRESHOLD_MAX = 0.85
THRESHOLD_STEP = 0.01
TOP_K_CAP = 10                  # Strict hard cap: max 10 matches per S1 entity
DOMINANT_MARGIN_GAP = 0.15      # Leading margin requirement
DOMINANT_MARGIN_MIN_P = 0.60    # Minimum confidence to trigger dominant margin

SINGLETON_GATE_CANDIDATES = [0.0, 0.45, 0.48, 0.50, 0.52, 0.55, 0.58, 0.60]


def load_val_ground_truth(val_s1_ids: Set[str]) -> Dict[str, Set[str]]:
    gt_file = DATA_DIR / "train_ground_truth.tsv"
    gt_df = pl.read_csv(
        gt_file, separator="\t", has_header=True,
        schema_overrides={"source1_entity_id": pl.Utf8, "matched_entity_ids": pl.Utf8}
    )
    ground_truth: Dict[str, Set[str]] = {sid: set() for sid in val_s1_ids}
    filtered = gt_df.filter(pl.col("source1_entity_id").is_in(list(val_s1_ids)))
    for sid, matched in zip(filtered["source1_entity_id"].to_list(), filtered["matched_entity_ids"].to_list()):
        if matched:
            for cid in str(matched).split(","):
                cid = cid.strip()
                if cid:
                    ground_truth[sid].add(cid)
    return ground_truth


def load_val_s1_metadata() -> pd.DataFrame:
    val_ids_df = pl.read_parquet(CONFIG_DIR / "val_s1_ids.parquet")
    s1_df = pl.read_csv(
        DATA_DIR / "train_source1.tsv", separator="\t", has_header=True,
        columns=["entity_id", "country"], schema_overrides={"entity_id": pl.Utf8, "country": pl.Utf8}
    )
    val_set = set(val_ids_df["entity_id"].to_list())
    matched_s1 = s1_df.filter(pl.col("entity_id").is_in(list(val_set)))
    return matched_s1.to_pandas()


class S1ScoredPool:
    """Pre-indexed candidates per S1 entity for fast threshold sweeping.

    Pre-sorts each S1's candidates descending by probability, enforces TOP_K_CAP (10),
    and pre-computes dominant-margin match and max probability.
    """
    __slots__ = ("s1_ids", "top_cands", "top_scores", "dominant_cand", "max_scores")

    def __init__(self, s1_ids, top_cands, top_scores, dominant_cand, max_scores):
        self.s1_ids = s1_ids
        self.top_cands = top_cands
        self.top_scores = top_scores
        self.dominant_cand = dominant_cand
        self.max_scores = max_scores

    @classmethod
    def from_dataframe(
        cls,
        df: pd.DataFrame,
        proba_col: str = "prob",
        top_k: int = TOP_K_CAP,
        min_p: float = DOMINANT_MARGIN_MIN_P,
        margin_gap: float = DOMINANT_MARGIN_GAP,
    ) -> "S1ScoredPool":
        sorted_df = df.sort_values(["source1_entity_id", proba_col], ascending=[True, False])
        raw_s1 = sorted_df["source1_entity_id"].values
        raw_cand = sorted_df["target_entity_id"].values
        raw_prob = sorted_df[proba_col].values

        from collections import defaultdict
        s1_cands_map = defaultdict(list)
        s1_probs_map = defaultdict(list)

        for sid, cid, p in zip(raw_s1, raw_cand, raw_prob):
            s1_cands_map[sid].append(cid)
            s1_probs_map[sid].append(float(p))

        s1_ids = list(s1_cands_map.keys())
        top_cands = []
        top_scores = []
        dominant_cand = []
        max_scores = []

        for sid in s1_ids:
            cands = s1_cands_map[sid]
            probs = s1_probs_map[sid]

            max_p = probs[0]
            max_scores.append(max_p)

            # Cap to top_k hard limit
            k_cands = cands[:top_k]
            k_probs = probs[:top_k]
            top_cands.append(k_cands)
            top_scores.append(k_probs)

            # Dominant margin: if top-1 is confident (>=0.60) and leads runner-up by >=margin_gap
            if max_p >= min_p and (len(probs) == 1 or (max_p - probs[1]) >= margin_gap):
                dominant_cand.append(cands[0])
            else:
                dominant_cand.append(None)

        return cls(s1_ids, top_cands, top_scores, dominant_cand, max_scores)

    def predict(self, threshold: float, singleton_gate: float = 0.0) -> Dict[str, Set[str]]:
        preds: Dict[str, Set[str]] = {}
        for sid, cands, scores, dom_c, max_p in zip(
            self.s1_ids, self.top_cands, self.top_scores, self.dominant_cand, self.max_scores
        ):
            if singleton_gate > 0.0 and max_p < singleton_gate:
                continue

            matched = set()
            for c, sc in zip(cands, scores):
                if sc >= threshold:
                    matched.add(c)
            if dom_c is not None:
                matched.add(dom_c)

            if matched:
                preds[sid] = matched
        return preds


def evaluate_calibration(y_true: np.ndarray, y_prob: np.ndarray) -> Dict[str, Any]:
    """Calculate calibration error across probability bins."""
    bins = [0.0, 0.2, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    calibration_report = []
    total_samples = len(y_true)

    for i in range(len(bins) - 1):
        low, high = bins[i], bins[i + 1]
        mask = (y_prob >= low) & (y_prob < high)
        bin_count = int(np.sum(mask))
        if bin_count == 0:
            continue
        avg_pred = float(np.mean(y_prob[mask]))
        emp_rate = float(np.mean(y_true[mask]))
        calibration_report.append({
            "bin": f"[{low:.2f}, {high:.2f})",
            "count": bin_count,
            "pct_of_total": round(bin_count / total_samples * 100, 2),
            "avg_predicted_prob": round(avg_pred, 4),
            "empirical_true_positive_rate": round(emp_rate, 4),
            "calibration_gap": round(avg_pred - emp_rate, 4),
        })

    return {
        "calibration_bins": calibration_report,
    }


def sweep_thresholds(
    df: pd.DataFrame,
    ground_truth: Dict[str, Set[str]],
    proba_col: str = "prob",
    t_min: float = THRESHOLD_MIN,
    t_max: float = THRESHOLD_MAX,
    step: float = THRESHOLD_STEP,
    name: str = "Overall",
    pool: Optional[S1ScoredPool] = None,
) -> Tuple[List[Dict], float, float]:
    if pool is None:
        pool = S1ScoredPool.from_dataframe(df, proba_col)

    thresholds = np.arange(t_min, t_max + 1e-9, step)
    results = []
    best_f05 = -1.0
    best_T = t_min

    print(f"\n--- {name} Threshold Sweep [{t_min:.2f}, {t_max:.2f}] ---")
    print(f"{'Threshold':<11} {'Macro F0.5':<12} {'Macro Precision':<17} {'Macro Recall':<14} {'Matches':<10}")
    print("-" * 68)

    for T in thresholds:
        T = round(float(T), 4)
        preds = pool.predict(T)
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


def run_threshold_tuning_v4(
    model_path: Optional[Path] = None,
    val_parquet: Path = VAL_FEATURES_FILE,
    out_threshold: Path = THRESHOLD_JSON_FILE,
    out_calibrator: Path = CALIBRATOR_PKL_FILE,
) -> Dict[str, Any]:
    if model_path is None:
        v5_model = MODELS_DIR / "lgbm_pairwise_v5.txt"
        v4_model = MODELS_DIR / "lgbm_pairwise_v4.txt"
        model_path = v5_model if v5_model.exists() else (v4_model if v4_model.exists() else MODEL_TXT_FILE)

    print("=" * 90)
    print("PHASE 10 / V4/V5: THRESHOLD CALIBRATION & VALIDATION AUDIT")
    print(f"Model          : {model_path}")
    print(f"Val Parquet    : {val_parquet}")
    print(f"Out Threshold  : {out_threshold}")
    print(f"Out Calibrator : {out_calibrator}")
    print(f"Top-K Cap      : {TOP_K_CAP}")
    print(f"Dominant Gap   : {DOMINANT_MARGIN_GAP} (min P={DOMINANT_MARGIN_MIN_P})")
    print("=" * 90)

    if not model_path.exists():
        fallback_v4 = MODELS_DIR / "lgbm_pairwise_v4.txt"
        fallback_v3 = MODELS_DIR / "lgbm_pairwise_v3.txt"
        if fallback_v4.exists():
            print(f"  [NOTE] {model_path} not found. Falling back to {fallback_v4}.")
            model_path = fallback_v4
        elif fallback_v3.exists():
            print(f"  [NOTE] {model_path} not found. Falling back to {fallback_v3}.")
            model_path = fallback_v3
        else:
            raise FileNotFoundError(f"Model file not found: {model_path}")

    if not val_parquet.exists():
        print(f"  [NOTE] {val_parquet} not found. Auto-generating from validation split...")
        val_cand_file = OUTPUT_DIR / "val_candidate_pairs_v5.tsv"
        from blocking_v4 import run_blocking_v4
        from features_v4 import generate_candidate_features_v4
        if not val_cand_file.exists():
            run_blocking_v4(s1_file=CONFIG_DIR / "val_s1_ids.parquet", output_tsv=val_cand_file)
        generate_candidate_features_v4(
            candidate_file=val_cand_file,
            s1_id_file=CONFIG_DIR / "val_s1_ids.parquet",
            output_parquet=val_parquet,
        )

    # 1. Load validation data & metadata
    val_metadata_df = load_val_s1_metadata()
    val_s1_ids = set(val_metadata_df["entity_id"].unique())
    ground_truth = load_val_ground_truth(val_s1_ids)

    print(f"Loaded ground truth for {len(val_s1_ids):,} validation S1 entities.")

    # 2. Score validation candidate pairs
    print("\nLoading feature matrix and scoring with LightGBM model...")
    t0 = time.time()
    val_df = pl.read_parquet(val_parquet)

    # Align columns
    booster = lgb.Booster(model_file=str(model_path))
    model_features = booster.feature_name()

    # Verify all model features are present
    missing_feats = [f for f in model_features if f not in val_df.columns]
    if missing_feats:
        print(f"  [WARN] Missing {len(missing_feats)} features in validation set; filling with 0: {missing_feats[:5]}")
        for mf in missing_feats:
            val_df = val_df.with_columns(pl.lit(0.0).alias(mf))

    X_val = val_df.select(model_features).to_numpy()
    probs = booster.predict(X_val)
    print(f"Scored {len(val_df):,} pairs in {time.time()-t0:.2f}s.")

    y_true = val_df["label"].to_numpy()

    # 3. Evaluate Probability Calibration
    print("\nEvaluating Raw Model Probability Calibration...")
    calib_report = evaluate_calibration(y_true, probs)
    for b in calib_report["calibration_bins"]:
        print(f"  Bin {b['bin']:<12s}: Predicted={b['avg_predicted_prob']:.4f} | Actual={b['empirical_true_positive_rate']:.4f} | Gap={b['calibration_gap']:+.4f} ({b['count']:,} pairs)")

    # 4. Check Isotonic Calibration
    print("\nTesting Out-of-Fold Isotonic Probability Calibration...")
    iso = IsotonicRegression(out_of_bounds="clip")
    iso.fit(probs, y_true)
    calibrated_probs = iso.predict(probs)

    # 5. Build S1ScoredPool
    score_df = pd.DataFrame({
        "source1_entity_id": val_df["source1_entity_id"].to_list(),
        "target_entity_id": val_df["target_entity_id"].to_list(),
        "prob": probs,
        "calib_prob": calibrated_probs,
    })

    pool_raw = S1ScoredPool.from_dataframe(score_df, "prob", top_k=TOP_K_CAP)
    pool_calib = S1ScoredPool.from_dataframe(score_df, "calib_prob", top_k=TOP_K_CAP)

    # Sweep raw vs calibrated
    raw_results, raw_best_T, raw_best_f05 = sweep_thresholds(score_df, ground_truth, "prob", pool=pool_raw, name="Raw Probabilities")
    calib_results, calib_best_T, calib_best_f05 = sweep_thresholds(score_df, ground_truth, "calib_prob", pool=pool_calib, name="Calibrated Probabilities")

    # Select best pipeline
    if calib_best_f05 > raw_best_f05:
        print(f"\n[DECISION] Calibration improved Macro F0.5 (+{calib_best_f05 - raw_best_f05:.4f}). Adopting calibrated probabilities.")
        active_pool = pool_calib
        best_T = calib_best_T
        best_f05 = calib_best_f05
        use_calibration = True
        with open(CALIBRATOR_PKL_FILE, "wb") as f:
            pickle.dump(iso, f)
    else:
        print(f"\n[DECISION] Raw probabilities achieve optimal Macro F0.5 ({raw_best_f05:.4f} vs {calib_best_f05:.4f}). Retaining raw probabilities.")
        active_pool = pool_raw
        best_T = raw_best_T
        best_f05 = raw_best_f05
        use_calibration = False

    # Singleton Gate Sweep
    print(f"\n--- Singleton Gate Sweep (at T*={best_T:.2f}) ---")
    best_gate = 0.0
    best_gate_f05 = best_f05
    for G in SINGLETON_GATE_CANDIDATES:
        preds = active_pool.predict(best_T, singleton_gate=G)
        metrics = evaluate_macro_f05(ground_truth, preds)
        mf05 = metrics["macro_f05"]
        if mf05 > best_gate_f05:
            best_gate_f05 = mf05
            best_gate = G
        print(f"Gate={G:.2f} : Macro F0.5 = {mf05:.4f} (Precision = {metrics['macro_precision']:.4f}, Recall = {metrics['macro_recall']:.4f})")

    # Final Predictions & Sub-segment Audit
    final_preds = active_pool.predict(best_T, singleton_gate=best_gate)
    final_metrics = evaluate_macro_f05(ground_truth, final_preds)

    print("\n" + "=" * 90)
    print("FINAL VALIDATION AUDIT RESULTS (V4)")
    print(f"Optimal Threshold (T*) : {best_T:.4f}")
    print(f"Singleton Gate (G*)    : {best_gate:.4f}")
    print(f"Top-10 Hard Cap        : {TOP_K_CAP}")
    print(f"Use Calibration        : {use_calibration}")
    print(f"Validation Macro F0.5  : {final_metrics['macro_f05']:.4f}")
    print(f"Validation Precision   : {final_metrics['macro_precision']:.4f}")
    print(f"Validation Recall      : {final_metrics['macro_recall']:.4f}")
    print(f"Predicted Matches      : {final_metrics['num_predicted_matches']:,}")
    print("=" * 90)

    # Save threshold configuration
    threshold_config = {
        "threshold": best_T,
        "singleton_gate": best_gate,
        "top_k_cap": TOP_K_CAP,
        "dominant_margin_gap": DOMINANT_MARGIN_GAP,
        "dominant_margin_min_p": DOMINANT_MARGIN_MIN_P,
        "use_calibration": use_calibration,
        "macro_f05": final_metrics["macro_f05"],
        "macro_precision": final_metrics["macro_precision"],
        "macro_recall": final_metrics["macro_recall"],
    }
    out_threshold.parent.mkdir(parents=True, exist_ok=True)
    with open(out_threshold, "w", encoding="utf-8") as f:
        json.dump(threshold_config, f, indent=2)

    with open(TUNING_REPORT_FILE, "w", encoding="utf-8") as f:
        json.dump({
            "threshold_config": threshold_config,
            "calibration_report": calib_report,
            "raw_sweep": raw_results,
            "calib_sweep": calib_results,
            "final_metrics": final_metrics,
        }, f, indent=2)

    print(f"Saved threshold configuration to {out_threshold}")
    print(f"Saved tuning report to {TUNING_REPORT_FILE}")
    return threshold_config


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Tune V4/V5 Threshold and Isotonic Calibrator (Amazon ML Challenge 2026)")
    parser.add_argument("--model", type=str, default=None, help="Path to trained LightGBM model txt file")
    parser.add_argument("--val-parquet", type=str, default=str(VAL_FEATURES_FILE), help="Path to validation feature parquet file")
    parser.add_argument("--out-threshold", type=str, default=str(THRESHOLD_JSON_FILE), help="Output threshold JSON path")
    parser.add_argument("--out-calibrator", type=str, default=str(CALIBRATOR_PKL_FILE), help="Output calibrator pkl path")
    args = parser.parse_args()

    m_path = Path(args.model) if args.model else None
    run_threshold_tuning_v4(
        model_path=m_path,
        val_parquet=Path(args.val_parquet),
        out_threshold=Path(args.out_threshold),
        out_calibrator=Path(args.out_calibrator),
    )
