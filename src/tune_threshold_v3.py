"""
Phase 9 / v3 (feature/saatwik-2): Global Macro F0.5 Threshold Calibration and Validation Audit.

Evaluates the retrained LightGBM model on the Phase 9+R validation candidate set.
Uses a SINGLE GLOBAL THRESHOLD for all countries (open-set compliant).
Optimizes singleton confidence gate G to protect singleton precision.
Adds top-10 candidate cap per S1 and dominant-margin forced prediction.
Conducts sub-segment audit (US vs India, singletons vs non-singletons, S2 vs S3).
"""

import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
import polars as pl

SRC_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from evaluate import evaluate_macro_f05
from train_lgbm_v3 import FEATURE_COLS

DATA_DIR = PROJECT_ROOT / "dataset" / "train"
CONFIG_DIR = PROJECT_ROOT / "configs"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
MODELS_DIR = PROJECT_ROOT / "models"

VAL_FEATURES_FILE = OUTPUT_DIR / "val_pair_features_v3.parquet"
MODEL_TXT_FILE = MODELS_DIR / "lgbm_pairwise_v3.txt"
TUNING_REPORT_FILE = OUTPUT_DIR / "phase9_threshold_tuning_report.json"
ERROR_REPORT_FILE = OUTPUT_DIR / "phase9_error_report.json"
ERROR_SAMPLES_FILE = OUTPUT_DIR / "phase9_error_samples.json"

THRESHOLD_MIN = 0.55      # narrowed from 0.30: F0.5 curve peaks here
THREADHOLD_MAX = 0.85     # narrowed from 0.90: high-precision zone limit
THRESHOLD_MAX = 0.85      # alias (kept for compatibility)
THRESHOLD_STEP = 0.01     # finer from 0.02: better calibration
TOP_K_CAP = 10            # max predictions per S1 (aligns with training GT cardinality ~11)
DOMINANT_MARGIN_GAP = 0.15   # if top-1 score exceeds next by >=0.15 (and P>=0.60), force predict top-1
DOMINANT_MARGIN_MIN_P = 0.60 # minimum confidence for dominant margin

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

    Pre-sorts each S1's candidates descending by probability, caps at TOP_K_CAP (10),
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

            # Cap to top_k
            k_cands = cands[:top_k]
            k_probs = probs[:top_k]
            top_cands.append(k_cands)
            top_scores.append(k_probs)

            # Dominant margin: if top-1 is confident (>=0.60) and leads by >=margin_gap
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


def build_predictions_at_threshold(
    df: pd.DataFrame,
    proba_col: str,
    threshold: float,
    singleton_gate: float = 0.0,
    pool: Optional[S1ScoredPool] = None,
) -> Dict[str, Set[str]]:
    """Build predictions with a single threshold, optional singleton gate, and top-K cap."""
    if pool is not None:
        return pool.predict(threshold, singleton_gate)
    p = S1ScoredPool.from_dataframe(df, proba_col)
    return p.predict(threshold, singleton_gate)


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


def sweep_singleton_gate(
    df: pd.DataFrame,
    ground_truth: Dict[str, Set[str]],
    proba_col: str,
    best_T: float,
    country_map: Dict[str, str],
    pool: Optional[S1ScoredPool] = None,
) -> Tuple[float, float, Dict[str, float]]:
    """Sweep singleton confidence gate G at fixed threshold T*."""
    print(f"\n--- Singleton Gate Sweep at T*={best_T:.2f} ---")
    print(f"{'Gate':<8} {'Macro F0.5':<12} {'Singleton Acc':<15} {'Singletons Corrected':<20}")
    print("-" * 60)

    if pool is None:
        pool = S1ScoredPool.from_dataframe(df, proba_col)

    best_gate = 0.0
    best_gate_f05 = -1.0
    gate_results = {}

    for gate in SINGLETON_GATE_CANDIDATES:
        preds = pool.predict(best_T, singleton_gate=gate)
        metrics = evaluate_macro_f05(ground_truth, preds)
        gate_results[gate] = metrics["macro_f05"]

        sa = metrics.get("singleton_accuracy", 0.0)
        sc = metrics.get("singleton_correct", 0)
        st = metrics.get("singleton_count", 0)
        print(f"G={gate:.2f}       {metrics['macro_f05']:<12.4f} {sa:<15.4f} {sc:,} / {st:,}")

        if metrics["macro_f05"] > best_gate_f05:
            best_gate_f05 = metrics["macro_f05"]
            best_gate = gate

    return best_gate, best_gate_f05, gate_results


def main():
    print("=" * 90)
    print("PHASE 9 / v3: GLOBAL THRESHOLD CALIBRATION & EVALUATION (Open-Set Compliant)")
    print(f"Validation features: {VAL_FEATURES_FILE}")
    print(f"Model: {MODEL_TXT_FILE}")
    print("=" * 90)

    # 1. Load validation features
    t0 = time.time()
    val_pl = pl.read_parquet(VAL_FEATURES_FILE)
    print(f"\n[1/5] Loaded {len(val_pl):,} candidate pairs in {time.time() - t0:.2f}s.")

    # 2. Score with trained model
    print("\n[2/5] Scoring candidate pairs with retrained LightGBM model v3...")
    t0 = time.time()
    # Try pickle first (Windows-safe), fall back to txt
    try:
        import pickle as _pkl
        with open(str(MODEL_TXT_FILE).replace(".txt", ".pkl"), "rb") as _pf:
            booster = _pkl.load(_pf)
        print(f"  Loaded model from .pkl in {time.time() - t0:.2f}s.")
    except Exception:
        booster = lgb.Booster(model_file=str(MODEL_TXT_FILE))
        print(f"  Loaded model from .txt in {time.time() - t0:.2f}s.")
    X_val = val_pl.select(FEATURE_COLS).to_numpy().astype(np.float32)
    scores = booster.predict(X_val)
    print(f"  Score range: [{scores.min():.4f}, {scores.max():.4f}]")

    val_df = pd.DataFrame({
        "source1_entity_id": val_pl["source1_entity_id"].to_numpy(),
        "target_entity_id": val_pl["target_entity_id"].to_numpy(),
        "cand_is_s2": val_pl["cand_is_s2"].to_numpy(),
        "label": val_pl["label"].to_numpy(),
        "prob": scores,
    })

    # 3. Load ground truth and metadata
    print("\n[3/5] Loading validation ground truth (50,000 entities)...")
    val_s1_meta = load_val_s1_metadata()
    val_s1_ids = set(val_s1_meta["entity_id"].values)
    ground_truth = load_val_ground_truth(val_s1_ids)
    country_map: Dict[str, str] = dict(zip(val_s1_meta["entity_id"], val_s1_meta["country"]))

    # Add country column for segment audits only (not for thresholding)
    val_df["country"] = val_df["source1_entity_id"].map(country_map)

    # Pre-index candidate pool per S1 (applies top-10 cap and dominant margin: P>=0.60, gap>=0.15)
    print("  Pre-indexing candidate pool (top-10 cap, dominant margin)...")
    t_pool = time.time()
    pool = S1ScoredPool.from_dataframe(val_df, "prob")
    print(f"  Indexed {len(pool.s1_ids):,} S1 pools in {time.time() - t_pool:.2f}s.")

    # 4. Global threshold sweep
    print("\n[4/5] Executing Global Threshold Sweep...")
    global_results, best_T_global, best_f05_global = sweep_thresholds(
        val_df, ground_truth, proba_col="prob", name="Global", pool=pool
    )

    # 5. Singleton gate sweep at global T*
    print("\n[5/5] Optimizing Singleton Confidence Gate...")
    best_gate, best_gate_f05, gate_results = sweep_singleton_gate(
        val_df, ground_truth, "prob", best_T_global, country_map, pool=pool
    )

    # Final predictions with optimal T* and G*
    final_preds = pool.predict(best_T_global, singleton_gate=best_gate)

    final_metrics = evaluate_macro_f05(ground_truth, final_preds)

    # Segment audits (for reporting only — threshold is global)
    us_gt = {sid: truth for sid, truth in ground_truth.items() if country_map.get(sid) == "US"}
    india_gt = {sid: truth for sid, truth in ground_truth.items() if country_map.get(sid) == "India"}
    us_preds = {sid: final_preds.get(sid, set()) for sid in us_gt}
    india_preds = {sid: final_preds.get(sid, set()) for sid in india_gt}
    us_metrics = evaluate_macro_f05(us_gt, us_preds)
    india_metrics = evaluate_macro_f05(india_gt, india_preds)

    # S2/S3 audits (using target prefix, not country)
    s2_cands = val_df[val_df["cand_is_s2"] == 1]
    s3_cands = val_df[val_df["cand_is_s2"] == 0]

    def _segment_gt_pred(cand_df, preds_dict, truth_dict, target_prefix: str):
        s1_ids = set(truth_dict.keys())
        seg_gt = {}
        seg_pred = {}
        for sid in s1_ids:
            seg_gt[sid] = {tid for tid in truth_dict[sid] if tid.startswith(target_prefix)}
            seg_pred[sid] = {tid for tid in preds_dict.get(sid, set()) if tid.startswith(target_prefix)}
        return seg_gt, seg_pred

    s2_gt, s2_pred = _segment_gt_pred(s2_cands, final_preds, ground_truth, "S2-")
    s3_gt, s3_pred = _segment_gt_pred(s3_cands, final_preds, ground_truth, "S3-")
    s2_metrics = evaluate_macro_f05(s2_gt, s2_pred) if s2_gt else {}
    s3_metrics = evaluate_macro_f05(s3_gt, s3_pred) if s3_gt else {}

    # Singleton audit
    singleton_gt = {sid: set() for sid, truth in ground_truth.items() if len(truth) == 0}
    singleton_preds = {sid: final_preds.get(sid, set()) for sid in singleton_gt}
    singleton_metrics = evaluate_macro_f05(singleton_gt, singleton_preds)

    # Non-singleton audit
    nonsingleton_gt = {sid: truth for sid, truth in ground_truth.items() if len(truth) > 0}
    nonsingleton_preds = {sid: final_preds.get(sid, set()) for sid in nonsingleton_gt}
    nonsingleton_metrics = evaluate_macro_f05(nonsingleton_gt, nonsingleton_preds)

    global_best_metrics = [r for r in global_results if r["threshold"] == best_T_global][0]

    print("\n" + "=" * 90)
    print("FINAL VALIDATION EVALUATION SUMMARY (Phase 9 / v3)")
    print("=" * 90)
    print(f"Global Optimal Threshold T* = {best_T_global:.2f}")
    print(f"  Macro F0.5 = {best_f05_global:.4f}  (P = {global_best_metrics['macro_precision']:.4f}, R = {global_best_metrics['macro_recall']:.4f})")
    print("-" * 90)
    print(f"Singleton Confidence Gate G* = {best_gate:.2f}")
    print(f"  --> FINAL MACRO F0.5 = {final_metrics['macro_f05']:.4f}  (P = {final_metrics['macro_precision']:.4f}, R = {final_metrics['macro_recall']:.4f})")
    gate_gain = final_metrics['macro_f05'] - best_f05_global
    print(f"  --> GAIN FROM SINGLETON GATE: {gate_gain:+.4f} ({gate_gain*100:+.2f} pp)")
    print("-" * 90)
    print(f"Segment Audits (at T*={best_T_global:.2f}, G*={best_gate:.2f}):")
    print(f"  US    (30,000 S1): Macro F0.5 = {us_metrics['macro_f05']:.4f}  (P = {us_metrics['macro_precision']:.4f}, R = {us_metrics['macro_recall']:.4f})")
    print(f"  India (20,000 S1): Macro F0.5 = {india_metrics['macro_f05']:.4f}  (P = {india_metrics['macro_precision']:.4f}, R = {india_metrics['macro_recall']:.4f})")
    print(f"  S2 Targets:        Macro F0.5 = {s2_metrics.get('macro_f05', 0.0):.4f}")
    print(f"  S3 Targets:        Macro F0.5 = {s3_metrics.get('macro_f05', 0.0):.4f}")
    print(f"  Singletons:        Accuracy   = {singleton_metrics.get('singleton_accuracy', 0.0):.4f}  ({singleton_metrics.get('singleton_correct', 0):,} / {singleton_metrics.get('singleton_count', 0):,})")
    print(f"  Non-Singletons:    Macro F0.5 = {nonsingleton_metrics.get('macro_f05', 0.0):.4f}")
    print("-" * 90)
    print(f"Total Predicted Matches : {final_metrics['num_predicted_matches']:,}")
    print("=" * 90)

    # Save reports
    tuning_report = {
        "phase": "Phase 9 / v3: Global Macro F0.5 Threshold Calibration (Open-Set Compliant)",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "note": "Single global threshold used for all countries. Country used as model feature only, not for decision branching.",
        "global_calibration": {
            "best_threshold": best_T_global,
            "best_macro_f05": best_f05_global,
            "metrics": global_best_metrics,
        },
        "singleton_gate_calibration": {
            "best_gate": best_gate,
            "gate_sweep_results": {str(k): v for k, v in gate_results.items()},
            "final_macro_f05": final_metrics["macro_f05"],
            "final_metrics": final_metrics,
            "gate_gain_pp": round(gate_gain * 100, 2),
        },
        "segment_audits": {
            "us": us_metrics,
            "india": india_metrics,
            "s2_targets": s2_metrics,
            "s3_targets": s3_metrics,
            "singletons": singleton_metrics,
            "non_singletons": nonsingleton_metrics,
        },
        "sweeps": {
            "global": global_results,
        },
    }

    with open(TUNING_REPORT_FILE, "w", encoding="utf-8") as f:
        json.dump(tuning_report, f, indent=2)
    print(f"\nSaved tuning report to {TUNING_REPORT_FILE}")

    with open(ERROR_REPORT_FILE, "w", encoding="utf-8") as f:
        json.dump({
            "threshold": best_T_global,
            "singleton_gate": best_gate,
            "overall": final_metrics,
            "by_country": {"US": us_metrics, "India": india_metrics},
            "by_target_source": {"S2": s2_metrics, "S3": s3_metrics},
            "by_cardinality": {"singletons": singleton_metrics, "non_singletons": nonsingleton_metrics},
        }, f, indent=2)
    print(f"Saved error report to {ERROR_REPORT_FILE}")

    # Error samples (top FP/FN)
    prob_thresh = val_df["prob"] >= best_T_global
    if best_gate > 0:
        max_scores = val_df.groupby("source1_entity_id")["prob"].max()
        low_conf_s1 = set(max_scores[max_scores < best_gate].index)
        prob_thresh = prob_thresh & ~val_df["source1_entity_id"].isin(low_conf_s1)

    predicted_match = val_df[prob_thresh].copy()
    true_match = val_df[val_df["label"] == 1].copy()

    fp_df = predicted_match[predicted_match["label"] == 0].copy()
    fn_df = true_match[~(true_match["source1_entity_id"].isin(final_preds) &
                          true_match.apply(
                              lambda r: r["target_entity_id"] in final_preds.get(r["source1_entity_id"], set()),
                              axis=1
                          ))].copy()

    fp_df = fp_df.sort_values("prob", ascending=False).head(10)
    fn_df = fn_df.sort_values("prob", ascending=False).head(10)

    error_samples = {
        "threshold": best_T_global,
        "singleton_gate": best_gate,
        "top10_false_positives": fp_df[["source1_entity_id", "target_entity_id", "prob"]].to_dict(orient="records"),
        "top10_false_negatives": fn_df[["source1_entity_id", "target_entity_id", "prob"]].to_dict(orient="records"),
    }

    with open(ERROR_SAMPLES_FILE, "w", encoding="utf-8") as f:
        json.dump(error_samples, f, indent=2)
    print(f"Saved error samples to {ERROR_SAMPLES_FILE}")


if __name__ == "__main__":
    main()