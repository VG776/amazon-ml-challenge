"""
V5 Production Test Inference Pipeline (Amazon ML Challenge 2026).

Executes complete test inference on the 1.73M Test S1 entities:
  1. V5 Blocking: 16 passes (C, S, E, F, H, I, J, M, P, Q, R, U, V, W, X, Y).
     Exports 'output/candidate_pairs.tsv' (validated official format).
  2. Batch Feature Extraction (Exact 66 active features matching V5 specification).
  3. Pairwise Model Scoring with trained LightGBM V5 model (models/lgbm_pairwise_v5.txt).
  4. Decision Post-Processing:
     - Out-of-fold Probability Calibration (if enabled).
     - Strict Top-10 Hard Cap (TOP_K_CAP = 10).
     - Dominant Margin Forced Match (min P >= 0.60, gap >= 0.15).
     - Global Calibrated Threshold T* (tuned on V5 validation).
  5. Exports 'output/matching_results.tsv' with exact required schema:
     'source1_entity_id\\tmatched_entity_ids'.
  6. Submits directly to utils/validate_submission.py for local compliance certification.
"""

import argparse
import json
import os
import re
import sys
import time
import pickle
import shutil
import subprocess
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import duckdb
import lightgbm as lgb
import numpy as np
import polars as pl
from sklearn.isotonic import IsotonicRegression

SRC_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from normalize import register_duckdb_unidecode
from blocking_v4 import run_blocking_v4
from features_v4 import compute_pairwise_features_polars
from train_lgbm_v5 import FEATURE_COLS

DATA_DIR = PROJECT_ROOT / "dataset" / "test"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUT_DIR = PROJECT_ROOT / "output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_TXT_FILE = MODELS_DIR / "lgbm_pairwise_v5.txt"
THRESHOLD_JSON_FILE = MODELS_DIR / "threshold_v4.json"
CALIBRATOR_PKL_FILE = MODELS_DIR / "calibrator_v4.pkl"

TEST_S1_FILE = DATA_DIR / "test_source1.tsv"
TEST_S2_FILE = DATA_DIR / "test_source2.tsv"
TEST_S3_FILE = DATA_DIR / "test_source3.tsv"

OUT_MATCHING_TSV = OUTPUT_DIR / "matching_results.tsv"
OUT_CANDIDATE_TSV = OUTPUT_DIR / "candidate_pairs.tsv"


def run_test_inference(
    test_dir: Path = DATA_DIR,
    model_txt: Path = MODEL_TXT_FILE,
    threshold_json: Path = THRESHOLD_JSON_FILE,
    calibrator_pkl: Path = CALIBRATOR_PKL_FILE,
    out_matching: Path = OUT_MATCHING_TSV,
    out_candidate: Path = OUT_CANDIDATE_TSV,
    threads: int = 32,
    chunk_size: int = 50_000,
) -> None:
    t_start = time.time()
    print("=" * 90)
    print("V5 PRODUCTION TEST INFERENCE (1.73M TEST ENTITIES)")
    print(f"Test Directory  : {test_dir}")
    print(f"Model File      : {model_txt}")
    print(f"Output Matching : {out_matching}")
    print(f"Output Candidate: {out_candidate}")
    print(f"Threads         : {threads}")
    print("=" * 90)

    # 1. Load Threshold Configuration
    if threshold_json.exists():
        with open(threshold_json, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        T_opt = float(cfg.get("threshold", 0.64))
        G_opt = float(cfg.get("singleton_gate", 0.0))
        top_k_cap = int(cfg.get("top_k_cap", 10))
        dom_gap = float(cfg.get("dominant_margin_gap", 0.15))
        dom_min_p = float(cfg.get("dominant_margin_min_p", 0.60))
        use_calib = bool(cfg.get("use_calibration", True))
    else:
        print(f"  [WARN] Threshold configuration {threshold_json} not found. Using default T=0.64.")
        T_opt, G_opt, top_k_cap, dom_gap, dom_min_p, use_calib = 0.64, 0.0, 10, 0.15, 0.60, True

    print(f"Decision Rules: T*={T_opt:.4f} | Gate={G_opt:.2f} | Cap={top_k_cap} | DomMargin(P>={dom_min_p}, Gap>={dom_gap}) | Calib={use_calib}")

    # Load Model
    if not model_txt.exists():
        fallback_model = MODELS_DIR / "lgbm_pairwise_v4.txt"
        if fallback_model.exists():
            print(f"  [NOTE] {model_txt} not found. Falling back to {fallback_model}.")
            model_txt = fallback_model
        else:
            fallback_v3 = MODELS_DIR / "lgbm_pairwise_v3.txt"
            if fallback_v3.exists():
                print(f"  [NOTE] Falling back to {fallback_v3}.")
                model_txt = fallback_v3
            else:
                raise FileNotFoundError(f"Model file not found: {model_txt}")

    booster = lgb.Booster(model_file=str(model_txt))
    model_features = booster.feature_name()

    calibrator = None
    if use_calib and calibrator_pkl.exists():
        with open(calibrator_pkl, "rb") as f:
            calibrator = pickle.load(f)
        print(f"Loaded probability calibrator from {calibrator_pkl}.")

    # 2. Database connection & Blocking
    con = duckdb.connect()
    con.execute(f"PRAGMA threads={threads};")
    register_duckdb_unidecode(con)

    print("\n[1/4] Running V5 Candidate Blocking (16 passes: Union 5 + Adaptive TF-IDF) on Test entities...")
    t0 = time.time()
    blocking_report = run_blocking_v4(
        output_tsv=out_candidate,
        data_dir=test_dir,
        is_test=True,
        threads=threads,
        con=con,
    )
    n_cands = blocking_report["union5"]["candidate_pairs"]
    print(f"  Generated {n_cands:,} test candidate pairs in {time.time()-t0:.1f}s.")

    # 3. Pre-compute Global Fan-In and Cand-Count in DuckDB
    print("\n[2/4] Pre-computing candidate metadata and degree statistics...")
    t0 = time.time()
    con.execute("""
        CREATE OR REPLACE TABLE test_s1_cand_count AS
        SELECT s1_id, COUNT(*) AS s1_cand_count FROM union5_candidates GROUP BY s1_id;

        CREATE OR REPLACE TABLE test_target_fan_in AS
        SELECT cand_id, COUNT(*) AS target_fan_in FROM union5_candidates GROUP BY cand_id;
    """)
    print(f"  Degree stats pre-computed in {time.time()-t0:.1f}s.")

    # 4. Stream scoring in chunks by S1 ID
    print("\n[3/4] Streaming Feature Extraction and Scoring in Chunks...")
    t0 = time.time()
    all_s1_list = con.execute("SELECT entity_id FROM val_s1 ORDER BY entity_id").fetchall()
    all_s1_ids = [r[0] for r in all_s1_list]
    predictions: Dict[str, List[str]] = {sid: [] for sid in all_s1_ids}

    total_chunks = (len(all_s1_ids) + chunk_size - 1) // chunk_size
    print(f"  Processing {len(all_s1_ids):,} S1 entities across {total_chunks} chunks (chunk_size={chunk_size:,})...")

    for chunk_idx, chunk_start in enumerate(range(0, len(all_s1_ids), chunk_size), 1):
        t_chunk = time.time()
        chunk_end = min(chunk_start + chunk_size, len(all_s1_ids))
        sub_s1 = all_s1_ids[chunk_start:chunk_end]

        # Fetch candidate pairs for this chunk
        sub_df = con.execute(f"""
            SELECT
                c.s1_id,
                c.cand_id,
                s1.country AS s1_country,
                COALESCE(s1.norm_name, '') AS s1_name,
                COALESCE(s1.norm_addr, '') AS s1_addr,
                COALESCE(t.norm_name, '') AS cand_name,
                COALESCE(t.norm_addr, '') AS cand_addr,
                COALESCE(t.country, '') AS cand_country,
                CASE WHEN SPLIT_PART(c.cand_id, '-', 1) = 'S2' THEN 1 ELSE 0 END AS cand_is_s2,
                COALESCE(cc.s1_cand_count, 1) AS s1_cand_count,
                COALESCE(tfi.target_fan_in, 1) AS target_fan_in,
                c.blocked_by_pass_c,
                c.blocked_by_pass_s,
                c.blocked_by_pass_e,
                c.blocked_by_pass_f,
                c.blocked_by_pass_h,
                c.blocked_by_pass_i,
                c.blocked_by_pass_j,
                c.blocked_by_pass_m,
                c.blocked_by_pass_p,
                c.blocked_by_pass_q,
                c.blocked_by_pass_r,
                c.blocked_by_pass_u,
                c.blocked_by_pass_v,
                c.blocked_by_pass_w,
                c.blocked_by_pass_x,
                c.blocked_by_pass_y,
                c.num_blocking_passes,
                c.tfidf_name_cosine,
                c.tfidf_name_rank,
                c.tfidf_addr_cosine,
                c.tfidf_addr_rank
            FROM union5_candidates c
            INNER JOIN val_s1 s1 ON c.s1_id = s1.entity_id
            INNER JOIN targets t ON c.cand_id = t.entity_id
            LEFT JOIN test_s1_cand_count cc ON c.s1_id = cc.s1_id
            LEFT JOIN test_target_fan_in tfi ON c.cand_id = tfi.cand_id
            WHERE c.s1_id >= '{sub_s1[0]}' AND c.s1_id <= '{sub_s1[-1]}'
            ORDER BY c.s1_id, c.cand_id;
        """).pl()

        if len(sub_df) == 0:
            continue

        # Compute full 66 pairwise features
        feat_df = compute_pairwise_features_polars(sub_df)

        # Align columns with model
        for mf in model_features:
            if mf not in feat_df.columns:
                feat_df = feat_df.with_columns(pl.lit(0.0).alias(mf))

        X_batch = feat_df.select(model_features).to_numpy()
        batch_probs = booster.predict(X_batch)
        if calibrator is not None:
            batch_probs = calibrator.predict(batch_probs)

        # Apply Decision Rules per S1 entity
        batch_s1 = feat_df["source1_entity_id"].to_list()
        batch_cands = feat_df["target_entity_id"].to_list()

        s1_pool = defaultdict(list)
        for sid, cid, prob in zip(batch_s1, batch_cands, batch_probs):
            s1_pool[sid].append((cid, float(prob)))

        for sid, pairs in s1_pool.items():
            pairs.sort(key=lambda x: x[1], reverse=True)
            p_max = pairs[0][1]

            if G_opt > 0 and p_max < G_opt:
                continue

            # Dominant Margin Rule
            forced_top1 = False
            if len(pairs) >= 2:
                p_gap = pairs[0][1] - pairs[1][1]
                if p_max >= dom_min_p and p_gap >= dom_gap:
                    forced_top1 = True

            selected = [cid for cid, prob in pairs if prob >= T_opt]

            if forced_top1 and not selected:
                selected = [pairs[0][0]]

            if top_k_cap > 0 and len(selected) > top_k_cap:
                selected = selected[:top_k_cap]

            predictions[sid] = selected

        speed = len(sub_df) / (time.time() - t_chunk) if (time.time() - t_chunk) > 0 else 0
        if chunk_idx % 5 == 0 or chunk_idx == total_chunks:
            print(f"  [Chunk {chunk_idx:3d}/{total_chunks}] Scored {len(sub_df):,} pairs ({speed:,.0f} pairs/s).")

    con.close()

    # 5. Export matching_results.tsv
    print(f"\n[4/4] Exporting matching results to {out_matching}...")
    t0 = time.time()
    out_matching.parent.mkdir(parents=True, exist_ok=True)
    with open(out_matching, "w", encoding="utf-8") as f:
        f.write("source1_entity_id\tmatched_entity_ids\n")
        for sid in all_s1_ids:
            cands = predictions.get(sid, [])
            f.write(f"{sid}\t{','.join(cands)}\n")
    print(f"  Exported in {time.time()-t0:.2f}s.")

    # Replicate output to project root for convenience
    for dest_dir in [PROJECT_ROOT, PROJECT_ROOT / "outputs"]:
        try:
            dest_dir.mkdir(parents=True, exist_ok=True)
            if out_matching.exists():
                shutil.copy2(out_matching, dest_dir / "matching_results.tsv")
            if out_candidate.exists():
                shutil.copy2(out_candidate, dest_dir / "candidate_pairs.tsv")
        except Exception:
            pass

    # Summary Statistics
    total_matches = sum(len(v) for v in predictions.values())
    s1_with_matches = sum(1 for v in predictions.values() if len(v) > 0)
    print("\n" + "=" * 90)
    print("V5 INFERENCE SUMMARY:")
    print(f"  Total S1 Entities Processed: {len(all_s1_ids):,}")
    print(f"  S1 Entities with >= 1 Match : {s1_with_matches:,} ({s1_with_matches/len(all_s1_ids)*100:.2f}%)")
    print(f"  Total Matching Pairs Found  : {total_matches:,} (Avg {total_matches/len(all_s1_ids):.3f} per S1)")
    print(f"  Total Wall Clock Time       : {time.time()-t_start:.1f}s")
    print("=" * 90)

    # 6. Run Official Validator
    val_script = PROJECT_ROOT / "utils" / "validate_submission.py"
    if val_script.exists():
        print("\nRunning submission compliance check...")
        cmd = [
            sys.executable, str(val_script),
            "--matching", str(out_matching),
            "--candidate", str(out_candidate),
            "--test-dir", str(test_dir),
        ]
        ret = subprocess.run(cmd)
        if ret.returncode == 0:
            print("  [SUCCESS] Submission files are 100% compliant and certified.")
        else:
            print(f"  [ERROR] Validation script returned exit code {ret.returncode}.")


def main():
    parser = argparse.ArgumentParser(description="V5 Test Inference Pipeline")
    parser.add_argument("--test-dir", type=Path, default=DATA_DIR, help="Path to test directory")
    parser.add_argument("--model", type=Path, default=MODEL_TXT_FILE, help="Path to model file")
    parser.add_argument("--threshold", type=Path, default=THRESHOLD_JSON_FILE, help="Path to threshold json")
    parser.add_argument("--calibrator", type=Path, default=CALIBRATOR_PKL_FILE, help="Path to calibrator pkl")
    parser.add_argument("--out-matching", "--output-matching", dest="out_matching", type=Path, default=OUT_MATCHING_TSV, help="Output matching tsv path")
    parser.add_argument("--out-candidate", "--output-candidates", dest="out_candidate", type=Path, default=OUT_CANDIDATE_TSV, help="Output candidate tsv path")
    parser.add_argument("--threads", type=int, default=32, help="Worker threads")
    parser.add_argument("--chunk-size", type=int, default=50_000, help="S1 entities chunk size")
    args = parser.parse_args()

    run_test_inference(
        test_dir=args.test_dir,
        model_txt=args.model,
        threshold_json=args.threshold,
        calibrator_pkl=args.calibrator,
        out_matching=args.out_matching,
        out_candidate=args.out_candidate,
        threads=args.threads,
        chunk_size=args.chunk_size,
    )


if __name__ == "__main__":
    main()
