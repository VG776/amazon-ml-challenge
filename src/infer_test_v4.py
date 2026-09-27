"""
Phase 10 / V4: End-to-End Production Test Inference Pipeline (Amazon ML Challenge 2026).

Executes complete test inference on the 1.73M Test S1 entities:
  1. Union 5 Blocking (14 passes: C, S, E, F, H, I, J, M, P, Q, R, U, V, W).
     Exports 'output/candidate_pairs.tsv' (validated format).
  2. Batch Feature Extraction (Exact 58 active features matching V4 specification).
  3. Pairwise Model Scoring with trained LightGBM V4 model.
  4. Decision Post-Processing:
     - Out-of-fold Probability Calibration (if enabled).
     - Strict Top-10 Hard Cap (TOP_K_CAP = 10).
     - Dominant Margin Forced Match (min P >= 0.60, gap >= 0.15).
     - Global Calibrated Threshold T* (default 0.64).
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
from train_lgbm_v4 import FEATURE_COLS

DATA_DIR = PROJECT_ROOT / "dataset" / "test"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUT_DIR = PROJECT_ROOT / "output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_TXT_FILE = MODELS_DIR / "lgbm_pairwise_v4.txt"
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
    out_matching: Path = OUT_MATCHING_TSV,
    out_candidate: Path = OUT_CANDIDATE_TSV,
    threads: int = 32,
    chunk_size: int = 50_000,
) -> None:
    t_start = time.time()
    print("=" * 90)
    print("V4 PRODUCTION TEST INFERENCE (1.73M TEST ENTITIES)")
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
        fallback_model = MODELS_DIR / "lgbm_pairwise_v3.txt"
        if fallback_model.exists():
            print(f"  [NOTE] {model_txt} not found. Falling back to {fallback_model}.")
            model_txt = fallback_model
        else:
            raise FileNotFoundError(f"Model file not found: {model_txt}")

    booster = lgb.Booster(model_file=str(model_txt))
    model_features = booster.feature_name()

    calibrator = None
    if use_calib and CALIBRATOR_PKL_FILE.exists():
        with open(CALIBRATOR_PKL_FILE, "rb") as f:
            calibrator = pickle.load(f)
        print("Loaded probability calibrator from models/calibrator_v4.pkl.")

    # 2. Database connection & Blocking
    con = duckdb.connect()
    con.execute(f"PRAGMA threads={threads};")
    register_duckdb_unidecode(con)

    print("\n[1/4] Running Union 5 Candidate Blocking passes on Test entities...")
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
                c.num_blocking_passes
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

        # Compute full 58 pairwise features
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

        for sid, c_prob_list in s1_pool.items():
            c_prob_list.sort(key=lambda x: x[1], reverse=True)
            max_p = c_prob_list[0][1]

            if G_opt > 0.0 and max_p < G_opt:
                continue

            c_prob_list = c_prob_list[:top_k_cap]
            matched = []
            for cid, p in c_prob_list:
                if p >= T_opt:
                    matched.append(cid)

            # Dominant margin rule
            if max_p >= dom_min_p and (len(c_prob_list) == 1 or (max_p - c_prob_list[1][1]) >= dom_gap):
                top1_cid = c_prob_list[0][0]
                if top1_cid not in matched:
                    matched.append(top1_cid)

            if matched:
                predictions[sid] = matched[:top_k_cap]

        print(f"    Chunk [{chunk_idx}/{total_chunks}] ({len(sub_s1):,} S1s, {len(sub_df):,} pairs) processed in {time.time()-t_chunk:.1f}s.")

    print(f"  All scoring completed in {time.time()-t0:.1f}s.")

    # 5. Export matching_results.tsv
    print(f"\n[4/4] Exporting matching results to {out_matching}...")
    t0 = time.time()
    with open(out_matching, "w", encoding="utf-8") as f:
        f.write("source1_entity_id\tmatched_entity_ids\n")
        for sid in all_s1_ids:
            cands = predictions.get(sid, [])
            cand_str = ",".join(cands)
            f.write(f"{sid}\t{cand_str}\n")

    mb = os.path.getsize(out_matching) / (1024 * 1024)
    print(f"  Exported {len(all_s1_ids):,} entities in {time.time()-t0:.1f}s ({mb:.2f} MB).")

    # Also replicate to outputs/ and PROJECT_ROOT for compatibility
    for dest_dir in [PROJECT_ROOT / "outputs", PROJECT_ROOT]:
        try:
            dest_dir.mkdir(parents=True, exist_ok=True)
            import shutil
            shutil.copy2(out_matching, dest_dir / "matching_results.tsv")
            shutil.copy2(out_candidate, dest_dir / "candidate_pairs.tsv")
            print(f"  Replicated matching & candidate files to {dest_dir}")
        except Exception as e:
            print(f"  Warning replicating to {dest_dir}: {e}")

    # 6. Validate with validator script
    print("\nRunning Submission Validator...")
    val_script = PROJECT_ROOT / "utils" / "validate_submission.py"
    if val_script.exists():
        cmd = [
            sys.executable, str(val_script),
            "--matching", str(out_matching),
            "--candidate", str(out_candidate),
            "--test-dir", str(test_dir),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        print(res.stdout)
        if res.stderr:
            print("Stderr:", res.stderr)
        if res.returncode == 0:
            print(">>> VALIDATION CERTIFIED: SUBMISSION IS 100% READY FOR LEADERBOARD <<<")
        else:
            print(">>> VALIDATION WARNINGS/ERRORS DETECTED <<<")

    print(f"\nTEST INFERENCE COMPLETED ({time.time()-t_start:.1f}s total)")


def main():
    parser = argparse.ArgumentParser(description="Run Production Test Inference V4 (Amazon ML Challenge 2026)")
    parser.add_argument("--test-dir", type=str, default=str(DATA_DIR), help="Path to dataset/test directory")
    parser.add_argument("--threads", type=int, default=32, help="CPU threads for DuckDB and parallel scoring")
    parser.add_argument("--chunk-size", type=int, default=50_000, help="S1 chunk size for streaming inference")
    args = parser.parse_args()

    run_test_inference(
        test_dir=Path(args.test_dir),
        threads=args.threads,
        chunk_size=args.chunk_size,
    )


if __name__ == "__main__":
    main()
