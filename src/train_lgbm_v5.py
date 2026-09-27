"""
V5 Full 2M S1 LightGBM Pairwise Training Pipeline (Amazon ML Challenge 2026).

TRAINING SPECIFICATION FOR HPC (128 GB RAM / 32 Cores / GPU):
  - Training Entities: Full ~2.2M S1 entities from train_source1.tsv,
    with the 50,000 validation split strictly isolated.
  - Blocking Architecture: Union 5 + Adaptive TF-IDF Fallback (Passes X and Y) -> 16 passes.
  - Feature Architecture: 66 active pairwise features including hub signals,
    within-entity reciprocal ranking, and continuous TF-IDF scores/ranks/gaps.
  - Staged Memory Management:
      1. Blocking executes and writes train_candidate_pairs_2M.tsv
      2. Feature extraction generates train_pair_features_v4_2M.parquet
      3. DuckDB connection is strictly CLOSED and GC freed before loading the feature matrix
      4. LightGBM Dataset constructed with free_raw_data=True
  - LightGBM Parameters:
      num_leaves: 255
      learning_rate: 0.030
      max_depth: 12
      min_child_samples: 100
      reg_alpha: 0.20
      reg_lambda: 2.00
      scale_pos_weight: 1.0
      device: "cuda" (with automatic CPU fallback)
  - Monotonicity: Monotone constraints enforced on ranking, gap, and hub features.

Outputs:
  - configs/train_s1_ids_2M.parquet
  - outputs/train_candidate_pairs_2M.tsv
  - outputs/train_pair_features_v4_2M.parquet
  - models/lgbm_pairwise_v5.txt
  - models/lgbm_pairwise_v5.pkl
  - outputs/phase10_feature_importance.json
"""

import argparse
import json
import os
import re
import sys
import time
import pickle
from pathlib import Path
from typing import Any, Dict, List, Tuple

import duckdb
import lightgbm as lgb
import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq

SRC_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from normalize import (
    duckdb_clean_name_v4,
    duckdb_clean_addr_v4,
    duckdb_sorted_token_expr,
    register_duckdb_unidecode,
)
from blocking_v4 import run_blocking_v4
from features_v4 import generate_candidate_features_v4

DATA_DIR = PROJECT_ROOT / "dataset" / "train"
CONFIG_DIR = PROJECT_ROOT / "configs"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
MODELS_DIR = PROJECT_ROOT / "models"
CONFIG_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)

VAL_S1_FILE = CONFIG_DIR / "val_s1_ids.parquet"
TRAIN_S1_FILE = CONFIG_DIR / "train_s1_ids_2M.parquet"
VAL_FEATURES_FILE = OUTPUT_DIR / "val_pair_features_v4.parquet"
TRAIN_CANDIDATE_FILE = OUTPUT_DIR / "train_candidate_pairs_2M.tsv"
TRAIN_FEATURES_FILE = OUTPUT_DIR / "train_pair_features_v4_2M.parquet"
FEATURE_IMPORTANCE_FILE = OUTPUT_DIR / "phase10_feature_importance.json"
FEATURE_IMPORTANCE_V5_FILE = OUTPUT_DIR / "v5_feature_importance.json"
MODEL_TXT_FILE = MODELS_DIR / "lgbm_pairwise_v5.txt"
MODEL_PKL_FILE = MODELS_DIR / "lgbm_pairwise_v5.pkl"

DEFAULT_TRAIN_SAMPLE_SIZE = 2_200_000
TRAIN_SEED = 42

# Complete 66 Features for V5
FEATURE_COLS: List[str] = [
    # Provenance (17: 16 active passes + num_blocking_passes)
    "blocked_by_pass_c",
    "blocked_by_pass_s",
    "blocked_by_pass_e",
    "blocked_by_pass_f",
    "blocked_by_pass_h",
    "blocked_by_pass_i",
    "blocked_by_pass_j",
    "blocked_by_pass_m",
    "blocked_by_pass_p",
    "blocked_by_pass_q",
    "blocked_by_pass_r",
    "blocked_by_pass_u",
    "blocked_by_pass_v",
    "blocked_by_pass_w",
    "blocked_by_pass_x",
    "blocked_by_pass_y",
    "num_blocking_passes",

    # Metadata & Hubs (3)
    "cand_is_s2",
    "s1_cand_count_log",
    "target_fan_in_log",

    # TF-IDF Features (6)
    "tfidf_name_cosine",
    "tfidf_name_rank",
    "tfidf_name_gap",
    "tfidf_addr_cosine",
    "tfidf_addr_rank",
    "tfidf_addr_gap",

    # Name Similarity Features (17)
    "name_exact_match",
    "name_fuzz_ratio",
    "name_token_sort_ratio",
    "name_token_set_ratio",
    "name_partial_ratio",
    "name_jaro_winkler",
    "name_levenshtein_sim",
    "name_token_overlap_count",
    "name_token_jaccard",
    "name_token_dice",
    "name_char_3gram_jaccard",
    "name_len_diff",
    "name_len_ratio",
    "name_s1_len",
    "name_cand_len",
    "name_prefix_ratio",
    "shared_rare_token_count",

    # Address Similarity Features (16)
    "addr_exact_match",
    "addr_fuzz_ratio",
    "addr_token_sort_ratio",
    "addr_token_set_ratio",
    "addr_jaro_winkler",
    "addr_levenshtein_sim",
    "addr_token_overlap_count",
    "addr_token_jaccard",
    "addr_token_dice",
    "addr_char_3gram_jaccard",
    "addr_len_diff",
    "addr_len_ratio",
    "addr_s1_len",
    "addr_cand_len",
    "both_addr_present",
    "addr_house_number_match",

    # Within-Entity Relative & Learning-To-Rank Features (5)
    "delta_addr_sim_to_top1",
    "rank_addr_sim_in_s1",
    "ratio_to_second_best",
    "delta_name_sim_to_top1",
    "rank_name_sim_in_s1",

    # Bipartite Reciprocal Ranking & Stable Pair Features (2)
    "rank_s1_in_target",
    "is_mutual_top1",
]


def _build_monotone_constraints(feature_cols: List[str]) -> List[int]:
    """
    Build monotone constraints vector aligned with FEATURE_COLS:
      -1 : Monotonically decreasing risk feature (ranks, gaps, hub fan-in)
      +1 : Monotonically increasing signal feature (exact matches, mutual top-1, cosines, ratio)
       0 : Unconstrained
    """
    decreasing_cols = {
        "delta_addr_sim_to_top1", "rank_addr_sim_in_s1",
        "delta_name_sim_to_top1", "rank_name_sim_in_s1",
        "rank_s1_in_target", "target_fan_in_log",
        "tfidf_name_rank", "tfidf_name_gap",
        "tfidf_addr_rank", "tfidf_addr_gap",
    }
    increasing_cols = {
        "ratio_to_second_best", "is_mutual_top1",
        "name_exact_match", "addr_exact_match",
        "tfidf_name_cosine", "tfidf_addr_cosine",
    }
    constraints = []
    for col in feature_cols:
        if col in decreasing_cols:
            constraints.append(-1)
        elif col in increasing_cols:
            constraints.append(1)
        else:
            constraints.append(0)
    return constraints


LGBM_PARAMS: Dict[str, Any] = {
    "objective": "binary",
    "metric": "binary_logloss",
    "boosting_type": "gbdt",
    "learning_rate": 0.030,
    "num_leaves": 255,               # Rich capacity for 2M scale
    "max_depth": 12,
    "min_child_samples": 100,        # Regularization for large candidate count
    "feature_fraction": 0.75,
    "bagging_fraction": 0.80,
    "bagging_freq": 1,
    "reg_alpha": 0.20,               # L1 regularization
    "reg_lambda": 2.00,              # L2 regularization
    "scale_pos_weight": 1.0,
    "random_state": 42,
    "verbose": -1,
}


def get_or_create_train_split(
    con: duckdb.DuckDBPyConnection,
    sample_size: int = DEFAULT_TRAIN_SAMPLE_SIZE,
    seed: int = TRAIN_SEED,
    train_file: Path = TRAIN_S1_FILE
) -> int:
    """Creates training split of S1 entities strictly isolated from validation."""
    if train_file.exists():
        print(f"Loading existing training split from {train_file}...")
        con.execute(f"""
            CREATE OR REPLACE TABLE train_s1_ids AS
            SELECT entity_id FROM read_parquet('{train_file.as_posix()}');
        """)
        return con.execute("SELECT COUNT(*) FROM train_s1_ids").fetchone()[0]

    print(f"Generating full 2M S1 entity training split (sample_size={sample_size:,})...")
    con.execute(f"""
        CREATE OR REPLACE TABLE val_s1_ids AS
        SELECT entity_id FROM read_parquet('{VAL_S1_FILE.as_posix()}');

        CREATE OR REPLACE TABLE train_s1_ids AS
        SELECT entity_id
        FROM read_csv('{DATA_DIR / "train_source1.tsv"}', delim='\\t', header=True, all_varchar=True)
        WHERE entity_id NOT IN (SELECT entity_id FROM val_s1_ids);
    """)

    count = con.execute("SELECT COUNT(*) FROM train_s1_ids").fetchone()[0]
    arrow_tbl = con.execute("SELECT entity_id FROM train_s1_ids").arrow().read_all()
    pq.write_table(arrow_tbl, train_file)
    print(f"Saved {count:,} training S1 entity IDs to {train_file}.")
    return count


def train_lgbm_model(
    train_parquet: Path = TRAIN_FEATURES_FILE,
    val_parquet: Path = VAL_FEATURES_FILE,
    model_txt: Path = MODEL_TXT_FILE,
    model_pkl: Path = MODEL_PKL_FILE,
    importance_out: Path = FEATURE_IMPORTANCE_FILE,
    device: str = "auto",
    threads: int = 32,
    num_boost_round: int = 2500,
    early_stopping_rounds: int = 50,
) -> lgb.Booster:
    """Train LightGBM pairwise ranking model on extracted features."""
    if not train_parquet.exists():
        raise FileNotFoundError(f"Training features parquet not found: {train_parquet}")
    if not val_parquet.exists():
        raise FileNotFoundError(f"Validation features parquet not found: {val_parquet}")

    print("=" * 90)
    print(f"TRAINING LIGHTGBM V5 (66 FEATURES, NUM_LEAVES=255, DEVICE={device.upper()})")
    print("=" * 90)

    # Detect device
    params = dict(LGBM_PARAMS)
    params["n_jobs"] = threads
    if device in ("cuda", "gpu"):
        try:
            test_data = lgb.Dataset(np.zeros((10, 2)), label=np.zeros(10))
            lgb.train({"device": "cuda", "verbose": -1}, test_data, num_boost_round=1)
            params["device"] = "cuda"
            print("  [DEVICE] CUDA GPU verified and enabled for LightGBM.")
        except Exception as e:
            params["device"] = "cpu"
            print(f"  [DEVICE WARNING] CUDA GPU requested but failed to initialize ({e}). Gracefully falling back to CPU ({threads} threads).")
    elif device == "auto":
        try:
            test_data = lgb.Dataset(np.zeros((10, 2)), label=np.zeros(10))
            lgb.train({"device": "cuda", "verbose": -1}, test_data, num_boost_round=1)
            params["device"] = "cuda"
            print("  [DEVICE] CUDA GPU detected and enabled for LightGBM.")
        except Exception:
            params["device"] = "cpu"
            print(f"  [DEVICE] CUDA GPU not available or not compiled in LightGBM; falling back to CPU ({threads} threads).")
    else:
        params["device"] = "cpu"

    # Add Monotonic constraints
    monotone = _build_monotone_constraints(FEATURE_COLS)
    params["monotone_constraints"] = monotone
    print(f"  Enforcing {sum(1 for m in monotone if m != 0)} monotonic constraints across {len(FEATURE_COLS)} features.")

    # Load Train Data
    print(f"\nLoading training dataset from {train_parquet}...")
    t0 = time.time()
    train_df = pl.read_parquet(train_parquet)
    available_cols = [c for c in FEATURE_COLS if c in train_df.columns]
    if len(available_cols) < len(FEATURE_COLS):
        missing = set(FEATURE_COLS) - set(available_cols)
        print(f"  [WARN] Missing features in train parquet: {missing}")

    X_train = train_df.select(available_cols).to_numpy()
    y_train = train_df["label"].to_numpy()
    print(f"  Loaded {len(train_df):,} training rows in {time.time()-t0:.1f}s.")
    del train_df
    import gc
    gc.collect()

    # Load Val Data
    print(f"Loading validation dataset from {val_parquet}...")
    t0 = time.time()
    val_df = pl.read_parquet(val_parquet)
    X_val = val_df.select(available_cols).to_numpy()
    y_val = val_df["label"].to_numpy()
    print(f"  Loaded {len(val_df):,} validation rows in {time.time()-t0:.1f}s.")
    del val_df
    gc.collect()

    # Datasets
    trn_data = lgb.Dataset(X_train, label=y_train, feature_name=available_cols, free_raw_data=True)
    val_data = lgb.Dataset(X_val, label=y_val, feature_name=available_cols, reference=trn_data, free_raw_data=True)

    print(f"\nStarting LightGBM training (max rounds={num_boost_round}, early stopping={early_stopping_rounds})...")
    t0 = time.time()
    callbacks = [
        lgb.early_stopping(stopping_rounds=early_stopping_rounds, verbose=True),
        lgb.log_evaluation(period=50),
    ]

    booster = lgb.train(
        params,
        trn_data,
        num_boost_round=num_boost_round,
        valid_sets=[trn_data, val_data],
        valid_names=["train", "val"],
        callbacks=callbacks,
    )
    train_time = time.time() - t0
    print(f"\nLightGBM training completed in {train_time:.1f}s. Best iteration: {booster.best_iteration}")

    # Save artifacts
    print(f"Saving model artifacts to {model_txt} and {model_pkl}...")
    model_txt.parent.mkdir(parents=True, exist_ok=True)
    model_pkl.parent.mkdir(parents=True, exist_ok=True)
    booster.save_model(str(model_txt))
    with open(model_pkl, "wb") as f:
        pickle.dump(booster, f)

    # Feature Importance
    importance_gain = booster.feature_importance(importance_type="gain")
    importance_split = booster.feature_importance(importance_type="split")
    importance_dict = {
        name: {
            "gain": round(float(gain), 2),
            "split": int(split),
        }
        for name, gain, split in zip(available_cols, importance_gain, importance_split)
    }
    sorted_importance = dict(sorted(importance_dict.items(), key=lambda x: x[1]["gain"], reverse=True))

    importance_out.parent.mkdir(parents=True, exist_ok=True)
    for path in {importance_out, FEATURE_IMPORTANCE_FILE, FEATURE_IMPORTANCE_V5_FILE}:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(sorted_importance, f, indent=2)

    print(f"Feature importance saved to {importance_out}")
    print("\nTop 20 Features by Information Gain:")
    for rank, (feat, metrics) in enumerate(list(sorted_importance.items())[:20], 1):
        print(f"  {rank:2d}. {feat:30s} : Gain = {metrics['gain']:12,f} (Splits = {metrics['split']:,})")

    return booster


def main():
    parser = argparse.ArgumentParser(description="Train V5 Full 2M S1 LightGBM Model (Amazon ML Challenge 2026)")
    parser.add_argument("--sample-size", type=int, default=DEFAULT_TRAIN_SAMPLE_SIZE, help="Number of S1 entities to train on (default 2.2M)")
    parser.add_argument("--threads", type=int, default=32, help="CPU threads for DuckDB and LightGBM")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"], help="Training hardware device")
    parser.add_argument("--rounds", type=int, default=2500, help="Maximum boosting iterations")
    parser.add_argument("--train-parquet", type=Path, default=TRAIN_FEATURES_FILE, help="Path to training features parquet")
    parser.add_argument("--val-parquet", type=Path, default=VAL_FEATURES_FILE, help="Path to validation features parquet")
    parser.add_argument("--model-out", type=Path, default=MODEL_TXT_FILE, help="Path to output model txt")
    parser.add_argument("--model-pkl", type=Path, default=MODEL_PKL_FILE, help="Path to output model pkl")
    parser.add_argument("--importance-out", type=Path, default=FEATURE_IMPORTANCE_FILE, help="Path to output importance json")
    parser.add_argument("--dry-run", action="store_true", help="Prepare split and verify configuration without executing full training")
    parser.add_argument("--force", action="store_true", help="Bypass low-RAM preflight abort check")
    args = parser.parse_args()

    # Preflight System RAM check
    import psutil
    vm = psutil.virtual_memory()
    total_ram_gb = vm.total / (1024 ** 3)
    avail_ram_gb = vm.available / (1024 ** 3)

    print("=" * 90)
    print("V5 FULL 2M LIGHTGBM TRAINING PIPELINE")
    print(f"Target Scale: {args.sample_size:,} S1 entities")
    print(f"Threads     : {args.threads}")
    print(f"Device      : {args.device}")
    print(f"System RAM  : {total_ram_gb:.1f} GB total ({avail_ram_gb:.1f} GB available)")
    print(f"Dry Run     : {args.dry_run}")
    print("=" * 90)

    # Active Laptop Crash Protection
    if total_ram_gb < 32.0 and args.sample_size > 60_000 and not args.force and not args.dry_run:
        print(f"\n[RAM SAFETY ABORT] Detected only {total_ram_gb:.1f} GB total system RAM.")
        print(f"Training on {args.sample_size:,} S1 entities produces ~19.5M+ candidate pairs,")
        print("which requires at least 48 GB RAM during model training to avoid OS freezing / OOM crashes.")
        print("\n=> If running on this local laptop for testing, use: --sample-size 50000.")
        print("=> If running on your 128 GB HPC cluster, this check passes automatically.")
        print("=> To override and force run anyway, add: --force.")
        sys.exit(1)

    con = duckdb.connect()
    con.execute(f"PRAGMA threads={args.threads};")
    duckdb_ram_limit = min(int(total_ram_gb * 0.75), 90)
    con.execute(f"PRAGMA max_memory='{duckdb_ram_limit}GB';")
    register_duckdb_unidecode(con)

    # 1. Prepare 2M training split
    train_count = get_or_create_train_split(con, sample_size=args.sample_size)
    print(f"Training split ready with {train_count:,} S1 entities.")

    if args.dry_run:
        print("\n[DRY RUN] Architecture and splits verified successfully. Exiting without training.")
        con.close()
        return

    # 2. Check and generate validation features if needed
    val_cand_file = OUTPUT_DIR / "val_candidate_pairs_v5.tsv"
    needs_val_regen = False
    if not args.val_parquet.exists():
        needs_val_regen = True
    else:
        try:
            sample_val = pl.read_parquet(args.val_parquet, n_rows=1)
            if not all(col in sample_val.columns for col in FEATURE_COLS):
                print(f"\n[PIPELINE] Validation features {args.val_parquet} has older schema (missing cols). Regenerating...")
                needs_val_regen = True
        except Exception:
            needs_val_regen = True

    if needs_val_regen:
        if not val_cand_file.exists():
            print(f"\n[PIPELINE] Validation candidates {val_cand_file} not found. Running V5 blocking on validation...")
            run_blocking_v4(
                s1_file=VAL_S1_FILE,
                output_tsv=val_cand_file,
                threads=args.threads,
            )
        print(f"\n[PIPELINE] Generating 66 features for {args.val_parquet}...")
        generate_candidate_features_v4(
            candidate_file=val_cand_file,
            s1_id_file=VAL_S1_FILE,
            output_parquet=args.val_parquet,
            threads=args.threads,
        )

    # 3. Check and generate training candidates if needed
    if not args.train_parquet.exists():
        if not TRAIN_CANDIDATE_FILE.exists():
            print(f"\n[PIPELINE] Training candidates {TRAIN_CANDIDATE_FILE} not found.")
            print(f"[PIPELINE] Running V5 blocking on {train_count:,} training entities...")
            run_blocking_v4(
                s1_file=TRAIN_S1_FILE,
                output_tsv=TRAIN_CANDIDATE_FILE,
                threads=args.threads,
            )

        print(f"\n[PIPELINE] Training features {args.train_parquet} not found.")
        print(f"[PIPELINE] Computing 66 features on {TRAIN_CANDIDATE_FILE}...")
        generate_candidate_features_v4(
            candidate_file=TRAIN_CANDIDATE_FILE,
            s1_id_file=TRAIN_S1_FILE,
            output_parquet=args.train_parquet,
            threads=args.threads,
        )

    # Staged Memory: Close DuckDB connection before training to free RAM buffers
    print("\n[MEMORY STAGING] Closing DuckDB connection to release all memory buffers...")
    con.close()
    del con
    import gc
    gc.collect()

    # 4. Train V5 model
    train_lgbm_model(
        train_parquet=args.train_parquet,
        val_parquet=args.val_parquet,
        model_txt=args.model_out,
        model_pkl=args.model_pkl,
        importance_out=args.importance_out,
        device=args.device,
        threads=args.threads,
        num_boost_round=args.rounds,
    )


if __name__ == "__main__":
    main()
