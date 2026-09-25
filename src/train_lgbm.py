"""
Phase 6: Pairwise LightGBM Training for Amazon ML Challenge 2026.

Pipeline:
  1. Load or create a disjoint training S1 split (50k entities, seed=123).
  2. Run blocking (Union 1: C+D+E+F) over training S1 entities.
  3. Extract pairwise features (reusing src/features.py helpers).
  4. Train a LightGBM binary classifier with S1-level 90/10 internal split
     (early stopping on binary_logloss, never touching the 50k held-out val set).
  5. Save model artifacts to models/.
  6. Save feature importance to outputs/phase6_feature_importance.json.

Usage:
    python3 src/train_lgbm.py
"""

import json
import os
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
from rapidfuzz import fuzz
from rapidfuzz.distance import JaroWinkler, Levenshtein

SRC_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from normalize import duckdb_clean_name_v1, duckdb_clean_addr_v1, duckdb_sorted_token_expr
from features import compute_token_and_ngram_stats

DATA_DIR = PROJECT_ROOT / "dataset" / "train"
CONFIG_DIR = PROJECT_ROOT / "configs"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
MODELS_DIR = PROJECT_ROOT / "models"
CONFIG_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)

VAL_S1_FILE = CONFIG_DIR / "val_s1_ids.parquet"
TRAIN_S1_FILE = CONFIG_DIR / "train_s1_ids.parquet"
TRAIN_FEATURES_FILE = OUTPUT_DIR / "train_pair_features.parquet"
FEATURE_IMPORTANCE_FILE = OUTPUT_DIR / "phase6_feature_importance.json"
MODEL_TXT_FILE = MODELS_DIR / "lgbm_pairwise.txt"
MODEL_PKL_FILE = MODELS_DIR / "lgbm_pairwise.pkl"

TRAIN_SAMPLE_SIZE = 50_000
TRAIN_SEED = 123

# Stopwords for rare-token pass (must match features.py)
STOPWORDS_SQL = (
    "('ltd', 'pvt', 'inc', 'corp', 'llc', 'pllc', 'llp', 'co', 'the', 'and', "
    "'for', 'of', 'in', 'group', 'center', 'care', 'clinic', 'services', "
    "'solutions', 'associates', 'holdings', 'partners', 'enterprises', "
    "'international', 'management', 'consulting', 'technologies', 'consultants', "
    "'industries', 'india', 'us', 'private', 'limited', 'corporation', "
    "'incorporated', 'company', 'pub', 'dr', 'mr', 'st', 'rd', 'ave', "
    "'at', 'by', 'on')"
)

FEATURE_COLS: List[str] = [
    # Name features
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
    "name_s1_is_missing",
    "name_cand_is_missing",
    # Address features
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
    "addr_s1_is_missing",
    "addr_cand_is_missing",
    "both_addr_present",
    # Blocking metadata
    "blocked_by_pass_c",
    "blocked_by_pass_d",
    "blocked_by_pass_e",
    "blocked_by_pass_f",
    "num_blocking_passes",
    "same_country",
    "cand_is_s2",
]

LGBM_PARAMS: Dict[str, Any] = {
    "objective": "binary",
    "metric": "binary_logloss",
    "boosting_type": "gbdt",
    "learning_rate": 0.05,
    "num_leaves": 63,
    "max_depth": -1,
    "min_child_samples": 50,
    "feature_fraction": 0.85,
    "bagging_fraction": 0.85,
    "bagging_freq": 1,
    "scale_pos_weight": 1.0,  # Unweighted — F0.5 is precision-heavy, avoid inflating positives
    "random_state": 42,
    "n_jobs": 8,
    "verbose": -1,
}


# ---------------------------------------------------------------------------
# Step 1: Training S1 Split
# ---------------------------------------------------------------------------

def get_or_create_train_split(con: duckdb.DuckDBPyConnection) -> int:
    """
    Creates or loads a disjoint training split of TRAIN_SAMPLE_SIZE S1 entities.

    Rules:
    - Excludes all 50,000 validation S1 entities (val_s1_ids.parquet).
    - Stratified by country (30k US / 20k India) and singleton status (5.58%).
    - Reproducible: seed = TRAIN_SEED (123).

    Returns:
        Count of training S1 entities loaded.
    """
    if TRAIN_S1_FILE.exists():
        print(f"Loading existing training split from {TRAIN_S1_FILE}...")
        con.execute(f"""
            CREATE OR REPLACE TABLE train_s1_ids AS
            SELECT entity_id FROM read_parquet('{TRAIN_S1_FILE.as_posix()}');
        """)
        count = con.execute("SELECT COUNT(*) FROM train_s1_ids").fetchone()[0]
        print(f"  Loaded {count:,} training S1 entities.")
        return count

    print(f"Generating new training split ({TRAIN_SAMPLE_SIZE:,} S1 entities, seed={TRAIN_SEED})...")

    # Load validation S1 IDs to exclude
    con.execute(f"""
        CREATE OR REPLACE TABLE val_s1_ids AS
        SELECT entity_id FROM read_parquet('{VAL_S1_FILE.as_posix()}');
    """)

    # Build S1 metadata (country + singleton status) for non-validation entities
    con.execute(f"""
        CREATE OR REPLACE TABLE train_s1_meta AS
        SELECT
            s1.entity_id,
            s1.country,
            CASE
                WHEN gt.matched_entity_ids IS NULL OR TRIM(gt.matched_entity_ids) = '' THEN 1
                ELSE 0
            END AS is_singleton
        FROM read_csv('{DATA_DIR / "train_source1.tsv"}', delim='\\t', header=True, all_varchar=True) s1
        LEFT JOIN read_csv('{DATA_DIR / "train_ground_truth.tsv"}', delim='\\t', header=True, all_varchar=True) gt
            ON s1.entity_id = gt.source1_entity_id
        WHERE s1.entity_id NOT IN (SELECT entity_id FROM val_s1_ids);
    """)

    total_non_val = con.execute("SELECT COUNT(*) FROM train_s1_meta").fetchone()[0]
    print(f"  Non-validation S1 pool: {total_non_val:,} entities")

    sampling_ratio = TRAIN_SAMPLE_SIZE / total_non_val
    con.execute(f"""
        CREATE OR REPLACE TABLE train_s1_ids AS
        WITH ranked AS (
            SELECT
                entity_id,
                country,
                is_singleton,
                FLOOR(
                    ROW_NUMBER() OVER (PARTITION BY country, is_singleton ORDER BY MD5(entity_id || '{TRAIN_SEED}'))
                    / (COUNT(*) OVER (PARTITION BY country, is_singleton) * {sampling_ratio})
                ) AS bucket
            FROM train_s1_meta
        )
        SELECT entity_id FROM ranked WHERE bucket = 0;
    """)

    count = con.execute("SELECT COUNT(*) FROM train_s1_ids").fetchone()[0]

    # Persist for reproducibility
    arrow_tbl = con.execute("SELECT entity_id FROM train_s1_ids").arrow().read_all()
    pq.write_table(arrow_tbl, TRAIN_S1_FILE)
    print(f"  Saved {count:,} training S1 IDs to {TRAIN_S1_FILE}")

    country_dist = con.execute("""
        SELECT m.country, COUNT(*) AS cnt
        FROM train_s1_ids t
        INNER JOIN train_s1_meta m ON t.entity_id = m.entity_id
        GROUP BY m.country ORDER BY cnt DESC
    """).fetchall()
    for row in country_dist:
        print(f"    Country={row[0]}: {row[1]:,}")

    singleton_dist = con.execute("""
        SELECT m.is_singleton, COUNT(*) AS cnt
        FROM train_s1_ids t
        INNER JOIN train_s1_meta m ON t.entity_id = m.entity_id
        GROUP BY m.is_singleton ORDER BY m.is_singleton
    """).fetchall()
    for row in singleton_dist:
        label = "singleton" if row[0] == 1 else "non-singleton"
        print(f"    {label}: {row[1]:,}")

    return count


# ---------------------------------------------------------------------------
# Step 2: Training Feature Generation
# ---------------------------------------------------------------------------

def _compute_string_features(
    s1_names: List[str],
    cand_names: List[str],
    s1_addrs: List[str],
    cand_addrs: List[str],
) -> Dict[str, np.ndarray]:
    """
    Computes all 41 pairwise features for a batch.
    Mirrors the logic in src/features.py generate_candidate_features_cdef().
    """
    n = len(s1_names)

    # ------ Name features ------
    name_exact = np.zeros(n, dtype=np.int8)
    name_fuzz = np.zeros(n, dtype=np.float32)
    name_sort = np.zeros(n, dtype=np.float32)
    name_set = np.zeros(n, dtype=np.float32)
    name_partial = np.zeros(n, dtype=np.float32)
    name_jw = np.zeros(n, dtype=np.float32)
    name_lev = np.zeros(n, dtype=np.float32)
    name_s1_len = np.zeros(n, dtype=np.int32)
    name_cand_len = np.zeros(n, dtype=np.int32)
    name_len_diff = np.zeros(n, dtype=np.int32)
    name_len_ratio = np.zeros(n, dtype=np.float32)
    name_s1_missing = np.zeros(n, dtype=np.int8)
    name_cand_missing = np.zeros(n, dtype=np.int8)

    for i in range(n):
        s = s1_names[i] or ""
        c = cand_names[i] or ""
        ls, lc = len(s), len(c)
        name_s1_len[i] = ls
        name_cand_len[i] = lc
        name_s1_missing[i] = 1 if ls == 0 else 0
        name_cand_missing[i] = 1 if lc == 0 else 0
        name_len_diff[i] = abs(ls - lc)
        name_len_ratio[i] = min(ls, lc) / max(ls, lc) if max(ls, lc) > 0 else 0.0
        if ls > 0 and lc > 0:
            name_exact[i] = 1 if s == c else 0
            name_fuzz[i] = fuzz.ratio(s, c) / 100.0
            name_sort[i] = fuzz.token_sort_ratio(s, c) / 100.0
            name_set[i] = fuzz.token_set_ratio(s, c) / 100.0
            name_partial[i] = fuzz.partial_ratio(s, c) / 100.0
            name_jw[i] = JaroWinkler.normalized_similarity(s, c)
            name_lev[i] = 1.0 - Levenshtein.normalized_distance(s, c)

    name_tok_overlap, name_tok_jaccard, name_tok_dice, name_char_3g = compute_token_and_ngram_stats(
        [s or "" for s in s1_names], [c or "" for c in cand_names]
    )

    # ------ Address features ------
    addr_exact = np.zeros(n, dtype=np.int8)
    addr_fuzz = np.zeros(n, dtype=np.float32)
    addr_sort = np.zeros(n, dtype=np.float32)
    addr_set = np.zeros(n, dtype=np.float32)
    addr_jw = np.zeros(n, dtype=np.float32)
    addr_lev = np.zeros(n, dtype=np.float32)
    addr_s1_len = np.zeros(n, dtype=np.int32)
    addr_cand_len = np.zeros(n, dtype=np.int32)
    addr_len_diff = np.zeros(n, dtype=np.int32)
    addr_len_ratio = np.zeros(n, dtype=np.float32)
    addr_s1_missing = np.zeros(n, dtype=np.int8)
    addr_cand_missing = np.zeros(n, dtype=np.int8)
    both_addr_present = np.zeros(n, dtype=np.int8)

    for i in range(n):
        a1 = s1_addrs[i] or ""
        a2 = cand_addrs[i] or ""
        la1, la2 = len(a1), len(a2)
        addr_s1_len[i] = la1
        addr_cand_len[i] = la2
        addr_s1_missing[i] = 1 if la1 == 0 else 0
        addr_cand_missing[i] = 1 if la2 == 0 else 0
        addr_len_diff[i] = abs(la1 - la2)
        addr_len_ratio[i] = min(la1, la2) / max(la1, la2) if max(la1, la2) > 0 else 0.0
        both_addr_present[i] = 1 if (la1 > 0 and la2 > 0) else 0
        if la1 > 0 and la2 > 0:
            addr_exact[i] = 1 if a1 == a2 else 0
            addr_fuzz[i] = fuzz.ratio(a1, a2) / 100.0
            addr_sort[i] = fuzz.token_sort_ratio(a1, a2) / 100.0
            addr_set[i] = fuzz.token_set_ratio(a1, a2) / 100.0
            addr_jw[i] = JaroWinkler.normalized_similarity(a1, a2)
            addr_lev[i] = 1.0 - Levenshtein.normalized_distance(a1, a2)

    addr_tok_overlap, addr_tok_jaccard, addr_tok_dice, addr_char_3g = compute_token_and_ngram_stats(
        [a or "" for a in s1_addrs], [a or "" for a in cand_addrs]
    )

    return {
        "name_exact_match": name_exact,
        "name_fuzz_ratio": name_fuzz,
        "name_token_sort_ratio": name_sort,
        "name_token_set_ratio": name_set,
        "name_partial_ratio": name_partial,
        "name_jaro_winkler": name_jw,
        "name_levenshtein_sim": name_lev,
        "name_token_overlap_count": name_tok_overlap,
        "name_token_jaccard": name_tok_jaccard,
        "name_token_dice": name_tok_dice,
        "name_char_3gram_jaccard": name_char_3g,
        "name_len_diff": name_len_diff,
        "name_len_ratio": name_len_ratio,
        "name_s1_len": name_s1_len,
        "name_cand_len": name_cand_len,
        "name_s1_is_missing": name_s1_missing,
        "name_cand_is_missing": name_cand_missing,
        "addr_exact_match": addr_exact,
        "addr_fuzz_ratio": addr_fuzz,
        "addr_token_sort_ratio": addr_sort,
        "addr_token_set_ratio": addr_set,
        "addr_jaro_winkler": addr_jw,
        "addr_levenshtein_sim": addr_lev,
        "addr_token_overlap_count": addr_tok_overlap,
        "addr_token_jaccard": addr_tok_jaccard,
        "addr_token_dice": addr_tok_dice,
        "addr_char_3gram_jaccard": addr_char_3g,
        "addr_len_diff": addr_len_diff,
        "addr_len_ratio": addr_len_ratio,
        "addr_s1_len": addr_s1_len,
        "addr_cand_len": addr_cand_len,
        "addr_s1_is_missing": addr_s1_missing,
        "addr_cand_is_missing": addr_cand_missing,
        "both_addr_present": both_addr_present,
    }


def generate_training_features(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """
    Runs Union 1 (C+D+E+F) blocking on training S1 entities, then extracts
    pairwise features and ground-truth labels.

    Returns:
        DataFrame with 44 columns (source1_entity_id, target_entity_id, 41 features, label).
    """
    if TRAIN_FEATURES_FILE.exists():
        print(f"Loading cached training features from {TRAIN_FEATURES_FILE}...")
        df = pd.read_parquet(TRAIN_FEATURES_FILE)
        print(f"  Loaded {len(df):,} training candidate pairs.")
        return df

    print("\n[2/4] Generating training candidate pairs via Union 1 blocking...")
    t0 = time.time()

    name_clean = duckdb_clean_name_v1("s1.business_name")
    addr_clean = duckdb_clean_addr_v1("s1.business_address")
    name_sorted = duckdb_sorted_token_expr(name_clean)

    # Build training S1 table
    con.execute(f"""
        CREATE OR REPLACE TABLE train_s1 AS
        SELECT
            s1.entity_id,
            s1.business_name,
            s1.business_address,
            s1.country,
            {name_clean} AS norm_name,
            {addr_clean} AS norm_addr,
            {duckdb_sorted_token_expr(duckdb_clean_name_v1("s1.business_name"))} AS sorted_name
        FROM read_csv('{DATA_DIR / "train_source1.tsv"}', delim='\\t', header=True, all_varchar=True) s1
        INNER JOIN train_s1_ids t ON s1.entity_id = t.entity_id;
    """)

    t_name_clean = duckdb_clean_name_v1("business_name")
    t_addr_clean = duckdb_clean_addr_v1("business_address")

    # Load all targets (S2 + S3) — shared pool
    con.execute(f"""
        CREATE OR REPLACE TABLE train_targets AS
        SELECT
            entity_id,
            business_name,
            business_address,
            country,
            {t_name_clean} AS norm_name,
            {t_addr_clean} AS norm_addr,
            {duckdb_sorted_token_expr(t_name_clean)} AS sorted_name,
            1 AS is_s2
        FROM read_csv('{DATA_DIR / "train_source2.tsv"}', delim='\\t', header=True, all_varchar=True)
        UNION ALL
        SELECT
            entity_id,
            business_name,
            business_address,
            country,
            {t_name_clean} AS norm_name,
            {t_addr_clean} AS norm_addr,
            {duckdb_sorted_token_expr(t_name_clean)} AS sorted_name,
            0 AS is_s2
        FROM read_csv('{DATA_DIR / "train_source3.tsv"}', delim='\\t', header=True, all_varchar=True);
    """)

    # Extract ground truth for training S1 entities
    con.execute(f"""
        CREATE OR REPLACE TABLE train_gt_pairs AS
        WITH exploded AS (
            SELECT
                gt.source1_entity_id AS s1_id,
                TRIM(unnest(string_split(gt.matched_entity_ids, ','))) AS cand_id
            FROM read_csv('{DATA_DIR / "train_ground_truth.tsv"}', delim='\\t', header=True, all_varchar=True) gt
            INNER JOIN train_s1_ids t ON gt.source1_entity_id = t.entity_id
            WHERE gt.matched_entity_ids IS NOT NULL AND TRIM(gt.matched_entity_ids) != ''
        )
        SELECT e.s1_id, e.cand_id
        FROM exploded e
        INNER JOIN train_s1 s1 ON e.s1_id = s1.entity_id;
    """)

    n_gt = con.execute("SELECT COUNT(*) FROM train_gt_pairs").fetchone()[0]
    print(f"  Training ground truth pairs: {n_gt:,}")

    # Blocking passes C, D, E, F
    con.execute("""
        CREATE OR REPLACE TABLE tr_pass_c AS
        SELECT DISTINCT s1.entity_id AS s1_id, t.entity_id AS cand_id
        FROM train_s1 s1
        INNER JOIN train_targets t ON s1.country = t.country AND s1.norm_name = t.norm_name
        WHERE s1.norm_name != '';

        CREATE OR REPLACE TABLE tr_pass_d AS
        SELECT DISTINCT s1.entity_id AS s1_id, t.entity_id AS cand_id
        FROM train_s1 s1
        INNER JOIN train_targets t ON s1.country = t.country AND s1.norm_addr = t.norm_addr
        WHERE s1.norm_addr != '';

        CREATE OR REPLACE TABLE tr_pass_e AS
        SELECT DISTINCT s1.entity_id AS s1_id, t.entity_id AS cand_id
        FROM train_s1 s1
        INNER JOIN train_targets t ON s1.country = t.country AND s1.sorted_name = t.sorted_name
        WHERE s1.sorted_name != '';
    """)

    # Pass F: rare-token blocking
    con.execute(f"""
        CREATE OR REPLACE TABLE tr_target_tokens AS
        SELECT entity_id, country, token
        FROM (
            SELECT entity_id, country, unnest(string_split(norm_name, ' ')) AS token
            FROM train_targets WHERE norm_name != ''
        )
        WHERE LENGTH(token) >= 3 AND token NOT IN {STOPWORDS_SQL};

        CREATE OR REPLACE TABLE tr_token_df AS
        SELECT country, token, COUNT(*) AS df
        FROM tr_target_tokens GROUP BY country, token;

        CREATE OR REPLACE TABLE tr_s1_rare_token AS
        SELECT s1_id, country, token, df
        FROM (
            SELECT
                s.entity_id AS s1_id,
                s.country,
                t.token,
                df.df,
                ROW_NUMBER() OVER (PARTITION BY s.entity_id ORDER BY df.df ASC, LENGTH(t.token) DESC) AS rnk
            FROM train_s1 s,
            LATERAL (SELECT unnest(string_split(s.norm_name, ' ')) AS token) t
            INNER JOIN tr_token_df df ON s.country = df.country AND t.token = df.token
            WHERE LENGTH(t.token) >= 3 AND t.token NOT IN {STOPWORDS_SQL} AND df.df > 0 AND df.df <= 100
        )
        WHERE rnk = 1;

        CREATE OR REPLACE TABLE tr_pass_f AS
        SELECT DISTINCT r.s1_id, t.entity_id AS cand_id
        FROM tr_s1_rare_token r
        INNER JOIN tr_target_tokens t ON r.country = t.country AND r.token = t.token;
    """)

    # Union 1 with provenance
    con.execute("""
        CREATE OR REPLACE TABLE tr_candidate_pairs AS
        SELECT
            s1_id, cand_id,
            MAX(is_c) AS blocked_by_c,
            MAX(is_d) AS blocked_by_d,
            MAX(is_e) AS blocked_by_e,
            MAX(is_f) AS blocked_by_f,
            (MAX(is_c) + MAX(is_d) + MAX(is_e) + MAX(is_f)) AS num_blocking_passes
        FROM (
            SELECT s1_id, cand_id, 1 AS is_c, 0 AS is_d, 0 AS is_e, 0 AS is_f FROM tr_pass_c
            UNION ALL
            SELECT s1_id, cand_id, 0 AS is_c, 1 AS is_d, 0 AS is_e, 0 AS is_f FROM tr_pass_d
            UNION ALL
            SELECT s1_id, cand_id, 0 AS is_c, 0 AS is_d, 1 AS is_e, 0 AS is_f FROM tr_pass_e
            UNION ALL
            SELECT s1_id, cand_id, 0 AS is_c, 0 AS is_d, 0 AS is_e, 1 AS is_f FROM tr_pass_f
        )
        GROUP BY s1_id, cand_id;
    """)

    total_pairs = con.execute("SELECT COUNT(*) FROM tr_candidate_pairs").fetchone()[0]
    print(f"  Training Union 1 candidate pairs: {total_pairs:,}  ({time.time() - t0:.1f}s)")

    # Join with string data and GT labels
    pairs_df = con.execute("""
        SELECT
            p.s1_id AS source1_entity_id,
            p.cand_id AS target_entity_id,
            p.blocked_by_c AS blocked_by_pass_c,
            p.blocked_by_d AS blocked_by_pass_d,
            p.blocked_by_e AS blocked_by_pass_e,
            p.blocked_by_f AS blocked_by_pass_f,
            p.num_blocking_passes,
            CASE WHEN s1.country = t.country THEN 1 ELSE 0 END AS same_country,
            t.is_s2 AS cand_is_s2,
            s1.norm_name AS s1_norm_name,
            s1.norm_addr AS s1_norm_addr,
            t.norm_name  AS cand_norm_name,
            t.norm_addr  AS cand_norm_addr,
            CASE WHEN g.cand_id IS NOT NULL THEN 1 ELSE 0 END AS label
        FROM tr_candidate_pairs p
        INNER JOIN train_s1 s1 ON p.s1_id = s1.entity_id
        INNER JOIN train_targets t ON p.cand_id = t.entity_id
        LEFT  JOIN train_gt_pairs g ON p.s1_id = g.s1_id AND p.cand_id = g.cand_id;
    """).df()

    print(f"  Pulled {len(pairs_df):,} rows into memory. Computing string features...")
    t1 = time.time()

    str_feats = _compute_string_features(
        pairs_df["s1_norm_name"].tolist(),
        pairs_df["cand_norm_name"].tolist(),
        pairs_df["s1_norm_addr"].tolist(),
        pairs_df["cand_norm_addr"].tolist(),
    )

    for col, arr in str_feats.items():
        pairs_df[col] = arr

    # Drop raw string columns, keep only feature cols + IDs + label
    keep_cols = (
        ["source1_entity_id", "target_entity_id"]
        + ["blocked_by_pass_c", "blocked_by_pass_d", "blocked_by_pass_e", "blocked_by_pass_f",
           "num_blocking_passes", "same_country", "cand_is_s2"]
        + list(str_feats.keys())
        + ["label"]
    )
    pairs_df = pairs_df[keep_cols]

    # Sanity check
    assert pairs_df[FEATURE_COLS].isnull().sum().sum() == 0, "NaNs found in training features!"
    assert not np.isinf(pairs_df[FEATURE_COLS].values.astype(float)).any(), "Infs found in training features!"

    pos_count = pairs_df["label"].sum()
    print(f"  Feature computation done in {time.time() - t1:.1f}s")
    print(f"  Positives: {pos_count:,} / {len(pairs_df):,}  ({100 * pos_count / len(pairs_df):.2f}%)")

    pairs_df.to_parquet(TRAIN_FEATURES_FILE, index=False)
    print(f"  Saved training features to {TRAIN_FEATURES_FILE} ({TRAIN_FEATURES_FILE.stat().st_size / 1e6:.1f} MB)")

    return pairs_df


# ---------------------------------------------------------------------------
# Step 3: Train LightGBM
# ---------------------------------------------------------------------------

def train_lightgbm(train_df: pd.DataFrame) -> lgb.Booster:
    """
    Trains a LightGBM binary classifier with S1-level 90/10 internal split.

    The 50k validation set is NEVER used here.
    Internal split: 90% of training S1 entities → train, 10% → internal val (early stopping only).

    Returns:
        Fitted LightGBM Booster.
    """
    print("\n[3/4] Training LightGBM classifier...")

    # S1-level split — NOT pair-level random split (avoids leakage)
    unique_s1 = train_df["source1_entity_id"].unique()
    rng = np.random.RandomState(42)
    rng.shuffle(unique_s1)
    split_idx = int(len(unique_s1) * 0.9)
    train_s1_set = set(unique_s1[:split_idx])
    internal_val_s1_set = set(unique_s1[split_idx:])

    mask_train = train_df["source1_entity_id"].isin(train_s1_set)
    mask_val = train_df["source1_entity_id"].isin(internal_val_s1_set)

    X_train = train_df.loc[mask_train, FEATURE_COLS].values.astype(np.float32)
    y_train = train_df.loc[mask_train, "label"].values.astype(np.int32)
    X_val = train_df.loc[mask_val, FEATURE_COLS].values.astype(np.float32)
    y_val = train_df.loc[mask_val, "label"].values.astype(np.int32)

    print(f"  Internal train split: {len(X_train):,} pairs ({y_train.sum():,} positives)")
    print(f"  Internal val split:   {len(X_val):,} pairs ({y_val.sum():,} positives)")

    dtrain = lgb.Dataset(X_train, label=y_train, feature_name=FEATURE_COLS, free_raw_data=False)
    dval = lgb.Dataset(X_val, label=y_val, feature_name=FEATURE_COLS, reference=dtrain, free_raw_data=False)

    callbacks = [
        lgb.early_stopping(stopping_rounds=50, verbose=True),
        lgb.log_evaluation(period=50),
    ]

    booster = lgb.train(
        LGBM_PARAMS,
        dtrain,
        num_boost_round=2000,
        valid_sets=[dtrain, dval],
        valid_names=["train", "internal_val"],
        callbacks=callbacks,
    )

    best_round = booster.best_iteration
    best_score = booster.best_score["internal_val"]["binary_logloss"]
    print(f"\n  Best round: {best_round}  |  Best internal val logloss: {best_score:.6f}")

    # Save model
    booster.save_model(str(MODEL_TXT_FILE))
    with open(MODEL_PKL_FILE, "wb") as f:
        pickle.dump(booster, f)
    print(f"  Saved model to {MODEL_TXT_FILE}")
    print(f"  Saved model to {MODEL_PKL_FILE}")

    # Feature importance
    importance_split = booster.feature_importance(importance_type="split").tolist()
    importance_gain = booster.feature_importance(importance_type="gain").tolist()
    feat_importance = {
        "feature_names": FEATURE_COLS,
        "importance_split": importance_split,
        "importance_gain": importance_gain,
        "best_iteration": best_round,
        "best_internal_val_logloss": best_score,
        "ranked_by_gain": sorted(
            zip(FEATURE_COLS, importance_gain), key=lambda x: x[1], reverse=True
        ),
    }
    feat_importance["ranked_by_gain"] = [
        {"feature": f, "gain": float(g)} for f, g in feat_importance["ranked_by_gain"]
    ]
    with open(FEATURE_IMPORTANCE_FILE, "w") as f:
        json.dump(feat_importance, f, indent=2)
    print(f"  Saved feature importance to {FEATURE_IMPORTANCE_FILE}")

    return booster


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 90)
    print("PHASE 6: PAIRWISE LIGHTGBM TRAINING")
    print("=" * 90)
    t_total = time.time()

    con = duckdb.connect()
    con.execute("PRAGMA threads=4;")

    # Step 1: Training split
    print("\n[1/4] Creating / loading training S1 split...")
    n_train = get_or_create_train_split(con)
    print(f"  Training S1 entities: {n_train:,}")

    # Step 2: Training features
    train_df = generate_training_features(con)

    # Step 3: Train model
    booster = train_lightgbm(train_df)

    print(f"\n{'=' * 90}")
    print(f"PHASE 6 TRAINING COMPLETE  ({time.time() - t_total:.1f}s total)")
    print(f"  Model:              {MODEL_TXT_FILE}")
    print(f"  Feature importance: {FEATURE_IMPORTANCE_FILE}")
    print(f"  Training features:  {TRAIN_FEATURES_FILE}")
    print("=" * 90)
    print("\nNext: Run  python3 src/tune_threshold.py  to sweep thresholds on the validation set.")


if __name__ == "__main__":
    main()
