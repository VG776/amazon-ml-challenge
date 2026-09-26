"""
Phase 7 / v2: Pairwise LightGBM Training with High-Precision Blocking (Amazon ML Challenge 2026).

Trains LightGBM classifier on the Union 2 blocking distribution (Passes C, D, E, F, H, I, J).
Uses 50k training S1 entities (completely isolated from 50k validation S1 entities).
Computes all 44 pairwise similarity & provenance features.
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
TRAIN_FEATURES_FILE = OUTPUT_DIR / "train_pair_features_v2.parquet"
FEATURE_IMPORTANCE_FILE = OUTPUT_DIR / "phase7_feature_importance.json"
MODEL_TXT_FILE = MODELS_DIR / "lgbm_pairwise_v2.txt"
MODEL_PKL_FILE = MODELS_DIR / "lgbm_pairwise_v2.pkl"

TRAIN_SAMPLE_SIZE = 50_000
TRAIN_SEED = 123

NAME_STOPWORDS_SQL = (
    "('ltd', 'pvt', 'inc', 'corp', 'llc', 'pllc', 'llp', 'co', 'the', 'and', "
    "'for', 'of', 'in', 'group', 'center', 'care', 'clinic', 'services', "
    "'solutions', 'associates', 'holdings', 'partners', 'enterprises', "
    "'international', 'management', 'consulting', 'technologies', 'consultants', "
    "'industries', 'india', 'us', 'private', 'limited', 'corporation', "
    "'incorporated', 'company', 'pub', 'dr', 'mr', 'st', 'rd', 'ave', "
    "'at', 'by', 'on')"
)

ADDR_STOPWORDS_SQL = (
    "('road', 'street', 'avenue', 'boulevard', 'lane', 'drive', 'court', 'plaza', "
    "'building', 'tower', 'floor', 'suite', 'block', 'sector', 'nagar', 'colony', "
    "'cross', 'main', 'opp', 'near', 'behind', 'beside', 'above', 'below', 'india', "
    "'usa', 'rd', 'st', 'ave', 'blvd', 'dr', 'ct', 'fl', 'ste', 'bldg', 'blk', 'sec')"
)

FEATURE_COLS: List[str] = [
    # Provenance / Blocking passes (7 + count)
    "blocked_by_pass_c",
    "blocked_by_pass_d",
    "blocked_by_pass_e",
    "blocked_by_pass_f",
    "blocked_by_pass_h",
    "blocked_by_pass_i",
    "blocked_by_pass_j",
    "num_blocking_passes",
    # Metadata (2)
    "same_country",
    "cand_is_s2",
    # Name features (17)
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
    # Address features (17)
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
    "scale_pos_weight": 1.0,
    "random_state": 42,
    "n_jobs": 8,
    "verbose": -1,
}


def get_or_create_train_split(con: duckdb.DuckDBPyConnection) -> int:
    if TRAIN_S1_FILE.exists():
        print(f"Loading existing training split from {TRAIN_S1_FILE}...")
        con.execute(f"""
            CREATE OR REPLACE TABLE train_s1_ids AS
            SELECT entity_id FROM read_parquet('{TRAIN_S1_FILE.as_posix()}');
        """)
        return con.execute("SELECT COUNT(*) FROM train_s1_ids").fetchone()[0]

    print(f"Generating new training split ({TRAIN_SAMPLE_SIZE:,} S1 entities, seed={TRAIN_SEED})...")
    con.execute(f"""
        CREATE OR REPLACE TABLE val_s1_ids AS
        SELECT entity_id FROM read_parquet('{VAL_S1_FILE.as_posix()}');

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
    arrow_tbl = con.execute("SELECT entity_id FROM train_s1_ids").arrow().read_all()
    pq.write_table(arrow_tbl, TRAIN_S1_FILE)
    return count


def generate_training_features(con: duckdb.DuckDBPyConnection) -> pl.DataFrame:
    if TRAIN_FEATURES_FILE.exists():
        print(f"\nLoading cached training features from {TRAIN_FEATURES_FILE}...")
        df = pl.read_parquet(TRAIN_FEATURES_FILE)
        print(f"  Loaded {len(df):,} training rows with {len(df.columns)} columns.")
        return df

    print("\n[2/4] Generating training candidate pairs via Union 2 Blocking (C, D, E, F, H, I, J)...")
    t0 = time.time()

    name_clean = duckdb_clean_name_v1("s1.business_name")
    addr_clean = duckdb_clean_addr_v1("s1.business_address")
    name_sorted = duckdb_sorted_token_expr(name_clean)

    con.execute(f"""
        CREATE OR REPLACE TABLE train_s1 AS
        SELECT
            s1.entity_id,
            s1.business_name,
            s1.business_address,
            s1.country,
            {name_clean} AS norm_name,
            {addr_clean} AS norm_addr,
            {name_sorted} AS sorted_name
        FROM read_csv('{DATA_DIR / "train_source1.tsv"}', delim='\\t', header=True, all_varchar=True) s1
        INNER JOIN train_s1_ids t ON s1.entity_id = t.entity_id;
    """)

    t_name_clean = duckdb_clean_name_v1("business_name")
    t_addr_clean = duckdb_clean_addr_v1("business_address")
    t_name_sorted = duckdb_sorted_token_expr(t_name_clean)

    con.execute(f"""
        CREATE OR REPLACE TABLE train_targets AS
        SELECT
            entity_id,
            business_name,
            business_address,
            country,
            {t_name_clean} AS norm_name,
            {t_addr_clean} AS norm_addr,
            {t_name_sorted} AS sorted_name,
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
            {t_name_sorted} AS sorted_name,
            0 AS is_s2
        FROM read_csv('{DATA_DIR / "train_source3.tsv"}', delim='\\t', header=True, all_varchar=True);

        CREATE OR REPLACE TABLE train_gt_pairs AS
        WITH exploded AS (
            SELECT
                gt.source1_entity_id AS s1_id,
                TRIM(unnest(string_split(gt.matched_entity_ids, ','))) AS cand_id
            FROM read_csv('{DATA_DIR / "train_ground_truth.tsv"}', delim='\\t', header=True, all_varchar=True) gt
            INNER JOIN train_s1_ids t ON gt.source1_entity_id = t.entity_id
            WHERE gt.matched_entity_ids IS NOT NULL AND TRIM(gt.matched_entity_ids) != ''
        )
        SELECT e.s1_id, e.cand_id FROM exploded e;
    """)

    # Passes C, D, E
    con.execute("""
        CREATE OR REPLACE TABLE tr_pass_c AS
        SELECT DISTINCT s1.entity_id AS s1_id, t.entity_id AS cand_id
        FROM train_s1 s1 INNER JOIN train_targets t ON s1.country = t.country AND s1.norm_name = t.norm_name
        WHERE s1.norm_name != '';

        CREATE OR REPLACE TABLE tr_pass_d AS
        SELECT DISTINCT s1.entity_id AS s1_id, t.entity_id AS cand_id
        FROM train_s1 s1 INNER JOIN train_targets t ON s1.country = t.country AND s1.norm_addr = t.norm_addr
        WHERE s1.norm_addr != '';

        CREATE OR REPLACE TABLE tr_pass_e AS
        SELECT DISTINCT s1.entity_id AS s1_id, t.entity_id AS cand_id
        FROM train_s1 s1 INNER JOIN train_targets t ON s1.country = t.country AND s1.sorted_name = t.sorted_name
        WHERE s1.sorted_name != '';
    """)

    # Pass F: Rare name token
    con.execute(f"""
        CREATE OR REPLACE TABLE tr_target_tokens AS
        SELECT entity_id, country, token
        FROM (SELECT entity_id, country, unnest(string_split(norm_name, ' ')) AS token FROM train_targets WHERE norm_name != '')
        WHERE LENGTH(token) >= 3 AND token NOT IN {NAME_STOPWORDS_SQL};

        CREATE OR REPLACE TABLE tr_token_df AS
        SELECT country, token, COUNT(*) AS df FROM tr_target_tokens GROUP BY country, token;

        CREATE OR REPLACE TABLE tr_s1_rare_token AS
        SELECT s1_id, country, token, df FROM (
            SELECT s.entity_id AS s1_id, s.country, t.token, df.df,
                   ROW_NUMBER() OVER (PARTITION BY s.entity_id ORDER BY df.df ASC, LENGTH(t.token) DESC) AS rnk
            FROM train_s1 s,
            LATERAL (SELECT unnest(string_split(s.norm_name, ' ')) AS token) t
            INNER JOIN tr_token_df df ON s.country = df.country AND t.token = df.token
            WHERE LENGTH(t.token) >= 3 AND t.token NOT IN {NAME_STOPWORDS_SQL} AND df.df > 0 AND df.df <= 100
        ) WHERE rnk = 1;

        CREATE OR REPLACE TABLE tr_pass_f AS
        SELECT DISTINCT r.s1_id, t.entity_id AS cand_id
        FROM tr_s1_rare_token r INNER JOIN tr_target_tokens t ON r.country = t.country AND r.token = t.token;
    """)

    # Pass H: Rare address token
    con.execute(f"""
        CREATE OR REPLACE TABLE tr_addr_target_tokens AS
        SELECT entity_id, country, token
        FROM (SELECT entity_id, country, unnest(string_split(norm_addr, ' ')) AS token FROM train_targets WHERE norm_addr != '')
        WHERE LENGTH(token) >= 4 AND token NOT IN {ADDR_STOPWORDS_SQL} AND NOT regexp_matches(token, '^\\d+$');

        CREATE OR REPLACE TABLE tr_addr_token_df AS
        SELECT country, token, COUNT(*) AS df FROM tr_addr_target_tokens GROUP BY country, token;

        CREATE OR REPLACE TABLE tr_s1_rare_addr_token AS
        SELECT s1_id, country, token, df FROM (
            SELECT s.entity_id AS s1_id, s.country, t.token, df.df,
                   ROW_NUMBER() OVER (PARTITION BY s.entity_id ORDER BY df.df ASC, LENGTH(t.token) DESC) AS rnk
            FROM train_s1 s,
            LATERAL (SELECT unnest(string_split(s.norm_addr, ' ')) AS token) t
            INNER JOIN tr_addr_token_df df ON s.country = df.country AND t.token = df.token
            WHERE LENGTH(t.token) >= 4 AND t.token NOT IN {ADDR_STOPWORDS_SQL}
              AND NOT regexp_matches(t.token, '^\\d+$')
              AND df.df > 0 AND df.df <= 30
        ) WHERE rnk = 1;

        CREATE OR REPLACE TABLE tr_pass_h AS
        SELECT DISTINCT r.s1_id, t.entity_id AS cand_id
        FROM tr_s1_rare_addr_token r INNER JOIN tr_addr_target_tokens t ON r.country = t.country AND r.token = t.token;
    """)

    # Pass I: Numeric anchor (PIN/ZIP 5-6 digits)
    con.execute("""
        CREATE OR REPLACE TABLE tr_target_numeric_anchors AS
        SELECT entity_id, country, anchor
        FROM (
            SELECT entity_id, country,
                   UNNEST(regexp_extract_all(COALESCE(norm_addr, ''), '\\b(\\d{5,6})\\b', 1)) AS anchor
            FROM train_targets WHERE norm_addr != ''
        )
        WHERE NOT (LENGTH(anchor) = 4 AND CAST(anchor AS INTEGER) BETWEEN 1900 AND 2026);

        CREATE OR REPLACE TABLE tr_s1_numeric_anchors AS
        SELECT entity_id AS s1_id, country, anchor
        FROM (
            SELECT entity_id, country,
                   UNNEST(regexp_extract_all(COALESCE(norm_addr, ''), '\\b(\\d{5,6})\\b', 1)) AS anchor
            FROM train_s1 WHERE norm_addr != ''
        )
        WHERE NOT (LENGTH(anchor) = 4 AND CAST(anchor AS INTEGER) BETWEEN 1900 AND 2026);

        CREATE OR REPLACE TABLE tr_anchor_df AS
        SELECT country, anchor, COUNT(DISTINCT entity_id) AS df
        FROM tr_target_numeric_anchors GROUP BY country, anchor;

        CREATE OR REPLACE TABLE tr_pass_i AS
        SELECT DISTINCT s.s1_id, t.entity_id AS cand_id
        FROM tr_s1_numeric_anchors s
        INNER JOIN tr_target_numeric_anchors t ON s.country = t.country AND s.anchor = t.anchor
        INNER JOIN tr_anchor_df adf ON adf.country = s.country AND adf.anchor = s.anchor
        WHERE adf.df <= 200;
    """)

    # Pass J: Core-name sorted-token (length >= 5, DF <= 50)
    con.execute("""
        CREATE OR REPLACE TABLE tr_val_s1_stripped AS
        SELECT entity_id, country,
            TRIM(REGEXP_REPLACE(REGEXP_REPLACE(REGEXP_REPLACE(REGEXP_REPLACE(
                norm_name,
                '\\bpvt\\b|\\bprivate\\b|\\bpub\\b|\\bpublic\\b', '', 'g'),
                '\\bltd\\b|\\blimited\\b|\\bcorp\\b|\\bcorporation\\b|\\binc\\b|\\bincorporated\\b', '', 'g'),
                '\\bllc\\b|\\bpllc\\b|\\bllp\\b|\\blp\\b|\\bpc\\b|\\bco\\b|\\bcompany\\b', '', 'g'),
                '\\s+', ' ', 'g')) AS stripped_name
        FROM train_s1 WHERE LENGTH(norm_name) >= 4;

        CREATE OR REPLACE TABLE tr_val_s1_core AS
        SELECT entity_id, country,
            array_to_string(list_sort(string_split(stripped_name, ' ')), ' ') AS core_sorted_name
        FROM tr_val_s1_stripped WHERE LENGTH(stripped_name) >= 5;

        CREATE OR REPLACE TABLE tr_targets_stripped AS
        SELECT entity_id, country,
            TRIM(REGEXP_REPLACE(REGEXP_REPLACE(REGEXP_REPLACE(REGEXP_REPLACE(
                norm_name,
                '\\bpvt\\b|\\bprivate\\b|\\bpub\\b|\\bpublic\\b', '', 'g'),
                '\\bltd\\b|\\blimited\\b|\\bcorp\\b|\\bcorporation\\b|\\binc\\b|\\bincorporated\\b', '', 'g'),
                '\\bllc\\b|\\bpllc\\b|\\bllp\\b|\\blp\\b|\\bpc\\b|\\bco\\b|\\bcompany\\b', '', 'g'),
                '\\s+', ' ', 'g')) AS stripped_name
        FROM train_targets WHERE LENGTH(norm_name) >= 4;

        CREATE OR REPLACE TABLE tr_targets_core AS
        SELECT entity_id, country,
            array_to_string(list_sort(string_split(stripped_name, ' ')), ' ') AS core_sorted_name
        FROM tr_targets_stripped WHERE LENGTH(stripped_name) >= 5;

        CREATE OR REPLACE TABLE tr_target_core_df AS
        SELECT country, core_sorted_name, COUNT(*) AS df
        FROM tr_targets_core WHERE core_sorted_name != ''
        GROUP BY country, core_sorted_name;

        CREATE OR REPLACE TABLE tr_pass_j AS
        SELECT DISTINCT s.entity_id AS s1_id, t.entity_id AS cand_id
        FROM tr_val_s1_core s
        INNER JOIN tr_targets_core t ON s.country = t.country AND s.core_sorted_name = t.core_sorted_name
        INNER JOIN tr_target_core_df d ON s.country = d.country AND s.core_sorted_name = d.core_sorted_name
        WHERE d.df <= 50;
    """)

    # Combine into union
    con.execute("""
        CREATE OR REPLACE TABLE tr_candidate_pairs AS
        SELECT
            s1_id, cand_id,
            MAX(is_c) AS blocked_by_pass_c,
            MAX(is_d) AS blocked_by_pass_d,
            MAX(is_e) AS blocked_by_pass_e,
            MAX(is_f) AS blocked_by_pass_f,
            MAX(is_h) AS blocked_by_pass_h,
            MAX(is_i) AS blocked_by_pass_i,
            MAX(is_j) AS blocked_by_pass_j,
            (MAX(is_c) + MAX(is_d) + MAX(is_e) + MAX(is_f) + MAX(is_h) + MAX(is_i) + MAX(is_j)) AS num_blocking_passes
        FROM (
            SELECT s1_id, cand_id, 1 AS is_c, 0 AS is_d, 0 AS is_e, 0 AS is_f, 0 AS is_h, 0 AS is_i, 0 AS is_j FROM tr_pass_c UNION ALL
            SELECT s1_id, cand_id, 0, 1, 0, 0, 0, 0, 0 FROM tr_pass_d UNION ALL
            SELECT s1_id, cand_id, 0, 0, 1, 0, 0, 0, 0 FROM tr_pass_e UNION ALL
            SELECT s1_id, cand_id, 0, 0, 0, 1, 0, 0, 0 FROM tr_pass_f UNION ALL
            SELECT s1_id, cand_id, 0, 0, 0, 0, 1, 0, 0 FROM tr_pass_h UNION ALL
            SELECT s1_id, cand_id, 0, 0, 0, 0, 0, 1, 0 FROM tr_pass_i UNION ALL
            SELECT s1_id, cand_id, 0, 0, 0, 0, 0, 0, 1 FROM tr_pass_j
        ) GROUP BY s1_id, cand_id;
    """)

    n_pairs = con.execute("SELECT COUNT(*) FROM tr_candidate_pairs").fetchone()[0]
    print(f"  Training candidates generated: {n_pairs:,} ({time.time() - t0:.1f}s)")

    # Extract text and compute string features
    print("  Extracting text and computing features for training pairs...")
    t1 = time.time()
    pairs_pl = con.execute("""
        SELECT
            p.s1_id AS source1_entity_id,
            p.cand_id AS target_entity_id,
            p.blocked_by_pass_c,
            p.blocked_by_pass_d,
            p.blocked_by_pass_e,
            p.blocked_by_pass_f,
            p.blocked_by_pass_h,
            p.blocked_by_pass_i,
            p.blocked_by_pass_j,
            p.num_blocking_passes,
            CASE WHEN s1.country = t.country THEN 1 ELSE 0 END AS same_country,
            t.is_s2 AS cand_is_s2,
            COALESCE(s1.norm_name, '') AS s1_name,
            COALESCE(s1.norm_addr, '') AS s1_addr,
            COALESCE(t.norm_name, '')  AS cand_name,
            COALESCE(t.norm_addr, '')  AS cand_addr,
            CASE WHEN g.cand_id IS NOT NULL THEN 1 ELSE 0 END AS label
        FROM tr_candidate_pairs p
        INNER JOIN train_s1 s1 ON p.s1_id = s1.entity_id
        INNER JOIN train_targets t ON p.cand_id = t.entity_id
        LEFT  JOIN train_gt_pairs g ON p.s1_id = g.s1_id AND p.cand_id = g.cand_id;
    """).pl()

    s1_names = pairs_pl["s1_name"].to_list()
    cand_names = pairs_pl["cand_name"].to_list()
    s1_addrs = pairs_pl["s1_addr"].to_list()
    cand_addrs = pairs_pl["cand_addr"].to_list()
    n = len(s1_names)

    # Name features
    name_exact_match = np.array([1 if (n1 == n2 and n1 != '') else 0 for n1, n2 in zip(s1_names, cand_names)], dtype=np.int8)
    name_s1_len = np.array([len(s) for s in s1_names], dtype=np.int32)
    name_cand_len = np.array([len(s) for s in cand_names], dtype=np.int32)
    name_len_diff = np.abs(name_s1_len - name_cand_len).astype(np.int32)
    name_max_len = np.maximum(name_s1_len, name_cand_len)
    name_min_len = np.minimum(name_s1_len, name_cand_len)
    name_len_ratio = np.divide(name_min_len, name_max_len, out=np.zeros(n, dtype=np.float32), where=name_max_len > 0)
    name_s1_is_missing = np.array([1 if s == '' else 0 for s in s1_names], dtype=np.int8)
    name_cand_is_missing = np.array([1 if s == '' else 0 for s in cand_names], dtype=np.int8)

    name_fuzz_ratio = np.array([fuzz.ratio(a, b) / 100.0 for a, b in zip(s1_names, cand_names)], dtype=np.float32)
    name_token_sort_ratio = np.array([fuzz.token_sort_ratio(a, b) / 100.0 for a, b in zip(s1_names, cand_names)], dtype=np.float32)
    name_token_set_ratio = np.array([fuzz.token_set_ratio(a, b) / 100.0 for a, b in zip(s1_names, cand_names)], dtype=np.float32)
    name_partial_ratio = np.array([fuzz.partial_ratio(a, b) / 100.0 for a, b in zip(s1_names, cand_names)], dtype=np.float32)
    name_jaro_winkler = np.array([JaroWinkler.similarity(a, b) for a, b in zip(s1_names, cand_names)], dtype=np.float32)
    name_levenshtein_sim = np.array([Levenshtein.normalized_similarity(a, b) for a, b in zip(s1_names, cand_names)], dtype=np.float32)
    name_tok_overlap, name_tok_jaccard, name_tok_dice, name_char_3gram_jacc = compute_token_and_ngram_stats(s1_names, cand_names)

    # Address features
    addr_s1_is_missing = np.array([1 if s == '' else 0 for s in s1_addrs], dtype=np.int8)
    addr_cand_is_missing = np.array([1 if s == '' else 0 for s in cand_addrs], dtype=np.int8)
    both_addr_present = (1 - np.maximum(addr_s1_is_missing, addr_cand_is_missing)).astype(np.int8)
    addr_exact_match = np.array([1 if (a1 == a2 and a1 != '') else 0 for a1, a2 in zip(s1_addrs, cand_addrs)], dtype=np.int8)
    addr_s1_len = np.array([len(s) for s in s1_addrs], dtype=np.int32)
    addr_cand_len = np.array([len(s) for s in cand_addrs], dtype=np.int32)
    addr_len_diff = np.abs(addr_s1_len - addr_cand_len).astype(np.int32)
    addr_max_len = np.maximum(addr_s1_len, addr_cand_len)
    addr_min_len = np.minimum(addr_s1_len, addr_cand_len)
    addr_len_ratio = np.divide(addr_min_len, addr_max_len, out=np.zeros(n, dtype=np.float32), where=addr_max_len > 0)

    addr_fuzz_ratio = np.zeros(n, dtype=np.float32)
    addr_token_sort_ratio = np.zeros(n, dtype=np.float32)
    addr_token_set_ratio = np.zeros(n, dtype=np.float32)
    addr_jaro_winkler = np.zeros(n, dtype=np.float32)
    addr_levenshtein_sim = np.zeros(n, dtype=np.float32)

    for i in range(n):
        if both_addr_present[i] == 1:
            a1 = s1_addrs[i]
            a2 = cand_addrs[i]
            if a1 == a2:
                addr_fuzz_ratio[i] = 1.0
                addr_token_sort_ratio[i] = 1.0
                addr_token_set_ratio[i] = 1.0
                addr_jaro_winkler[i] = 1.0
                addr_levenshtein_sim[i] = 1.0
            else:
                addr_fuzz_ratio[i] = fuzz.ratio(a1, a2) / 100.0
                addr_token_sort_ratio[i] = fuzz.token_sort_ratio(a1, a2) / 100.0
                addr_token_set_ratio[i] = fuzz.token_set_ratio(a1, a2) / 100.0
                addr_jaro_winkler[i] = JaroWinkler.similarity(a1, a2)
                addr_levenshtein_sim[i] = Levenshtein.normalized_similarity(a1, a2)

    addr_tok_overlap, addr_tok_jaccard, addr_tok_dice, addr_char_3gram_jacc = compute_token_and_ngram_stats(s1_addrs, cand_addrs)

    train_df = pl.DataFrame({
        "source1_entity_id": pairs_pl["source1_entity_id"],
        "target_entity_id": pairs_pl["target_entity_id"],
        "blocked_by_pass_c": pairs_pl["blocked_by_pass_c"],
        "blocked_by_pass_d": pairs_pl["blocked_by_pass_d"],
        "blocked_by_pass_e": pairs_pl["blocked_by_pass_e"],
        "blocked_by_pass_f": pairs_pl["blocked_by_pass_f"],
        "blocked_by_pass_h": pairs_pl["blocked_by_pass_h"],
        "blocked_by_pass_i": pairs_pl["blocked_by_pass_i"],
        "blocked_by_pass_j": pairs_pl["blocked_by_pass_j"],
        "num_blocking_passes": pairs_pl["num_blocking_passes"],
        "same_country": pairs_pl["same_country"],
        "cand_is_s2": pairs_pl["cand_is_s2"],
        "name_exact_match": name_exact_match,
        "name_fuzz_ratio": name_fuzz_ratio,
        "name_token_sort_ratio": name_token_sort_ratio,
        "name_token_set_ratio": name_token_set_ratio,
        "name_partial_ratio": name_partial_ratio,
        "name_jaro_winkler": name_jaro_winkler,
        "name_levenshtein_sim": name_levenshtein_sim,
        "name_token_overlap_count": name_tok_overlap,
        "name_token_jaccard": name_tok_jaccard,
        "name_token_dice": name_tok_dice,
        "name_char_3gram_jaccard": name_char_3gram_jacc,
        "name_len_diff": name_len_diff,
        "name_len_ratio": name_len_ratio,
        "name_s1_len": name_s1_len,
        "name_cand_len": name_cand_len,
        "name_s1_is_missing": name_s1_is_missing,
        "name_cand_is_missing": name_cand_is_missing,
        "addr_exact_match": addr_exact_match,
        "addr_fuzz_ratio": addr_fuzz_ratio,
        "addr_token_sort_ratio": addr_token_sort_ratio,
        "addr_token_set_ratio": addr_token_set_ratio,
        "addr_jaro_winkler": addr_jaro_winkler,
        "addr_levenshtein_sim": addr_levenshtein_sim,
        "addr_token_overlap_count": addr_tok_overlap,
        "addr_token_jaccard": addr_tok_jaccard,
        "addr_token_dice": addr_tok_dice,
        "addr_char_3gram_jaccard": addr_char_3gram_jacc,
        "addr_len_diff": addr_len_diff,
        "addr_len_ratio": addr_len_ratio,
        "addr_s1_len": addr_s1_len,
        "addr_cand_len": addr_cand_len,
        "addr_s1_is_missing": addr_s1_is_missing,
        "addr_cand_is_missing": addr_cand_is_missing,
        "both_addr_present": both_addr_present,
        "label": pairs_pl["label"],
    })

    print(f"  Feature computation done in {time.time() - t1:.1f}s")
    train_df.write_parquet(TRAIN_FEATURES_FILE, compression="zstd")
    print(f"  Saved training features to {TRAIN_FEATURES_FILE}")
    return train_df


def train_lightgbm(train_df: pl.DataFrame) -> lgb.Booster:
    print("\n[3/4] Training LightGBM classifier on Union 2 candidate features...")

    s1_series = train_df["source1_entity_id"].to_numpy()
    unique_s1 = np.unique(s1_series)
    rng = np.random.RandomState(42)
    rng.shuffle(unique_s1)
    split_idx = int(len(unique_s1) * 0.9)
    train_s1_set = set(unique_s1[:split_idx])

    train_mask = np.isin(s1_series, list(train_s1_set))
    val_mask = ~train_mask

    train_part = train_df.filter(pl.Series(train_mask))
    val_part = train_df.filter(pl.Series(val_mask))

    X_train = train_part.select(FEATURE_COLS).to_numpy().astype(np.float32)
    y_train = train_part["label"].to_numpy().astype(np.int32)
    X_val = val_part.select(FEATURE_COLS).to_numpy().astype(np.float32)
    y_val = val_part["label"].to_numpy().astype(np.int32)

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

    booster.save_model(str(MODEL_TXT_FILE))
    with open(MODEL_PKL_FILE, "wb") as f:
        pickle.dump(booster, f)
    print(f"  Saved model to {MODEL_TXT_FILE}")
    print(f"  Saved model to {MODEL_PKL_FILE}")

    importance_gain = booster.feature_importance(importance_type="gain").tolist()
    feat_importance = {
        "feature_names": FEATURE_COLS,
        "best_iteration": best_round,
        "best_internal_val_logloss": best_score,
        "ranked_by_gain": [
            {"feature": f, "gain": float(g)}
            for f, g in sorted(zip(FEATURE_COLS, importance_gain), key=lambda x: x[1], reverse=True)
        ],
    }
    with open(FEATURE_IMPORTANCE_FILE, "w") as f:
        json.dump(feat_importance, f, indent=2)
    print(f"  Saved feature importance to {FEATURE_IMPORTANCE_FILE}")
    return booster


def main():
    print("=" * 90)
    print("PHASE 7 / RETRAIN LIGHTGBM ON UNION 2 BLOCKING CANDIDATES")
    print("=" * 90)
    t_total = time.time()

    con = duckdb.connect()
    con.execute("PRAGMA threads=4;")

    n_train = get_or_create_train_split(con)
    print(f"Training S1 entities: {n_train:,}")

    train_df = generate_training_features(con)
    booster = train_lightgbm(train_df)

    print(f"\n{'=' * 90}")
    print(f"RETRAINING COMPLETE ({time.time() - t_total:.1f}s)")
    print(f"Model saved to: {MODEL_TXT_FILE}")
    print("=" * 90)


if __name__ == "__main__":
    main()
