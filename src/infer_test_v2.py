"""
Phase 8: Test-Set Inference & Frozen Model Diagnostic Audit Pipeline
Amazon ML Challenge 2026 — Business Entity Resolution

Applies frozen Phase 7 pipeline on test data:
  1. Phase 7 Union 2 Blocking (Passes C, D, E, F, H, I, J)
  2. Pairwise Features v2 (44 features)
  3. Frozen LightGBM Model v2 (models/lgbm_pairwise_v2.pkl / txt)
  4. Optimal Threshold T* = 0.74

Generates:
  - candidate_pairs.tsv
  - matching_results.tsv
  - outputs/phase7_test_audit_report.json
  - outputs/phase7_diagnostic_slices.json
"""

import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import duckdb
import lightgbm as lgb
import numpy as np
import polars as pl
from rapidfuzz import fuzz
from rapidfuzz.distance import JaroWinkler, Levenshtein

SRC_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from normalize import (
    duckdb_clean_name_v1,
    duckdb_clean_addr_v1,
    duckdb_sorted_token_expr,
)
from features import compute_token_and_ngram_stats
from train_lgbm_v2 import FEATURE_COLS

DATA_DIR = PROJECT_ROOT / "dataset" / "test"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_FILE = MODELS_DIR / "lgbm_pairwise_v2.txt"
THRESHOLD = 0.74
BATCH_SIZE = 500_000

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

SCORE_BINS = [
    (0.00, 0.10, "[0.00, 0.10)"),
    (0.10, 0.20, "[0.10, 0.20)"),
    (0.20, 0.30, "[0.20, 0.30)"),
    (0.30, 0.40, "[0.30, 0.40)"),
    (0.40, 0.50, "[0.40, 0.50)"),
    (0.50, 0.60, "[0.50, 0.60)"),
    (0.60, 0.70, "[0.60, 0.70)"),
    (0.70, 0.74, "[0.70, 0.74)"),  # High-confidence rejected
    (0.74, 0.78, "[0.74, 0.78)"),  # Threshold boundary accepted
    (0.78, 0.80, "[0.78, 0.80)"),
    (0.80, 0.90, "[0.80, 0.90)"),
    (0.90, 0.95, "[0.90, 0.95)"),
    (0.95, 1.001, "[0.95, 1.00]"),
]


def extract_features_for_batch(pairs_df: pl.DataFrame) -> Tuple[np.ndarray, List[str], List[str]]:
    """
    Computes the 44 exact features matching features_v2.py and FEATURE_COLS.
    """
    n = len(pairs_df)

    s1_ids = pairs_df["s1_id"].to_list()
    cand_ids = pairs_df["cand_id"].to_list()
    s1_names = pairs_df["s1_name"].to_list()
    cand_names = pairs_df["cand_name"].to_list()
    s1_addrs = pairs_df["s1_addr"].to_list()
    cand_addrs = pairs_df["cand_addr"].to_list()
    s1_countries = pairs_df["s1_country"].to_list()
    cand_countries = pairs_df["cand_country"].to_list()

    # 1. Provenance (8)
    blocked_by_c = pairs_df["blocked_by_pass_c"].to_numpy().astype(np.int8)
    blocked_by_d = pairs_df["blocked_by_pass_d"].to_numpy().astype(np.int8)
    blocked_by_e = pairs_df["blocked_by_pass_e"].to_numpy().astype(np.int8)
    blocked_by_f = pairs_df["blocked_by_pass_f"].to_numpy().astype(np.int8)
    blocked_by_h = pairs_df["blocked_by_pass_h"].to_numpy().astype(np.int8)
    blocked_by_i = pairs_df["blocked_by_pass_i"].to_numpy().astype(np.int8)
    blocked_by_j = pairs_df["blocked_by_pass_j"].to_numpy().astype(np.int8)
    num_passes = (blocked_by_c + blocked_by_d + blocked_by_e + blocked_by_f +
                  blocked_by_h + blocked_by_i + blocked_by_j).astype(np.int8)

    # 2. Metadata (2)
    same_country = np.array([1 if c1 == c2 and c1 != '' else 0 for c1, c2 in zip(s1_countries, cand_countries)], dtype=np.int8)
    cand_is_s2 = pairs_df["cand_is_s2"].to_numpy().astype(np.int8)

    # 3. Name features (17)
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

    # 4. Address features (17)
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

    # Assemble feature matrix in strict FEATURE_COLS order
    feature_dict = {
        "blocked_by_pass_c": blocked_by_c,
        "blocked_by_pass_d": blocked_by_d,
        "blocked_by_pass_e": blocked_by_e,
        "blocked_by_pass_f": blocked_by_f,
        "blocked_by_pass_h": blocked_by_h,
        "blocked_by_pass_i": blocked_by_i,
        "blocked_by_pass_j": blocked_by_j,
        "num_blocking_passes": num_passes,
        "same_country": same_country,
        "cand_is_s2": cand_is_s2,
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
    }

    X = np.column_stack([feature_dict[col] for col in FEATURE_COLS]).astype(np.float32)
    return X, s1_ids, cand_ids


def run_test_inference_pipeline():
    total_start = time.time()
    print("=" * 100)
    print("PHASE 8: FROZEN TEST INFERENCE & QUALITATIVE DIAGNOSTIC AUDIT")
    print(f"Model: {MODEL_FILE}  |  Threshold: {THRESHOLD}")
    print("=" * 100)

    # Verify model
    if not MODEL_FILE.exists():
        raise FileNotFoundError(f"Model file not found: {MODEL_FILE}")
    booster = lgb.Booster(model_file=str(MODEL_FILE))
    print(f"Loaded frozen LightGBM Booster ({booster.num_trees()} trees, {booster.num_feature()} features).")

    con = duckdb.connect()
    con.execute("PRAGMA threads=8;")
    con.execute("PRAGMA max_memory='8GB';")

    countries = ["France", "US", "India"]

    total_s1_records = 0
    total_s2_records = 0
    total_s3_records = 0
    total_candidate_pairs = 0
    total_predicted_matches = 0

    country_stats = {}
    source_stats = {"S2": 0, "S3": 0}
    country_source_preds = {}

    score_histogram = {label: 0 for _, _, label in SCORE_BINS}
    accepted_score_histogram = {label: 0 for _, _, label in SCORE_BINS if "0.74" in label or "0.78" in label or "0.80" in label or "0.90" in label or "0.95" in label}

    # Diagnostic sampling buckets
    diagnostic_slices = {
        "slice_a_score_ge_95": [],     # High confidence >= 0.95
        "slice_a_score_90_95": [],     # High confidence 0.90 - 0.95
        "slice_b_threshold_70_74": [], # High-confidence rejected 0.70 - 0.74
        "slice_b_threshold_74_78": [], # Boundary accepted 0.74 - 0.78
        "slice_c_low_conf_acc": [],    # Low-confidence accepted 0.74 - 0.80
        "slice_d_rejected_50_60": [],  # Rejected 0.50 - 0.60
        "slice_e_zero_pred_s1": [],    # S1 with zero predictions
        "slice_e_many_pred_s1": [],    # S1 with >10 predictions
        "slice_f_density_extremes": [], # S1 with very large candidate sets
    }

    # Prepare final output files
    candidate_tsv_path = OUTPUT_DIR / "candidate_pairs.tsv"
    matching_tsv_path = OUTPUT_DIR / "matching_results.tsv"

    # Open writers for candidate_pairs.tsv and matching_results.tsv
    cand_writer = open(candidate_tsv_path, "w", encoding="utf-8")
    cand_writer.write("source1_entity_id\tcandidate_entity_ids\n")

    match_writer = open(matching_tsv_path, "w", encoding="utf-8")
    match_writer.write("source1_entity_id\tmatched_entity_ids\n")

    all_s1_cand_counts = []
    all_s1_pred_counts = []
    zero_pred_s1_count = 0

    for country in countries:
        t_country_start = time.time()
        print("\n" + "=" * 80)
        print(f"PROCESSING COUNTRY: {country.upper()}")
        print("=" * 80)

        # 1. Load S1 for country
        print(f"[{country}] Loading and normalizing Source 1 records...")
        t0 = time.time()
        name_clean = duckdb_clean_name_v1("s1.business_name")
        addr_clean = duckdb_clean_addr_v1("s1.business_address")
        name_sorted = duckdb_sorted_token_expr(name_clean)

        con.execute(f"""
            CREATE OR REPLACE TABLE s1 AS
            SELECT 
                entity_id, business_name, business_address, country,
                {name_clean} AS norm_name,
                {addr_clean} AS norm_addr,
                {name_sorted} AS sorted_name
            FROM read_csv('{DATA_DIR / "test_source1.tsv"}', delim='\\t', header=true, all_varchar=true) s1
            WHERE country = '{country}';
        """)
        s1_cnt = con.execute("SELECT count(*) FROM s1").fetchone()[0]
        total_s1_records += s1_cnt
        print(f"  Loaded {s1_cnt:,} S1 records in {time.time() - t0:.2f}s")

        # 2. Load Targets (S2 + S3) for country
        print(f"[{country}] Loading and normalizing Targets (S2 + S3)...")
        t0 = time.time()
        t_name_clean = duckdb_clean_name_v1("business_name")
        t_addr_clean = duckdb_clean_addr_v1("business_address")
        t_name_sorted = duckdb_sorted_token_expr(t_name_clean)

        con.execute(f"""
            CREATE OR REPLACE TABLE targets AS
            SELECT entity_id, business_name, business_address, country,
                   {t_name_clean} AS norm_name,
                   {t_addr_clean} AS norm_addr,
                   {t_name_sorted} AS sorted_name
            FROM read_csv('{DATA_DIR / "test_source2.tsv"}', delim='\\t', header=true, all_varchar=true)
            WHERE country = '{country}'
            UNION ALL
            SELECT entity_id, business_name, business_address, country,
                   {t_name_clean} AS norm_name,
                   {t_addr_clean} AS norm_addr,
                   {t_name_sorted} AS sorted_name
            FROM read_csv('{DATA_DIR / "test_source3.tsv"}', delim='\\t', header=true, all_varchar=true)
            WHERE country = '{country}';
        """)
        t_cnt = con.execute("SELECT count(*) FROM targets").fetchone()[0]
        s2_cnt = con.execute("SELECT count(*) FROM targets WHERE entity_id LIKE 'S2-%'").fetchone()[0]
        s3_cnt = t_cnt - s2_cnt
        total_s2_records += s2_cnt
        total_s3_records += s3_cnt
        print(f"  Loaded {t_cnt:,} Targets (S2: {s2_cnt:,}, S3: {s3_cnt:,}) in {time.time() - t0:.2f}s")

        # 3. Multi-Pass Blocking (Union 2: C, D, E, F, H, I, J)
        print(f"[{country}] Executing Union 2 blocking passes in DuckDB...")
        t0 = time.time()

        # Pass C
        con.execute("""
            CREATE OR REPLACE TABLE pass_c AS
            SELECT DISTINCT s1.entity_id AS s1_id, t.entity_id AS cand_id
            FROM s1 INNER JOIN targets t ON s1.norm_name = t.norm_name WHERE s1.norm_name != '';
        """)
        # Pass D
        con.execute("""
            CREATE OR REPLACE TABLE pass_d AS
            SELECT DISTINCT s1.entity_id AS s1_id, t.entity_id AS cand_id
            FROM s1 INNER JOIN targets t ON s1.norm_addr = t.norm_addr WHERE s1.norm_addr != '';
        """)
        # Pass E
        con.execute("""
            CREATE OR REPLACE TABLE pass_e AS
            SELECT DISTINCT s1.entity_id AS s1_id, t.entity_id AS cand_id
            FROM s1 INNER JOIN targets t ON s1.sorted_name = t.sorted_name WHERE s1.sorted_name != '';
        """)
        # Pass F (Rare Name Token, DF <= 100)
        con.execute(f"""
            CREATE OR REPLACE TABLE target_tokens AS
            SELECT entity_id, token
            FROM (SELECT entity_id, unnest(string_split(norm_name, ' ')) AS token FROM targets WHERE norm_name != '')
            WHERE LENGTH(token) >= 3 AND token NOT IN {NAME_STOPWORDS_SQL};

            CREATE OR REPLACE TABLE token_df AS
            SELECT token, COUNT(*) AS df FROM target_tokens GROUP BY token;

            CREATE OR REPLACE TABLE s1_rare_token AS
            SELECT s1_id, token, df FROM (
                SELECT s.entity_id AS s1_id, t.token, df.df,
                       ROW_NUMBER() OVER (PARTITION BY s.entity_id ORDER BY df.df ASC, LENGTH(t.token) DESC) AS rnk
                FROM s1 s,
                LATERAL (SELECT unnest(string_split(s.norm_name, ' ')) AS token) t
                INNER JOIN token_df df ON t.token = df.token
                WHERE LENGTH(t.token) >= 3 AND t.token NOT IN {NAME_STOPWORDS_SQL} AND df.df > 0 AND df.df <= 100
            ) WHERE rnk = 1;

            CREATE OR REPLACE TABLE pass_f AS
            SELECT DISTINCT r.s1_id, t.entity_id AS cand_id
            FROM s1_rare_token r INNER JOIN target_tokens t ON r.token = t.token;
        """)
        # Pass H (Rare Addr Token, DF <= 30)
        con.execute(f"""
            CREATE OR REPLACE TABLE addr_target_tokens AS
            SELECT entity_id, token
            FROM (SELECT entity_id, unnest(string_split(norm_addr, ' ')) AS token FROM targets WHERE norm_addr != '')
            WHERE LENGTH(token) >= 4 AND token NOT IN {ADDR_STOPWORDS_SQL} AND NOT regexp_matches(token, '^\\d+$');

            CREATE OR REPLACE TABLE addr_token_df AS
            SELECT token, COUNT(*) AS df FROM addr_target_tokens GROUP BY token;

            CREATE OR REPLACE TABLE s1_rare_addr_token AS
            SELECT s1_id, token, df FROM (
                SELECT s.entity_id AS s1_id, t.token, df.df,
                       ROW_NUMBER() OVER (PARTITION BY s.entity_id ORDER BY df.df ASC, LENGTH(t.token) DESC) AS rnk
                FROM s1 s,
                LATERAL (SELECT unnest(string_split(s.norm_addr, ' ')) AS token) t
                INNER JOIN addr_token_df df ON t.token = df.token
                WHERE LENGTH(t.token) >= 4 AND t.token NOT IN {ADDR_STOPWORDS_SQL}
                  AND NOT regexp_matches(t.token, '^\\d+$')
                  AND df.df > 0 AND df.df <= 30
            ) WHERE rnk = 1;

            CREATE OR REPLACE TABLE pass_h AS
            SELECT DISTINCT r.s1_id, t.entity_id AS cand_id
            FROM s1_rare_addr_token r INNER JOIN addr_target_tokens t ON r.token = t.token;
        """)
        # Pass I (Numeric-Anchor PIN/ZIP, DF <= 200)
        con.execute("""
            CREATE OR REPLACE TABLE target_numeric_anchors AS
            SELECT entity_id, anchor
            FROM (
                SELECT entity_id,
                       UNNEST(regexp_extract_all(COALESCE(norm_addr, ''), '\\b(\\d{5,6})\\b', 1)) AS anchor
                FROM targets WHERE norm_addr != ''
            )
            WHERE CAST(anchor AS INTEGER) < 1900 OR CAST(anchor AS INTEGER) > 2026;

            CREATE OR REPLACE TABLE s1_numeric_anchors AS
            SELECT entity_id AS s1_id, anchor
            FROM (
                SELECT entity_id,
                       UNNEST(regexp_extract_all(COALESCE(norm_addr, ''), '\\b(\\d{5,6})\\b', 1)) AS anchor
                FROM s1 WHERE norm_addr != ''
            )
            WHERE CAST(anchor AS INTEGER) < 1900 OR CAST(anchor AS INTEGER) > 2026;

            CREATE OR REPLACE TABLE anchor_df AS
            SELECT anchor, COUNT(DISTINCT entity_id) AS df
            FROM target_numeric_anchors GROUP BY anchor;

            CREATE OR REPLACE TABLE pass_i AS
            SELECT DISTINCT s.s1_id, t.entity_id AS cand_id
            FROM s1_numeric_anchors s
            INNER JOIN target_numeric_anchors t ON s.anchor = t.anchor
            INNER JOIN anchor_df adf ON adf.anchor = s.anchor
            WHERE adf.df <= 200;
        """)
        # Pass J (Core-Name Sorted Token, DF <= 50)
        con.execute("""
            CREATE OR REPLACE TABLE s1_core AS
            SELECT entity_id,
                array_to_string(list_sort(string_split(
                    TRIM(REGEXP_REPLACE(REGEXP_REPLACE(REGEXP_REPLACE(REGEXP_REPLACE(
                        norm_name,
                        '\\bpvt\\b|\\bprivate\\b|\\bpub\\b|\\bpublic\\b', '', 'g'),
                        '\\bltd\\b|\\blimited\\b|\\bcorp\\b|\\bcorporation\\b|\\binc\\b|\\bincorporated\\b', '', 'g'),
                        '\\bllc\\b|\\bpllc\\b|\\bllp\\b|\\blp\\b|\\bpc\\b|\\bco\\b|\\bcompany\\b', '', 'g'),
                        '\\s+', ' ', 'g')), ' ')), ' ') AS core_sorted_name
            FROM s1;

            CREATE OR REPLACE TABLE targets_core AS
            SELECT entity_id,
                array_to_string(list_sort(string_split(
                    TRIM(REGEXP_REPLACE(REGEXP_REPLACE(REGEXP_REPLACE(REGEXP_REPLACE(
                        norm_name,
                        '\\bpvt\\b|\\bprivate\\b|\\bpub\\b|\\bpublic\\b', '', 'g'),
                        '\\bltd\\b|\\blimited\\b|\\bcorp\\b|\\bcorporation\\b|\\binc\\b|\\bincorporated\\b', '', 'g'),
                        '\\bllc\\b|\\bpllc\\b|\\bllp\\b|\\blp\\b|\\bpc\\b|\\bco\\b|\\bcompany\\b', '', 'g'),
                        '\\s+', ' ', 'g')), ' ')), ' ') AS core_sorted_name
            FROM targets;

            CREATE OR REPLACE TABLE core_df AS
            SELECT core_sorted_name, COUNT(*) AS df
            FROM targets_core WHERE LENGTH(core_sorted_name) >= 5 GROUP BY core_sorted_name;

            CREATE OR REPLACE TABLE pass_j AS
            SELECT DISTINCT s.entity_id AS s1_id, t.entity_id AS cand_id
            FROM s1_core s
            INNER JOIN targets_core t ON s.core_sorted_name = t.core_sorted_name
            INNER JOIN core_df cdf ON cdf.core_sorted_name = s.core_sorted_name
            WHERE cdf.df <= 50;
        """)

        # Consolidate candidate pairs with exact provenance flags
        con.execute("""
            CREATE OR REPLACE TABLE candidate_provenance AS
            SELECT 
                s1_id,
                cand_id,
                MAX(is_c) AS blocked_by_pass_c,
                MAX(is_d) AS blocked_by_pass_d,
                MAX(is_e) AS blocked_by_pass_e,
                MAX(is_f) AS blocked_by_pass_f,
                MAX(is_h) AS blocked_by_pass_h,
                MAX(is_i) AS blocked_by_pass_i,
                MAX(is_j) AS blocked_by_pass_j
            FROM (
                SELECT s1_id, cand_id, 1 AS is_c, 0 AS is_d, 0 AS is_e, 0 AS is_f, 0 AS is_h, 0 AS is_i, 0 AS is_j FROM pass_c
                UNION ALL SELECT s1_id, cand_id, 0, 1, 0, 0, 0, 0, 0 FROM pass_d
                UNION ALL SELECT s1_id, cand_id, 0, 0, 1, 0, 0, 0, 0 FROM pass_e
                UNION ALL SELECT s1_id, cand_id, 0, 0, 0, 1, 0, 0, 0 FROM pass_f
                UNION ALL SELECT s1_id, cand_id, 0, 0, 0, 0, 1, 0, 0 FROM pass_h
                UNION ALL SELECT s1_id, cand_id, 0, 0, 0, 0, 0, 1, 0 FROM pass_i
                UNION ALL SELECT s1_id, cand_id, 0, 0, 0, 0, 0, 0, 1 FROM pass_j
            )
            GROUP BY s1_id, cand_id;
        """)
        cand_pairs_country = con.execute("SELECT count(*) FROM candidate_provenance").fetchone()[0]
        total_candidate_pairs += cand_pairs_country
        print(f"  Union 2 generated {cand_pairs_country:,} unique pairs for {country} in {time.time() - t0:.2f}s")

        # 4. Write candidate_pairs.tsv rows for this country
        print(f"[{country}] Exporting candidate_pairs.tsv rows...")
        t0 = time.time()
        cand_grouped = con.execute("""
            SELECT 
                s1.entity_id AS s1_id,
                COALESCE(string_agg(c.cand_id, ',' ORDER BY c.cand_id), '') AS cands,
                COUNT(c.cand_id) AS n_cands
            FROM s1
            LEFT JOIN candidate_provenance c ON s1.entity_id = c.s1_id
            GROUP BY s1.entity_id
            ORDER BY s1.entity_id;
        """).fetchall()

        country_cands_distribution = []
        for s1_id, cands, n_cands in cand_grouped:
            cand_writer.write(f"{s1_id}\t{cands}\n")
            all_s1_cand_counts.append(n_cands)
            country_cands_distribution.append(n_cands)

        print(f"  Exported candidate pairs for {len(cand_grouped):,} {country} S1 entities in {time.time() - t0:.2f}s")

        # 5. Join candidate pairs with normalized text
        con.execute("""
            CREATE OR REPLACE TABLE pairs_with_text AS
            SELECT 
                p.s1_id, p.cand_id,
                p.blocked_by_pass_c, p.blocked_by_pass_d, p.blocked_by_pass_e,
                p.blocked_by_pass_f, p.blocked_by_pass_h, p.blocked_by_pass_i,
                p.blocked_by_pass_j,
                COALESCE(s1.norm_name, '') AS s1_name,
                COALESCE(s1.norm_addr, '') AS s1_addr,
                COALESCE(s1.country, '') AS s1_country,
                COALESCE(t.norm_name, '') AS cand_name,
                COALESCE(t.norm_addr, '') AS cand_addr,
                COALESCE(t.country, '') AS cand_country,
                s1.business_name AS s1_raw_name,
                s1.business_address AS s1_raw_addr,
                t.business_name AS cand_raw_name,
                t.business_address AS cand_raw_addr,
                CASE WHEN SPLIT_PART(p.cand_id, '-', 1) = 'S2' THEN 1 ELSE 0 END AS cand_is_s2
            FROM candidate_provenance p
            INNER JOIN s1 ON p.s1_id = s1.entity_id
            INNER JOIN targets t ON p.cand_id = t.entity_id;
        """)

        # 6. Chunked Feature Engineering & LightGBM Scoring
        print(f"[{country}] Scoring candidate pairs with LightGBM v2 in batches of {BATCH_SIZE:,}...")
        t0 = time.time()
        
        # Create an accepted matches table in DuckDB to store predictions
        con.execute("""
            CREATE OR REPLACE TABLE accepted_matches (
                s1_id VARCHAR,
                cand_id VARCHAR,
                score FLOAT
            );
        """)

        total_batches = (cand_pairs_country + BATCH_SIZE - 1) // BATCH_SIZE
        country_preds_count = 0
        country_s2_preds = 0
        country_s3_preds = 0

        for b_idx in range(total_batches):
            offset = b_idx * BATCH_SIZE
            t_b0 = time.time()
            batch_df = con.execute(f"""
                SELECT * FROM pairs_with_text LIMIT {BATCH_SIZE} OFFSET {offset};
            """).pl()

            X_batch, s1_ids_b, cand_ids_b = extract_features_for_batch(batch_df)
            probs = booster.predict(X_batch)

            # Update score histograms
            for low, high, label in SCORE_BINS:
                mask = (probs >= low) & (probs < high)
                count_in_bin = int(np.sum(mask))
                score_histogram[label] += count_in_bin
                if low >= THRESHOLD:
                    accepted_score_histogram[label] += count_in_bin

            # Filter accepted matches (prob >= THRESHOLD)
            accepted_mask = probs >= THRESHOLD
            accepted_indices = np.where(accepted_mask)[0]

            if len(accepted_indices) > 0:
                acc_s1 = [s1_ids_b[i] for i in accepted_indices]
                acc_cand = [cand_ids_b[i] for i in accepted_indices]
                acc_scores = [float(probs[i]) for i in accepted_indices]

                country_preds_count += len(accepted_indices)
                for cid in acc_cand:
                    if cid.startswith("S2-"):
                        country_s2_preds += 1
                        source_stats["S2"] += 1
                    else:
                        country_s3_preds += 1
                        source_stats["S3"] += 1

                # Register accepted into DuckDB
                acc_table = pl.DataFrame({"s1_id": acc_s1, "cand_id": acc_cand, "score": acc_scores})
                con.execute("INSERT INTO accepted_matches SELECT * FROM acc_table;")

            # Collect qualitative samples for diagnostic slices
            s1_raw_names = batch_df["s1_raw_name"].to_list()
            s1_raw_addrs = batch_df["s1_raw_addr"].to_list()
            cand_raw_names = batch_df["cand_raw_name"].to_list()
            cand_raw_addrs = batch_df["cand_raw_addr"].to_list()
            blocked_c_arr = batch_df["blocked_by_pass_c"].to_list()
            blocked_d_arr = batch_df["blocked_by_pass_d"].to_list()
            blocked_e_arr = batch_df["blocked_by_pass_e"].to_list()
            blocked_f_arr = batch_df["blocked_by_pass_f"].to_list()
            blocked_h_arr = batch_df["blocked_by_pass_h"].to_list()
            blocked_i_arr = batch_df["blocked_by_pass_i"].to_list()
            blocked_j_arr = batch_df["blocked_by_pass_j"].to_list()

            for i in range(len(probs)):
                p_val = float(probs[i])
                sample_item = {
                    "s1_id": s1_ids_b[i],
                    "cand_id": cand_ids_b[i],
                    "country": country,
                    "score": round(p_val, 4),
                    "s1_name": s1_raw_names[i],
                    "cand_name": cand_raw_names[i],
                    "s1_addr": s1_raw_addrs[i],
                    "cand_addr": cand_raw_addrs[i],
                    "passes": [
                        p_name for p_name, flag in [
                            ("Pass C (Exact Name)", blocked_c_arr[i]),
                            ("Pass D (Exact Addr)", blocked_d_arr[i]),
                            ("Pass E (Sorted Name)", blocked_e_arr[i]),
                            ("Pass F (Rare Name)", blocked_f_arr[i]),
                            ("Pass H (Rare Addr)", blocked_h_arr[i]),
                            ("Pass I (Numeric Anchor)", blocked_i_arr[i]),
                            ("Pass J (Core Name)", blocked_j_arr[i]),
                        ] if flag == 1
                    ]
                }

                if p_val >= 0.95 and len(diagnostic_slices["slice_a_score_ge_95"]) < 50:
                    diagnostic_slices["slice_a_score_ge_95"].append(sample_item)
                elif 0.90 <= p_val < 0.95 and len(diagnostic_slices["slice_a_score_90_95"]) < 50:
                    diagnostic_slices["slice_a_score_90_95"].append(sample_item)
                elif 0.70 <= p_val < 0.74 and len(diagnostic_slices["slice_b_threshold_70_74"]) < 50:
                    diagnostic_slices["slice_b_threshold_70_74"].append(sample_item)
                elif 0.74 <= p_val < 0.78 and len(diagnostic_slices["slice_b_threshold_74_78"]) < 50:
                    diagnostic_slices["slice_b_threshold_74_78"].append(sample_item)
                elif 0.74 <= p_val < 0.80 and len(diagnostic_slices["slice_c_low_conf_acc"]) < 50:
                    diagnostic_slices["slice_c_low_conf_acc"].append(sample_item)
                elif 0.50 <= p_val < 0.60 and len(diagnostic_slices["slice_d_rejected_50_60"]) < 50:
                    diagnostic_slices["slice_d_rejected_50_60"].append(sample_item)

            del batch_df, X_batch
            gc.collect()

            print(f"  Batch [{b_idx + 1}/{total_batches}]: offset {offset:,}, {len(probs):,} pairs scored, {len(accepted_indices):,} accepted (took {time.time() - t_b0:.1f}s)")

        total_predicted_matches += country_preds_count
        country_stats[country] = {
            "s1_records": s1_cnt,
            "target_records": t_cnt,
            "candidate_pairs": cand_pairs_country,
            "predicted_matches": country_preds_count,
            "s2_predictions": country_s2_preds,
            "s3_predictions": country_s3_preds,
            "mean_candidates_per_s1": round(cand_pairs_country / s1_cnt, 2),
            "median_candidates_per_s1": float(np.median(country_cands_distribution)),
            "p95_candidates_per_s1": float(np.percentile(country_cands_distribution, 95)),
            "p99_candidates_per_s1": float(np.percentile(country_cands_distribution, 99)),
            "max_candidates_per_s1": int(np.max(country_cands_distribution)),
        }
        country_source_preds[f"{country}_S2"] = country_s2_preds
        country_source_preds[f"{country}_S3"] = country_s3_preds

        # 7. Write matching_results.tsv rows for this country
        print(f"[{country}] Exporting matching_results.tsv rows...")
        t0 = time.time()
        matches_grouped = con.execute("""
            SELECT 
                s1.entity_id AS s1_id,
                COALESCE(string_agg(m.cand_id, ',' ORDER BY m.cand_id), '') AS matched_ids,
                COUNT(m.cand_id) AS n_matches,
                s1.business_name AS s1_raw_name,
                s1.business_address AS s1_raw_addr
            FROM s1
            LEFT JOIN accepted_matches m ON s1.entity_id = m.s1_id
            GROUP BY s1.entity_id, s1.business_name, s1.business_address
            ORDER BY s1.entity_id;
        """).fetchall()

        for s1_id, matched_ids, n_matches, s1_rname, s1_raddr in matches_grouped:
            match_writer.write(f"{s1_id}\t{matched_ids}\n")
            all_s1_pred_counts.append(n_matches)
            if n_matches == 0:
                zero_pred_s1_count += 1
                if len(diagnostic_slices["slice_e_zero_pred_s1"]) < 40:
                    diagnostic_slices["slice_e_zero_pred_s1"].append({
                        "s1_id": s1_id, "country": country, "s1_name": s1_rname, "s1_addr": s1_raddr
                    })
            elif n_matches >= 10:
                if len(diagnostic_slices["slice_e_many_pred_s1"]) < 30:
                    diagnostic_slices["slice_e_many_pred_s1"].append({
                        "s1_id": s1_id, "country": country, "s1_name": s1_rname, "s1_addr": s1_raddr,
                        "num_predictions": n_matches, "matched_ids": matched_ids.split(",")[:10]
                    })

        # Sample density extremes (very large candidate sets)
        extremes = con.execute("""
            SELECT s1.entity_id, s1.business_name, s1.business_address, count(c.cand_id) AS n_cands
            FROM s1 INNER JOIN candidate_provenance c ON s1.entity_id = c.s1_id
            GROUP BY s1.entity_id, s1.business_name, s1.business_address
            ORDER BY n_cands DESC LIMIT 20;
        """).fetchall()
        for r in extremes:
            if len(diagnostic_slices["slice_f_density_extremes"]) < 30:
                diagnostic_slices["slice_f_density_extremes"].append({
                    "s1_id": r[0], "country": country, "s1_name": r[1], "s1_addr": r[2], "candidate_count": r[3]
                })

        print(f"  Finished {country} in {time.time() - t_country_start:.2f}s ({country_preds_count:,} matches accepted)")

    # Close TSV files
    cand_writer.close()
    match_writer.close()

    # Also copy to workspace root so standard paths work
    import shutil
    shutil.copy(candidate_tsv_path, PROJECT_ROOT / "candidate_pairs.tsv")
    shutil.copy(matching_tsv_path, PROJECT_ROOT / "matching_results.tsv")
    shutil.copy(candidate_tsv_path, PROJECT_ROOT / "output" / "candidate_pairs.tsv")
    shutil.copy(matching_tsv_path, PROJECT_ROOT / "output" / "matching_results.tsv")
    print(f"\nGenerated competition output files:")
    print(f"  - {candidate_tsv_path} ({os.path.getsize(candidate_tsv_path) / (1024*1024):.2f} MB)")
    print(f"  - {matching_tsv_path} ({os.path.getsize(matching_tsv_path) / (1024*1024):.2f} MB)")

    # 8. Overall Summary Statistics
    total_elapsed = time.time() - total_start
    cand_arr = np.array(all_s1_cand_counts, dtype=np.int32)
    pred_arr = np.array(all_s1_pred_counts, dtype=np.int32)

    summary_report = {
        "benchmark": "Phase 8: Frozen Phase 7 Model Test-Set Inference & Audit",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_elapsed_seconds": round(total_elapsed, 2),
        "test_dataset_records": {
            "source1_records": total_s1_records,
            "source2_records": total_s2_records,
            "source3_records": total_s3_records,
            "total_target_records": total_s2_records + total_s3_records,
        },
        "candidate_pairs_statistics": {
            "total_candidate_pairs": total_candidate_pairs,
            "mean_candidates_per_s1": round(float(np.mean(cand_arr)), 2),
            "median_candidates_per_s1": float(np.median(cand_arr)),
            "p95_candidates_per_s1": float(np.percentile(cand_arr, 95)),
            "p99_candidates_per_s1": float(np.percentile(cand_arr, 99)),
            "max_candidates_per_s1": int(np.max(cand_arr)),
            "s1_with_zero_candidates": int(np.sum(cand_arr == 0)),
            "s1_with_zero_candidates_pct": round(float(np.sum(cand_arr == 0) / total_s1_records * 100), 2),
        },
        "predictions_statistics": {
            "total_predicted_matches": total_predicted_matches,
            "mean_predictions_per_s1": round(float(np.mean(pred_arr)), 2),
            "median_predictions_per_s1": float(np.median(pred_arr)),
            "s1_zero_predictions": zero_pred_s1_count,
            "s1_zero_predictions_pct": round(float(zero_pred_s1_count / total_s1_records * 100), 2),
            "s1_one_prediction": int(np.sum(pred_arr == 1)),
            "s1_one_prediction_pct": round(float(np.sum(pred_arr == 1) / total_s1_records * 100), 2),
            "s1_gt_10_predictions": int(np.sum(pred_arr > 10)),
            "s1_gt_50_predictions": int(np.sum(pred_arr > 50)),
            "predictions_by_source": source_stats,
            "predictions_by_country": {c: country_stats[c]["predicted_matches"] for c in countries},
            "predictions_by_country_and_source": country_source_preds,
        },
        "country_breakdown": country_stats,
        "score_distribution_overall": score_histogram,
        "score_distribution_accepted": accepted_score_histogram,
        "model_and_threshold": {
            "model_path": str(MODEL_FILE),
            "optimal_threshold": THRESHOLD,
            "num_trees": booster.num_trees(),
            "num_features": booster.num_feature(),
        }
    }

    report_path = OUTPUT_DIR / "phase7_test_audit_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(summary_report, f, indent=2)
    print(f"\nSaved test audit report to {report_path}")

    slices_path = OUTPUT_DIR / "phase7_diagnostic_slices.json"
    with open(slices_path, "w", encoding="utf-8") as f:
        json.dump(diagnostic_slices, f, indent=2)
    print(f"Saved diagnostic slices to {slices_path}")

    # Print Summary Tables
    print("\n" + "=" * 100)
    print("PHASE 8 TEST INFERENCE SUMMARY REPORT")
    print("=" * 100)
    print(f"Total Test S1 Records : {total_s1_records:,}")
    print(f"Total Test S2 Records : {total_s2_records:,}")
    print(f"Total Test S3 Records : {total_s3_records:,}")
    print(f"Total Candidate Pairs : {total_candidate_pairs:,} (Mean: {summary_report['candidate_pairs_statistics']['mean_candidates_per_s1']} / S1, Med: {summary_report['candidate_pairs_statistics']['median_candidates_per_s1']}, P95: {summary_report['candidate_pairs_statistics']['p95_candidates_per_s1']}, Max: {summary_report['candidate_pairs_statistics']['max_candidates_per_s1']:,})")
    print(f"Total Predicted Matches: {total_predicted_matches:,} (Threshold = {THRESHOLD})")
    print(f"Predictions by Source : S2 = {source_stats['S2']:,} | S3 = {source_stats['S3']:,}")
    print(f"Predictions by Country: France = {country_stats['France']['predicted_matches']:,} | US = {country_stats['US']['predicted_matches']:,} | India = {country_stats['India']['predicted_matches']:,}")
    print(f"Zero-Prediction S1    : {zero_pred_s1_count:,} / {total_s1_records:,} ({summary_report['predictions_statistics']['s1_zero_predictions_pct']}%)")
    print("=" * 100)

    return summary_report, diagnostic_slices


if __name__ == "__main__":
    run_test_inference_pipeline()
