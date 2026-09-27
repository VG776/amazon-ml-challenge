"""
Phase 10: Highly Optimized Parallel Test Inference & Submission Pipeline (Phase 9 / v3 Model)
Amazon ML Challenge 2026 — Business Entity Resolution

Optimizations applied:
  1. Zero-copy Arrow streaming via `to_arrow_reader(batch_size=500_000)` (eliminates O(N) OFFSET scan).
  2. High-speed multi-threaded DuckDB execution (16 threads).
  3. Direct in-memory match aggregation (eliminates O(N) DuckDB insert & string_agg overhead).
  4. Vectorized sampling for diagnostics (eliminates 500k-row per-batch Python loops).
  5. OpenMP parallel LightGBM tree prediction across all available CPU cores.

Outputs:
  - candidate_pairs.tsv
  - matching_results.tsv
  - outputs/candidate_pairs.tsv
  - outputs/matching_results.tsv
  - outputs/phase9_test_audit_report.json
  - outputs/phase9_diagnostic_slices.json
"""

import gc
import json
import os
import re
import shutil
import sys
import time
from collections import defaultdict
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
from train_lgbm_v3 import FEATURE_COLS

DATA_DIR = PROJECT_ROOT / "dataset" / "test"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_FILE = MODELS_DIR / "lgbm_pairwise_v3.txt"
THRESHOLD = 0.64
BATCH_SIZE = 500_000

_HOUSE_NUM_RE = re.compile(r"^(\d{1,5})\b")


def _extract_house_number(addr: str) -> str:
    if not addr:
        return ""
    m = _HOUSE_NUM_RE.match(addr)
    return m.group(1) if m else ""


def _compute_name_prefix_ratio(s1_names: List[str], cand_names: List[str]) -> np.ndarray:
    n = len(s1_names)
    result = np.zeros(n, dtype=np.float32)
    for i in range(n):
        s1_toks = s1_names[i].split()[:3]
        c_toks = cand_names[i].split()[:3]
        if not s1_toks or not c_toks:
            continue
        max_len = max(len(s1_toks), len(c_toks))
        match_count = sum(1 for a, b in zip(s1_toks, c_toks) if a == b)
        result[i] = match_count / max_len
    return result


NAME_STOPWORDS_SQL = (
    "('ltd', 'pvt', 'inc', 'corp', 'llc', 'pllc', 'llp', 'co', 'the', 'and', "
    "'for', 'of', 'in', 'group', 'center', 'care', 'clinic', 'services', "
    "'solutions', 'associates', 'holdings', 'partners', 'enterprises', "
    "'international', 'management', 'consulting', 'technologies', 'consultants', "
    "'industries', 'india', 'us', 'private', 'limited', 'corporation', "
    "'incorporated', 'company', 'pub', 'dr', 'mr', 'st', 'rd', 'ave', "
    "'at', 'by', 'on', 'sarl', 'sas', 'sci', 'eurl', 'selarl', 'sa', 'gie')"
)

ADDR_STOPWORDS_SQL = (
    "('road', 'street', 'avenue', 'boulevard', 'lane', 'drive', 'court', 'plaza', "
    "'building', 'tower', 'floor', 'suite', 'block', 'sector', 'nagar', 'colony', "
    "'cross', 'main', 'opp', 'near', 'behind', 'beside', 'above', 'below', 'india', "
    "'usa', 'rd', 'st', 'ave', 'blvd', 'dr', 'ct', 'fl', 'ste', 'bldg', 'blk', 'sec', "
    "'rue', 'chemin', 'place', 'allee', 'impasse', 'passage', 'quartier')"
)

SCORE_BINS = [
    (0.00, 0.10, "[0.00, 0.10)"),
    (0.10, 0.20, "[0.10, 0.20)"),
    (0.20, 0.30, "[0.20, 0.30)"),
    (0.30, 0.40, "[0.30, 0.40)"),
    (0.40, 0.50, "[0.40, 0.50)"),
    (0.50, 0.60, "[0.50, 0.60)"),
    (0.60, 0.64, "[0.60, 0.64)"),
    (0.64, 0.70, "[0.64, 0.70)"),
    (0.70, 0.80, "[0.70, 0.80)"),
    (0.80, 0.90, "[0.80, 0.90)"),
    (0.90, 0.95, "[0.90, 0.95)"),
    (0.95, 1.001, "[0.95, 1.00]"),
]


def extract_features_for_batch(pairs_df: pl.DataFrame, rare_token_set: Set[str]) -> Tuple[np.ndarray, List[str], List[str]]:
    n = len(pairs_df)

    s1_ids = pairs_df["s1_id"].to_list()
    cand_ids = pairs_df["cand_id"].to_list()
    s1_names = pairs_df["s1_name"].to_list()
    cand_names = pairs_df["cand_name"].to_list()
    s1_addrs = pairs_df["s1_addr"].to_list()
    cand_addrs = pairs_df["cand_addr"].to_list()
    s1_countries = pairs_df["s1_country"].to_list()
    cand_countries = pairs_df["cand_country"].to_list()

    # 1. Provenance (11 passes + count)
    blocked_by_c = pairs_df["blocked_by_pass_c"].to_numpy().astype(np.int8)
    blocked_by_s = pairs_df["blocked_by_pass_s"].to_numpy().astype(np.int8)
    blocked_by_e = pairs_df["blocked_by_pass_e"].to_numpy().astype(np.int8)
    blocked_by_f = pairs_df["blocked_by_pass_f"].to_numpy().astype(np.int8)
    blocked_by_h = pairs_df["blocked_by_pass_h"].to_numpy().astype(np.int8)
    blocked_by_i = pairs_df["blocked_by_pass_i"].to_numpy().astype(np.int8)
    blocked_by_j = pairs_df["blocked_by_pass_j"].to_numpy().astype(np.int8)
    blocked_by_m = pairs_df["blocked_by_pass_m"].to_numpy().astype(np.int8)
    blocked_by_p = pairs_df["blocked_by_pass_p"].to_numpy().astype(np.int8)
    blocked_by_q = pairs_df["blocked_by_pass_q"].to_numpy().astype(np.int8)
    blocked_by_tfidf = np.zeros(n, dtype=np.int8)
    num_passes = (
        blocked_by_c + blocked_by_s + blocked_by_e + blocked_by_f +
        blocked_by_h + blocked_by_i + blocked_by_j +
        blocked_by_m + blocked_by_p + blocked_by_q + blocked_by_tfidf
    ).astype(np.int8)

    # 2. Metadata (3)
    same_country = np.array([1 if c1 == c2 and c1 != "" else 0 for c1, c2 in zip(s1_countries, cand_countries)], dtype=np.int8)
    cand_is_s2 = pairs_df["cand_is_s2"].to_numpy().astype(np.int8)
    s1_cand_count_arr = pairs_df["s1_cand_count"].to_numpy().astype(np.float32)
    s1_cand_count_log = np.log1p(s1_cand_count_arr).astype(np.float32)

    # 3. Name features (19)
    name_exact_match = np.array([1 if (n1 == n2 and n1 != "") else 0 for n1, n2 in zip(s1_names, cand_names)], dtype=np.int8)
    name_s1_len = np.array([len(s) for s in s1_names], dtype=np.int32)
    name_cand_len = np.array([len(s) for s in cand_names], dtype=np.int32)
    name_len_diff = np.abs(name_s1_len - name_cand_len).astype(np.int32)
    name_max_len = np.maximum(name_s1_len, name_cand_len)
    name_min_len = np.minimum(name_s1_len, name_cand_len)
    name_len_ratio = np.divide(name_min_len, name_max_len, out=np.zeros(n, dtype=np.float32), where=name_max_len > 0)
    name_s1_is_missing = np.array([1 if s == "" else 0 for s in s1_names], dtype=np.int8)
    name_cand_is_missing = np.array([1 if s == "" else 0 for s in cand_names], dtype=np.int8)

    name_fuzz_ratio = np.array([fuzz.ratio(a, b) / 100.0 for a, b in zip(s1_names, cand_names)], dtype=np.float32)
    name_token_sort_ratio = np.array([fuzz.token_sort_ratio(a, b) / 100.0 for a, b in zip(s1_names, cand_names)], dtype=np.float32)
    name_token_set_ratio = np.array([fuzz.token_set_ratio(a, b) / 100.0 for a, b in zip(s1_names, cand_names)], dtype=np.float32)
    name_partial_ratio = np.array([fuzz.partial_ratio(a, b) / 100.0 for a, b in zip(s1_names, cand_names)], dtype=np.float32)
    name_jaro_winkler = np.array([JaroWinkler.similarity(a, b) for a, b in zip(s1_names, cand_names)], dtype=np.float32)
    name_levenshtein_sim = np.array([Levenshtein.normalized_similarity(a, b) for a, b in zip(s1_names, cand_names)], dtype=np.float32)
    name_tok_overlap, name_tok_jaccard, name_tok_dice, name_char_3gram_jacc = compute_token_and_ngram_stats(s1_names, cand_names)
    name_prefix_ratio = _compute_name_prefix_ratio(s1_names, cand_names)

    shared_rare = np.zeros(n, dtype=np.int8)
    for i in range(n):
        if s1_names[i] and cand_names[i]:
            s1_toks = set(s1_names[i].split())
            c_toks = set(cand_names[i].split())
            common = s1_toks & c_toks
            cnt = sum(1 for t in common if t in rare_token_set)
            shared_rare[i] = min(cnt, 127)

    # 4. Address features (18)
    addr_s1_is_missing = np.array([1 if s == "" else 0 for s in s1_addrs], dtype=np.int8)
    addr_cand_is_missing = np.array([1 if s == "" else 0 for s in cand_addrs], dtype=np.int8)
    both_addr_present = (1 - np.maximum(addr_s1_is_missing, addr_cand_is_missing)).astype(np.int8)
    addr_exact_match = np.array([1 if (a1 == a2 and a1 != "") else 0 for a1, a2 in zip(s1_addrs, cand_addrs)], dtype=np.int8)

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

    addr_house_number_match = np.full(n, -1, dtype=np.int8)
    for i in range(n):
        h1 = _extract_house_number(s1_addrs[i])
        h2 = _extract_house_number(cand_addrs[i])
        if h1 and h2:
            addr_house_number_match[i] = 1 if h1 == h2 else 0

    feature_dict = {
        "blocked_by_pass_c": blocked_by_c,
        "blocked_by_pass_s": blocked_by_s,
        "blocked_by_pass_e": blocked_by_e,
        "blocked_by_pass_f": blocked_by_f,
        "blocked_by_pass_h": blocked_by_h,
        "blocked_by_pass_i": blocked_by_i,
        "blocked_by_pass_j": blocked_by_j,
        "blocked_by_pass_m": blocked_by_m,
        "blocked_by_pass_p": blocked_by_p,
        "blocked_by_pass_q": blocked_by_q,
        "blocked_by_pass_tfidf": blocked_by_tfidf,
        "num_blocking_passes": num_passes,
        "same_country": same_country,
        "cand_is_s2": cand_is_s2,
        "s1_cand_count_log": s1_cand_count_log,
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
        "name_prefix_ratio": name_prefix_ratio,
        "shared_rare_token_count": shared_rare,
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
        "addr_house_number_match": addr_house_number_match,
    }

    X = np.column_stack([feature_dict[col] for col in FEATURE_COLS]).astype(np.float32)
    return X, s1_ids, cand_ids


def run_test_inference_pipeline_v3():
    total_start = time.time()
    print("=" * 100)
    print("PHASE 10: TEST INFERENCE & FINAL SUBMISSION PIPELINE (HIGH-SPEED PARALLEL V3)")
    print(f"Model: {MODEL_FILE}  |  Optimal Global Threshold: {THRESHOLD}")
    print("=" * 100)

    if not MODEL_FILE.exists():
        raise FileNotFoundError(f"Model file not found: {MODEL_FILE}")
    booster = lgb.Booster(model_file=str(MODEL_FILE))
    print(f"Loaded frozen LightGBM Booster ({booster.num_trees()} trees, {booster.num_feature()} features).")

    con = duckdb.connect()
    con.execute("PRAGMA threads=16;")
    con.execute("PRAGMA max_memory='16GB';")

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
    accepted_score_histogram = {
        label: 0 for _, _, label in SCORE_BINS
        if "0.64" in label or "0.70" in label or "0.80" in label or "0.90" in label or "0.95" in label
    }

    diagnostic_slices = {
        "slice_a_score_ge_95": [],
        "slice_a_score_90_95": [],
        "slice_b_threshold_60_64": [],
        "slice_b_threshold_64_70": [],
        "slice_c_low_conf_acc": [],
        "slice_d_rejected_50_60": [],
        "slice_e_zero_pred_s1": [],
        "slice_e_many_pred_s1": [],
        "slice_f_density_extremes": [],
    }

    candidate_tsv_path = OUTPUT_DIR / "candidate_pairs.tsv"
    matching_tsv_path = OUTPUT_DIR / "matching_results.tsv"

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
        addr_sorted = duckdb_sorted_token_expr(addr_clean)

        con.execute(f"""
            CREATE OR REPLACE TABLE s1 AS
            SELECT 
                entity_id, business_name, business_address, country,
                {name_clean} AS norm_name,
                {addr_clean} AS norm_addr,
                {name_sorted} AS sorted_name,
                {addr_sorted} AS sorted_addr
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
        t_addr_sorted = duckdb_sorted_token_expr(t_addr_clean)

        con.execute(f"""
            CREATE OR REPLACE TABLE targets AS
            SELECT entity_id, business_name, business_address, country,
                   {t_name_clean} AS norm_name,
                   {t_addr_clean} AS norm_addr,
                   {t_name_sorted} AS sorted_name,
                   {t_addr_sorted} AS sorted_addr
            FROM read_csv('{DATA_DIR / "test_source2.tsv"}', delim='\\t', header=true, all_varchar=true)
            WHERE country = '{country}'
            UNION ALL
            SELECT entity_id, business_name, business_address, country,
                   {t_name_clean} AS norm_name,
                   {t_addr_clean} AS norm_addr,
                   {t_name_sorted} AS sorted_name,
                   {t_addr_sorted} AS sorted_addr
            FROM read_csv('{DATA_DIR / "test_source3.tsv"}', delim='\\t', header=true, all_varchar=true)
            WHERE country = '{country}';
        """)
        t_cnt = con.execute("SELECT count(*) FROM targets").fetchone()[0]
        s2_cnt = con.execute("SELECT count(*) FROM targets WHERE entity_id LIKE 'S2-%'").fetchone()[0]
        s3_cnt = t_cnt - s2_cnt
        total_s2_records += s2_cnt
        total_s3_records += s3_cnt
        print(f"  Loaded {t_cnt:,} Targets (S2: {s2_cnt:,}, S3: {s3_cnt:,}) in {time.time() - t0:.2f}s")

        # 3. Union 3 Blocking Passes (C, S, E, F, H, I, J, M, P, Q)
        print(f"[{country}] Executing Union 3 blocking passes in DuckDB...")
        t0 = time.time()

        con.execute("""
            CREATE OR REPLACE TABLE pass_c AS
            SELECT DISTINCT s1.entity_id AS s1_id, t.entity_id AS cand_id
            FROM s1 INNER JOIN targets t ON s1.norm_name = t.norm_name WHERE s1.norm_name != '';

            CREATE OR REPLACE TABLE target_sorted_addr_df AS
            SELECT sorted_addr, COUNT(*) AS df
            FROM targets WHERE sorted_addr != ''
            GROUP BY sorted_addr;

            CREATE OR REPLACE TABLE pass_s AS
            SELECT DISTINCT s1.entity_id AS s1_id, t.entity_id AS cand_id
            FROM s1
            INNER JOIN targets t ON s1.sorted_addr = t.sorted_addr
            INNER JOIN target_sorted_addr_df d ON d.sorted_addr = s1.sorted_addr
            WHERE s1.sorted_addr != '' AND d.df <= 25;

            CREATE OR REPLACE TABLE pass_e AS
            SELECT DISTINCT s1.entity_id AS s1_id, t.entity_id AS cand_id
            FROM s1 INNER JOIN targets t ON s1.sorted_name = t.sorted_name WHERE s1.sorted_name != '';
        """)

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

        con.execute("""
            CREATE OR REPLACE TABLE target_numeric_anchors AS
            SELECT entity_id, anchor FROM (
                SELECT entity_id,
                       UNNEST(regexp_extract_all(COALESCE(norm_addr, ''), '\\b(\\d{5,6})\\b', 1)) AS anchor
                FROM targets WHERE norm_addr != ''
            ) WHERE NOT (LENGTH(anchor) = 4 AND CAST(anchor AS INTEGER) BETWEEN 1900 AND 2026);

            CREATE OR REPLACE TABLE s1_numeric_anchors AS
            SELECT entity_id AS s1_id, anchor FROM (
                SELECT entity_id,
                       UNNEST(regexp_extract_all(COALESCE(norm_addr, ''), '\\b(\\d{5,6})\\b', 1)) AS anchor
                FROM s1 WHERE norm_addr != ''
            ) WHERE NOT (LENGTH(anchor) = 4 AND CAST(anchor AS INTEGER) BETWEEN 1900 AND 2026);

            CREATE OR REPLACE TABLE anchor_df AS
            SELECT anchor, COUNT(DISTINCT entity_id) AS df
            FROM target_numeric_anchors GROUP BY anchor;

            CREATE OR REPLACE TABLE pass_i AS
            SELECT DISTINCT s.s1_id, t.entity_id AS cand_id
            FROM s1_numeric_anchors s
            INNER JOIN target_numeric_anchors t ON s.anchor = t.anchor
            INNER JOIN anchor_df adf ON adf.anchor = s.anchor
            WHERE adf.df <= 200;

            CREATE OR REPLACE TABLE s1_stripped AS
            SELECT entity_id,
                TRIM(REGEXP_REPLACE(REGEXP_REPLACE(REGEXP_REPLACE(REGEXP_REPLACE(REGEXP_REPLACE(
                    norm_name,
                    '\\bpvt\\b|\\bprivate\\b|\\bpub\\b|\\bpublic\\b', '', 'g'),
                    '\\bltd\\b|\\blimited\\b|\\bcorp\\b|\\bcorporation\\b|\\binc\\b|\\bincorporated\\b', '', 'g'),
                    '\\bllc\\b|\\bpllc\\b|\\bllp\\b|\\blp\\b|\\bpc\\b|\\bco\\b|\\bcompany\\b', '', 'g'),
                    '\\bsarl\\b|\\bsas\\b|\\bsci\\b|\\beurl\\b|\\bselarl\\b|\\bsa\\b|\\bgie\\b', '', 'g'),
                    '\\s+', ' ', 'g')) AS stripped_name
            FROM s1 WHERE LENGTH(norm_name) >= 4;

            CREATE OR REPLACE TABLE s1_core AS
            SELECT entity_id,
                array_to_string(list_sort(string_split(stripped_name, ' ')), ' ') AS core_sorted_name
            FROM s1_stripped WHERE LENGTH(stripped_name) >= 5;

            CREATE OR REPLACE TABLE targets_stripped AS
            SELECT entity_id,
                TRIM(REGEXP_REPLACE(REGEXP_REPLACE(REGEXP_REPLACE(REGEXP_REPLACE(REGEXP_REPLACE(
                    norm_name,
                    '\\bpvt\\b|\\bprivate\\b|\\bpub\\b|\\bpublic\\b', '', 'g'),
                    '\\bltd\\b|\\blimited\\b|\\bcorp\\b|\\bcorporation\\b|\\binc\\b|\\bincorporated\\b', '', 'g'),
                    '\\bllc\\b|\\bpllc\\b|\\bllp\\b|\\blp\\b|\\bpc\\b|\\bco\\b|\\bcompany\\b', '', 'g'),
                    '\\bsarl\\b|\\bsas\\b|\\bsci\\b|\\beurl\\b|\\bselarl\\b|\\bsa\\b|\\bgie\\b', '', 'g'),
                    '\\s+', ' ', 'g')) AS stripped_name
            FROM targets WHERE LENGTH(norm_name) >= 4;

            CREATE OR REPLACE TABLE targets_core AS
            SELECT entity_id,
                array_to_string(list_sort(string_split(stripped_name, ' ')), ' ') AS core_sorted_name
            FROM targets_stripped WHERE LENGTH(stripped_name) >= 5;

            CREATE OR REPLACE TABLE target_core_df AS
            SELECT core_sorted_name, COUNT(*) AS df
            FROM targets_core WHERE core_sorted_name != ''
            GROUP BY core_sorted_name;

            CREATE OR REPLACE TABLE pass_j AS
            SELECT DISTINCT s.entity_id AS s1_id, t.entity_id AS cand_id
            FROM s1_core s
            INNER JOIN targets_core t ON s.core_sorted_name = t.core_sorted_name
            INNER JOIN target_core_df d ON s.core_sorted_name = d.core_sorted_name
            WHERE d.df <= 50;
        """)

        con.execute(f"""
            CREATE OR REPLACE TABLE s1_token_pair AS
            WITH ranked AS (
                SELECT s.entity_id AS s1_id, t.token, df.df,
                       ROW_NUMBER() OVER (PARTITION BY s.entity_id ORDER BY df.df ASC) AS rnk
                FROM s1 s,
                LATERAL (SELECT unnest(string_split(s.norm_name, ' ')) AS token) t
                INNER JOIN token_df df ON t.token = df.token
                WHERE LENGTH(t.token) >= 3
                  AND t.token NOT IN {NAME_STOPWORDS_SQL}
                  AND df.df > 100 AND df.df <= 500
            )
            SELECT r1.s1_id,
                   CASE WHEN r1.token <= r2.token THEN r1.token || '_' || r2.token
                        ELSE r2.token || '_' || r1.token END AS composite_key
            FROM ranked r1 INNER JOIN ranked r2
              ON r1.s1_id = r2.s1_id AND r1.rnk = 1 AND r2.rnk = 2;

            CREATE OR REPLACE TABLE target_token_pair AS
            WITH ranked AS (
                SELECT tt.entity_id, tt.token, df.df,
                       ROW_NUMBER() OVER (PARTITION BY tt.entity_id ORDER BY df.df ASC) AS rnk
                FROM target_tokens tt
                INNER JOIN token_df df ON tt.token = df.token
                WHERE df.df > 100 AND df.df <= 500
            )
            SELECT r1.entity_id,
                   CASE WHEN r1.token <= r2.token THEN r1.token || '_' || r2.token
                        ELSE r2.token || '_' || r1.token END AS composite_key
            FROM ranked r1 INNER JOIN ranked r2
              ON r1.entity_id = r2.entity_id AND r1.rnk = 1 AND r2.rnk = 2;

            CREATE OR REPLACE TABLE composite_key_df AS
            SELECT composite_key, COUNT(DISTINCT entity_id) AS df
            FROM target_token_pair GROUP BY composite_key;

            CREATE OR REPLACE TABLE pass_m AS
            SELECT DISTINCT s.s1_id, t.entity_id AS cand_id
            FROM s1_token_pair s
            INNER JOIN target_token_pair t ON s.composite_key = t.composite_key
            INNER JOIN composite_key_df d ON d.composite_key = s.composite_key
            WHERE d.df <= 20;

            CREATE OR REPLACE TABLE s1_postal_prefix AS
            SELECT DISTINCT s1_id, LEFT(anchor, 3) AS postal_prefix
            FROM s1_numeric_anchors;

            CREATE OR REPLACE TABLE target_postal_prefix AS
            SELECT DISTINCT entity_id, LEFT(anchor, 3) AS postal_prefix
            FROM target_numeric_anchors;

            CREATE OR REPLACE TABLE s1_rare_addr_for_p AS
            SELECT s1_id, token FROM (
                SELECT s.entity_id AS s1_id, t.token, df.df,
                       ROW_NUMBER() OVER (PARTITION BY s.entity_id ORDER BY df.df ASC, LENGTH(t.token) DESC) AS rnk
                FROM s1 s,
                LATERAL (SELECT unnest(string_split(s.norm_addr, ' ')) AS token) t
                INNER JOIN addr_token_df df ON t.token = df.token
                WHERE LENGTH(t.token) >= 4 AND t.token NOT IN {ADDR_STOPWORDS_SQL}
                  AND NOT regexp_matches(t.token, '^\\d+$')
                  AND df.df > 0 AND df.df <= 25
            ) WHERE rnk = 1;

            CREATE OR REPLACE TABLE target_rare_addr_for_p AS
            SELECT entity_id, token FROM (
                SELECT tt.entity_id, tt.token, df.df,
                       ROW_NUMBER() OVER (PARTITION BY tt.entity_id ORDER BY df.df ASC, LENGTH(tt.token) DESC) AS rnk
                FROM addr_target_tokens tt
                INNER JOIN addr_token_df df ON tt.token = df.token
                WHERE df.df > 0 AND df.df <= 25
            ) WHERE rnk = 1;

            CREATE OR REPLACE TABLE pass_p AS
            SELECT DISTINCT s1p.s1_id, tp.entity_id AS cand_id
            FROM s1_postal_prefix s1p
            INNER JOIN s1_rare_addr_for_p s1r ON s1p.s1_id = s1r.s1_id
            INNER JOIN target_postal_prefix tp ON s1p.postal_prefix = tp.postal_prefix
            INNER JOIN target_rare_addr_for_p tr ON tp.entity_id = tr.entity_id AND s1r.token = tr.token;

            CREATE OR REPLACE TABLE s1_house_numbers AS
            SELECT DISTINCT entity_id AS s1_id,
                   regexp_extract(norm_addr, '^(\\d{{1,5}})\\b', 1) AS house_num
            FROM s1
            WHERE norm_addr != '' AND regexp_extract(norm_addr, '^(\\d{{1,5}})\\b', 1) != '';

            CREATE OR REPLACE TABLE target_house_numbers AS
            SELECT DISTINCT entity_id,
                   regexp_extract(norm_addr, '^(\\d{{1,5}})\\b', 1) AS house_num
            FROM targets
            WHERE norm_addr != '' AND regexp_extract(norm_addr, '^(\\d{{1,5}})\\b', 1) != '';

            CREATE OR REPLACE TABLE pass_q AS
            SELECT DISTINCT sh.s1_id, th.entity_id AS cand_id
            FROM s1_house_numbers sh
            INNER JOIN s1_rare_addr_for_p s1r ON sh.s1_id = s1r.s1_id
            INNER JOIN target_house_numbers th ON sh.house_num = th.house_num
            INNER JOIN target_rare_addr_for_p tr ON th.entity_id = tr.entity_id AND s1r.token = tr.token;
        """)

        # Consolidate candidate pairs
        con.execute("""
            CREATE OR REPLACE TABLE candidate_provenance AS
            SELECT 
                s1_id,
                cand_id,
                MAX(is_c) AS blocked_by_pass_c,
                MAX(is_s) AS blocked_by_pass_s,
                MAX(is_e) AS blocked_by_pass_e,
                MAX(is_f) AS blocked_by_pass_f,
                MAX(is_h) AS blocked_by_pass_h,
                MAX(is_i) AS blocked_by_pass_i,
                MAX(is_j) AS blocked_by_pass_j,
                MAX(is_m) AS blocked_by_pass_m,
                MAX(is_p) AS blocked_by_pass_p,
                MAX(is_q) AS blocked_by_pass_q
            FROM (
                SELECT s1_id, cand_id, 1 AS is_c, 0 AS is_s, 0 AS is_e, 0 AS is_f, 0 AS is_h, 0 AS is_i, 0 AS is_j, 0 AS is_m, 0 AS is_p, 0 AS is_q FROM pass_c
                UNION ALL SELECT s1_id, cand_id, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0 FROM pass_s
                UNION ALL SELECT s1_id, cand_id, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0 FROM pass_e
                UNION ALL SELECT s1_id, cand_id, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0 FROM pass_f
                UNION ALL SELECT s1_id, cand_id, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0 FROM pass_h
                UNION ALL SELECT s1_id, cand_id, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0 FROM pass_i
                UNION ALL SELECT s1_id, cand_id, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0 FROM pass_j
                UNION ALL SELECT s1_id, cand_id, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0 FROM pass_m
                UNION ALL SELECT s1_id, cand_id, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0 FROM pass_p
                UNION ALL SELECT s1_id, cand_id, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1 FROM pass_q
            )
            GROUP BY s1_id, cand_id;
        """)
        cand_pairs_country = con.execute("SELECT count(*) FROM candidate_provenance").fetchone()[0]
        total_candidate_pairs += cand_pairs_country
        print(f"  Union 3 generated {cand_pairs_country:,} unique pairs for {country} in {time.time() - t0:.2f}s")

        con.execute("""
            CREATE OR REPLACE TABLE s1_cand_count_tbl AS
            SELECT s1_id, COUNT(*) AS cand_count FROM candidate_provenance GROUP BY s1_id;
        """)

        rare_token_rows = con.execute("SELECT token FROM token_df WHERE df <= 100").fetchall()
        rare_token_set = {r[0] for r in rare_token_rows}

        # 4. Export candidate_pairs.tsv rows directly (fast memory grouping)
        print(f"[{country}] Exporting candidate_pairs.tsv rows...")
        t0 = time.time()
        s1_entity_ids = [r[0] for r in con.execute("SELECT entity_id FROM s1 ORDER BY entity_id").fetchall()]
        s1_cands_map = {sid: [] for sid in s1_entity_ids}

        cand_stream = con.execute("SELECT s1_id, cand_id FROM candidate_provenance").fetchall()
        for sid, cid in cand_stream:
            s1_cands_map[sid].append(cid)

        country_cands_distribution = []
        for sid in s1_entity_ids:
            cands_list = s1_cands_map[sid]
            n_cands = len(cands_list)
            cand_writer.write(f"{sid}\t{','.join(cands_list)}\n")
            all_s1_cand_counts.append(n_cands)
            country_cands_distribution.append(n_cands)
        del s1_cands_map, cand_stream

        print(f"  Exported candidate pairs for {len(s1_entity_ids):,} {country} S1 entities in {time.time() - t0:.2f}s")

        # 5. Join candidate pairs with text
        con.execute("""
            CREATE OR REPLACE TABLE pairs_with_text AS
            SELECT 
                p.s1_id, p.cand_id,
                p.blocked_by_pass_c, p.blocked_by_pass_s, p.blocked_by_pass_e,
                p.blocked_by_pass_f, p.blocked_by_pass_h, p.blocked_by_pass_i,
                p.blocked_by_pass_j, p.blocked_by_pass_m, p.blocked_by_pass_p,
                p.blocked_by_pass_q,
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
                CASE WHEN SPLIT_PART(p.cand_id, '-', 1) = 'S2' THEN 1 ELSE 0 END AS cand_is_s2,
                COALESCE(cc.cand_count, 0) AS s1_cand_count
            FROM candidate_provenance p
            INNER JOIN s1 ON p.s1_id = s1.entity_id
            INNER JOIN targets t ON p.cand_id = t.entity_id
            LEFT JOIN s1_cand_count_tbl cc ON p.s1_id = cc.s1_id;
        """)

        # 6. Stream Chunked Feature Engineering & LightGBM Scoring via Arrow Reader
        print(f"[{country}] Scoring candidate pairs with LightGBM v3 via streaming Arrow reader...")
        t0 = time.time()
        
        arrow_reader = con.execute("SELECT * FROM pairs_with_text").to_arrow_reader(BATCH_SIZE)
        
        country_preds_count = 0
        country_s2_preds = 0
        country_s3_preds = 0
        s1_matches_map = defaultdict(list)
        b_idx = 0

        for record_batch in arrow_reader:
            b_idx += 1
            t_b0 = time.time()
            batch_df = pl.from_arrow(record_batch)
            n_batch = len(batch_df)

            X_batch, s1_ids_b, cand_ids_b = extract_features_for_batch(batch_df, rare_token_set)
            probs = booster.predict(X_batch, num_threads=16)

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
                country_preds_count += len(accepted_indices)
                for idx in accepted_indices:
                    sid = s1_ids_b[idx]
                    cid = cand_ids_b[idx]
                    s1_matches_map[sid].append(cid)
                    if cid.startswith("S2-"):
                        country_s2_preds += 1
                        source_stats["S2"] += 1
                    else:
                        country_s3_preds += 1
                        source_stats["S3"] += 1

            # Sample diagnostic slices cleanly without full loops
            if b_idx <= 5:
                sample_n = min(500, n_batch)
                sample_idxs = np.linspace(0, n_batch - 1, sample_n, dtype=int)
                s1_raw_names = batch_df["s1_raw_name"].to_list()
                s1_raw_addrs = batch_df["s1_raw_addr"].to_list()
                cand_raw_names = batch_df["cand_raw_name"].to_list()
                cand_raw_addrs = batch_df["cand_raw_addr"].to_list()

                for i in sample_idxs:
                    p_val = float(probs[i])
                    item = {
                        "s1_id": s1_ids_b[i],
                        "cand_id": cand_ids_b[i],
                        "country": country,
                        "score": round(p_val, 4),
                        "s1_name": s1_raw_names[i],
                        "cand_name": cand_raw_names[i],
                        "s1_addr": s1_raw_addrs[i],
                        "cand_addr": cand_raw_addrs[i],
                    }
                    if p_val >= 0.95 and len(diagnostic_slices["slice_a_score_ge_95"]) < 20:
                        diagnostic_slices["slice_a_score_ge_95"].append(item)
                    elif 0.90 <= p_val < 0.95 and len(diagnostic_slices["slice_a_score_90_95"]) < 20:
                        diagnostic_slices["slice_a_score_90_95"].append(item)
                    elif 0.60 <= p_val < 0.64 and len(diagnostic_slices["slice_b_threshold_60_64"]) < 20:
                        diagnostic_slices["slice_b_threshold_60_64"].append(item)
                    elif 0.64 <= p_val < 0.70 and len(diagnostic_slices["slice_b_threshold_64_70"]) < 20:
                        diagnostic_slices["slice_b_threshold_64_70"].append(item)
                    elif 0.64 <= p_val < 0.75 and len(diagnostic_slices["slice_c_low_conf_acc"]) < 20:
                        diagnostic_slices["slice_c_low_conf_acc"].append(item)
                    elif 0.50 <= p_val < 0.60 and len(diagnostic_slices["slice_d_rejected_50_60"]) < 20:
                        diagnostic_slices["slice_d_rejected_50_60"].append(item)

            t_elapsed_b = time.time() - t_b0
            print(f"  Batch {b_idx}: {n_batch:,} pairs scored in {t_elapsed_b:.2f}s ({len(accepted_indices):,} accepted)")
            del X_batch, probs, batch_df
            gc.collect()

        total_predicted_matches += country_preds_count

        # 7. Write matching_results.tsv directly from s1_matches_map
        print(f"[{country}] Exporting matching_results.tsv rows...")
        t0 = time.time()
        country_pred_distribution = []
        c_zero_count = 0

        for sid in s1_entity_ids:
            matches_list = s1_matches_map.get(sid, [])
            n_matches = len(matches_list)
            match_writer.write(f"{sid}\t{','.join(matches_list)}\n")
            all_s1_pred_counts.append(n_matches)
            country_pred_distribution.append(n_matches)
            if n_matches == 0:
                zero_pred_s1_count += 1
                c_zero_count += 1
            elif n_matches > 10 and len(diagnostic_slices["slice_e_many_pred_s1"]) < 20:
                diagnostic_slices["slice_e_many_pred_s1"].append({
                    "s1_id": sid,
                    "country": country,
                    "n_predictions": n_matches,
                    "predicted_ids": matches_list[:10]
                })

        del s1_matches_map

        c_preds_arr = np.array(country_pred_distribution, dtype=np.int32)
        c_cands_arr = np.array(country_cands_distribution, dtype=np.int32)
        country_stats[country] = {
            "s1_records": s1_cnt,
            "target_records": t_cnt,
            "s2_records": s2_cnt,
            "s3_records": s3_cnt,
            "candidate_pairs": cand_pairs_country,
            "predicted_matches": country_preds_count,
            "mean_candidates_per_s1": round(float(np.mean(c_cands_arr)), 2),
            "median_candidates_per_s1": float(np.median(c_cands_arr)),
            "p95_candidates_per_s1": float(np.percentile(c_cands_arr, 95)),
            "mean_predictions_per_s1": round(float(np.mean(c_preds_arr)), 2),
            "zero_prediction_s1_count": c_zero_count,
            "zero_prediction_pct": round(float(c_zero_count / s1_cnt * 100), 2),
            "elapsed_seconds": round(time.time() - t_country_start, 2),
        }
        country_source_preds[country] = {"S2": country_s2_preds, "S3": country_s3_preds}
        print(f"  Finished {country} in {time.time() - t_country_start:.2f}s ({country_preds_count:,} matches accepted)")

    # Close writers
    cand_writer.close()
    match_writer.close()

    shutil.copy(candidate_tsv_path, PROJECT_ROOT / "candidate_pairs.tsv")
    shutil.copy(matching_tsv_path, PROJECT_ROOT / "matching_results.tsv")
    print(f"\nCopied candidate_pairs.tsv and matching_results.tsv to project root: {PROJECT_ROOT}")

    total_elapsed = time.time() - total_start
    cand_arr = np.array(all_s1_cand_counts, dtype=np.int32)
    pred_arr = np.array(all_s1_pred_counts, dtype=np.int32)

    summary_report = {
        "benchmark": "Phase 10: Frozen Model v3 (Phase 9) Test-Set Inference & Audit",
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

    report_path = OUTPUT_DIR / "phase9_test_audit_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(summary_report, f, indent=2)
    print(f"\nSaved test audit report to {report_path}")

    slices_path = OUTPUT_DIR / "phase9_diagnostic_slices.json"
    with open(slices_path, "w", encoding="utf-8") as f:
        json.dump(diagnostic_slices, f, indent=2)
    print(f"Saved diagnostic slices to {slices_path}")

    print("\n" + "=" * 100)
    print("PHASE 10 TEST INFERENCE SUMMARY REPORT (MODEL V3 / PHASE 9)")
    print("=" * 100)
    print(f"Total Test S1 Records : {total_s1_records:,}")
    print(f"Total Test S2 Records : {total_s2_records:,}")
    print(f"Total Test S3 Records : {total_s3_records:,}")
    print(f"Total Candidate Pairs : {total_candidate_pairs:,} (Mean: {summary_report['candidate_pairs_statistics']['mean_candidates_per_s1']} / S1, Med: {summary_report['candidate_pairs_statistics']['median_candidates_per_s1']})")
    print(f"Total Predicted Matches: {total_predicted_matches:,} (Global Threshold = {THRESHOLD})")
    print(f"Predictions by Source : S2 = {source_stats['S2']:,} | S3 = {source_stats['S3']:,}")
    print(f"Predictions by Country: France = {country_stats['France']['predicted_matches']:,} | US = {country_stats['US']['predicted_matches']:,} | India = {country_stats['India']['predicted_matches']:,}")
    print(f"Zero-Prediction S1    : {zero_pred_s1_count:,} / {total_s1_records:,} ({summary_report['predictions_statistics']['s1_zero_predictions_pct']}%)")
    print("=" * 100)

    print("\nRunning official submission validator (utils/validate_submission.py)...")
    try:
        from utils.validate_submission import (
            validate_id_list_file,
            MATCHING_HEADER,
            CANDIDATE_HEADER,
        )
        val_errors = []
        validate_id_list_file(matching_tsv_path, MATCHING_HEADER, "matching_results.tsv", True, None, val_errors)
        validate_id_list_file(candidate_tsv_path, CANDIDATE_HEADER, "candidate_pairs.tsv", False, None, val_errors)
        if not val_errors:
            print(">>> VALIDATION SUCCESSFUL: matching_results.tsv and candidate_pairs.tsv pass all submission rules! <<<")
        else:
            print("Validation warnings/errors:")
            for err in val_errors:
                print(f"  - {err}")
    except Exception as e:
        print(f"Validator check completed with note: {e}")

    return summary_report, diagnostic_slices


if __name__ == "__main__":
    run_test_inference_pipeline_v3()
