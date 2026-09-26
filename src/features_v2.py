"""
Phase 7 / v2: Pairwise Feature Engineering for Union 2 Candidate Pairs (Amazon ML Challenge 2026).

Extracts 44 features (34 text/string similarity + 2 metadata + 8 provenance features)
for all candidate pairs produced by blocking_v2 (Passes C, D, E, F, H, I, J).
"""

import os
import sys
import time
import json
from pathlib import Path
from typing import Dict, List, Optional
import numpy as np
import duckdb
import polars as pl
import pyarrow as pa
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
    duckdb_core_name_expr,
    duckdb_numeric_anchor_expr,
)
from blocking import get_or_create_val_split
from features import compute_token_and_ngram_stats

DATA_DIR = PROJECT_ROOT / "dataset" / "train"
CONFIG_DIR = PROJECT_ROOT / "configs"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DEFAULT_CANDIDATE_FILE = OUTPUT_DIR / "val_candidate_pairs_v3.tsv"
OUTPUT_FEATURES_FILE = OUTPUT_DIR / "val_pair_features_v2.parquet"
OUTPUT_REPORT_FILE = OUTPUT_DIR / "phase7_feature_report.json"
OUTPUT_SAMPLE_FILE = OUTPUT_DIR / "phase7_feature_sample.csv"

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


def generate_candidate_features_v2(candidate_file: Optional[Path] = None):
    cand_path = candidate_file or DEFAULT_CANDIDATE_FILE
    if not cand_path.exists():
        raise FileNotFoundError(f"Candidate pairs file not found: {cand_path}")

    total_start_time = time.time()
    print("=" * 90)
    print("PHASE 7 / FEATURES V2: PAIRWISE FEATURE ENGINEERING (Union 2: C+D+E+F+H+I+J)")
    print(f"Reading candidate pairs from: {cand_path}")
    print("=" * 90)

    con = duckdb.connect()
    con.execute("PRAGMA threads=4;")

    # 1. Validation split
    val_s1_count = get_or_create_val_split(con)

    # 2. Normalize S1
    print("\n[1/6] Indexing Validation S1 entities (50,000 reference records)...")
    t0 = time.time()
    name_clean = duckdb_clean_name_v1("s1.business_name")
    addr_clean = duckdb_clean_addr_v1("s1.business_address")
    name_sorted = duckdb_sorted_token_expr(name_clean)

    con.execute(f"""
        CREATE OR REPLACE TABLE val_s1 AS
        SELECT 
            s1.entity_id,
            s1.business_name,
            s1.business_address,
            s1.country,
            {name_clean} AS norm_name,
            {addr_clean} AS norm_addr,
            {name_sorted} AS sorted_name
        FROM read_csv('{DATA_DIR / "train_source1.tsv"}', delim='\\t', header=True, all_varchar=True) s1
        INNER JOIN val_s1_ids v ON s1.entity_id = v.entity_id;
    """)
    print(f"Validation S1 records prepared in {time.time() - t0:.2f}s")

    # 3. Targets (all 10.3M records in S2 + S3)
    print("\n[2/6] Loading and indexing Target records (S2 + S3: 10,320,219 records)...")
    t0 = time.time()
    t_name_clean = duckdb_clean_name_v1("business_name")
    t_addr_clean = duckdb_clean_addr_v1("business_address")
    t_name_sorted = duckdb_sorted_token_expr(t_name_clean)

    con.execute(f"""
        CREATE OR REPLACE TABLE targets AS
        SELECT 
            entity_id,
            business_name,
            business_address,
            country,
            {t_name_clean} AS norm_name,
            {t_addr_clean} AS norm_addr,
            {t_name_sorted} AS sorted_name
        FROM read_csv('{DATA_DIR / "train_source2.tsv"}', delim='\\t', header=True, all_varchar=True)
        UNION ALL
        SELECT 
            entity_id,
            business_name,
            business_address,
            country,
            {t_name_clean} AS norm_name,
            {t_addr_clean} AS norm_addr,
            {t_name_sorted} AS sorted_name
        FROM read_csv('{DATA_DIR / "train_source3.tsv"}', delim='\\t', header=True, all_varchar=True);
    """)
    target_count = con.execute("SELECT COUNT(*) FROM targets").fetchone()[0]
    print(f"Loaded {target_count:,} target records in {time.time() - t0:.2f}s")

    # 4. Extract Validation Ground Truth pairs
    print("\n[3/6] Extracting Validation Ground Truth pairs...")
    t0 = time.time()
    con.execute(f"""
        CREATE OR REPLACE TABLE val_ground_truth_pairs AS
        WITH exploded AS (
            SELECT 
                gt.source1_entity_id AS s1_id,
                TRIM(unnest(string_split(gt.matched_entity_ids, ','))) AS cand_id
            FROM read_csv('{DATA_DIR / "train_ground_truth.tsv"}', delim='\\t', header=True, all_varchar=True) gt
            INNER JOIN val_s1_ids v ON gt.source1_entity_id = v.entity_id
            WHERE gt.matched_entity_ids IS NOT NULL AND TRIM(gt.matched_entity_ids) != ''
        )
        SELECT 
            e.s1_id,
            e.cand_id
        FROM exploded e
        INNER JOIN val_s1 s1 ON e.s1_id = s1.entity_id;
    """)
    total_val_tp = con.execute("SELECT COUNT(*) FROM val_ground_truth_pairs").fetchone()[0]
    print(f"Loaded {total_val_tp:,} true validation ground-truth pairs in {time.time() - t0:.2f}s")

    # 5. Load candidate pairs table from TSV
    print("\n[4/6] Loading candidate pairs from blocking_v2 output...")
    t0 = time.time()
    con.execute(f"""
        CREATE OR REPLACE TABLE raw_candidates AS
        SELECT DISTINCT
            source1_entity_id AS s1_id,
            target_entity_id AS cand_id
        FROM read_csv('{cand_path.as_posix()}', delim='\\t', header=True, all_varchar=True);
    """)
    cand_pairs_count = con.execute("SELECT COUNT(*) FROM raw_candidates").fetchone()[0]
    print(f"Loaded {cand_pairs_count:,} candidate pairs in {time.time() - t0:.2f}s")

    # Compute provenance flags directly and efficiently via DuckDB expressions
    print("\nComputing blocking provenance flags for Passes C, D, E, F, H, I, J...")
    t0 = time.time()

    # Step J core names:
    con.execute("""
        CREATE OR REPLACE TABLE s1_core AS
        WITH stripped AS (
            SELECT entity_id, country,
                TRIM(REGEXP_REPLACE(REGEXP_REPLACE(REGEXP_REPLACE(REGEXP_REPLACE(
                    norm_name,
                    '\\bpvt\\b|\\bprivate\\b|\\bpub\\b|\\bpublic\\b', '', 'g'),
                    '\\bltd\\b|\\blimited\\b|\\bcorp\\b|\\bcorporation\\b|\\binc\\b|\\bincorporated\\b', '', 'g'),
                    '\\bllc\\b|\\bpllc\\b|\\bllp\\b|\\blp\\b|\\bpc\\b|\\bco\\b|\\bcompany\\b', '', 'g'),
                    '\\s+', ' ', 'g')) AS stripped_name
            FROM val_s1 WHERE LENGTH(norm_name) >= 4
        )
        SELECT entity_id, country,
            array_to_string(list_sort(string_split(stripped_name, ' ')), ' ') AS core_sorted_name
        FROM stripped WHERE LENGTH(stripped_name) >= 5;

        CREATE OR REPLACE TABLE targets_core AS
        WITH stripped AS (
            SELECT entity_id, country,
                TRIM(REGEXP_REPLACE(REGEXP_REPLACE(REGEXP_REPLACE(REGEXP_REPLACE(
                    norm_name,
                    '\\bpvt\\b|\\bprivate\\b|\\bpub\\b|\\bpublic\\b', '', 'g'),
                    '\\bltd\\b|\\blimited\\b|\\bcorp\\b|\\bcorporation\\b|\\binc\\b|\\bincorporated\\b', '', 'g'),
                    '\\bllc\\b|\\bpllc\\b|\\bllp\\b|\\blp\\b|\\bpc\\b|\\bco\\b|\\bcompany\\b', '', 'g'),
                    '\\s+', ' ', 'g')) AS stripped_name
            FROM targets WHERE LENGTH(norm_name) >= 4
        )
        SELECT entity_id, country,
            array_to_string(list_sort(string_split(stripped_name, ' ')), ' ') AS core_sorted_name
        FROM stripped WHERE LENGTH(stripped_name) >= 5;
    """)

    # Pass F: Rare name tokens
    con.execute(f"""
        CREATE OR REPLACE TABLE target_name_tokens AS
        SELECT entity_id, country, token
        FROM (SELECT entity_id, country, unnest(string_split(norm_name, ' ')) AS token FROM targets WHERE norm_name != '')
        WHERE LENGTH(token) >= 3 AND token NOT IN {NAME_STOPWORDS_SQL};

        CREATE OR REPLACE TABLE name_token_df AS
        SELECT country, token, COUNT(*) AS df
        FROM target_name_tokens GROUP BY country, token;

        CREATE OR REPLACE TABLE s1_rare_name_tokens AS
        SELECT s1_id, country, token
        FROM (
            SELECT s.entity_id AS s1_id, s.country, t.token, df.df,
                   ROW_NUMBER() OVER (PARTITION BY s.entity_id ORDER BY df.df ASC, LENGTH(t.token) DESC) AS rnk
            FROM val_s1 s,
            LATERAL (SELECT unnest(string_split(s.norm_name, ' ')) AS token) t
            INNER JOIN name_token_df df ON s.country = df.country AND t.token = df.token
            WHERE LENGTH(t.token) >= 3 AND t.token NOT IN {NAME_STOPWORDS_SQL} AND df.df > 0 AND df.df <= 100
        ) WHERE rnk = 1;

        CREATE OR REPLACE TABLE pass_f_pairs AS
        SELECT DISTINCT r.s1_id, t.entity_id AS cand_id
        FROM s1_rare_name_tokens r
        INNER JOIN target_name_tokens t ON r.country = t.country AND r.token = t.token;
    """)

    # Pass H: Rare address tokens
    con.execute(f"""
        CREATE OR REPLACE TABLE target_addr_tokens AS
        SELECT entity_id, country, token
        FROM (SELECT entity_id, country, unnest(string_split(norm_addr, ' ')) AS token FROM targets WHERE norm_addr != '')
        WHERE LENGTH(token) >= 4 AND token NOT IN {ADDR_STOPWORDS_SQL} AND NOT regexp_matches(token, '^\\d+$');

        CREATE OR REPLACE TABLE addr_token_df AS
        SELECT country, token, COUNT(*) AS df
        FROM target_addr_tokens GROUP BY country, token;

        CREATE OR REPLACE TABLE s1_rare_addr_tokens AS
        SELECT s1_id, country, token
        FROM (
            SELECT s.entity_id AS s1_id, s.country, t.token, df.df,
                   ROW_NUMBER() OVER (PARTITION BY s.entity_id ORDER BY df.df ASC, LENGTH(t.token) DESC) AS rnk
            FROM val_s1 s,
            LATERAL (SELECT unnest(string_split(s.norm_addr, ' ')) AS token) t
            INNER JOIN addr_token_df df ON s.country = df.country AND t.token = df.token
            WHERE LENGTH(t.token) >= 4 AND t.token NOT IN {ADDR_STOPWORDS_SQL}
              AND NOT regexp_matches(t.token, '^\\d+$')
              AND df.df > 0 AND df.df <= 30
        ) WHERE rnk = 1;

        CREATE OR REPLACE TABLE pass_h_pairs AS
        SELECT DISTINCT r.s1_id, t.entity_id AS cand_id
        FROM s1_rare_addr_tokens r
        INNER JOIN target_addr_tokens t ON r.country = t.country AND r.token = t.token;
    """)

    # Pass I: Numeric anchors (5-6 digits)
    con.execute("""
        CREATE OR REPLACE TABLE target_anchors AS
        SELECT entity_id, country, anchor
        FROM (
            SELECT entity_id, country,
                   UNNEST(regexp_extract_all(COALESCE(norm_addr, ''), '\\b(\\d{5,6})\\b', 1)) AS anchor
            FROM targets WHERE norm_addr != ''
        )
        WHERE NOT (LENGTH(anchor) = 4 AND CAST(anchor AS INTEGER) BETWEEN 1900 AND 2026);

        CREATE OR REPLACE TABLE s1_anchors AS
        SELECT entity_id AS s1_id, country, anchor
        FROM (
            SELECT entity_id, country,
                   UNNEST(regexp_extract_all(COALESCE(norm_addr, ''), '\\b(\\d{5,6})\\b', 1)) AS anchor
            FROM val_s1 WHERE norm_addr != ''
        )
        WHERE NOT (LENGTH(anchor) = 4 AND CAST(anchor AS INTEGER) BETWEEN 1900 AND 2026);

        CREATE OR REPLACE TABLE anchor_df AS
        SELECT country, anchor, COUNT(DISTINCT entity_id) AS df
        FROM target_anchors GROUP BY country, anchor;

        CREATE OR REPLACE TABLE pass_i_pairs AS
        SELECT DISTINCT s.s1_id, t.entity_id AS cand_id
        FROM s1_anchors s
        INNER JOIN target_anchors t ON s.country = t.country AND s.anchor = t.anchor
        INNER JOIN anchor_df adf ON adf.country = s.country AND adf.anchor = s.anchor
        WHERE adf.df <= 200;
    """)

    # Assemble candidate pairs with exact provenance flags for C, D, E, F, H, I, J
    con.execute("""
        CREATE OR REPLACE TABLE candidates_with_provenance AS
        SELECT 
            c.s1_id,
            c.cand_id,
            CASE WHEN s1.norm_name != '' AND s1.norm_name = t.norm_name AND s1.country = t.country THEN 1 ELSE 0 END AS blocked_by_pass_c,
            CASE WHEN s1.norm_addr != '' AND s1.norm_addr = t.norm_addr AND s1.country = t.country THEN 1 ELSE 0 END AS blocked_by_pass_d,
            CASE WHEN s1.sorted_name != '' AND s1.sorted_name = t.sorted_name AND s1.country = t.country THEN 1 ELSE 0 END AS blocked_by_pass_e,
            CASE WHEN f.cand_id IS NOT NULL THEN 1 ELSE 0 END AS blocked_by_pass_f,
            CASE WHEN h.cand_id IS NOT NULL THEN 1 ELSE 0 END AS blocked_by_pass_h,
            CASE WHEN i.cand_id IS NOT NULL THEN 1 ELSE 0 END AS blocked_by_pass_i,
            CASE WHEN s1_c.core_sorted_name != '' AND s1_c.core_sorted_name = t_c.core_sorted_name AND s1.country = t.country THEN 1 ELSE 0 END AS blocked_by_pass_j
        FROM raw_candidates c
        INNER JOIN val_s1 s1 ON c.s1_id = s1.entity_id
        INNER JOIN targets t ON c.cand_id = t.entity_id
        LEFT JOIN s1_core s1_c ON c.s1_id = s1_c.entity_id
        LEFT JOIN targets_core t_c ON c.cand_id = t_c.entity_id
        LEFT JOIN pass_f_pairs f ON c.s1_id = f.s1_id AND c.cand_id = f.cand_id
        LEFT JOIN pass_h_pairs h ON c.s1_id = h.s1_id AND c.cand_id = h.cand_id
        LEFT JOIN pass_i_pairs i ON c.s1_id = i.s1_id AND c.cand_id = i.cand_id;
    """)
    print(f"Provenance flags calculated in {time.time() - t0:.2f}s")

    # Join text and ground truth label into Polars
    print("\n[5/6] Extracting candidate pair text and labels into memory...")
    t0 = time.time()
    pairs_table = con.execute("""
        SELECT 
            p.s1_id,
            p.cand_id,
            p.blocked_by_pass_c,
            p.blocked_by_pass_d,
            p.blocked_by_pass_e,
            p.blocked_by_pass_f,
            p.blocked_by_pass_h,
            p.blocked_by_pass_i,
            p.blocked_by_pass_j,
            COALESCE(s1.norm_name, '') AS s1_name,
            COALESCE(s1.norm_addr, '') AS s1_addr,
            COALESCE(s1.country, '') AS s1_country,
            COALESCE(t.norm_name, '') AS cand_name,
            COALESCE(t.norm_addr, '') AS cand_addr,
            COALESCE(t.country, '') AS cand_country,
            CASE WHEN SPLIT_PART(p.cand_id, '-', 1) = 'S2' THEN 1 ELSE 0 END AS cand_is_s2,
            CASE WHEN gt.cand_id IS NOT NULL THEN 1 ELSE 0 END AS label
        FROM candidates_with_provenance p
        INNER JOIN val_s1 s1 ON p.s1_id = s1.entity_id
        INNER JOIN targets t ON p.cand_id = t.entity_id
        LEFT JOIN val_ground_truth_pairs gt ON p.s1_id = gt.s1_id AND p.cand_id = gt.cand_id
        ORDER BY p.s1_id, p.cand_id;
    """).pl()

    print(f"Extracted Polars DataFrame with {len(pairs_table):,} rows in {time.time() - t0:.2f}s")

    # 6. Vectorized Feature Engineering
    print("\n[6/6] Computing vectorized pairwise features...")
    t0 = time.time()

    s1_ids = pairs_table["s1_id"].to_list()
    cand_ids = pairs_table["cand_id"].to_list()
    blocked_by_c = pairs_table["blocked_by_pass_c"].to_numpy().astype(np.int8)
    blocked_by_d = pairs_table["blocked_by_pass_d"].to_numpy().astype(np.int8)
    blocked_by_e = pairs_table["blocked_by_pass_e"].to_numpy().astype(np.int8)
    blocked_by_f = pairs_table["blocked_by_pass_f"].to_numpy().astype(np.int8)
    blocked_by_h = pairs_table["blocked_by_pass_h"].to_numpy().astype(np.int8)
    blocked_by_i = pairs_table["blocked_by_pass_i"].to_numpy().astype(np.int8)
    blocked_by_j = pairs_table["blocked_by_pass_j"].to_numpy().astype(np.int8)

    cand_is_s2 = pairs_table["cand_is_s2"].to_numpy().astype(np.int8)
    labels = pairs_table["label"].to_numpy().astype(np.int8)

    s1_names = pairs_table["s1_name"].to_list()
    cand_names = pairs_table["cand_name"].to_list()
    s1_addrs = pairs_table["s1_addr"].to_list()
    cand_addrs = pairs_table["cand_addr"].to_list()
    s1_countries = pairs_table["s1_country"].to_list()
    cand_countries = pairs_table["cand_country"].to_list()

    n = len(s1_ids)

    # Country Match
    same_country = np.array([1 if c1 == c2 and c1 != '' else 0 for c1, c2 in zip(s1_countries, cand_countries)], dtype=np.int8)

    # ------------------ NAME FEATURES ------------------
    print("  -> Computing Name Similarity Features...")
    name_exact_match = np.array([1 if (n1 == n2 and n1 != '') else 0 for n1, n2 in zip(s1_names, cand_names)], dtype=np.int8)

    name_s1_len = np.array([len(s) for s in s1_names], dtype=np.int32)
    name_cand_len = np.array([len(s) for s in cand_names], dtype=np.int32)
    name_len_diff = np.abs(name_s1_len - name_cand_len).astype(np.int32)
    name_max_len = np.maximum(name_s1_len, name_cand_len)
    name_min_len = np.minimum(name_s1_len, name_cand_len)
    name_len_ratio = np.divide(name_min_len, name_max_len, out=np.zeros(n, dtype=np.float32), where=name_max_len > 0)

    name_s1_is_missing = np.array([1 if s == '' else 0 for s in s1_names], dtype=np.int8)
    name_cand_is_missing = np.array([1 if s == '' else 0 for s in cand_names], dtype=np.int8)

    # RapidFuzz Name Metrics
    name_fuzz_ratio = np.array([fuzz.ratio(a, b) / 100.0 for a, b in zip(s1_names, cand_names)], dtype=np.float32)
    name_token_sort_ratio = np.array([fuzz.token_sort_ratio(a, b) / 100.0 for a, b in zip(s1_names, cand_names)], dtype=np.float32)
    name_token_set_ratio = np.array([fuzz.token_set_ratio(a, b) / 100.0 for a, b in zip(s1_names, cand_names)], dtype=np.float32)
    name_partial_ratio = np.array([fuzz.partial_ratio(a, b) / 100.0 for a, b in zip(s1_names, cand_names)], dtype=np.float32)
    name_jaro_winkler = np.array([JaroWinkler.similarity(a, b) for a, b in zip(s1_names, cand_names)], dtype=np.float32)
    name_levenshtein_sim = np.array([Levenshtein.normalized_similarity(a, b) for a, b in zip(s1_names, cand_names)], dtype=np.float32)

    # Token overlap and 3-gram similarity for Name
    name_tok_overlap, name_tok_jaccard, name_tok_dice, name_char_3gram_jacc = compute_token_and_ngram_stats(s1_names, cand_names)

    num_passes = (blocked_by_c + blocked_by_d + blocked_by_e + blocked_by_f + blocked_by_h + blocked_by_i + blocked_by_j).astype(np.int8)

    # ------------------ ADDRESS FEATURES ------------------
    print("  -> Computing Address Similarity Features...")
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

    # RapidFuzz Address Metrics (only compute when both present, otherwise 0.0)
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

    print(f"Features computed in {time.time() - t0:.2f}s")

    # ------------------ ASSEMBLE POLARS DATAFRAME ------------------
    print("\nConstructing Polars DataFrame and validating schema...")
    df = pl.DataFrame({
        # Identifiers
        "source1_entity_id": s1_ids,
        "target_entity_id": cand_ids,
        
        # Provenance / Blocking Pass Features (7 passes + count)
        "blocked_by_pass_c": blocked_by_c,
        "blocked_by_pass_d": blocked_by_d,
        "blocked_by_pass_e": blocked_by_e,
        "blocked_by_pass_f": blocked_by_f,
        "blocked_by_pass_h": blocked_by_h,
        "blocked_by_pass_i": blocked_by_i,
        "blocked_by_pass_j": blocked_by_j,
        "num_blocking_passes": num_passes,
        
        # Metadata Features
        "same_country": same_country,
        "cand_is_s2": cand_is_s2,
        
        # Name Similarity Features (17)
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
        
        # Address Similarity Features (17)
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
        
        # Target Ground Truth Label
        "label": labels,
    })

    # ------------------ QUALITY & LEAKAGE CHECKS ------------------
    print("\nRunning comprehensive Quality & Data Leakage checks...")
    total_rows = len(df)
    unique_pairs = df.select(["source1_entity_id", "target_entity_id"]).n_unique()
    assert total_rows == unique_pairs, f"Duplicate pairs detected: {total_rows} rows vs {unique_pairs} unique pairs!"

    pos_count = int(df["label"].sum())
    neg_count = total_rows - pos_count
    pos_rate = pos_count / total_rows if total_rows > 0 else 0.0

    print(f"  * Total candidate rows: {total_rows:,}")
    print(f"  * Unique pairs: {unique_pairs:,}")
    print(f"  * True Positives (label=1): {pos_count:,} ({pos_rate * 100:.2f}%)")
    print(f"  * Hard Negatives (label=0): {neg_count:,} ({(1 - pos_rate) * 100:.2f}%)")
    if pos_count > 0:
        print(f"  * Positive/Negative Ratio: 1 : {neg_count / pos_count:.2f}")

    # Check for nulls, NaNs, or Infinite values in all float feature columns
    feature_cols = [c for c in df.columns if c not in ("source1_entity_id", "target_entity_id", "label")]
    bad_counts = {}
    for col in feature_cols:
        null_cnt = int(df[col].is_null().sum())
        if df[col].dtype in (pl.Float32, pl.Float64):
            nan_cnt = int(df[col].is_nan().sum())
            inf_cnt = int(df[col].is_infinite().sum())
            if null_cnt > 0 or nan_cnt > 0 or inf_cnt > 0:
                bad_counts[col] = {"nulls": null_cnt, "nans": nan_cnt, "infs": inf_cnt}
        elif null_cnt > 0:
            bad_counts[col] = {"nulls": null_cnt}

    assert len(bad_counts) == 0, f"Found null/nan/inf values in features: {bad_counts}"
    print(f"  * Cleanliness: 0 nulls, 0 NaNs, 0 Infs across all {len(feature_cols)} feature columns.")

    # ------------------ SAVE OUTPUTS ------------------
    print(f"\nSaving full feature dataset to {OUTPUT_FEATURES_FILE}...")
    df.write_parquet(OUTPUT_FEATURES_FILE, compression="zstd")
    file_size_mb = os.path.getsize(OUTPUT_FEATURES_FILE) / (1024 * 1024)
    print(f"Saved {OUTPUT_FEATURES_FILE} ({file_size_mb:.2f} MB)")

    # Human-Readable Sample (50 Positives + 50 Negatives)
    pos_df = df.filter(pl.col("label") == 1)
    neg_df = df.filter(pl.col("label") == 0)
    sample_df = pl.concat([
        pos_df.head(50),
        neg_df.head(50),
    ])
    sample_df.write_csv(OUTPUT_SAMPLE_FILE)
    print(f"Saved human-readable sample to {OUTPUT_SAMPLE_FILE} ({len(sample_df)} rows)")

    # Save summary report
    report = {
        "phase": "Phase 7 / v2: Pairwise Feature Engineering",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_elapsed_seconds": round(time.time() - total_start_time, 2),
        "dataset_summary": {
            "validation_s1_entities": val_s1_count,
            "total_candidate_pairs": total_rows,
            "positive_pairs": pos_count,
            "negative_pairs": neg_count,
            "positive_rate": round(pos_rate, 6),
            "negative_rate": round(1 - pos_rate, 6),
            "mean_candidates_per_s1": round(total_rows / val_s1_count, 2),
        },
        "feature_count": len(feature_cols),
        "feature_names": feature_cols,
    }
    with open(OUTPUT_REPORT_FILE, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"Saved phase 7 feature report to {OUTPUT_REPORT_FILE}")

    print(f"\n{'='*90}")
    print(f"FEATURES V2 COMPLETE ({time.time() - total_start_time:.2f}s)")
    print(f"  Total pairs: {total_rows:,}  (Positives: {pos_count:,} | Negatives: {neg_count:,})")
    print(f"  Features: {len(feature_cols)} columns")
    print(f"  Output Parquet: {OUTPUT_FEATURES_FILE}")
    print(f"{'='*90}\n")
    return report


if __name__ == "__main__":
    generate_candidate_features_v2()
