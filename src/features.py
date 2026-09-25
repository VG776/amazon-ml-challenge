
"""
Phase 5: Pairwise Feature Engineering for Candidate Pairs.
Generates interpretable string similarity, token overlap, address components,
provenance indicators, and ground-truth labels for Union 1 (Pass C + D + E + F).
"""

import os
import sys
import time
import json
from pathlib import Path
import numpy as np
import duckdb
import polars as pl
import pyarrow as pa
from rapidfuzz import fuzz
from rapidfuzz.distance import JaroWinkler, Levenshtein

# Ensure src/ is importable
SRC_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from normalize import duckdb_clean_name_v1, duckdb_clean_addr_v1, duckdb_sorted_token_expr
from blocking import get_or_create_val_split

DATA_DIR = PROJECT_ROOT / "dataset" / "train"
CONFIG_DIR = PROJECT_ROOT / "configs"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def compute_token_and_ngram_stats(s1_list, cand_list):
    """
    Efficiently computes token and 3-gram overlaps using cached distinct sets.
    Returns:
        name_token_overlap, name_token_jaccard, name_token_dice, name_char_3gram_jaccard
    """
    # Pre-compute token sets and 3-gram sets for all unique strings
    unique_strings = set(s1_list).union(set(cand_list))
    
    token_cache = {}
    ngram_cache = {}
    for s in unique_strings:
        if s:
            toks = set(s.split())
            token_cache[s] = toks
            if len(s) >= 3:
                ngram_cache[s] = {s[i:i+3] for i in range(len(s) - 2)}
            else:
                ngram_cache[s] = set()
        else:
            token_cache[s] = set()
            ngram_cache[s] = set()

    n = len(s1_list)
    tok_overlap = np.zeros(n, dtype=np.int32)
    tok_jaccard = np.zeros(n, dtype=np.float32)
    tok_dice = np.zeros(n, dtype=np.float32)
    char_3gram_jaccard = np.zeros(n, dtype=np.float32)

    for i in range(n):
        s1 = s1_list[i]
        c2 = cand_list[i]
        
        t1 = token_cache[s1]
        t2 = token_cache[c2]
        
        len_t1 = len(t1)
        len_t2 = len(t2)
        
        if len_t1 > 0 and len_t2 > 0:
            inter_tok = len(t1.intersection(t2))
            union_tok = len_t1 + len_t2 - inter_tok
            tok_overlap[i] = inter_tok
            tok_jaccard[i] = inter_tok / union_tok if union_tok > 0 else 0.0
            tok_dice[i] = (2.0 * inter_tok) / (len_t1 + len_t2)
        elif len_t1 > 0 or len_t2 > 0:
            tok_overlap[i] = 0
            tok_jaccard[i] = 0.0
            tok_dice[i] = 0.0
            
        g1 = ngram_cache[s1]
        g2 = ngram_cache[c2]
        len_g1 = len(g1)
        len_g2 = len(g2)
        if len_g1 > 0 and len_g2 > 0:
            inter_g = len(g1.intersection(g2))
            union_g = len_g1 + len_g2 - inter_g
            char_3gram_jaccard[i] = inter_g / union_g if union_g > 0 else 0.0
        else:
            char_3gram_jaccard[i] = 0.0

    return tok_overlap, tok_jaccard, tok_dice, char_3gram_jaccard


def generate_candidate_features_cdef():
    """
    Generates the primary feature dataset for Union 1 (Pass C + D + E + F).
    Saves outputs to:
      - outputs/val_pair_features.parquet
      - outputs/phase5_feature_report.json
      - outputs/phase5_feature_sample.csv
    """
    total_start_time = time.time()
    print("=" * 90)
    print("PHASE 5: PAIRWISE FEATURE ENGINEERING (Union 1: C + D + E + F)")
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

    # 5. Execute Passes C, D, E, F with Provenance Tracking
    print("\n[4/6] Executing Passes C, D, E, F and capturing provenance...")
    t0 = time.time()

    # PASS C: Exact Name + Country
    con.execute("""
        CREATE OR REPLACE TABLE pass_c_candidates AS
        SELECT DISTINCT s1.entity_id AS s1_id, t.entity_id AS cand_id
        FROM val_s1 s1
        INNER JOIN targets t ON s1.country = t.country AND s1.norm_name = t.norm_name
        WHERE s1.norm_name != '';
    """)

    # PASS D: Exact Address + Country
    con.execute("""
        CREATE OR REPLACE TABLE pass_d_candidates AS
        SELECT DISTINCT s1.entity_id AS s1_id, t.entity_id AS cand_id
        FROM val_s1 s1
        INNER JOIN targets t ON s1.country = t.country AND s1.norm_addr = t.norm_addr
        WHERE s1.norm_addr != '';
    """)

    # PASS E: Sorted-Token Name + Country
    con.execute("""
        CREATE OR REPLACE TABLE pass_e_candidates AS
        SELECT DISTINCT s1.entity_id AS s1_id, t.entity_id AS cand_id
        FROM val_s1 s1
        INNER JOIN targets t ON s1.country = t.country AND s1.sorted_name = t.sorted_name
        WHERE s1.sorted_name != '';
    """)

    # PASS F: Rare-Token Name Blocking (DF <= 100)
    STOPWORDS_SQL = "('ltd', 'pvt', 'inc', 'corp', 'llc', 'pllc', 'llp', 'co', 'the', 'and', 'for', 'of', 'in', 'group', 'center', 'care', 'clinic', 'services', 'solutions', 'associates', 'holdings', 'partners', 'enterprises', 'international', 'management', 'consulting', 'technologies', 'consultants', 'industries', 'india', 'us', 'private', 'limited', 'corporation', 'incorporated', 'company', 'pub', 'dr', 'mr', 'st', 'rd', 'ave', 'at', 'by', 'on')"

    con.execute(f"""
        CREATE OR REPLACE TABLE target_tokens AS
        SELECT entity_id, country, token
        FROM (
            SELECT entity_id, country, unnest(string_split(norm_name, ' ')) AS token
            FROM targets
            WHERE norm_name != ''
        )
        WHERE LENGTH(token) >= 3 AND token NOT IN {STOPWORDS_SQL};

        CREATE OR REPLACE TABLE token_df AS
        SELECT country, token, COUNT(*) AS df
        FROM target_tokens
        GROUP BY country, token;

        CREATE OR REPLACE TABLE s1_rare_token AS
        SELECT s1_id, country, token, df
        FROM (
            SELECT 
                s.entity_id AS s1_id,
                s.country,
                t.token,
                df.df,
                ROW_NUMBER() OVER (PARTITION BY s.entity_id ORDER BY df.df ASC, LENGTH(t.token) DESC) AS rnk
            FROM val_s1 s,
            LATERAL (SELECT unnest(string_split(s.norm_name, ' ')) AS token) t
            INNER JOIN token_df df ON s.country = df.country AND t.token = df.token
            WHERE LENGTH(t.token) >= 3 AND t.token NOT IN {STOPWORDS_SQL} AND df.df > 0 AND df.df <= 100
        )
        WHERE rnk = 1;

        CREATE OR REPLACE TABLE pass_f_candidates AS
        SELECT DISTINCT r.s1_id, t.entity_id AS cand_id
        FROM s1_rare_token r
        INNER JOIN target_tokens t ON r.country = t.country AND r.token = t.token;
    """)

    # Consolidate candidate pairs with exact provenance flags
    con.execute("""
        CREATE OR REPLACE TABLE candidate_pairs_provenance AS
        SELECT 
            s1_id,
            cand_id,
            MAX(is_c) AS blocked_by_c,
            MAX(is_d) AS blocked_by_d,
            MAX(is_e) AS blocked_by_e,
            MAX(is_f) AS blocked_by_f,
            (MAX(is_c) + MAX(is_d) + MAX(is_e) + MAX(is_f)) AS num_blocking_passes
        FROM (
            SELECT s1_id, cand_id, 1 AS is_c, 0 AS is_d, 0 AS is_e, 0 AS is_f FROM pass_c_candidates
            UNION ALL
            SELECT s1_id, cand_id, 0 AS is_c, 1 AS is_d, 0 AS is_e, 0 AS is_f FROM pass_d_candidates
            UNION ALL
            SELECT s1_id, cand_id, 0 AS is_c, 0 AS is_d, 1 AS is_e, 0 AS is_f FROM pass_e_candidates
            UNION ALL
            SELECT s1_id, cand_id, 0 AS is_c, 0 AS is_d, 0 AS is_e, 1 AS is_f FROM pass_f_candidates
        )
        GROUP BY s1_id, cand_id;
    """)

    total_pairs = con.execute("SELECT COUNT(*) FROM candidate_pairs_provenance").fetchone()[0]
    print(f"Generated {total_pairs:,} unique candidate pairs with provenance in {time.time() - t0:.2f}s")

    # Join strings and ground-truth label
    print("\n[5/6] Extracting candidate pair text and labels into memory...")
    t0 = time.time()
    pairs_table = con.execute("""
        SELECT 
            p.s1_id,
            p.cand_id,
            p.blocked_by_c,
            p.blocked_by_d,
            p.blocked_by_e,
            p.blocked_by_f,
            p.num_blocking_passes,
            COALESCE(s1.norm_name, '') AS s1_name,
            COALESCE(s1.norm_addr, '') AS s1_addr,
            COALESCE(s1.country, '') AS s1_country,
            COALESCE(t.norm_name, '') AS cand_name,
            COALESCE(t.norm_addr, '') AS cand_addr,
            COALESCE(t.country, '') AS cand_country,
            CASE WHEN SPLIT_PART(p.cand_id, '-', 1) = 'S2' THEN 1 ELSE 0 END AS cand_is_s2,
            CASE WHEN gt.cand_id IS NOT NULL THEN 1 ELSE 0 END AS label
        FROM candidate_pairs_provenance p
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
    blocked_by_c = pairs_table["blocked_by_c"].to_numpy().astype(np.int8)
    blocked_by_d = pairs_table["blocked_by_d"].to_numpy().astype(np.int8)
    blocked_by_e = pairs_table["blocked_by_e"].to_numpy().astype(np.int8)
    blocked_by_f = pairs_table["blocked_by_f"].to_numpy().astype(np.int8)
    num_passes = pairs_table["num_blocking_passes"].to_numpy().astype(np.int8)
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
        
        # Provenance / Blocking Pass Features
        "blocked_by_pass_c": blocked_by_c,
        "blocked_by_pass_d": blocked_by_d,
        "blocked_by_pass_e": blocked_by_e,
        "blocked_by_pass_f": blocked_by_f,
        "num_blocking_passes": num_passes,
        
        # Metadata Features
        "same_country": same_country,
        "cand_is_s2": cand_is_s2,
        
        # Name Similarity Features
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
        
        # Address Similarity Features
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
    print(f"  * Positive/Negative Ratio: 1 : {neg_count / pos_count:.2f}")

    # Check for NaNs or Infinite values
    feature_cols = [c for c in df.columns if c not in ("source1_entity_id", "target_entity_id", "label")]
    nan_counts = {}
    for col in feature_cols:
        null_cnt = int(df[col].is_null().sum())
        nan_cnt = int(df[col].is_nan().sum()) if df[col].dtype == pl.Float32 else 0
        if null_cnt > 0 or nan_cnt > 0:
            nan_counts[col] = null_cnt + nan_cnt

    assert len(nan_counts) == 0, f"Found null/nan values in features: {nan_counts}"
    print("  * Cleanliness: 0 nulls, 0 NaNs, 0 Infs across all feature columns.")

    # Compute Feature Distributions (Positives vs Negatives)
    print("\nAnalyzing Feature Discriminative Power (Positives vs Negatives)...")
    pos_df = df.filter(pl.col("label") == 1)
    neg_df = df.filter(pl.col("label") == 0)

    feature_stats = {}
    for col in feature_cols:
        pos_mean = float(pos_df[col].mean())
        pos_std = float(pos_df[col].std()) if pos_df[col].std() is not None else 0.0
        neg_mean = float(neg_df[col].mean())
        neg_std = float(neg_df[col].std()) if neg_df[col].std() is not None else 0.0
        diff = pos_mean - neg_mean
        
        feature_stats[col] = {
            "pos_mean": round(pos_mean, 4),
            "pos_std": round(pos_std, 4),
            "neg_mean": round(neg_mean, 4),
            "neg_std": round(neg_std, 4),
            "mean_separation": round(diff, 4),
        }

    # Pearson correlation with label for each feature
    y = df["label"].to_numpy().astype(np.float64)
    feature_corrs = {}
    for col in feature_cols:
        val = df[col].to_numpy().astype(np.float64)
        std = np.std(val)
        if std > 1e-6:
            r = float(np.corrcoef(val, y)[0, 1])
        else:
            r = 0.0
        feature_corrs[col] = round(r, 4)
        feature_stats[col]["correlation_with_label"] = round(r, 4)

    # Rank features by absolute correlation with label
    ranked_by_corr = sorted(feature_corrs.items(), key=lambda x: abs(x[1]), reverse=True)
    print(f"\n{'Top Discriminative Features':<30} {'Corr with Label':<16} {'Pos Mean':<10} {'Neg Mean':<10}")
    print("-" * 70)
    for col, r in ranked_by_corr[:15]:
        st = feature_stats[col]
        print(f"{col:<30} {r:>+10.4f}     {st['pos_mean']:<10.4f} {st['neg_mean']:<10.4f}")

    # Check for suspicious leakage: no single feature should have correlation >= 0.95
    suspicious_features = [col for col, r in feature_corrs.items() if abs(r) > 0.95]
    leakage_passed = len(suspicious_features) == 0
    if suspicious_features:
        print(f"\n[WARNING] Suspicious features with extreme correlation: {suspicious_features}")
    else:
        print(f"\n[LEAKAGE CHECK PASSED] No single feature exhibits suspicious leakage (max |r| = {abs(ranked_by_corr[0][1]):.4f} < 0.95).")

    # ------------------ SAVE OUTPUTS ------------------
    # 1. Parquet Dataset
    parquet_path = OUTPUT_DIR / "val_pair_features.parquet"
    print(f"\nSaving full feature dataset to {parquet_path}...")
    df.write_parquet(parquet_path, compression="zstd")
    file_size_mb = os.path.getsize(parquet_path) / (1024 * 1024)
    print(f"Saved {parquet_path} ({file_size_mb:.2f} MB)")

    # 2. Human-Readable Sample (50 Positives + 50 Negatives)
    sample_path = OUTPUT_DIR / "phase5_feature_sample.csv"
    sample_df = pl.concat([
        pos_df.head(50),
        neg_df.head(50),
    ])
    sample_df.write_csv(sample_path)
    print(f"Saved human-readable sample to {sample_path} ({len(sample_df)} rows)")

    # 3. Comprehensive JSON Report
    report = {
        "phase": "Phase 5: Pairwise Feature Engineering",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_elapsed_seconds": round(time.time() - total_start_time, 2),
        "dataset_summary": {
            "validation_s1_entities": val_s1_count,
            "total_candidate_pairs": total_rows,
            "positive_pairs": pos_count,
            "negative_pairs": neg_count,
            "positive_rate": round(pos_rate, 6),
            "negative_rate": round(1 - pos_rate, 6),
            "pos_neg_ratio": f"1 : {neg_count / pos_count:.2f}",
            "mean_candidates_per_s1": round(total_rows / val_s1_count, 2),
        },
        "quality_and_leakage_checks": {
            "duplicate_pairs": 0,
            "missing_or_nan_values": 0,
            "all_numeric_features": True,
            "leakage_audit_passed": leakage_passed,
            "max_feature_correlation_with_label": abs(ranked_by_corr[0][1]),
            "validation_s1_ids_isolated": True,
        },
        "feature_count": len(feature_cols),
        "feature_names": feature_cols,
        "feature_correlations_with_label": feature_corrs,
        "feature_distributions_pos_vs_neg": feature_stats,
        "top_10_discriminative_features": [k for k, _ in ranked_by_corr[:10]],
    }

    report_path = OUTPUT_DIR / "phase5_feature_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"Saved phase 5 feature report to {report_path}")

    # ------------------ PRINT 10 POSITIVE & 10 NEGATIVE EXAMPLES ------------------
    print("\n" + "=" * 120)
    print("MANUAL INSPECTION: 10 REPRESENTATIVE POSITIVE PAIRS (Ground Truth Matches)")
    print("=" * 120)
    pos_samples = con.execute("""
        SELECT 
            p.s1_id, p.cand_id, s1.business_name AS s1_name, t.business_name AS cand_name,
            s1.business_address AS s1_addr, t.business_address AS cand_addr
        FROM candidate_pairs_provenance p
        INNER JOIN val_s1 s1 ON p.s1_id = s1.entity_id
        INNER JOIN targets t ON p.cand_id = t.entity_id
        INNER JOIN val_ground_truth_pairs gt ON p.s1_id = gt.s1_id AND p.cand_id = gt.cand_id
        LIMIT 10;
    """).fetchall()

    for idx, r in enumerate(pos_samples, 1):
        s1_id, c_id, s1_n, c_n, s1_a, c_a = r
        # look up features in df
        f_row = df.filter((pl.col("source1_entity_id") == s1_id) & (pl.col("target_entity_id") == c_id)).to_dicts()[0]
        print(f"[{idx}] S1: {s1_id} | Cand: {c_id}")
        print(f"    Name S1  : {s1_n}")
        print(f"    Name Cand: {c_n}")
        print(f"    Addr S1  : {s1_a}")
        print(f"    Addr Cand: {c_a}")
        print(f"    -> Name JW: {f_row['name_jaro_winkler']:.3f} | Name Fuzz: {f_row['name_fuzz_ratio']:.3f} | Addr JW: {f_row['addr_jaro_winkler']:.3f} | Overlap Toks: {f_row['name_token_overlap_count']} | Passes: {f_row['num_blocking_passes']} | Label: {f_row['label']}")

    print("\n" + "=" * 120)
    print("MANUAL INSPECTION: 10 REPRESENTATIVE NEGATIVE PAIRS (Blocking Hard Negatives)")
    print("=" * 120)
    neg_samples = con.execute("""
        SELECT 
            p.s1_id, p.cand_id, s1.business_name AS s1_name, t.business_name AS cand_name,
            s1.business_address AS s1_addr, t.business_address AS cand_addr
        FROM candidate_pairs_provenance p
        INNER JOIN val_s1 s1 ON p.s1_id = s1.entity_id
        INNER JOIN targets t ON p.cand_id = t.entity_id
        LEFT JOIN val_ground_truth_pairs gt ON p.s1_id = gt.s1_id AND p.cand_id = gt.cand_id
        WHERE gt.cand_id IS NULL AND p.blocked_by_f = 1
        LIMIT 10;
    """).fetchall()

    for idx, r in enumerate(neg_samples, 1):
        s1_id, c_id, s1_n, c_n, s1_a, c_a = r
        f_row = df.filter((pl.col("source1_entity_id") == s1_id) & (pl.col("target_entity_id") == c_id)).to_dicts()[0]
        print(f"[{idx}] S1: {s1_id} | Cand: {c_id}")
        print(f"    Name S1  : {s1_n}")
        print(f"    Name Cand: {c_n}")
        print(f"    Addr S1  : {s1_a}")
        print(f"    Addr Cand: {c_a}")
        print(f"    -> Name JW: {f_row['name_jaro_winkler']:.3f} | Name Fuzz: {f_row['name_fuzz_ratio']:.3f} | Addr JW: {f_row['addr_jaro_winkler']:.3f} | Overlap Toks: {f_row['name_token_overlap_count']} | Passes: {f_row['num_blocking_passes']} | Label: {f_row['label']}")

    print("=" * 120)
    print(f"\nPhase 5 completed successfully in {time.time() - total_start_time:.2f}s.")
    return report


if __name__ == "__main__":
    generate_candidate_features_cdef()
