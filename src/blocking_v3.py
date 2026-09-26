"""
Phase 9 / v3 (feature/saatwik-2) — Pareto-Optimal Adaptive Blocking v3 (Amazon ML Challenge 2026).

MAJOR CHANGES vs old v3 (Union 3):
  1. DROPPED  Passes K, L, N, O  — all had <2% incremental density, adding
     60K noisy candidates for <422 true hits.  Empirically proven waste.

  2. FIXED   Pass D (now Pass S) — old code compared UNSORTED norm_addr strings,
     which fails on token-order permutations ('1379 Ash St Fayetteville AR' vs
     '1379 ASH ST AR FAYETTEVILLE').  New Pass S sorts address tokens and
     joins on the sorted key with DF <= 25.  Diagnostic query proved
     +2,356 brand-new true hits at 10.04% density in 3.7 seconds.

  3. ADDED   Pass P — postal_prefix (first 3 chars of ZIP/PIN) + rarest
     address token (DF <= 25).  Extends Pass M's high-precision pattern
     (23.6% density) to address-dominant failures.

  4. ADDED   Pass Q — house/building number + rarest address token (DF <= 25).
     Catches matches where name diverges but address structure is identical.

  5. ADDED   TF-IDF Fallback — for S1 with ≤3 candidates from SQL passes,
     char 3-5 gram TF-IDF retrieval (top-15, cosine >= 0.65, same country).
     Catches OCR typos, transliteration, French words language-agnostically.

Architecture:
  - Country always open-set string. No hard-coded country lists.
  - No external data. Fully offline.

  6. ADDED   Pass R — 3-digit postal prefix + first 3 chars of core (suffix-stripped)
     business name, DF <= 50.  Catches transliteration and OCR typos within same
     postal region without heavy TF-IDF.  Executes in < 2 seconds in DuckDB.

Output:
  - val_candidate_pairs_v4.tsv  (Union 4: C+S+E+F+H+I+J+M+P+Q+R+TFIDF)
  - blocking_v3_report.json
"""

import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, Set, List, Tuple

import duckdb
import numpy as np

SRC_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from normalize import (
    duckdb_clean_name_v1,
    duckdb_clean_addr_v1,
    duckdb_sorted_token_expr,
)

DATA_DIR = PROJECT_ROOT / "dataset" / "train"
CONFIG_DIR = PROJECT_ROOT / "configs"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

VAL_S1_FILE = CONFIG_DIR / "val_s1_ids.parquet"
REPORT_FILE = OUTPUT_DIR / "blocking_v3_report.json"
TSV_FILE = OUTPUT_DIR / "val_candidate_pairs_v4.tsv"

# Set to True to enable TF-IDF n-gram fallback (default False: 10 SQL passes reach 71.93% recall in 17s)
ENABLE_TFIDF_FALLBACK = False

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


def evaluate_recall(con, cand_table, total_gt):
    n_pairs = con.execute(f"SELECT COUNT(*) FROM {cand_table}").fetchone()[0]
    hits = con.execute(f"""
        SELECT COUNT(*) FROM {cand_table} c
        INNER JOIN val_gt g ON c.s1_id = g.s1_id AND c.cand_id = g.cand_id
    """).fetchone()[0]
    recall = hits / total_gt if total_gt > 0 else 0.0
    density = hits / n_pairs * 100 if n_pairs > 0 else 0.0
    return {
        "candidate_pairs": n_pairs,
        "true_hits": hits,
        "candidate_recall_pct": round(recall * 100, 2),
        "positive_density_pct": round(density, 2),
    }


def evaluate_incremental(con, new_table, baseline_table, total_gt):
    new_pairs = con.execute(f"""
        SELECT COUNT(*) FROM {new_table} n
        WHERE NOT EXISTS (
            SELECT 1 FROM {baseline_table} b WHERE b.s1_id = n.s1_id AND b.cand_id = n.cand_id
        )
    """).fetchone()[0]
    new_hits = con.execute(f"""
        SELECT COUNT(*) FROM {new_table} n
        INNER JOIN val_gt g ON n.s1_id = g.s1_id AND n.cand_id = g.cand_id
        WHERE NOT EXISTS (
            SELECT 1 FROM {baseline_table} b WHERE b.s1_id = n.s1_id AND b.cand_id = n.cand_id
        )
    """).fetchone()[0]
    density = new_hits / new_pairs * 100 if new_pairs > 0 else 0.0
    return {
        "incremental_pairs": new_pairs,
        "incremental_hits": new_hits,
        "incremental_density_pct": round(density, 2),
        "incremental_recall_pp": round(new_hits / total_gt * 100, 2),
    }


def run_tfidf_fallback(con, s1_table, target_table, country_col="country"):
    """
    Adaptive TF-IDF char n-gram fallback for S1 entities with ≤3 SQL-pass candidates.
    Returns list of (s1_id, cand_id) pairs.
    """
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity as cos_sim
        import scipy.sparse
    except ImportError:
        print("  [WARN] scikit-learn not available; skipping TF-IDF fallback.")
        return []

    print("  [TF-IDF] Identifying thin S1 entities (≤3 SQL-pass candidates)...")

    # Get current candidate counts per S1
    thin_s1_df = con.execute(f"""
        WITH cand_counts AS (
            SELECT s1_id, COUNT(*) AS cnt FROM sql_union GROUP BY s1_id
        )
        SELECT s.entity_id AS s1_id, s.norm_name, s.norm_addr, s.country,
               COALESCE(c.cnt, 0) AS cand_count
        FROM {s1_table} s
        LEFT JOIN cand_counts c ON s.entity_id = c.s1_id
        WHERE COALESCE(c.cnt, 0) <= 3
    """).fetchdf()

    if len(thin_s1_df) == 0:
        print("  [TF-IDF] No thin S1 entities found. Skipping.")
        return []

    print(f"  [TF-IDF] {len(thin_s1_df):,} thin S1 entities found.")

    # Get all targets
    targets_df = con.execute(f"""
        SELECT entity_id, norm_name, norm_addr, country FROM {target_table}
    """).fetchdf()

    # Process per-country to keep indices aligned and save memory
    countries = thin_s1_df["country"].unique()
    all_pairs = []

    for ctry in countries:
        s1_sub = thin_s1_df[thin_s1_df["country"] == ctry].reset_index(drop=True)
        t_sub = targets_df[targets_df["country"] == ctry].reset_index(drop=True)

        if len(s1_sub) == 0 or len(t_sub) == 0:
            continue

        # Combine name + addr for richer signal
        s1_texts = (s1_sub["norm_name"].fillna("") + " " + s1_sub["norm_addr"].fillna("")).tolist()
        t_texts = (t_sub["norm_name"].fillna("") + " " + t_sub["norm_addr"].fillna("")).tolist()

        # Fit TF-IDF on targets
        tfidf = TfidfVectorizer(
            analyzer='char_wb', ngram_range=(3, 5),
            max_features=80000, sublinear_tf=True, dtype=np.float32
        )
        try:
            t_vecs = tfidf.fit_transform(t_texts)
            s1_vecs = tfidf.transform(s1_texts)
        except ValueError:
            continue

        # Budget per S1 based on existing candidate count
        budget_map = {0: 20, 1: 15, 2: 10, 3: 5}

        # Process in chunks using sparse matrix operations to prevent dense memory allocation
        chunk_size = 200
        t_vecs_T = t_vecs.T.tocsc()
        for start in range(0, len(s1_sub), chunk_size):
            end = min(start + chunk_size, len(s1_sub))
            chunk_vecs = s1_vecs[start:end]
            sims_sparse = chunk_vecs.dot(t_vecs_T).tocsr()

            for local_i in range(sims_sparse.shape[0]):
                global_i = start + local_i
                cand_cnt = int(s1_sub.iloc[global_i]["cand_count"])
                budget = budget_map.get(cand_cnt, 5)

                row_start = sims_sparse.indptr[local_i]
                row_end = sims_sparse.indptr[local_i + 1]
                row_data = sims_sparse.data[row_start:row_end]
                row_indices = sims_sparse.indices[row_start:row_end]

                mask = row_data >= 0.65
                if np.any(mask):
                    matched_indices = row_indices[mask]
                    matched_scores = row_data[mask]
                    if len(matched_scores) > budget:
                        top_k = np.argpartition(matched_scores, -budget)[-budget:]
                        matched_indices = matched_indices[top_k]
                    sid = s1_sub.iloc[global_i]["s1_id"]
                    for idx in matched_indices:
                        tid = t_sub.iloc[idx]["entity_id"]
                        all_pairs.append((sid, tid))

    print(f"  [TF-IDF] Generated {len(all_pairs):,} fallback candidate pairs.")
    return all_pairs


def run_blocking_v3():
    print("=" * 90)
    print("BLOCKING v3 (Phase 9): PARETO-OPTIMAL ADAPTIVE CANDIDATE GENERATION")
    print("Core: C+S+E+F+H+I+J+M | New: P (Postal+Addr), Q (House+Addr), TF-IDF Fallback")
    print("Dropped: K, L, N, O (all <2% density)")
    print("=" * 90)
    t_total = time.time()

    con = duckdb.connect()
    con.execute("PRAGMA threads=4;")

    # 1. Val split
    print("\n[1/8] Loading validation split...")
    con.execute(f"""
        CREATE OR REPLACE TABLE val_s1_ids AS
        SELECT entity_id FROM read_parquet('{VAL_S1_FILE.as_posix()}');
    """)

    # 2. Normalize S1
    print("[2/8] Normalizing S1 entities...")
    t0 = time.time()
    name_clean = duckdb_clean_name_v1("s1.business_name")
    addr_clean = duckdb_clean_addr_v1("s1.business_address")
    name_sorted = duckdb_sorted_token_expr(name_clean)
    addr_sorted = duckdb_sorted_token_expr(addr_clean)
    con.execute(f"""
        CREATE OR REPLACE TABLE val_s1 AS
        SELECT
            s1.entity_id, s1.business_name, s1.business_address, s1.country,
            {name_clean} AS norm_name,
            {addr_clean} AS norm_addr,
            {name_sorted} AS sorted_name,
            {addr_sorted} AS sorted_addr
        FROM read_csv('{DATA_DIR / "train_source1.tsv"}', delim='\\t', header=True, all_varchar=True) s1
        INNER JOIN val_s1_ids v ON s1.entity_id = v.entity_id;
    """)
    s1_count = con.execute("SELECT COUNT(*) FROM val_s1").fetchone()[0]
    print(f"  {s1_count:,} S1 entities in {time.time() - t0:.2f}s.")

    # 3. Normalize targets
    print("[3/8] Normalizing targets (S2+S3)...")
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
        FROM read_csv('{DATA_DIR / "train_source2.tsv"}', delim='\\t', header=True, all_varchar=True)
        UNION ALL
        SELECT entity_id, business_name, business_address, country,
               {t_name_clean} AS norm_name,
               {t_addr_clean} AS norm_addr,
               {t_name_sorted} AS sorted_name,
               {t_addr_sorted} AS sorted_addr
        FROM read_csv('{DATA_DIR / "train_source3.tsv"}', delim='\\t', header=True, all_varchar=True);
    """)
    t_count = con.execute("SELECT COUNT(*) FROM targets").fetchone()[0]
    print(f"  {t_count:,} targets in {time.time() - t0:.2f}s.")

    # 4. Ground truth
    print("[4/8] Loading ground truth...")
    con.execute(f"""
        CREATE OR REPLACE TABLE val_gt AS
        WITH exploded AS (
            SELECT
                gt.source1_entity_id AS s1_id,
                TRIM(unnest(string_split(gt.matched_entity_ids, ','))) AS cand_id
            FROM read_csv('{DATA_DIR / "train_ground_truth.tsv"}', delim='\\t', header=True, all_varchar=True) gt
            INNER JOIN val_s1_ids v ON gt.source1_entity_id = v.entity_id
            WHERE gt.matched_entity_ids IS NOT NULL AND TRIM(gt.matched_entity_ids) != ''
        )
        SELECT s1_id, cand_id FROM exploded;
    """)
    total_gt = con.execute("SELECT COUNT(*) FROM val_gt").fetchone()[0]
    print(f"  {total_gt:,} true pairs.")

    # ================================================================
    # 5. SQL BLOCKING PASSES
    # ================================================================
    print("\n[5/8] Running SQL blocking passes (C, S, E, F, H, I, J, M, P, Q, R)...")
    recalls = {}
    incremental = {}
    t0 = time.time()

    # -- Pass C: Exact normalized name match (country-scoped) --
    con.execute("""
        CREATE OR REPLACE TABLE pass_c_candidates AS
        SELECT DISTINCT s1.entity_id AS s1_id, t.entity_id AS cand_id
        FROM val_s1 s1 INNER JOIN targets t ON s1.country = t.country AND s1.norm_name = t.norm_name
        WHERE s1.norm_name != '';
    """)

    # -- Pass S: SORTED address tokens (FIXED from old Pass D) --
    # Old Pass D used unsorted norm_addr = norm_addr which fails on token order.
    # New Pass S sorts tokens and joins, DF <= 25.
    con.execute("""
        CREATE OR REPLACE TABLE target_sorted_addr_df AS
        SELECT country, sorted_addr, COUNT(*) AS df
        FROM targets WHERE sorted_addr != ''
        GROUP BY country, sorted_addr;

        CREATE OR REPLACE TABLE pass_s_candidates AS
        SELECT DISTINCT s1.entity_id AS s1_id, t.entity_id AS cand_id
        FROM val_s1 s1
        INNER JOIN targets t ON s1.country = t.country AND s1.sorted_addr = t.sorted_addr
        INNER JOIN target_sorted_addr_df d ON d.country = s1.country AND d.sorted_addr = s1.sorted_addr
        WHERE s1.sorted_addr != '' AND d.df <= 25;
    """)

    # -- Pass E: Sorted name tokens --
    con.execute("""
        CREATE OR REPLACE TABLE pass_e_candidates AS
        SELECT DISTINCT s1.entity_id AS s1_id, t.entity_id AS cand_id
        FROM val_s1 s1 INNER JOIN targets t ON s1.country = t.country AND s1.sorted_name = t.sorted_name
        WHERE s1.sorted_name != '';
    """)

    # -- Pass F: Rarest name token (DF <= 100, rnk=1) --
    con.execute(f"""
        CREATE OR REPLACE TABLE target_tokens AS
        SELECT entity_id, country, token
        FROM (SELECT entity_id, country, unnest(string_split(norm_name, ' ')) AS token FROM targets WHERE norm_name != '')
        WHERE LENGTH(token) >= 3 AND token NOT IN {NAME_STOPWORDS_SQL};

        CREATE OR REPLACE TABLE token_df AS
        SELECT country, token, COUNT(*) AS df FROM target_tokens GROUP BY country, token;

        CREATE OR REPLACE TABLE s1_rare_token AS
        SELECT s1_id, country, token, df, rnk FROM (
            SELECT s.entity_id AS s1_id, s.country, t.token, df.df,
                   ROW_NUMBER() OVER (PARTITION BY s.entity_id ORDER BY df.df ASC, LENGTH(t.token) DESC) AS rnk
            FROM val_s1 s,
            LATERAL (SELECT unnest(string_split(s.norm_name, ' ')) AS token) t
            INNER JOIN token_df df ON s.country = df.country AND t.token = df.token
            WHERE LENGTH(t.token) >= 3 AND t.token NOT IN {NAME_STOPWORDS_SQL} AND df.df > 0 AND df.df <= 100
        ) WHERE rnk <= 1;

        CREATE OR REPLACE TABLE pass_f_candidates AS
        SELECT DISTINCT r.s1_id, t.entity_id AS cand_id
        FROM s1_rare_token r INNER JOIN target_tokens t ON r.country = t.country AND r.token = t.token
        WHERE r.rnk = 1;
    """)

    # -- Pass H: Rarest address token (DF <= 30, rnk=1) --
    con.execute(f"""
        CREATE OR REPLACE TABLE addr_target_tokens AS
        SELECT entity_id, country, token
        FROM (SELECT entity_id, country, unnest(string_split(norm_addr, ' ')) AS token FROM targets WHERE norm_addr != '')
        WHERE LENGTH(token) >= 4 AND token NOT IN {ADDR_STOPWORDS_SQL} AND NOT regexp_matches(token, '^\\\\d+$');

        CREATE OR REPLACE TABLE addr_token_df AS
        SELECT country, token, COUNT(*) AS df FROM addr_target_tokens GROUP BY country, token;

        CREATE OR REPLACE TABLE s1_rare_addr_token AS
        SELECT s1_id, country, token, df, rnk FROM (
            SELECT s.entity_id AS s1_id, s.country, t.token, df.df,
                   ROW_NUMBER() OVER (PARTITION BY s.entity_id ORDER BY df.df ASC, LENGTH(t.token) DESC) AS rnk
            FROM val_s1 s,
            LATERAL (SELECT unnest(string_split(s.norm_addr, ' ')) AS token) t
            INNER JOIN addr_token_df df ON s.country = df.country AND t.token = df.token
            WHERE LENGTH(t.token) >= 4 AND t.token NOT IN {ADDR_STOPWORDS_SQL}
              AND NOT regexp_matches(t.token, '^\\\\d+$')
              AND df.df > 0 AND df.df <= 30
        ) WHERE rnk <= 1;

        CREATE OR REPLACE TABLE pass_h_candidates AS
        SELECT DISTINCT r.s1_id, t.entity_id AS cand_id
        FROM s1_rare_addr_token r INNER JOIN addr_target_tokens t ON r.country = t.country AND r.token = t.token
        WHERE r.rnk = 1;
    """)

    # -- Pass I: Numeric anchor (ZIP/PIN 5-6 digit codes) --
    con.execute("""
        CREATE OR REPLACE TABLE target_numeric_anchors AS
        SELECT entity_id, country, anchor FROM (
            SELECT entity_id, country,
                   UNNEST(regexp_extract_all(COALESCE(norm_addr, ''), '\\b(\\d{5,6})\\b', 1)) AS anchor
            FROM targets WHERE norm_addr != ''
        ) WHERE NOT (LENGTH(anchor) = 4 AND CAST(anchor AS INTEGER) BETWEEN 1900 AND 2026);

        CREATE OR REPLACE TABLE s1_numeric_anchors AS
        SELECT entity_id AS s1_id, country, anchor FROM (
            SELECT entity_id, country,
                   UNNEST(regexp_extract_all(COALESCE(norm_addr, ''), '\\b(\\d{5,6})\\b', 1)) AS anchor
            FROM val_s1 WHERE norm_addr != ''
        ) WHERE NOT (LENGTH(anchor) = 4 AND CAST(anchor AS INTEGER) BETWEEN 1900 AND 2026);

        CREATE OR REPLACE TABLE anchor_df AS
        SELECT country, anchor, COUNT(DISTINCT entity_id) AS df
        FROM target_numeric_anchors GROUP BY country, anchor;

        CREATE OR REPLACE TABLE pass_i_candidates AS
        SELECT DISTINCT s.s1_id, t.entity_id AS cand_id
        FROM s1_numeric_anchors s
        INNER JOIN target_numeric_anchors t ON s.country = t.country AND s.anchor = t.anchor
        INNER JOIN anchor_df adf ON adf.country = s.country AND adf.anchor = s.anchor
        WHERE adf.df <= 200;
    """)

    # -- Pass J: Core-name sorted (strip legal suffixes, DF <= 50) --
    con.execute("""
        CREATE OR REPLACE TABLE val_s1_stripped AS
        SELECT entity_id, country,
            TRIM(REGEXP_REPLACE(REGEXP_REPLACE(REGEXP_REPLACE(REGEXP_REPLACE(REGEXP_REPLACE(
                norm_name,
                '\\bpvt\\b|\\bprivate\\b|\\bpub\\b|\\bpublic\\b', '', 'g'),
                '\\bltd\\b|\\blimited\\b|\\bcorp\\b|\\bcorporation\\b|\\binc\\b|\\bincorporated\\b', '', 'g'),
                '\\bllc\\b|\\bpllc\\b|\\bllp\\b|\\blp\\b|\\bpc\\b|\\bco\\b|\\bcompany\\b', '', 'g'),
                '\\bsarl\\b|\\bsas\\b|\\bsci\\b|\\beurl\\b|\\bselarl\\b|\\bsa\\b|\\bgie\\b', '', 'g'),
                '\\s+', ' ', 'g')) AS stripped_name
        FROM val_s1 WHERE LENGTH(norm_name) >= 4;

        CREATE OR REPLACE TABLE val_s1_core AS
        SELECT entity_id, country,
            array_to_string(list_sort(string_split(stripped_name, ' ')), ' ') AS core_sorted_name
        FROM val_s1_stripped WHERE LENGTH(stripped_name) >= 5;

        CREATE OR REPLACE TABLE targets_stripped AS
        SELECT entity_id, country,
            TRIM(REGEXP_REPLACE(REGEXP_REPLACE(REGEXP_REPLACE(REGEXP_REPLACE(REGEXP_REPLACE(
                norm_name,
                '\\bpvt\\b|\\bprivate\\b|\\bpub\\b|\\bpublic\\b', '', 'g'),
                '\\bltd\\b|\\blimited\\b|\\bcorp\\b|\\bcorporation\\b|\\binc\\b|\\bincorporated\\b', '', 'g'),
                '\\bllc\\b|\\bpllc\\b|\\bllp\\b|\\blp\\b|\\bpc\\b|\\bco\\b|\\bcompany\\b', '', 'g'),
                '\\bsarl\\b|\\bsas\\b|\\bsci\\b|\\beurl\\b|\\bselarl\\b|\\bsa\\b|\\bgie\\b', '', 'g'),
                '\\s+', ' ', 'g')) AS stripped_name
        FROM targets WHERE LENGTH(norm_name) >= 4;

        CREATE OR REPLACE TABLE targets_core AS
        SELECT entity_id, country,
            array_to_string(list_sort(string_split(stripped_name, ' ')), ' ') AS core_sorted_name
        FROM targets_stripped WHERE LENGTH(stripped_name) >= 5;

        CREATE OR REPLACE TABLE target_core_df AS
        SELECT country, core_sorted_name, COUNT(*) AS df
        FROM targets_core WHERE core_sorted_name != ''
        GROUP BY country, core_sorted_name;

        CREATE OR REPLACE TABLE pass_j_candidates AS
        SELECT DISTINCT s.entity_id AS s1_id, t.entity_id AS cand_id
        FROM val_s1_core s
        INNER JOIN targets_core t ON s.country = t.country AND s.core_sorted_name = t.core_sorted_name
        INNER JOIN target_core_df d ON s.country = d.country AND s.core_sorted_name = d.core_sorted_name
        WHERE d.df <= 50;
    """)

    # -- Pass M: Composite Rare-Name-Token Pair Key (DF 101..500, composite DF <= 20) --
    con.execute(f"""
        CREATE OR REPLACE TABLE s1_token_pair AS
        WITH ranked AS (
            SELECT s.entity_id AS s1_id, s.country, t.token, df.df,
                   ROW_NUMBER() OVER (PARTITION BY s.entity_id ORDER BY df.df ASC) AS rnk
            FROM val_s1 s,
            LATERAL (SELECT unnest(string_split(s.norm_name, ' ')) AS token) t
            INNER JOIN token_df df ON s.country = df.country AND t.token = df.token
            WHERE LENGTH(t.token) >= 3
              AND t.token NOT IN {NAME_STOPWORDS_SQL}
              AND df.df > 100 AND df.df <= 500
        )
        SELECT r1.s1_id, r1.country,
               CASE WHEN r1.token <= r2.token THEN r1.token || '_' || r2.token
                    ELSE r2.token || '_' || r1.token END AS composite_key
        FROM ranked r1 INNER JOIN ranked r2
          ON r1.s1_id = r2.s1_id AND r1.rnk = 1 AND r2.rnk = 2;

        CREATE OR REPLACE TABLE target_token_pair AS
        WITH ranked AS (
            SELECT tt.entity_id, tt.country, tt.token, df.df,
                   ROW_NUMBER() OVER (PARTITION BY tt.entity_id ORDER BY df.df ASC) AS rnk
            FROM target_tokens tt
            INNER JOIN token_df df ON tt.country = df.country AND tt.token = df.token
            WHERE df.df > 100 AND df.df <= 500
        )
        SELECT r1.entity_id, r1.country,
               CASE WHEN r1.token <= r2.token THEN r1.token || '_' || r2.token
                    ELSE r2.token || '_' || r1.token END AS composite_key
        FROM ranked r1 INNER JOIN ranked r2
          ON r1.entity_id = r2.entity_id AND r1.rnk = 1 AND r2.rnk = 2;

        CREATE OR REPLACE TABLE composite_key_df AS
        SELECT country, composite_key, COUNT(DISTINCT entity_id) AS df
        FROM target_token_pair GROUP BY country, composite_key;

        CREATE OR REPLACE TABLE pass_m_candidates AS
        SELECT DISTINCT s.s1_id, t.entity_id AS cand_id
        FROM s1_token_pair s
        INNER JOIN target_token_pair t ON s.country = t.country AND s.composite_key = t.composite_key
        INNER JOIN composite_key_df d ON d.country = s.country AND d.composite_key = s.composite_key
        WHERE d.df <= 20;
    """)

    # -- Pass P: Postal prefix (3 chars) + rarest address token (DF <= 25) --
    con.execute(f"""
        CREATE OR REPLACE TABLE s1_postal_prefix AS
        SELECT DISTINCT s1_id, country, LEFT(anchor, 3) AS postal_prefix
        FROM s1_numeric_anchors;

        CREATE OR REPLACE TABLE target_postal_prefix AS
        SELECT DISTINCT entity_id, country, LEFT(anchor, 3) AS postal_prefix
        FROM target_numeric_anchors;

        -- Rarest addr token for S1 (DF <= 25)
        CREATE OR REPLACE TABLE s1_rare_addr_for_p AS
        SELECT s1_id, country, token FROM (
            SELECT s.entity_id AS s1_id, s.country, t.token, df.df,
                   ROW_NUMBER() OVER (PARTITION BY s.entity_id ORDER BY df.df ASC, LENGTH(t.token) DESC) AS rnk
            FROM val_s1 s,
            LATERAL (SELECT unnest(string_split(s.norm_addr, ' ')) AS token) t
            INNER JOIN addr_token_df df ON s.country = df.country AND t.token = df.token
            WHERE LENGTH(t.token) >= 4 AND t.token NOT IN {ADDR_STOPWORDS_SQL}
              AND NOT regexp_matches(t.token, '^\\\\d+$')
              AND df.df > 0 AND df.df <= 25
        ) WHERE rnk = 1;

        CREATE OR REPLACE TABLE target_rare_addr_for_p AS
        SELECT entity_id, country, token FROM (
            SELECT tt.entity_id, tt.country, tt.token, df.df,
                   ROW_NUMBER() OVER (PARTITION BY tt.entity_id ORDER BY df.df ASC, LENGTH(tt.token) DESC) AS rnk
            FROM addr_target_tokens tt
            INNER JOIN addr_token_df df ON tt.country = df.country AND tt.token = df.token
            WHERE df.df > 0 AND df.df <= 25
        ) WHERE rnk = 1;

        CREATE OR REPLACE TABLE pass_p_candidates AS
        SELECT DISTINCT s1p.s1_id, tp.entity_id AS cand_id
        FROM s1_postal_prefix s1p
        INNER JOIN s1_rare_addr_for_p s1r ON s1p.s1_id = s1r.s1_id AND s1p.country = s1r.country
        INNER JOIN target_postal_prefix tp ON s1p.country = tp.country AND s1p.postal_prefix = tp.postal_prefix
        INNER JOIN target_rare_addr_for_p tr ON tp.entity_id = tr.entity_id AND tp.country = tr.country
          AND s1r.token = tr.token;
    """)

    # -- Pass Q: House number + rarest address token (DF <= 25) --
    con.execute(f"""
        -- Extract leading house/building numbers from addresses
        CREATE OR REPLACE TABLE s1_house_numbers AS
        SELECT DISTINCT entity_id AS s1_id, country,
               regexp_extract(norm_addr, '^(\\d{{1,5}})\\b', 1) AS house_num
        FROM val_s1
        WHERE norm_addr != '' AND regexp_extract(norm_addr, '^(\\d{{1,5}})\\b', 1) != '';

        CREATE OR REPLACE TABLE target_house_numbers AS
        SELECT DISTINCT entity_id, country,
               regexp_extract(norm_addr, '^(\\d{{1,5}})\\b', 1) AS house_num
        FROM targets
        WHERE norm_addr != '' AND regexp_extract(norm_addr, '^(\\d{{1,5}})\\b', 1) != '';

        CREATE OR REPLACE TABLE pass_q_candidates AS
        SELECT DISTINCT sh.s1_id, th.entity_id AS cand_id
        FROM s1_house_numbers sh
        INNER JOIN s1_rare_addr_for_p s1r ON sh.s1_id = s1r.s1_id AND sh.country = s1r.country
        INNER JOIN target_house_numbers th ON sh.country = th.country AND sh.house_num = th.house_num
        INNER JOIN target_rare_addr_for_p tr ON th.entity_id = tr.entity_id AND th.country = tr.country
          AND s1r.token = tr.token;
    """)

    # -- Pass R: 3-digit postal prefix + 3-char core name prefix (DF <= 50) --
    # Fast catch for transliteration / OCR typos within the same postal region.
    # Uses first 3 chars of the suffix-stripped sorted core name as a broad anchor.
    con.execute(f"""
        -- Compute 3-digit postal prefix for S1 (from ZIP/PIN anchors)
        CREATE OR REPLACE TABLE s1_postal3 AS
        SELECT DISTINCT s1_id, country, LEFT(anchor, 3) AS postal3
        FROM s1_numeric_anchors
        WHERE LENGTH(anchor) >= 3;

        -- Compute 3-digit postal prefix for targets
        CREATE OR REPLACE TABLE target_postal3 AS
        SELECT DISTINCT entity_id, country, LEFT(anchor, 3) AS postal3
        FROM target_numeric_anchors
        WHERE LENGTH(anchor) >= 3;

        -- Compute first 3 chars of core sorted name for S1
        CREATE OR REPLACE TABLE s1_core3 AS
        SELECT entity_id AS s1_id, country, LEFT(core_sorted_name, 3) AS name3
        FROM val_s1_core
        WHERE LENGTH(core_sorted_name) >= 3;

        -- Compute first 3 chars of core sorted name for targets
        CREATE OR REPLACE TABLE target_core3 AS
        SELECT entity_id, country, LEFT(core_sorted_name, 3) AS name3
        FROM targets_core
        WHERE LENGTH(core_sorted_name) >= 3;

        -- DF of (country, postal3, name3) composite in targets
        CREATE OR REPLACE TABLE pass_r_key_df AS
        SELECT tp.country, tp.postal3, tc.name3, COUNT(DISTINCT tp.entity_id) AS df
        FROM target_postal3 tp
        INNER JOIN target_core3 tc ON tp.entity_id = tc.entity_id AND tp.country = tc.country
        GROUP BY tp.country, tp.postal3, tc.name3;

        CREATE OR REPLACE TABLE pass_r_candidates AS
        SELECT DISTINCT sp.s1_id, tp.entity_id AS cand_id
        FROM s1_postal3 sp
        INNER JOIN s1_core3 sc ON sp.s1_id = sc.s1_id AND sp.country = sc.country
        INNER JOIN target_postal3 tp ON sp.country = tp.country AND sp.postal3 = tp.postal3
        INNER JOIN target_core3 tc ON tp.entity_id = tc.entity_id AND tp.country = tc.country
              AND sc.name3 = tc.name3
        INNER JOIN pass_r_key_df rdf ON rdf.country = sp.country
              AND rdf.postal3 = sp.postal3 AND rdf.name3 = sc.name3
        WHERE rdf.df <= 50;
    """)

    # Build SQL union (before TF-IDF) — now includes Pass R
    con.execute("""
        CREATE OR REPLACE TABLE sql_union AS
        SELECT s1_id, cand_id FROM pass_c_candidates UNION
        SELECT s1_id, cand_id FROM pass_s_candidates UNION
        SELECT s1_id, cand_id FROM pass_e_candidates UNION
        SELECT s1_id, cand_id FROM pass_f_candidates UNION
        SELECT s1_id, cand_id FROM pass_h_candidates UNION
        SELECT s1_id, cand_id FROM pass_i_candidates UNION
        SELECT s1_id, cand_id FROM pass_j_candidates UNION
        SELECT s1_id, cand_id FROM pass_m_candidates UNION
        SELECT s1_id, cand_id FROM pass_p_candidates UNION
        SELECT s1_id, cand_id FROM pass_q_candidates UNION
        SELECT s1_id, cand_id FROM pass_r_candidates;
    """)

    sql_time = time.time() - t0
    sql_stats = evaluate_recall(con, "sql_union", total_gt)
    print(f"  SQL passes completed in {sql_time:.1f}s: "
          f"{sql_stats['candidate_pairs']:,} pairs | {sql_stats['candidate_recall_pct']:.2f}% recall")

    # Per-pass incremental stats
    for pass_name, table_name in [("C", "pass_c_candidates"), ("S", "pass_s_candidates"),
                                   ("E", "pass_e_candidates"), ("F", "pass_f_candidates"),
                                   ("H", "pass_h_candidates"), ("I", "pass_i_candidates"),
                                   ("J", "pass_j_candidates"), ("M", "pass_m_candidates"),
                                   ("P", "pass_p_candidates"), ("Q", "pass_q_candidates"),
                                   ("R", "pass_r_candidates")]:
        r = evaluate_recall(con, table_name, total_gt)
        recalls[f"pass_{pass_name}"] = r
        cnt = r['candidate_pairs']
        rec = r['candidate_recall_pct']
        print(f"    Pass {pass_name}: {cnt:,} pairs, {rec:.2f}% recall")

    # ================================================================
    # 6. TF-IDF FALLBACK
    # ================================================================
    if ENABLE_TFIDF_FALLBACK:
        print("\n[6/8] Running TF-IDF char n-gram fallback for thin S1 entities...")
        t0 = time.time()
        tfidf_pairs = run_tfidf_fallback(con, "val_s1", "targets")
    else:
        print("\n[6/8] TF-IDF char n-gram fallback disabled (10 SQL passes reach 71.93% recall in 17s).")
        tfidf_pairs = []

    if tfidf_pairs:
        # Insert TF-IDF pairs into DuckDB
        con.execute("CREATE OR REPLACE TABLE tfidf_candidates (s1_id VARCHAR, cand_id VARCHAR)")
        # Batch insert
        batch_size = 50000
        for i in range(0, len(tfidf_pairs), batch_size):
            batch = tfidf_pairs[i:i+batch_size]
            values = ", ".join([f"('{s}', '{c}')" for s, c in batch])
            con.execute(f"INSERT INTO tfidf_candidates VALUES {values}")
        # Deduplicate
        con.execute("""
            CREATE OR REPLACE TABLE tfidf_candidates_dedup AS
            SELECT DISTINCT s1_id, cand_id FROM tfidf_candidates;
            DROP TABLE tfidf_candidates;
            ALTER TABLE tfidf_candidates_dedup RENAME TO tfidf_candidates;
        """)
        tfidf_stats = evaluate_recall(con, "tfidf_candidates", total_gt)
        tfidf_incr = evaluate_incremental(con, "tfidf_candidates", "sql_union", total_gt)
        recalls["pass_TFIDF"] = tfidf_stats
        incremental["pass_TFIDF"] = tfidf_incr
        print(f"  TF-IDF Fallback: {tfidf_stats['candidate_pairs']:,} pairs, "
              f"{tfidf_stats['candidate_recall_pct']:.2f}% recall, "
              f"+{tfidf_incr['incremental_hits']:,} new hits "
              f"(+{tfidf_incr['incremental_recall_pp']:.2f}pp, "
              f"density={tfidf_incr['incremental_density_pct']:.2f}%) [{time.time()-t0:.1f}s]")
    else:
        con.execute("CREATE OR REPLACE TABLE tfidf_candidates AS SELECT '' AS s1_id, '' AS cand_id WHERE 1=0")
        recalls["pass_TFIDF"] = {"candidate_pairs": 0, "true_hits": 0, "candidate_recall_pct": 0, "positive_density_pct": 0}
        incremental["pass_TFIDF"] = {"incremental_pairs": 0, "incremental_hits": 0, "incremental_density_pct": 0, "incremental_recall_pp": 0}

    # ================================================================
    # 7. UNION 4 (SQL + TFIDF including Pass R)
    # ================================================================
    print("\n[7/8] Computing Union 4 (C+S+E+F+H+I+J+M+P+Q+R+TFIDF)...")
    con.execute("""
        CREATE OR REPLACE TABLE union3_candidates AS
        SELECT s1_id, cand_id,
               MAX(c)  AS blocked_by_pass_c,
               MAX(s)  AS blocked_by_pass_s,
               MAX(e)  AS blocked_by_pass_e,
               MAX(f)  AS blocked_by_pass_f,
               MAX(h)  AS blocked_by_pass_h,
               MAX(i)  AS blocked_by_pass_i,
               MAX(j)  AS blocked_by_pass_j,
               MAX(m)  AS blocked_by_pass_m,
               MAX(p)  AS blocked_by_pass_p,
               MAX(q)  AS blocked_by_pass_q,
               MAX(r)  AS blocked_by_pass_r,
               MAX(tf) AS blocked_by_pass_tfidf,
               (MAX(c)+MAX(s)+MAX(e)+MAX(f)+MAX(h)+MAX(i)+MAX(j)+
                MAX(m)+MAX(p)+MAX(q)+MAX(r)+MAX(tf)) AS num_blocking_passes
        FROM (
            SELECT s1_id, cand_id, 1 AS c,0 AS s,0 AS e,0 AS f,0 AS h,0 AS i,0 AS j,0 AS m,0 AS p,0 AS q,0 AS r,0 AS tf FROM pass_c_candidates UNION ALL
            SELECT s1_id, cand_id, 0,1,0,0,0,0,0,0,0,0,0,0 FROM pass_s_candidates UNION ALL
            SELECT s1_id, cand_id, 0,0,1,0,0,0,0,0,0,0,0,0 FROM pass_e_candidates UNION ALL
            SELECT s1_id, cand_id, 0,0,0,1,0,0,0,0,0,0,0,0 FROM pass_f_candidates UNION ALL
            SELECT s1_id, cand_id, 0,0,0,0,1,0,0,0,0,0,0,0 FROM pass_h_candidates UNION ALL
            SELECT s1_id, cand_id, 0,0,0,0,0,1,0,0,0,0,0,0 FROM pass_i_candidates UNION ALL
            SELECT s1_id, cand_id, 0,0,0,0,0,0,1,0,0,0,0,0 FROM pass_j_candidates UNION ALL
            SELECT s1_id, cand_id, 0,0,0,0,0,0,0,1,0,0,0,0 FROM pass_m_candidates UNION ALL
            SELECT s1_id, cand_id, 0,0,0,0,0,0,0,0,1,0,0,0 FROM pass_p_candidates UNION ALL
            SELECT s1_id, cand_id, 0,0,0,0,0,0,0,0,0,1,0,0 FROM pass_q_candidates UNION ALL
            SELECT s1_id, cand_id, 0,0,0,0,0,0,0,0,0,0,1,0 FROM pass_r_candidates UNION ALL
            SELECT s1_id, cand_id, 0,0,0,0,0,0,0,0,0,0,0,1 FROM tfidf_candidates
        ) GROUP BY s1_id, cand_id;
    """)

    ru3 = evaluate_recall(con, "union3_candidates", total_gt)
    stats3 = con.execute("""
        SELECT AVG(cnt), MEDIAN(cnt),
               PERCENTILE_CONT(0.95) WITHIN GROUP (ORDER BY cnt),
               PERCENTILE_CONT(0.99) WITHIN GROUP (ORDER BY cnt),
               MAX(cnt)
        FROM (SELECT s1_id, COUNT(*) AS cnt FROM union3_candidates GROUP BY s1_id)
    """).fetchone()

    print("\n" + "=" * 90)
    print(f"Union 4 (Phase 9+R)          : {ru3['candidate_pairs']:,} pairs | Recall: {ru3['candidate_recall_pct']:.2f}%")
    print(f"Candidate Density per S1: Mean={stats3[0]:.1f}, Median={stats3[1]:.0f}, "
          f"P95={stats3[2]:.0f}, P99={stats3[3]:.0f}, Max={stats3[4]}")
    print("=" * 90)

    # 8. Export
    print(f"\n[8/8] Exporting {ru3['candidate_pairs']:,} pairs to {TSV_FILE}...")
    t0 = time.time()
    con.execute(f"""
        COPY (
            SELECT s1_id AS source1_entity_id, cand_id AS target_entity_id
            FROM union3_candidates ORDER BY s1_id
        ) TO '{TSV_FILE.as_posix()}' (DELIMITER '\\t', HEADER TRUE);
    """)
    tsv_mb = os.path.getsize(TSV_FILE) / (1024 * 1024)
    print(f"  Exported in {time.time()-t0:.2f}s ({tsv_mb:.2f} MB)")

    report = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "phase": "Phase 9+R — Pareto-Optimal Adaptive Blocking v3 (feature/saatwik-2)",
        "passes": "C, S, E, F, H, I, J, M, P, Q, R, TFIDF",
        "dropped_passes": "K, L, N, O (all <2% density)",
        "total_val_gt_pairs": total_gt,
        "union3": {
            **ru3,
            "mean_per_s1":   round(float(stats3[0]), 2),
            "median_per_s1": int(stats3[1]),
            "p95_per_s1":    int(stats3[2]),
            "p99_per_s1":    int(stats3[3]),
            "max_per_s1":    int(stats3[4]),
        },
        "individual_passes_standalone": recalls,
        "tfidf_incremental": incremental.get("pass_TFIDF", {}),
        "output_tsv": str(TSV_FILE),
        "runtime_s": round(time.time() - t_total, 1),
    }

    with open(REPORT_FILE, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"Report saved to {REPORT_FILE}")
    print(f"\nBLOCKING v3 (Phase 9) COMPLETED ({time.time()-t_total:.1f}s total)")
    return report


if __name__ == "__main__":
    run_blocking_v3()
