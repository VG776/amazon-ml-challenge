"""
Phase 10 / V4 Blocking: Pareto-Optimal Adaptive Candidate Generation (Amazon ML Challenge 2026).

MAJOR ENHANCEMENTS IN V4 (Union 5):
  1. UPSTREAM TRANSLITERATION (unidecode):
     Transliterates Indic (Gujarati, Devanagari, Tamil, Kannada) and European diacritics
     to Latin ASCII at C-speed in DuckDB. Solves the Indic-script exact/token mismatch.
  2. STANDARDIZED LEGAL SUFFIXES & BOUNDED STOPWORDS:
     Normalizes isolated legal unigrams (private -> pvt, public -> pub, corporation -> corp).
     Applies token-bounded stopword filter (strips 'the', 'and', 'of' if >= 2 tokens remain).
  3. PASS U (Unit Anchors):
     Matches on internal unit/suite/door alphanumeric IDs (unit, ste, apt, flat, shop, lot)
     plus 4-char street prefix (DF <= 200). Captures multi-tenant commercial complexes.
  4. PASS V (Dual Rare Address Anchors):
     Matches co-occurring rare address token pairs (ranks 1..3, joint DF <= 25) without
     requiring name overlap. Unlocks cross-script Indian pairs and extreme name divergences.
  5. PASS W (Space-Stripped Core Brand Matching):
     Matches concatenated domain/website names (e.g. 'aguilaroptimalcrane.com' vs 'Aguilar Optimal Crane Inc.',
     'midwestfellowship.com' vs 'Midwest Fellowship LLC', DF <= 50).
  6. ENHANCED PASS Q & PASS S:
     Universal USPS address abbreviations (pl, ste, apt, fl, bldg, sq, ter) + un-anchored
     house numbers with leading-zero stripping.

Outputs:
  - outputs/val_candidate_pairs_v5.tsv (Union 5 candidate pairs)
  - outputs/blocking_v4_report.json
"""

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import duckdb
import numpy as np
import polars as pl

SRC_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from fallback_retrieval import AdaptiveTFIDFFallback
from normalize import (
    duckdb_clean_name_v4,
    duckdb_clean_addr_v4,
    duckdb_sorted_token_expr,
    register_duckdb_unidecode,
)

DATA_DIR = PROJECT_ROOT / "dataset" / "train"
CONFIG_DIR = PROJECT_ROOT / "configs"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

VAL_S1_FILE = CONFIG_DIR / "val_s1_ids.parquet"
REPORT_FILE = OUTPUT_DIR / "blocking_v4_report.json"
TSV_FILE = OUTPUT_DIR / "val_candidate_pairs_v5.tsv"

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
    "'rue', 'chemin', 'place', 'allee', 'impasse', 'passage', 'quartier', 'pl', 'sq', "
    "'apt', 'unit', 'flat', 'shop', 'lot', 'house', 'no', 'plot')"
)


def evaluate_recall(con: duckdb.DuckDBPyConnection, cand_table: str, total_gt: int) -> Dict[str, Any]:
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


def evaluate_incremental(con: duckdb.DuckDBPyConnection, new_table: str, baseline_table: str, total_gt: int) -> Dict[str, Any]:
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


def run_blocking_v4(
    s1_file: Optional[Path] = None,
    output_tsv: Path = TSV_FILE,
    data_dir: Optional[Path] = None,
    is_test: bool = False,
    threads: int = 8,
    con: Optional[duckdb.DuckDBPyConnection] = None,
) -> Dict[str, Any]:
    effective_data_dir = data_dir or DATA_DIR
    effective_s1_file = s1_file or VAL_S1_FILE
    print("=" * 90)
    print("BLOCKING V4 (Phase 10): PARETO-OPTIMAL ADAPTIVE CANDIDATE GENERATION")
    print("Architecture: Union 5 (C, S, E, F, H, I, J, M, P, Q, R, U, V, W)")
    print(f"Data Directory: {effective_data_dir}")
    print(f"Is Test Mode  : {is_test}")
    print(f"Threads       : {threads}")
    print("=" * 90)
    t_total = time.time()

    if con is None:
        con = duckdb.connect()
    con.execute(f"PRAGMA threads={threads};")
    import psutil
    total_ram_gb = psutil.virtual_memory().total / (1024 ** 3)
    duckdb_ram_limit = min(int(total_ram_gb * 0.70), 80)
    con.execute(f"PRAGMA max_memory='{duckdb_ram_limit}GB';")
    register_duckdb_unidecode(con)

    s1_tsv_name = "test_source1.tsv" if is_test else "train_source1.tsv"
    s2_tsv_name = "test_source2.tsv" if is_test else "train_source2.tsv"
    s3_tsv_name = "test_source3.tsv" if is_test else "train_source3.tsv"

    # 1. Load S1 IDs
    print("\n[1/7] Loading S1 IDs...")
    t0 = time.time()
    if is_test and s1_file is None:
        con.execute(f"""
            CREATE OR REPLACE TABLE target_s1_ids AS
            SELECT entity_id FROM read_csv('{(effective_data_dir / s1_tsv_name).as_posix()}', delim='\\t', header=True, all_varchar=True);
        """)
    else:
        con.execute(f"""
            CREATE OR REPLACE TABLE target_s1_ids AS
            SELECT entity_id FROM read_parquet('{effective_s1_file.as_posix()}');
        """)
    s1_count = con.execute("SELECT COUNT(*) FROM target_s1_ids").fetchone()[0]
    print(f"  {s1_count:,} S1 entities loaded in {time.time()-t0:.2f}s.")

    # 2. Normalize S1
    print("[2/7] Normalizing S1 entities with V4 rules...")
    t0 = time.time()
    s1_name_clean = duckdb_clean_name_v4("s1.business_name")
    s1_addr_clean = duckdb_clean_addr_v4("s1.business_address")
    s1_name_sorted = duckdb_sorted_token_expr(s1_name_clean)
    s1_addr_sorted = duckdb_sorted_token_expr(s1_addr_clean)

    con.execute(f"""
        CREATE OR REPLACE TABLE val_s1 AS
        SELECT
            s1.entity_id, s1.business_name, s1.business_address, s1.country,
            {s1_name_clean} AS norm_name,
            {s1_addr_clean} AS norm_addr,
            {s1_name_sorted} AS sorted_name,
            {s1_addr_sorted} AS sorted_addr
        FROM read_csv('{(effective_data_dir / s1_tsv_name).as_posix()}', delim='\\t', header=True, all_varchar=True) s1
        INNER JOIN target_s1_ids v ON s1.entity_id = v.entity_id;
    """)
    print(f"  S1 normalized in {time.time()-t0:.2f}s.")

    # 3. Normalize targets (S2 + S3)
    print("[3/7] Normalizing targets (S2+S3) with V4 rules...")
    t0 = time.time()
    t_name_clean = duckdb_clean_name_v4("business_name")
    t_addr_clean = duckdb_clean_addr_v4("business_address")
    t_name_sorted = duckdb_sorted_token_expr(t_name_clean)
    t_addr_sorted = duckdb_sorted_token_expr(t_addr_clean)

    con.execute(f"""
        CREATE OR REPLACE TABLE targets AS
        SELECT entity_id, business_name, business_address, country,
               {t_name_clean} AS norm_name,
               {t_addr_clean} AS norm_addr,
               {t_name_sorted} AS sorted_name,
               {t_addr_sorted} AS sorted_addr
        FROM read_csv('{(effective_data_dir / s2_tsv_name).as_posix()}', delim='\\t', header=True, all_varchar=True)
        UNION ALL
        SELECT entity_id, business_name, business_address, country,
               {t_name_clean} AS norm_name,
               {t_addr_clean} AS norm_addr,
               {t_name_sorted} AS sorted_name,
               {t_addr_sorted} AS sorted_addr
        FROM read_csv('{(effective_data_dir / s3_tsv_name).as_posix()}', delim='\\t', header=True, all_varchar=True);
    """)
    t_count = con.execute("SELECT COUNT(*) FROM targets").fetchone()[0]
    print(f"  {t_count:,} targets normalized in {time.time()-t0:.2f}s.")

    # 4. Load Ground Truth (if training/validation set)
    total_gt = 0
    if not is_test and (DATA_DIR / "train_ground_truth.tsv").exists():
        print("[4/7] Loading ground truth for evaluation...")
        con.execute(f"""
            CREATE OR REPLACE TABLE val_gt AS
            WITH exploded AS (
                SELECT
                    gt.source1_entity_id AS s1_id,
                    TRIM(unnest(string_split(gt.matched_entity_ids, ','))) AS cand_id
                FROM read_csv('{DATA_DIR / "train_ground_truth.tsv"}', delim='\\t', header=True, all_varchar=True) gt
                INNER JOIN target_s1_ids v ON gt.source1_entity_id = v.entity_id
                WHERE gt.matched_entity_ids IS NOT NULL AND TRIM(gt.matched_entity_ids) != ''
            )
            SELECT s1_id, cand_id FROM exploded;
        """)
        total_gt = con.execute("SELECT COUNT(*) FROM val_gt").fetchone()[0]
        print(f"  {total_gt:,} true positive pairs loaded.")
    else:
        print("[4/7] Test mode: Skipping ground truth loading.")

    # 5. Execute 14 SQL Blocking Passes
    print("\n[5/7] Running 14 SQL blocking passes (C, S, E, F, H, I, J, M, P, Q, R, U, V, W)...")
    recalls = {}
    t0 = time.time()

    # Pass C: Exact normalized name match
    con.execute(r"""
        CREATE OR REPLACE TABLE pass_c_candidates AS
        SELECT DISTINCT s1.entity_id AS s1_id, t.entity_id AS cand_id
        FROM val_s1 s1 INNER JOIN targets t ON s1.country = t.country AND s1.norm_name = t.norm_name
        WHERE s1.norm_name != '';
    """)

    # Pass S: Sorted address tokens (DF <= 25)
    con.execute(r"""
        CREATE OR REPLACE TABLE target_sorted_addr_df AS
        SELECT country, sorted_addr, COUNT(*) AS df
        FROM targets WHERE sorted_addr != '' GROUP BY country, sorted_addr;

        CREATE OR REPLACE TABLE pass_s_candidates AS
        SELECT DISTINCT s1.entity_id AS s1_id, t.entity_id AS cand_id
        FROM val_s1 s1
        INNER JOIN targets t ON s1.country = t.country AND s1.sorted_addr = t.sorted_addr
        INNER JOIN target_sorted_addr_df d ON d.country = s1.country AND d.sorted_addr = s1.sorted_addr
        WHERE s1.sorted_addr != '' AND d.df <= 25;
    """)

    # Pass E: Sorted name tokens
    con.execute(r"""
        CREATE OR REPLACE TABLE pass_e_candidates AS
        SELECT DISTINCT s1.entity_id AS s1_id, t.entity_id AS cand_id
        FROM val_s1 s1 INNER JOIN targets t ON s1.country = t.country AND s1.sorted_name = t.sorted_name
        WHERE s1.sorted_name != '';
    """)

    # Pass F: Rare name token (DF <= 100, length >= 3)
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

    # Pass H: Rare address token (DF <= 30, length >= 4)
    con.execute(f"""
        CREATE OR REPLACE TABLE addr_target_tokens AS
        SELECT entity_id, country, token
        FROM (SELECT entity_id, country, unnest(string_split(norm_addr, ' ')) AS token FROM targets WHERE norm_addr != '')
        WHERE LENGTH(token) >= 4 AND token NOT IN {ADDR_STOPWORDS_SQL} AND NOT regexp_matches(token, '^\\d+$');

        CREATE TABLE addr_token_df AS
        SELECT country, token, COUNT(*) AS df FROM addr_target_tokens GROUP BY country, token;

        CREATE TABLE s1_rare_addr_token AS
        SELECT s1_id, country, token, df, rnk FROM (
            SELECT s.entity_id AS s1_id, s.country, t.token, df.df,
                   ROW_NUMBER() OVER (PARTITION BY s.entity_id ORDER BY df.df ASC, LENGTH(t.token) DESC) AS rnk
            FROM val_s1 s,
            LATERAL (SELECT unnest(string_split(s.norm_addr, ' ')) AS token) t
            INNER JOIN addr_token_df df ON s.country = df.country AND t.token = df.token
            WHERE LENGTH(t.token) >= 4 AND t.token NOT IN {ADDR_STOPWORDS_SQL}
              AND NOT regexp_matches(t.token, '^\\d+$')
              AND df.df > 0 AND df.df <= 30
        ) WHERE rnk <= 1;

        CREATE OR REPLACE TABLE pass_h_candidates AS
        SELECT DISTINCT r.s1_id, t.entity_id AS cand_id
        FROM s1_rare_addr_token r INNER JOIN addr_target_tokens t ON r.country = t.country AND r.token = t.token
        WHERE r.rnk = 1;
    """)

    # Pass I: Numeric anchor (5-6 digit ZIP/PIN, DF <= 200)
    con.execute(r"""
        CREATE OR REPLACE TABLE target_numeric_anchors AS
        SELECT entity_id, country, anchor FROM (
            SELECT entity_id, country,
                   UNNEST(regexp_extract_all(COALESCE(norm_addr, ''), '\b(\d{5,6})\b', 1)) AS anchor
            FROM targets WHERE norm_addr != ''
        ) WHERE NOT (LENGTH(anchor) = 4 AND CAST(anchor AS INTEGER) BETWEEN 1900 AND 2026);

        CREATE OR REPLACE TABLE s1_numeric_anchors AS
        SELECT entity_id AS s1_id, country, anchor FROM (
            SELECT entity_id, country,
                   UNNEST(regexp_extract_all(COALESCE(norm_addr, ''), '\b(\d{5,6})\b', 1)) AS anchor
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

    # Pass J & Pass W: Core sorted name (DF <= 100) & Space-stripped brand (DF <= 50)
    con.execute(r"""
        CREATE OR REPLACE TABLE val_s1_stripped AS
        SELECT entity_id, country,
            TRIM(REGEXP_REPLACE(REGEXP_REPLACE(REGEXP_REPLACE(REGEXP_REPLACE(REGEXP_REPLACE(
                norm_name,
                '\bpvt\b|\bprivate\b|\bpub\b|\bpublic\b', '', 'g'),
                '\bltd\b|\blimited\b|\bcorp\b|\bcorporation\b|\binc\b|\bincorporated\b', '', 'g'),
                '\bllc\b|\bpllc\b|\bllp\b|\blp\b|\bpc\b|\bco\b|\bcompany\b', '', 'g'),
                '\bsarl\b|\bsas\b|\bsci\b|\beurl\b|\bselarl\b|\bsa\b|\bgie\b', '', 'g'),
                '\s+', ' ', 'g')) AS stripped_name
        FROM val_s1 WHERE LENGTH(norm_name) >= 4;

        CREATE OR REPLACE TABLE val_s1_core AS
        SELECT entity_id, country,
            array_to_string(list_sort(string_split(stripped_name, ' ')), ' ') AS core_sorted_name,
            REPLACE(stripped_name, ' ', '') AS core_nospace
        FROM val_s1_stripped WHERE LENGTH(stripped_name) >= 5;

        CREATE OR REPLACE TABLE targets_stripped AS
        SELECT entity_id, country,
            TRIM(REGEXP_REPLACE(REGEXP_REPLACE(REGEXP_REPLACE(REGEXP_REPLACE(REGEXP_REPLACE(
                norm_name,
                '\bpvt\b|\bprivate\b|\bpub\b|\bpublic\b', '', 'g'),
                '\bltd\b|\blimited\b|\bcorp\b|\bcorporation\b|\binc\b|\bincorporated\b', '', 'g'),
                '\bllc\b|\bpllc\b|\bllp\b|\blp\b|\bpc\b|\bco\b|\bcompany\b', '', 'g'),
                '\bsarl\b|\bsas\b|\bsci\b|\beurl\b|\bselarl\b|\bsa\b|\bgie\b', '', 'g'),
                '\s+', ' ', 'g')) AS stripped_name
        FROM targets WHERE LENGTH(norm_name) >= 4;

        CREATE OR REPLACE TABLE targets_core AS
        SELECT entity_id, country,
            array_to_string(list_sort(string_split(stripped_name, ' ')), ' ') AS core_sorted_name,
            REPLACE(stripped_name, ' ', '') AS core_nospace
        FROM targets_stripped WHERE LENGTH(stripped_name) >= 5;

        CREATE OR REPLACE TABLE target_core_df AS
        SELECT country, core_sorted_name, COUNT(*) AS df
        FROM targets_core WHERE core_sorted_name != '' GROUP BY country, core_sorted_name;

        CREATE OR REPLACE TABLE pass_j_candidates AS
        SELECT DISTINCT s.entity_id AS s1_id, t.entity_id AS cand_id
        FROM val_s1_core s
        INNER JOIN targets_core t ON s.country = t.country AND s.core_sorted_name = t.core_sorted_name
        INNER JOIN target_core_df d ON s.country = d.country AND s.core_sorted_name = d.core_sorted_name
        WHERE d.df <= 100;

        CREATE OR REPLACE TABLE target_nospace_df AS
        SELECT country, core_nospace, COUNT(*) AS df
        FROM targets_core WHERE LENGTH(core_nospace) >= 6 GROUP BY country, core_nospace;

        CREATE OR REPLACE TABLE pass_w_candidates AS
        SELECT DISTINCT s.entity_id AS s1_id, t.entity_id AS cand_id
        FROM val_s1_core s
        INNER JOIN targets_core t ON s.country = t.country AND s.core_nospace = t.core_nospace
        INNER JOIN target_nospace_df d ON s.country = d.country AND s.core_nospace = d.core_nospace
        WHERE LENGTH(s.core_nospace) >= 6 AND d.df <= 50;
    """)

    # Pass M: Flexible Composite rare name token pair (rarest token DF <= 500, composite DF <= 25)
    con.execute(f"""
        CREATE OR REPLACE TABLE s1_token_pair AS
        WITH ranked AS (
            SELECT s.entity_id AS s1_id, s.country, t.token, df.df,
                   ROW_NUMBER() OVER (PARTITION BY s.entity_id ORDER BY df.df ASC, LENGTH(t.token) DESC) AS rnk
            FROM val_s1 s,
            LATERAL (SELECT unnest(string_split(s.norm_name, ' ')) AS token) t
            INNER JOIN token_df df ON s.country = df.country AND t.token = df.token
            WHERE LENGTH(t.token) >= 3 AND t.token NOT IN {NAME_STOPWORDS_SQL} AND df.df > 0
        )
        SELECT r1.s1_id, r1.country,
               CASE WHEN r1.token <= r2.token THEN r1.token || '_' || r2.token
                    ELSE r2.token || '_' || r1.token END AS composite_key
        FROM ranked r1 INNER JOIN ranked r2
          ON r1.s1_id = r2.s1_id AND r1.rnk = 1 AND r2.rnk = 2
        WHERE r1.df <= 500;

        CREATE OR REPLACE TABLE target_token_pair AS
        WITH ranked AS (
            SELECT tt.entity_id, tt.country, tt.token, df.df,
                   ROW_NUMBER() OVER (PARTITION BY tt.entity_id ORDER BY df.df ASC, LENGTH(tt.token) DESC) AS rnk
            FROM target_tokens tt
            INNER JOIN token_df df ON tt.country = df.country AND tt.token = df.token
            WHERE df.df > 0
        )
        SELECT r1.entity_id, r1.country,
               CASE WHEN r1.token <= r2.token THEN r1.token || '_' || r2.token
                    ELSE r2.token || '_' || r1.token END AS composite_key
        FROM ranked r1 INNER JOIN ranked r2
          ON r1.entity_id = r2.entity_id AND r1.rnk = 1 AND r2.rnk = 2
        WHERE r1.df <= 500;

        CREATE OR REPLACE TABLE composite_key_df AS
        SELECT country, composite_key, COUNT(DISTINCT entity_id) AS df
        FROM target_token_pair GROUP BY country, composite_key;

        CREATE OR REPLACE TABLE pass_m_candidates AS
        SELECT DISTINCT s.s1_id, t.entity_id AS cand_id
        FROM s1_token_pair s
        INNER JOIN target_token_pair t ON s.country = t.country AND s.composite_key = t.composite_key
        INNER JOIN composite_key_df d ON d.country = s.country AND d.composite_key = s.composite_key
        WHERE d.df <= 25;
    """)

    # Pass P: Postal prefix (3 digits) + rarest address token (DF <= 25)
    con.execute(f"""
        CREATE OR REPLACE TABLE s1_postal_prefix AS
        SELECT DISTINCT s1_id, country, LEFT(anchor, 3) AS postal_prefix FROM s1_numeric_anchors;

        CREATE OR REPLACE TABLE target_postal_prefix AS
        SELECT DISTINCT entity_id, country, LEFT(anchor, 3) AS postal_prefix FROM target_numeric_anchors;

        CREATE OR REPLACE TABLE s1_rare_addr_for_p AS
        SELECT s1_id, country, token FROM (
            SELECT s.entity_id AS s1_id, s.country, t.token, df.df,
                   ROW_NUMBER() OVER (PARTITION BY s.entity_id ORDER BY df.df ASC, LENGTH(t.token) DESC) AS rnk
            FROM val_s1 s,
            LATERAL (SELECT unnest(string_split(s.norm_addr, ' ')) AS token) t
            INNER JOIN addr_token_df df ON s.country = df.country AND t.token = df.token
            WHERE LENGTH(t.token) >= 4 AND t.token NOT IN {ADDR_STOPWORDS_SQL}
              AND NOT regexp_matches(t.token, '^\\d+$')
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

    # Pass Q: House number (flexible un-anchored, leading zeros stripped) + rarest address token (DF <= 25)
    con.execute(f"""
        CREATE OR REPLACE TABLE s1_house_tokens AS
        SELECT entity_id AS s1_id, country,
               CAST(regexp_extract(num_str, '^[0]*([1-9][0-9]*)$', 1) AS VARCHAR) AS hnum,
               token
        FROM (
            SELECT entity_id, country,
                   unnest(regexp_extract_all(norm_addr, '\\b(\\d{{1,5}})\\b', 1)) AS num_str,
                   unnest(string_split(norm_addr, ' ')) AS token
            FROM val_s1 WHERE norm_addr != ''
        )
        WHERE NOT (LENGTH(num_str) = 4 AND CAST(num_str AS INTEGER) BETWEEN 1900 AND 2026)
          AND num_str != '0' AND num_str != ''
          AND LENGTH(token) >= 4 AND token NOT IN {ADDR_STOPWORDS_SQL}
          AND NOT regexp_matches(token, '^\\d+$');

        CREATE OR REPLACE TABLE target_house_tokens AS
        SELECT entity_id, country,
               CAST(regexp_extract(num_str, '^[0]*([1-9][0-9]*)$', 1) AS VARCHAR) AS hnum,
               token
        FROM (
            SELECT entity_id, country,
                   unnest(regexp_extract_all(norm_addr, '\\b(\\d{{1,5}})\\b', 1)) AS num_str,
                   unnest(string_split(norm_addr, ' ')) AS token
            FROM targets WHERE norm_addr != ''
        )
        WHERE NOT (LENGTH(num_str) = 4 AND CAST(num_str AS INTEGER) BETWEEN 1900 AND 2026)
          AND num_str != '0' AND num_str != ''
          AND LENGTH(token) >= 4 AND token NOT IN {ADDR_STOPWORDS_SQL}
          AND NOT regexp_matches(token, '^\\d+$');

        CREATE OR REPLACE TABLE target_ht_df AS
        SELECT country, hnum, token, COUNT(DISTINCT entity_id) AS df
        FROM target_house_tokens GROUP BY country, hnum, token;

        CREATE OR REPLACE TABLE pass_q_candidates AS
        SELECT DISTINCT s.s1_id, t.entity_id AS cand_id
        FROM s1_house_tokens s
        INNER JOIN target_house_tokens t ON s.country = t.country AND s.hnum = t.hnum AND s.token = t.token
        INNER JOIN target_ht_df d ON s.country = d.country AND s.hnum = d.hnum AND s.token = d.token
        WHERE d.df <= 35;
    """)

    # Pass R: 3-digit postal prefix + first 3 chars of core sorted name (DF <= 50)
    con.execute(r"""
        CREATE OR REPLACE TABLE s1_postal3 AS
        SELECT DISTINCT s1_id, country, LEFT(anchor, 3) AS postal3
        FROM s1_numeric_anchors WHERE LENGTH(anchor) >= 3;

        CREATE OR REPLACE TABLE target_postal3 AS
        SELECT DISTINCT entity_id, country, LEFT(anchor, 3) AS postal3
        FROM target_numeric_anchors WHERE LENGTH(anchor) >= 3;

        CREATE OR REPLACE TABLE s1_core3 AS
        SELECT entity_id AS s1_id, country, LEFT(core_sorted_name, 3) AS name3
        FROM val_s1_core WHERE LENGTH(core_sorted_name) >= 3;

        CREATE OR REPLACE TABLE target_core3 AS
        SELECT entity_id, country, LEFT(core_sorted_name, 3) AS name3
        FROM targets_core WHERE LENGTH(core_sorted_name) >= 3;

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

    # Pass U: Internal unit anchors (unit, ste, apt, flat, shop, lot) + 4-char street prefix (DF <= 200)
    con.execute(r"""
        CREATE OR REPLACE TABLE s1_units AS
        SELECT entity_id AS s1_id, country,
               regexp_extract(norm_addr, '\b(unit|ste|apt|flat|shop|lot)\s+([a-z0-9]+)\b', 2) AS unit_id,
               LEFT(norm_addr, 4) AS street4
        FROM val_s1
        WHERE regexp_extract(norm_addr, '\b(unit|ste|apt|flat|shop|lot)\s+([a-z0-9]+)\b', 2) != '';

        CREATE OR REPLACE TABLE target_units AS
        SELECT entity_id, country,
               regexp_extract(norm_addr, '\b(unit|ste|apt|flat|shop|lot)\s+([a-z0-9]+)\b', 2) AS unit_id,
               LEFT(norm_addr, 4) AS street4
        FROM targets
        WHERE regexp_extract(norm_addr, '\b(unit|ste|apt|flat|shop|lot)\s+([a-z0-9]+)\b', 2) != '';

        CREATE OR REPLACE TABLE unit_df AS
        SELECT country, unit_id, street4, COUNT(DISTINCT entity_id) AS df
        FROM target_units GROUP BY country, unit_id, street4;

        CREATE OR REPLACE TABLE pass_u_candidates AS
        SELECT DISTINCT s.s1_id, t.entity_id AS cand_id
        FROM s1_units s
        INNER JOIN target_units t ON s.country = t.country AND s.unit_id = t.unit_id AND s.street4 = t.street4
        INNER JOIN unit_df udf ON udf.country = s.country AND udf.unit_id = s.unit_id AND udf.street4 = s.street4
        WHERE udf.df <= 200;
    """)

    # Pass V: Flexible Composite rare address tokens (rarest token DF <= 200, ranks 1..5, composite joint DF <= 25)
    con.execute(f"""
        CREATE OR REPLACE TABLE s1_addr_token_pair AS
        WITH ranked AS (
            SELECT s.entity_id AS s1_id, s.country, t.token, df.df,
                   ROW_NUMBER() OVER (PARTITION BY s.entity_id ORDER BY df.df ASC, LENGTH(t.token) DESC) AS rnk
            FROM val_s1 s,
            LATERAL (SELECT unnest(string_split(s.norm_addr, ' ')) AS token) t
            INNER JOIN addr_token_df df ON s.country = df.country AND t.token = df.token
            WHERE LENGTH(t.token) >= 4 AND t.token NOT IN {ADDR_STOPWORDS_SQL}
              AND NOT regexp_matches(t.token, '^\\d+$')
              AND df.df > 0
        )
        SELECT r1.s1_id, r1.country,
               CASE WHEN r1.token <= r2.token THEN r1.token || '_' || r2.token
                    ELSE r2.token || '_' || r1.token END AS addr_pair_key
        FROM ranked r1 INNER JOIN ranked r2
          ON r1.s1_id = r2.s1_id AND r1.rnk < r2.rnk
        WHERE r1.rnk = 1 AND r1.df <= 200 AND r2.rnk <= 5;

        CREATE OR REPLACE TABLE target_addr_token_pair AS
        WITH ranked AS (
            SELECT tt.entity_id, tt.country, tt.token, df.df,
                   ROW_NUMBER() OVER (PARTITION BY tt.entity_id ORDER BY df.df ASC, LENGTH(tt.token) DESC) AS rnk
            FROM addr_target_tokens tt
            INNER JOIN addr_token_df df ON tt.country = df.country AND tt.token = df.token
            WHERE df.df > 0
        )
        SELECT r1.entity_id, r1.country,
               CASE WHEN r1.token <= r2.token THEN r1.token || '_' || r2.token
                    ELSE r2.token || '_' || r1.token END AS addr_pair_key
        FROM ranked r1 INNER JOIN ranked r2
          ON r1.entity_id = r2.entity_id AND r1.rnk < r2.rnk
        WHERE r1.rnk = 1 AND r1.df <= 200 AND r2.rnk <= 5;

        CREATE OR REPLACE TABLE target_addr_pair_df AS
        SELECT country, addr_pair_key, COUNT(DISTINCT entity_id) AS df
        FROM target_addr_token_pair GROUP BY country, addr_pair_key;

        CREATE OR REPLACE TABLE pass_v_candidates AS
        SELECT DISTINCT s.s1_id, t.entity_id AS cand_id
        FROM s1_addr_token_pair s
        INNER JOIN target_addr_token_pair t ON s.country = t.country AND s.addr_pair_key = t.addr_pair_key
        INNER JOIN target_addr_pair_df d ON d.country = s.country AND d.addr_pair_key = s.addr_pair_key
        WHERE d.df <= 25;
    """)

    sql_time = time.time() - t0
    print(f"  All 14 SQL passes executed in {sql_time:.1f}s.")

    # 6. Union 5 (C, S, E, F, H, I, J, M, P, Q, R, U, V, W)
    print("\n[6/7] Computing Union 5 with provenance flags...")
    t0 = time.time()
    con.execute("""
        CREATE OR REPLACE TABLE union5_candidates AS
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
               MAX(u)  AS blocked_by_pass_u,
               MAX(v)  AS blocked_by_pass_v,
               MAX(w)  AS blocked_by_pass_w,
               (MAX(c)+MAX(s)+MAX(e)+MAX(f)+MAX(h)+MAX(i)+MAX(j)+
                MAX(m)+MAX(p)+MAX(q)+MAX(r)+MAX(u)+MAX(v)+MAX(w)) AS num_blocking_passes
        FROM (
            SELECT s1_id, cand_id, 1 AS c,0 AS s,0 AS e,0 AS f,0 AS h,0 AS i,0 AS j,0 AS m,0 AS p,0 AS q,0 AS r,0 AS u,0 AS v,0 AS w FROM pass_c_candidates UNION ALL
            SELECT s1_id, cand_id, 0,1,0,0,0,0,0,0,0,0,0,0,0,0 FROM pass_s_candidates UNION ALL
            SELECT s1_id, cand_id, 0,0,1,0,0,0,0,0,0,0,0,0,0,0 FROM pass_e_candidates UNION ALL
            SELECT s1_id, cand_id, 0,0,0,1,0,0,0,0,0,0,0,0,0,0 FROM pass_f_candidates UNION ALL
            SELECT s1_id, cand_id, 0,0,0,0,1,0,0,0,0,0,0,0,0,0 FROM pass_h_candidates UNION ALL
            SELECT s1_id, cand_id, 0,0,0,0,0,1,0,0,0,0,0,0,0,0 FROM pass_i_candidates UNION ALL
            SELECT s1_id, cand_id, 0,0,0,0,0,0,1,0,0,0,0,0,0,0 FROM pass_j_candidates UNION ALL
            SELECT s1_id, cand_id, 0,0,0,0,0,0,0,1,0,0,0,0,0,0 FROM pass_m_candidates UNION ALL
            SELECT s1_id, cand_id, 0,0,0,0,0,0,0,0,1,0,0,0,0,0 FROM pass_p_candidates UNION ALL
            SELECT s1_id, cand_id, 0,0,0,0,0,0,0,0,0,1,0,0,0,0 FROM pass_q_candidates UNION ALL
            SELECT s1_id, cand_id, 0,0,0,0,0,0,0,0,0,0,1,0,0,0 FROM pass_r_candidates UNION ALL
            SELECT s1_id, cand_id, 0,0,0,0,0,0,0,0,0,0,0,1,0,0 FROM pass_u_candidates UNION ALL
            SELECT s1_id, cand_id, 0,0,0,0,0,0,0,0,0,0,0,0,1,0 FROM pass_v_candidates UNION ALL
            SELECT s1_id, cand_id, 0,0,0,0,0,0,0,0,0,0,0,0,0,1 FROM pass_w_candidates
        ) GROUP BY s1_id, cand_id;
    """)

    # 6b. Adaptive TF-IDF Fallback Retrieval (Pass X: Name, Pass Y: Address)
    print("\n[6b/7] Running Adaptive TF-IDF Fallback for low-candidate S1 entities (Pass X/Y)...")
    t_tfidf = time.time()

    low_cand_s1_df = con.execute("""
        WITH cand_counts AS (
            SELECT s1_id, COUNT(*) AS cnt FROM union5_candidates GROUP BY s1_id
        )
        SELECT s.entity_id, s.country, s.norm_name, s.norm_addr,
               COALESCE(c.cnt, 0) AS cand_count
        FROM val_s1 s
        LEFT JOIN cand_counts c ON s.entity_id = c.s1_id
        WHERE COALESCE(c.cnt, 0) <= 5;
    """).pl()
    cand_counts_dict = dict(zip(low_cand_s1_df["entity_id"].to_list(), low_cand_s1_df["cand_count"].to_list()))
    print(f"  Identified {len(low_cand_s1_df):,} S1 entities with <= 5 candidates needing fallback.")

    if len(low_cand_s1_df) > 0:
        targets_df = con.execute("SELECT entity_id, country, norm_name, norm_addr FROM targets").pl()
        fallback_engine = AdaptiveTFIDFFallback()
        fallback_engine.fit_from_dataframe(targets_df)

        fallback_pairs = fallback_engine.query_fallback_batch(
            s1_df=low_cand_s1_df,
            cand_counts=cand_counts_dict,
            name_threshold=0.65,
            addr_threshold=0.65,
        )

        if fallback_pairs:
            fallback_df = pl.DataFrame(fallback_pairs)
            con.register("fallback_pairs_raw", fallback_df)
            con.execute("""
                CREATE OR REPLACE TABLE fallback_candidates AS
                SELECT
                    s1_id, cand_id,
                    MAX(blocked_by_pass_x) AS blocked_by_pass_x,
                    MAX(blocked_by_pass_y) AS blocked_by_pass_y,
                    MAX(tfidf_name_cosine) AS tfidf_name_cosine,
                    MIN(tfidf_name_rank)   AS tfidf_name_rank,
                    MAX(tfidf_addr_cosine) AS tfidf_addr_cosine,
                    MIN(tfidf_addr_rank)   AS tfidf_addr_rank
                FROM fallback_pairs_raw
                GROUP BY s1_id, cand_id;
            """)
        else:
            con.execute("""
                CREATE OR REPLACE TABLE fallback_candidates (
                    s1_id VARCHAR, cand_id VARCHAR,
                    blocked_by_pass_x INTEGER, blocked_by_pass_y INTEGER,
                    tfidf_name_cosine FLOAT, tfidf_name_rank INTEGER,
                    tfidf_addr_cosine FLOAT, tfidf_addr_rank INTEGER
                );
            """)
    else:
        con.execute("""
            CREATE OR REPLACE TABLE fallback_candidates (
                s1_id VARCHAR, cand_id VARCHAR,
                blocked_by_pass_x INTEGER, blocked_by_pass_y INTEGER,
                tfidf_name_cosine FLOAT, tfidf_name_rank INTEGER,
                tfidf_addr_cosine FLOAT, tfidf_addr_rank INTEGER
            );
        """)

    # Combine Union 5 and Fallback into union_all_candidates
    con.execute("""
        CREATE OR REPLACE TABLE union_all_candidates AS
        SELECT
            s1_id, cand_id,
            MAX(blocked_by_pass_c) AS blocked_by_pass_c,
            MAX(blocked_by_pass_s) AS blocked_by_pass_s,
            MAX(blocked_by_pass_e) AS blocked_by_pass_e,
            MAX(blocked_by_pass_f) AS blocked_by_pass_f,
            MAX(blocked_by_pass_h) AS blocked_by_pass_h,
            MAX(blocked_by_pass_i) AS blocked_by_pass_i,
            MAX(blocked_by_pass_j) AS blocked_by_pass_j,
            MAX(blocked_by_pass_m) AS blocked_by_pass_m,
            MAX(blocked_by_pass_p) AS blocked_by_pass_p,
            MAX(blocked_by_pass_q) AS blocked_by_pass_q,
            MAX(blocked_by_pass_r) AS blocked_by_pass_r,
            MAX(blocked_by_pass_u) AS blocked_by_pass_u,
            MAX(blocked_by_pass_v) AS blocked_by_pass_v,
            MAX(blocked_by_pass_w) AS blocked_by_pass_w,
            MAX(blocked_by_pass_x) AS blocked_by_pass_x,
            MAX(blocked_by_pass_y) AS blocked_by_pass_y,
            (MAX(blocked_by_pass_c) + MAX(blocked_by_pass_s) + MAX(blocked_by_pass_e) +
             MAX(blocked_by_pass_f) + MAX(blocked_by_pass_h) + MAX(blocked_by_pass_i) +
             MAX(blocked_by_pass_j) + MAX(blocked_by_pass_m) + MAX(blocked_by_pass_p) +
             MAX(blocked_by_pass_q) + MAX(blocked_by_pass_r) + MAX(blocked_by_pass_u) +
             MAX(blocked_by_pass_v) + MAX(blocked_by_pass_w) + MAX(blocked_by_pass_x) +
             MAX(blocked_by_pass_y)) AS num_blocking_passes,
            MAX(tfidf_name_cosine) AS tfidf_name_cosine,
            MIN(tfidf_name_rank)   AS tfidf_name_rank,
            MAX(tfidf_addr_cosine) AS tfidf_addr_cosine,
            MIN(tfidf_addr_rank)   AS tfidf_addr_rank
        FROM (
            SELECT
                s1_id, cand_id,
                blocked_by_pass_c, blocked_by_pass_s, blocked_by_pass_e,
                blocked_by_pass_f, blocked_by_pass_h, blocked_by_pass_i,
                blocked_by_pass_j, blocked_by_pass_m, blocked_by_pass_p,
                blocked_by_pass_q, blocked_by_pass_r, blocked_by_pass_u,
                blocked_by_pass_v, blocked_by_pass_w,
                0 AS blocked_by_pass_x, 0 AS blocked_by_pass_y,
                0.0 AS tfidf_name_cosine, 999 AS tfidf_name_rank,
                0.0 AS tfidf_addr_cosine, 999 AS tfidf_addr_rank
            FROM union5_candidates
            UNION ALL
            SELECT
                s1_id, cand_id,
                0 AS blocked_by_pass_c, 0 AS blocked_by_pass_s, 0 AS blocked_by_pass_e,
                0 AS blocked_by_pass_f, 0 AS blocked_by_pass_h, 0 AS blocked_by_pass_i,
                0 AS blocked_by_pass_j, 0 AS blocked_by_pass_m, 0 AS blocked_by_pass_p,
                0 AS blocked_by_pass_q, 0 AS blocked_by_pass_r, 0 AS blocked_by_pass_u,
                0 AS blocked_by_pass_v, 0 AS blocked_by_pass_w,
                blocked_by_pass_x, blocked_by_pass_y,
                tfidf_name_cosine, tfidf_name_rank,
                tfidf_addr_cosine, tfidf_addr_rank
            FROM fallback_candidates
        )
        GROUP BY s1_id, cand_id;

        CREATE OR REPLACE TABLE union5_candidates AS
        SELECT * FROM union_all_candidates;
    """)

    con.execute("""
        CREATE OR REPLACE TABLE pass_x_candidates AS
        SELECT s1_id, cand_id FROM union5_candidates WHERE blocked_by_pass_x = 1;

        CREATE OR REPLACE TABLE pass_y_candidates AS
        SELECT s1_id, cand_id FROM union5_candidates WHERE blocked_by_pass_y = 1;
    """)
    print(f"  Fallback retrieval completed in {time.time() - t_tfidf:.2f}s.")

    if not is_test and total_gt > 0:
        u5_stats = evaluate_recall(con, "union5_candidates", total_gt)
        stats = con.execute("""
            SELECT AVG(cnt), MEDIAN(cnt),
                   PERCENTILE_CONT(0.95) WITHIN GROUP (ORDER BY cnt),
                   PERCENTILE_CONT(0.99) WITHIN GROUP (ORDER BY cnt),
                   MAX(cnt)
            FROM (SELECT s1_id, COUNT(*) AS cnt FROM union5_candidates GROUP BY s1_id)
        """).fetchone()

        print("\n" + "=" * 90)
        print(f"Union All (V5 Blocking) : {u5_stats['candidate_pairs']:,} pairs | Recall: {u5_stats['candidate_recall_pct']:.2f}% | Density: {u5_stats['positive_density_pct']:.2f}%")
        print(f"Per-S1 Candidates       : Mean={stats[0]:.1f}, Median={stats[1]:.0f}, P95={stats[2]:.0f}, P99={stats[3]:.0f}, Max={stats[4]}")
        print("=" * 90)

        # Per-pass stats
        for pass_name, table_name in [
            ("C", "pass_c_candidates"), ("S", "pass_s_candidates"), ("E", "pass_e_candidates"),
            ("F", "pass_f_candidates"), ("H", "pass_h_candidates"), ("I", "pass_i_candidates"),
            ("J", "pass_j_candidates"), ("M", "pass_m_candidates"), ("P", "pass_p_candidates"),
            ("Q", "pass_q_candidates"), ("R", "pass_r_candidates"), ("U", "pass_u_candidates"),
            ("V", "pass_v_candidates"), ("W", "pass_w_candidates"),
            ("X", "pass_x_candidates"), ("Y", "pass_y_candidates")
        ]:
            r = evaluate_recall(con, table_name, total_gt)
            recalls[f"pass_{pass_name}"] = r
            print(f"    Pass {pass_name:2s}: {r['candidate_pairs']:8,} pairs, {r['true_hits']:6,} hits ({r['candidate_recall_pct']:5.2f}%), density={r['positive_density_pct']:5.2f}%")
    else:
        n_pairs = con.execute("SELECT COUNT(*) FROM union5_candidates").fetchone()[0]
        u5_stats = {"candidate_pairs": n_pairs, "true_hits": 0, "candidate_recall_pct": 0.0, "positive_density_pct": 0.0}
        stats = (0.0, 0, 0, 0, 0)
        print(f"\nUnion 5 generated {n_pairs:,} total candidate pairs.")

    # 7. Export to TSV
    t0 = time.time()
    if is_test:
        print(f"\n[7/7] Fast streaming export of {u5_stats['candidate_pairs']:,} candidates to {output_tsv}...")
        # Step A: Pre-sort candidates in DuckDB across all threads (~10-15s)
        con.execute("""
            CREATE OR REPLACE TABLE sorted_test_cands AS
            SELECT s1_id, cand_id FROM union5_candidates ORDER BY s1_id, cand_id;
        """)
        # Step B: Fast streaming write in Python (O(N) single-pass without per-group sort overhead)
        s1_ids_stream = [r[0] for r in con.execute("SELECT entity_id FROM target_s1_ids ORDER BY entity_id").fetchall()]
        
        output_tsv.parent.mkdir(parents=True, exist_ok=True)
        with open(output_tsv, "w", encoding="utf-8") as f:
            f.write("source1_entity_id\tcandidate_entity_ids\n")
            
            cand_reader = con.execute("SELECT s1_id, cand_id FROM sorted_test_cands").to_arrow_reader(batch_size=500_000)
            curr_s1_idx = 0
            curr_s1_id = None
            curr_cands = []
            
            for batch in cand_reader:
                s1_arr = batch["s1_id"].to_pylist()
                c_arr = batch["cand_id"].to_pylist()
                
                for s1_val, c_val in zip(s1_arr, c_arr):
                    if s1_val != curr_s1_id:
                        if curr_s1_id is not None:
                            # Catch up any S1 entities that had zero candidates
                            while curr_s1_idx < len(s1_ids_stream) and s1_ids_stream[curr_s1_idx] < curr_s1_id:
                                f.write(f"{s1_ids_stream[curr_s1_idx]}\t\n")
                                curr_s1_idx += 1
                            f.write(f"{curr_s1_id}\t{','.join(curr_cands)}\n")
                            if curr_s1_idx < len(s1_ids_stream) and s1_ids_stream[curr_s1_idx] == curr_s1_id:
                                curr_s1_idx += 1
                        curr_s1_id = s1_val
                        curr_cands = [c_val]
                    else:
                        curr_cands.append(c_val)
            
            if curr_s1_id is not None:
                while curr_s1_idx < len(s1_ids_stream) and s1_ids_stream[curr_s1_idx] < curr_s1_id:
                    f.write(f"{s1_ids_stream[curr_s1_idx]}\t\n")
                    curr_s1_idx += 1
                f.write(f"{curr_s1_id}\t{','.join(curr_cands)}\n")
                if curr_s1_idx < len(s1_ids_stream) and s1_ids_stream[curr_s1_idx] == curr_s1_id:
                    curr_s1_idx += 1
            
            # Trailing S1 entities with zero candidates
            while curr_s1_idx < len(s1_ids_stream):
                f.write(f"{s1_ids_stream[curr_s1_idx]}\t\n")
                curr_s1_idx += 1

        con.execute("DROP TABLE IF EXISTS sorted_test_cands;")
    else:
        print(f"\n[7/7] Exporting {u5_stats['candidate_pairs']:,} pairwise candidates to {output_tsv}...")
        con.execute(f"""
            COPY (
                SELECT s1_id AS source1_entity_id, cand_id AS target_entity_id,
                       blocked_by_pass_c, blocked_by_pass_s, blocked_by_pass_e,
                       blocked_by_pass_f, blocked_by_pass_h, blocked_by_pass_i,
                       blocked_by_pass_j, blocked_by_pass_m, blocked_by_pass_p,
                       blocked_by_pass_q, blocked_by_pass_r, blocked_by_pass_u,
                       blocked_by_pass_v, blocked_by_pass_w, blocked_by_pass_x,
                       blocked_by_pass_y, num_blocking_passes,
                       tfidf_name_cosine, tfidf_name_rank, tfidf_addr_cosine, tfidf_addr_rank
                FROM union5_candidates ORDER BY s1_id, cand_id
            ) TO '{output_tsv.as_posix()}' (DELIMITER '\\t', HEADER TRUE);
        """)
    tsv_mb = os.path.getsize(output_tsv) / (1024 * 1024)
    print(f"  Exported in {time.time()-t0:.2f}s ({tsv_mb:.2f} MB)")

    report = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "phase": "Phase 10 / V5 Blocking (Union 5 + Adaptive TF-IDF X/Y)",
        "passes": "C, S, E, F, H, I, J, M, P, Q, R, U, V, W, X, Y (16 passes)",
        "total_val_gt_pairs": total_gt,
        "union5": {
            **u5_stats,
            "mean_per_s1":   round(float(stats[0]), 2),
            "median_per_s1": int(stats[1]),
            "p95_per_s1":    int(stats[2]),
            "p99_per_s1":    int(stats[3]),
            "max_per_s1":    int(stats[4]),
        },
        "individual_passes_standalone": recalls,
        "output_tsv": str(output_tsv),
        "runtime_s": round(time.time() - t_total, 1),
    }

    with open(REPORT_FILE, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"Report saved to {REPORT_FILE}")
    print(f"\nBLOCKING V4 COMPLETED in {time.time()-t_total:.1f}s total.")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run blocking candidate generation")
    parser.add_argument("--train-s1", "--s1-file", dest="s1_file", type=Path, default=None, help="S1 IDs parquet path")
    parser.add_argument("--output", type=Path, default=TSV_FILE, help="Output candidate TSV path")
    parser.add_argument("--data-dir", type=Path, default=None, help="Dataset directory")
    parser.add_argument("--threads", type=int, default=8, help="Number of threads")
    parser.add_argument("--is-test", action="store_true", help="Test mode")
    args = parser.parse_args()

    run_blocking_v4(
        s1_file=args.s1_file,
        output_tsv=args.output,
        data_dir=args.data_dir,
        is_test=args.is_test,
        threads=args.threads,
    )
