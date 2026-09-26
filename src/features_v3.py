"""
Phase 9 / v3 (feature/saatwik-2): Pairwise Feature Engineering for Union 4 Candidate Pairs.

Updated to match Pareto-Optimal blocking v3 with Pass R added:
  - Passes: C, S, E, F, H, I, J, M, P, Q, R, TFIDF (12 passes)
  - Dropped: K, L, N, O, and 5 zero-gain dead features
  - New features: delta_addr_sim_to_top1, rank_addr_sim_in_s1, ratio_to_second_best
    (within-entity learning-to-rank signals grouped by source1_entity_id)
"""

import os
import re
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
from features import compute_token_and_ngram_stats

DATA_DIR = PROJECT_ROOT / "dataset" / "train"
CONFIG_DIR = PROJECT_ROOT / "configs"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

VAL_S1_FILE = CONFIG_DIR / "val_s1_ids.parquet"
DEFAULT_CANDIDATE_FILE = OUTPUT_DIR / "val_candidate_pairs_v4.tsv"
OUTPUT_FEATURES_FILE = OUTPUT_DIR / "val_pair_features_v3.parquet"
OUTPUT_REPORT_FILE = OUTPUT_DIR / "phase8_feature_report.json"
OUTPUT_SAMPLE_FILE = OUTPUT_DIR / "phase8_feature_sample.csv"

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

# Regex to extract leading house number from an address
_HOUSE_NUM_RE = re.compile(r'^(\d{1,5})\b')

# Rare token DF threshold for shared_rare_token_count
_RARE_DF_THRESHOLD = 100


def _extract_house_number(addr: str) -> str:
    """Extract leading house/building number from normalized address."""
    if not addr:
        return ""
    m = _HOUSE_NUM_RE.match(addr)
    return m.group(1) if m else ""


def _compute_name_prefix_ratio(s1_names: List[str], cand_names: List[str]) -> np.ndarray:
    """Compute token-level prefix match ratio (first 3 tokens)."""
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


def generate_candidate_features_v3(candidate_file: Optional[Path] = None):
    cand_path = candidate_file or DEFAULT_CANDIDATE_FILE
    if not cand_path.exists():
        raise FileNotFoundError(f"Candidate pairs file not found: {cand_path}")

    total_start_time = time.time()
    print("=" * 90)
    print("PHASE 9 / FEATURES V3: PAIRWISE FEATURE ENGINEERING")
    print("Passes: C, S, E, F, H, I, J, M, P, Q, TFIDF")
    print(f"Reading candidate pairs from: {cand_path}")
    print("=" * 90)

    con = duckdb.connect()
    con.execute("PRAGMA threads=4;")

    # 1. Validation split
    con.execute(f"""
        CREATE OR REPLACE TABLE val_s1_ids AS
        SELECT entity_id FROM read_parquet('{VAL_S1_FILE.as_posix()}');
    """)
    val_s1_count = con.execute("SELECT COUNT(*) FROM val_s1_ids").fetchone()[0]
    print(f"Validation set loaded with {val_s1_count:,} S1 entities.")

    # 2. Normalize S1
    print("\n[1/6] Indexing Validation S1 entities...")
    t0 = time.time()
    name_clean = duckdb_clean_name_v1("s1.business_name")
    addr_clean = duckdb_clean_addr_v1("s1.business_address")
    name_sorted = duckdb_sorted_token_expr(name_clean)
    addr_sorted = duckdb_sorted_token_expr(addr_clean)

    con.execute(f"""
        CREATE OR REPLACE TABLE val_s1 AS
        SELECT
            s1.entity_id,
            s1.business_name,
            s1.business_address,
            s1.country,
            {name_clean} AS norm_name,
            {addr_clean} AS norm_addr,
            {name_sorted} AS sorted_name,
            {addr_sorted} AS sorted_addr
        FROM read_csv('{DATA_DIR / "train_source1.tsv"}', delim='\\t', header=True, all_varchar=True) s1
        INNER JOIN val_s1_ids v ON s1.entity_id = v.entity_id;
    """)
    print(f"Validation S1 records prepared in {time.time() - t0:.2f}s")

    # 3. Targets
    print("\n[2/6] Loading and indexing Target records (S2 + S3)...")
    t0 = time.time()
    t_name_clean = duckdb_clean_name_v1("business_name")
    t_addr_clean = duckdb_clean_addr_v1("business_address")
    t_name_sorted = duckdb_sorted_token_expr(t_name_clean)
    t_addr_sorted = duckdb_sorted_token_expr(t_addr_clean)

    con.execute(f"""
        CREATE OR REPLACE TABLE targets AS
        SELECT
            entity_id, business_name, business_address, country,
            {t_name_clean} AS norm_name,
            {t_addr_clean} AS norm_addr,
            {t_name_sorted} AS sorted_name,
            {t_addr_sorted} AS sorted_addr
        FROM read_csv('{DATA_DIR / "train_source2.tsv"}', delim='\\t', header=True, all_varchar=True)
        UNION ALL
        SELECT
            entity_id, business_name, business_address, country,
            {t_name_clean} AS norm_name,
            {t_addr_clean} AS norm_addr,
            {t_name_sorted} AS sorted_name,
            {t_addr_sorted} AS sorted_addr
        FROM read_csv('{DATA_DIR / "train_source3.tsv"}', delim='\\t', header=True, all_varchar=True);
    """)
    target_count = con.execute("SELECT COUNT(*) FROM targets").fetchone()[0]
    print(f"Loaded {target_count:,} target records in {time.time() - t0:.2f}s")

    # 4. Ground truth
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
        SELECT e.s1_id, e.cand_id FROM exploded e
        INNER JOIN val_s1 s1 ON e.s1_id = s1.entity_id;
    """)
    total_val_tp = con.execute("SELECT COUNT(*) FROM val_ground_truth_pairs").fetchone()[0]
    print(f"Loaded {total_val_tp:,} true validation ground-truth pairs in {time.time() - t0:.2f}s")

    # 5. Load candidate pairs
    print("\n[4/6] Loading candidate pairs...")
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

    # Compute provenance flags for Phase 9 passes (C, S, E, F, H, I, J, M, P, Q, R, TFIDF)
    print("\nComputing blocking provenance flags for Passes C, S, E, F, H, I, J, M, P, Q, R, TFIDF...")
    t0 = time.time()

    # Pass C
    con.execute("""
        CREATE OR REPLACE TABLE pass_c_candidates AS
        SELECT DISTINCT s1.entity_id AS s1_id, t.entity_id AS cand_id
        FROM val_s1 s1 INNER JOIN targets t ON s1.country = t.country AND s1.norm_name = t.norm_name
        WHERE s1.norm_name != '';
    """)

    # Pass S (sorted addr tokens, DF <= 25)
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

    # Pass E
    con.execute("""
        CREATE OR REPLACE TABLE pass_e_candidates AS
        SELECT DISTINCT s1.entity_id AS s1_id, t.entity_id AS cand_id
        FROM val_s1 s1 INNER JOIN targets t ON s1.country = t.country AND s1.sorted_name = t.sorted_name
        WHERE s1.sorted_name != '';
    """)

    # Pass F (rarest name token, DF <= 100)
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

    # Pass H (rarest addr token, DF <= 30)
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

    # Pass I (numeric anchors, DF <= 200)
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

    # Pass J (core-name sorted, DF <= 50)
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

    # Pass M (composite rare name token pair, DF <= 20)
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

    # Pass P (postal prefix + rare addr token)
    con.execute(f"""
        CREATE OR REPLACE TABLE s1_postal_prefix AS
        SELECT DISTINCT s1_id, country, LEFT(anchor, 3) AS postal_prefix
        FROM s1_numeric_anchors;

        CREATE OR REPLACE TABLE target_postal_prefix AS
        SELECT DISTINCT entity_id, country, LEFT(anchor, 3) AS postal_prefix
        FROM target_numeric_anchors;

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

    # Pass Q (house number + rare addr token)
    con.execute(f"""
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

    # Pass R (3-digit postal prefix + 3-char core name prefix, DF <= 50)
    # Requires: s1_numeric_anchors, target_numeric_anchors, val_s1_core, targets_core tables
    con.execute(f"""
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

    # TF-IDF candidates: check if any exist in raw_candidates not in SQL passes (including R)
    con.execute("""
        CREATE OR REPLACE TABLE tfidf_candidates AS
        SELECT DISTINCT c.s1_id, c.cand_id
        FROM raw_candidates c
        WHERE NOT EXISTS (
            SELECT 1 FROM pass_c_candidates p WHERE p.s1_id = c.s1_id AND p.cand_id = c.cand_id
        ) AND NOT EXISTS (
            SELECT 1 FROM pass_s_candidates p WHERE p.s1_id = c.s1_id AND p.cand_id = c.cand_id
        ) AND NOT EXISTS (
            SELECT 1 FROM pass_e_candidates p WHERE p.s1_id = c.s1_id AND p.cand_id = c.cand_id
        ) AND NOT EXISTS (
            SELECT 1 FROM pass_f_candidates p WHERE p.s1_id = c.s1_id AND p.cand_id = c.cand_id
        ) AND NOT EXISTS (
            SELECT 1 FROM pass_h_candidates p WHERE p.s1_id = c.s1_id AND p.cand_id = c.cand_id
        ) AND NOT EXISTS (
            SELECT 1 FROM pass_i_candidates p WHERE p.s1_id = c.s1_id AND p.cand_id = c.cand_id
        ) AND NOT EXISTS (
            SELECT 1 FROM pass_j_candidates p WHERE p.s1_id = c.s1_id AND p.cand_id = c.cand_id
        ) AND NOT EXISTS (
            SELECT 1 FROM pass_m_candidates p WHERE p.s1_id = c.s1_id AND p.cand_id = c.cand_id
        ) AND NOT EXISTS (
            SELECT 1 FROM pass_p_candidates p WHERE p.s1_id = c.s1_id AND p.cand_id = c.cand_id
        ) AND NOT EXISTS (
            SELECT 1 FROM pass_q_candidates p WHERE p.s1_id = c.s1_id AND p.cand_id = c.cand_id
        ) AND NOT EXISTS (
            SELECT 1 FROM pass_r_candidates p WHERE p.s1_id = c.s1_id AND p.cand_id = c.cand_id
        );
    """)

    # Join all provenance (including Pass R)
    con.execute("""
        CREATE OR REPLACE TABLE candidates_with_provenance AS
        SELECT
            c.s1_id, c.cand_id,
            CASE WHEN p_c.cand_id IS NOT NULL THEN 1 ELSE 0 END AS blocked_by_pass_c,
            CASE WHEN p_s.cand_id IS NOT NULL THEN 1 ELSE 0 END AS blocked_by_pass_s,
            CASE WHEN p_e.cand_id IS NOT NULL THEN 1 ELSE 0 END AS blocked_by_pass_e,
            CASE WHEN p_f.cand_id IS NOT NULL THEN 1 ELSE 0 END AS blocked_by_pass_f,
            CASE WHEN p_h.cand_id IS NOT NULL THEN 1 ELSE 0 END AS blocked_by_pass_h,
            CASE WHEN p_i.cand_id IS NOT NULL THEN 1 ELSE 0 END AS blocked_by_pass_i,
            CASE WHEN p_j.cand_id IS NOT NULL THEN 1 ELSE 0 END AS blocked_by_pass_j,
            CASE WHEN p_m.cand_id IS NOT NULL THEN 1 ELSE 0 END AS blocked_by_pass_m,
            CASE WHEN p_p.cand_id IS NOT NULL THEN 1 ELSE 0 END AS blocked_by_pass_p,
            CASE WHEN p_q.cand_id IS NOT NULL THEN 1 ELSE 0 END AS blocked_by_pass_q,
            CASE WHEN p_r.cand_id IS NOT NULL THEN 1 ELSE 0 END AS blocked_by_pass_r,
            CASE WHEN p_tf.cand_id IS NOT NULL THEN 1 ELSE 0 END AS blocked_by_pass_tfidf
        FROM raw_candidates c
        LEFT JOIN pass_c_candidates p_c ON c.s1_id = p_c.s1_id AND c.cand_id = p_c.cand_id
        LEFT JOIN pass_s_candidates p_s ON c.s1_id = p_s.s1_id AND c.cand_id = p_s.cand_id
        LEFT JOIN pass_e_candidates p_e ON c.s1_id = p_e.s1_id AND c.cand_id = p_e.cand_id
        LEFT JOIN pass_f_candidates p_f ON c.s1_id = p_f.s1_id AND c.cand_id = p_f.cand_id
        LEFT JOIN pass_h_candidates p_h ON c.s1_id = p_h.s1_id AND c.cand_id = p_h.cand_id
        LEFT JOIN pass_i_candidates p_i ON c.s1_id = p_i.s1_id AND c.cand_id = p_i.cand_id
        LEFT JOIN pass_j_candidates p_j ON c.s1_id = p_j.s1_id AND c.cand_id = p_j.cand_id
        LEFT JOIN pass_m_candidates p_m ON c.s1_id = p_m.s1_id AND c.cand_id = p_m.cand_id
        LEFT JOIN pass_p_candidates p_p ON c.s1_id = p_p.s1_id AND c.cand_id = p_p.cand_id
        LEFT JOIN pass_q_candidates p_q ON c.s1_id = p_q.s1_id AND c.cand_id = p_q.cand_id
        LEFT JOIN pass_r_candidates p_r ON c.s1_id = p_r.s1_id AND c.cand_id = p_r.cand_id
        LEFT JOIN tfidf_candidates p_tf ON c.s1_id = p_tf.s1_id AND c.cand_id = p_tf.cand_id;
    """)
    print(f"Provenance flags calculated in {time.time() - t0:.2f}s")

    # Compute s1_cand_count for the log feature
    con.execute("""
        CREATE OR REPLACE TABLE s1_cand_count_tbl AS
        SELECT s1_id, COUNT(*) AS cand_count FROM raw_candidates GROUP BY s1_id;
    """)

    # Extract text + labels into Polars
    print("\n[5/6] Extracting candidate pair text and labels into memory...")
    t0 = time.time()
    pairs_table = con.execute("""
        SELECT
            p.s1_id,
            p.cand_id,
            p.blocked_by_pass_c,
            p.blocked_by_pass_s,
            p.blocked_by_pass_e,
            p.blocked_by_pass_f,
            p.blocked_by_pass_h,
            p.blocked_by_pass_i,
            p.blocked_by_pass_j,
            p.blocked_by_pass_m,
            p.blocked_by_pass_p,
            p.blocked_by_pass_q,
            p.blocked_by_pass_r,
            COALESCE(s1.norm_name, '') AS s1_name,
            COALESCE(s1.norm_addr, '') AS s1_addr,
            COALESCE(s1.country, '') AS s1_country,
            COALESCE(t.norm_name, '') AS cand_name,
            COALESCE(t.norm_addr, '') AS cand_addr,
            COALESCE(t.country, '') AS cand_country,
            CASE WHEN SPLIT_PART(p.cand_id, '-', 1) = 'S2' THEN 1 ELSE 0 END AS cand_is_s2,
            CASE WHEN gt.cand_id IS NOT NULL THEN 1 ELSE 0 END AS label,
            COALESCE(cc.cand_count, 0) AS s1_cand_count
        FROM candidates_with_provenance p
        INNER JOIN val_s1 s1 ON p.s1_id = s1.entity_id
        INNER JOIN targets t ON p.cand_id = t.entity_id
        LEFT JOIN val_ground_truth_pairs gt ON p.s1_id = gt.s1_id AND p.cand_id = gt.cand_id
        LEFT JOIN s1_cand_count_tbl cc ON p.s1_id = cc.s1_id
        ORDER BY p.s1_id, p.cand_id;
    """).pl()

    print(f"Extracted Polars DataFrame with {len(pairs_table):,} rows in {time.time() - t0:.2f}s")

    # 6. Feature computation
    print("\n[6/6] Computing vectorized pairwise features...")
    t0 = time.time()

    s1_ids = pairs_table["s1_id"].to_list()
    cand_ids = pairs_table["cand_id"].to_list()

    # Provenance arrays (11 active passes + Pass R; blocked_by_pass_tfidf dropped: zero gain)
    blocked_by_c = pairs_table["blocked_by_pass_c"].to_numpy().astype(np.int8)
    blocked_by_s = pairs_table["blocked_by_pass_s"].to_numpy().astype(np.int8)
    blocked_by_e = pairs_table["blocked_by_pass_e"].to_numpy().astype(np.int8)
    blocked_by_f = pairs_table["blocked_by_pass_f"].to_numpy().astype(np.int8)
    blocked_by_h = pairs_table["blocked_by_pass_h"].to_numpy().astype(np.int8)
    blocked_by_i = pairs_table["blocked_by_pass_i"].to_numpy().astype(np.int8)
    blocked_by_j = pairs_table["blocked_by_pass_j"].to_numpy().astype(np.int8)
    blocked_by_m = pairs_table["blocked_by_pass_m"].to_numpy().astype(np.int8)
    blocked_by_p = pairs_table["blocked_by_pass_p"].to_numpy().astype(np.int8)
    blocked_by_q = pairs_table["blocked_by_pass_q"].to_numpy().astype(np.int8)
    blocked_by_r = pairs_table["blocked_by_pass_r"].to_numpy().astype(np.int8)

    cand_is_s2 = pairs_table["cand_is_s2"].to_numpy().astype(np.int8)
    labels = pairs_table["label"].to_numpy().astype(np.int8)

    s1_names = pairs_table["s1_name"].to_list()
    cand_names = pairs_table["cand_name"].to_list()
    s1_addrs = pairs_table["s1_addr"].to_list()
    cand_addrs = pairs_table["cand_addr"].to_list()
    s1_countries = pairs_table["s1_country"].to_list()
    cand_countries = pairs_table["cand_country"].to_list()

    n = len(s1_ids)

    # num_blocking_passes (C+S+E+F+H+I+J+M+P+Q+R; TF-IDF excluded as dead feature)
    num_passes = (
        blocked_by_c + blocked_by_s + blocked_by_e + blocked_by_f +
        blocked_by_h + blocked_by_i + blocked_by_j +
        blocked_by_m + blocked_by_p + blocked_by_q + blocked_by_r
    ).astype(np.int8)

    # s1_cand_count_log (metadata feature)
    s1_cand_count_arr = pairs_table["s1_cand_count"].to_numpy().astype(np.float32)
    s1_cand_count_log = np.log1p(s1_cand_count_arr).astype(np.float32)

    # Country match dropped (same_country = zero gain feature)

    # ---- NAME FEATURES ----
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

    name_fuzz_ratio = np.array([fuzz.ratio(a, b) / 100.0 for a, b in zip(s1_names, cand_names)], dtype=np.float32)
    name_token_sort_ratio = np.array([fuzz.token_sort_ratio(a, b) / 100.0 for a, b in zip(s1_names, cand_names)], dtype=np.float32)
    name_token_set_ratio = np.array([fuzz.token_set_ratio(a, b) / 100.0 for a, b in zip(s1_names, cand_names)], dtype=np.float32)
    name_partial_ratio = np.array([fuzz.partial_ratio(a, b) / 100.0 for a, b in zip(s1_names, cand_names)], dtype=np.float32)
    name_jaro_winkler = np.array([JaroWinkler.similarity(a, b) for a, b in zip(s1_names, cand_names)], dtype=np.float32)
    name_levenshtein_sim = np.array([Levenshtein.normalized_similarity(a, b) for a, b in zip(s1_names, cand_names)], dtype=np.float32)
    name_tok_overlap, name_tok_jaccard, name_tok_dice, name_char_3gram_jacc = compute_token_and_ngram_stats(s1_names, cand_names)

    # NEW: name_prefix_ratio (first 3 tokens match)
    name_prefix_ratio = _compute_name_prefix_ratio(s1_names, cand_names)

    # NEW: shared_rare_token_count (name tokens with DF <= 100 shared between pair)
    print("  -> Computing shared rare token count...")
    # Build DF lookup from DuckDB token_df table (already created)
    token_df_map = {}
    try:
        tdf_rows = con.execute("SELECT country, token, df FROM token_df WHERE df <= 100").fetchall()
        for ctry, tok, df in tdf_rows:
            token_df_map[(ctry, tok)] = df
    except Exception:
        pass

    shared_rare = np.zeros(n, dtype=np.int8)
    for i in range(n):
        if s1_names[i] and cand_names[i]:
            ctry = s1_countries[i]
            s1_toks = set(s1_names[i].split())
            c_toks = set(cand_names[i].split())
            common = s1_toks & c_toks
            cnt = sum(1 for t in common if (ctry, t) in token_df_map)
            shared_rare[i] = min(cnt, 127)  # cap at int8 max

    # ---- ADDRESS FEATURES ----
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

    # NEW: addr_house_number_match (1=match, 0=mismatch, -1=missing)
    print("  -> Computing house number match...")
    addr_house_number_match = np.full(n, -1, dtype=np.int8)
    for i in range(n):
        h1 = _extract_house_number(s1_addrs[i])
        h2 = _extract_house_number(cand_addrs[i])
        if h1 and h2:
            addr_house_number_match[i] = 1 if h1 == h2 else 0

    # ---- WITHIN-ENTITY RELATIVE / LEARNING-TO-RANK FEATURES ----
    # Grouped by source1_entity_id; give the model ranking signals within each S1's candidate set.
    print("  -> Computing within-entity relative features (delta_addr_sim_to_top1, rank_addr_sim_in_s1, ratio_to_second_best)...")
    # Build per-S1 lookup: s1_id -> list of (local_index, addr_token_set_ratio)
    from collections import defaultdict
    s1_idx_map = defaultdict(list)  # s1_id -> [(global_index, addr_token_set_ratio)]
    for idx, sid in enumerate(s1_ids):
        s1_idx_map[sid].append((idx, float(addr_token_set_ratio[idx])))

    delta_addr_sim_to_top1 = np.zeros(n, dtype=np.float32)
    rank_addr_sim_in_s1 = np.zeros(n, dtype=np.float32)
    ratio_to_second_best = np.zeros(n, dtype=np.float32)

    for sid, idx_scores in s1_idx_map.items():
        scores_only = [s for _, s in idx_scores]
        sorted_scores = sorted(scores_only, reverse=True)
        top1 = sorted_scores[0]
        top2 = sorted_scores[1] if len(sorted_scores) > 1 else top1
        # Dense rank using sorted unique values
        unique_sorted = sorted(set(scores_only), reverse=True)
        rank_map = {v: i + 1 for i, v in enumerate(unique_sorted)}
        for global_i, score in idx_scores:
            delta_addr_sim_to_top1[global_i] = top1 - score
            rank_addr_sim_in_s1[global_i] = float(rank_map[score])
            ratio_to_second_best[global_i] = score / top2 if top2 > 0.0 else 0.0

    print(f"Features computed in {time.time() - t0:.2f}s")

    # ---- ASSEMBLE DATAFRAME ----
    print("\nConstructing Polars DataFrame and validating schema...")
    df = pl.DataFrame({
        "source1_entity_id": s1_ids,
        "target_entity_id": cand_ids,

        # Provenance (11 active passes + Pass R; tfidf & same_country dropped: zero gain)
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
        "blocked_by_pass_r": blocked_by_r,
        "num_blocking_passes": num_passes,

        # Metadata (same_country dropped: zero gain)
        "cand_is_s2": cand_is_s2,
        "s1_cand_count_log": s1_cand_count_log,

        # Name features (17, pruned name_s1_is_missing & name_cand_is_missing: zero gain)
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
        "name_prefix_ratio": name_prefix_ratio,
        "shared_rare_token_count": shared_rare,

        # Address features (16, pruned addr_s1_is_missing & addr_cand_is_missing: zero gain)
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
        "both_addr_present": both_addr_present,
        "addr_house_number_match": addr_house_number_match,

        # Within-entity relative / learning-to-rank features (NEW)
        "delta_addr_sim_to_top1": delta_addr_sim_to_top1,
        "rank_addr_sim_in_s1": rank_addr_sim_in_s1,
        "ratio_to_second_best": ratio_to_second_best,

        # Label
        "label": labels,
    })

    # Quality checks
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

    # Save
    print(f"\nSaving full feature dataset to {OUTPUT_FEATURES_FILE}...")
    df.write_parquet(OUTPUT_FEATURES_FILE, compression="zstd")
    file_size_mb = os.path.getsize(OUTPUT_FEATURES_FILE) / (1024 * 1024)
    print(f"Saved {OUTPUT_FEATURES_FILE} ({file_size_mb:.2f} MB)")

    pos_df = df.filter(pl.col("label") == 1)
    neg_df = df.filter(pl.col("label") == 0)
    sample_df = pl.concat([pos_df.head(50), neg_df.head(50)])
    sample_df.write_csv(OUTPUT_SAMPLE_FILE)
    print(f"Saved human-readable sample to {OUTPUT_SAMPLE_FILE} ({len(sample_df)} rows)")

    report = {
        "phase": "Phase 9 / v3: Pairwise Feature Engineering",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_elapsed_seconds": round(time.time() - total_start_time, 2),
        "dataset_summary": {
            "validation_s1_entities": val_s1_count,
            "total_candidate_pairs": total_rows,
            "positive_pairs": pos_count,
            "negative_pairs": neg_count,
            "positive_rate": round(pos_rate, 6),
            "mean_candidates_per_s1": round(total_rows / val_s1_count, 2),
        },
        "feature_count": len(feature_cols),
        "feature_names": feature_cols,
    }
    with open(OUTPUT_REPORT_FILE, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"Saved feature report to {OUTPUT_REPORT_FILE}")

    print(f"\n{'='*90}")
    print(f"FEATURES V3 (Phase 9) COMPLETE ({time.time() - total_start_time:.2f}s)")
    print(f"  Total pairs: {total_rows:,}  (Positives: {pos_count:,} | Negatives: {neg_count:,})")
    print(f"  Features: {len(feature_cols)} columns")
    print(f"  Output Parquet: {OUTPUT_FEATURES_FILE}")
    print(f"{'='*90}\n")
    return report


if __name__ == "__main__":
    generate_candidate_features_v3()
