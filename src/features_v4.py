"""
Phase 10 / V4: Pairwise Feature Engineering for Union 5 Candidate Pairs.

Computes 58 high-impact features including:
  1. Provenance Flags (14 passes + num_blocking_passes):
     C, S, E, F, H, I, J, M, P, Q, R, U, V, W
  2. Target Hub & Bipartite Reciprocity Signals:
     - target_fan_in_log: log1p(count of S1s retrieving this target cand_id) - penalizes malls/hubs
     - rank_s1_in_target: dense rank of this S1's similarity among all S1s claiming this candidate
     - is_mutual_top1: 1 if this candidate is S1's #1 match AND S1 is candidate's #1 match
  3. Within-Entity Learning-to-Rank Signals:
     - delta_addr_sim_to_top1, rank_addr_sim_in_s1, ratio_to_second_best
     - delta_name_sim_to_top1, rank_name_sim_in_s1
  4. 17 Vectorized Name Similarity Features (Levenshtein, Jaro-Winkler, fuzz, token stats)
  5. 16 Vectorized Address Similarity Features (token overlap, dice, jaccard, house number match)
"""

import os
import re
import sys
import time
import json
from pathlib import Path
from typing import Any, Dict, List, Optional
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
    duckdb_clean_name_v4,
    duckdb_clean_addr_v4,
    duckdb_sorted_token_expr,
    register_duckdb_unidecode,
)
from features import compute_token_and_ngram_stats

DATA_DIR = PROJECT_ROOT / "dataset" / "train"
CONFIG_DIR = PROJECT_ROOT / "configs"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

VAL_S1_FILE = CONFIG_DIR / "val_s1_ids.parquet"
DEFAULT_CANDIDATE_FILE = OUTPUT_DIR / "val_candidate_pairs_v5.tsv"
OUTPUT_FEATURES_FILE = OUTPUT_DIR / "val_pair_features_v4.parquet"
OUTPUT_REPORT_FILE = OUTPUT_DIR / "features_v4_report.json"
OUTPUT_SAMPLE_FILE = OUTPUT_DIR / "features_v4_sample.csv"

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

_HOUSE_NUM_RE = re.compile(r'\b0*([1-9][0-9]*)\b')


def _extract_house_number(addr: str) -> str:
    """Extract leading house/building number from address, stripped of leading zeros."""
    if not addr:
        return ""
    m = _HOUSE_NUM_RE.search(addr)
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


def compute_pairwise_features_polars(pairs_table: pl.DataFrame) -> pl.DataFrame:
    """
    Computes all 58 pairwise features on a Polars DataFrame of candidate pairs.
    Handles provenance flags, vectorized name/address similarities, target fan-in,
    within-entity ranking signals, and bipartite mutual reciprocal top-1 consistency.
    """
    n = len(pairs_table)

    # Standardize ID column names if needed
    col_map = {}
    if "source1_entity_id" in pairs_table.columns and "s1_id" not in pairs_table.columns:
        col_map["source1_entity_id"] = "s1_id"
    if "target_entity_id" in pairs_table.columns and "cand_id" not in pairs_table.columns:
        col_map["target_entity_id"] = "cand_id"
    if col_map:
        pairs_table = pairs_table.rename(col_map)

    # Pre-fill required metadata if missing
    if "s1_cand_count" not in pairs_table.columns:
        pairs_table = pairs_table.with_columns(pl.col("cand_id").count().over("s1_id").alias("s1_cand_count"))
    if "target_fan_in" not in pairs_table.columns:
        pairs_table = pairs_table.with_columns(pl.col("s1_id").count().over("cand_id").alias("target_fan_in"))
    if "cand_is_s2" not in pairs_table.columns:
        pairs_table = pairs_table.with_columns(pl.col("cand_id").str.starts_with("S2").cast(pl.Int8).alias("cand_is_s2"))
    if "label" not in pairs_table.columns:
        pairs_table = pairs_table.with_columns(pl.lit(0).cast(pl.Int8).alias("label"))

    s1_ids = pairs_table["s1_id"].to_list()
    cand_ids = pairs_table["cand_id"].to_list()
    s1_names = pairs_table["s1_name"].fill_null("").to_list()
    cand_names = pairs_table["cand_name"].fill_null("").to_list()
    s1_addrs = pairs_table["s1_addr"].fill_null("").to_list()
    cand_addrs = pairs_table["cand_addr"].fill_null("").to_list()

    # Metadata & Hub features
    cand_is_s2 = pairs_table["cand_is_s2"].to_numpy().astype(np.int8)
    labels = pairs_table["label"].to_numpy().astype(np.int8)
    s1_cand_count_log = np.log1p(pairs_table["s1_cand_count"].to_numpy().astype(np.float32))
    target_fan_in_log = np.log1p(pairs_table["target_fan_in"].to_numpy().astype(np.float32))

    # Read provenance flags if present in input candidate TSV; otherwise default 0
    def _extract_flag(col_name):
        return pairs_table[col_name].to_numpy().astype(np.int8) if col_name in pairs_table.columns else np.zeros(n, dtype=np.int8)

    blocked_by_c = _extract_flag("blocked_by_pass_c")
    blocked_by_s = _extract_flag("blocked_by_pass_s")
    blocked_by_e = _extract_flag("blocked_by_pass_e")
    blocked_by_f = _extract_flag("blocked_by_pass_f")
    blocked_by_h = _extract_flag("blocked_by_pass_h")
    blocked_by_i = _extract_flag("blocked_by_pass_i")
    blocked_by_j = _extract_flag("blocked_by_pass_j")
    blocked_by_m = _extract_flag("blocked_by_pass_m")
    blocked_by_p = _extract_flag("blocked_by_pass_p")
    blocked_by_q = _extract_flag("blocked_by_pass_q")
    blocked_by_r = _extract_flag("blocked_by_pass_r")
    blocked_by_u = _extract_flag("blocked_by_pass_u")
    blocked_by_v = _extract_flag("blocked_by_pass_v")
    blocked_by_w = _extract_flag("blocked_by_pass_w")

    num_passes = (
        blocked_by_c + blocked_by_s + blocked_by_e + blocked_by_f +
        blocked_by_h + blocked_by_i + blocked_by_j + blocked_by_m +
        blocked_by_p + blocked_by_q + blocked_by_r + blocked_by_u +
        blocked_by_v + blocked_by_w
    ).astype(np.int8)

    # ---- NAME FEATURES (17) ----
    name_exact_match = np.array([1 if (n1 == n2 and n1 != '') else 0 for n1, n2 in zip(s1_names, cand_names)], dtype=np.int8)
    name_s1_len = np.array([len(s) for s in s1_names], dtype=np.int32)
    name_cand_len = np.array([len(s) for s in cand_names], dtype=np.int32)
    name_len_diff = np.abs(name_s1_len - name_cand_len).astype(np.int32)
    name_max_len = np.maximum(name_s1_len, name_cand_len)
    name_min_len = np.minimum(name_s1_len, name_cand_len)
    name_len_ratio = np.divide(name_min_len, name_max_len, out=np.zeros(n, dtype=np.float32), where=name_max_len > 0)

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
            shared_rare[i] = min(len(common), 127)

    # ---- ADDRESS FEATURES (16) ----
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

    # House number match
    addr_house_number_match = np.full(n, -1, dtype=np.int8)
    for i in range(n):
        if both_addr_present[i] == 1:
            h1 = _extract_house_number(s1_addrs[i])
            h2 = _extract_house_number(cand_addrs[i])
            if h1 and h2:
                addr_house_number_match[i] = 1 if h1 == h2 else 0

    # Assemble Polars DataFrame to run window ranking functions
    df = pl.DataFrame({
        "source1_entity_id": s1_ids,
        "target_entity_id": cand_ids,

        # Provenance (15)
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
        "blocked_by_pass_u": blocked_by_u,
        "blocked_by_pass_v": blocked_by_v,
        "blocked_by_pass_w": blocked_by_w,
        "num_blocking_passes": num_passes,

        # Metadata & Hubs (3)
        "cand_is_s2": cand_is_s2,
        "s1_cand_count_log": s1_cand_count_log,
        "target_fan_in_log": target_fan_in_log,

        # Name features (17)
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

        # Address features (16)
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

        # Label
        "label": labels,
    })

    # High-performance Polars Vectorized Within-Entity and Bipartite Reciprocal Window Ranking
    df = df.with_columns([
        # Within-S1 address rankings
        pl.col("addr_token_set_ratio").rank(descending=True, method="dense").over("source1_entity_id").cast(pl.Float32).alias("rank_addr_sim_in_s1"),
        (pl.col("addr_token_set_ratio").max().over("source1_entity_id") - pl.col("addr_token_set_ratio")).cast(pl.Float32).alias("delta_addr_sim_to_top1"),

        # Within-S1 name rankings
        pl.col("name_token_set_ratio").rank(descending=True, method="dense").over("source1_entity_id").cast(pl.Float32).alias("rank_name_sim_in_s1"),
        (pl.col("name_token_set_ratio").max().over("source1_entity_id") - pl.col("name_token_set_ratio")).cast(pl.Float32).alias("delta_name_sim_to_top1"),

        # Reverse groupby: Within-Target S1 rankings
        pl.col("addr_token_set_ratio").rank(descending=True, method="dense").over("target_entity_id").cast(pl.Float32).alias("rank_s1_in_target"),
    ])

    # Ratio to runner-up & Mutual Top-1 Stable Pair flag
    df = df.with_columns([
        ((pl.col("rank_addr_sim_in_s1") == 1.0) & (pl.col("rank_s1_in_target") == 1.0)).cast(pl.Int8).alias("is_mutual_top1"),
        pl.when(pl.col("delta_addr_sim_to_top1") == 0.0)
          .then(1.0)
          .otherwise(pl.col("addr_token_set_ratio") / (pl.col("addr_token_set_ratio").max().over("source1_entity_id") + 1e-6))
          .cast(pl.Float32)
          .alias("ratio_to_second_best")
    ])
    return df


def generate_candidate_features_v4(
    candidate_file: Optional[Path] = None,
    s1_id_file: Optional[Path] = None,
    data_dir: Optional[Path] = None,
    output_parquet: Optional[Path] = None,
    is_test: bool = False,
    threads: int = 8,
) -> Dict[str, Any]:
    cand_path = candidate_file or DEFAULT_CANDIDATE_FILE
    s1_file = s1_id_file or VAL_S1_FILE
    out_file = output_parquet or OUTPUT_FEATURES_FILE
    effective_data_dir = data_dir or DATA_DIR

    if not cand_path.exists():
        raise FileNotFoundError(f"Candidate pairs file not found: {cand_path}")

    total_start_time = time.time()
    print("=" * 90)
    print("PHASE 10 / FEATURES V4: 58-FEATURE PAIRWISE FEATURE ENGINEERING")
    print(f"Candidates file: {cand_path}")
    print(f"S1 ID file     : {s1_file}")
    print(f"Output Parquet : {out_file}")
    print(f"Is Test Mode   : {is_test}")
    print("=" * 90)

    con = duckdb.connect()
    con.execute(f"PRAGMA threads={threads};")
    register_duckdb_unidecode(con)

    s1_tsv_name = "test_source1.tsv" if is_test else "train_source1.tsv"
    s2_tsv_name = "test_source2.tsv" if is_test else "train_source2.tsv"
    s3_tsv_name = "test_source3.tsv" if is_test else "train_source3.tsv"

    # 1. Load S1 IDs
    if is_test and s1_id_file is None:
        con.execute(f"""
            CREATE OR REPLACE TABLE active_s1_ids AS
            SELECT entity_id FROM read_csv('{(effective_data_dir / s1_tsv_name).as_posix()}', delim='\\t', header=True, all_varchar=True);
        """)
    else:
        con.execute(f"""
            CREATE OR REPLACE TABLE active_s1_ids AS
            SELECT entity_id FROM read_parquet('{s1_file.as_posix()}');
        """)
    s1_count = con.execute("SELECT COUNT(*) FROM active_s1_ids").fetchone()[0]
    print(f"Active split loaded with {s1_count:,} S1 entities.")

    # 2. Normalize S1
    print("\n[1/5] Normalizing S1 entities with V4 rules...")
    t0 = time.time()
    s1_name_clean = duckdb_clean_name_v4("s1.business_name")
    s1_addr_clean = duckdb_clean_addr_v4("s1.business_address")
    s1_name_sorted = duckdb_sorted_token_expr(s1_name_clean)
    s1_addr_sorted = duckdb_sorted_token_expr(s1_addr_clean)

    con.execute(f"""
        CREATE OR REPLACE TABLE active_s1 AS
        SELECT
            s1.entity_id, s1.country,
            {s1_name_clean} AS norm_name,
            {s1_addr_clean} AS norm_addr,
            {s1_name_sorted} AS sorted_name,
            {s1_addr_sorted} AS sorted_addr
        FROM read_csv('{(effective_data_dir / s1_tsv_name).as_posix()}', delim='\\t', header=True, all_varchar=True) s1
        INNER JOIN active_s1_ids v ON s1.entity_id = v.entity_id;
    """)
    print(f"  S1 normalized in {time.time() - t0:.2f}s.")

    # 3. Load Targets (S2 + S3)
    print("\n[2/5] Normalizing Targets (S2+S3)...")
    t0 = time.time()
    t_name_clean = duckdb_clean_name_v4("business_name")
    t_addr_clean = duckdb_clean_addr_v4("business_address")
    t_name_sorted = duckdb_sorted_token_expr(t_name_clean)
    t_addr_sorted = duckdb_sorted_token_expr(t_addr_clean)

    con.execute(f"""
        CREATE OR REPLACE TABLE targets AS
        SELECT entity_id, country,
               {t_name_clean} AS norm_name,
               {t_addr_clean} AS norm_addr,
               {t_name_sorted} AS sorted_name,
               {t_addr_sorted} AS sorted_addr
        FROM read_csv('{(effective_data_dir / s2_tsv_name).as_posix()}', delim='\\t', header=True, all_varchar=True)
        UNION ALL
        SELECT entity_id, country,
               {t_name_clean} AS norm_name,
               {t_addr_clean} AS norm_addr,
               {t_name_sorted} AS sorted_name,
               {t_addr_sorted} AS sorted_addr
        FROM read_csv('{(effective_data_dir / s3_tsv_name).as_posix()}', delim='\\t', header=True, all_varchar=True);
    """)
    print(f"  Targets normalized in {time.time() - t0:.2f}s.")

    # 4. Load Candidate Pairs & Ground Truth
    print(f"\n[3/5] Loading candidate pairs from {cand_path}...")
    t0 = time.time()
    con.execute(f"""
        CREATE OR REPLACE TABLE raw_candidates AS
        SELECT source1_entity_id AS s1_id, target_entity_id AS cand_id
        FROM read_csv('{cand_path.as_posix()}', delim='\\t', header=True, all_varchar=True);
    """)

    if not is_test and (DATA_DIR / "train_ground_truth.tsv").exists():
        con.execute(f"""
            CREATE OR REPLACE TABLE ground_truth_pairs AS
            WITH exploded AS (
                SELECT
                    gt.source1_entity_id AS s1_id,
                    TRIM(unnest(string_split(gt.matched_entity_ids, ','))) AS cand_id
                FROM read_csv('{DATA_DIR / "train_ground_truth.tsv"}', delim='\\t', header=True, all_varchar=True) gt
                INNER JOIN active_s1_ids v ON gt.source1_entity_id = v.entity_id
                WHERE gt.matched_entity_ids IS NOT NULL AND TRIM(gt.matched_entity_ids) != ''
            )
            SELECT s1_id, cand_id FROM exploded;
        """)
    else:
        con.execute("""
            CREATE OR REPLACE TABLE ground_truth_pairs (s1_id VARCHAR, cand_id VARCHAR);
        """)

    n_pairs = con.execute("SELECT COUNT(*) FROM raw_candidates").fetchone()[0]
    print(f"  Loaded {n_pairs:,} candidate pairs in {time.time() - t0:.2f}s.")

    # 5. Extract provenance and pair texts into Polars
    print("\n[4/5] Extracting candidate pairs and provenance into memory...")
    t0 = time.time()

    con.execute(r"""
        CREATE OR REPLACE TABLE pass_c_prov AS
        SELECT c.s1_id, c.cand_id FROM raw_candidates c
        INNER JOIN active_s1 s ON c.s1_id = s.entity_id
        INNER JOIN targets t ON c.cand_id = t.entity_id
        WHERE s.country = t.country AND s.norm_name = t.norm_name AND s.norm_name != '';

        CREATE OR REPLACE TABLE pass_s_prov AS
        SELECT c.s1_id, c.cand_id FROM raw_candidates c
        INNER JOIN active_s1 s ON c.s1_id = s.entity_id
        INNER JOIN targets t ON c.cand_id = t.entity_id
        WHERE s.country = t.country AND s.sorted_addr = t.sorted_addr AND s.sorted_addr != '';

        CREATE OR REPLACE TABLE pass_e_prov AS
        SELECT c.s1_id, c.cand_id FROM raw_candidates c
        INNER JOIN active_s1 s ON c.s1_id = s.entity_id
        INNER JOIN targets t ON c.cand_id = t.entity_id
        WHERE s.country = t.country AND s.sorted_name = t.sorted_name AND s.sorted_name != '';

        CREATE OR REPLACE TABLE pass_w_prov AS
        SELECT c.s1_id, c.cand_id FROM raw_candidates c
        INNER JOIN active_s1 s ON c.s1_id = s.entity_id
        INNER JOIN targets t ON c.cand_id = t.entity_id
        WHERE s.country = t.country
          AND REPLACE(s.norm_name, ' ', '') = REPLACE(t.norm_name, ' ', '')
          AND LENGTH(REPLACE(s.norm_name, ' ', '')) >= 6;
    """)

    con.execute("""
        CREATE OR REPLACE TABLE s1_cand_count_tbl AS
        SELECT s1_id, COUNT(*) AS cand_count FROM raw_candidates GROUP BY s1_id;

        CREATE OR REPLACE TABLE target_fan_in_tbl AS
        SELECT cand_id, COUNT(*) AS target_fan_in FROM raw_candidates GROUP BY cand_id;
    """)

    pairs_table = con.execute("""
        SELECT
            c.s1_id,
            c.cand_id,
            s1.country AS s1_country,
            COALESCE(s1.norm_name, '') AS s1_name,
            COALESCE(s1.norm_addr, '') AS s1_addr,
            COALESCE(t.norm_name, '') AS cand_name,
            COALESCE(t.norm_addr, '') AS cand_addr,
            COALESCE(t.country, '') AS cand_country,
            CASE WHEN SPLIT_PART(c.cand_id, '-', 1) = 'S2' THEN 1 ELSE 0 END AS cand_is_s2,
            CASE WHEN gt.cand_id IS NOT NULL THEN 1 ELSE 0 END AS label,
            COALESCE(cc.cand_count, 1) AS s1_cand_count,
            COALESCE(tfi.target_fan_in, 1) AS target_fan_in,
            CASE WHEN pc.s1_id IS NOT NULL THEN 1 ELSE 0 END AS blocked_by_pass_c,
            CASE WHEN ps.s1_id IS NOT NULL THEN 1 ELSE 0 END AS blocked_by_pass_s,
            CASE WHEN pe.s1_id IS NOT NULL THEN 1 ELSE 0 END AS blocked_by_pass_e,
            CASE WHEN pw.s1_id IS NOT NULL THEN 1 ELSE 0 END AS blocked_by_pass_w
        FROM raw_candidates c
        INNER JOIN active_s1 s1 ON c.s1_id = s1.entity_id
        INNER JOIN targets t ON c.cand_id = t.entity_id
        LEFT JOIN pass_c_prov pc ON c.s1_id = pc.s1_id AND c.cand_id = pc.cand_id
        LEFT JOIN pass_s_prov ps ON c.s1_id = ps.s1_id AND c.cand_id = ps.cand_id
        LEFT JOIN pass_e_prov pe ON c.s1_id = pe.s1_id AND c.cand_id = pe.cand_id
        LEFT JOIN pass_w_prov pw ON c.s1_id = pw.s1_id AND c.cand_id = pw.cand_id
        LEFT JOIN ground_truth_pairs gt ON c.s1_id = gt.s1_id AND c.cand_id = gt.cand_id
        LEFT JOIN s1_cand_count_tbl cc ON c.s1_id = cc.s1_id
        LEFT JOIN target_fan_in_tbl tfi ON c.cand_id = tfi.cand_id
        ORDER BY c.s1_id, c.cand_id;
    """).pl()

    n = len(pairs_table)
    print(f"  Extracted {n:,} candidate pairs in {time.time() - t0:.2f}s.")

    # 6. Vectorized Feature Computation
    print("\n[5/5] Computing 58 vectorized pairwise features...")
    t0 = time.time()
    df = compute_pairwise_features_polars(pairs_table)
    print(f"Features computed in {time.time() - t0:.2f}s.")

    # Quality & Data Cleanliness Checks
    print("\nRunning comprehensive Quality & Data Cleanliness checks...")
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

    # Save Parquet
    print(f"\nSaving feature matrix to {out_file}...")
    df.write_parquet(out_file, compression="zstd")
    file_size_mb = os.path.getsize(out_file) / (1024 * 1024)
    print(f"  Saved {out_file} ({file_size_mb:.2f} MB)")

    if not is_test:
        pos_df = df.filter(pl.col("label") == 1)
        neg_df = df.filter(pl.col("label") == 0)
        sample_df = pl.concat([pos_df.head(50), neg_df.head(50)])
        sample_df.write_csv(OUTPUT_SAMPLE_FILE)

    report = {
        "phase": "Phase 10 / V4: Pairwise Feature Engineering",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_elapsed_seconds": round(time.time() - total_start_time, 2),
        "dataset_summary": {
            "s1_entities": s1_count,
            "total_candidate_pairs": total_rows,
            "positive_pairs": pos_count,
            "negative_pairs": neg_count,
            "positive_rate": round(pos_rate, 6),
            "mean_candidates_per_s1": round(total_rows / s1_count, 2) if s1_count > 0 else 0.0,
        },
        "feature_count": len(feature_cols),
        "feature_names": feature_cols,
    }
    with open(OUTPUT_REPORT_FILE, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"Saved feature report to {OUTPUT_REPORT_FILE}")

    print(f"\n{'='*90}")
    print(f"FEATURES V4 COMPLETE ({time.time() - total_start_time:.2f}s)")
    print(f"  Total pairs: {total_rows:,} (Positives: {pos_count:,} | Negatives: {neg_count:,})")
    print(f"  Features: {len(feature_cols)} columns")
    print(f"  Output Parquet: {out_file}")
    print(f"{'='*90}\n")
    return report


if __name__ == "__main__":
    generate_candidate_features_v4()
