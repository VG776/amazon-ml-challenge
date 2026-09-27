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
import argparse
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
    blocked_by_x = _extract_flag("blocked_by_pass_x")
    blocked_by_y = _extract_flag("blocked_by_pass_y")

    num_passes = (
        blocked_by_c + blocked_by_s + blocked_by_e + blocked_by_f +
        blocked_by_h + blocked_by_i + blocked_by_j + blocked_by_m +
        blocked_by_p + blocked_by_q + blocked_by_r + blocked_by_u +
        blocked_by_v + blocked_by_w + blocked_by_x + blocked_by_y
    ).astype(np.int8)

    def _extract_float(col_name):
        return pairs_table[col_name].to_numpy().astype(np.float32) if col_name in pairs_table.columns else np.zeros(n, dtype=np.float32)

    tfidf_name_cosine = _extract_float("tfidf_name_cosine")
    tfidf_addr_cosine = _extract_float("tfidf_addr_cosine")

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

        # Provenance (17)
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
        "blocked_by_pass_x": blocked_by_x,
        "blocked_by_pass_y": blocked_by_y,
        "num_blocking_passes": num_passes,

        # Metadata & Hubs (3)
        "cand_is_s2": cand_is_s2,
        "s1_cand_count_log": s1_cand_count_log,
        "target_fan_in_log": target_fan_in_log,

        # TF-IDF Cosine (2)
        "tfidf_name_cosine": tfidf_name_cosine,
        "tfidf_addr_cosine": tfidf_addr_cosine,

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

        # TF-IDF Rank & Gap features (4)
        pl.when(pl.col("tfidf_name_cosine") > 0.0)
          .then(pl.col("tfidf_name_cosine").rank(descending=True, method="dense").over("source1_entity_id"))
          .otherwise(999.0)
          .cast(pl.Float32)
          .alias("tfidf_name_rank"),
        (pl.col("tfidf_name_cosine").max().over("source1_entity_id") - pl.col("tfidf_name_cosine"))
          .cast(pl.Float32)
          .alias("tfidf_name_gap"),

        pl.when(pl.col("tfidf_addr_cosine") > 0.0)
          .then(pl.col("tfidf_addr_cosine").rank(descending=True, method="dense").over("source1_entity_id"))
          .otherwise(999.0)
          .cast(pl.Float32)
          .alias("tfidf_addr_rank"),
        (pl.col("tfidf_addr_cosine").max().over("source1_entity_id") - pl.col("tfidf_addr_cosine"))
          .cast(pl.Float32)
          .alias("tfidf_addr_gap"),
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
    import psutil
    total_ram_gb = psutil.virtual_memory().total / (1024 ** 3)
    duckdb_ram_limit = min(int(total_ram_gb * 0.70), 80)
    con.execute(f"PRAGMA max_memory='{duckdb_ram_limit}GB';")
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
    sample_df = pl.read_csv(cand_path, separator="\t", n_rows=1)
    cand_cols = sample_df.columns
    s1_col = "source1_entity_id" if "source1_entity_id" in cand_cols else "s1_id"
    cand_col = "target_entity_id" if "target_entity_id" in cand_cols else ("cand_id" if "cand_id" in cand_cols else "candidate_id")

    extra_cols = [c for c in cand_cols if c not in (s1_col, cand_col)]
    extra_select = (", " + ", ".join([f'"{c}"' for c in extra_cols])) if extra_cols else ""

    con.execute(f"""
        CREATE OR REPLACE TABLE raw_candidates AS
        SELECT "{s1_col}" AS s1_id, "{cand_col}" AS cand_id {extra_select}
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

    # Check if raw_candidates already has all provenance columns from blocking_v4
    raw_cols = set(con.execute("SELECT * FROM raw_candidates LIMIT 0").df().columns)
    has_full_prov = all(
        f"blocked_by_pass_{p}" in raw_cols
        for p in ["c", "s", "e", "f", "h", "i", "j", "m", "p", "q", "r", "u", "v", "w"]
    )

    if not has_full_prov:
        print("  Computing full 14-pass SQL provenance on candidate pairs...")
        con.execute(f"""
            -- Pass C: Exact name in country
            CREATE OR REPLACE TABLE pass_c_prov AS
            SELECT c.s1_id, c.cand_id FROM raw_candidates c
            INNER JOIN active_s1 s ON c.s1_id = s.entity_id
            INNER JOIN targets t ON c.cand_id = t.entity_id
            WHERE s.country = t.country AND s.norm_name = t.norm_name AND s.norm_name != '';

            -- Pass S: Sorted address in country (DF <= 25)
            CREATE OR REPLACE TABLE target_sorted_addr_df AS
            SELECT country, sorted_addr, COUNT(*) AS df
            FROM targets WHERE sorted_addr != '' GROUP BY country, sorted_addr;

            CREATE OR REPLACE TABLE pass_s_prov AS
            SELECT c.s1_id, c.cand_id FROM raw_candidates c
            INNER JOIN active_s1 s ON c.s1_id = s.entity_id
            INNER JOIN targets t ON c.cand_id = t.entity_id
            INNER JOIN target_sorted_addr_df d ON d.country = s.country AND d.sorted_addr = s.sorted_addr
            WHERE s.country = t.country AND s.sorted_addr = t.sorted_addr AND s.sorted_addr != '' AND d.df <= 25;

            -- Pass E: Sorted name in country
            CREATE OR REPLACE TABLE pass_e_prov AS
            SELECT c.s1_id, c.cand_id FROM raw_candidates c
            INNER JOIN active_s1 s ON c.s1_id = s.entity_id
            INNER JOIN targets t ON c.cand_id = t.entity_id
            WHERE s.country = t.country AND s.sorted_name = t.sorted_name AND s.sorted_name != '';

            -- Pass F: Rare name token (DF <= 100)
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
                FROM active_s1 s,
                LATERAL (SELECT unnest(string_split(s.norm_name, ' ')) AS token) t
                INNER JOIN token_df df ON s.country = df.country AND t.token = df.token
                WHERE LENGTH(t.token) >= 3 AND t.token NOT IN {NAME_STOPWORDS_SQL} AND df.df > 0 AND df.df <= 100
            ) WHERE rnk <= 1;

            CREATE OR REPLACE TABLE pass_f_prov AS
            SELECT c.s1_id, c.cand_id FROM raw_candidates c
            INNER JOIN s1_rare_token s ON c.s1_id = s.s1_id
            INNER JOIN target_tokens t ON c.cand_id = t.entity_id AND s.country = t.country AND s.token = t.token
            WHERE s.rnk = 1;

            -- Pass H: Rare address token (DF <= 30)
            CREATE OR REPLACE TABLE addr_target_tokens AS
            SELECT entity_id, country, token
            FROM (SELECT entity_id, country, unnest(string_split(norm_addr, ' ')) AS token FROM targets WHERE norm_addr != '')
            WHERE LENGTH(token) >= 4 AND token NOT IN {ADDR_STOPWORDS_SQL} AND NOT regexp_matches(token, '^\\d+$');

            CREATE OR REPLACE TABLE addr_token_df AS
            SELECT country, token, COUNT(*) AS df FROM addr_target_tokens GROUP BY country, token;

            CREATE OR REPLACE TABLE s1_rare_addr_token AS
            SELECT s1_id, country, token, df, rnk FROM (
                SELECT s.entity_id AS s1_id, s.country, t.token, df.df,
                       ROW_NUMBER() OVER (PARTITION BY s.entity_id ORDER BY df.df ASC, LENGTH(t.token) DESC) AS rnk
                FROM active_s1 s,
                LATERAL (SELECT unnest(string_split(s.norm_addr, ' ')) AS token) t
                INNER JOIN addr_token_df df ON s.country = df.country AND t.token = df.token
                WHERE LENGTH(t.token) >= 4 AND t.token NOT IN {ADDR_STOPWORDS_SQL}
                  AND NOT regexp_matches(t.token, '^\\d+$')
                  AND df.df > 0 AND df.df <= 30
            ) WHERE rnk <= 1;

            CREATE OR REPLACE TABLE pass_h_prov AS
            SELECT c.s1_id, c.cand_id FROM raw_candidates c
            INNER JOIN s1_rare_addr_token s ON c.s1_id = s.s1_id
            INNER JOIN addr_target_tokens t ON c.cand_id = t.entity_id AND s.country = t.country AND s.token = t.token
            WHERE s.rnk = 1;

            -- Pass I: Numeric anchor (5-6 digit ZIP/PIN, DF <= 200)
            CREATE OR REPLACE TABLE target_numeric_anchors AS
            SELECT entity_id, country, anchor FROM (
                SELECT entity_id, country,
                       UNNEST(regexp_extract_all(COALESCE(norm_addr, ''), '\\b(\\d{{5,6}})\\b', 1)) AS anchor
                FROM targets WHERE norm_addr != ''
            ) WHERE NOT (LENGTH(anchor) = 4 AND CAST(anchor AS INTEGER) BETWEEN 1900 AND 2026);

            CREATE OR REPLACE TABLE s1_numeric_anchors AS
            SELECT entity_id AS s1_id, country, anchor FROM (
                SELECT entity_id, country,
                       UNNEST(regexp_extract_all(COALESCE(norm_addr, ''), '\\b(\\d{{5,6}})\\b', 1)) AS anchor
                FROM active_s1 WHERE norm_addr != ''
            ) WHERE NOT (LENGTH(anchor) = 4 AND CAST(anchor AS INTEGER) BETWEEN 1900 AND 2026);

            CREATE OR REPLACE TABLE anchor_df AS
            SELECT country, anchor, COUNT(DISTINCT entity_id) AS df
            FROM target_numeric_anchors GROUP BY country, anchor;

            CREATE OR REPLACE TABLE pass_i_prov AS
            SELECT c.s1_id, c.cand_id FROM raw_candidates c
            INNER JOIN s1_numeric_anchors s ON c.s1_id = s.s1_id
            INNER JOIN target_numeric_anchors t ON c.cand_id = t.entity_id AND s.country = t.country AND s.anchor = t.anchor
            INNER JOIN anchor_df adf ON adf.country = s.country AND adf.anchor = s.anchor
            WHERE adf.df <= 200;

            -- Pass J & Pass W: Core sorted name & Space-stripped brand
            CREATE OR REPLACE TABLE active_s1_stripped AS
            SELECT entity_id, country,
                TRIM(REGEXP_REPLACE(REGEXP_REPLACE(REGEXP_REPLACE(REGEXP_REPLACE(REGEXP_REPLACE(
                    norm_name,
                    '\\bpvt\\b|\\bprivate\\b|\\bpub\\b|\\bpublic\\b', '', 'g'),
                    '\\bltd\\b|\\blimited\\b|\\bcorp\\b|\\bcorporation\\b|\\binc\\b|\\bincorporated\\b', '', 'g'),
                    '\\bllc\\b|\\bpllc\\b|\\bllp\\b|\\blp\\b|\\bpc\\b|\\bco\\b|\\bcompany\\b', '', 'g'),
                    '\\bsarl\\b|\\bsas\\b|\\bsci\\b|\\beurl\\b|\\bselarl\\b|\\bsa\\b|\\bgie\\b', '', 'g'),
                    '\\s+', ' ', 'g')) AS stripped_name
            FROM active_s1 WHERE LENGTH(norm_name) >= 4;

            CREATE OR REPLACE TABLE active_s1_core AS
            SELECT entity_id, country,
                array_to_string(list_sort(string_split(stripped_name, ' ')), ' ') AS core_sorted_name,
                REPLACE(stripped_name, ' ', '') AS core_nospace
            FROM active_s1_stripped WHERE LENGTH(stripped_name) >= 5;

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
                array_to_string(list_sort(string_split(stripped_name, ' ')), ' ') AS core_sorted_name,
                REPLACE(stripped_name, ' ', '') AS core_nospace
            FROM targets_stripped WHERE LENGTH(stripped_name) >= 5;

            CREATE OR REPLACE TABLE target_core_df AS
            SELECT country, core_sorted_name, COUNT(*) AS df
            FROM targets_core WHERE core_sorted_name != '' GROUP BY country, core_sorted_name;

            CREATE OR REPLACE TABLE pass_j_prov AS
            SELECT c.s1_id, c.cand_id FROM raw_candidates c
            INNER JOIN active_s1_core s ON c.s1_id = s.entity_id
            INNER JOIN targets_core t ON c.cand_id = t.entity_id AND s.country = t.country AND s.core_sorted_name = t.core_sorted_name
            INNER JOIN target_core_df d ON s.country = d.country AND s.core_sorted_name = d.core_sorted_name
            WHERE d.df <= 100;

            CREATE OR REPLACE TABLE target_nospace_df AS
            SELECT country, core_nospace, COUNT(*) AS df
            FROM targets_core WHERE LENGTH(core_nospace) >= 6 GROUP BY country, core_nospace;

            CREATE OR REPLACE TABLE pass_w_prov AS
            SELECT c.s1_id, c.cand_id FROM raw_candidates c
            INNER JOIN active_s1_core s ON c.s1_id = s.entity_id
            INNER JOIN targets_core t ON c.cand_id = t.entity_id AND s.country = t.country AND s.core_nospace = t.core_nospace
            INNER JOIN target_nospace_df d ON s.country = d.country AND s.core_nospace = d.core_nospace
            WHERE LENGTH(s.core_nospace) >= 6 AND d.df <= 50;

            -- Pass M: Composite rare name token pair (DF <= 25)
            CREATE OR REPLACE TABLE s1_token_pair AS
            WITH ranked AS (
                SELECT s.entity_id AS s1_id, s.country, t.token, df.df,
                       ROW_NUMBER() OVER (PARTITION BY s.entity_id ORDER BY df.df ASC, LENGTH(t.token) DESC) AS rnk
                FROM active_s1 s,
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

            CREATE OR REPLACE TABLE pass_m_prov AS
            SELECT c.s1_id, c.cand_id FROM raw_candidates c
            INNER JOIN s1_token_pair s ON c.s1_id = s.s1_id
            INNER JOIN target_token_pair t ON c.cand_id = t.entity_id AND s.country = t.country AND s.composite_key = t.composite_key
            INNER JOIN composite_key_df d ON d.country = s.country AND d.composite_key = s.composite_key
            WHERE d.df <= 25;

            -- Pass P: Postal prefix (3 digits) + rarest address token (DF <= 25)
            CREATE OR REPLACE TABLE s1_postal_prefix AS
            SELECT DISTINCT s1_id, country, LEFT(anchor, 3) AS postal_prefix FROM s1_numeric_anchors;

            CREATE OR REPLACE TABLE target_postal_prefix AS
            SELECT DISTINCT entity_id, country, LEFT(anchor, 3) AS postal_prefix FROM target_numeric_anchors;

            CREATE OR REPLACE TABLE s1_rare_addr_for_p AS
            SELECT s1_id, country, token FROM (
                SELECT s.entity_id AS s1_id, s.country, t.token, df.df,
                       ROW_NUMBER() OVER (PARTITION BY s.entity_id ORDER BY df.df ASC, LENGTH(t.token) DESC) AS rnk
                FROM active_s1 s,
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

            CREATE OR REPLACE TABLE pass_p_prov AS
            SELECT c.s1_id, c.cand_id FROM raw_candidates c
            INNER JOIN s1_postal_prefix s1p ON c.s1_id = s1p.s1_id
            INNER JOIN s1_rare_addr_for_p s1r ON c.s1_id = s1r.s1_id AND s1p.country = s1r.country
            INNER JOIN target_postal_prefix tp ON c.cand_id = tp.entity_id AND s1p.country = tp.country AND s1p.postal_prefix = tp.postal_prefix
            INNER JOIN target_rare_addr_for_p tr ON c.cand_id = tr.entity_id AND tp.country = tr.country AND s1r.token = tr.token;

            -- Pass Q: House number + rarest address token (DF <= 35)
            CREATE OR REPLACE TABLE s1_house_tokens AS
            SELECT entity_id AS s1_id, country,
                   CAST(regexp_extract(num_str, '^[0]*([1-9][0-9]*)$', 1) AS VARCHAR) AS hnum,
                   token
            FROM (
                SELECT entity_id, country,
                       unnest(regexp_extract_all(norm_addr, '\\b(\\d{{1,5}})\\b', 1)) AS num_str,
                       unnest(string_split(norm_addr, ' ')) AS token
                FROM active_s1 WHERE norm_addr != ''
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

            CREATE OR REPLACE TABLE pass_q_prov AS
            SELECT c.s1_id, c.cand_id FROM raw_candidates c
            INNER JOIN s1_house_tokens s ON c.s1_id = s.s1_id
            INNER JOIN target_house_tokens t ON c.cand_id = t.entity_id AND s.country = t.country AND s.hnum = t.hnum AND s.token = t.token
            INNER JOIN target_ht_df d ON s.country = d.country AND s.hnum = d.hnum AND s.token = d.token
            WHERE d.df <= 35;

            -- Pass R: 3-digit postal prefix + first 3 chars of core sorted name (DF <= 50)
            CREATE OR REPLACE TABLE s1_postal3 AS
            SELECT DISTINCT s1_id, country, LEFT(anchor, 3) AS postal3
            FROM s1_numeric_anchors WHERE LENGTH(anchor) >= 3;

            CREATE OR REPLACE TABLE target_postal3 AS
            SELECT DISTINCT entity_id, country, LEFT(anchor, 3) AS postal3
            FROM target_numeric_anchors WHERE LENGTH(anchor) >= 3;

            CREATE OR REPLACE TABLE s1_core3 AS
            SELECT entity_id AS s1_id, country, LEFT(core_sorted_name, 3) AS name3
            FROM active_s1_core WHERE LENGTH(core_sorted_name) >= 3;

            CREATE OR REPLACE TABLE target_core3 AS
            SELECT entity_id, country, LEFT(core_sorted_name, 3) AS name3
            FROM targets_core WHERE LENGTH(core_sorted_name) >= 3;

            CREATE OR REPLACE TABLE pass_r_key_df AS
            SELECT tp.country, tp.postal3, tc.name3, COUNT(DISTINCT tp.entity_id) AS df
            FROM target_postal3 tp
            INNER JOIN target_core3 tc ON tp.entity_id = tc.entity_id AND tp.country = tc.country
            GROUP BY tp.country, tp.postal3, tc.name3;

            CREATE OR REPLACE TABLE pass_r_prov AS
            SELECT c.s1_id, c.cand_id FROM raw_candidates c
            INNER JOIN s1_postal3 sp ON c.s1_id = sp.s1_id
            INNER JOIN s1_core3 sc ON c.s1_id = sc.s1_id AND sp.country = sc.country
            INNER JOIN target_postal3 tp ON c.cand_id = tp.entity_id AND sp.country = tp.country AND sp.postal3 = tp.postal3
            INNER JOIN target_core3 tc ON c.cand_id = tc.entity_id AND tp.country = tc.country AND sc.name3 = tc.name3
            INNER JOIN pass_r_key_df rdf ON rdf.country = sp.country AND rdf.postal3 = sp.postal3 AND rdf.name3 = sc.name3
            WHERE rdf.df <= 50;

            -- Pass U: Internal unit anchors + 4-char street prefix (DF <= 200)
            CREATE OR REPLACE TABLE s1_units AS
            SELECT entity_id AS s1_id, country,
                   regexp_extract(norm_addr, '\\b(unit|ste|apt|flat|shop|lot)\\s+([a-z0-9]+)\\b', 2) AS unit_id,
                   LEFT(norm_addr, 4) AS street4
            FROM active_s1
            WHERE regexp_extract(norm_addr, '\\b(unit|ste|apt|flat|shop|lot)\\s+([a-z0-9]+)\\b', 2) != '';

            CREATE OR REPLACE TABLE target_units AS
            SELECT entity_id, country,
                   regexp_extract(norm_addr, '\\b(unit|ste|apt|flat|shop|lot)\\s+([a-z0-9]+)\\b', 2) AS unit_id,
                   LEFT(norm_addr, 4) AS street4
            FROM targets
            WHERE regexp_extract(norm_addr, '\\b(unit|ste|apt|flat|shop|lot)\\s+([a-z0-9]+)\\b', 2) != '';

            CREATE OR REPLACE TABLE unit_df AS
            SELECT country, unit_id, street4, COUNT(DISTINCT entity_id) AS df
            FROM target_units GROUP BY country, unit_id, street4;

            CREATE OR REPLACE TABLE pass_u_prov AS
            SELECT c.s1_id, c.cand_id FROM raw_candidates c
            INNER JOIN s1_units s ON c.s1_id = s.s1_id
            INNER JOIN target_units t ON c.cand_id = t.entity_id AND s.country = t.country AND s.unit_id = t.unit_id AND s.street4 = t.street4
            INNER JOIN unit_df udf ON udf.country = s.country AND udf.unit_id = s.unit_id AND udf.street4 = s.street4
            WHERE udf.df <= 200;

            -- Pass V: Flexible Composite rare address tokens (ranks 1..5, composite DF <= 25)
            CREATE OR REPLACE TABLE s1_addr_token_pair AS
            WITH ranked AS (
                SELECT s.entity_id AS s1_id, s.country, t.token, df.df,
                       ROW_NUMBER() OVER (PARTITION BY s.entity_id ORDER BY df.df ASC, LENGTH(t.token) DESC) AS rnk
                FROM active_s1 s,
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

            CREATE OR REPLACE TABLE pass_v_prov AS
            SELECT c.s1_id, c.cand_id FROM raw_candidates c
            INNER JOIN s1_addr_token_pair s ON c.s1_id = s.s1_id
            INNER JOIN target_addr_token_pair t ON c.cand_id = t.entity_id AND s.country = t.country AND s.addr_pair_key = t.addr_pair_key
            INNER JOIN target_addr_pair_df d ON d.country = s.country AND d.addr_pair_key = s.addr_pair_key
            WHERE d.df <= 25;
        """)

    con.execute("""
        CREATE OR REPLACE TABLE s1_cand_count_tbl AS
        SELECT s1_id, COUNT(*) AS cand_count FROM raw_candidates GROUP BY s1_id;

        CREATE OR REPLACE TABLE target_fan_in_tbl AS
        SELECT cand_id, COUNT(*) AS target_fan_in FROM raw_candidates GROUP BY cand_id;
    """)

    has_tfidf = "tfidf_name_cosine" in raw_cols and "tfidf_addr_cosine" in raw_cols
    tfidf_select_full = (
        "COALESCE(TRY_CAST(c.tfidf_name_cosine AS FLOAT), 0.0) AS tfidf_name_cosine,\n"
        "                COALESCE(TRY_CAST(c.tfidf_addr_cosine AS FLOAT), 0.0) AS tfidf_addr_cosine"
    ) if has_tfidf else (
        "0.0 AS tfidf_name_cosine,\n"
        "                0.0 AS tfidf_addr_cosine"
    )

    if has_full_prov:
        pairs_table = con.execute(f"""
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
                COALESCE(TRY_CAST(c.blocked_by_pass_c AS INTEGER), 0) AS blocked_by_pass_c,
                COALESCE(TRY_CAST(c.blocked_by_pass_s AS INTEGER), 0) AS blocked_by_pass_s,
                COALESCE(TRY_CAST(c.blocked_by_pass_e AS INTEGER), 0) AS blocked_by_pass_e,
                COALESCE(TRY_CAST(c.blocked_by_pass_f AS INTEGER), 0) AS blocked_by_pass_f,
                COALESCE(TRY_CAST(c.blocked_by_pass_h AS INTEGER), 0) AS blocked_by_pass_h,
                COALESCE(TRY_CAST(c.blocked_by_pass_i AS INTEGER), 0) AS blocked_by_pass_i,
                COALESCE(TRY_CAST(c.blocked_by_pass_j AS INTEGER), 0) AS blocked_by_pass_j,
                COALESCE(TRY_CAST(c.blocked_by_pass_m AS INTEGER), 0) AS blocked_by_pass_m,
                COALESCE(TRY_CAST(c.blocked_by_pass_p AS INTEGER), 0) AS blocked_by_pass_p,
                COALESCE(TRY_CAST(c.blocked_by_pass_q AS INTEGER), 0) AS blocked_by_pass_q,
                COALESCE(TRY_CAST(c.blocked_by_pass_r AS INTEGER), 0) AS blocked_by_pass_r,
                COALESCE(TRY_CAST(c.blocked_by_pass_u AS INTEGER), 0) AS blocked_by_pass_u,
                COALESCE(TRY_CAST(c.blocked_by_pass_v AS INTEGER), 0) AS blocked_by_pass_v,
                COALESCE(TRY_CAST(c.blocked_by_pass_w AS INTEGER), 0) AS blocked_by_pass_w,
                COALESCE(TRY_CAST(c.blocked_by_pass_x AS INTEGER), 0) AS blocked_by_pass_x,
                COALESCE(TRY_CAST(c.blocked_by_pass_y AS INTEGER), 0) AS blocked_by_pass_y,
                {tfidf_select_full}
            FROM raw_candidates c
            INNER JOIN active_s1 s1 ON c.s1_id = s1.entity_id
            INNER JOIN targets t ON c.cand_id = t.entity_id
            LEFT JOIN ground_truth_pairs gt ON c.s1_id = gt.s1_id AND c.cand_id = gt.cand_id
            LEFT JOIN s1_cand_count_tbl cc ON c.s1_id = cc.s1_id
            LEFT JOIN target_fan_in_tbl tfi ON c.cand_id = tfi.cand_id
            ORDER BY c.s1_id, c.cand_id;
        """).pl()
    else:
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
                CASE WHEN pf.s1_id IS NOT NULL THEN 1 ELSE 0 END AS blocked_by_pass_f,
                CASE WHEN ph.s1_id IS NOT NULL THEN 1 ELSE 0 END AS blocked_by_pass_h,
                CASE WHEN pi.s1_id IS NOT NULL THEN 1 ELSE 0 END AS blocked_by_pass_i,
                CASE WHEN pj.s1_id IS NOT NULL THEN 1 ELSE 0 END AS blocked_by_pass_j,
                CASE WHEN pm.s1_id IS NOT NULL THEN 1 ELSE 0 END AS blocked_by_pass_m,
                CASE WHEN pp.s1_id IS NOT NULL THEN 1 ELSE 0 END AS blocked_by_pass_p,
                CASE WHEN pq.s1_id IS NOT NULL THEN 1 ELSE 0 END AS blocked_by_pass_q,
                CASE WHEN pr.s1_id IS NOT NULL THEN 1 ELSE 0 END AS blocked_by_pass_r,
                CASE WHEN pu.s1_id IS NOT NULL THEN 1 ELSE 0 END AS blocked_by_pass_u,
                CASE WHEN pv.s1_id IS NOT NULL THEN 1 ELSE 0 END AS blocked_by_pass_v,
                CASE WHEN pw.s1_id IS NOT NULL THEN 1 ELSE 0 END AS blocked_by_pass_w,
                0 AS blocked_by_pass_x,
                0 AS blocked_by_pass_y,
                0.0 AS tfidf_name_cosine,
                0.0 AS tfidf_addr_cosine
            FROM raw_candidates c
            INNER JOIN active_s1 s1 ON c.s1_id = s1.entity_id
            INNER JOIN targets t ON c.cand_id = t.entity_id
            LEFT JOIN pass_c_prov pc ON c.s1_id = pc.s1_id AND c.cand_id = pc.cand_id
            LEFT JOIN pass_s_prov ps ON c.s1_id = ps.s1_id AND c.cand_id = ps.cand_id
            LEFT JOIN pass_e_prov pe ON c.s1_id = pe.s1_id AND c.cand_id = pe.cand_id
            LEFT JOIN pass_f_prov pf ON c.s1_id = pf.s1_id AND c.cand_id = pf.cand_id
            LEFT JOIN pass_h_prov ph ON c.s1_id = ph.s1_id AND c.cand_id = ph.cand_id
            LEFT JOIN pass_i_prov pi ON c.s1_id = pi.s1_id AND c.cand_id = pi.cand_id
            LEFT JOIN pass_j_prov pj ON c.s1_id = pj.s1_id AND c.cand_id = pj.cand_id
            LEFT JOIN pass_m_prov pm ON c.s1_id = pm.s1_id AND c.cand_id = pm.cand_id
            LEFT JOIN pass_p_prov pp ON c.s1_id = pp.s1_id AND c.cand_id = pp.cand_id
            LEFT JOIN pass_q_prov pq ON c.s1_id = pq.s1_id AND c.cand_id = pq.cand_id
            LEFT JOIN pass_r_prov pr ON c.s1_id = pr.s1_id AND c.cand_id = pr.cand_id
            LEFT JOIN pass_u_prov pu ON c.s1_id = pu.s1_id AND c.cand_id = pu.cand_id
            LEFT JOIN pass_v_prov pv ON c.s1_id = pv.s1_id AND c.cand_id = pv.cand_id
            LEFT JOIN pass_w_prov pw ON c.s1_id = pw.s1_id AND c.cand_id = pw.cand_id
            LEFT JOIN ground_truth_pairs gt ON c.s1_id = gt.s1_id AND c.cand_id = gt.cand_id
            LEFT JOIN s1_cand_count_tbl cc ON c.s1_id = cc.s1_id
            LEFT JOIN target_fan_in_tbl tfi ON c.cand_id = tfi.cand_id
            ORDER BY c.s1_id, c.cand_id;
        """).pl()

    n = len(pairs_table)
    print(f"  Extracted {n:,} candidate pairs in {time.time() - t0:.2f}s.")

    # 6. Vectorized Feature Computation
    print("\n[5/5] Computing 66 vectorized pairwise features...")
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
    parser = argparse.ArgumentParser(description="Generate candidate pairwise features")
    parser.add_argument("--candidates", type=Path, default=None, help="Candidate pairs TSV path")
    parser.add_argument("--s1-ids", type=Path, default=None, help="S1 IDs parquet path")
    parser.add_argument("--data-dir", type=Path, default=None, help="Dataset directory")
    parser.add_argument("--output", type=Path, default=None, help="Output parquet path")
    parser.add_argument("--threads", type=int, default=8, help="Number of threads")
    parser.add_argument("--is-test", action="store_true", help="Test mode")
    args = parser.parse_args()

    generate_candidate_features_v4(
        candidate_file=args.candidates,
        s1_id_file=args.s1_ids,
        data_dir=args.data_dir,
        output_parquet=args.output,
        is_test=args.is_test,
        threads=args.threads,
    )
