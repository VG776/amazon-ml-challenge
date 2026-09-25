"""
Candidate Generation & Multi-Key Blocking for Amazon ML Challenge 2026.

Baseline 2:
1. Generates a reproducible, stratified 50k validation split of S1 entities.
2. Evaluates individual deterministic blocking passes:
   - Pass A: Exact normalized name
   - Pass B: Exact normalized address
   - Pass C: Exact normalized name + country
   - Pass D: Exact normalized address + country
   - UNION of blocking passes
3. Measures Candidate Recall across S2, S3, US, India.
4. Profiles candidate-set size distributions (mean, median, P95, P99, max, skew).
5. Generates the official candidate_pairs.tsv for validation.
6. Conducts qualitative error analysis of missed true matches.
"""

import json
import time
from pathlib import Path
from typing import Dict, Set, List, Any
import duckdb
import pyarrow as pa
import jellyfish


from normalize import (
    duckdb_clean_name_v1,
    duckdb_clean_addr_v1,
    duckdb_sorted_token_expr,
)

DATA_DIR = Path("dataset/train")
CONFIGS_DIR = Path("configs")
OUTPUT_DIR = Path("outputs")
CONFIGS_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

VAL_SPLIT_FILE = CONFIGS_DIR / "val_s1_ids.parquet"
VAL_SAMPLE_SIZE = 50000
RANDOM_SEED = 42


def get_or_create_val_split(con: duckdb.DuckDBPyConnection) -> int:
    """
    Creates or loads a reproducible, stratified validation split of ~50,000 S1 entities.
    Stratifies by country and singleton status.
    """
    if VAL_SPLIT_FILE.exists():
        print(f"Loading existing validation split from {VAL_SPLIT_FILE}...")
        con.execute(f"""
            CREATE OR REPLACE TABLE val_s1_ids AS 
            SELECT entity_id FROM read_parquet('{VAL_SPLIT_FILE.as_posix()}');
        """)
    else:
        print(f"Generating new stratified validation split ({VAL_SAMPLE_SIZE:,} S1 entities, seed={RANDOM_SEED})...")
        # Determine singleton status for all S1 entities
        con.execute(f"""
            CREATE OR REPLACE TABLE s1_meta AS
            SELECT 
                s1.entity_id,
                s1.country,
                CASE 
                    WHEN gt.matched_entity_ids IS NULL OR TRIM(gt.matched_entity_ids) = '' THEN 1
                    ELSE 0 
                END AS is_singleton
            FROM read_csv('{DATA_DIR / "train_source1.tsv"}', delim='\\t', header=True, all_varchar=True) s1
            LEFT JOIN read_csv('{DATA_DIR / "train_ground_truth.tsv"}', delim='\\t', header=True, all_varchar=True) gt
                ON s1.entity_id = gt.source1_entity_id;
        """)

        # Stratified sampling using row_number over stratum partitions
        sampling_ratio = VAL_SAMPLE_SIZE / 2206821.0
        con.execute(f"""
            CREATE OR REPLACE TABLE val_s1_ids AS
            WITH ranked AS (
                SELECT 
                    entity_id,
                    country,
                    is_singleton,
                    ROW_NUMBER() OVER (
                        PARTITION BY country, is_singleton 
                        ORDER BY hash(entity_id || '{RANDOM_SEED}')
                    ) AS rnk,
                    COUNT(*) OVER (PARTITION BY country, is_singleton) AS stratum_total
                FROM s1_meta
            )
            SELECT entity_id
            FROM ranked
            WHERE rnk <= CEIL(stratum_total * {sampling_ratio})
            LIMIT {VAL_SAMPLE_SIZE};
        """)

        # Persist to disk
        con.execute(f"COPY val_s1_ids TO '{VAL_SPLIT_FILE.as_posix()}' (FORMAT PARQUET);")
        print(f"Saved validation split to {VAL_SPLIT_FILE}")

    val_count = con.execute("SELECT COUNT(*) FROM val_s1_ids").fetchone()[0]
    print(f"Validation set initialized with {val_count:,} S1 entities.")
    return val_count


def evaluate_candidate_table(
    con: duckdb.DuckDBPyConnection,
    cand_table: str,
    val_s1_count: int,
    total_val_tp: int,
) -> Dict[str, Any]:
    """
    Computes candidate recall and candidate set size distribution for a candidate table.
    """
    # 1. Candidate Recall
    rec_stats = con.execute(f"""
        WITH match_hits AS (
            SELECT 
                gt.s1_id,
                gt.cand_id,
                gt.src,
                gt.country,
                CASE WHEN c.cand_id IS NOT NULL THEN 1 ELSE 0 END AS is_hit
            FROM val_ground_truth_pairs gt
            LEFT JOIN {cand_table} c 
                ON gt.s1_id = c.s1_id AND gt.cand_id = c.cand_id
        )
        SELECT 
            SUM(is_hit) AS total_hits,
            SUM(CASE WHEN src = 'S2' THEN is_hit ELSE 0 END) AS s2_hits,
            SUM(CASE WHEN src = 'S2' THEN 1 ELSE 0 END) AS s2_total,
            SUM(CASE WHEN src = 'S3' THEN is_hit ELSE 0 END) AS s3_hits,
            SUM(CASE WHEN src = 'S3' THEN 1 ELSE 0 END) AS s3_total,
            SUM(CASE WHEN country = 'US' THEN is_hit ELSE 0 END) AS us_hits,
            SUM(CASE WHEN country = 'US' THEN 1 ELSE 0 END) AS us_total,
            SUM(CASE WHEN country = 'India' THEN is_hit ELSE 0 END) AS india_hits,
            SUM(CASE WHEN country = 'India' THEN 1 ELSE 0 END) AS india_total
        FROM match_hits;
    """).fetchone()

    total_hits = int(rec_stats[0] or 0)
    s2_hits, s2_total = int(rec_stats[1] or 0), int(rec_stats[2] or 1)
    s3_hits, s3_total = int(rec_stats[3] or 0), int(rec_stats[4] or 1)
    us_hits, us_total = int(rec_stats[5] or 0), int(rec_stats[6] or 1)
    in_hits, in_total = int(rec_stats[7] or 0), int(rec_stats[8] or 1)

    cand_recall = total_hits / total_val_tp if total_val_tp > 0 else 0.0
    s2_recall = s2_hits / s2_total
    s3_recall = s3_hits / s3_total
    us_recall = us_hits / us_total
    in_recall = in_hits / in_total

    # 2. Candidate set size distribution per S1 entity
    cand_dist = con.execute(f"""
        WITH s1_cand_counts AS (
            SELECT 
                v.entity_id,
                COUNT(c.cand_id) AS num_cands
            FROM val_s1 v
            LEFT JOIN {cand_table} c ON v.entity_id = c.s1_id
            GROUP BY v.entity_id
        )
        SELECT 
            AVG(num_cands) AS mean_cands,
            MIN(num_cands) AS min_cands,
            QUANTILE_CONT(num_cands, 0.5) AS median_cands,
            QUANTILE_CONT(num_cands, 0.95) AS p95_cands,
            QUANTILE_CONT(num_cands, 0.99) AS p99_cands,
            MAX(num_cands) AS max_cands,
            COUNT(CASE WHEN num_cands = 0 THEN 1 END) AS count_zero,
            COUNT(CASE WHEN num_cands = 1 THEN 1 END) AS count_one,
            COUNT(CASE WHEN num_cands > 100 THEN 1 END) AS count_gt_100,
            SUM(num_cands) AS total_pairs
        FROM s1_cand_counts;
    """).fetchone()

    mean_cands = round(float(cand_dist[0] or 0), 2)
    min_cands = int(cand_dist[1] or 0)
    median_cands = round(float(cand_dist[2] or 0), 1)
    p95_cands = round(float(cand_dist[3] or 0), 1)
    p99_cands = round(float(cand_dist[4] or 0), 1)
    max_cands = int(cand_dist[5] or 0)
    count_zero = int(cand_dist[6] or 0)
    count_one = int(cand_dist[7] or 0)
    count_gt_100 = int(cand_dist[8] or 0)
    total_pairs = int(cand_dist[9] or 0)

    return {
        "candidate_recall": round(cand_recall, 4),
        "recall_percentage": round(cand_recall * 100, 2),
        "true_positives_captured": total_hits,
        "true_positives_lost": total_val_tp - total_hits,
        "s2_recall": round(s2_recall, 4),
        "s3_recall": round(s3_recall, 4),
        "us_recall": round(us_recall, 4),
        "india_recall": round(in_recall, 4),
        "total_pairs_generated": total_pairs,
        "mean_candidates_per_s1": mean_cands,
        "median_candidates_per_s1": median_cands,
        "p95_candidates_per_s1": p95_cands,
        "p99_candidates_per_s1": p99_cands,
        "max_candidates_per_s1": max_cands,
        "s1_zero_candidates": count_zero,
        "s1_zero_candidates_pct": round(count_zero / val_s1_count * 100, 2),
        "s1_one_candidate": count_one,
        "s1_one_candidate_pct": round(count_one / val_s1_count * 100, 2),
        "s1_gt_100_candidates": count_gt_100,
        "s1_gt_100_candidates_pct": round(count_gt_100 / val_s1_count * 100, 2),
    }


def run_blocking_baseline():
    print("=" * 80)
    print("RUNNING BASELINE 2: Candidate Generation & Multi-Key Blocking Evaluation")
    print("=" * 80)
    start_total = time.time()

    con = duckdb.connect()
    con.execute("PRAGMA threads=4;")

    # 1. Create or load validation split
    val_s1_count = get_or_create_val_split(con)

    # 2. Prepare normalized validation Source 1
    print("\n[1/6] Loading and normalizing validation Source 1 records...")
    t0 = time.time()
    name_clean = duckdb_clean_name_v1("s1.business_name")
    addr_clean = duckdb_clean_addr_v1("s1.business_address")

    con.execute(f"""
        CREATE OR REPLACE TABLE val_s1 AS
        SELECT 
            s1.entity_id,
            s1.business_name,
            s1.business_address,
            s1.country,
            {name_clean} AS norm_name,
            {addr_clean} AS norm_addr
        FROM read_csv('{DATA_DIR / "train_source1.tsv"}', delim='\\t', header=True, all_varchar=True) s1
        INNER JOIN val_s1_ids v ON s1.entity_id = v.entity_id;
    """)
    print(f"Normalized {val_s1_count:,} validation S1 records in {time.time() - t0:.2f}s")

    # 3. Prepare normalized Targets (all 10.3M records in S2 + S3)
    print("\n[2/6] Loading and indexing Target records (S2 + S3)...")
    t0 = time.time()
    t_name_clean = duckdb_clean_name_v1("business_name")
    t_addr_clean = duckdb_clean_addr_v1("business_address")

    con.execute(f"""
        CREATE OR REPLACE TABLE targets AS
        SELECT 
            entity_id,
            business_name,
            business_address,
            country,
            {t_name_clean} AS norm_name,
            {t_addr_clean} AS norm_addr
        FROM read_csv('{DATA_DIR / "train_source2.tsv"}', delim='\\t', header=True, all_varchar=True)
        UNION ALL
        SELECT 
            entity_id,
            business_name,
            business_address,
            country,
            {t_name_clean} AS norm_name,
            {t_addr_clean} AS norm_addr
        FROM read_csv('{DATA_DIR / "train_source3.tsv"}', delim='\\t', header=True, all_varchar=True);
    """)
    target_count = con.execute("SELECT COUNT(*) FROM targets").fetchone()[0]
    print(f"Loaded and indexed {target_count:,} target records in {time.time() - t0:.2f}s")

    # 4. Prepare Validation Ground Truth Pairs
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
            e.cand_id,
            SPLIT_PART(e.cand_id, '-', 1) AS src,
            s1.country
        FROM exploded e
        INNER JOIN val_s1 s1 ON e.s1_id = s1.entity_id;
    """)
    total_val_tp = con.execute("SELECT COUNT(*) FROM val_ground_truth_pairs").fetchone()[0]
    val_singletons = con.execute("""
        SELECT COUNT(*) 
        FROM val_s1 v
        LEFT JOIN val_ground_truth_pairs gt ON v.entity_id = gt.s1_id
        WHERE gt.s1_id IS NULL;
    """).fetchone()[0]
    print(f"Validation Ground Truth: {total_val_tp:,} true pairs across {val_s1_count - val_singletons:,} entities ({val_singletons:,} singletons) in {time.time() - t0:.2f}s")

    # 5. Execute Individual Blocking Passes
    print("\n[4/6] Executing blocking passes...")

    # PASS A: Exact Normalized Name
    t0 = time.time()
    con.execute("""
        CREATE OR REPLACE TABLE pass_a_candidates AS
        SELECT DISTINCT s1.entity_id AS s1_id, t.entity_id AS cand_id
        FROM val_s1 s1
        INNER JOIN targets t ON s1.norm_name = t.norm_name
        WHERE s1.norm_name != '';
    """)
    time_pass_a = time.time() - t0
    print(f"  - PASS A (Exact Name) completed in {time_pass_a:.2f}s")

    # PASS B: Exact Normalized Address
    t0 = time.time()
    con.execute("""
        CREATE OR REPLACE TABLE pass_b_candidates AS
        SELECT DISTINCT s1.entity_id AS s1_id, t.entity_id AS cand_id
        FROM val_s1 s1
        INNER JOIN targets t ON s1.norm_addr = t.norm_addr
        WHERE s1.norm_addr != '';
    """)
    time_pass_b = time.time() - t0
    print(f"  - PASS B (Exact Address) completed in {time_pass_b:.2f}s")

    # PASS C: Exact Normalized Name + Country
    t0 = time.time()
    con.execute("""
        CREATE OR REPLACE TABLE pass_c_candidates AS
        SELECT DISTINCT s1.entity_id AS s1_id, t.entity_id AS cand_id
        FROM val_s1 s1
        INNER JOIN targets t ON s1.country = t.country AND s1.norm_name = t.norm_name
        WHERE s1.norm_name != '';
    """)
    time_pass_c = time.time() - t0
    print(f"  - PASS C (Exact Name + Country) completed in {time_pass_c:.2f}s")

    # PASS D: Exact Normalized Address + Country
    t0 = time.time()
    con.execute("""
        CREATE OR REPLACE TABLE pass_d_candidates AS
        SELECT DISTINCT s1.entity_id AS s1_id, t.entity_id AS cand_id
        FROM val_s1 s1
        INNER JOIN targets t ON s1.country = t.country AND s1.norm_addr = t.norm_addr
        WHERE s1.norm_addr != '';
    """)
    time_pass_d = time.time() - t0
    print(f"  - PASS D (Exact Address + Country) completed in {time_pass_d:.2f}s")

    # UNION Candidates (Pass C + Pass D: country-scoped multi-key union)
    t0 = time.time()
    con.execute("""
        CREATE OR REPLACE TABLE union_country_candidates AS
        SELECT s1_id, cand_id FROM pass_c_candidates
        UNION
        SELECT s1_id, cand_id FROM pass_d_candidates;
    """)
    time_union = time.time() - t0
    print(f"  - UNION (Name+Country OR Address+Country) created in {time_union:.2f}s")

    # Also Unrestricted UNION (Pass A + Pass B) for comparative analysis
    con.execute("""
        CREATE OR REPLACE TABLE union_unrestricted_candidates AS
        SELECT s1_id, cand_id FROM pass_a_candidates
        UNION
        SELECT s1_id, cand_id FROM pass_b_candidates;
    """)

    # 6. Evaluate Each Pass
    print("\n[5/6] Evaluating candidate recall and size statistics for each pass...")
    passes_results = {}
    passes_to_eval = [
        ("PASS A (Exact Name)", "pass_a_candidates"),
        ("PASS B (Exact Address)", "pass_b_candidates"),
        ("PASS C (Name + Country)", "pass_c_candidates"),
        ("PASS D (Address + Country)", "pass_d_candidates"),
        ("UNION (C + D: Name OR Address within Country)", "union_country_candidates"),
        ("UNION (A + B: Unrestricted Name OR Address)", "union_unrestricted_candidates"),
    ]

    for label, tbl in passes_to_eval:
        passes_results[label] = evaluate_candidate_table(con, tbl, val_s1_count, total_val_tp)

    # 7. Generate candidate_pairs.tsv for the validation set
    print("\n[6/6] Generating validation candidate_pairs.tsv...")
    t0 = time.time()
    val_cand_pairs_path = OUTPUT_DIR / "val_candidate_pairs.tsv"

    # Aggregating candidate IDs into comma-separated list per S1 entity
    cand_agg = con.execute("""
        WITH grouped AS (
            SELECT 
                s1_id,
                string_agg(cand_id, ',' ORDER BY cand_id) AS cand_list
            FROM union_country_candidates
            GROUP BY s1_id
        )
        SELECT 
            v.entity_id AS source1_entity_id,
            COALESCE(g.cand_list, '') AS candidate_entity_ids
        FROM val_s1 v
        LEFT JOIN grouped g ON v.entity_id = g.s1_id
        ORDER BY v.entity_id;
    """).fetchall()

    with open(val_cand_pairs_path, "w", encoding="utf-8") as f:
        f.write("source1_entity_id\tcandidate_entity_ids\n")
        for s1_id, cands in cand_agg:
            f.write(f"{s1_id}\t{cands}\n")
    print(f"Generated {val_cand_pairs_path} ({len(cand_agg):,} S1 rows) in {time.time() - t0:.2f}s")

    # 8. Qualitative Error Analysis: Missed True Matches
    print("\nExtracting qualitative error analysis examples (true matches missed by UNION)...")
    missed_samples = con.execute("""
        SELECT 
            gt.s1_id,
            gt.cand_id,
            s1.business_name AS s1_name,
            s1.business_address AS s1_addr,
            s1.country,
            t.business_name AS target_name,
            t.business_address AS target_addr
        FROM val_ground_truth_pairs gt
        LEFT JOIN union_country_candidates u 
            ON gt.s1_id = u.s1_id AND gt.cand_id = u.cand_id
        INNER JOIN val_s1 s1 ON gt.s1_id = s1.entity_id
        INNER JOIN targets t ON gt.cand_id = t.entity_id
        WHERE u.cand_id IS NULL
        LIMIT 10;
    """).fetchall()

    def format_sample(r):
        return {
            "s1_id": r[0],
            "cand_id": r[1],
            "s1_name": r[2],
            "s1_addr": r[3],
            "country": r[4],
            "target_name": r[5],
            "target_addr": r[6],
        }

    report = {
        "benchmark": "Baseline 2: Candidate Generation & Multi-Key Blocking",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "validation_size": val_s1_count,
        "random_seed": RANDOM_SEED,
        "total_true_matches_in_val": total_val_tp,
        "singletons_in_val": val_singletons,
        "total_elapsed_seconds": round(time.time() - start_total, 2),
        "passes_evaluation": passes_results,
        "missed_true_matches_examples": [format_sample(r) for r in missed_samples],
    }

    report_path = OUTPUT_DIR / "baseline_2_blocking_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved Baseline 2 report to {report_path}")

    # 9. Print Human-Readable Comparison Table
    print("\n" + "=" * 105)
    print("BASELINE 2: CANDIDATE GENERATION & BLOCKING PASSES EVALUATION")
    print("=" * 105)
    print(f"{'Blocking Pass':<40} {'Recall':<10} {'Hits':<10} {'Lost':<10} {'Mean Cands':<12} {'Med':<6} {'P95':<6} {'Max Cands':<10}")
    print("-" * 105)
    for name, res in passes_results.items():
        print(f"{name:<40} {res['recall_percentage']:>5.2f}%    {res['true_positives_captured']:<10,d} {res['true_positives_lost']:<10,d} {res['mean_candidates_per_s1']:<12.1f} {res['median_candidates_per_s1']:<6.1f} {res['p95_candidates_per_s1']:<6.1f} {res['max_candidates_per_s1']:<10,d}")
    print("=" * 105)

    return report


def run_blocking_baseline_2_1():
    print("=" * 85)
    print("RUNNING BASELINE 2.1: Sorted-Token Name Blocking Experiment")
    print("=" * 85)
    start_total = time.time()

    con = duckdb.connect()
    con.execute("PRAGMA threads=4;")

    # 1. Use the existing 50k validation split
    val_s1_count = get_or_create_val_split(con)

    # 2. Normalize and compute sorted token names for validation S1
    print("\n[1/6] Loading and indexing validation S1 records with sorted-token names...")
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
    print(f"Prepared {val_s1_count:,} validation S1 records in {time.time() - t0:.2f}s")

    # 3. Normalize and compute sorted token names for Targets (all 10.3M records in S2 + S3)
    print("\n[2/6] Loading and indexing Target records (S2 + S3) with sorted-token names...")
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
    print(f"Loaded and indexed {target_count:,} target records in {time.time() - t0:.2f}s")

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
            e.cand_id,
            SPLIT_PART(e.cand_id, '-', 1) AS src,
            s1.country
        FROM exploded e
        INNER JOIN val_s1 s1 ON e.s1_id = s1.entity_id;
    """)
    total_val_tp = con.execute("SELECT COUNT(*) FROM val_ground_truth_pairs").fetchone()[0]
    print(f"Validation Ground Truth: {total_val_tp:,} true pairs in {time.time() - t0:.2f}s")

    # 5. Execute Passes and Unions
    print("\n[4/6] Executing blocking passes...")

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

    # Control UNION: Baseline 2 (Pass C + Pass D)
    con.execute("""
        CREATE OR REPLACE TABLE union_b2_candidates AS
        SELECT s1_id, cand_id FROM pass_c_candidates
        UNION
        SELECT s1_id, cand_id FROM pass_d_candidates;
    """)

    # PASS E: Sorted-Token Name + Country
    t0 = time.time()
    con.execute("""
        CREATE OR REPLACE TABLE pass_e_candidates AS
        SELECT DISTINCT s1.entity_id AS s1_id, t.entity_id AS cand_id
        FROM val_s1 s1
        INNER JOIN targets t ON s1.country = t.country AND s1.sorted_name = t.sorted_name
        WHERE s1.sorted_name != '';
    """)
    time_pass_e = time.time() - t0
    print(f"  - PASS E (Sorted-Token Name + Country) completed in {time_pass_e:.2f}s")

    # New Experimental UNION: Baseline 2 UNION + Pass E
    t0 = time.time()
    con.execute("""
        CREATE OR REPLACE TABLE union_v2_sorted_name AS
        SELECT s1_id, cand_id FROM union_b2_candidates
        UNION
        SELECT s1_id, cand_id FROM pass_e_candidates;
    """)
    print(f"  - UNION_V2_SORTED_NAME created in {time.time() - t0:.2f}s")

    # 6. Evaluate Each Configuration
    print("\n[5/6] Evaluating candidate recall and distributions...")
    passes_to_eval = [
        ("PASS C (Exact Name + Country)", "pass_c_candidates"),
        ("PASS D (Exact Address + Country)", "pass_d_candidates"),
        ("PASS E (Sorted Name + Country)", "pass_e_candidates"),
        ("Baseline 2 UNION (Control)", "union_b2_candidates"),
        ("UNION_V2_SORTED_NAME (New Union)", "union_v2_sorted_name"),
    ]

    eval_results = {}
    for label, tbl in passes_to_eval:
        eval_results[label] = evaluate_candidate_table(con, tbl, val_s1_count, total_val_tp)

    b2_metrics = eval_results["Baseline 2 UNION (Control)"]
    new_metrics = eval_results["UNION_V2_SORTED_NAME (New Union)"]

    # 7. Incremental Contribution of Pass E
    # Candidates contributed ONLY by Pass E
    cands_only_pass_e = con.execute("""
        SELECT COUNT(*)
        FROM pass_e_candidates e
        LEFT JOIN union_b2_candidates b ON e.s1_id = b.s1_id AND e.cand_id = b.cand_id
        WHERE b.cand_id IS NULL;
    """).fetchone()[0]

    # True matches contributed ONLY by Pass E
    tp_only_pass_e = con.execute("""
        SELECT COUNT(*)
        FROM pass_e_candidates e
        INNER JOIN val_ground_truth_pairs gt ON e.s1_id = gt.s1_id AND e.cand_id = gt.cand_id
        LEFT JOIN union_b2_candidates b ON e.s1_id = b.s1_id AND e.cand_id = b.cand_id
        WHERE b.cand_id IS NULL;
    """).fetchone()[0]

    false_cands_pass_e = cands_only_pass_e - tp_only_pass_e
    efficiency_ratio = tp_only_pass_e / cands_only_pass_e if cands_only_pass_e > 0 else 0.0

    incremental_data = {
        "baseline_2_recall": b2_metrics["candidate_recall"],
        "new_union_recall": new_metrics["candidate_recall"],
        "recall_improvement_pct_points": round((new_metrics["candidate_recall"] - b2_metrics["candidate_recall"]) * 100, 2),
        "baseline_2_total_pairs": b2_metrics["total_pairs_generated"],
        "new_union_total_pairs": new_metrics["total_pairs_generated"],
        "additional_candidate_pairs": cands_only_pass_e,
        "additional_true_matches_recovered": tp_only_pass_e,
        "unnecessary_candidates_introduced": false_cands_pass_e,
        "efficiency_true_matches_per_new_candidate": round(efficiency_ratio, 4),
        "efficiency_percentage": round(efficiency_ratio * 100, 2),
    }

    # 8. Check for Collisions (Largest Sorted-Token Groups in Targets)
    print("\nAnalyzing largest sorted-token collision groups in target records...")
    top_collisions = con.execute("""
        SELECT 
            sorted_name,
            country,
            COUNT(*) AS target_count
        FROM targets
        WHERE sorted_name != ''
        GROUP BY sorted_name, country
        ORDER BY target_count DESC
        LIMIT 20;
    """).fetchall()

    collisions_data = [
        {"sorted_name": r[0], "country": r[1], "target_count": r[2]}
        for r in top_collisions
    ]

    # 9. Output val_candidate_pairs_v2_1.tsv
    print("\n[6/6] Generating validation candidate_pairs_v2_1.tsv...")
    t0 = time.time()
    val_cand_pairs_path = OUTPUT_DIR / "val_candidate_pairs_v2_1.tsv"

    cand_agg = con.execute("""
        WITH grouped AS (
            SELECT 
                s1_id,
                string_agg(cand_id, ',' ORDER BY cand_id) AS cand_list
            FROM union_v2_sorted_name
            GROUP BY s1_id
        )
        SELECT 
            v.entity_id AS source1_entity_id,
            COALESCE(g.cand_list, '') AS candidate_entity_ids
        FROM val_s1 v
        LEFT JOIN grouped g ON v.entity_id = g.s1_id
        ORDER BY v.entity_id;
    """).fetchall()

    with open(val_cand_pairs_path, "w", encoding="utf-8") as f:
        f.write("source1_entity_id\tcandidate_entity_ids\n")
        for s1_id, cands in cand_agg:
            f.write(f"{s1_id}\t{cands}\n")
    print(f"Generated {val_cand_pairs_path} ({len(cand_agg):,} S1 rows) in {time.time() - t0:.2f}s")

    # 10. Qualitative Error Analysis
    # A. Recovered by Pass E (missed by Baseline 2)
    recovered_samples = con.execute("""
        SELECT 
            gt.s1_id, gt.cand_id,
            s1.business_name AS s1_name, s1.business_address AS s1_addr, s1.country,
            t.business_name AS target_name, t.business_address AS target_addr
        FROM val_ground_truth_pairs gt
        INNER JOIN pass_e_candidates e ON gt.s1_id = e.s1_id AND gt.cand_id = e.cand_id
        LEFT JOIN union_b2_candidates b ON gt.s1_id = b.s1_id AND gt.cand_id = b.cand_id
        INNER JOIN val_s1 s1 ON gt.s1_id = s1.entity_id
        INNER JOIN targets t ON gt.cand_id = t.entity_id
        WHERE b.cand_id IS NULL
        LIMIT 10;
    """).fetchall()

    # B. Still missed after Pass E
    still_missed_samples = con.execute("""
        SELECT 
            gt.s1_id, gt.cand_id,
            s1.business_name AS s1_name, s1.business_address AS s1_addr, s1.country,
            t.business_name AS target_name, t.business_address AS target_addr
        FROM val_ground_truth_pairs gt
        LEFT JOIN union_v2_sorted_name u ON gt.s1_id = u.s1_id AND gt.cand_id = u.cand_id
        INNER JOIN val_s1 s1 ON gt.s1_id = s1.entity_id
        INNER JOIN targets t ON gt.cand_id = t.entity_id
        WHERE u.cand_id IS NULL
        LIMIT 10;
    """).fetchall()

    def format_sample(r):
        return {
            "s1_id": r[0],
            "cand_id": r[1],
            "s1_name": r[2],
            "s1_addr": r[3],
            "country": r[4],
            "target_name": r[5],
            "target_addr": r[6],
        }

    report = {
        "benchmark": "Baseline 2.1: Sorted-Token Name Blocking Experiment",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "validation_size": val_s1_count,
        "random_seed": RANDOM_SEED,
        "total_true_matches_in_val": total_val_tp,
        "total_elapsed_seconds": round(time.time() - start_total, 2),
        "passes_evaluation": eval_results,
        "pass_e_incremental_contribution": incremental_data,
        "largest_sorted_token_groups": collisions_data,
        "examples": {
            "recovered_by_sorted_name_blocking": [format_sample(r) for r in recovered_samples],
            "still_missed_after_sorted_name": [format_sample(r) for r in still_missed_samples],
        },
    }

    report_path = OUTPUT_DIR / "baseline_2_1_sorted_token_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved Baseline 2.1 report to {report_path}")

    # 11. Print Comprehensive Comparison Table
    print("\n" + "=" * 105)
    print("BASELINE 2.1: SORTED-TOKEN BLOCKING EVALUATION & INCREMENTAL IMPACT")
    print("=" * 105)
    print(f"{'Blocking Configuration':<36} {'Recall':<10} {'Hits':<10} {'Mean Cands':<12} {'Med':<6} {'P95':<6} {'Max Cands':<10}")
    print("-" * 105)
    for name, res in eval_results.items():
        print(f"{name:<36} {res['recall_percentage']:>5.2f}%    {res['true_positives_captured']:<10,d} {res['mean_candidates_per_s1']:<12.1f} {res['median_candidates_per_s1']:<6.1f} {res['p95_candidates_per_s1']:<6.1f} {res['max_candidates_per_s1']:<10,d}")
    print("-" * 105)
    print(f"Incremental True Matches Recovered by Pass E : {incremental_data['additional_true_matches_recovered']:,}")
    print(f"Additional Candidate Pairs Introduced        : {incremental_data['additional_candidate_pairs']:,}")
    print(f"Efficiency Ratio (New Matches / New Cands)   : {incremental_data['efficiency_true_matches_per_new_candidate']:.4f} ({incremental_data['efficiency_percentage']}%)")
    print(f"Recall Jump                                  : {b2_metrics['recall_percentage']:.2f}% -> {new_metrics['recall_percentage']:.2f}% (+{incremental_data['recall_improvement_pct_points']} percentage points)")
    print("=" * 105)

    return report


def run_blocking_baseline_2_2():
    print("=" * 90)
    print("RUNNING BASELINE 2.2: Advanced Blocking Passes (Rare Token, 3-Gram, Phonetic)")
    print("=" * 90)
    start_total = time.time()

    con = duckdb.connect()
    con.execute("PRAGMA threads=4;")

    # 1. Validation split
    val_s1_count = get_or_create_val_split(con)

    # 2. Normalize and compute sorted token names for validation S1
    print("\n[1/8] Preparing validation S1 records...")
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
    print(f"Validation S1 ready in {time.time() - t0:.2f}s")

    # 3. Targets (all 10.3M records in S2 + S3)
    print("\n[2/8] Loading and indexing Target records (S2 + S3)...")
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
    print(f"Loaded and indexed {target_count:,} target records in {time.time() - t0:.2f}s")

    # 4. Extract Validation Ground Truth pairs
    print("\n[3/8] Extracting Validation Ground Truth pairs...")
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
            e.cand_id,
            SPLIT_PART(e.cand_id, '-', 1) AS src,
            s1.country
        FROM exploded e
        INNER JOIN val_s1 s1 ON e.s1_id = s1.entity_id;
    """)
    total_val_tp = con.execute("SELECT COUNT(*) FROM val_ground_truth_pairs").fetchone()[0]
    print(f"Validation Ground Truth: {total_val_tp:,} true pairs in {time.time() - t0:.2f}s")

    # 5. Build Control Passes (Pass C, D, E and Control Union C+D+E)
    print("\n[4/8] Building Baseline 2.1 control passes (Pass C, D, E)...")
    con.execute("""
        CREATE OR REPLACE TABLE pass_c_candidates AS
        SELECT DISTINCT s1.entity_id AS s1_id, t.entity_id AS cand_id
        FROM val_s1 s1
        INNER JOIN targets t ON s1.country = t.country AND s1.norm_name = t.norm_name
        WHERE s1.norm_name != '';

        CREATE OR REPLACE TABLE pass_d_candidates AS
        SELECT DISTINCT s1.entity_id AS s1_id, t.entity_id AS cand_id
        FROM val_s1 s1
        INNER JOIN targets t ON s1.country = t.country AND s1.norm_addr = t.norm_addr
        WHERE s1.norm_addr != '';

        CREATE OR REPLACE TABLE pass_e_candidates AS
        SELECT DISTINCT s1.entity_id AS s1_id, t.entity_id AS cand_id
        FROM val_s1 s1
        INNER JOIN targets t ON s1.country = t.country AND s1.sorted_name = t.sorted_name
        WHERE s1.sorted_name != '';

        CREATE OR REPLACE TABLE union_control AS
        SELECT s1_id, cand_id FROM pass_c_candidates
        UNION
        SELECT s1_id, cand_id FROM pass_d_candidates
        UNION
        SELECT s1_id, cand_id FROM pass_e_candidates;
    """)
    print("Baseline 2.1 Control Union (C+D+E) ready.")

    STOPWORDS_SQL = "('ltd', 'pvt', 'inc', 'corp', 'llc', 'pllc', 'llp', 'co', 'the', 'and', 'for', 'of', 'in', 'group', 'center', 'care', 'clinic', 'services', 'solutions', 'associates', 'holdings', 'partners', 'enterprises', 'international', 'management', 'consulting', 'technologies', 'consultants', 'industries', 'india', 'us', 'private', 'limited', 'corporation', 'incorporated', 'company', 'pub', 'dr', 'mr', 'st', 'rd', 'ave', 'at', 'by', 'on')"

    # 6. PASS F: Rare-Token Name Blocking
    print("\n[5/8] Building PASS F (Rare-Token Name Blocking)...")
    t0 = time.time()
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
    """)
    print(f"Target tokens inverted index built in {time.time() - t0:.2f}s")

    # Evaluate multiple rarity thresholds for Pass F
    rare_token_threshold_results = {}
    for max_df in [50, 100, 200]:
        con.execute(f"""
            CREATE OR REPLACE TABLE s1_rare_token_{max_df} AS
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
                WHERE LENGTH(t.token) >= 3 AND t.token NOT IN {STOPWORDS_SQL} AND df.df > 0 AND df.df <= {max_df}
            )
            WHERE rnk = 1;

            CREATE OR REPLACE TABLE pass_f_cands_{max_df} AS
            SELECT DISTINCT r.s1_id, t.entity_id AS cand_id
            FROM s1_rare_token_{max_df} r
            INNER JOIN target_tokens t ON r.country = t.country AND r.token = t.token;
        """)
        rare_token_threshold_results[f"Pass F (max_df={max_df})"] = evaluate_candidate_table(
            con, f"pass_f_cands_{max_df}", val_s1_count, total_val_tp
        )

    # Use max_df = 100 as the primary balanced Pass F configuration
    con.execute("""
        CREATE OR REPLACE TABLE pass_f_candidates AS
        SELECT * FROM pass_f_cands_100;
    """)

    # 7. PASS G: Character 3-Gram Blocking
    print("\n[6/8] Building PASS G (Character 3-Gram Blocking)...")
    t0 = time.time()
    # Extract longest non-stopword token from targets
    con.execute(f"""
        CREATE OR REPLACE TABLE target_longest_token AS
        SELECT entity_id, country, token
        FROM (
            SELECT 
                entity_id, country, token,
                ROW_NUMBER() OVER (PARTITION BY entity_id ORDER BY LENGTH(token) DESC, token ASC) AS rnk
            FROM target_tokens
            WHERE LENGTH(token) >= 5
        )
        WHERE rnk = 1;

        CREATE OR REPLACE TABLE target_3grams AS
        SELECT 
            entity_id, country,
            SUBSTRING(token, idx, 3) AS gram
        FROM target_longest_token,
        LATERAL (SELECT unnest(range(1, LENGTH(token) - 1)) AS idx);

        CREATE OR REPLACE TABLE gram_df AS
        SELECT country, gram, COUNT(*) AS df
        FROM target_3grams
        GROUP BY country, gram;
    """)

    # For S1, extract rarest 3-gram from longest token (df <= 200)
    con.execute(f"""
        CREATE OR REPLACE TABLE s1_rare_3gram AS
        WITH s1_longest AS (
            SELECT entity_id, country, token
            FROM (
                SELECT 
                    entity_id, country, token,
                    ROW_NUMBER() OVER (PARTITION BY entity_id ORDER BY LENGTH(token) DESC, token ASC) AS rnk
                FROM (
                    SELECT entity_id, country, unnest(string_split(norm_name, ' ')) AS token
                    FROM val_s1
                    WHERE norm_name != ''
                )
                WHERE LENGTH(token) >= 5 AND token NOT IN {STOPWORDS_SQL}
            )
            WHERE rnk = 1
        ),
        s1_grams AS (
            SELECT 
                l.entity_id AS s1_id, l.country,
                SUBSTRING(l.token, idx, 3) AS gram
            FROM s1_longest l,
            LATERAL (SELECT unnest(range(1, LENGTH(l.token) - 1)) AS idx)
        )
        SELECT s1_id, country, gram, df
        FROM (
            SELECT 
                g.s1_id, g.country, g.gram, df.df,
                ROW_NUMBER() OVER (PARTITION BY g.s1_id ORDER BY df.df ASC, g.gram ASC) AS rnk
            FROM s1_grams g
            INNER JOIN gram_df df ON g.country = df.country AND g.gram = df.gram
            WHERE df.df > 0 AND df.df <= 200
        )
        WHERE rnk = 1;

        CREATE OR REPLACE TABLE pass_g_candidates AS
        SELECT DISTINCT r.s1_id, t.entity_id AS cand_id
        FROM s1_rare_3gram r
        INNER JOIN target_3grams t ON r.country = t.country AND r.gram = t.gram;
    """)
    print(f"Pass G 3-gram inverted index built in {time.time() - t0:.2f}s")

    # 8. PASS H: Phonetic Blocking (jellyfish.metaphone)
    print("\n[7/8] Building PASS H (Phonetic Metaphone Blocking)...")
    t0 = time.time()
    distinct_target_tokens = con.execute("SELECT DISTINCT token FROM target_longest_token").fetchall()
    token_list = [row[0] for row in distinct_target_tokens]
    meta_list = [jellyfish.metaphone(tok) for tok in token_list]

    # Batch register into DuckDB via PyArrow
    meta_arrow = pa.Table.from_arrays([pa.array(token_list), pa.array(meta_list)], names=["token", "meta"])
    con.register("token_meta_arrow", meta_arrow)

    con.execute("""
        CREATE OR REPLACE TABLE target_phonetic AS
        SELECT t.entity_id, t.country, m.meta
        FROM target_longest_token t
        INNER JOIN token_meta_arrow m ON t.token = m.token
        WHERE m.meta != '';

        CREATE OR REPLACE TABLE meta_df AS
        SELECT country, meta, COUNT(*) AS df
        FROM target_phonetic
        GROUP BY country, meta;
    """)

    # Vectorize for S1 distinct tokens
    distinct_s1_tokens = con.execute(f"""
        SELECT DISTINCT token 
        FROM (
            SELECT unnest(string_split(norm_name, ' ')) AS token 
            FROM val_s1 
            WHERE norm_name != ''
        ) 
        WHERE LENGTH(token) >= 5 AND token NOT IN {STOPWORDS_SQL};
    """).fetchall()
    s1_token_list = [row[0] for row in distinct_s1_tokens]
    s1_meta_list = [jellyfish.metaphone(tok) for tok in s1_token_list]
    s1_meta_arrow = pa.Table.from_arrays([pa.array(s1_token_list), pa.array(s1_meta_list)], names=["token", "meta"])
    con.register("s1_meta_arrow", s1_meta_arrow)

    con.execute(f"""
        CREATE OR REPLACE TABLE s1_phonetic AS
        WITH s1_longest AS (
            SELECT entity_id, country, token
            FROM (
                SELECT 
                    entity_id, country, token,
                    ROW_NUMBER() OVER (PARTITION BY entity_id ORDER BY LENGTH(token) DESC, token ASC) AS rnk
                FROM (
                    SELECT entity_id, country, unnest(string_split(norm_name, ' ')) AS token
                    FROM val_s1
                    WHERE norm_name != ''
                )
                WHERE LENGTH(token) >= 5 AND token NOT IN {STOPWORDS_SQL}
            )
            WHERE rnk = 1
        )
        SELECT l.entity_id AS s1_id, l.country, m.meta, df.df
        FROM s1_longest l
        INNER JOIN s1_meta_arrow m ON l.token = m.token
        INNER JOIN meta_df df ON l.country = df.country AND m.meta = df.meta
        WHERE df.df > 0 AND df.df <= 200;

        CREATE OR REPLACE TABLE pass_h_candidates AS
        SELECT DISTINCT s.s1_id, t.entity_id AS cand_id
        FROM s1_phonetic s
        INNER JOIN target_phonetic t ON s.country = t.country AND s.meta = t.meta;
    """)
    print(f"Pass H phonetic index built in {time.time() - t0:.2f}s")

    # 9. Build Progressive Unions
    print("\nBuilding Progressive Unions...")
    # Union 1: C + D + E + F
    con.execute("""
        CREATE OR REPLACE TABLE union_1_cdef AS
        SELECT s1_id, cand_id FROM union_control
        UNION
        SELECT s1_id, cand_id FROM pass_f_candidates;
    """)

    # Union 2: C + D + E + F + G
    con.execute("""
        CREATE OR REPLACE TABLE union_2_cdefg AS
        SELECT s1_id, cand_id FROM union_1_cdef
        UNION
        SELECT s1_id, cand_id FROM pass_g_candidates;
    """)

    # Union 3: C + D + E + F + G + H
    con.execute("""
        CREATE OR REPLACE TABLE union_3_cdefgh AS
        SELECT s1_id, cand_id FROM union_2_cdefg
        UNION
        SELECT s1_id, cand_id FROM pass_h_candidates;
    """)

    # 10. Evaluate All Passes & Unions
    print("\n[8/8] Evaluating all individual passes and progressive unions...")
    tables_to_eval = [
        ("Control: Baseline 2.1 (C + D + E)", "union_control"),
        ("Pass F alone (Rare Token, df<=100)", "pass_f_candidates"),
        ("Pass G alone (Char 3-Gram, df<=200)", "pass_g_candidates"),
        ("Pass H alone (Phonetic Metaphone, df<=200)", "pass_h_candidates"),
        ("Union 1 (C+D+E+F)", "union_1_cdef"),
        ("Union 2 (C+D+E+F+G)", "union_2_cdefg"),
        ("Union 3 (C+D+E+F+G+H)", "union_3_cdefgh"),
    ]

    eval_results = {}
    for name, tbl in tables_to_eval:
        eval_results[name] = evaluate_candidate_table(con, tbl, val_s1_count, total_val_tp)

    ctrl_metrics = eval_results["Control: Baseline 2.1 (C + D + E)"]

    # Calculate incremental contributions
    incremental_report = {}
    for u_name, tbl in [
        ("Union 1 (C+D+E+F)", "union_1_cdef"),
        ("Union 2 (C+D+E+F+G)", "union_2_cdefg"),
        ("Union 3 (C+D+E+F+G+H)", "union_3_cdefgh"),
    ]:
        u_res = eval_results[u_name]
        added_cands = con.execute(f"""
            SELECT COUNT(*) FROM {tbl} u
            LEFT JOIN union_control c ON u.s1_id = c.s1_id AND u.cand_id = c.cand_id
            WHERE c.cand_id IS NULL;
        """).fetchone()[0]

        added_hits = con.execute(f"""
            SELECT COUNT(*) FROM {tbl} u
            INNER JOIN val_ground_truth_pairs gt ON u.s1_id = gt.s1_id AND u.cand_id = gt.cand_id
            LEFT JOIN union_control c ON u.s1_id = c.s1_id AND u.cand_id = c.cand_id
            WHERE c.cand_id IS NULL;
        """).fetchone()[0]

        eff = added_hits / added_cands if added_cands > 0 else 0.0
        incremental_report[u_name] = {
            "recall": u_res["candidate_recall"],
            "recall_pct": u_res["recall_percentage"],
            "incremental_recall_pct_pts": round(u_res["recall_percentage"] - ctrl_metrics["recall_percentage"], 2),
            "incremental_true_matches": added_hits,
            "incremental_candidates": added_cands,
            "efficiency_ratio": round(eff, 4),
            "efficiency_pct": round(eff * 100, 2),
        }

    # 11. Collisions Analysis
    print("\nExtracting collision analysis for Pass F, G, and H...")
    f_collisions = con.execute("""
        SELECT token, country, df FROM token_df ORDER BY df DESC LIMIT 15;
    """).fetchall()

    g_collisions = con.execute("""
        SELECT gram, country, df FROM gram_df ORDER BY df DESC LIMIT 15;
    """).fetchall()

    h_collisions = con.execute("""
        SELECT meta, country, df FROM meta_df ORDER BY df DESC LIMIT 15;
    """).fetchall()

    collisions_data = {
        "pass_f_top_token_frequencies": [{"token": r[0], "country": r[1], "frequency": r[2]} for r in f_collisions],
        "pass_g_top_3gram_frequencies": [{"gram": r[0], "country": r[1], "frequency": r[2]} for r in g_collisions],
        "pass_h_top_phonetic_frequencies": [{"meta": r[0], "country": r[1], "frequency": r[2]} for r in h_collisions],
    }

    collision_json_path = OUTPUT_DIR / "baseline_2_2_collision_report.json"
    with open(collision_json_path, "w", encoding="utf-8") as f:
        json.dump(collisions_data, f, indent=2)
    print(f"Saved collision report to {collision_json_path}")

    # 12. Generate outputs/val_candidate_pairs_v2_2.tsv using the PRIMARY union (Union 1 = C+D+E+F)
    # Per HANDOFF.md decision: Union 1 (52.09% recall, 1.12M candidates) is primary.
    # Union 3 adds only +1.65pp recall for +411K candidates (0.6% efficiency) - poor tradeoff.
    val_cand_pairs_path = OUTPUT_DIR / "val_candidate_pairs_v2_2.tsv"
    cand_agg = con.execute("""
        WITH grouped AS (
            SELECT s1_id, string_agg(cand_id, ',' ORDER BY cand_id) AS cand_list
            FROM union_1_cdef
            GROUP BY s1_id
        )
        SELECT v.entity_id AS source1_entity_id, COALESCE(g.cand_list, '') AS candidate_entity_ids
        FROM val_s1 v
        LEFT JOIN grouped g ON v.entity_id = g.s1_id
        ORDER BY v.entity_id;
    """).fetchall()

    with open(val_cand_pairs_path, "w", encoding="utf-8") as f:
        f.write("source1_entity_id\tcandidate_entity_ids\n")
        for s1_id, cands in cand_agg:
            f.write(f"{s1_id}\t{cands}\n")
    print(f"Generated {val_cand_pairs_path} ({len(cand_agg):,} S1 rows)")

    # 13. Qualitative Error Analysis
    # A. Recovered by Pass F (missed by Control C+D+E)
    recovered_by_f = con.execute("""
        SELECT gt.s1_id, gt.cand_id, s1.business_name AS s1_name, s1.business_address AS s1_addr, s1.country,
               t.business_name AS target_name, t.business_address AS target_addr
        FROM val_ground_truth_pairs gt
        INNER JOIN pass_f_candidates f ON gt.s1_id = f.s1_id AND gt.cand_id = f.cand_id
        LEFT JOIN union_control c ON gt.s1_id = c.s1_id AND gt.cand_id = c.cand_id
        INNER JOIN val_s1 s1 ON gt.s1_id = s1.entity_id
        INNER JOIN targets t ON gt.cand_id = t.entity_id
        WHERE c.cand_id IS NULL
        LIMIT 6;
    """).fetchall()

    # B. Recovered by Pass G or H (missed by Union 1)
    recovered_by_gh = con.execute("""
        SELECT gt.s1_id, gt.cand_id, s1.business_name AS s1_name, s1.business_address AS s1_addr, s1.country,
               t.business_name AS target_name, t.business_address AS target_addr
        FROM val_ground_truth_pairs gt
        INNER JOIN union_3_cdefgh u3 ON gt.s1_id = u3.s1_id AND gt.cand_id = u3.cand_id
        LEFT JOIN union_1_cdef u1 ON gt.s1_id = u1.s1_id AND gt.cand_id = u1.cand_id
        INNER JOIN val_s1 s1 ON gt.s1_id = s1.entity_id
        INNER JOIN targets t ON gt.cand_id = t.entity_id
        WHERE u1.cand_id IS NULL
        LIMIT 6;
    """).fetchall()

    # C. Still missed after Union 3
    still_missed = con.execute("""
        SELECT gt.s1_id, gt.cand_id, s1.business_name AS s1_name, s1.business_address AS s1_addr, s1.country,
               t.business_name AS target_name, t.business_address AS target_addr
        FROM val_ground_truth_pairs gt
        LEFT JOIN union_3_cdefgh u3 ON gt.s1_id = u3.s1_id AND gt.cand_id = u3.cand_id
        INNER JOIN val_s1 s1 ON gt.s1_id = s1.entity_id
        INNER JOIN targets t ON gt.cand_id = t.entity_id
        WHERE u3.cand_id IS NULL
        LIMIT 8;
    """).fetchall()

    def format_sample(r):
        return {
            "s1_id": r[0], "cand_id": r[1],
            "s1_name": r[2], "s1_addr": r[3], "country": r[4],
            "target_name": r[5], "target_addr": r[6],
        }

    full_report = {
        "benchmark": "Baseline 2.2: Advanced Blocking Passes (Rare Token, 3-Gram, Phonetic)",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "validation_size": val_s1_count,
        "random_seed": RANDOM_SEED,
        "total_true_matches_in_val": total_val_tp,
        "total_elapsed_seconds": round(time.time() - start_total, 2),
        "rare_token_threshold_sensitivity": rare_token_threshold_results,
        "passes_evaluation": eval_results,
        "progressive_unions_incremental": incremental_report,
        "examples": {
            "recovered_by_rare_token": [format_sample(r) for r in recovered_by_f],
            "recovered_by_3gram_or_phonetic": [format_sample(r) for r in recovered_by_gh],
            "still_missed_after_best_union": [format_sample(r) for r in still_missed],
        },
    }

    report_path = OUTPUT_DIR / "baseline_2_2_blocking_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(full_report, f, indent=2)
    print(f"\nSaved Baseline 2.2 report to {report_path}")

    # Print Summary Tables
    print("\n" + "=" * 115)
    print("BASELINE 2.2: ADVANCED BLOCKING PASSES & PROGRESSIVE UNIONS")
    print("=" * 115)
    print(f"{'Blocking Configuration':<42} {'Recall':<10} {'Hits':<10} {'Mean Cands':<12} {'Med':<6} {'P95':<6} {'Max Cands':<10}")
    print("-" * 115)
    for name, res in eval_results.items():
        print(f"{name:<42} {res['recall_percentage']:>5.2f}%    {res['true_positives_captured']:<10,d} {res['mean_candidates_per_s1']:<12.1f} {res['median_candidates_per_s1']:<6.1f} {res['p95_candidates_per_s1']:<6.1f} {res['max_candidates_per_s1']:<10,d}")
    print("-" * 115)
    print("PROGRESSIVE INCREMENTAL IMPACT:")
    for uname, inc in incremental_report.items():
        print(f"  * {uname:<25}: Recall {inc['recall_pct']:>5.2f}% (+{inc['incremental_recall_pct_pts']:>5.2f} pts) | +{inc['incremental_true_matches']:>6,d} true hits | +{inc['incremental_candidates']:>7,d} cands | Eff: {inc['efficiency_pct']:>5.2f}%")
    print("=" * 115)

    return full_report


if __name__ == "__main__":
    import sys
    mode = sys.argv[1] if len(sys.argv) > 1 else "v2"
    if mode == "v2.1":
        run_blocking_baseline_2_1()
    elif mode == "v2.2":
        run_blocking_baseline_2_2()
    else:
        run_blocking_baseline()


