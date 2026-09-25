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

from normalize import (
    duckdb_clean_name_v1,
    duckdb_clean_addr_v1,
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


if __name__ == "__main__":
    run_blocking_baseline()
