"""
Exact String-Matching Baseline for Amazon ML Challenge 2026.

This script implements the dumbest possible baseline:
1. Deterministic normalization of business_name and business_address
   (lowercase, punctuation removal, whitespace collapse).
2. Exact matching: predicts a match if BOTH normalized name and normalized address
   match exactly across the same country.
3. Evaluates using the official Macro-averaged F0.5 score.
4. Gathers qualitative error analysis: True Positives, False Positives, False Negatives.
"""

import json
import time
from pathlib import Path
from typing import Dict, Set, List, Any
import duckdb

from normalize import duckdb_clean_expr, normalize_text
from evaluate import evaluate_macro_f05

DATA_DIR = Path("dataset/train")
OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def run_exact_baseline():
    print("=" * 70)
    print("RUNNING EXACT STRING MATCHING BASELINE")
    print("=" * 70)
    start_total = time.time()

    con = duckdb.connect()
    con.execute("PRAGMA threads=4;")

    name_clean = duckdb_clean_expr("business_name")
    addr_clean = duckdb_clean_expr("business_address")

    # 1. Load and normalize Source 1
    print("\n[1/5] Normalizing Source 1...")
    t0 = time.time()
    con.execute(f"""
        CREATE OR REPLACE TABLE s1 AS
        SELECT 
            entity_id,
            business_name,
            business_address,
            country,
            {name_clean} AS norm_name,
            {addr_clean} AS norm_addr
        FROM read_csv('{DATA_DIR / "train_source1.tsv"}', delim='\\t', header=True, all_varchar=True);
    """)
    s1_count = con.execute("SELECT COUNT(*) FROM s1").fetchone()[0]
    print(f"Loaded and normalized {s1_count:,} Source 1 records in {time.time() - t0:.2f}s")

    # 2. Load and normalize Target Sources (Source 2 and Source 3)
    print("\n[2/5] Normalizing Target Sources (Source 2 & Source 3)...")
    t0 = time.time()
    con.execute(f"""
        CREATE OR REPLACE TABLE targets AS
        SELECT 
            entity_id,
            business_name,
            business_address,
            country,
            {name_clean} AS norm_name,
            {addr_clean} AS norm_addr
        FROM read_csv('{DATA_DIR / "train_source2.tsv"}', delim='\\t', header=True, all_varchar=True)
        UNION ALL
        SELECT 
            entity_id,
            business_name,
            business_address,
            country,
            {name_clean} AS norm_name,
            {addr_clean} AS norm_addr
        FROM read_csv('{DATA_DIR / "train_source3.tsv"}', delim='\\t', header=True, all_varchar=True);
    """)
    target_count = con.execute("SELECT COUNT(*) FROM targets").fetchone()[0]
    print(f"Loaded and normalized {target_count:,} Target records (S2 + S3) in {time.time() - t0:.2f}s")

    # 3. Perform Exact String Matching on BOTH name and address
    print("\n[3/5] Performing exact join (norm_name = norm_name AND norm_addr = norm_addr)...")
    t0 = time.time()
    con.execute("""
        CREATE OR REPLACE TABLE predicted_matches AS
        SELECT DISTINCT
            s1.entity_id AS s1_id,
            t.entity_id AS cand_id
        FROM s1
        INNER JOIN targets t
            ON s1.country = t.country
           AND s1.norm_name = t.norm_name
           AND s1.norm_addr = t.norm_addr
        WHERE s1.norm_name != '' AND s1.norm_addr != '';
    """)
    pred_pair_count = con.execute("SELECT COUNT(*) FROM predicted_matches").fetchone()[0]
    print(f"Found {pred_pair_count:,} exact matching pairs in {time.time() - t0:.2f}s")

    # 4. Load Ground Truth
    print("\n[4/5] Loading Ground Truth and organizing predictions...")
    t0 = time.time()
    gt_rows = con.execute(f"""
        SELECT 
            source1_entity_id,
            COALESCE(matched_entity_ids, '') AS matched_ids
        FROM read_csv('{DATA_DIR / "train_ground_truth.tsv"}', delim='\\t', header=True, all_varchar=True);
    """).fetchall()

    ground_truth: Dict[str, Set[str]] = {}
    for s1_id, matched_str in gt_rows:
        matched_str = matched_str.strip()
        if matched_str:
            ground_truth[s1_id] = set(x.strip() for x in matched_str.split(",") if x.strip())
        else:
            ground_truth[s1_id] = set()

    # Organize predictions per s1_id
    pred_rows = con.execute("SELECT s1_id, cand_id FROM predicted_matches").fetchall()
    predictions: Dict[str, Set[str]] = {}
    for s1_id, cand_id in pred_rows:
        if s1_id not in predictions:
            predictions[s1_id] = set()
        predictions[s1_id].add(cand_id)

    print(f"Organized ground truth ({len(ground_truth):,} entities) and predictions ({len(predictions):,} entities with matches) in {time.time() - t0:.2f}s")

    # 5. Evaluate Metrics
    print("\n[5/5] Computing official challenge metrics...")
    t0 = time.time()
    metrics = evaluate_macro_f05(ground_truth, predictions)
    print(f"Metrics evaluated in {time.time() - t0:.2f}s")

    # 6. Extract Qualitative Examples (Correct, False Positive, False Negative)
    print("\nExtracting qualitative error analysis examples...")
    con.execute("""
        CREATE OR REPLACE TABLE exploded_gt AS
        SELECT 
            source1_entity_id AS s1_id,
            TRIM(cand_id) AS cand_id
        FROM (
            SELECT source1_entity_id, unnest(string_split(matched_entity_ids, ',')) AS cand_id
            FROM read_csv('dataset/train/train_ground_truth.tsv', delim='\\t', header=True, all_varchar=True)
            WHERE matched_entity_ids IS NOT NULL AND TRIM(matched_entity_ids) != ''
        );
    """)

    # True Positives (Correct matches)
    tp_samples = con.execute("""
        SELECT 
            p.s1_id, p.cand_id,
            s1.business_name AS s1_name, s1.business_address AS s1_addr, s1.country,
            t.business_name AS cand_name, t.business_address AS cand_addr
        FROM predicted_matches p
        INNER JOIN exploded_gt gt ON p.s1_id = gt.s1_id AND p.cand_id = gt.cand_id
        INNER JOIN s1 ON p.s1_id = s1.entity_id
        INNER JOIN targets t ON p.cand_id = t.entity_id
        LIMIT 5;
    """).fetchall()

    # False Positives (Predicted matches not in ground truth)
    fp_samples = con.execute("""
        SELECT 
            p.s1_id, p.cand_id,
            s1.business_name AS s1_name, s1.business_address AS s1_addr, s1.country,
            t.business_name AS cand_name, t.business_address AS cand_addr
        FROM predicted_matches p
        LEFT JOIN exploded_gt gt ON p.s1_id = gt.s1_id AND p.cand_id = gt.cand_id
        INNER JOIN s1 ON p.s1_id = s1.entity_id
        INNER JOIN targets t ON p.cand_id = t.entity_id
        WHERE gt.cand_id IS NULL
        LIMIT 5;
    """).fetchall()

    # False Negatives (True matches missed by exact matching)
    fn_samples = con.execute("""
        SELECT 
            gt.s1_id, gt.cand_id,
            s1.business_name AS s1_name, s1.business_address AS s1_addr, s1.country,
            t.business_name AS cand_name, t.business_address AS cand_addr
        FROM exploded_gt gt
        LEFT JOIN predicted_matches p ON gt.s1_id = p.s1_id AND gt.cand_id = p.cand_id
        INNER JOIN s1 ON gt.s1_id = s1.entity_id
        INNER JOIN targets t ON gt.cand_id = t.entity_id
        WHERE p.cand_id IS NULL
        LIMIT 5;
    """).fetchall()

    def format_sample(row):
        return {
            "s1_id": row[0],
            "cand_id": row[1],
            "s1_name": row[2],
            "s1_addr": row[3],
            "country": row[4],
            "target_name": row[5],
            "target_addr": row[6],
        }

    report = {
        "benchmark": "Exact String-Matching Baseline (Name + Address)",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_elapsed_seconds": round(time.time() - start_total, 2),
        "metrics": metrics,
        "examples": {
            "true_positives": [format_sample(r) for r in tp_samples],
            "false_positives": [format_sample(r) for r in fp_samples],
            "false_negatives": [format_sample(r) for r in fn_samples],
        },
    }

    report_path = OUTPUT_DIR / "baseline_exact_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved evaluation report to {report_path}")

    # Print Summary Table
    print("\n" + "=" * 70)
    print("BASELINE EVALUATION RESULTS")
    print("=" * 70)
    print(f"Total Source 1 Records Evaluated : {metrics['num_s1_records']:,}")
    print(f"Total Ground Truth Matches       : {metrics['num_true_matches']:,}")
    print(f"Total Predicted Matches          : {metrics['num_predicted_matches']:,}")
    print(f"True Positives (Correct Matches) : {metrics['true_positives']:,}")
    print("-" * 70)
    print(f"Macro F0.5 (Official Metric)     : {metrics['macro_f05']:.4f}")
    print(f"Macro Precision                  : {metrics['macro_precision']:.4f}")
    print(f"Macro Recall                     : {metrics['macro_recall']:.4f}")
    print("-" * 70)
    print(f"Micro Precision                  : {metrics['micro_precision']:.4f} ({metrics['micro_precision']*100:.2f}%)")
    print(f"Micro Recall                     : {metrics['micro_recall']:.4f} ({metrics['micro_recall']*100:.2f}%)")
    print(f"Micro F0.5                       : {metrics['micro_f05']:.4f}")
    print("-" * 70)
    print(f"S1 Records with 0 Predictions    : {metrics['s1_zero_predictions']:,} ({metrics['s1_zero_predictions'] / metrics['num_s1_records'] * 100:.2f}%)")
    print(f"S1 Records with >1 Predictions   : {metrics['s1_multiple_predictions']:,} ({metrics['s1_multiple_predictions'] / metrics['num_s1_records'] * 100:.2f}%)")
    print(f"Singletons Evaluated             : {metrics['singleton_count']:,}")
    print(f"Singletons Correctly Predicted   : {metrics['singleton_correct']:,} ({metrics['singleton_accuracy']*100:.2f}%)")
    print("=" * 70)

    return report


if __name__ == "__main__":
    run_exact_baseline()
