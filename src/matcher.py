"""
Entity Resolution Matchers for Amazon ML Challenge 2026.

Contains:
- run_baseline_0(): Baseline 0 (basic normalization + exact matching)
- run_baseline_1(): Baseline 1 (improved deterministic normalization + exact matching)
  Adds: Unicode accents, conservative legal suffix variants, conservative address abbreviations.
- Evaluates against ground truth with official Macro F0.5 metric.
- Directly compares Baseline 1 against Baseline 0.
"""

import json
import sys
import time
from pathlib import Path
from typing import Dict, Set, List, Any
import duckdb

from normalize import (
    duckdb_clean_expr_v0,
    duckdb_clean_name_v1,
    duckdb_clean_addr_v1,
)
from evaluate import evaluate_macro_f05

DATA_DIR = Path("dataset/train")
OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def run_baseline_0():
    print("=" * 70)
    print("RUNNING BASELINE 0: Basic Normalization + Exact Matching")
    print("=" * 70)
    start_total = time.time()

    con = duckdb.connect()
    con.execute("PRAGMA threads=4;")

    name_clean = duckdb_clean_expr_v0("business_name")
    addr_clean = duckdb_clean_expr_v0("business_address")

    con.execute(f"""
        CREATE OR REPLACE TABLE s1 AS
        SELECT entity_id, business_name, business_address, country,
               {name_clean} AS norm_name, {addr_clean} AS norm_addr
        FROM read_csv('{DATA_DIR / "train_source1.tsv"}', delim='\\t', header=True, all_varchar=True);
    """)

    con.execute(f"""
        CREATE OR REPLACE TABLE targets AS
        SELECT entity_id, business_name, business_address, country,
               {name_clean} AS norm_name, {addr_clean} AS norm_addr
        FROM read_csv('{DATA_DIR / "train_source2.tsv"}', delim='\\t', header=True, all_varchar=True)
        UNION ALL
        SELECT entity_id, business_name, business_address, country,
               {name_clean} AS norm_name, {addr_clean} AS norm_addr
        FROM read_csv('{DATA_DIR / "train_source3.tsv"}', delim='\\t', header=True, all_varchar=True);
    """)

    con.execute("""
        CREATE OR REPLACE TABLE predicted_matches AS
        SELECT DISTINCT s1.entity_id AS s1_id, t.entity_id AS cand_id
        FROM s1
        INNER JOIN targets t
            ON s1.country = t.country
           AND s1.norm_name = t.norm_name
           AND s1.norm_addr = t.norm_addr
        WHERE s1.norm_name != '' AND s1.norm_addr != '';
    """)

    gt_rows = con.execute(f"""
        SELECT source1_entity_id, COALESCE(matched_entity_ids, '') AS matched_ids
        FROM read_csv('{DATA_DIR / "train_ground_truth.tsv"}', delim='\\t', header=True, all_varchar=True);
    """).fetchall()

    ground_truth: Dict[str, Set[str]] = {}
    for s1_id, matched_str in gt_rows:
        matched_str = matched_str.strip()
        ground_truth[s1_id] = set(x.strip() for x in matched_str.split(",") if x.strip()) if matched_str else set()

    pred_rows = con.execute("SELECT s1_id, cand_id FROM predicted_matches").fetchall()
    predictions: Dict[str, Set[str]] = {}
    for s1_id, cand_id in pred_rows:
        predictions.setdefault(s1_id, set()).add(cand_id)

    metrics = evaluate_macro_f05(ground_truth, predictions)
    report = {
        "benchmark": "Baseline 0: Basic Normalization + Exact Matching",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_elapsed_seconds": round(time.time() - start_total, 2),
        "metrics": metrics,
    }
    report_path = OUTPUT_DIR / "baseline_exact_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return report


def run_baseline_1():
    print("=" * 70)
    print("RUNNING BASELINE 1: Improved Deterministic Normalization + Exact Matching")
    print("=" * 70)
    start_total = time.time()

    con = duckdb.connect()
    con.execute("PRAGMA threads=4;")

    name_clean = duckdb_clean_name_v1("business_name")
    addr_clean = duckdb_clean_addr_v1("business_address")

    # 1. Normalize Source 1
    print("\n[1/5] Normalizing Source 1 with Baseline 1 rules...")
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

    # 2. Normalize Target Sources (S2 & S3)
    print("\n[2/5] Normalizing Target Sources (S2 & S3) with Baseline 1 rules...")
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
    print(f"Loaded and normalized {target_count:,} Target records in {time.time() - t0:.2f}s")

    # 3. Exact Matching
    print("\n[3/5] Performing exact join on normalized name and address within same country...")
    t0 = time.time()
    con.execute("""
        CREATE OR REPLACE TABLE predicted_matches_b1 AS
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
    b1_pairs_count = con.execute("SELECT COUNT(*) FROM predicted_matches_b1").fetchone()[0]
    print(f"Found {b1_pairs_count:,} exact matching pairs in {time.time() - t0:.2f}s")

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
        ground_truth[s1_id] = set(x.strip() for x in matched_str.split(",") if x.strip()) if matched_str else set()

    pred_rows = con.execute("SELECT s1_id, cand_id FROM predicted_matches_b1").fetchall()
    predictions_b1: Dict[str, Set[str]] = {}
    for s1_id, cand_id in pred_rows:
        predictions_b1.setdefault(s1_id, set()).add(cand_id)

    print(f"Organized ground truth ({len(ground_truth):,} entities) and predictions ({len(predictions_b1):,} entities) in {time.time() - t0:.2f}s")

    # 5. Evaluate Metrics
    print("\n[5/5] Computing official challenge metrics for Baseline 1...")
    t0 = time.time()
    metrics_b1 = evaluate_macro_f05(ground_truth, predictions_b1)
    print(f"Evaluated in {time.time() - t0:.2f}s")

    # 6. Comparative Analysis against Baseline 0
    b0_report_path = OUTPUT_DIR / "baseline_exact_report.json"
    if b0_report_path.exists():
        with open(b0_report_path, "r", encoding="utf-8") as f:
            b0_data = json.load(f)
            metrics_b0 = b0_data["metrics"]
    else:
        print("Baseline 0 report not found; running Baseline 0 first...")
        b0_data = run_baseline_0()
        metrics_b0 = b0_data["metrics"]

    # Comparative analysis using DuckDB
    con.execute("""
        CREATE OR REPLACE TABLE exploded_gt AS
        SELECT source1_entity_id AS s1_id, TRIM(cand_id) AS cand_id
        FROM (
            SELECT source1_entity_id, unnest(string_split(matched_entity_ids, ',')) AS cand_id
            FROM read_csv('dataset/train/train_ground_truth.tsv', delim='\\t', header=True, all_varchar=True)
            WHERE matched_entity_ids IS NOT NULL AND TRIM(matched_entity_ids) != ''
        );
    """)

    # Baseline 0 predictions table for comparison
    name_clean_b0 = duckdb_clean_expr_v0("business_name")
    addr_clean_b0 = duckdb_clean_expr_v0("business_address")
    con.execute(f"""
        CREATE OR REPLACE TABLE predicted_matches_b0 AS
        SELECT DISTINCT s1.entity_id AS s1_id, t.entity_id AS cand_id
        FROM (
            SELECT entity_id, country, {name_clean_b0} AS norm_name, {addr_clean_b0} AS norm_addr
            FROM read_csv('{DATA_DIR / "train_source1.tsv"}', delim='\\t', header=True, all_varchar=True)
        ) s1
        INNER JOIN (
            SELECT entity_id, country, {name_clean_b0} AS norm_name, {addr_clean_b0} AS norm_addr
            FROM read_csv('{DATA_DIR / "train_source2.tsv"}', delim='\\t', header=True, all_varchar=True)
            UNION ALL
            SELECT entity_id, country, {name_clean_b0} AS norm_name, {addr_clean_b0} AS norm_addr
            FROM read_csv('{DATA_DIR / "train_source3.tsv"}', delim='\\t', header=True, all_varchar=True)
        ) t
            ON s1.country = t.country
           AND s1.norm_name = t.norm_name
           AND s1.norm_addr = t.norm_addr
        WHERE s1.norm_name != '' AND s1.norm_addr != '';
    """)

    # Newly recovered true positives (in B1 and in GT, but NOT in B0)
    con.execute("""
        CREATE OR REPLACE TABLE newly_recovered_tp AS
        SELECT b1.s1_id, b1.cand_id
        FROM predicted_matches_b1 b1
        INNER JOIN exploded_gt gt ON b1.s1_id = gt.s1_id AND b1.cand_id = gt.cand_id
        LEFT JOIN predicted_matches_b0 b0 ON b1.s1_id = b0.s1_id AND b1.cand_id = b0.cand_id
        WHERE b0.cand_id IS NULL;
    """)
    new_tp_count = con.execute("SELECT COUNT(*) FROM newly_recovered_tp").fetchone()[0]

    # Newly created false positives (in B1 and NOT in GT, but NOT in B0)
    con.execute("""
        CREATE OR REPLACE TABLE newly_created_fp AS
        SELECT b1.s1_id, b1.cand_id
        FROM predicted_matches_b1 b1
        LEFT JOIN exploded_gt gt ON b1.s1_id = gt.s1_id AND b1.cand_id = gt.cand_id
        LEFT JOIN predicted_matches_b0 b0 ON b1.s1_id = b0.s1_id AND b1.cand_id = b0.cand_id
        WHERE gt.cand_id IS NULL AND b0.cand_id IS NULL;
    """)
    new_fp_count = con.execute("SELECT COUNT(*) FROM newly_created_fp").fetchone()[0]

    # Sample newly recovered TP
    new_tp_samples = con.execute("""
        SELECT 
            r.s1_id, r.cand_id,
            s1.business_name AS s1_name, s1.business_address AS s1_addr, s1.country,
            t.business_name AS cand_name, t.business_address AS cand_addr
        FROM newly_recovered_tp r
        INNER JOIN s1 ON r.s1_id = s1.entity_id
        INNER JOIN targets t ON r.cand_id = t.entity_id
        LIMIT 5;
    """).fetchall()

    # Sample newly created FP (if any)
    new_fp_samples = con.execute("""
        SELECT 
            f.s1_id, f.cand_id,
            s1.business_name AS s1_name, s1.business_address AS s1_addr, s1.country,
            t.business_name AS cand_name, t.business_address AS cand_addr
        FROM newly_created_fp f
        INNER JOIN s1 ON f.s1_id = s1.entity_id
        INNER JOIN targets t ON f.cand_id = t.entity_id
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

    report_b1 = {
        "benchmark": "Baseline 1: Improved Deterministic Normalization + Exact Matching",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_elapsed_seconds": round(time.time() - start_total, 2),
        "metrics": metrics_b1,
        "delta_vs_baseline_0": {
            "newly_recovered_true_positives": new_tp_count,
            "newly_created_false_positives": new_fp_count,
            "net_tp_gain": metrics_b1["true_positives"] - metrics_b0["true_positives"],
            "macro_f05_diff": round(metrics_b1["macro_f05"] - metrics_b0["macro_f05"], 4),
            "macro_precision_diff": round(metrics_b1["macro_precision"] - metrics_b0["macro_precision"], 4),
            "macro_recall_diff": round(metrics_b1["macro_recall"] - metrics_b0["macro_recall"], 4),
        },
        "examples": {
            "newly_recovered_true_matches": [format_sample(r) for r in new_tp_samples],
            "newly_created_false_positives": [format_sample(r) for r in new_fp_samples],
        },
    }

    report_path = OUTPUT_DIR / "baseline_normalized_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report_b1, f, indent=2)
    print(f"\nSaved Baseline 1 report to {report_path}")

    # Print Comparison Table
    runtime_b0 = b0_data.get("total_elapsed_seconds", 93.75)
    runtime_b1 = report_b1["total_elapsed_seconds"]

    print("\n" + "=" * 78)
    print("DIRECT COMPARISON: BASELINE 0 vs BASELINE 1")
    print("=" * 78)
    print(f"{'Metric':<32} {'Baseline 0':<16} {'Baseline 1':<16} {'Delta':<12}")
    print("-" * 78)
    print(f"{'Macro F0.5 (Challenge Metric)':<32} {metrics_b0['macro_f05']:<16.4f} {metrics_b1['macro_f05']:<16.4f} {metrics_b1['macro_f05'] - metrics_b0['macro_f05']:<+12.4f}")
    print(f"{'Macro Precision':<32} {metrics_b0['macro_precision']:<16.4f} {metrics_b1['macro_precision']:<16.4f} {metrics_b1['macro_precision'] - metrics_b0['macro_precision']:<+12.4f}")
    print(f"{'Macro Recall':<32} {metrics_b0['macro_recall']:<16.4f} {metrics_b1['macro_recall']:<16.4f} {metrics_b1['macro_recall'] - metrics_b0['macro_recall']:<+12.4f}")
    print(f"{'Micro Precision':<32} {metrics_b0['micro_precision']*100:<15.3f}% {metrics_b1['micro_precision']*100:<15.3f}% {(metrics_b1['micro_precision'] - metrics_b0['micro_precision'])*100:<+11.3f}%")
    print(f"{'Micro Recall':<32} {metrics_b0['micro_recall']*100:<15.3f}% {metrics_b1['micro_recall']*100:<15.3f}% {(metrics_b1['micro_recall'] - metrics_b0['micro_recall'])*100:<+11.3f}%")
    print(f"{'Micro F0.5':<32} {metrics_b0['micro_f05']:<16.4f} {metrics_b1['micro_f05']:<16.4f} {metrics_b1['micro_f05'] - metrics_b0['micro_f05']:<+12.4f}")
    print("-" * 78)
    print(f"{'Predicted Matches':<32} {metrics_b0['num_predicted_matches']:<16,d} {metrics_b1['num_predicted_matches']:<16,d} {metrics_b1['num_predicted_matches'] - metrics_b0['num_predicted_matches']:<+12,d}")
    print(f"{'True Positives (Correct)':<32} {metrics_b0['true_positives']:<16,d} {metrics_b1['true_positives']:<16,d} {metrics_b1['true_positives'] - metrics_b0['true_positives']:<+12,d}")
    fp_b0 = metrics_b0['num_predicted_matches'] - metrics_b0['true_positives']
    fp_b1 = metrics_b1['num_predicted_matches'] - metrics_b1['true_positives']
    print(f"{'False Positives (Incorrect)':<32} {fp_b0:<16,d} {fp_b1:<16,d} {fp_b1 - fp_b0:<+12,d}")
    print("-" * 78)
    print(f"{'S1 with 0 Predictions':<32} {metrics_b0['s1_zero_predictions']:<16,d} {metrics_b1['s1_zero_predictions']:<16,d} {metrics_b1['s1_zero_predictions'] - metrics_b0['s1_zero_predictions']:<+12,d}")
    print(f"{'S1 with >1 Predictions':<32} {metrics_b0['s1_multiple_predictions']:<16,d} {metrics_b1['s1_multiple_predictions']:<16,d} {metrics_b1['s1_multiple_predictions'] - metrics_b0['s1_multiple_predictions']:<+12,d}")
    print(f"{'Runtime (seconds)':<32} {runtime_b0:<16.1f} {runtime_b1:<16.1f} {runtime_b1 - runtime_b0:<+12.1f}")
    print("=" * 78)

    return report_b1


if __name__ == "__main__":
    version = sys.argv[1] if len(sys.argv) > 1 else "v1"
    if version == "v0":
        run_baseline_0()
    elif version == "v2":
        from blocking import run_blocking_baseline
        run_blocking_baseline()
    elif version == "v2.1":
        from blocking import run_blocking_baseline_2_1
        run_blocking_baseline_2_1()
    elif version == "v2.2":
        from blocking import run_blocking_baseline_2_2
        run_blocking_baseline_2_2()
    elif version in ("features", "phase5"):
        from features import generate_candidate_features_cdef
        generate_candidate_features_cdef()
    else:
        run_baseline_1()
