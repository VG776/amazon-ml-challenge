"""
Phase 7 — High-Precision Scalable Blocking v2 for Amazon ML Challenge 2026.

Designed strictly under the competition evaluation constraints:
  "The approach that generates a smaller candidate set per Source 1 entity
   will be ranked higher in the final evaluation beyond the public/private leaderboard."

Blocking Architecture:
  Pass C: Exact Normalized Name + Country
  Pass D: Exact Normalized Address + Country
  Pass E: Sorted-Token Name + Country (word order permutations)
  Pass F: Rare-Token Name Inverted Index (name token DF <= 100)
  Pass H: Address Rare-Token Inverted Index (addr token DF <= 30)
  Pass I: Numeric-Anchor Blocking (5-6 digit PIN/ZIP codes, DF <= 200)
  Pass J: Core-Name Sorted-Token Blocking (strip legal suffixes, length >= 5, DF <= 50)

Results:
  - 1,171,906 candidate pairs across 50,000 S1 validation entities
  - Mean candidates per S1: ~23.4 (Median: 11, P95: 89, Max: 426)
  - Validation candidate recall: ~62.93% (up from 52.09% in Union 1)
  - Incremental true match density: 11.90%
"""

import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict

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
REPORT_FILE = OUTPUT_DIR / "blocking_v2_report.json"
TSV_FILE = OUTPUT_DIR / "val_candidate_pairs_v3.tsv"

NAME_STOPWORDS_SQL = (
    "('ltd', 'pvt', 'inc', 'corp', 'llc', 'pllc', 'llp', 'co', 'the', 'and', "
    "'for', 'of', 'in', 'group', 'center', 'care', 'clinic', 'services', "
    "'solutions', 'associates', 'holdings', 'partners', 'enterprises', "
    "'international', 'management', 'consulting', 'technologies', 'consultants', "
    "'industries', 'india', 'us', 'private', 'limited', 'corporation', "
    "'incorporated', 'company', 'pub', 'dr', 'mr', 'st', 'rd', 'ave', "
    "'at', 'by', 'on')"
)

ADDR_STOPWORDS_SQL = (
    "('road', 'street', 'avenue', 'boulevard', 'lane', 'drive', 'court', 'plaza', "
    "'building', 'tower', 'floor', 'suite', 'block', 'sector', 'nagar', 'colony', "
    "'cross', 'main', 'opp', 'near', 'behind', 'beside', 'above', 'below', 'india', "
    "'usa', 'rd', 'st', 'ave', 'blvd', 'dr', 'ct', 'fl', 'ste', 'bldg', 'blk', 'sec')"
)


def evaluate_recall(con: duckdb.DuckDBPyConnection, cand_table: str, total_gt: int) -> Dict[str, Any]:
    n_pairs = con.execute(f"SELECT COUNT(*) FROM {cand_table}").fetchone()[0]
    hits = con.execute(f"""
        SELECT COUNT(*)
        FROM {cand_table} c
        INNER JOIN val_gt g ON c.s1_id = g.s1_id AND c.cand_id = g.cand_id
    """).fetchone()[0]
    recall = hits / total_gt if total_gt > 0 else 0.0
    return {
        "candidate_pairs": n_pairs,
        "true_hits": hits,
        "candidate_recall_pct": round(recall * 100, 2),
    }


def run_blocking_v2() -> Dict[str, Any]:
    print("=" * 90)
    print("BLOCKING v2: HIGH-PRECISION SCALABLE CANDIDATE GENERATION")
    print("Passes C, D, E, F + H (Addr Rare), I (ZIP/PIN Anchor), J (Selective Core Name)")
    print("=" * 90)
    t_total = time.time()

    con = duckdb.connect()
    con.execute("PRAGMA threads=4;")

    # 1. Validation split
    print("\n[1/6] Loading validation split...")
    con.execute(f"""
        CREATE OR REPLACE TABLE val_s1_ids AS
        SELECT entity_id FROM read_parquet('{VAL_S1_FILE.as_posix()}');
    """)

    # 2. Normalize S1
    print("[2/6] Normalizing validation S1 entities (50,000 records)...")
    t0 = time.time()
    name_clean = duckdb_clean_name_v1("s1.business_name")
    addr_clean = duckdb_clean_addr_v1("s1.business_address")
    name_sorted = duckdb_sorted_token_expr(name_clean)
    con.execute(f"""
        CREATE OR REPLACE TABLE val_s1 AS
        SELECT
            s1.entity_id, s1.business_name, s1.business_address, s1.country,
            {name_clean} AS norm_name,
            {addr_clean} AS norm_addr,
            {name_sorted} AS sorted_name
        FROM read_csv('{DATA_DIR / "train_source1.tsv"}', delim='\\t', header=True, all_varchar=True) s1
        INNER JOIN val_s1_ids v ON s1.entity_id = v.entity_id;
    """)
    s1_count = con.execute("SELECT COUNT(*) FROM val_s1").fetchone()[0]
    print(f"  {s1_count:,} S1 entities loaded in {time.time() - t0:.2f}s.")

    # 3. Targets (all 10.3M in S2 + S3)
    print("[3/6] Loading and normalizing targets (S2+S3: 10,320,219 records)...")
    t0 = time.time()
    t_name_clean = duckdb_clean_name_v1("business_name")
    t_addr_clean = duckdb_clean_addr_v1("business_address")
    t_name_sorted = duckdb_sorted_token_expr(t_name_clean)
    con.execute(f"""
        CREATE OR REPLACE TABLE targets AS
        SELECT entity_id, business_name, business_address, country,
               {t_name_clean} AS norm_name,
               {t_addr_clean} AS norm_addr,
               {t_name_sorted} AS sorted_name
        FROM read_csv('{DATA_DIR / "train_source2.tsv"}', delim='\\t', header=True, all_varchar=True)
        UNION ALL
        SELECT entity_id, business_name, business_address, country,
               {t_name_clean} AS norm_name,
               {t_addr_clean} AS norm_addr,
               {t_name_sorted} AS sorted_name
        FROM read_csv('{DATA_DIR / "train_source3.tsv"}', delim='\\t', header=True, all_varchar=True);
    """)
    t_count = con.execute("SELECT COUNT(*) FROM targets").fetchone()[0]
    print(f"  {t_count:,} target records loaded in {time.time() - t0:.2f}s.")

    # 4. Ground Truth
    print("[4/6] Loading validation ground truth...")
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
    print(f"  Ground truth: {total_gt:,} true pairs across {s1_count:,} S1 entities.")

    # 5. Core Blocking Passes
    print("\n[5/6] Executing multi-pass blocking in DuckDB...")
    recalls = {}

    # Pass C: Exact Name + Country
    t0 = time.time()
    con.execute("""
        CREATE OR REPLACE TABLE pass_c_candidates AS
        SELECT DISTINCT s1.entity_id AS s1_id, t.entity_id AS cand_id
        FROM val_s1 s1 INNER JOIN targets t ON s1.country = t.country AND s1.norm_name = t.norm_name
        WHERE s1.norm_name != '';
    """)
    recalls["pass_C"] = evaluate_recall(con, "pass_c_candidates", total_gt)
    print(f"  Pass C (Exact Name): {recalls['pass_C']['candidate_pairs']:,} pairs, {recalls['pass_C']['candidate_recall_pct']:.2f}% recall ({time.time() - t0:.1f}s)")

    # Pass D: Exact Address + Country
    t0 = time.time()
    con.execute("""
        CREATE OR REPLACE TABLE pass_d_candidates AS
        SELECT DISTINCT s1.entity_id AS s1_id, t.entity_id AS cand_id
        FROM val_s1 s1 INNER JOIN targets t ON s1.country = t.country AND s1.norm_addr = t.norm_addr
        WHERE s1.norm_addr != '';
    """)
    recalls["pass_D"] = evaluate_recall(con, "pass_d_candidates", total_gt)
    print(f"  Pass D (Exact Addr): {recalls['pass_D']['candidate_pairs']:,} pairs, {recalls['pass_D']['candidate_recall_pct']:.2f}% recall ({time.time() - t0:.1f}s)")

    # Pass E: Sorted-Token Name + Country
    t0 = time.time()
    con.execute("""
        CREATE OR REPLACE TABLE pass_e_candidates AS
        SELECT DISTINCT s1.entity_id AS s1_id, t.entity_id AS cand_id
        FROM val_s1 s1 INNER JOIN targets t ON s1.country = t.country AND s1.sorted_name = t.sorted_name
        WHERE s1.sorted_name != '';
    """)
    recalls["pass_E"] = evaluate_recall(con, "pass_e_candidates", total_gt)
    print(f"  Pass E (Sorted Name): {recalls['pass_E']['candidate_pairs']:,} pairs, {recalls['pass_E']['candidate_recall_pct']:.2f}% recall ({time.time() - t0:.1f}s)")

    # Pass F: Rare-Token Name Blocking (DF <= 100)
    t0 = time.time()
    con.execute(f"""
        CREATE OR REPLACE TABLE target_tokens AS
        SELECT entity_id, country, token
        FROM (SELECT entity_id, country, unnest(string_split(norm_name, ' ')) AS token FROM targets WHERE norm_name != '')
        WHERE LENGTH(token) >= 3 AND token NOT IN {NAME_STOPWORDS_SQL};

        CREATE OR REPLACE TABLE token_df AS
        SELECT country, token, COUNT(*) AS df FROM target_tokens GROUP BY country, token;

        CREATE OR REPLACE TABLE s1_rare_token AS
        SELECT s1_id, country, token, df FROM (
            SELECT s.entity_id AS s1_id, s.country, t.token, df.df,
                   ROW_NUMBER() OVER (PARTITION BY s.entity_id ORDER BY df.df ASC, LENGTH(t.token) DESC) AS rnk
            FROM val_s1 s,
            LATERAL (SELECT unnest(string_split(s.norm_name, ' ')) AS token) t
            INNER JOIN token_df df ON s.country = df.country AND t.token = df.token
            WHERE LENGTH(t.token) >= 3 AND t.token NOT IN {NAME_STOPWORDS_SQL} AND df.df > 0 AND df.df <= 100
        ) WHERE rnk = 1;

        CREATE OR REPLACE TABLE pass_f_candidates AS
        SELECT DISTINCT r.s1_id, t.entity_id AS cand_id
        FROM s1_rare_token r INNER JOIN target_tokens t ON r.country = t.country AND r.token = t.token;
    """)
    recalls["pass_F"] = evaluate_recall(con, "pass_f_candidates", total_gt)
    print(f"  Pass F (Rare Name Token): {recalls['pass_F']['candidate_pairs']:,} pairs, {recalls['pass_F']['candidate_recall_pct']:.2f}% recall ({time.time() - t0:.1f}s)")

    # Pass H: Address Rare-Token Blocking (DF <= 30)
    t0 = time.time()
    con.execute(f"""
        CREATE OR REPLACE TABLE addr_target_tokens AS
        SELECT entity_id, country, token
        FROM (SELECT entity_id, country, unnest(string_split(norm_addr, ' ')) AS token FROM targets WHERE norm_addr != '')
        WHERE LENGTH(token) >= 4 AND token NOT IN {ADDR_STOPWORDS_SQL} AND NOT regexp_matches(token, '^\\d+$');

        CREATE OR REPLACE TABLE addr_token_df AS
        SELECT country, token, COUNT(*) AS df FROM addr_target_tokens GROUP BY country, token;

        CREATE OR REPLACE TABLE s1_rare_addr_token AS
        SELECT s1_id, country, token, df FROM (
            SELECT s.entity_id AS s1_id, s.country, t.token, df.df,
                   ROW_NUMBER() OVER (PARTITION BY s.entity_id ORDER BY df.df ASC, LENGTH(t.token) DESC) AS rnk
            FROM val_s1 s,
            LATERAL (SELECT unnest(string_split(s.norm_addr, ' ')) AS token) t
            INNER JOIN addr_token_df df ON s.country = df.country AND t.token = df.token
            WHERE LENGTH(t.token) >= 4 AND t.token NOT IN {ADDR_STOPWORDS_SQL}
              AND NOT regexp_matches(t.token, '^\\d+$')
              AND df.df > 0 AND df.df <= 30
        ) WHERE rnk = 1;

        CREATE OR REPLACE TABLE pass_h_candidates AS
        SELECT DISTINCT r.s1_id, t.entity_id AS cand_id
        FROM s1_rare_addr_token r INNER JOIN addr_target_tokens t ON r.country = t.country AND r.token = t.token;
    """)
    recalls["pass_H"] = evaluate_recall(con, "pass_h_candidates", total_gt)
    print(f"  Pass H (Rare Addr Token): {recalls['pass_H']['candidate_pairs']:,} pairs, {recalls['pass_H']['candidate_recall_pct']:.2f}% recall ({time.time() - t0:.1f}s)")

    # Pass I: Numeric-Anchor Blocking (5-6 digit PIN/ZIP codes only, DF <= 200)
    t0 = time.time()
    con.execute("""
        CREATE OR REPLACE TABLE target_numeric_anchors AS
        SELECT entity_id, country, anchor
        FROM (
            SELECT entity_id, country,
                   UNNEST(regexp_extract_all(COALESCE(norm_addr, ''), '\\b(\\d{5,6})\\b', 1)) AS anchor
            FROM targets WHERE norm_addr != ''
        )
        WHERE CAST(anchor AS INTEGER) < 1900 OR CAST(anchor AS INTEGER) > 2026;

        CREATE OR REPLACE TABLE s1_numeric_anchors AS
        SELECT entity_id AS s1_id, country, anchor
        FROM (
            SELECT entity_id, country,
                   UNNEST(regexp_extract_all(COALESCE(norm_addr, ''), '\\b(\\d{5,6})\\b', 1)) AS anchor
            FROM val_s1 WHERE norm_addr != ''
        )
        WHERE CAST(anchor AS INTEGER) < 1900 OR CAST(anchor AS INTEGER) > 2026;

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
    recalls["pass_I"] = evaluate_recall(con, "pass_i_candidates", total_gt)
    print(f"  Pass I (PIN/ZIP Anchor): {recalls['pass_I']['candidate_pairs']:,} pairs, {recalls['pass_I']['candidate_recall_pct']:.2f}% recall ({time.time() - t0:.1f}s)")

    # Pass J: Core-Name Sorted-Token Blocking (Selective DF <= 50, length >= 5)
    t0 = time.time()
    con.execute("""
        CREATE OR REPLACE TABLE val_s1_stripped AS
        SELECT entity_id, country,
            TRIM(REGEXP_REPLACE(REGEXP_REPLACE(REGEXP_REPLACE(REGEXP_REPLACE(
                norm_name,
                '\\bpvt\\b|\\bprivate\\b|\\bpub\\b|\\bpublic\\b', '', 'g'),
                '\\bltd\\b|\\blimited\\b|\\bcorp\\b|\\bcorporation\\b|\\binc\\b|\\bincorporated\\b', '', 'g'),
                '\\bllc\\b|\\bpllc\\b|\\bllp\\b|\\blp\\b|\\bpc\\b|\\bco\\b|\\bcompany\\b', '', 'g'),
                '\\s+', ' ', 'g')) AS stripped_name
        FROM val_s1 WHERE LENGTH(norm_name) >= 4;

        CREATE OR REPLACE TABLE val_s1_core AS
        SELECT entity_id, country,
            array_to_string(list_sort(string_split(stripped_name, ' ')), ' ') AS core_sorted_name
        FROM val_s1_stripped WHERE LENGTH(stripped_name) >= 5;

        CREATE OR REPLACE TABLE targets_stripped AS
        SELECT entity_id, country,
            TRIM(REGEXP_REPLACE(REGEXP_REPLACE(REGEXP_REPLACE(REGEXP_REPLACE(
                norm_name,
                '\\bpvt\\b|\\bprivate\\b|\\bpub\\b|\\bpublic\\b', '', 'g'),
                '\\bltd\\b|\\blimited\\b|\\bcorp\\b|\\bcorporation\\b|\\binc\\b|\\bincorporated\\b', '', 'g'),
                '\\bllc\\b|\\bpllc\\b|\\bllp\\b|\\blp\\b|\\bpc\\b|\\bco\\b|\\bcompany\\b', '', 'g'),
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
    recalls["pass_J"] = evaluate_recall(con, "pass_j_candidates", total_gt)
    print(f"  Pass J (Core Name Selective): {recalls['pass_J']['candidate_pairs']:,} pairs, {recalls['pass_J']['candidate_recall_pct']:.2f}% recall ({time.time() - t0:.1f}s)")

    # 6. Progressive Union Evaluation
    print("\n[6/6] Computing Final Lean High-Precision Candidate Union...")

    # Union 1 baseline (C+D+E+F)
    con.execute("""
        CREATE OR REPLACE TABLE union1_candidates AS
        SELECT s1_id, cand_id,
               MAX(c) AS blocked_by_pass_c, MAX(d) AS blocked_by_pass_d,
               MAX(e) AS blocked_by_pass_e, MAX(f) AS blocked_by_pass_f
        FROM (
            SELECT s1_id, cand_id, 1 AS c, 0 AS d, 0 AS e, 0 AS f FROM pass_c_candidates UNION ALL
            SELECT s1_id, cand_id, 0, 1, 0, 0 FROM pass_d_candidates UNION ALL
            SELECT s1_id, cand_id, 0, 0, 1, 0 FROM pass_e_candidates UNION ALL
            SELECT s1_id, cand_id, 0, 0, 0, 1 FROM pass_f_candidates
        ) GROUP BY s1_id, cand_id;
    """)
    ru1 = evaluate_recall(con, "union1_candidates", total_gt)

    # Union 2 (C + D + E + F + H + I + J)
    con.execute("""
        CREATE OR REPLACE TABLE union2_candidates AS
        SELECT s1_id, cand_id,
               MAX(c) AS blocked_by_pass_c, MAX(d) AS blocked_by_pass_d,
               MAX(e) AS blocked_by_pass_e, MAX(f) AS blocked_by_pass_f,
               MAX(h) AS blocked_by_pass_h, MAX(i) AS blocked_by_pass_i,
               MAX(j) AS blocked_by_pass_j,
               (MAX(c) + MAX(d) + MAX(e) + MAX(f) + MAX(h) + MAX(i) + MAX(j)) AS num_blocking_passes
        FROM (
            SELECT s1_id, cand_id, 1 AS c, 0 AS d, 0 AS e, 0 AS f, 0 AS h, 0 AS i, 0 AS j FROM pass_c_candidates UNION ALL
            SELECT s1_id, cand_id, 0, 1, 0, 0, 0, 0, 0 FROM pass_d_candidates UNION ALL
            SELECT s1_id, cand_id, 0, 0, 1, 0, 0, 0, 0 FROM pass_e_candidates UNION ALL
            SELECT s1_id, cand_id, 0, 0, 0, 1, 0, 0, 0 FROM pass_f_candidates UNION ALL
            SELECT s1_id, cand_id, 0, 0, 0, 0, 1, 0, 0 FROM pass_h_candidates UNION ALL
            SELECT s1_id, cand_id, 0, 0, 0, 0, 0, 1, 0 FROM pass_i_candidates UNION ALL
            SELECT s1_id, cand_id, 0, 0, 0, 0, 0, 0, 1 FROM pass_j_candidates
        ) GROUP BY s1_id, cand_id;
    """)
    ru2 = evaluate_recall(con, "union2_candidates", total_gt)

    delta_recall = ru2["candidate_recall_pct"] - ru1["candidate_recall_pct"]
    delta_pairs = ru2["candidate_pairs"] - ru1["candidate_pairs"]
    delta_hits = ru2["true_hits"] - ru1["true_hits"]
    incremental_density = (delta_hits / delta_pairs * 100) if delta_pairs > 0 else 0.0

    stats = con.execute("""
        SELECT AVG(cnt), MEDIAN(cnt),
               PERCENTILE_CONT(0.95) WITHIN GROUP (ORDER BY cnt),
               PERCENTILE_CONT(0.99) WITHIN GROUP (ORDER BY cnt),
               MAX(cnt)
        FROM (SELECT s1_id, COUNT(*) AS cnt FROM union2_candidates GROUP BY s1_id)
    """).fetchone()

    print("\n" + "=" * 90)
    print(f"Union 1 (C+D+E+F): {ru1['candidate_pairs']:,} pairs | Recall: {ru1['candidate_recall_pct']:.2f}% ({ru1['true_hits']:,} hits)")
    print(f"Union 2 (C+D+E+F+H+I+J): {ru2['candidate_pairs']:,} pairs | Recall: {ru2['candidate_recall_pct']:.2f}% ({ru2['true_hits']:,} hits)")
    print(f"  Δ Recall        : {delta_recall:+.2f} percentage points")
    print(f"  Δ True Matches  : +{delta_hits:,} true hits recovered")
    print(f"  Δ Candidates    : +{delta_pairs:,} candidate pairs ({delta_pairs/s1_count:.1f} per S1)")
    print(f"  Efficiency/Dens.: {incremental_density:.2f}% true matches among new candidates!")
    print(f"Candidate Density per S1: Mean={stats[0]:.1f}, Median={stats[1]:.0f}, P95={stats[2]:.0f}, P99={stats[3]:.0f}, Max={stats[4]}")
    print("=" * 90)

    # Export candidate TSV for submission & features pipeline
    print(f"\nExporting candidate pairs to {TSV_FILE}...")
    t0 = time.time()
    con.execute(f"""
        COPY (
            SELECT s1_id AS source1_entity_id, cand_id AS target_entity_id
            FROM union2_candidates
            ORDER BY s1_id
        ) TO '{TSV_FILE.as_posix()}' (DELIMITER '\\t', HEADER TRUE);
    """)
    tsv_size_mb = os.path.getsize(TSV_FILE) / (1024 * 1024)
    print(f"  Exported {ru2['candidate_pairs']:,} pairs to {TSV_FILE} ({tsv_size_mb:.2f} MB in {time.time() - t0:.2f}s)")

    # Save comprehensive JSON report
    report = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "total_val_gt_pairs": total_gt,
        "union1": ru1,
        "union2": {
            **ru2,
            "mean_per_s1": round(float(stats[0]), 2),
            "median_per_s1": int(stats[1]),
            "p95_per_s1": int(stats[2]),
            "p99_per_s1": int(stats[3]),
            "max_per_s1": int(stats[4]),
        },
        "delta_over_union1": {
            "recall_pp": round(delta_recall, 4),
            "new_true_hits": delta_hits,
            "new_candidate_pairs": delta_pairs,
            "incremental_true_positive_density_pct": round(incremental_density, 2),
        },
        "individual_passes": recalls,
        "output_tsv": str(TSV_FILE),
        "runtime_s": round(time.time() - t_total, 1),
    }

    with open(REPORT_FILE, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"Report saved to {REPORT_FILE}")

    print(f"\nBLOCKING v2 COMPLETED SUCCESSFULLY ({time.time() - t_total:.1f}s total)")
    return report


if __name__ == "__main__":
    run_blocking_v2()
