"""
Dataset Audit Script for Amazon ML Challenge 2026 - Business Entity Resolution.
Inspects raw training and test datasets:
- Schema, dtypes, missingness
- Unique counts, exact duplicate rates
- Country distributions (including train vs test distribution)
- String length profiles (name, address)
- Ground truth structure and match cardinality (S1 -> S2, S3)
- Ground truth integrity (foreign key validation against S2/S3)
Outputs JSON and Markdown audit reports to outputs/.
"""

import json
import os
import time
from pathlib import Path
import duckdb

DATA_DIR = Path("dataset")
OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def get_connection():
    con = duckdb.connect()
    # Allocate reasonable memory and threads
    con.execute("PRAGMA threads=4;")
    return con


def audit_table(con, tsv_path: Path, table_name: str, is_ground_truth: bool = False):
    print(f"\n{'='*60}")
    print(f"Auditing: {table_name} ({tsv_path})")
    print(f"{'='*60}")
    start_time = time.time()

    # Create view over TSV
    con.execute(f"""
        CREATE OR REPLACE VIEW {table_name} AS 
        SELECT * FROM read_csv('{tsv_path.as_posix()}', delim='\\t', header=True, all_varchar=True);
    """)

    # Get row count and columns
    col_info = con.execute(f"DESCRIBE {table_name}").fetchall()
    columns = [col[0] for col in col_info]
    total_rows = con.execute(f"SELECT COUNT(*) FROM {table_name}").fetchone()[0]
    print(f"Total Rows: {total_rows:,} | Columns: {columns}")

    result = {
        "file": str(tsv_path),
        "total_rows": total_rows,
        "columns": columns,
        "missing_counts": {},
        "unique_counts": {},
    }

    # Missing counts
    missing_queries = [f"COUNT(*) - COUNT({c}) AS {c}_nulls" for c in columns]
    missing_row = con.execute(f"SELECT {', '.join(missing_queries)} FROM {table_name}").fetchone()
    for col, null_cnt in zip(columns, missing_row):
        pct = (null_cnt / total_rows * 100) if total_rows > 0 else 0
        result["missing_counts"][col] = {"count": null_cnt, "percentage": round(pct, 4)}

    # If it's ground truth, handle GT-specific audit
    if is_ground_truth:
        s1_distinct = con.execute(f"SELECT COUNT(DISTINCT source1_entity_id) FROM {table_name}").fetchone()[0]
        empty_matches = con.execute(f"""
            SELECT COUNT(*) FROM {table_name} 
            WHERE matched_entity_ids IS NULL OR TRIM(matched_entity_ids) = ''
        """).fetchone()[0]

        result["unique_counts"]["source1_entity_id"] = s1_distinct
        result["singletons_count"] = empty_matches
        result["singletons_percentage"] = round(empty_matches / total_rows * 100, 2)
        result["entities_with_matches"] = total_rows - empty_matches

        # Cardinality of matches
        match_stats = con.execute(f"""
            WITH split_matches AS (
                SELECT 
                    source1_entity_id,
                    CASE 
                        WHEN matched_entity_ids IS NULL OR TRIM(matched_entity_ids) = '' THEN 0
                        ELSE len(string_split(matched_entity_ids, ','))
                    END AS num_matches
                FROM {table_name}
            )
            SELECT 
                AVG(num_matches),
                MIN(num_matches),
                QUANTILE_CONT(num_matches, 0.5),
                QUANTILE_CONT(num_matches, 0.95),
                MAX(num_matches),
                SUM(num_matches)
            FROM split_matches;
        """).fetchone()

        result["match_cardinality"] = {
            "mean": round(float(match_stats[0]), 3),
            "min": int(match_stats[1]),
            "median": round(float(match_stats[2]), 1),
            "p95": round(float(match_stats[3]), 1),
            "max": int(match_stats[4]),
            "total_positive_pairs": int(match_stats[5]),
        }

        # Breakdown by source prefix
        source_breakdown = con.execute(f"""
            WITH exploded AS (
                SELECT unnest(string_split(matched_entity_ids, ',')) AS cand_id
                FROM {table_name}
                WHERE matched_entity_ids IS NOT NULL AND TRIM(matched_entity_ids) != ''
            )
            SELECT 
                SPLIT_PART(cand_id, '-', 1) AS src_prefix,
                COUNT(*) AS cnt
            FROM exploded
            GROUP BY src_prefix
            ORDER BY cnt DESC;
        """).fetchall()

        result["matches_by_target_source"] = {row[0]: row[1] for row in source_breakdown}

        print(f"Ground Truth Audit Finished in {time.time() - start_time:.2f}s")
        return result

    # Regular Source files (entity_id, business_name, business_address, country)
    # Distinct counts
    distinct_queries = [f"COUNT(DISTINCT {c}) AS {c}_distinct" for c in columns]
    distinct_row = con.execute(f"SELECT {', '.join(distinct_queries)} FROM {table_name}").fetchone()
    for col, dist_cnt in zip(columns, distinct_row):
        result["unique_counts"][col] = dist_cnt

    # Exact duplicates check
    exact_row_dupes = con.execute(f"""
        SELECT COUNT(*) FROM (
            SELECT business_name, business_address, country, COUNT(*) as c
            FROM {table_name}
            GROUP BY business_name, business_address, country
            HAVING COUNT(*) > 1
        )
    """).fetchone()[0]
    result["exact_attribute_duplicates_groups"] = exact_row_dupes

    # Country distribution
    country_dist = con.execute(f"""
        SELECT 
            COALESCE(country, 'NULL') AS country, 
            COUNT(*) AS cnt,
            ROUND(COUNT(*) * 100.0 / {total_rows}, 2) AS pct
        FROM {table_name}
        GROUP BY country
        ORDER BY cnt DESC;
    """).fetchall()
    result["country_distribution"] = {
        row[0]: {"count": row[1], "pct": float(row[2])} for row in country_dist
    }

    # Length stats for name and address
    length_stats = con.execute(f"""
        SELECT 
            AVG(LENGTH(COALESCE(business_name, ''))),
            MIN(LENGTH(COALESCE(business_name, ''))),
            QUANTILE_CONT(LENGTH(COALESCE(business_name, '')), 0.5),
            QUANTILE_CONT(LENGTH(COALESCE(business_name, '')), 0.95),
            MAX(LENGTH(COALESCE(business_name, ''))),
            AVG(LENGTH(COALESCE(business_address, ''))),
            MIN(LENGTH(COALESCE(business_address, ''))),
            QUANTILE_CONT(LENGTH(COALESCE(business_address, '')), 0.5),
            QUANTILE_CONT(LENGTH(COALESCE(business_address, '')), 0.95),
            MAX(LENGTH(COALESCE(business_address, '')))
        FROM {table_name}
    """).fetchone()

    result["name_length_stats"] = {
        "mean": round(float(length_stats[0]), 1),
        "min": int(length_stats[1]),
        "median": round(float(length_stats[2]), 1),
        "p95": round(float(length_stats[3]), 1),
        "max": int(length_stats[4]),
    }
    result["address_length_stats"] = {
        "mean": round(float(length_stats[5]), 1),
        "min": int(length_stats[6]),
        "median": round(float(length_stats[7]), 1),
        "p95": round(float(length_stats[8]), 1),
        "max": int(length_stats[9]),
    }

    # Sample rows for formatting inspection
    samples = con.execute(f"SELECT * FROM {table_name} LIMIT 3").fetchall()
    result["samples"] = [dict(zip(columns, s)) for s in samples]

    print(f"Table {table_name} Audited in {time.time() - start_time:.2f}s")
    return result


def audit_integrity(con):
    print("\nAuditing Ground Truth Foreign Key Integrity...")
    start_time = time.time()
    # Check if all matched IDs exist in train_source2 or train_source3
    con.execute("""
        CREATE OR REPLACE VIEW all_target_entities AS
        SELECT entity_id FROM train_source2
        UNION ALL
        SELECT entity_id FROM train_source3;
    """)

    con.execute("""
        CREATE OR REPLACE VIEW exploded_gt AS
        SELECT 
            source1_entity_id,
            TRIM(cand_id) AS matched_id
        FROM (
            SELECT source1_entity_id, unnest(string_split(matched_entity_ids, ',')) AS cand_id
            FROM train_ground_truth
            WHERE matched_entity_ids IS NOT NULL AND TRIM(matched_entity_ids) != ''
        );
    """)

    invalid_matches = con.execute("""
        SELECT COUNT(*)
        FROM exploded_gt e
        LEFT JOIN all_target_entities t ON e.matched_id = t.entity_id
        WHERE t.entity_id IS NULL;
    """).fetchone()[0]

    duplicate_in_list = con.execute("""
        SELECT COUNT(*) FROM (
            SELECT source1_entity_id, matched_id, COUNT(*)
            FROM exploded_gt
            GROUP BY source1_entity_id, matched_id
            HAVING COUNT(*) > 1
        );
    """).fetchone()[0]

    s1_not_in_s1 = con.execute("""
        SELECT COUNT(*)
        FROM train_ground_truth gt
        LEFT JOIN train_source1 s1 ON gt.source1_entity_id = s1.entity_id
        WHERE s1.entity_id IS NULL;
    """).fetchone()[0]

    print(f"Integrity check completed in {time.time() - start_time:.2f}s")
    return {
        "invalid_matched_entity_ids": invalid_matches,
        "duplicate_matched_ids_within_entity": duplicate_in_list,
        "ground_truth_s1_missing_from_source1": s1_not_in_s1,
    }


def generate_markdown_report(report_data: dict, out_md_path: Path):
    lines = []
    lines.append("# Dataset Audit & Schema Analysis Report")
    lines.append("Amazon ML Challenge 2026 — Business Entity Resolution\n")

    lines.append("## 1. Dataset Dimensions Summary")
    lines.append("| Dataset | File | Rows | Columns | Unique Entities | Duplicate Attributes Groups |")
    lines.append("|---|---|---|---|---|---|")

    for k, v in report_data.get("tables", {}).items():
        if "is_gt" in v and v["is_gt"]:
            continue
        rows = f"{v['total_rows']:,}"
        cols = ", ".join(v["columns"])
        uniq = f"{v['unique_counts'].get('entity_id', 0):,}"
        dupes = f"{v.get('exact_attribute_duplicates_groups', 0):,}"
        lines.append(f"| **{k}** | `{Path(v['file']).name}` | {rows} | {len(v['columns'])} | {uniq} | {dupes} |")

    gt = report_data["tables"].get("train_ground_truth", {})
    if gt:
        lines.append(f"| **train_ground_truth** | `train_ground_truth.tsv` | {gt['total_rows']:,} | 2 | {gt['unique_counts'].get('source1_entity_id', 0):,} S1 | N/A |")

    lines.append("\n## 2. Country Distribution (Train vs. Test)")
    lines.append("| Table | Countries & Percentages |")
    lines.append("|---|---|")
    for k, v in report_data.get("tables", {}).items():
        if "country_distribution" in v:
            dist_str = ", ".join([f"**{c}**: {d['count']:,} ({d['pct']}%)" for c, d in v["country_distribution"].items()])
            lines.append(f"| **{k}** | {dist_str} |")

    lines.append("\n## 3. Ground Truth Matching Statistics")
    if gt:
        lines.append(f"- **Total S1 Records in GT:** {gt['total_rows']:,}")
        lines.append(f"- **Singletons (0 matches):** {gt.get('singletons_count', 0):,} ({gt.get('singletons_percentage', 0)}%)")
        lines.append(f"- **Entities with ≥ 1 match:** {gt.get('entities_with_matches', 0):,} ({100 - gt.get('singletons_percentage', 0):.2f}%)")
        mc = gt.get("match_cardinality", {})
        lines.append(f"- **Total True Match Pairs:** {mc.get('total_positive_pairs', 0):,}")
        lines.append(f"- **Matches Per Entity:** Mean = {mc.get('mean')}, Median = {mc.get('median')}, P95 = {mc.get('p95')}, Max = {mc.get('max')}")
        lines.append(f"- **Matches by Target Source:** {gt.get('matches_by_target_source', {})}")

    integ = report_data.get("integrity", {})
    lines.append("\n## 4. Ground Truth Integrity & Validation")
    lines.append(f"- **Matched IDs Not in S2/S3:** {integ.get('invalid_matched_entity_ids', 0)}")
    lines.append(f"- **Duplicate IDs in Matched List:** {integ.get('duplicate_matched_ids_within_entity', 0)}")
    lines.append(f"- **S1 IDs in GT Missing from S1:** {integ.get('ground_truth_s1_missing_from_source1', 0)}")

    lines.append("\n## 5. String Length Profiling")
    lines.append("| Table | Name Length (Mean / Median / P95 / Max) | Address Length (Mean / Median / P95 / Max) |")
    lines.append("|---|---|---|")
    for k, v in report_data.get("tables", {}).items():
        if "name_length_stats" in v:
            ns = v["name_length_stats"]
            as_ = v["address_length_stats"]
            lines.append(f"| **{k}** | {ns['mean']} / {ns['median']} / {ns['p95']} / {ns['max']} | {as_['mean']} / {as_['median']} / {as_['p95']} / {as_['max']} |")

    out_md_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nMarkdown Report written to {out_md_path}")


def main():
    con = get_connection()

    tables_to_audit = [
        ("train_source1", DATA_DIR / "train" / "train_source1.tsv", False),
        ("train_source2", DATA_DIR / "train" / "train_source2.tsv", False),
        ("train_source3", DATA_DIR / "train" / "train_source3.tsv", False),
        ("train_ground_truth", DATA_DIR / "train" / "train_ground_truth.tsv", True),
        ("test_source1", DATA_DIR / "test" / "test_source1.tsv", False),
        ("test_source2", DATA_DIR / "test" / "test_source2.tsv", False),
        ("test_source3", DATA_DIR / "test" / "test_source3.tsv", False),
    ]

    report = {"tables": {}}

    for name, path, is_gt in tables_to_audit:
        if path.exists():
            table_rep = audit_table(con, path, name, is_ground_truth=is_gt)
            table_rep["is_gt"] = is_gt
            report["tables"][name] = table_rep
        else:
            print(f"Warning: File {path} not found.")

    if "train_ground_truth" in report["tables"]:
        report["integrity"] = audit_integrity(con)

    # Save JSON report
    json_path = OUTPUT_DIR / "dataset_audit_report.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"JSON Report written to {json_path}")

    # Save Markdown report
    md_path = OUTPUT_DIR / "dataset_audit_report.md"
    generate_markdown_report(report, md_path)


if __name__ == "__main__":
    main()
