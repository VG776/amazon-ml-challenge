import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import time
import duckdb
from src.normalize import register_duckdb_unidecode, duckdb_clean_name_v4, duckdb_clean_addr_v4

con = duckdb.connect()
register_duckdb_unidecode(con)

print("Testing Pass H relaxation and Pass V flexible...")
ADDR_STOPWORDS_SQL = (
    "('road', 'street', 'avenue', 'boulevard', 'lane', 'drive', 'court', 'plaza', "
    "'building', 'tower', 'floor', 'suite', 'block', 'sector', 'nagar', 'colony', "
    "'cross', 'main', 'opp', 'near', 'behind', 'beside', 'above', 'below', 'india', "
    "'usa', 'rd', 'st', 'ave', 'blvd', 'dr', 'ct', 'fl', 'ste', 'bldg', 'blk', 'sec', "
    "'rue', 'chemin', 'place', 'allee', 'impasse', 'passage', 'quartier', 'pl', 'sq', "
    "'apt', 'unit', 'flat', 'shop', 'lot', 'house', 'no', 'plot')"
)

# Load S1
con.execute(f"""
    CREATE TABLE val_s1 AS
    SELECT s1.entity_id, s1.country, {duckdb_clean_addr_v4('s1.business_address')} as norm_addr
    FROM 'dataset/train/train_source1.tsv' s1
    INNER JOIN 'configs/val_s1_ids.parquet' v ON s1.entity_id = v.entity_id;
""")

# Load Targets
con.execute(f"""
    CREATE TABLE targets AS
    SELECT entity_id, country, {duckdb_clean_addr_v4('business_address')} as norm_addr
    FROM (
        SELECT entity_id, country, business_address FROM 'dataset/train/train_source2.tsv'
        UNION ALL
        SELECT entity_id, country, business_address FROM 'dataset/train/train_source3.tsv'
    );
""")

# Load GT
con.execute("""
    CREATE TABLE val_gt AS
    WITH exploded AS (
        SELECT gt.source1_entity_id AS s1_id, UNNEST(STR_SPLIT(gt.matched_entity_ids, ',')) AS cand_id
        FROM 'dataset/train/train_ground_truth.tsv' gt
        INNER JOIN 'configs/val_s1_ids.parquet' v ON gt.source1_entity_id = v.entity_id
        WHERE gt.matched_entity_ids IS NOT NULL AND gt.matched_entity_ids != ''
    )
    SELECT DISTINCT s1_id, cand_id FROM exploded;
""")
total_gt = con.execute("SELECT COUNT(*) FROM val_gt").fetchone()[0]
print(f"Total GT: {total_gt}")

# Target addr tokens
con.execute(f"""
    CREATE TABLE addr_target_tokens AS
    SELECT entity_id, country, token
    FROM (SELECT entity_id, country, unnest(string_split(norm_addr, ' ')) AS token FROM targets WHERE norm_addr != '')
    WHERE LENGTH(token) >= 4 AND token NOT IN {ADDR_STOPWORDS_SQL} AND NOT regexp_matches(token, '^\\d+$');

    CREATE TABLE addr_token_df AS
    SELECT country, token, COUNT(*) AS df FROM addr_target_tokens GROUP BY country, token;
""")

# Test Pass H with df <= 50
con.execute(f"""
    CREATE TABLE s1_rare_addr_token_50 AS
    SELECT s1_id, country, token, df FROM (
        SELECT s.entity_id AS s1_id, s.country, t.token, df.df,
               ROW_NUMBER() OVER (PARTITION BY s.entity_id ORDER BY df.df ASC, LENGTH(t.token) DESC) AS rnk
        FROM val_s1 s,
        LATERAL (SELECT unnest(string_split(s.norm_addr, ' ')) AS token) t
        INNER JOIN addr_token_df df ON s.country = df.country AND t.token = df.token
        WHERE LENGTH(t.token) >= 4 AND t.token NOT IN {ADDR_STOPWORDS_SQL} AND NOT regexp_matches(t.token, '^\\d+$')
          AND df.df > 0 AND df.df <= 50
    ) WHERE rnk = 1;

    CREATE TABLE pass_h_50_candidates AS
    SELECT DISTINCT r.s1_id, t.entity_id AS cand_id
    FROM s1_rare_addr_token_50 r INNER JOIN addr_target_tokens t ON r.country = t.country AND r.token = t.token;
""")

h50_pairs = con.execute("SELECT COUNT(*) FROM pass_h_50_candidates").fetchone()[0]
h50_hits = con.execute("SELECT COUNT(*) FROM pass_h_50_candidates c INNER JOIN val_gt g ON c.s1_id = g.s1_id AND c.cand_id = g.cand_id").fetchone()[0]
print(f"Pass H (df <= 50): {h50_pairs:,} pairs | Hits: {h50_hits:,} ({h50_hits/total_gt*100:.2f}%) | Density: {h50_hits/h50_pairs*100:.2f}%")

# Let's check incremental over existing candidates
con.execute("""
    CREATE TABLE existing_cands AS
    SELECT source1_entity_id as s1_id, target_entity_id as cand_id
    FROM 'outputs/val_candidate_pairs_v5.tsv';
""")
ex_hits = con.execute("SELECT COUNT(*) FROM existing_cands c INNER JOIN val_gt g ON c.s1_id = g.s1_id AND c.cand_id = g.cand_id").fetchone()[0]
print(f"Existing candidates: Hits: {ex_hits:,} ({ex_hits/total_gt*100:.2f}%)")

con.execute("""
    CREATE TABLE new_from_h50 AS
    SELECT DISTINCT c.s1_id, c.cand_id
    FROM pass_h_50_candidates c
    WHERE NOT EXISTS (SELECT 1 FROM existing_cands e WHERE e.s1_id = c.s1_id AND e.cand_id = c.cand_id);
""")
new_pairs = con.execute("SELECT COUNT(*) FROM new_from_h50").fetchone()[0]
new_hits = con.execute("SELECT COUNT(*) FROM new_from_h50 c INNER JOIN val_gt g ON c.s1_id = g.s1_id AND c.cand_id = g.cand_id").fetchone()[0]
print(f"Net new from Pass H (df <= 50): {new_pairs:,} pairs | New Hits: {new_hits:,} | Density: {new_hits/new_pairs*100:.2f}% if new_pairs > 0")
