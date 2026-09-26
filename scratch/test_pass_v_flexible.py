import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import time
import duckdb
from src.normalize import register_duckdb_unidecode, duckdb_clean_name_v4, duckdb_clean_addr_v4

con = duckdb.connect()
register_duckdb_unidecode(con)

print("Testing Pass V flexible composite address token pairing...")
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

con.execute(f"""
    CREATE TABLE addr_target_tokens AS
    SELECT entity_id, country, token
    FROM (SELECT entity_id, country, unnest(string_split(norm_addr, ' ')) AS token FROM targets WHERE norm_addr != '')
    WHERE LENGTH(token) >= 4 AND token NOT IN {ADDR_STOPWORDS_SQL} AND NOT regexp_matches(token, '^\\d+$');

    CREATE TABLE addr_token_df AS
    SELECT country, token, COUNT(*) AS df FROM addr_target_tokens GROUP BY country, token;
""")

# Flexible Pass V:
# S1: Rarest token has df <= 200, paired with any other address token, composite joint DF <= 25
con.execute(f"""
    CREATE TABLE s1_addr_pairs AS
    WITH ranked AS (
        SELECT s.entity_id AS s1_id, s.country, t.token, df.df,
               ROW_NUMBER() OVER (PARTITION BY s.entity_id ORDER BY df.df ASC, LENGTH(t.token) DESC) AS rnk
        FROM val_s1 s,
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

    CREATE TABLE target_addr_pairs AS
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

    CREATE TABLE target_addr_pair_df AS
    SELECT country, addr_pair_key, COUNT(DISTINCT entity_id) AS df
    FROM target_addr_pairs GROUP BY country, addr_pair_key;

    CREATE TABLE pass_v_flex_candidates AS
    SELECT DISTINCT s.s1_id, t.entity_id AS cand_id
    FROM s1_addr_pairs s
    INNER JOIN target_addr_pairs t ON s.country = t.country AND s.addr_pair_key = t.addr_pair_key
    INNER JOIN target_addr_pair_df d ON d.country = s.country AND d.addr_pair_key = s.addr_pair_key
    WHERE d.df <= 25;
""")

v_pairs = con.execute("SELECT COUNT(*) FROM pass_v_flex_candidates").fetchone()[0]
v_hits = con.execute("SELECT COUNT(*) FROM pass_v_flex_candidates c INNER JOIN val_gt g ON c.s1_id = g.s1_id AND c.cand_id = g.cand_id").fetchone()[0]
print(f"Pass V Flex (composite df <= 25): {v_pairs:,} pairs | Hits: {v_hits:,} ({v_hits/total_gt*100:.2f}%) | Density: {v_hits/v_pairs*100:.2f}%")

# Incremental over existing
con.execute("""
    CREATE TABLE existing_cands AS
    SELECT source1_entity_id as s1_id, target_entity_id as cand_id
    FROM 'outputs/val_candidate_pairs_v5.tsv';
""")
con.execute("""
    CREATE TABLE new_from_vflex AS
    SELECT DISTINCT c.s1_id, c.cand_id
    FROM pass_v_flex_candidates c
    WHERE NOT EXISTS (SELECT 1 FROM existing_cands e WHERE e.s1_id = c.s1_id AND e.cand_id = c.cand_id);
""")
new_pairs = con.execute("SELECT COUNT(*) FROM new_from_vflex").fetchone()[0]
new_hits = con.execute("SELECT COUNT(*) FROM new_from_vflex c INNER JOIN val_gt g ON c.s1_id = g.s1_id AND c.cand_id = g.cand_id").fetchone()[0]
print(f"Net new from Pass V Flex: {new_pairs:,} pairs | New Hits: {new_hits:,} | Density: {new_hits/new_pairs*100:.2f}%")
