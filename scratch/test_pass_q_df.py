import duckdb

con = duckdb.connect()
con.execute("PRAGMA threads=8;")

print("Testing Pass Q with df <= 50 vs df <= 25...")

con.execute('''
    CREATE OR REPLACE TABLE val_s1_ids AS
    SELECT entity_id FROM read_parquet('configs/val_s1_ids.parquet');

    CREATE OR REPLACE TABLE val_gt AS
    WITH exploded AS (
        SELECT
            gt.source1_entity_id AS s1_id,
            TRIM(unnest(string_split(gt.matched_entity_ids, ','))) AS cand_id
        FROM read_csv('dataset/train/train_ground_truth.tsv', delim='\\t', header=True, all_varchar=True) gt
        INNER JOIN val_s1_ids v ON gt.source1_entity_id = v.entity_id
        WHERE gt.matched_entity_ids IS NOT NULL AND TRIM(gt.matched_entity_ids) != ''
    )
    SELECT s1_id, cand_id FROM exploded;

    CREATE OR REPLACE TABLE cands_v5 AS
    SELECT source1_entity_id AS s1_id, target_entity_id AS cand_id
    FROM read_csv('outputs/val_candidate_pairs_v5.tsv', delim='\\t', header=True, all_varchar=True);
''')

ADDR_STOPWORDS_SQL = (
    "('road', 'street', 'avenue', 'boulevard', 'lane', 'drive', 'court', 'plaza', "
    "'building', 'tower', 'floor', 'suite', 'block', 'sector', 'nagar', 'colony', "
    "'cross', 'main', 'opp', 'near', 'behind', 'beside', 'above', 'below', 'india', "
    "'usa', 'rd', 'st', 'ave', 'blvd', 'dr', 'ct', 'fl', 'ste', 'bldg', 'blk', 'sec', "
    "'rue', 'chemin', 'place', 'allee', 'impasse', 'passage', 'quartier', 'pl', 'sq', "
    "'apt', 'unit', 'flat', 'shop', 'lot', 'house', 'no', 'plot')"
)

con.execute(f'''
    CREATE OR REPLACE TABLE val_s1 AS
    SELECT s1.entity_id, s1.country,
           lower(regexp_replace(business_address, '[[:punct:]]', ' ', 'g')) AS norm_addr
    FROM read_csv('dataset/train/train_source1.tsv', delim='\\t', header=True, all_varchar=True) s1
    INNER JOIN val_s1_ids v ON s1.entity_id = v.entity_id;

    CREATE OR REPLACE TABLE targets AS
    SELECT entity_id, country,
           lower(regexp_replace(business_address, '[[:punct:]]', ' ', 'g')) AS norm_addr
    FROM read_csv('dataset/train/train_source2.tsv', delim='\\t', header=True, all_varchar=True)
    UNION ALL
    SELECT entity_id, country,
           lower(regexp_replace(business_address, '[[:punct:]]', ' ', 'g')) AS norm_addr
    FROM read_csv('dataset/train/train_source3.tsv', delim='\\t', header=True, all_varchar=True);

    CREATE OR REPLACE TABLE s1_house_tokens AS
    SELECT entity_id AS s1_id, country,
           CAST(regexp_extract(num_str, '^[0]*([1-9][0-9]*)$', 1) AS VARCHAR) AS hnum,
           token
    FROM (
        SELECT entity_id, country,
               unnest(regexp_extract_all(norm_addr, '\\\\b(\\\\d{{1,5}})\\\\b', 1)) AS num_str,
               unnest(string_split(norm_addr, ' ')) AS token
        FROM val_s1 WHERE norm_addr != ''
    )
    WHERE NOT (LENGTH(num_str) = 4 AND CAST(num_str AS INTEGER) BETWEEN 1900 AND 2026)
      AND num_str != '0' AND num_str != ''
      AND LENGTH(token) >= 4 AND token NOT IN {ADDR_STOPWORDS_SQL}
      AND NOT regexp_matches(token, '^\\\\d+$');

    CREATE OR REPLACE TABLE target_house_tokens AS
    SELECT entity_id, country,
           CAST(regexp_extract(num_str, '^[0]*([1-9][0-9]*)$', 1) AS VARCHAR) AS hnum,
           token
    FROM (
        SELECT entity_id, country,
               unnest(regexp_extract_all(norm_addr, '\\\\b(\\\\d{{1,5}})\\\\b', 1)) AS num_str,
               unnest(string_split(norm_addr, ' ')) AS token
        FROM targets WHERE norm_addr != ''
    )
    WHERE NOT (LENGTH(num_str) = 4 AND CAST(num_str AS INTEGER) BETWEEN 1900 AND 2026)
      AND num_str != '0' AND num_str != ''
      AND LENGTH(token) >= 4 AND token NOT IN {ADDR_STOPWORDS_SQL}
      AND NOT regexp_matches(token, '^\\\\d+$');

    CREATE OR REPLACE TABLE target_ht_df AS
    SELECT country, hnum, token, COUNT(DISTINCT entity_id) AS df
    FROM target_house_tokens GROUP BY country, hnum, token;

    -- Compare df <= 25 vs df <= 50
    CREATE OR REPLACE TABLE pass_q_50 AS
    SELECT DISTINCT s.s1_id, t.entity_id AS cand_id
    FROM s1_house_tokens s
    INNER JOIN target_house_tokens t ON s.country = t.country AND s.hnum = t.hnum AND s.token = t.token
    INNER JOIN target_ht_df d ON s.country = d.country AND s.hnum = d.hnum AND s.token = d.token
    WHERE d.df <= 50;
''')

n_pairs = con.execute("SELECT COUNT(*) FROM pass_q_50").fetchone()[0]
new_hits = con.execute('''
    SELECT COUNT(*) FROM pass_q_50 m
    INNER JOIN val_gt g ON m.s1_id = g.s1_id AND m.cand_id = g.cand_id
    WHERE NOT EXISTS (SELECT 1 FROM cands_v5 c WHERE c.s1_id = m.s1_id AND c.cand_id = m.cand_id);
''').fetchone()[0]
new_pairs = con.execute('''
    SELECT COUNT(*) FROM pass_q_50 m
    WHERE NOT EXISTS (SELECT 1 FROM cands_v5 c WHERE c.s1_id = m.s1_id AND c.cand_id = m.cand_id);
''').fetchone()[0]

print(f"Pass Q (df<=50) total pairs: {n_pairs:,}")
print(f"NET NEW PAIRS: {new_pairs:,} | NET NEW GT HITS: {new_hits:,} | Density: {new_hits/new_pairs*100 if new_pairs>0 else 0:.2f}%")
