import duckdb
import time

con = duckdb.connect()
con.execute("PRAGMA threads=8;")

print("Testing Flexible Pass M...")
t0 = time.time()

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

total_gt = con.execute("SELECT COUNT(*) FROM val_gt").fetchone()[0]
current_hits = con.execute('''
    SELECT COUNT(*) FROM cands_v5 c
    INNER JOIN val_gt g ON c.s1_id = g.s1_id AND c.cand_id = g.cand_id;
''').fetchone()[0]
print(f"Current V5 recall: {current_hits}/{total_gt} ({current_hits/total_gt*100:.2f}%)")

NAME_STOPWORDS_SQL = (
    "('ltd', 'pvt', 'inc', 'corp', 'llc', 'pllc', 'llp', 'co', 'the', 'and', "
    "'for', 'of', 'in', 'group', 'center', 'care', 'clinic', 'services', "
    "'solutions', 'associates', 'holdings', 'partners', 'enterprises', "
    "'international', 'management', 'consulting', 'technologies', 'consultants', "
    "'industries', 'india', 'us', 'private', 'limited', 'corporation', "
    "'incorporated', 'company', 'pub', 'dr', 'mr', 'st', 'rd', 'ave', "
    "'at', 'by', 'on', 'sarl', 'sas', 'sci', 'eurl', 'selarl', 'sa', 'gie')"
)

con.execute(f'''
    CREATE OR REPLACE TABLE val_s1 AS
    SELECT s1.entity_id, s1.country,
           lower(regexp_replace(business_name, '[[:punct:]]', ' ', 'g')) AS norm_name
    FROM read_csv('dataset/train/train_source1.tsv', delim='\\t', header=True, all_varchar=True) s1
    INNER JOIN val_s1_ids v ON s1.entity_id = v.entity_id;

    CREATE OR REPLACE TABLE targets AS
    SELECT entity_id, country,
           lower(regexp_replace(business_name, '[[:punct:]]', ' ', 'g')) AS norm_name
    FROM read_csv('dataset/train/train_source2.tsv', delim='\\t', header=True, all_varchar=True)
    UNION ALL
    SELECT entity_id, country,
           lower(regexp_replace(business_name, '[[:punct:]]', ' ', 'g')) AS norm_name
    FROM read_csv('dataset/train/train_source3.tsv', delim='\\t', header=True, all_varchar=True);

    CREATE OR REPLACE TABLE target_tokens AS
    SELECT entity_id, country, token
    FROM (SELECT entity_id, country, unnest(string_split(norm_name, ' ')) AS token FROM targets WHERE norm_name != '')
    WHERE LENGTH(token) >= 3 AND token NOT IN {NAME_STOPWORDS_SQL};

    CREATE OR REPLACE TABLE token_df AS
    SELECT country, token, COUNT(*) AS df FROM target_tokens GROUP BY country, token;

    -- Flexible Pass M: Rarest token df <= 500, second token is ANY non-stopword token (rank 2), composite df <= 25
    CREATE OR REPLACE TABLE s1_token_pair_flex AS
    WITH ranked AS (
        SELECT s.entity_id AS s1_id, s.country, t.token, df.df,
               ROW_NUMBER() OVER (PARTITION BY s.entity_id ORDER BY df.df ASC, LENGTH(t.token) DESC) AS rnk
        FROM val_s1 s,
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

    CREATE OR REPLACE TABLE target_token_pair_flex AS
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

    CREATE OR REPLACE TABLE composite_key_df_flex AS
    SELECT country, composite_key, COUNT(DISTINCT entity_id) AS df
    FROM target_token_pair_flex GROUP BY country, composite_key;

    CREATE OR REPLACE TABLE pass_m_flex AS
    SELECT DISTINCT s.s1_id, t.entity_id AS cand_id
    FROM s1_token_pair_flex s
    INNER JOIN target_token_pair_flex t ON s.country = t.country AND s.composite_key = t.composite_key
    INNER JOIN composite_key_df_flex d ON d.country = s.country AND d.composite_key = s.composite_key
    WHERE d.df <= 25;
''')

n_pairs = con.execute("SELECT COUNT(*) FROM pass_m_flex").fetchone()[0]
n_hits = con.execute('''
    SELECT COUNT(*) FROM pass_m_flex m
    INNER JOIN val_gt g ON m.s1_id = g.s1_id AND m.cand_id = g.cand_id;
''').fetchone()[0]

new_hits = con.execute('''
    SELECT COUNT(*) FROM pass_m_flex m
    INNER JOIN val_gt g ON m.s1_id = g.s1_id AND m.cand_id = g.cand_id
    WHERE NOT EXISTS (SELECT 1 FROM cands_v5 c WHERE c.s1_id = m.s1_id AND c.cand_id = m.cand_id);
''').fetchone()[0]

new_pairs = con.execute('''
    SELECT COUNT(*) FROM pass_m_flex m
    WHERE NOT EXISTS (SELECT 1 FROM cands_v5 c WHERE c.s1_id = m.s1_id AND c.cand_id = m.cand_id);
''').fetchone()[0]

print(f"Flexible Pass M pairs: {n_pairs:,} | Hits: {n_hits:,} ({n_hits/total_gt*100:.2f}%)")
print(f"NET NEW PAIRS: {new_pairs:,} | NET NEW GT HITS: {new_hits:,} | Density: {new_hits/new_pairs*100 if new_pairs > 0 else 0:.2f}%")
