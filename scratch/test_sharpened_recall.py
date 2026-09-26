import duckdb
import time
import unidecode

con = duckdb.connect()
con.execute("PRAGMA threads=8;")

def unidecode_udf(text):
    return unidecode.unidecode(text) if text else ""
con.create_function("unidecode_udf", unidecode_udf, return_type="VARCHAR")

print("Testing Sharpened V4 Normalization and Passes...")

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
print(f"Current V5 recall: {current_hits:,}/{total_gt:,} ({current_hits/total_gt*100:.2f}%)")

# Sharpened in-engine cleaning with Indic corporate forms and domain extensions
def duckdb_clean_name_v4_sharp(col: str) -> str:
    translit = f"CASE WHEN REGEXP_MATCHES(COALESCE({col}, ''), '[^\\x00-\\x7F]') THEN unidecode_udf({col}) ELSE COALESCE({col}, '') END"
    # Remove web domain extensions like .com, .net, .org, .in, .co
    domain_stripped = f"REGEXP_REPLACE({translit}, '([a-zA-Z0-9]+)\\.(com|net|org|in|co|io|biz|info|gov|edu|us|uk|au)\\b', '\\1', 'g')"
    base = f"TRIM(REGEXP_REPLACE(REGEXP_REPLACE(STRIP_ACCENTS(LOWER({domain_stripped})), '[[:punct:]]', ' ', 'g'), '\\s+', ' ', 'g'))"
    
    # Standard English & French forms
    s1 = f"REGEXP_REPLACE({base}, '\\bprivate limited\\b', 'pvt ltd', 'g')"
    s2 = f"REGEXP_REPLACE({s1}, '\\b(pvt limited|private ltd)\\b', 'pvt ltd', 'g')"
    s3 = f"REGEXP_REPLACE({s2}, '\\bpublic limited\\b', 'pub ltd', 'g')"
    s4 = f"REGEXP_REPLACE({s3}, '\\bp c\\b', 'pc', 'g')"
    s5 = f"REGEXP_REPLACE({s4}, '\\bl l c\\b', 'llc', 'g')"
    s6 = f"REGEXP_REPLACE({s5}, '\\bl l p\\b', 'llp', 'g')"
    
    # Transliterated Indic legal forms across all 9 scripts:
    # Devanagari, Gujarati, Bengali, Gurmukhi, Kannada, Telugu, Tamil, Malayalam, Odia
    s7 = f"REGEXP_REPLACE({s6}, '\\b(praaivett limittedd|praaibhett limittedd|praiveett limittedd|praaiiveett limitteedd|piraiveett limittett|praivrrrr limirrrrdd|praaivett|praaibhett|praiveett|praaiiveett|piraiveett|praivrrrr|praivet|private)\\b', 'pvt', 'g')"
    s8 = f"REGEXP_REPLACE({s7}, '\\b(limittedd|limitteedd|limittett|limirrrrdd|limited)\\b', 'ltd', 'g')"
    s9 = f"REGEXP_REPLACE({s8}, '\\b(knpnii|kompaani|knpni|knpenii|kmpennni|kmpni|kmpaanii|company)\\b', 'co', 'g')"
    s10 = f"REGEXP_REPLACE({s9}, '\\b(corporation|incorporated)\\b', 'corp', 'g')"
    s11 = f"REGEXP_REPLACE({s10}, '\\bpublic\\b', 'pub', 'g')"
    cleaned = f"TRIM(REGEXP_REPLACE({s11}, '\\s+', ' ', 'g'))"
    return f"""(CASE 
        WHEN ARRAY_LENGTH(LIST_FILTER(STRING_SPLIT({cleaned}, ' '), x -> x NOT IN ('the', 'and', 'of'))) >= 2
        THEN ARRAY_TO_STRING(LIST_FILTER(STRING_SPLIT({cleaned}, ' '), x -> x NOT IN ('the', 'and', 'of')), ' ')
        ELSE {cleaned}
    END)"""

s1_clean = duckdb_clean_name_v4_sharp("s1.business_name")
t_clean = duckdb_clean_name_v4_sharp("business_name")

con.execute(f'''
    CREATE OR REPLACE TABLE val_s1_sharp AS
    SELECT s1.entity_id, s1.country,
           {s1_clean} AS norm_name,
           array_to_string(list_sort(string_split({s1_clean}, ' ')), ' ') AS sorted_name,
           replace({s1_clean}, ' ', '') AS nospace_name
    FROM read_csv('dataset/train/train_source1.tsv', delim='\\t', header=True, all_varchar=True) s1
    INNER JOIN val_s1_ids v ON s1.entity_id = v.entity_id;

    CREATE OR REPLACE TABLE targets_sharp AS
    SELECT entity_id, country,
           {t_clean} AS norm_name,
           array_to_string(list_sort(string_split({t_clean}, ' ')), ' ') AS sorted_name,
           replace({t_clean}, ' ', '') AS nospace_name
    FROM read_csv('dataset/train/train_source2.tsv', delim='\\t', header=True, all_varchar=True)
    UNION ALL
    SELECT entity_id, country,
           {t_clean} AS norm_name,
           array_to_string(list_sort(string_split({t_clean}, ' ')), ' ') AS sorted_name,
           replace({t_clean}, ' ', '') AS nospace_name
    FROM read_csv('dataset/train/train_source3.tsv', delim='\\t', header=True, all_varchar=True);

    -- Test Pass C on sharpened names
    CREATE OR REPLACE TABLE pass_c_sharp AS
    SELECT DISTINCT s.entity_id AS s1_id, t.entity_id AS cand_id
    FROM val_s1_sharp s INNER JOIN targets_sharp t ON s.country = t.country AND s.norm_name = t.norm_name
    WHERE s.norm_name != '';

    -- Test Pass E on sharpened names
    CREATE OR REPLACE TABLE pass_e_sharp AS
    SELECT DISTINCT s.entity_id AS s1_id, t.entity_id AS cand_id
    FROM val_s1_sharp s INNER JOIN targets_sharp t ON s.country = t.country AND s.sorted_name = t.sorted_name
    WHERE s.sorted_name != '';

    -- Test Pass W on domain-stripped nospace names (DF <= 50)
    CREATE OR REPLACE TABLE target_nospace_sharp_df AS
    SELECT country, nospace_name, COUNT(*) AS df
    FROM targets_sharp WHERE LENGTH(nospace_name) >= 6 GROUP BY country, nospace_name;

    CREATE OR REPLACE TABLE pass_w_sharp AS
    SELECT DISTINCT s.entity_id AS s1_id, t.entity_id AS cand_id
    FROM val_s1_sharp s
    INNER JOIN targets_sharp t ON s.country = t.country AND s.nospace_name = t.nospace_name
    INNER JOIN target_nospace_sharp_df d ON s.country = d.country AND s.nospace_name = d.nospace_name
    WHERE LENGTH(s.nospace_name) >= 6 AND d.df <= 50;
''')

# Calculate hits from new passes
for name, tbl in [("Pass C Sharp", "pass_c_sharp"), ("Pass E Sharp", "pass_e_sharp"), ("Pass W Sharp", "pass_w_sharp")]:
    nh = con.execute(f'''
        SELECT COUNT(*) FROM {tbl} p
        INNER JOIN val_gt g ON p.s1_id = g.s1_id AND p.cand_id = g.cand_id
        WHERE NOT EXISTS (SELECT 1 FROM cands_v5 c WHERE c.s1_id = p.s1_id AND c.cand_id = p.cand_id);
    ''').fetchone()[0]
    np_ = con.execute(f'''
        SELECT COUNT(*) FROM {tbl} p
        WHERE NOT EXISTS (SELECT 1 FROM cands_v5 c WHERE c.s1_id = p.s1_id AND c.cand_id = p.cand_id);
    ''').fetchone()[0]
    print(f"{name:15s}: Net New Pairs = {np_:,} | Net New Hits = {nh:,} | Density = {nh/np_*100 if np_>0 else 0:.2f}%")
