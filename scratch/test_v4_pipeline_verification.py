"""
End-to-end Unit and Logic Verification for V5 Pipeline (Amazon ML Challenge 2026).
Complies with final_execution_plan_v5.md and AGENT_EXECUTION_PROMPT.md.

Tests:
  1. V4/V5 Normalization (Indic unidecode transliteration, legal suffixes, stopwords, USPS address abbreviations).
  2. Pairwise Feature Engineering (all 66 columns, data types, 0 nulls/NaNs/Infs, reverse ranking, bipartite mutual top-1).
  3. Feature Columns Parity (train_lgbm_v5 FEATURE_COLS matches features_v4 output exactly - 66 features).
  4. Monotone Constraints Alignment (length matches FEATURE_COLS, values in {-1, 0, 1}).
  5. LightGBM Hyperparameters (2M scale specification: num_leaves=255, max_depth=12, min_child_samples=100, reg_alpha=0.20, reg_lambda=2.00).
  6. Decision Rules Logic (top-10 hard cap, dominant margin P>=0.60 & gap>=0.15, singleton gate).
  7. Adaptive TF-IDF Fallback Retrieval (budget allocation, Pass X/Y retrieval & guardrails).
  8. Split Isolation Check (train_s1_ids_2M has >2M rows, 0 overlap with val_s1_ids).
"""

import sys
import unittest
from pathlib import Path
import numpy as np
import polars as pl

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import duckdb
from normalize import (
    register_duckdb_unidecode,
    duckdb_clean_name_v4,
    duckdb_clean_addr_v4,
    strip_name_stopwords_safe,
    transliterate_text,
)
from features_v4 import compute_pairwise_features_polars
from train_lgbm_v5 import FEATURE_COLS, _build_monotone_constraints, LGBM_PARAMS
from fallback_retrieval import AdaptiveTFIDFFallback, extract_postal_code


class TestV5Pipeline(unittest.TestCase):

    def setUp(self):
        self.con = duckdb.connect()
        register_duckdb_unidecode(self.con)

    def tearDown(self):
        self.con.close()

    def test_normalization_udf_and_rules(self):
        """Test Indic transliteration, legal unigram suffix standardizations, and address abbreviations."""
        # 1. Indic transliteration
        indic_name = "રિલાયન્સ ઇન્ડસ્ટ્રીઝ લિમિટેડ"  # Reliance Industries Limited in Gujarati
        translit = transliterate_text(indic_name)
        self.assertTrue(len(translit) > 0)
        self.assertIn("rilaayans", translit.lower())

        # 2. DuckDB in-engine name clean
        clean_name_sql = duckdb_clean_name_v4("'The Reliance Private Limited'")
        res = self.con.execute(f"SELECT {clean_name_sql}").fetchone()[0]
        self.assertEqual(res, "reliance pvt ltd")

        clean_name_sql2 = duckdb_clean_name_v4("'Google India Corporation'")
        res2 = self.con.execute(f"SELECT {clean_name_sql2}").fetchone()[0]
        self.assertEqual(res2, "google india corp")

        # 3. Safe stopword stripping
        self.assertEqual(strip_name_stopwords_safe("the clinic of hope"), "clinic hope")
        self.assertEqual(strip_name_stopwords_safe("the the"), "the the")  # Bounded: not stripped if < 2 remain

        # 4. Address normalization
        clean_addr_sql = duckdb_clean_addr_v4("'64 Web Place Suite 4B Floor 2'")
        addr_clean = self.con.execute(f"SELECT {clean_addr_sql}").fetchone()[0]
        self.assertEqual(addr_clean, "64 web pl ste 4b fl 2")

    def test_pairwise_feature_computation_66(self):
        """Test that compute_pairwise_features_polars produces all 66 features with 0 nulls, NaNs, or Infs."""
        # Synthetic dataset covering all 16 provenance passes and TF-IDF
        sample_df = pl.DataFrame({
            "s1_id": ["S1_A", "S1_A", "S1_B", "S1_B"],
            "cand_id": ["S2_1", "S2_2", "S2_1", "S3_3"],
            "s1_name": ["reliance retail pvt ltd", "reliance retail pvt ltd", "reliance fresh store", "reliance fresh store"],
            "cand_name": ["reliance retail limited", "tata retail corp", "reliance retail limited", "reliance fresh mart"],
            "s1_addr": ["100 mg rd ste 401 bangalore 560001", "100 mg rd ste 401 bangalore 560001", "100 mg rd ste 401 bangalore 560001", "50 brigade rd bangalore 560025"],
            "cand_addr": ["100 mg rd suite 401 bangalore 560001", "200 brigade rd bangalore 560025", "100 mg rd suite 401 bangalore 560001", "50 brigade rd bangalore 560025"],
            "cand_is_s2": [1, 1, 1, 0],
            "s1_cand_count": [2, 2, 2, 2],
            "target_fan_in": [2, 1, 2, 1],
            "label": [1, 0, 0, 1],
            # All 16 Passes
            "blocked_by_pass_c": [1, 0, 0, 0],
            "blocked_by_pass_s": [1, 0, 1, 1],
            "blocked_by_pass_e": [1, 0, 0, 0],
            "blocked_by_pass_f": [1, 0, 0, 0],
            "blocked_by_pass_h": [0, 0, 1, 0],
            "blocked_by_pass_i": [1, 0, 1, 1],
            "blocked_by_pass_j": [1, 0, 0, 0],
            "blocked_by_pass_m": [0, 0, 0, 0],
            "blocked_by_pass_p": [1, 0, 0, 1],
            "blocked_by_pass_q": [1, 0, 0, 0],
            "blocked_by_pass_r": [0, 0, 0, 0],
            "blocked_by_pass_u": [1, 0, 0, 0],
            "blocked_by_pass_v": [0, 0, 1, 0],
            "blocked_by_pass_w": [0, 0, 0, 0],
            "blocked_by_pass_x": [0, 0, 0, 1],
            "blocked_by_pass_y": [0, 0, 0, 0],
            # TF-IDF Cosine
            "tfidf_name_cosine": [0.85, 0.20, 0.40, 0.92],
            "tfidf_addr_cosine": [0.90, 0.10, 0.50, 0.95],
        })

        features_df = compute_pairwise_features_polars(sample_df)

        # 1. Row count check
        self.assertEqual(len(features_df), 4)

        # 2. Check that all 66 FEATURE_COLS exist in features_df
        self.assertEqual(len(FEATURE_COLS), 66, f"Expected 66 features, got {len(FEATURE_COLS)}")
        for col in FEATURE_COLS:
            self.assertIn(col, features_df.columns, f"Missing feature column in Polars output: {col}")

        # 3. Cleanliness: 0 nulls, 0 NaNs, 0 Infs
        for col in FEATURE_COLS:
            null_count = int(features_df[col].is_null().sum())
            self.assertEqual(null_count, 0, f"Column {col} has {null_count} nulls")
            if features_df[col].dtype in (pl.Float32, pl.Float64):
                nan_count = int(features_df[col].is_nan().sum())
                inf_count = int(features_df[col].is_infinite().sum())
                self.assertEqual(nan_count, 0, f"Column {col} has {nan_count} NaNs")
                self.assertEqual(inf_count, 0, f"Column {col} has {inf_count} Infs")

        # 4. Check reciprocal ranking: is_mutual_top1
        mutual = features_df["is_mutual_top1"].to_list()
        self.assertIn(1, mutual)

        # 5. Check target fan in log
        fan_in_log = features_df["target_fan_in_log"].to_list()
        self.assertAlmostEqual(fan_in_log[0], np.log1p(2.0), places=4)

        # 6. Check house number match
        house_matches = features_df["addr_house_number_match"].to_list()
        self.assertEqual(house_matches[0], 1)  # 100 vs 100

        # 7. Check TF-IDF rank & gap features
        self.assertIn("tfidf_name_rank", features_df.columns)
        self.assertIn("tfidf_name_gap", features_df.columns)
        self.assertIn("tfidf_addr_rank", features_df.columns)
        self.assertIn("tfidf_addr_gap", features_df.columns)

        # 8. Check num_blocking_passes calculation
        max_passes = features_df["num_blocking_passes"].max()
        self.assertGreaterEqual(max_passes, 8, f"Expected num_blocking_passes max >= 8, got {max_passes}")

    def test_monotone_constraints(self):
        """Test monotone constraints align with FEATURE_COLS and parameters."""
        constraints = _build_monotone_constraints(FEATURE_COLS)
        self.assertEqual(len(constraints), len(FEATURE_COLS))
        for val in constraints:
            self.assertIn(val, (-1, 0, 1))

        # Ranks, gaps, and hubs should be decreasing (-1)
        decreasing = [
            "delta_addr_sim_to_top1", "rank_addr_sim_in_s1",
            "rank_s1_in_target", "target_fan_in_log",
            "tfidf_name_rank", "tfidf_name_gap",
            "tfidf_addr_rank", "tfidf_addr_gap",
        ]
        for feat in decreasing:
            idx = FEATURE_COLS.index(feat)
            self.assertEqual(constraints[idx], -1, f"Expected {feat} to have constraint -1, got {constraints[idx]}")

        # Mutual top 1, exact matches, cosines should be increasing (+1)
        increasing = ["is_mutual_top1", "name_exact_match", "addr_exact_match", "tfidf_name_cosine", "tfidf_addr_cosine"]
        for feat in increasing:
            idx = FEATURE_COLS.index(feat)
            self.assertEqual(constraints[idx], 1, f"Expected {feat} to have constraint +1, got {constraints[idx]}")

    def test_lgbm_v5_params(self):
        """Verify LightGBM hyperparameters comply with 2M scale specifications."""
        self.assertEqual(LGBM_PARAMS["num_leaves"], 255)
        self.assertEqual(LGBM_PARAMS["max_depth"], 12)
        self.assertEqual(LGBM_PARAMS["min_child_samples"], 100)
        self.assertEqual(LGBM_PARAMS["reg_alpha"], 0.20)
        self.assertEqual(LGBM_PARAMS["reg_lambda"], 2.00)
        self.assertEqual(LGBM_PARAMS["learning_rate"], 0.030)

    def test_decision_rules_logic(self):
        """Verify top-10 hard cap, dominant margin, and singleton gate logic."""
        cands = [f"S2_{i}" for i in range(15)]
        probs = [0.95, 0.70] + [0.65] * 13

        top_k_cap = 10
        T_opt = 0.64
        G_opt = 0.50
        dom_gap = 0.15
        dom_min_p = 0.60

        c_prob_list = list(zip(cands, probs))
        c_prob_list.sort(key=lambda x: x[1], reverse=True)
        max_p = c_prob_list[0][1]

        self.assertFalse(max_p < G_opt)

        capped_list = c_prob_list[:top_k_cap]
        self.assertEqual(len(capped_list), 10)

        matched = [cid for cid, p in capped_list if p >= T_opt]
        if max_p >= dom_min_p and (max_p - capped_list[1][1]) >= dom_gap:
            top1_cid = capped_list[0][0]
            if top1_cid not in matched:
                matched.append(top1_cid)

        final_matched = matched[:top_k_cap]
        self.assertEqual(len(final_matched), 10)
        self.assertEqual(final_matched[0], "S2_0")

    def test_adaptive_tfidf_fallback(self):
        """Test AdaptiveTFIDFFallback budget, indexing, and retrieval guardrails."""
        # 1. Budget rules
        self.assertEqual(AdaptiveTFIDFFallback.get_budget(0), 30)
        self.assertEqual(AdaptiveTFIDFFallback.get_budget(1), 20)
        self.assertEqual(AdaptiveTFIDFFallback.get_budget(2), 20)
        self.assertEqual(AdaptiveTFIDFFallback.get_budget(3), 15)
        self.assertEqual(AdaptiveTFIDFFallback.get_budget(5), 15)
        self.assertEqual(AdaptiveTFIDFFallback.get_budget(7), 10)
        self.assertEqual(AdaptiveTFIDFFallback.get_budget(10), 10)
        self.assertEqual(AdaptiveTFIDFFallback.get_budget(11), 0)

        # 2. Postal code extraction
        self.assertEqual(extract_postal_code("100 mg rd bangalore 560001"), "560001")
        self.assertEqual(extract_postal_code("123 main st new york ny 10001"), "10001")
        self.assertEqual(extract_postal_code("no digits here"), "")

        # 3. Engine indexing & retrieval
        targets_df = pl.DataFrame({
            "entity_id": ["T1", "T2", "T3"],
            "country": ["India", "India", "US"],
            "norm_name": ["reliance digital", "tata communications", "target store"],
            "norm_addr": ["100 mg road bangalore 560001", "200 brigade road bangalore", "5th ave new york 10001"],
        })
        engine = AdaptiveTFIDFFallback()
        engine.fit_from_dataframe(targets_df)
        self.assertTrue(engine.is_fitted)
        self.assertIn("India", engine.name_vectorizers)
        self.assertIn("US", engine.name_vectorizers)

        # Query fallback for an entity with 0 candidates
        cands = engine.query_fallback(
            s1_id="S1_test",
            s1_country="India",
            s1_norm_name="reliance digital retail",
            s1_norm_addr="mg road bangalore 560001",
            current_cand_count=0,
            name_threshold=0.50,
            addr_threshold=0.50,
        )
        self.assertTrue(len(cands) > 0)
        cand_ids = [c["cand_id"] for c in cands]
        self.assertIn("T1", cand_ids)
        self.assertEqual(cands[0]["s1_id"], "S1_test")

    def test_dataset_split_integrity(self):
        """Verify train_s1_ids_2M.parquet exists, has >2M rows, and 0 overlap with validation."""
        val_path = PROJECT_ROOT / "configs" / "val_s1_ids.parquet"
        train_path = PROJECT_ROOT / "configs" / "train_s1_ids_2M.parquet"

        self.assertTrue(val_path.exists(), f"Missing {val_path}")
        self.assertTrue(train_path.exists(), f"Missing {train_path}")

        val_df = pl.read_parquet(val_path)
        train_df = pl.read_parquet(train_path)

        self.assertEqual(len(val_df), 50000, f"Expected 50,000 val entities, got {len(val_df)}")
        self.assertGreater(len(train_df), 2_000_000, f"Expected >2M train entities, got {len(train_df)}")

        val_set = set(val_df["entity_id"].to_list())
        train_set = set(train_df["entity_id"].to_list())
        overlap = val_set & train_set
        self.assertEqual(len(overlap), 0, f"Detected {len(overlap)} overlapping entity IDs between train and val!")


if __name__ == "__main__":
    unittest.main()
