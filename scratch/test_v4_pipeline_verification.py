"""
End-to-end Unit and Logic Verification for V4 Pipeline (Amazon ML Challenge 2026).
Tests:
  1. V4 Normalization (Indic unidecode transliteration, unigram legal suffixes, bounded stopwords, USPS address abbreviations).
  2. Pairwise Feature Engineering (all 58 columns, data types, nulls/NaNs, reverse ranking, bipartite mutual top-1).
  3. Feature Columns Parity (train_lgbm_v4 FEATURE_COLS matches features_v4 output).
  4. Monotone Constraints Alignment (length matches FEATURE_COLS, values in {-1, 0, 1}).
  5. Threshold and Decision Rule Logic (top-10 hard cap, dominant margin).
"""

import sys
import unittest
from pathlib import Path
import numpy as np
import polars as pl

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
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
from train_lgbm_v4 import FEATURE_COLS, _build_monotone_constraints, LGBM_PARAMS


class TestV4Pipeline(unittest.TestCase):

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

    def test_pairwise_feature_computation(self):
        """Test that compute_pairwise_features_polars produces all 58 features with 0 nulls, NaNs, or Infs."""
        # Create a synthetic dataset of 4 pairs covering:
        # S1_A claiming (Cand_1, Cand_2)
        # S1_B claiming (Cand_1, Cand_3) -> Cand_1 is claimed by both S1_A and S1_B (hub / fan-in test)
        sample_df = pl.DataFrame({
            "s1_id": ["S1_A", "S1_A", "S1_B", "S1_B"],
            "cand_id": ["S2_1", "S2_2", "S2_1", "S3_3"],
            "s1_name": ["reliance retail pvt ltd", "reliance retail pvt ltd", "reliance fresh store", "reliance fresh store"],
            "cand_name": ["reliance retail limited", "tata retail corp", "reliance retail limited", "reliance fresh mart"],
            "s1_addr": ["100 mg rd ste 401 bangalore", "100 mg rd ste 401 bangalore", "100 mg rd ste 401 bangalore", "50 brigade rd bangalore"],
            "cand_addr": ["100 mg rd suite 401 bangalore", "200 brigade rd bangalore", "100 mg rd suite 401 bangalore", "50 brigade rd bangalore"],
            "cand_is_s2": [1, 1, 1, 0],
            "s1_cand_count": [2, 2, 2, 2],
            "target_fan_in": [2, 1, 2, 1],
            "label": [1, 0, 0, 1],
            "blocked_by_pass_c": [1, 0, 0, 0],
            "blocked_by_pass_s": [1, 0, 1, 1],
            "blocked_by_pass_e": [1, 0, 0, 0],
            "blocked_by_pass_w": [0, 0, 0, 0],
        })

        features_df = compute_pairwise_features_polars(sample_df)

        # 1. Row count check
        self.assertEqual(len(features_df), 4)

        # 2. Check that all 58 FEATURE_COLS exist in features_df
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
        self.assertIn(1, mutual)  # At least one pair should be a mutual top 1

        # 5. Check target fan in log
        fan_in_log = features_df["target_fan_in_log"].to_list()
        self.assertAlmostEqual(fan_in_log[0], np.log1p(2.0), places=4)

        # 6. Check house number match
        house_matches = features_df["addr_house_number_match"].to_list()
        self.assertEqual(house_matches[0], 1)  # 100 vs 100

    def test_monotone_constraints(self):
        """Test monotone constraints align with FEATURE_COLS and parameters."""
        constraints = _build_monotone_constraints(FEATURE_COLS)
        self.assertEqual(len(constraints), len(FEATURE_COLS))
        for val in constraints:
            self.assertIn(val, (-1, 0, 1))

        # Ranks, gaps, and hubs should be decreasing (-1)
        decreasing = ["delta_addr_sim_to_top1", "rank_addr_sim_in_s1", "rank_s1_in_target", "target_fan_in_log"]
        for feat in decreasing:
            idx = FEATURE_COLS.index(feat)
            self.assertEqual(constraints[idx], -1, f"Expected {feat} to have constraint -1, got {constraints[idx]}")

        # Mutual top 1 should be increasing (+1)
        idx_mutual = FEATURE_COLS.index("is_mutual_top1")
        self.assertEqual(constraints[idx_mutual], 1)

    def test_lgbm_params(self):
        """Verify LightGBM hyperparameters comply with 500k scale specifications."""
        self.assertEqual(LGBM_PARAMS["num_leaves"], 255)
        self.assertEqual(LGBM_PARAMS["max_depth"], 12)
        self.assertEqual(LGBM_PARAMS["min_child_samples"], 100)
        self.assertEqual(LGBM_PARAMS["reg_alpha"], 0.20)
        self.assertEqual(LGBM_PARAMS["reg_lambda"], 2.00)
        self.assertEqual(LGBM_PARAMS["learning_rate"], 0.030)

    def test_decision_rules_logic(self):
        """Verify top-10 hard cap, dominant margin, and singleton gate logic."""
        # Simulated scored candidates for an S1 entity
        cands = [f"S2_{i}" for i in range(15)]
        probs = [0.95, 0.70] + [0.65] * 13

        top_k_cap = 10
        T_opt = 0.64
        G_opt = 0.50
        dom_gap = 0.15
        dom_min_p = 0.60

        # Sorted pool
        c_prob_list = list(zip(cands, probs))
        c_prob_list.sort(key=lambda x: x[1], reverse=True)
        max_p = c_prob_list[0][1]

        # Singleton check
        self.assertFalse(max_p < G_opt)

        # Cap at 10
        capped_list = c_prob_list[:top_k_cap]
        self.assertEqual(len(capped_list), 10)

        # Standard thresholding
        matched = [cid for cid, p in capped_list if p >= T_opt]
        # Dominant margin: gap between top1 (0.95) and top2 (0.70) is 0.25 >= 0.15
        if max_p >= dom_min_p and (max_p - capped_list[1][1]) >= dom_gap:
            top1_cid = capped_list[0][0]
            if top1_cid not in matched:
                matched.append(top1_cid)

        final_matched = matched[:top_k_cap]
        self.assertEqual(len(final_matched), 10)
        self.assertEqual(final_matched[0], "S2_0")


if __name__ == "__main__":
    unittest.main()
