"""
Adaptive TF-IDF Fallback Retrieval for Low-Candidate S1 Entities.
Part of Amazon ML Challenge 2026 - V5 Pipeline.

Implements Pass X (Name TF-IDF) and Pass Y (Address TF-IDF) for S1 entities that received
few or zero candidates from the 14 Union 5 deterministic/frequency passes.

Rules:
- Fits char_wb n-gram TF-IDF per country on ALL targets (offline or once in memory).
- At blocking time: only S1 with <= 5 Union 5 candidates receive fallback candidates.
- Dynamic Budget:
    count == 0  -> 30 candidates
    count in [1, 2] -> 20 candidates
    count in [3, 5] -> 15 candidates
    count in [6, 10] -> 10 candidates
    count > 10  -> 0 candidates (no fallback needed)
- Guardrails:
    - Pass X: Name cosine >= 0.65
    - Pass Y: Address cosine >= 0.65 + guardrail (postal compatible OR name token overlap >= 0.3)
"""

import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import polars as pl
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer

SRC_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SRC_DIR.parent
CONFIG_DIR = PROJECT_ROOT / "configs"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

COUNTRY_MAX_FEATURES = {
    "India": 80_000,
    "US": 60_000,
    "France": 30_000,
    "default": 50_000,
}

_NUMERIC_RE = re.compile(r"\b(\d{5,6})\b")


def extract_postal_code(addr: str) -> str:
    """Extract 5 or 6 digit postal code / PIN code from normalized address."""
    if not addr:
        return ""
    m = _NUMERIC_RE.search(addr)
    return m.group(1) if m else ""


class AdaptiveTFIDFFallback:
    """Adaptive TF-IDF retrieval engine per country."""

    def __init__(self):
        self.countries: List[str] = []
        self.name_vectorizers: Dict[str, TfidfVectorizer] = {}
        self.addr_vectorizers: Dict[str, TfidfVectorizer] = {}
        self.target_name_matrices: Dict[str, sparse.csr_matrix] = {}
        self.target_addr_matrices: Dict[str, sparse.csr_matrix] = {}
        self.target_ids: Dict[str, np.ndarray] = {}
        self.target_names: Dict[str, List[str]] = {}
        self.target_addrs: Dict[str, List[str]] = {}
        self.target_postals: Dict[str, List[str]] = {}
        self.is_fitted = False

    def fit_from_dataframe(self, targets_df: pl.DataFrame) -> None:
        """Fit TF-IDF vectorizers on targets dataframe per country.

        Expected columns: entity_id, country, norm_name, norm_addr
        """
        t0 = time.time()
        print("\n[AdaptiveTFIDF] Building per-country TF-IDF indexes for targets...")

        self.countries = targets_df["country"].unique().to_list()
        for country in self.countries:
            c_df = targets_df.filter(pl.col("country") == country)
            n_targets = len(c_df)
            if n_targets == 0:
                continue

            max_feat = COUNTRY_MAX_FEATURES.get(country, COUNTRY_MAX_FEATURES["default"])
            print(f"  Fitting {country} ({n_targets:,} targets, max_features={max_feat:,})...")

            c_ids = c_df["entity_id"].to_numpy()
            c_names = c_df["norm_name"].fill_null("").to_list()
            c_addrs = c_df["norm_addr"].fill_null("").to_list()
            c_postals = [extract_postal_code(a) for a in c_addrs]

            # 1. Name Vectorizer (char_wb n-grams)
            name_vec = TfidfVectorizer(
                analyzer="char_wb",
                ngram_range=(3, 5),
                max_features=max_feat,
                sublinear_tf=True,
                dtype=np.float32,
            )
            name_mat = name_vec.fit_transform(c_names)

            # 2. Address Vectorizer
            addr_vec = TfidfVectorizer(
                analyzer="char_wb",
                ngram_range=(3, 5),
                max_features=max_feat,
                sublinear_tf=True,
                dtype=np.float32,
            )
            addr_mat = addr_vec.fit_transform(c_addrs)

            self.name_vectorizers[country] = name_vec
            self.addr_vectorizers[country] = addr_vec
            self.target_name_matrices[country] = name_mat
            self.target_addr_matrices[country] = addr_mat
            self.target_ids[country] = c_ids
            self.target_names[country] = c_names
            self.target_addrs[country] = c_addrs
            self.target_postals[country] = c_postals

        self.is_fitted = True
        print(f"[AdaptiveTFIDF] Indexes built in {time.time() - t0:.2f}s across {len(self.countries)} countries.")

    @staticmethod
    def get_budget(current_cand_count: int) -> int:
        """Dynamic budget allocation based on existing Union 5 candidate count."""
        if current_cand_count == 0:
            return 30
        elif current_cand_count in (1, 2):
            return 20
        elif current_cand_count in (3, 4, 5):
            return 15
        elif current_cand_count in (6, 7, 8, 9, 10):
            return 10
        return 0

    def build_indexes(self, targets_path: Any) -> None:
        """Build indexes from a parquet or csv file path."""
        p = Path(targets_path)
        if p.suffix == ".parquet":
            df = pl.read_parquet(p)
        else:
            df = pl.read_csv(p, separator="\t")
        self.fit_from_dataframe(df)

    def query_fallback(
        self,
        s1_id: str,
        s1_country: str,
        s1_norm_name: str,
        s1_norm_addr: str,
        current_cand_count: int = 0,
        name_threshold: float = 0.65,
        addr_threshold: float = 0.65,
    ) -> List[Dict[str, Any]]:
        """API specified in AGENT_EXECUTION_PROMPT.md"""
        return self.query_fallback_for_s1(
            s1_id=s1_id,
            country=s1_country,
            norm_name=s1_norm_name,
            norm_addr=s1_norm_addr,
            current_cand_count=current_cand_count,
            name_threshold=name_threshold,
            addr_threshold=addr_threshold,
        )

    def get_fallback_candidates(
        self,
        s1_id: str,
        country: str,
        norm_name: str,
        norm_addr: str,
        current_cand_count: int = 0,
        name_threshold: float = 0.65,
        addr_threshold: float = 0.65,
    ) -> List[Dict[str, Any]]:
        """Return fallback candidates for low-candidate entity."""
        return self.query_fallback(
            s1_id=s1_id,
            s1_country=country,
            s1_norm_name=norm_name,
            s1_norm_addr=norm_addr,
            current_cand_count=current_cand_count,
            name_threshold=name_threshold,
            addr_threshold=addr_threshold,
        )

    def query_fallback_for_s1(
        self,
        s1_id: str,
        country: str,
        norm_name: str,
        norm_addr: str,
        current_cand_count: int = 0,
        name_threshold: float = 0.65,
        addr_threshold: float = 0.65,
    ) -> List[Dict[str, Any]]:
        """Query fallback candidates for a single S1 entity."""
        budget = self.get_budget(current_cand_count)
        if budget <= 0 or country not in self.name_vectorizers:
            return []

        candidates_map: Dict[str, Dict[str, Any]] = {}
        s1_postal = extract_postal_code(norm_addr)
        s1_name_tokens = set(norm_name.split()) if norm_name else set()

        # --- PASS X: Name TF-IDF Retrieval ---
        if norm_name and norm_name.strip():
            name_vec = self.name_vectorizers[country]
            name_mat = self.target_name_matrices[country]
            q_vec = name_vec.transform([norm_name])
            sims = (name_mat @ q_vec.T).toarray().ravel()

            top_indices = np.where(sims >= name_threshold)[0]
            if len(top_indices) > 0:
                top_scores = sims[top_indices]
                sort_order = np.argsort(-top_scores)[:budget]
                chosen_indices = top_indices[sort_order]
                chosen_scores = top_scores[sort_order]

                for rank, (idx, score) in enumerate(zip(chosen_indices, chosen_scores), start=1):
                    cand_id = self.target_ids[country][idx]
                    candidates_map[cand_id] = {
                        "s1_id": s1_id,
                        "cand_id": cand_id,
                        "blocked_by_pass_x": 1,
                        "blocked_by_pass_y": 0,
                        "tfidf_name_cosine": float(score),
                        "tfidf_name_rank": rank,
                        "tfidf_addr_cosine": 0.0,
                        "tfidf_addr_rank": 999,
                    }

        # --- PASS Y: Address TF-IDF Retrieval with Guardrails ---
        if norm_addr and norm_addr.strip():
            addr_vec = self.addr_vectorizers[country]
            addr_mat = self.target_addr_matrices[country]
            q_vec = addr_vec.transform([norm_addr])
            sims = (addr_mat @ q_vec.T).toarray().ravel()

            top_indices = np.where(sims >= addr_threshold)[0]
            if len(top_indices) > 0:
                top_scores = sims[top_indices]
                sort_order = np.argsort(-top_scores)[: (budget * 2)]
                ranked_indices = top_indices[sort_order]
                ranked_scores = top_scores[sort_order]

                accepted_y = 0
                for rank, (idx, score) in enumerate(zip(ranked_indices, ranked_scores), start=1):
                    cand_id = self.target_ids[country][idx]
                    c_postal = self.target_postals[country][idx]
                    c_name = self.target_names[country][idx]
                    c_name_tokens = set(c_name.split()) if c_name else set()

                    # Guardrail: Must be postal-compatible OR have token overlap in name
                    postal_compatible = bool(s1_postal and c_postal and s1_postal == c_postal)
                    token_overlap = (
                        len(s1_name_tokens & c_name_tokens) / max(1, min(len(s1_name_tokens), len(c_name_tokens)))
                        if s1_name_tokens and c_name_tokens
                        else 0.0
                    )

                    if not (postal_compatible or token_overlap >= 0.3):
                        continue

                    accepted_y += 1
                    if cand_id in candidates_map:
                        candidates_map[cand_id]["blocked_by_pass_y"] = 1
                        candidates_map[cand_id]["tfidf_addr_cosine"] = float(score)
                        candidates_map[cand_id]["tfidf_addr_rank"] = rank
                    else:
                        candidates_map[cand_id] = {
                            "s1_id": s1_id,
                            "cand_id": cand_id,
                            "blocked_by_pass_x": 0,
                            "blocked_by_pass_y": 1,
                            "tfidf_name_cosine": 0.0,
                            "tfidf_name_rank": 999,
                            "tfidf_addr_cosine": float(score),
                            "tfidf_addr_rank": rank,
                        }

                    if accepted_y >= budget:
                        break

        return list(candidates_map.values())

    def query_fallback_batch(
        self,
        s1_df: pl.DataFrame,
        cand_counts: Dict[str, int],
        name_threshold: float = 0.65,
        addr_threshold: float = 0.65,
    ) -> List[Dict[str, Any]]:
        """Run batch fallback retrieval on a dataframe of low-candidate S1 entities.

        Expected columns: entity_id, country, norm_name, norm_addr
        """
        all_fallback_pairs: List[Dict[str, Any]] = []
        if len(s1_df) == 0:
            return all_fallback_pairs

        t0 = time.time()
        print(f"[AdaptiveTFIDF] Processing {len(s1_df):,} low-candidate S1 entities...")

        s1_ids = s1_df["entity_id"].to_list()
        countries = s1_df["country"].to_list()
        names = s1_df["norm_name"].fill_null("").to_list()
        addrs = s1_df["norm_addr"].fill_null("").to_list()

        total = len(s1_ids)
        for i in range(total):
            sid = s1_ids[i]
            cnt = cand_counts.get(sid, 0)
            res = self.query_fallback_for_s1(
                s1_id=sid,
                country=countries[i],
                norm_name=names[i],
                norm_addr=addrs[i],
                current_cand_count=cnt,
                name_threshold=name_threshold,
                addr_threshold=addr_threshold,
            )
            if res:
                all_fallback_pairs.extend(res)

            if (i + 1) % 5000 == 0 or (i + 1) == total:
                print(f"  Processed {i + 1:,}/{total:,} S1 entities -> {len(all_fallback_pairs):,} fallback pairs")

        print(f"[AdaptiveTFIDF] Finished batch fallback in {time.time() - t0:.2f}s ({len(all_fallback_pairs):,} pairs added).")
        return all_fallback_pairs
