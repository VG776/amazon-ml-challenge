# Scalable Multi-Source Business Entity Resolution (Amazon ML Challenge 2026)

A scalable, leakage-safe Machine Learning pipeline for **Multi-Source Business Entity Resolution** across **26.4 million records**, built for the **Amazon ML Challenge 2026**.

---

## Executive Summary

Given a deduplicated reference source (**Source 1**) and two noisy, uncurated business directories (**Source 2** and **Source 3**), the task is to identify all matching records across sources under **open-set domain shift** (the test set introduces `France`, which is absent from training).

Starting from an exact-match baseline (**Macro $F_{0.5} = 0.0830$**), this pipeline achieves **Macro $F_{0.5} = 0.8066$** (**Macro Precision = 0.8936**, **Macro Recall = 0.6583**) on a stratified 50,000-entity validation split:

1. **Deterministic Linguistic Normalization** (`src/normalize.py`): Unicode NFKD diacritic stripping, corporate suffix standardization (`pvt ltd`, `inc`, `corp`, `llc`), and street abbreviation normalization.
2. **High-Precision Multi-Pass Blocking** (`src/blocking.py`, `src/blocking_v2.py`): Seven complementary inverted-index passes in **DuckDB**, reducing a $\sim 5.16 \times 10^{11}$ Cartesian search space to **1.46M candidate pairs** (**29.9 candidates per S1 entity**) with **69.70% candidate recall**.
3. **44-Dimensional Pairwise Feature Engineering** (`src/features.py`, `src/features_v2.py`): Vectorized string similarities, token overlap metrics, length ratios, geographic indicators, and blocking provenance flags.
4. **Pairwise LightGBM Classifier** (`src/train_lgbm.py`, `src/train_lgbm_v2.py`): Trained on 1.49M candidate pairs from 49,999 disjoint training S1 entities.
5. **Macro $F_{0.5}$ Threshold Calibration** (`src/tune_threshold.py`, `src/tune_threshold_v2.py`): Optimizes the decision threshold ($T^* = 0.74$ for v2) to prioritize precision ($2\times$ over recall).

---

## Pipeline Evolution & Results

| Stage | Description | Macro $F_{0.5}$ | Candidate Recall |
| :--- | :--- | :---: | :---: |
| **Baseline 0** | Raw exact join on `(country, name, address)` | 0.0830 | 1.31% |
| **Baseline 1** | Deterministic linguistic normalization | 0.1135 | 2.89% |
| **v1 Pipeline** | Initial multi-pass blocking + LightGBM (`T* = 0.56`) | 0.6961 | 52.09% |
| **v2 Pipeline** | 7-pass DuckDB blocking + 44-dim features + LightGBM v2 (`T* = 0.74`) | **0.8066** | **69.70%** |

---

## Repository Structure

```text
amazon-ml-challenge/
├── configs/
│   ├── train_s1_ids.parquet      # Disjoint 49,999 S1 training entity IDs
│   └── val_s1_ids.parquet        # Stratified 50,000 S1 validation entity IDs
├── models/
│   ├── lgbm_pairwise.pkl / .txt  # v1 LightGBM model
│   └── lgbm_pairwise_v2.pkl/.txt # v2 LightGBM model (Macro F0.5 = 0.8066)
├── src/
│   ├── audit.py                  # DuckDB dataset profiling across 26.4M records
│   ├── normalize.py              # Language-agnostic text & address normalization
│   ├── blocking.py / blocking_v2.py         # Multi-pass DuckDB candidate generation
│   ├── features.py / features_v2.py         # Pairwise feature engineering (v2: 44 dims)
│   ├── train_lgbm.py / train_lgbm_v2.py     # LightGBM pairwise training
│   ├── tune_threshold.py / tune_threshold_v2.py # Macro F0.5 threshold optimization
│   ├── evaluate.py               # Validation scoring (Macro F0.5, Precision, Recall)
│   └── matcher.py                # End-to-end inference & submission generation
├── utils/
│   └── validate_submission.py    # Submission format & constraint validator
├── LICENSE                       # MIT License
├── requirements.txt              # Python dependencies
├── .gitignore
└── README.md
```

---

## Setup & Usage

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Dataset Placement
Place the challenge `.tsv` files under `dataset/train/` (`train_source1.tsv`, `train_source2.tsv`, `train_source3.tsv`, `train_ground_truth.tsv`) and `dataset/test/` (`test_source1.tsv`, `test_source2.tsv`, `test_source3.tsv`).

### 3. Run the v2 Pipeline
```bash
# 1. Generate candidate pairs via 7-pass DuckDB blocking
python3 src/blocking_v2.py

# 2. Compute 44-dimensional pairwise features
python3 src/features_v2.py

# 3. Train LightGBM v2 pairwise classifier
python3 src/train_lgbm_v2.py

# 4. Calibrate decision threshold for Macro F0.5
python3 src/tune_threshold_v2.py

# 5. Validate submission format
python3 utils/validate_submission.py
```

---

## Author & License
- **Author**: [VG776](https://github.com/VG776)
- **License**: [MIT](LICENSE)
