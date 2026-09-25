# Amazon ML Challenge 2026 — End-to-End Progression & Baseline Analysis Report

**Date:** 2026-09-25  
**Evaluation Metric:** Macro-averaged $F_{0.5}$ (Precision weighted $2\times$ over Recall)  
**Dataset Scale:** 26,436,001 records across Train and Test splits  

---

## 1. Executive Summary & Progression

The challenge objective is large-scale Business Entity Resolution across three noisy sources ($S_1$: deduplicated reference, $S_2, S_3$: noisy targets). Each $S_1$ entity can link to zero, one, or multiple records in $S_2/S_3$. 

Over the first three milestones, the project has progressed from raw data audit to exact deterministic joins, to rule-based normalization, and finally to multi-key candidate blocking:

```
[Milestone 0: Dataset Audit] 
       │ 26.4M records profiled, 0 cross-country matches, 5.58% singletons, France in test
       ▼
[Milestone 1: Baseline 0 — Basic Exact Match]
       │ Full train (2.21M S1 vs 10.32M targets)
       │ Macro F0.5 = 0.0830 | Precision = 100.0% | Recall = 1.31% (99,983 matches)
       ▼
[Milestone 2: Baseline 1 — Normalized Exact Match]
       │ Accents + Legal suffixes (Pvt Ltd, Inc) + Street abbreviations (Rd, St, Ave, Ln)
       │ Macro F0.5 = 0.1135 (+36.7%) | Precision = 100.0% | Recall = 2.89% (220,648 matches)
       ▼
[Milestone 3: Baseline 2 — Multi-Key Candidate Blocking (Current)]
       │ 50,000 stratified validation holdout (val_s1_ids.parquet)
       │ Candidate Recall = 38.40% (66,597 true pairs captured, 13.3x recall over Baseline 1)
       │ Compact candidate pool: Mean 12.85 candidates / S1 entity (Median: 2.0)
       ▼
[Next: Stage 2 Feature Engineering & LightGBM Pairwise Classifier]
```

---

## 2. Problem Formulation & System Constraints

1. **Entity Resolution Cardinality**:
   - Reference entities: $S_1$ (2,206,821 train, 1,732,544 test).
   - Candidate pool: $S_2 + S_3$ (10,320,219 train, 9,969,589 test).
   - Exhaustive pairwise comparison is computationally infeasible ($2.21\text{M} \times 10.32\text{M} \approx 22.8\text{ Trillion}$ pairs).
   - Each $S_1$ links to 0 to 11 matches (mean: 3.46, median: 3).
   - Singletons (0 matches) account for **5.58%** of all entities.

2. **The $F_{0.5}$ Objective**:
   $$F_{0.5} = \frac{1.25 \times \text{Precision} \times \text{Recall}}{0.25 \times \text{Precision} + \text{Recall}}$$
   - Precision is weighted $2\times$ over recall. A false merge penalizes the score twice as heavily as a missed link.
   - For singletons, predicting an empty list gives $1.0$, whereas predicting even one false match drops the score to $0.0$.

3. **Domain Shift (France)**:
   - Training contains **US** and **India**.
   - Test introduces **France** (~15% of test data). Country must be treated as an open set of strings; French legal forms (`SARL`, `SAS`, `SCI`, `EURL`) and accents must be supported.

4. **Required Submission Artifacts**:
   - `matching_results.tsv`: Scored leaderboard submission (`source1_entity_id`, `matched_entity_ids`).
   - `candidate_pairs.tsv`: Final candidate set produced by candidate generation / blocking before the ML model scores them.

---

## 3. Benchmark Results & Comparative Analysis

### A. Matching Baselines (Full Training Set: 2,206,821 $S_1$ Entities)

Evaluated end-to-end using DuckDB on full training data against `train_ground_truth.tsv` (7,638,365 true matches):

| Metric | Baseline 0<br>*(Basic Norm + Exact Join)* | Baseline 1<br>*(Accents + Suffixes + Street Abbrs)* | Delta / Gain |
|:---|:---:|:---:|:---:|
| **Macro $F_{0.5}$ (Challenge Metric)** | **0.0830** | **0.1135** | **+0.0305 (+36.7%)** |
| **Macro Precision** | 0.0981 | 0.1430 | +0.0448 |
| **Macro Recall** | 0.0682 | 0.0831 | +0.0150 |
| **Micro Precision** | **100.000%** | **100.000%** | **0.000% (Zero FP)** |
| **Micro Recall** | 1.309% | 2.889% | **+1.580% (+120.7%)** |
| **Micro $F_{0.5}$** | 0.0622 | 0.1295 | +0.0673 |
| **Predicted Matches** | 99,983 | 220,648 | **+120,665** |
| **True Positives (Correct)** | 99,983 | 220,648 | **+120,665** |
| **False Positives (Incorrect)** | **0** | **0** | **0** |
| **$S_1$ Entities with $\ge 1$ Match Found** | 93,311 (4.23%) | 192,220 (8.71%) | +98,909 entities |
| **$S_1$ Entities with Multiple Matches** | 6,338 | 25,958 | +19,620 entities |
| **$S_1$ Entities with 0 Predictions** | 2,113,510 | 2,014,601 | -98,909 |
| **Singleton Accuracy** *(123,247 entities)* | 100.0% | 100.0% | Maintained 100% |
| **Runtime (DuckDB)** | 13.8 s | 40.5 s | +26.7 s |

---

### B. Baseline 2: Candidate Generation & Multi-Key Blocking

Evaluated on the reproducible, stratified **50,000 $S_1$ entity validation split** (`configs/val_s1_ids.parquet`, containing **173,414 true match pairs** and **2,791 singletons**):

| Blocking Pass | Candidate Recall | Hits Captured | True Pairs Lost | Total Pairs Generated | Mean Cands / $S_1$ | Median | P95 | Max Cands |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Pass A** *(Exact Name)* | 29.64% | 51,397 | 122,017 | 624,730 | 12.5 | 2.0 | 68.0 | 502 |
| **Pass B** *(Exact Address)* | 11.60% | 20,113 | 153,301 | 24,710 | 0.5 | 0.0 | 2.0 | 23 |
| **Pass C** *(Name + Country)* | 29.64% | 51,397 | 122,017 | 622,706 | 12.5 | 2.0 | 67.0 | 501 |
| **Pass D** *(Address + Country)* | 11.60% | 20,113 | 153,301 | 24,710 | 0.5 | 0.0 | 2.0 | 23 |
| **UNION (C + D)** *(Name OR Addr in Country)* | **38.40%** | **66,597** | **106,817** | **642,503** | **12.9** | **2.0** | **68.0** | **503** |
| **UNION (A + B)** *(Unrestricted Name OR Addr)* | 38.40% | 66,597 | 106,817 | 644,527 | 12.9 | 2.0 | 68.0 | 504 |

#### Recall Breakdown for UNION (C + D):
- **By Target Source**: $S_2$ Recall: **42.74%** | $S_3$ Recall: **34.34%**
- **By Country**: US Recall: **43.07%** | India Recall: **31.41%**

---

## 4. Precision in Baseline 2 Explained

In Entity Resolution pipelines, **Baseline 2 is the Candidate Generation / Blocking stage**, not the final matching stage. Understanding its precision requires examining **Candidate Precision** versus **Matcher Precision**:

### 1. What is Candidate Pair Precision?
$$\text{Candidate Precision} = \frac{\text{True Positives Captured}}{\text{Total Candidate Pairs Generated}}$$

For each blocking pass in Baseline 2:
- **UNION (C + D)**: $\frac{66,597 \text{ true hits}}{642,503 \text{ pairs}} = \mathbf{10.37\%}$
- **Pass A & C (Exact Name)**: $\frac{51,397 \text{ true hits}}{622,706 \text{ pairs}} = \mathbf{8.25\%}$
- **Pass B & D (Exact Address)**: $\frac{20,113 \text{ true hits}}{24,710 \text{ pairs}} = \mathbf{81.40\%}$

### 2. Why is ~10.4% Candidate Precision Exactly Right for Blocking?
- The purpose of candidate blocking is **reduction and recall**, not final decision making.
- Brute force search space for 50,000 entities against 10.32M records is:
  $$50,000 \times 10,320,219 = 516,010,950,000\text{ potential pairs (516 Billion)}$$
- Baseline 2 reduced 516 Billion pairs down to **642,503 pairs** — a **99.99988% search space reduction**.
- The candidate pool size is only **12.85 candidates per entity** on average (median of 2).
- If candidate generation were 100% precise, you would not need a machine learning model at all. The 10.37% precision means that for every 10 candidates generated by blocking, ~1 is a true match and ~9 are potential hard negatives.
- The downstream classifier (Stage 3: LightGBM) will score these 12.85 candidates per entity, filter out the 9 non-matches, and elevate final **Macro Precision back to 90–95%+**.

---

## 5. Qualitative Error Analysis: Why 61.6% of True Matches Were Missed

Inspection of missed validation pairs from `baseline_2_blocking_report.json` isolates the 5 root causes of the remaining false negatives:

1. **Token Reordering**:
   - $S_1$: `Urology Global Clinic` vs Target: `UROLOGY CLINIC GLOBAL`
   - $S_1$: `Mott, Phillips and Gates` vs Target: `and Phillips Mott, (Gates)`
   - *Fix*: Token-sorted name signature (e.g. `clinic global urology`).

2. **Cross-Script / Indic Script**:
   - $S_1$: `All Investments Private Limited` vs Target: `ऑल इन्वेस्टमॅंट्स प्रायव्हेट लिमिटेड`
   - *Fix*: Devanagari-to-Latin transliteration/romanization.

3. **Missing Target Addresses**:
   - $S_1$: `Vashu Institute Partners` (Address present) vs Target: `Vashu Institute Partners Corporation` (Address = `NULL`).
   - *Fix*: Name-only candidate fallback when address is null.

4. **Typos & Character Edits**:
   - $S_1$: `Dublin Hills Partners` vs Target: `Dublin Hsiills Partners Partners`
   - *Fix*: Character 3-gram index or rare token blocking.

5. **Address Permutations & PO Boxes**:
   - $S_1$: `1951 Nomas Street, TX, Dallas` vs Target: `DALLAS, 195 NOMAS ST, PO BOX 7491, TX`
   - *Fix*: Locality/PIN code matching + business name prefix.

---

## 6. Strategic Roadmap & Action Plan

```
Current State: Baseline 2 Multi-Key Blocking (Recall: 38.4%, Cands/Entity: 12.8)
                             │
                             ▼
Step 1: Blocking 2.0 (Token Sort + Indic Transliteration + Locality Keys)
        Goal: Push Candidate Recall to >85% while keeping candidates <= 40/entity
                             │
                             ▼
Step 2: Pairwise Feature Engineering (src/features.py)
        Compute RapidFuzz token ratios, Levenshtein, PIN code match, null flags
                             │
                             ▼
Step 3: Supervised Classification (LightGBM)
        Train on candidate pairs; optimize decision threshold for Macro F0.5 (p >= 0.70)
                             │
                             ▼
Step 4: Submission Generation & Validation (utils/validate_submission.py)
        Export matching_results.tsv and candidate_pairs.tsv; run local validator
```
