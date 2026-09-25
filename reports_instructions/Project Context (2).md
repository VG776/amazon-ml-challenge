# Amazon ML Challenge 2026 — Project Context

## Status

**Project:** Amazon ML Challenge 2026  
**Started:** 2026-09-25  
**Challenge window:** 2026-09-25 → 2026-09-27  
**Primary objective:** Build a high-precision business-entity matching system across three noisy data sources.

This note is the persistent project context for future work. Update it as implementation decisions, experiments, and results are established.

## Problem

The task is entity resolution across three sources:

- **S1:** reference entities.
- **S2 / S3:** noisy records that may correspond to entities in S1.
- For each S1 entity, determine **zero, one, or multiple** matching records from S2/S3.

Noise is expected primarily in:

- business names
- addresses
- abbreviations and legal suffixes
- spelling errors / typos
- transliterations
- missing address components
- reordered tokens
- landmark-style addresses and other formatting variation

The submission requires:

- `matching_results.tsv`
- `candidate_pairs.tsv`

Every S1 entity must receive exactly one row in the final matching output, including entities for which no match is found.

## Evaluation

The primary metric is **macro F0.5**. Precision is therefore weighted more heavily than recall.

Implication for modeling:

> False merges are expensive. The system should prefer conservative, evidence-backed matches over aggressive matching.

Candidate generation is also a hard constraint: a true pair excluded during blocking cannot be recovered by the downstream matcher.

## Important Generalisation Constraint

The test set introduces **France**, while training data contains **US and India**.

Therefore:

- do not hard-code the training countries;
- treat country as an open-set field;
- avoid assumptions that country distributions in training exhaust the test domain.

## Scale / Systems Constraint

The problem is large enough that exhaustive pairwise comparison is not the intended practical approach.

The working architecture should therefore separate:

1. normalization
2. candidate generation / blocking
3. candidate scoring
4. conservative decision thresholds
5. submission generation
6. validation

The expensive model should operate on a small candidate set rather than on every possible S1×S2/S3 pair.

## Initial Technical Direction

The current working hypothesis is a **multi-pass entity-resolution pipeline**, not an end-to-end LLM matcher.

### Stage 1 — Normalisation

Build reusable canonical representations for:

- business names
- addresses
- country / locality fields

Potential operations:

- Unicode normalization
- lowercasing
- punctuation and whitespace normalization
- legal-suffix normalization
- abbreviation normalization
- transliteration-aware representations
- token sorting / token-set representations
- preserving both raw and normalized forms

Do not destroy information during normalization. Keep multiple representations where useful.

### Stage 2 — Multi-pass blocking

Use several complementary blocking strategies so that no single heuristic becomes a recall bottleneck.

Candidate blocks may include:

- normalized name prefixes / signatures
- rare name tokens
- locality / country
- address components
- character n-gram indexes
- phonetic or transliteration keys where justified

The candidate generator should be evaluated independently for **candidate recall**, not only final F0.5.

### Stage 3 — Candidate scoring

For each candidate pair, combine evidence from:

- business-name similarity
- address similarity
- token overlap
- character-level similarity
- geographic/locality consistency
- country consistency
- exact or near-exact component matches
- missing-field patterns

Start with interpretable features and a lightweight classifier/ranker before considering a larger model.

### Stage 4 — Conservative matching

Because F0.5 prioritizes precision:

- use validation data to select thresholds;
- consider different thresholds for high-confidence and ambiguous matches;
- avoid forcing a match when evidence is weak;
- preserve the possibility of multiple matches where the task permits them.

### Stage 5 — Validation

Before submission, automatically check:

- every S1 ID is represented exactly once in `matching_results.tsv`;
- output schema and delimiters;
- duplicate pairs;
- impossible/self-inconsistent matches;
- candidate-pair coverage;
- score distributions;
- match-count distribution;
- confidence distribution;
- country/site breakdown;
- manually inspect high-confidence false-positive patterns.

## Modeling Strategy — Current Hypothesis

A strong baseline should be:

`normalize → multi-pass block → fuzzy/string features → lightweight classifier/ranker → conservative threshold`

Potential scoring models:

- logistic regression
- LightGBM / XGBoost-style tree model
- calibrated pairwise classifier

A larger language model should only be introduced if it provides measurable improvement after candidate generation. It should not be used as a substitute for blocking.

## Critical Experiments

Prioritize experiments that answer structural questions:

1. How much candidate recall is lost by each blocking rule?
2. Which normalization operations increase true-pair similarity without increasing false-pair similarity?
3. Which name/address features provide independent signal?
4. How does precision change as the decision threshold changes?
5. Does a learned pairwise scorer outperform a deterministic weighted similarity score?
6. Does adding an LLM/reranker improve validation F0.5 enough to justify its cost?
7. How does performance change by country and data source?
8. What false-positive patterns dominate the errors?

## Risks

### Candidate-generation recall

The largest architectural risk is accidentally blocking out true matches. Final-model improvements cannot recover excluded pairs.

### Over-normalization

Aggressive normalization can collapse distinct businesses into the same representation and increase false positives.

### Training-country assumptions

Hard-coding US/India-specific rules risks failure on France and other unseen distributions.

### Precision/recall mismatch

Optimizing recall alone is inappropriate for the F0.5 objective.

### LLM overuse

Sending huge numbers of pairs through an LLM is likely to be computationally and operationally inefficient. LLMs should be reserved for a small ambiguous candidate set if experiments justify them.

## Dataset Audit — 2026-09-25

The local dataset has been fully audited in WSL using DuckDB. Total rows across training and test splits: **26,436,001**.

### Dataset sizes

| Dataset | Rows | Null names | Null addresses | Distinct names |
|---|---:|---:|---:|---:|
| train_source1 | 2,206,821 | 0 | 0 | 1,539,229 |
| train_source2 | 5,034,616 | 0 | 168,967 (3.36%) | 4,402,009 |
| train_source3 | 5,285,603 | 0 | 175,916 (3.33%) | 4,651,609 |
| train_ground_truth | 2,206,821 | — | 123,247 empty (5.58%) | 2,206,821 S1 IDs |
| test_source1 | 1,732,544 | 0 | 0 | 1,234,912 |
| test_source2 | 4,887,273 | 0 | 129,408 (2.65%) | 4,311,041 |
| test_source3 | 5,082,316 | 0 | 136,098 (2.68%) | 4,521,929 |

### Country structure

Training contains US (~60%) and India (~40%). Test contains India (~47.3%), US (~38.3%), and France (~14.4–15.0%).

Ground truth contains **7,638,365 true match pairs** and the audit found **zero cross-country matches**: all observed training matches are within country. Country blocking therefore appears to be a very strong first-stage constraint. However, the zero-cross-country result is an empirical training observation, not proof about unseen test labels; keep the country rule configurable and validate its candidate recall before treating it as immutable.

France is a genuine test distribution shift. The normalization layer must support French accents, legal forms such as SARL/SAS/SCI/EURL, and French address conventions without hard-coded country assumptions.

Indian S2/S3 records can appear in Devanagari while S1 may use Latin script. Cross-script matching therefore needs a transliteration/phonetic path in addition to ordinary Latin normalization.

### Ground-truth cardinality

- 123,247 S1 entities (5.58%) have **zero matches**.
- 2,083,574 (94.42%) have at least one match.
- Mean matches per S1: 3.461; median: 3; P95: 6; maximum: 11.
- True matches: S2 = 3,693,619; S3 = 3,944,746.
- No dangling matched IDs and no duplicate matched IDs were found.

Singletons are especially important under macro F0.5: predicting no match is correct for them, while an unsupported false positive can turn that entity's contribution into a zero. This makes conservative matching particularly important.

### Important audit-derived design constraints

- S2/S3 addresses are missing for ~3% of training records and ~2.7% of test records. Name-only blocking is mandatory.
- S2/S3 contain duplicate attribute groups, so exact normalized names cannot be treated as unique identifiers.
- Match cardinality reaches 11. Therefore a blanket candidate cap of 50–100 should be treated as a hypothesis to measure, not a fixed design constraint.
- The key blocking metric is **true-pair candidate recall**, measured separately from final F0.5.

### Validation plan

Use a fixed S1-level validation holdout (initially 50k–100k entities), stratified by country and singleton status. Train pairwise models only on the remaining S1 entities. For validation, generate candidates first and then label candidate pairs against ground truth; this produces both positives and realistic hard negatives.

Report at minimum:

- candidate recall overall and by country/source;
- candidates per S1 distribution (median/P95/max);
- positive-pair survival by blocking pass;
- precision, recall and macro F0.5 at thresholds;
- singleton false-positive rate;
- performance by country and target source.

### Current Project State

As of 2026-09-25:

- Full dataset audit is complete in WSL/DuckDB.
- Organiser Q&A constraints have been incorporated.
- **Milestone 1 is complete: exact normalized matching baseline has been implemented and evaluated on the full training set.**
- Baseline code changes: `src/normalize.py`, `src/evaluate.py`, `src/matcher.py`.
- Baseline report: `outputs/baseline_exact_report.json`.

### Milestone 1 — Exact Matching Baseline

The first baseline intentionally avoided ML and complicated candidate generation. It normalized business names and addresses using deterministic cleaning (lowercase, punctuation-to-space, whitespace collapse), then matched S1 to S2/S3 when normalized name, normalized address, and country were equal.

Full training results:

| Metric | Result |
|---|---:|
| S1 records evaluated | 2,206,821 |
| Target records evaluated | 10,320,219 |
| Runtime | 93.7 s |
| Ground-truth matches | 7,638,365 |
| Predicted matches | 43,238 |
| True positives | 43,236 |
| False positives | 2 |
| Micro precision | 99.995% |
| Micro recall | 0.57% |
| Macro precision | 0.0746 |
| Macro recall | 0.0612 |
| Macro F0.5 | 0.0678 |
| S1 records with 0 predictions | 2,165,389 (98.12%) |
| S1 records with >1 predictions | 1,752 (0.08%) |

The baseline is therefore **extremely precise but far too strict**. The main problem is recall, not the reliability of exact matches.

Observed false-negative patterns include:

- legal suffix differences: `Pvt Ltd` vs `Private Limited`, added `LP`, etc.;
- address abbreviations such as `Avenue` vs `Ave`;
- reordered name tokens;
- omitted address components;
- accents/Unicode differences;
- cross-script representations such as Latin vs Bengali.

Only two false positives were observed. They highlight the risk of over-normalization, particularly around similar names and legal suffixes.

### Next Step

Do **not** jump directly to ML. The next experiment is **Baseline 1: improved deterministic normalization + exact matching**. Measure whether legal-suffix normalization, safe address abbreviations, and Unicode/accent normalization improve recall while preserving precision.

Working progression:

```
Exact matching
    ↓
Better normalization
    ↓
Token / fuzzy similarity
    ↓
Combined name + address features
    ↓
Simple ML model
    ↓
More advanced candidate generation/models only if justified
```

Do not assume a target such as 95% candidate recall before measuring it. Follow: **start simple → measure → inspect errors → make one change → measure again.**

## Organiser Q&A — Strategy-Relevant Clarifications (2026-09-25)

The organiser response sheet was reviewed. The following answers materially affect the solution design.

### Compute / platform

- **SageMaker/AWS is optional.** Development may be done on other platforms; judging is based on results and reproducible code. The $200 AWS credits are optional support.
- Therefore local WSL development is fully compliant. Do not spend challenge time fixing SageMaker unless AWS is later useful for scaling.

### Model / licensing constraints

- Open-weight pretrained models are allowed only if **MIT or Apache-2.0 licensed**, **≤8B parameters**, and run **offline**.
- Every model used independently must satisfy the limit/license, including embedders, rerankers, matchers, and preprocessing/augmentation models.
- Models may be fine-tuned only on the provided data.
- Hosted Claude/Gemini/ChatGPT APIs are prohibited.
- External data injection is prohibited: external databases, APIs, geocoding/entity lookup, internet-sourced augmentation, and packages bundling external geographic/postal/business datasets are disallowed.
- Pure algorithmic libraries such as RapidFuzz, jellyfish, scikit-learn, LightGBM and pandas are explicitly allowed.
- Small hand-written normalization dictionaries are allowed.
- **AI coding assistants are allowed.**

### Unsupervised use of the provided test data

This is a major useful clarification:

- It is allowed to compute **unsupervised statistics on the provided test records**, including TF-IDF, token frequencies, and blocking indexes.
- Self-training and generating synthetic pairs from the provided records are also allowed.

This means the production/test pipeline can build corpus-level indexes from S2/S3 test data rather than restricting all preprocessing statistics to training data.

### Candidate-pair semantics

The organisers explicitly clarified that:

- candidate_pairs.tsv is the **final candidate set actually fed to the matching model for inference**; in a cascade, it is the input to the first scoring model.
- Every ID appearing in matching_results.tsv must also appear in candidate_pairs.tsv.
- One S1 entity can match **many** S2/S3 records.
- We must include every S2/S3 ID believed to refer to the same business; content-identical records should not be collapsed to only the top match.
- Correct IDs are credited individually and incorrect IDs are penalized under precision-weighted beta=0.5.
- matching_results.tsv is uploaded for leaderboard scoring; candidate_pairs.tsv is included in the final zipped package.
- Row order in the submission file may be changed.
- Up to **5 submissions per team per day** are allowed.
- The public score is visible during the competition; the private score is used for final ranking after the competition.

### France / country handling

The organisers confirmed:

- **France is test-only and appears in both public and private test splits.**
- Country must be treated as an **open set of strings**; do not hard-code only US/India.
- Country may be used as a feature and script detection is allowed.
- Every test entity must appear in the submission.

## Strategy Changes From Q&A

### 1. Keep the entire system local for now

SageMaker provides no judging advantage by itself. Local WSL + DuckDB/Polars is the default execution environment.

### 2. Use test-corpus statistics in production

We can safely build:

- token-frequency indexes
- TF-IDF vocabulary/statistics
- character n-gram indexes
- blocking indexes
- other unsupervised corpus statistics

directly from the supplied test S2/S3 records.

This is especially useful at 26M-row scale because we can construct indexes once and reuse them for all S1 queries.

### 3. Candidate generation is now an explicit submission artifact

The candidate pipeline should end at:

S1 → blocking/cascade → final candidate set → candidate_pairs.tsv

Then:

candidate set → scoring model → matching_results.tsv

Candidate generation should therefore be evaluated as a first-class component. A candidate pair omitted from candidate_pairs.tsv cannot be selected later.

### 4. Multiple true matches are intentional

Do not design the scorer as a top-1 entity matcher. The output is a **set/list of S2/S3 records per S1**, potentially several records.

The model should independently decide whether each candidate is a match, with calibrated conservative thresholds.

### 5. Self-supervision becomes attractive

Because synthetic pairs and self-training on provided records are explicitly allowed, we can later generate additional training examples from high-confidence transformations such as:

- exact normalized duplicates across sources
- controlled corruption of names/addresses
- duplicate/near-duplicate records within S2/S3
- cross-script variants where the transformation is observable from the supplied data

This should come **after** the supervised baseline, not before.

## Revised Near-Term Plan

1. Flatten ground truth into positive S1–S2/S3 pairs.
2. Create a fixed S1-level validation split stratified by country and singleton status.
3. Implement exact normalization baseline.
4. Implement country-partitioned candidate generation.
5. Measure candidate recall and candidate-count distributions.
6. Add multi-pass name/address blocking.
7. Build pairwise similarity features and LightGBM baseline.
8. Tune independent match thresholds against macro F0.5.
9. Generate candidate_pairs.tsv from the final candidate cascade.
10. Use the public leaderboard as an external validation signal, with the five-daily-submission limit treated as an experimental budget.
11. Only then test embeddings / offline open-weight reranking if they provide measurable incremental value.

## Current Working Architecture

26.4M records
    ↓
country/script-aware normalization
    ↓
corpus statistics + multi-pass blocking
    ↓
candidate_pairs.tsv
    ↓
cheap pairwise features
    ↓
LightGBM / calibrated classifier
    ↓
per-candidate probability
    ↓
precision-oriented threshold
    ↓
multiple matches per S1
    ↓
matching_results.tsv

Optional later cascade:

ambiguous candidates
    ↓
offline licensed embedding / reranker (≤8B)
    ↓
final threshold

Do not introduce the expensive model until the cheap cascade has a measured baseline.

## Source Material

Problem statement:
https://d8it4huxumps7.cloudfront.net/files/6ab5628d5a817_amazon_ml_challenge_problem_statement.pdf

Challenge video:
https://d8it4huxumps7.cloudfront.net/files/6ab509c5b7036_ml_challenge_2026_video.mp4

## Working Principle

For this project, prioritize:

**candidate recall → discriminative pair features → precision-aware thresholding → reproducible validation**

Avoid premature model complexity. Every major change should be justified by a measurable validation improvement.

## Current Milestone — Baseline 2.1: Sorted-token blocking

Baseline 2 showed that many missed pairs share the same name tokens but in different orders. The next experiment is intentionally narrow: add one new blocking pass based on an alphabetically sorted version of the normalized name.

Example:

"Martie Gunter Heartland Peoples Inc"
→ "gunter heartland inc martie peoples"

This should allow records with the same name tokens in different orders to share a blocking key without using fuzzy matching.

The experiment is a controlled change:
- preserve all Baseline 2 passes;
- add **Pass E: sorted normalized name**;
- compare Baseline 2 union vs Baseline 2 union + Pass E;
- measure both candidate recall and candidate-set growth;
- inspect collisions from common sorted-token keys;
- do not add fuzzy scoring, character n-grams, phonetic matching, embeddings or LightGBM yet.

The purpose is to determine whether token reordering is a sufficiently important failure mode to justify its candidate-set cost.

## Baseline 2 — Scalable Exact Blocking

A fixed validation split was created:
- 50,000 S1 entities.
- Seed = 42.
- Stratified by country and singleton status.
- US = 30,000; India = 20,000.
- Singletons = 2,791 (5.58%).
- True validation links = 173,414.
- All 10,320,219 S2/S3 training target records were indexed.

Four blocking passes were implemented:
- **Pass A:** exact normalized name.
- **Pass B:** exact normalized address.
- **Pass C:** exact normalized name + country.
- **Pass D:** exact normalized address + country.

Country variants did not recover additional true matches on validation, but they removed irrelevant cross-country candidates, so country was retained as an efficiency constraint rather than a source of recall.

The Baseline 2 union was exact name OR exact address, country-scoped where applicable.

| Blocking pass | Candidate recall | Mean candidates/S1 | Median | P95 | Max |
|---|---:|---:|---:|---:|---:|
| Exact name | 29.64% | 12.5 | 2 | 68 | 502 |
| Exact address | 11.60% | 0.5 | 0 | 2 | 23 |
| Name + country | 29.64% | 12.4 | 2 | 67 | 501 |
| Address + country | 11.60% | 0.5 | 0 | 2 | 23 |
| **Union** | **38.40%** | **12.8** | **2** | **68** | **503** |

The union contained **642,503 candidate pairs**.

For the 50,000 validation entities, exhaustive comparison would have required approximately 516 billion S1×target comparisons. Indexed blocking reduced this to 642,503 candidate pairs, a reported **99.99988% search-space reduction**.

Runtime:
- target indexing: 89.96 s one-time setup;
- validation S1 normalization: 2.87 s;
- four blocking passes + union: 4.63 s;
- candidate TSV generation: 1.02 s;
- end-to-end: 111.08 s.

Interpretation: this is the first scalable candidate-generation baseline. It retains a very small candidate set while recovering 38.4% of true links.

### Baseline 2 error analysis

Representative true links missed by exact blocking:

1. **Word-order inversion / suffix variation**
   - S1: "Martie Gunter Heartland Peoples, Inc"
   - S2: "GUNTER, MARTIE HEARTLAND PEOPLES, INCORPORATED"

2. **Added/truncated name tokens**
   - S1: "Nodynnet Inc"
   - S2: "Nodynnet Inc Center"

3. **Domain name vs legal company name**
   - S1: "Optum Ltd"
   - S2: "optum.com"

4. **Cross-script**
   - S1: "Bharat International Limited"
   - S2: "भारत इंटरनेशनल लिमिटेड"

5. **Spelling error / address variation**
   - S1: "Long Packaging LLC"
   - S2: "Long Parkagig LLC"

These examples directly motivated the sorted-token experiment.

## Current Decision Rules

1. Do not jump to ML because recall is low; first determine whether true pairs are entering the candidate set.
2. Every blocking improvement must be measured for both recall and candidate-set size.
3. Do not blindly target a candidate-recall number; measure the actual tradeoff.
4. Do not allow exhaustive S1 × S2/S3 comparison; use indexed blocking.
5. Do not over-normalize; preserve distinctions unless validation shows the change is safe.
6. Keep country open-set; country can reduce search space but must not be hard-coded to US/India.
7. Keep multiple true matches; the scorer must eventually classify candidates independently rather than force top-1.
8. Do not introduce embeddings/LLMs until classical blocking and scoring have measurable limits.
9. Use a fixed validation set for controlled experiments.
10. Change one major thing at a time.

## Current Project Structure

amazon-ml-challenge/
├── data/
│   ├── raw/           # local dataset, git-ignored
│   └── processed/     # intermediate data, git-ignored
├── src/
│   ├── audit.py
│   ├── normalize.py
│   ├── blocking.py
│   ├── features.py
│   ├── matcher.py
│   └── evaluate.py
├── notebooks/
├── outputs/
├── configs/
└── requirements.txt

Current Baseline 2 artifacts:
- src/blocking.py
- configs/val_s1_ids.parquet
- outputs/val_candidate_pairs.tsv
- outputs/baseline_2_blocking_report.json

The next experiment should additionally produce:
- outputs/val_candidate_pairs_v2_1.tsv
- outputs/baseline_2_1_sorted_token_report.json

## Next Milestone

Complete Baseline 2.1 sorted-token blocking and inspect:
- incremental candidate recall;
- incremental candidate count;
- largest blocking-key collisions;
- true matches newly recovered;
- remaining missed-match patterns.

Only after this measurement should the next blocking/scoring technique be selected.
