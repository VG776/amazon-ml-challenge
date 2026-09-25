# Documentation Rules — Amazon ML Challenge 2026

## Purpose

This file defines how project documentation must be maintained while the Amazon ML Challenge 2026 Business Entity Resolution work continues.

The goal is that another person or agent can open the repository at any point and understand:
- what has been completed
- what was tested
- what the measured results were
- why decisions were made
- what should happen next
- which artifacts contain the evidence

Documentation should be updated continuously, not reconstructed at the end.

---

# 1. Source of Truth

Treat the repository artifacts and measured experiment outputs as the source of truth.

Do not document an experiment until it has actually run.

Do not replace measured results with expectations, estimates, or theoretical claims.

If a result is uncertain, label it as uncertain.

If an agent makes an inference, explicitly distinguish it from a measured result.

---

# 2. Required Documentation Locations

Maintain these files where applicable:

`HANDOFF.md`
- Current state and instructions for the next person/agent.
- Update after every meaningful milestone.

`Documentation_template.md`
- Competition-facing technical documentation.
- Describe the final methodology, experiments, architecture, and results.
- Keep it clean and presentation-ready.

`GPT-CHANGELOG.md`
- Compact chronological record of meaningful documentation/project-state changes.
- Do not dump full experiment logs here.

Experiment-specific evidence belongs in machine-readable artifacts under `outputs/`.

Examples:
- `outputs/*_report.json`
- `outputs/*_sample.csv`
- `outputs/*.parquet`

---

# 3. Update Rule

Update documentation whenever one of these happens:

- a baseline is completed
- a blocking pass is added or removed
- a model is trained
- a meaningful feature set is added/removed
- an evaluation protocol changes
- a major experiment produces a decision
- a submission is made
- a submission changes the project direction
- a major failure mode is discovered
- a final architecture decision is made

Do NOT update documentation for every small code edit.

A bug fix only needs documentation if it changes results, reproducibility, behavior, or methodology.

---

# 4. Every Experiment Must Record

For every meaningful experiment, record:

### Experiment identity
- experiment name/version
- date
- command used
- relevant commit/hash if available

### Purpose
One or two sentences explaining what the experiment was testing.

### Configuration
- dataset/split
- candidate-generation configuration
- model configuration
- important thresholds
- random seed
- relevant feature set

### Results
At minimum:
- primary metric
- candidate recall if blocking is involved
- candidate count
- runtime
- precision
- recall
- Macro F0.5 where applicable

For model experiments also record:
- train/validation split
- class balance
- early stopping/configuration
- threshold
- singleton behavior

### Comparison
Always compare against the previous relevant baseline.

Example:

```text
Baseline: 42.77% candidate recall
New:      52.09%
Delta:    +9.32 percentage points
```

### Decision
State what we are doing because of the result.

Examples:
- RETAIN
- REJECT
- OPTIONAL
- REPLACE
- INVESTIGATE

Do not use subjective language such as "good" or "bad" without attaching the measured reason.

---

# 5. Separate Facts From Interpretation

Use this pattern:

**Measured:**
"Union 1 achieved 52.09% candidate recall with 1,119,587 candidates."

**Interpretation:**
"This was retained because it added 9.32 percentage points of recall for 407,082 additional candidates."

Do not write:

"Union 1 is obviously the best."

Instead explain the measured tradeoff.

---

# 6. Never Lose Historical Results

Do not overwrite previous experiment results.

If a new experiment supersedes an old one, preserve the old result and mark its status.

Example:

```text
Baseline 2.1 — RETAINED FOR COMPARISON
Baseline 2.2 Union 1 — CURRENT PRIMARY
Baseline 2.2 Union 3 — OPTIONAL ALTERNATIVE
```

Historical results are valuable for explaining why the final architecture exists.

---

# 7. Keep Metrics Consistent

Always distinguish:

- candidate recall
- pairwise classifier recall
- prediction recall
- micro metrics
- macro metrics

Never call candidate recall simply "model recall."

Candidate recall means:

```text
ground-truth pairs present in candidate set
------------------------------------------------
all ground-truth pairs
```

Prediction recall is measured after scoring and thresholding.

---

# 8. Validation Discipline

The fixed validation split is:

`configs/val_s1_ids.parquet`

with:
- 50,000 S1 entities
- seed 42
- country/singleton stratification

Do not silently regenerate or modify it.

For model training, split by S1 entity, never by individual candidate pair.

All candidates belonging to one S1 must remain in the same train/validation partition.

Document any change to this protocol explicitly.

---

# 9. Record Failure Modes

When an experiment fails or misses important cases, record representative examples.

Useful categories include:
- cross-script
- spelling/typo
- missing/extra tokens
- address mismatch
- duplicate business names
- domain-like names
- country shift
- missing address
- generic-name collision

A failure analysis is valuable even when an experiment is rejected.

---

# 10. Document Candidate-Set Tradeoffs

For every blocking change, record both:

`candidate recall`

and

`candidate volume`

Prefer reporting:

- total candidates
- mean/S1
- median
- P95
- P99
- max
- zero-candidate S1s
- high-candidate S1s
- incremental true pairs
- incremental candidates
- incremental efficiency

Use:

```text
incremental true pairs / incremental candidates
```

when comparing blocking passes.

Do not optimize candidate recall alone.

---

# 11. Model Documentation

For every trained model, document:

- model type
- library/version
- hyperparameters
- feature count
- training S1 population
- validation S1 population
- positive/negative counts
- class weighting/imbalance handling
- random seed
- early stopping
- training runtime
- validation metrics
- threshold
- singleton metrics
- S2/S3 metrics
- country metrics
- error analysis

If a model is changed, record exactly what changed.

---

# 12. Threshold Documentation

Because the competition metric is Macro F0.5, always record:

- threshold used
- Macro F0.5
- precision
- recall
- number of predicted matches
- S1 zero-prediction count
- S1 multi-prediction count
- singleton performance

Do not select thresholds using accuracy or ordinary F1.

---

# 13. Competition Submission Documentation

For every submission record:

```text
Submission:
Date/time:
Code version/commit:
Candidate strategy:
Model:
Feature version:
Threshold:
Local Macro F0.5:
Local precision:
Local recall:
Predicted match count:
Leaderboard score:
Change from previous submission:
Decision after submission:
```

Do not infer leaderboard behavior from a single submission.

---

# 14. Artifact Naming

Use descriptive, versioned names.

Good:

```text
baseline_2_2_blocking_report.json
phase5_feature_report.json
phase6_lightgbm_report.json
phase6_threshold_report.json
```

Avoid:

```text
final.json
new.json
test2.json
latest.csv
```

unless the file is genuinely a final stable artifact.

---

# 15. Code Documentation

Code should explain non-obvious decisions, not every line.

For blocking code document:
- what the blocking key is
- why its frequency threshold exists
- expected collision behavior
- scalability considerations

For features document:
- definition
- value range
- missing-value behavior
- why the feature exists

For model code document:
- training split logic
- negative sampling
- class weighting
- thresholding

---

# 16. Decision Log Format

When making an important decision, use:

```markdown
### Decision: <short title>

**Status:** RETAINED / REJECTED / OPTIONAL / INVESTIGATE

**Evidence:**
- ...

**Why:**
- ...

**Tradeoff:**
- ...

**Next action:**
- ...
```

This keeps the reasoning recoverable.

---

# 17. Handoff Updates

`HANDOFF.md` should always answer these five questions:

1. Where are we?
2. What is already complete?
3. What are the current best/primary artifacts?
4. What should the next person do first?
5. What should they explicitly NOT redo?

At every major milestone, update the "Current Status", "Immediate Next Task", and relevant decision sections.

---

# 18. Before Ending a Work Session

Before handing the project to another person/agent:

1. Save all important artifacts.
2. Ensure the code runs from a documented command.
3. Record the latest metrics.
4. Update `HANDOFF.md`.
5. Update `Documentation_template.md` if the milestone affects the final methodology.
6. Add a compact entry to `GPT-CHANGELOG.md`.
7. Record known bugs/limitations.
8. State the exact next command/task.

The handoff should allow the next person to continue without asking:

"Where did we leave off?"

---

# 19. Documentation Quality Standard

Prefer:

"Pass F increased candidate recall from 42.77% to 52.09% while increasing candidate volume from 712,505 to 1,119,587."

Avoid:

"Pass F significantly improved the model."

The first is reproducible and useful. The second is vague.

Prefer:

"Address token Jaccard had Pearson r=0.8327 with the label on the current candidate pool."

Avoid:

"Address similarity is extremely important."

---

# 20. Current Documentation Checkpoint

At the current checkpoint:

- Baseline 0: complete
- Baseline 1: complete
- Baseline 2: complete
- Baseline 2.1: complete
- Baseline 2.2: complete
- Phase 5 features: complete
- Phase 6 LightGBM (Macro F0.5=0.6961 at T*=0.56): complete
- Phase 7 submission generation: next
- Submission validation: pending
- Submission: pending

The next documentation milestone is Phase 7 submission generation.

When Phase 7 finishes, update:
- `HANDOFF.md`
- `GPT-CHANGELOG.md`

Record the leaderboard score against the local Macro F0.5 of 0.6961 to assess test distribution shift.

Do not rewrite the historical blocking or model results.
