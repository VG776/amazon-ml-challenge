# V5 Improvements Plan — Rule Compliance & Feasibility Analysis

**Reviewed**: `v5_improvements.md` (branch `feature/saatwik-4`)
**Reference hardware**: HPC, 32 cores, 128GB RAM, CUDA GPU available
**Headline**: No hard rule violations. One soft echo of an earlier flagged pattern. One real
internal math inconsistency worth fixing before you trust the projections. The document's
compute assumptions now line up with the confirmed hardware — the main open risk is that its
own effort estimate (~32 hours) does not fit in what's left of the submission window today.

---

## 1. Rule compliance

### 1.1 No violations found in:
- **External lookups**: TF-IDF fallback (Pass X/Y), domain-stem matching (Pass Z), acronym
  extraction (Pass AA), Unicode-block n-grams (Pass AC) — all computed purely from the
  provided dataset. No API, no geocoding, no registry lookup. Compliant.
- **Domain stem matching (Pass Z)** specifically: this strips `.com`/`.in`/`.org` etc. from
  the *name field text itself* (e.g. an S1 record literally typed as "company.com"). It is
  not a DNS lookup or a fetch of any website — just string processing on data already in the
  dataset. Compliant, worth stating in the methodology doc so it doesn't read as ambiguous to
  a reviewer at a glance.
- **Model architecture**: LambdaMART is still LightGBM under a different objective
  (`lambdarank` instead of `binary`) — same license, same compliance status, no new model
  family introduced. The Stage-1 cascade filter (logistic regression) is trivially compliant.
  No pretrained/LLM component in this document at all — this is a pure continuation of the
  classical pipeline track, separate from the pretrained-model experiment discussed elsewhere.
- **Synthetic French validation (§8.2.3)**: generating France-like entities by applying
  French suffixes/accents to India/US records is augmentation of *your own provided training
  data*, not external data. This is compliant — the rule bars external sources, not synthetic
  transformations of what you already have. (Its usefulness as real validation is a separate,
  more limited question — see §4 below.)

### 1.2 The one soft flag — echoes the earlier per-country threshold issue, in a milder form
Section 6.1 correctly states "No per-country thresholds (open-set rule)" for the
*classification* threshold — good, this directly fixes the issue flagged in the Phase 9 plan
review earlier in this project. But the **singleton gates** and **Top-K caps** (§6.1, §6.3)
are still keyed to named country strings, including an explicit `'France': 0.58` /
`'France': 12` entry, separate from the generic `'default'` fallback — even though both
France values are numerically identical to `default` right now.

This isn't a violation in the way the earlier threshold table was: there **is** a genuine
open-set fallback (`'default'`) that any unseen country would hit, so the pipeline doesn't
break or silently exclude a fourth country. But naming France explicitly, with a value
described as "conservative (India-like)," is a manual guess dressed up as a calibrated
entry — and per §2.2/§6.1's own numbers, **France has zero training ground truth**, so
nothing about that 0.58 was actually calibrated on France data. Cleanest fix: drop the
named `'France'` key entirely and let France fall through to `'default'` — same behavior,
but it stops implying a calibration that doesn't exist.

---

## 2. Internal consistency issue worth fixing before you trust the projections

**§3.2 claims "end-to-end recall reaches 90%+"** even though the blocking recall ceiling for
V5 is projected at 88.5% (added the +8.0pp gain to V4's 80.32%, plus AB not included in that
sum but small anyway). This can't be right as stated: **a classifier can never recover a true
pair that blocking never retrieved as a candidate.** Recall of `matching_results.tsv` against
ground truth is mathematically bounded above by candidate recall — if blocking only surfaces
88.5% of true pairs, the absolute best any classifier can do, even with zero errors, is match
88.5% of them. The document's own earlier phases (visible in this project's history) already
established and relied on this exact ceiling logic — this section's prose contradicts it.

The good news: **§12's actual projection table is internally consistent with itself** —
"Validation Recall: 85.2%" is comfortably *below* the 88.5% candidate ceiling, which is how it
should be. So the real projection (§12) looks fine; it's the §3.2 sentence claiming ">90%
end-to-end recall" that's the error. Fix the prose, not the projection table — but also
don't let "90%+ end-to-end recall" become an internal talking point or a bar you're chasing,
since it's not achievable at 88.5% blocking recall by definition.

One more thing worth a sanity check once you have real numbers: plugging the projected
aggregate Precision (93.5%) and Recall (85.2%) into the F0.5 formula directly gives ≈0.917,
not the 0.905 in the projection table. This isn't necessarily wrong — macro-averaged F0.5
(averaged per-entity, including singletons scoring a hard 1.0 or 0.0) legitimately diverges
from F0.5 computed on pooled/micro precision-recall — but it's a large enough gap that I'd
verify your actual evaluation code computes macro F0.5 the way the competition scores it,
rather than assuming the aggregate P/R and the macro F0.5 will reconcile.

---

## 3. Hardware feasibility

With CUDA and 32 cores confirmed, the document's compute assumptions actually line up with
your hardware — §5.1's "Device: CUDA" and §5.2's `n_jobs=32` both match. That removes the
GPU-uncertainty and core-count-mismatch concerns from the earlier pass of this review. Two
things still worth a check, independent of GPU/core count:

- **Confirm LightGBM was actually built/installed with GPU (or CUDA) support in this specific
  environment**, not just that the box has a GPU. `pip install lightgbm` by default often
  ships CPU-only wheels; GPU support typically needs a source build with `--gpu` or the
  separate `lightgbm[gpu]`/conda-forge GPU package, and `device_type` has to be set explicitly
  in the trainer config (not visible in the §5.2 snippet as given). A quick smoke test
  (`device_type='gpu'` on a tiny sample, confirm it actually engages the GPU rather than
  silently falling back to CPU) is worth 5 minutes before committing to Phase 4's 8-hour
  estimate on the assumption GPU is really being used.
- **Memory budget is tighter than it looks.** §5.4 reserves `DuckDB max_memory='96GB'` out of
  128GB, then separately estimates the feature matrix at "~12GB" — but that 12GB is just the
  raw float32 array; add in Polars/pandas overhead, the TF-IDF vectorizer vocabularies and
  sparse target matrices held in memory for Pass X/Y (multiple countries × up to 80,000
  features each), intermediate copies during train/val splits, and LightGBM's own internal
  histogram buffers, and the realistic footprint is several times the naive estimate. If
  DuckDB blocking, TF-IDF fitting, and LightGBM training all run concurrently in one long
  process rather than sequentially (with memory freed between stages), 96GB reserved to
  DuckDB alone leaves uncomfortably little room. The risk table (§11) already flags this as
  "Medium/High" with a fallback to 800k — good that it's anticipated — but I'd go further and
  explicitly stage the pipeline so DuckDB's connection is closed and its memory released
  before the feature matrix and model training take over the process, rather than relying on
  the reduced-sample-size fallback as the only mitigation.

---

## 4. The timeline is the real constraint, and it's not close

The roadmap (§9) totals **~32 hours of estimated effort** across 8 phases. The competition
window closes today. Regardless of whether the technical content is sound — and most of it
is — 32 hours of implementation and validation work does not fit into what remains of today,
even under generous assumptions about how much of today is left. This isn't a rule-compliance
issue or a technical flaw in the plan; it's a scope-vs-time mismatch, and it's the most
important thing to act on.

**If you're going to execute any of this today, prioritize by the plan's own numbers:**
- **Phase 1 (Passes X, Y — adaptive TF-IDF fallback)**: 6 hrs estimated, +0.015 F0.5
  projected — the single highest ROI-per-hour item on the list, and it's the one the
  document itself calls the highest-impact addition (§3.3, targeting ~25% of the failure
  gap). If you only do one thing from this plan, this is it.
- **Phase 4 (LambdaMART + 1M-scale retrain) is still the first thing to cut if the clock is
  tight**, even with GPU confirmed: it's the single most expensive phase at 8 hrs estimated,
  and the OOM risk from scaling to 1M S1 (40M+ pairs) is self-identified as "Medium/High" in
  the risk table — that risk is about RAM headroom, not GPU availability, so it doesn't go
  away just because the hardware question is resolved. A binary LightGBM classifier at your
  existing 500k scale, with the new V5 blocking passes and features layered on top, captures
  most of the recall gain without this phase's added cost and risk.
- **Whatever you do, don't let this replace your existing validated submission.** You already
  have a real, scored V4 result (0.8851 val F0.5). Treat this as additive work toward a
  better submission if time allows to validate it properly — not as a reason to go into the
  deadline without a safe, already-confirmed result in hand.

---

## 5. Suggestions to add on

A few of these build directly on what's already in the document; a couple are still open
from earlier in this project and haven't been incorporated yet.

**Already adopted, worth noting so you don't re-do it**: `target_fan_in_max` is already in
the singleton-detector feature list (§7.2) — that's the "candidate fan-in as a hub flag"
idea from earlier in this project, good to see it made it in. Isotonic calibration is also
already part of the V4 baseline, so the probability-calibration concern raised earlier is
already addressed.

**1. Global many-to-one conflict resolution — still not in this document, still free.**
Nothing in V5's feature list or decision rules resolves the case where two different S1
entities both claim the same S2/S3 record above threshold. Since S1 is the deduplicated
reference source, a genuine target record should belong to at most one S1's match list in
the overwhelming majority of cases. A cheap postprocessing pass on `matching_results.tsv` —
when two S1s both claim the same target, keep it only for the higher-scoring S1 — is a pure
precision gain under F0.5 and costs nothing in blocking or features. Still worth adding.

**2. Check whether Pass AB is actually incremental before implementing it.**
You already have P (postal prefix + rare addr), Q (house number + rare addr), R (postal3 +
name3), S (sorted addr), V (rare addr pairs), M (rare name token pairs), H/I (rare addr
token) — eight address/token-anchor passes in the current union. §1.2's own analysis already
shows P/Q/R/U individually contribute <1% incremental recall each. Pass AB ("full postal +
rare addr token, DF≤20") is very likely to overlap heavily with existing address-anchor
passes. Before spending implementation time on it, run the same incremental-recall check
(§10.1's own assertion function) against the *current* union including P/Q/R/S/V/M/H/I —
not standalone — since standalone density can look fine while true incremental value is
near zero. Given the time crunch, this is exactly the kind of addition worth verifying
cheaply before building.

**3. Mutual/reciprocal top-1 consistency, still not present.**
You have per-pass rank and score-gap features, but nothing checking the reverse direction:
does the target record *also* treat this S1 as its own best match, among all S1s that
retrieved it as a candidate? This is a free groupby on data you're already producing (the
scored candidate table), and it's specifically useful against the shared-address/mall
scenario Pass V is designed to catch but is also most at risk of false-positiving on.

**4. Stratify the Stage-1 cascade filter's recall check, not just its aggregate number.**
§5.3's two-stage cascade targets 99.5% aggregate recall retention when filtering 40M→~4M
candidates. Aggregate recall can hide a disproportionate drop on the hardest, rarest cases —
exactly the France/cross-script/typo candidates the rest of this document is trying hardest
to recover via Pass X/Y/AC. When you validate the cascade filter, check its recall
specifically on the subset of true pairs that came *only* from Pass X, Y, or AC — if the
cheap Stage-1 filter is disproportionately dropping the hard-won candidates from your newest,
most expensive passes, the cascade is quietly undoing Phase 1-2's work to save inference time.
