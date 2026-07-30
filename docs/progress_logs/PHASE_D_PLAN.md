# Phase D — Systematic Improvement Program (NSL-KDD)

**Created:** 2026-07-26
**Target:** Dong 2024 Table 1, A3CAD + HGSO on NSL-KDD —
**accuracy 0.8413 / F1 0.8400** (weighted). Current best single run:
**0.7987 / 0.7752**. Gap: **−4.26pp accuracy**.
**Status:** plan approved; execution ordered D.0 → D.1 → D.2.

---

## 1. What the diagnosis actually says (revised 2026-07-26)

Four findings from a fresh analysis of the paper text, the raw NSL-KDD files
and our own confusion matrices **reframe the problem** relative to
GAP_ANALYSIS.md (2026-07-15).

### 1.1 The paper's own model is weak on R2L/U2R

Dong 2024, discussing its Figure 6 confusion matrix, states verbatim that the
framework *"is weak in detecting the smaller number of R2L and U2R, which is
due to the low number of R2L and U2R samples."*

**Implication:** the paper's 0.8413 is **not** produced by strong minority-class
recall. With R2L/U2R recall near ours, 0.8413 requires Normal/DoS/Probe recall
of ≈0.97 — that is where their advantage must lie. This contradicts the
long-standing framing in this log that "the entire gap is minority-class
recall." **The gap is mostly DoS and Probe.**

### 1.2 Our error budget is dominated by attack → Normal

Confusion matrix, best run (HGSO, balanced, 30 ep, acc 0.7987). 4,538 errors:

| Error block | Rows | Cost (pp of accuracy) |
|---|---|---|
| R2L → Normal | 2,278 | 10.10 |
| DoS → Normal | 1,099 | 4.87 |
| Probe → Normal | 271 | 1.20 |
| Normal → Probe | 274 | 1.22 |
| Probe → DoS | 157 | 0.70 |
| everything else | ~459 | ~2.0 |

**Three of the four largest blocks are attacks predicted as Normal.** The model
has a systematic false-negative bias toward the majority class. A3CAD's
paper-stated reward is `+1 correct / 0 incorrect` — symmetric and class-blind,
so a missed attack costs exactly what a false alarm costs.

Achievable ceilings (holding everything else fixed):
DoS recall → 0.97 gives **+4.70pp** (alone nearly closes the gap);
Probe → 0.97 gives +1.64pp; R2L → 0.97 gives +10.5pp;
**U2R → 1.00 gives only +0.19pp** (52 test rows — U2R is worth almost nothing
to the headline metric and should not absorb effort).

### 1.3 R2L is a frequency-inversion problem, NOT an unknown-subtype problem

This log has repeatedly asserted that KDDTest+'s R2L flows are "mostly UNKNOWN
subtypes" and therefore unlearnable ("resampling cannot teach what is absent",
Phase B). **Checked directly against the raw files — that is false.**

| Class | Test rows, subtype SEEN in train | Test rows, subtype UNSEEN |
|---|---|---|
| Normal | 9,711 | 0 |
| DoS | 5,741 | 1,717 |
| Probe | 1,106 | 1,315 |
| **R2L** | **2,199 (76%)** | **688 (24%)** |
| U2R | 37 | 30 |

The real problem is a **frequency inversion between train and test**:

| R2L subtype | Train | Test |
|---|---|---|
| warezclient | **890** | **0** |
| guess_passwd | 53 | **1,231** |
| warezmaster | 20 | **944** |

89% of training R2L is `warezclient`, which **never appears in the test set**.
75% of test R2L is `guess_passwd` + `warezmaster`, which have **73 training
samples between them**. So the dominant R2L failure is not extrapolation to
unseen attacks — it is that the two subtypes that matter at test time are
present but drowned out at training time.

**This is actionable.** Sample-reweighting, cost-sensitive learning and
oversampling *can* reach these subtypes, contrary to the earlier conclusion.
It also explains why class-level balanced sampling gave only a partial lift:
it balances *classes*, so 89% of the upweighted R2L mass still goes to
`warezclient`, a subtype with zero test relevance.

### 1.4 A label-map defect and a convention divergence

- **Bug:** `ps` is mapped to R2L in `preprocessing.py`. `ps` is a privilege
  escalation attack and is **U2R** in the canonical KDD taxonomy. 15 test rows.
- **Convention:** `httptunnel` (133 test rows) is mapped to R2L. The most
  common NSL-KDD convention — the one that yields the widely-quoted KDDTest+
  counts of **R2L 2,754 / U2R 200** — places it in U2R. Ours currently gives
  R2L 2,902 / U2R 52.

Training counts are unaffected (both subtypes are test-only) and **match the
paper exactly** (Normal 53.46%, smallest class 0.04% — both verbatim in Dong's
text), so the training pipeline is confirmed correct. But our per-class test
recalls are not directly comparable to the published literature until this is
resolved.

---

## 2. Guiding constraints

1. **Faithful first, reproduction+ clearly labelled.** The paper-stated
   configuration (reward +1/0, 12 workers, DMNN, dropout 0.2, maxout k=2,
   Eq.1/Eq.2) remains the reference implementation. Every deviation gets a
   flag, a separate output path, a Decisions-log entry, and the
   "reproduction+" label. Nothing beyond the paper is ever reported as if it
   were the paper's result.
2. **Every experiment reports the full confusion matrix** and per-class
   recall/precision/F1, not just headline accuracy — the paper reports
   Accuracy/Precision/Recall/F1 (weighted) plus a confusion matrix (Figure 6),
   so we match that.
3. **No test-set-informed selection.** Every hypothesis is selected on a
   validation split (§3.5), then run **once** on KDDTest+. C.9 showed a plain
   stratified train hold-out cannot do this job; the shift-aware split is a
   prerequisite, not an optional extra.
4. **n≥3 seeds before any claim.** C.7 reversed itself because single runs
   were compared against a ~1.7pp noise floor. No effect smaller than the
   measured band is reportable.
5. **Negative results are logged**, with the same prominence as positive ones.

---

## 3. D.0 — Infrastructure and correctness (prerequisite for everything)

| ID | Task | Why |
|---|---|---|
| D.0.1 | Fix the `ps` label bug; add a `--label_map {project,canonical}` switch and report both | Correctness + comparability with published per-class numbers |
| D.0.2 | Add `--seed` to `a3cad.py` (torch, numpy, and per-worker RNG) | Makes §2.4 possible at all; every result to date is unseeded |
| D.0.3 | Write runs to variant-labelled paths, not one shared dir per config | Root cause of the C.8 data loss |
| D.0.4 | `paper_compare.py`: confusion matrix + per-class metrics + error-budget decomposition + paper-target delta, emitted for every run | §2.2; makes the "where did it actually change" question answerable each time |
| D.0.5 | **Shift-aware validation split**: hold out whole rare R2L/U2R *subtypes* from training and build a validation set that reproduces the train→test frequency inversion | C.9 proved a stratified hold-out has no shift and cannot validate these techniques |

D.0.5 is the methodological core. Construction: from KDDTrain+, hold out a
validation set that (a) contains subtypes at test-like proportions rather than
train-like ones, and (b) excludes some subtypes from training entirely, so
both the frequency-inversion and the unseen-subtype regimes are represented.

---

## 4. D.1 — Seeded baselines (establishes the measuring stick)

Five seeds each, faithful and balanced, HGSO and no-FS, at the two epoch
settings still in contention (10, 30). Reports mean ± std. Deliverables: a
defensible noise floor, a defensible answer to the C.7 epoch question, and a
baseline confusion matrix per configuration.

This must precede D.2 — without it no hypothesis result is interpretable.

---

## 5. D.2 — Hypothesis ladder

Ordered by (expected effect on the dominant error blocks) ÷ (implementation
cost). Each: implement behind a flag → tune on the D.0.5 validation split →
**one** KDDTest+ run → log confusion matrix + Decisions entry → keep or
discard.

| # | Hypothesis | Targets | Literature basis | Cost |
|---|---|---|---|---|
| **H1** | **Cost-sensitive reward**: reward ∝ inverse class frequency | attack→Normal | Lopez-Martin 2020 — the standard DRL-IDS remedy, already cited in GAP_ANALYSIS §4.3 | low |
| **H2** | **Asymmetric attack/Normal reward** (penalise missed attacks harder than false alarms) | DoS/Probe/R2L→Normal | Tharewal 2022 / our own Decision 15, which fixed exactly this failure in DRL-IDS | low |
| **H3** | **Post-hoc logit adjustment** (subtract τ·log prior at inference) | all →Normal blocks | Menon et al. 2021, "Long-tail learning via logit adjustment" — training-free, near-zero cost | very low |
| **H4** | **Class-weighted / focal loss** on the actor term | minority classes | Lin et al. 2017 | low |
| **H5** | **Subtype-aware resampling** — balance at *subtype* granularity, not class | R2L specifically (§1.3) | direct consequence of the frequency-inversion finding; this is the novel one | medium |
| **H6** | **SMOTE / Borderline-SMOTE / ADASYN** on the minority classes | R2L, U2R | Chawla 2002; standard IDS baseline | medium |
| **H7** | **Two-stage: binary Normal-vs-Attack → attack-type classifier** | attack→Normal | widely used in NSL-KDD literature | medium |
| **H8** | **Open-set / novelty score** (autoencoder reconstruction error as an extra signal) | the 3,750 unseen-subtype rows | zero-day detection literature | high |
| **H9** | **Stacked ensemble** under the clean C.9 protocol | all | revisit of C.2 with correct methodology | medium |

**Expected-value note.** H1–H4 all attack the same dominant failure (the
false-negative bias) by different mechanisms, and are cheap; they are the
first block. H3 in particular is free — it is a post-processing step over an
existing checkpoint. H5 follows directly from §1.3 and is the most
project-specific idea here. H7/H8 are larger builds, justified only if the
cheap block underdelivers.

**Stop rule.** A hypothesis is kept only if its validation-set gain exceeds
the D.1 noise band; otherwise it is logged as falsified and dropped. No
stacking of unvalidated tweaks.

---

## 5a. Execution notes (updated as work proceeds)

**D.0 complete (2026-07-26).** `label_maps.py` (conventions + subtype arrays),
`--seed` on `a3cad.py` with seeded runs written to their own directory,
`paper_compare.py`, `shift_split.py`, `a3cad_ext.py` (H1/H2/H3/H5),
`d_experiment.py` (runner), `run_batch.py` (sequential driver).

**Seeding caveat.** A3CAD has two randomness sources: weight init and epoch
sampling (both seeded now) and the interleaving of 12 asynchronous worker
threads (not seedable without serialising the workers, which would change the
algorithm). Seeded runs are therefore *not* bit-identical. D.1 measures the
residual spread. A corollary that affects scheduling: **never run two training
jobs concurrently on this 12-core machine** — CPU contention changes thread
interleaving, so a contended run is not comparable to an uncontended one.

**H1 needed fixing before it could be tested (smoke test, 1 epoch).** With the
textbook weights `w_c ∝ N/n_c` (power 1.0), NSL-KDD's class counts give a
**1770:1** ratio (Normal 0.369, U2R 651). Training collapsed outright: Normal
recall 0.000, DoS 0.000, accuracy 0.060, nearly everything predicted R2L.
Fixed by (a) smoothing the exponent — 0.5 gives 42:1, 0.25 gives 6.5:1 — and
(b) normalising by the frequency-weighted mean so expected reward is 1,
preserving the scale the gamma=0 argument (Decision 33) depends on. An
optional `max_ratio` cap was added because U2R is worth only +0.19pp of test
accuracy (Decision 41), making a large majority-class penalty a bad trade.
Both exponents are in the D.2 batch.

## 6. Success criteria

- **Primary:** close the accuracy gap to Dong's 0.8413 / 0.8400, with every
  step traceable and no test-set-informed selection.
- **Secondary (and independently valuable):** a defensible account of *why*
  0.8413 is or is not reachable from the paper's stated description —
  including the §1.1 observation that the paper's own confusion matrix admits
  weak R2L/U2R, which constrains how their headline number can have arisen.
- **Non-negotiable:** if the gap does not close, the negative result is
  reported with the same rigour as a success. The reproduction's credibility
  is the deliverable, not the number.
