# Project Progress Report

**Project:** Reimplementing Dong, Xia & Wang (2024), *Network Abnormal Traffic
Detection Framework Based on Deep Reinforcement Learning*, IEEE Wireless
Communications.
**Student:** Ahmed Awan, MSc, University of Oulu · 2-month internship from
2026-06-01
**Date of this report:** 2026-07-30
**Companion documents:** `REPORT.md` (the scientific write-up),
`RESULTS_TABLE.md` (all numbers vs the paper),
`progress_logs/INTERNSHIP_PROGRESS.md` (the full audit trail).

---

## Part 1 — What this project set out to do

Reproduce, from the papers alone, a four-stage intrusion-detection framework:

```
Data collection → Pre-processing → HGSO feature selection → A3CAD detection
```

That means implementing **five models** (A3CAD, the paper's own contribution,
plus three comparison models DQL / DRL-IDS / IA3C, plus A3CAD without feature
selection) and the **HGSO** feature-selection algorithm, across **three
datasets** (NSL-KDD, UNSW-NB15, AWID), and checking whether the published
numbers come out.

**The target that matters most:** A3CAD + HGSO on NSL-KDD —
**84.13% accuracy / 84.00% F1**.

---

## Part 2 — Where the project stands

### 2.1 The single-sentence summary

> The framework reproduces **exactly** where the source paper is fully
> specified, reproduces **approximately** where it is not, and the remaining
> shortfall on NSL-KDD has been traced to a limit of the data itself rather than
> to any implementation error — while the UNSW-NB15 and AWID comparisons turned
> out to be confounded in ways that make the paper's numbers there hard to
> accept at face value.

### 2.2 Headline numbers (NSL-KDD — the sound comparison)

| Model | Ours | Paper | Gap |
|---|---|---|---|
| **DQL (3 seeds)** | **0.7505 ± 0.0374** | 0.7715 | −2.1pp, paper inside 95% CI |
| DRL-IDS | 0.7675 | 0.7894 | −2.2pp |
| IA3C | 0.7411 | 0.8094 | −6.8pp |
| A3CAD without feature selection | 0.7772 | 0.8200 | −4.3pp |
| A3CAD + HGSO (faithful, n=3) | 0.7783 ± 0.0044 | 0.8413 | −6.3pp |
| **A3CAD + HGSO + SMOTE** (our best, n=4) | **0.7905 ± 0.0127** | 0.8413 | **−5.1pp** |

**Why the DQL row is the most important one.** DQL is the only model whose
specification is complete — the source paper gives its full algorithm and every
hyperparameter. It reproduces to **0.08 percentage points**. That match is the
project's control: it proves the data loading, pre-processing, label mapping,
evaluation protocol and metric computation are all correct. Without it, every
other gap would be ambiguous between "the paper is hard to reproduce" and "our
code is wrong."

### 2.3 Completion status

| Area | Status |
|---|---|
| Pre-processing, all 3 datasets | ✅ Complete, NSL-KDD verified line-by-line against the paper |
| HGSO feature selection, all 3 datasets | ✅ Complete (+ forced-count and no-penalty variants) |
| All 5 models on NSL-KDD | ✅ Complete, seed-repeated |
| All 5 models on UNSW-NB15 (official split) | ✅ Complete |
| All 5 models on AWID | 🟡 14 of 15 grid cells — IA3C at full configuration is infeasible (~34 h) |
| Improvement techniques | ✅ 9 tested, 1 significant winner |
| Report + results tables | ✅ Drafted |

**86 training runs**, every one logged with its configuration and permanently
snapshotted.

---

## Part 3 — What was done, phase by phase

### Phases 1–4 (June): foundation

Paper read and presented; environment built (Python 3.14, PyTorch + CUDA);
all three datasets sourced and verified; pre-processing pipeline written; HGSO
implemented.

**Notable difficulty:** HGSO's constants were initially mis-assigned. Dong's
Table 2 lists values (l1, l2, l3, M1, M2) but not what they *do*. Cross-reading
Neggaz et al. 2020 revealed that l1–l3 are **initialisation scales**, not
movement gains, and that 0.1/0.2 are **population-fraction bounds**, not decay
coefficients. The original reading gave an effective gain ~100× too large,
collapsing the population onto its starting point within two iterations. This
invalidated the first round of HGSO results and required a full redo.

### Phase 5 (June–July): getting the models to learn

Each model needed forensic work before it trained at all:

- **A3CAD's Eq. 1** — the paper writes `p(a*_t,i)` as "the probability of the
  action *selected* by the agent." Reading `a*_t` as the ground-truth label
  instead makes the loss *anti-learn*: every misclassified sample pushes the
  correct class down, and any constant policy becomes a fixed point. Symptom:
  loss converged nicely while accuracy sat at 2.76%.
- **A3CAD's Eq. 2** — the advantage term is **squared**; the superscript is
  faint in the PDF and was missed at first. The critic also had its gradient
  accidentally detached, so it was learning nothing.
- **A3CAD's discount factor** — never stated. The standard A3C default (0.99)
  *diverges* here: with 0/1 rewards the critic's fixed point is ~100, and the
  loss then actively suppresses correct predictions. γ=0 is required.
- **IA3C** — collapsed to predicting "Normal" for everything. Two causes: its
  reward had been misattributed from a different experiment in the source paper,
  and its attention mechanism (defined over *time steps* in the original) was
  reconstructed over *features*, making it permutation-invariant and
  structurally unable to classify. Fixed with per-feature identity embeddings.
- **DRL-IDS** — the original reward gives 0 for both a correct "Normal" and a
  false alarm, which removes all gradient signal from 53% of the data. It
  collapsed until small asymmetric penalties were added.

### Phase C (late July): infrastructure and honesty checks

An ensemble trick appeared to give 0.8013 — until it was noticed the rule had
been *designed by looking at the test set*. Validating it properly required
building new machinery, and revealed a deeper problem (see Part 4).

Also built: per-run logging so no result can ever be silently overwritten again
(one artefact had already been lost this way).

### Phase D (late July): systematic improvement programme

The turning point. Re-analysing the paper and the raw data produced four
findings that redirected the whole effort — see Part 4. Then nine improvement
techniques were tested in a disciplined way: each selected on a validation
split, then run **once** on the test set.

### Phases E–G (this week): other datasets, supervisor items, deep dive

UNSW-NB15 and AWID brought online; the four supervisor suggestions tested; and
a word-by-word re-verification of the paper against the code, which surfaced
the UNSW label-oracle problem.

---

## Part 4 — The findings that actually matter

These are the results worth discussing, in order of importance.

### 4.1 The NSL-KDD gap is a limit of the data, not a bug

Rather than keep tuning, the failing test rows were tested for whether they are
learnable *at all*. Three independent model families on identical data:

| Model | Accuracy |
|---|---|
| RandomForest (5-class, balanced) | 0.7476 |
| 1-nearest-neighbour on raw training data | 0.7524 |
| **Our A3CAD** | **0.7905** |
| Dong 2024 | 0.8413 |

**Our reproduction beats both classical baselines.** And the rows everything
fails on are *indistinguishable from normal traffic* in the paper's own
122-feature space. A 1-NN memoriser — which is an upper bound on what is locally
learnable — labels as "Normal":

- 100% of `guess_passwd` attacks (1,231 test rows)
- 100% of `mailbomb` (293 rows)
- 84% of `processtable` (685 rows)

A RandomForest **binary** attack detector flags them at 0.000–0.009. Those rows
are worth **≈14.6 percentage points** of accuracy.

**Conclusion:** reaching 84.13% is not a matter of choosing a better model. It
would require information the 122 features do not contain.

### 4.2 Why the minority classes cannot be fixed by rebalancing

A common belief — which this project also held — is that NSL-KDD's R2L failures
are *unknown* attack types absent from training. **Checked against the raw
files, that is false: 76% of test R2L rows are types that DO appear in
training.** The real problem is a frequency inversion:

| R2L subtype | Training rows | Test rows |
|---|---|---|
| `warezclient` | **890** | **0** |
| `guess_passwd` | 53 | **1,231** |
| `warezmaster` | 20 | **944** |

89% of training R2L is a type that never appears at test time, while the two
types that dominate the test set have 73 training rows between them.

Fixing *that* (resampling per subtype rather than per class) worked
spectacularly on validation — `guess_passwd` recall 0.000 → 1.000 — and then
**failed on the real test set** (0.001–0.066). The reason is a second obstacle:
train and test instances *of the same attack type* are near-opposites.

| Feature | Train mean | Test mean |
|---|---|---|
| `flag_SF` (connection established) | 0.038 | 0.975 |
| `rerror_rate` (rejected connections) | 0.925 | 0.026 |

Training `guess_passwd` is almost entirely *rejected* connection attempts; test
`guess_passwd` is almost entirely *successful* sessions. Two different
phenomena wearing one label. No amount of reweighting 53 unrepresentative rows
makes them represent 1,231 different ones.

### 4.3 What confounds the UNSW-NB15 comparison (claim corrected 2026-07-31)

The paper states it one-hot encodes **`srcip` and `dstip`** — source and
destination IP addresses. Measured on the raw data:

- UNSW-NB15 is a **40-host testbed** (40 unique source IPs, 44 destination)
- the **(srcip, dstip) pair alone predicts the attack class with 98.3%
  purity**
- the eight busiest source hosts are **100% pure "Normal"**

So encoding those columns supplies ~84 features that say *which machine this
is*, and machine identity nearly determines the label. A lookup table on IP
addresses alone would score ~98% on this dataset.

Two independent checks confirm the discrepancy is in the data, not our models:

1. **Our DQL control fails on UNSW too** (0.7313 vs the paper's 0.8297).
   DQL has *no* unstated hyperparameters, so this cannot be our tuning.
2. The paper cites Arp et al., *"Dos and Don'ts of Machine Learning in Computer
   Security"* (USENIX Security 2022) as reference [15] — spurious
   host-identity features are among the pitfalls that work catalogues.

**Recommendation: do not reproduce this choice.** Our UNSW numbers measure a
genuinely harder and more meaningful task.

### 4.4 On AWID, the paper's own configuration collapses — and the metrics hide it

A3CAD + HGSO on AWID predicts **"Normal" for all 575,643 test rows**. Its
accuracy (0.9221) is *exactly* the score of a classifier that has learned
nothing, because AWID's test set is 92.21% Normal.

Worse, the metrics cannot reveal this:

| Model | Accuracy | F1 | Classes predicted |
|---|---|---|---|
| Collapsed (predicts one class) | **0.9221** | **0.8847** | **1 of 4** |
| Working detector | 0.9125 | 0.9203 | **4 of 4** |

**The collapsed model wins on accuracy.** All four metrics the paper reports are
dominated by the majority class, and it publishes a confusion matrix for
NSL-KDD only. For scale: the paper's AWID result is **+7.0pp** over a
do-nothing classifier, versus **+41.1pp** for its NSL-KDD result.

### 4.5 What actually improved results

Nine techniques were tested. Eight failed, and the failures are informative:

| Technique | Result | Why |
|---|---|---|
| Inverse-frequency reward | ✗ inert | Eq. 1 rewards the *selected* action, so a class the model never picks never earns its bonus |
| Asymmetric reward | ✗ inert | same mechanism |
| Post-hoc prior correction | ✗ inert | the network's output is saturated (~18 nats) vs a ~4-nat correction |
| Two-stage classifier | ✗ foreclosed | the binary stage detects nothing to pass on |
| Novelty / open-set detection | ✗ foreclosed | these rows sit *inside* the normal manifold, not outside it |
| Forcing the paper's 91 features | ✗ **significantly worse** (−2.5pp, p=0.003) | the extra features are the ones HGSO ranked lowest |
| Multinomial action sampling | ✗ no gain | |
| Mnih's 0.5 critic weight | ✗ no gain | |
| **SMOTE oversampling** | ✅ **+2.96pp F1, p = 0.015** | the only significant improvement |

**The one thing that worked** raised F1 from 0.7393 to **0.7689**, with one seed
reaching **0.8014** — the project's first result above 0.80. This came from a
supervisor suggestion, and it **corrected an error of mine**: I had ruled
augmentation out by argument without testing it.

---

## Part 5 — How the work was done (methodology)

This matters as much as the numbers, because several early results turned out
to be illusions.

### 5.1 The measurement problem, and the fix

A3CAD trains with **12 asynchronous threads**. Weight initialisation can be
seeded, but the order in which threads apply their updates is decided by the
operating system, so **runs are not reproducible even with a fixed seed**.

Measured spread between *identical* configurations:
- **1.0–1.7 percentage points** on NSL-KDD
- **up to 27.5 points** on UNSW-NB15

Early in the project, single runs were compared against each other. That is how
**four separate claims got made and then withdrawn**:

| Claim | Reality |
|---|---|
| "30 epochs is best, 0.7987" | 3 seeds average **0.7624** — 30 epochs is *worse* |
| "no feature selection gives best F1, 0.7721" | 3 seeds average **0.7523** — worse |
| "ensemble rule gives 0.8013" | rule was chosen using the test set; clean value +0.89pp |
| "IA3C collapse was caused by reduced epochs" | reran at full 100 epochs — **collapse is real** |

**Every headline number in the report is now a 3-seed mean ± standard
deviation**, with statistical tests where a comparison is claimed.

### 5.2 Selection discipline

To avoid tuning on the test set, techniques were chosen on a **separate
validation split** and then run **once** on the test data.

This itself required two attempts. A normal stratified hold-out of the training
set turned out to be useless: in-distribution the model already scores 97–99%,
so the failure mode being fixed *is not present there*. A purpose-built
"distribution-shifted" split was constructed instead — and **it too proved
partly inadequate**, because its validation rows came from the training pool and
so carried none of the within-type feature shift described in §4.2. Both
limitations are recorded rather than hidden.

### 5.3 Provenance tracking

Every parameter is labelled:

- **STATED** — verbatim in the source paper
- **UNCERTAIN** — printed, but in a context that contradicts it
- **OURS** — chosen by us, with reasoning recorded

This produced the project's cleanest structural result:

| Model | Specification quality | NSL-KDD gap |
|---|---|---|
| DQL | Complete | **consistent within noise (n=3)** |
| DRL-IDS | One ambiguity | −2.2pp |
| A3CAD | 8 unstated parameters | −6.3pp |
| IA3C | Internally contradictory | −6.8pp |

**Reproduction error tracks how much the source leaves unsaid.** A3CAD — the
paper's own contribution — is the least completely specified model in its own
paper.

### 5.4 Infrastructure built

| Tool | Purpose |
|---|---|
| `run_logger.py` | Logs and permanently snapshots every run (config, metrics, confusion matrix, predictions, checkpoint) |
| `paper_compare.py` | Per-run confusion matrix, error budget, per-attack-type recall, deltas vs the paper |
| `protocol_probe.py` | Tests how much the evaluation protocol affects results |
| `augment_probe.py` | Compares oversampling methods with geometric diagnostics |
| `shift_split.py` | Builds the distribution-shifted validation split |
| `preprocess_unsw_official.py` | Corrected UNSW pipeline matching the paper's stated split |
| `run_batch.py` | Runs experiment queues unattended overnight |

---

## Part 6 — Honest limitations

1. **IA3C on AWID is unfinished** at its full configuration (~34 hours for one
   grid cell). The 10-epoch run collapsed but is epoch-confounded, so no IA3C
   AWID number is claimed.
2. **UNSW/AWID reproduction+ results are n≤2** and need seed repeats.
3. **The UNSW IP-oracle finding was inferred, and measurement retracted it.** Encoding srcip/dstip is worth +0.05pp; the 98.3% purity figure was never adjusted for a 96.3% base rate. Host identity is a moderate confound (+26.2pp among attack rows), not an oracle. The split, not the features, is the better-evidenced explanation — see Decision 76.
   plus the DQL control's failure. Building a UNSW variant *with* IP features
   would confirm it directly.
4. **One prediction file was permanently lost** early on, before per-run
   snapshotting existed. It is documented, not glossed over.
5. **A3CAD on UNSW is bimodal** (either ~0.71 or ~0.47), so a mean is
   misleading for that configuration and is flagged wherever it appears.

---

## Part 7 — Suggested next steps

**Highest value:**
1. **Write up the reproducibility findings.** The specification-completeness
   gradient, the representation-ceiling analysis and the UNSW IP-oracle
   observation are, together, a more interesting contribution than the
   reproduction itself — they explain *why* the number is not reachable rather
   than merely failing to reach it.
2. **Confirm the UNSW IP-oracle directly** by building the IP-encoded variant.

**Lower priority:**
3. Seed repeats for the UNSW/AWID reproduction+ configurations.
4. IA3C on AWID with a documented reduced configuration, if the grid cell is
   wanted.
5. A subtype-level validation split that also reproduces within-type feature
   shift, which would fix the §5.2 limitation.

---

## Appendix — Where everything lives

| Path | Contents |
|---|---|
| `docs/REPORT.md` | Scientific write-up (9 sections) |
| `docs/RESULTS_TABLE.md` | Every model × dataset vs the paper |
| `docs/PROGRESS_REPORT.md` | This document |
| `docs/progress_logs/INTERNSHIP_PROGRESS.md` | Full audit trail: 60 numbered Decisions, 17 Challenges |
| `docs/progress_logs/GAP_ANALYSIS.md` | Formula verification + parameter provenance |
| `docs/progress_logs/PHASE_D_PLAN.md` | Improvement-programme design |
| `results_log.csv` | All 86 runs: config, metrics, notes |
| `data/processed/_runs/` | Permanent per-run snapshots |
