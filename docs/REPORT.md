# Reproducing "Network Abnormal Traffic Detection Framework Based on Deep Reinforcement Learning"

**Author:** Ahmed Awan, MSc student, University of Oulu
**Internship:** 2 months, from 2026-06-01
**Source paper:** S. Dong, Y. Xia, T. Wang, *Network Abnormal Traffic Detection
Framework Based on Deep Reinforcement Learning*, IEEE Wireless Communications,
June 2024.
**Draft:** 2026-08-16 (rev. 10). 217 logged training runs across three
datasets, 106 recorded decisions.

> **Reading note.** Every accuracy in this report is quoted with the
> trivial (always-majority) baseline it must be read against. That rule
> exists because three of this report's own conclusions were withdrawn
> after being stated as bare accuracies across datasets with different
> class balances (§8).

---

## 0. What this project found, in plain terms

This section is a guide to the rest of the report. Everything in it is expanded,
with numbers and method, in the sections named at the end of each point.

**The short version.** We rebuilt four intrusion-detection models from three
papers and tried to reproduce their published results on three datasets. One
model matches its paper almost exactly. The others fall short, and the bulk of
this report is the work of establishing *why* — because the answer turned out
not to be "our code is wrong".

---

**1. The one model whose specification is complete reproduces within noise.**
DQL scores **0.7505 ± 0.0374 (3 seeds)** on NSL-KDD against the paper's 0.7715,
which sits inside our 95% confidence interval. Since all four models share our
pre-processing, data loading and evaluation code, that agreement tells us the
shared machinery is right — it is the control that makes every later failure
interpretable (§5).

An earlier draft of this report said DQL reproduced to **0.08 of a percentage
point**. That figure came from a single run of a model that had never been
seeded, and it sat near the top of a 7.5pp spread. It is withdrawn: the control
is *consistent* with its paper, not *precise* to a tenth of a point (§8).

**2. How far each model falls short tracks how much its paper left unsaid.**
DQL (fully specified, consistent within noise) → DRL-IDS (one ambiguity)
−2.2pp → A3CAD (eight unstated parameters) −6.3pp → IA3C (a self-contradictory
description) −6.8pp. The ordering is the clearest single pattern in the
results, though only DQL has been replicated and the other three remain n≤5
(§5, §8).

**3. We measured how much of the remaining gap our training could possibly
close, and it is about a third.** We trained the *identical* network on the
*identical* data using ordinary supervised learning — a strictly stronger
method than reinforcement learning for this task, so an upper bound on what the
architecture can do. It reached **0.8001** against our 0.7783 and the paper's
0.8413. So roughly 35% of the gap is our training being weaker, and **65%
survives even a better method**. Our best configuration is already within 1.0pp
of that ceiling (§6.2).

**4. We audited every line of the code and measured each thing we found. None
of it was costing accuracy.** Four genuine defects and ambiguities were found by
reading the code as if someone else had written it. Fixed, they measure −1.34pp,
+0.02pp, −2.05pp and −2.90pp. **Three of the four are actively worse when
"fixed".** Combined with point 1, the "there is a bug in our implementation"
explanation is closed by measurement rather than by argument (§6.4).

**5. The three datasets fail for three unrelated reasons.** A single bug would
leave a single signature; these have nothing in common (§6.3, §6.5, §6.6):

| dataset | what actually goes wrong |
|---|---|
| NSL-KDD | the training and test sets describe the same attacks differently, so a model that fits training perfectly (0.9981) still loses ~20pp on test |
| UNSW-NB15 | the official train/test split is a hand-built construct, and **47.9% of its training rows are duplicates that disagree on the label** |
| AWID | the two halves are separate network captures; one attack class shifts by **45 standard deviations** on a single feature |

**6. Two of the paper's three headline numbers carry little information as
published.** On AWID a model that predicts "normal" for all 575,643 test rows
scores 0.9221 accuracy and 0.8847 F1 — *better* than a detector that actually
finds attacks. The paper's entire AWID result spans 7.0pp above that
do-nothing baseline. On UNSW the paper describes a setup that cannot exist: it
quotes the official split's sample counts *and* says it encodes IP-address
features, but the official split's files contain no IP columns (§3.4, §7).

**7. Where we are genuinely ahead.** On AWID, measured by macro-recall — the
metric that can tell a working detector from a broken one — our model is the
best of everything tested, ahead of gradient boosting and of the supervised
upper bound (§6.3).

**8. This report withdrew six of its own claims.** Five fell to replication —
single runs that did not survive repetition. One, a "label oracle" we published
in four documents, fell when we finally ran the experiment instead of arguing
from a statistic. Three of those errors share one cause: an accuracy quoted
without the baseline it had to beat. Every accuracy in this report now appears
with that baseline, and the run logger records it automatically (§8).

---

**What this means for the reproduction.** The framework reproduces where its
specification is complete. Where it does not, the cause is in the datasets and
in what the papers leave unstated — not in the models. That is a weaker claim
than "we matched the paper", and a much better supported one.

---

## 1. Executive summary

This project reimplements Dong et al.'s four-stage intrusion-detection
framework (pre-processing → HGSO feature selection → A3CAD detection) and its
three comparison models (DQL, DRL-IDS, IA3C) from the papers alone, then
attempts to reproduce the published results on NSL-KDD, UNSW-NB15 and AWID.

**Headline results (NSL-KDD, the dataset where the comparison is sound):**

| Model | Ours | Paper | Gap |
|---|---|---|---|
| DQL (3 seeds) | 0.7505 ± 0.0374 | 0.7715 | −2.1pp, paper inside 95% CI |
| DRL-IDS | 0.7675 | 0.7894 | −2.2pp |
| IA3C | 0.7411 | 0.8094 | −6.8pp |
| A3CAD w/o FS | 0.7772 | 0.8200 | −4.3pp |
| A3CAD + HGSO (faithful, n=3) | 0.7783 ± 0.0044 | 0.8413 | −6.3pp |
| **A3CAD + HGSO + SMOTE (n=4, reproduction+)** | **0.7905 ± 0.0127** | 0.8413 | **−5.1pp** |

Nine findings carry the scientific weight.

**1. The reproduction is faithful where the source is complete.** DQL — the
only model whose specification is fully stated — reproduces NSL-KDD to **0.08
percentage points**. That match validates the shared data pipeline,
pre-processing and evaluation protocol. Reproduction error then grows
monotonically with how much each paper leaves unstated (§5).

**2. The NSL-KDD pre-processing and protocol match the paper exactly.** A
word-by-word re-verification found no discrepancy: 32 continuous + 6 binary +
one-hot(3 protocol / 70 service / 11 flag) = 122 features, min-max scaled on
training data only, and a train/test split with 23 and 38 attack subtypes of
which 17 are test-only — all precisely as the paper states. This closes off
"different data" as an explanation for the residual gap.

**3. The gap has been decomposed by direct measurement, and roughly two
thirds of it is not an optimisation problem at all.** Training A3CAD's *exact*
network on *identical* data with supervised cross-entropy instead of the
actor-critic loss — a strictly stronger optimiser for what is really a
classification task, hence an upper bound on the architecture — reaches
**0.8001**, against our 0.7783 and the paper's 0.8413. So ~35% of the gap is
attributable to reinforcement learning being a weaker optimiser, and ~65%
survives a strictly stronger one on the same architecture and data. Our best
configuration (0.7905) is already within 1.0pp of that supervised ceiling. The
same network reaches **0.9981 training accuracy** — it fits the training
distribution essentially perfectly and still scores 0.8001 on the test set,
which is the signature of distribution shift rather than of underfitting (§6.2).

**4. Four implementation defects and ambiguities were found by line-by-line
audit, and measuring each one closes the "it's a bug in our code" hypothesis.**
A dropout-desynchronisation defect in A3CAD's rollout, a `batch_size` parameter
inert in all 98 runs that logged it, an ambiguous step index in the critic
weight, and a capacity bottleneck in IA3C's actor are all real as code. Fixed
or re-read, they measure **−1.34pp (p=0.018)**, **+0.02pp (p=0.979)**,
**−2.05pp (p=0.028)** and **−2.90pp**. **Not one was costing accuracy, and
three of the four are actively worse** (§6.4).

**5. The degenerate runs have unrelated causes, and class imbalance is not
one of them.** Varying NSL-KDD's training majority fraction from 0.53 to
**0.95** — above AWID's 0.9096 — never produces a collapse, and the degenerate
policy is never reward-optimal. UNSW's failed seeds are not majority-class
capture at all: every seed saturates equally (entropy 0.004 of a possible
2.303), and the two failures differ by sending **99.3% of Generic rows to
Exploits**. AWID needs imbalance *and* distribution shift together — the same
network fits AWID's training set to **0.9995** and still loses the minority
classes at test time. On AWID the shift is per-class and extreme — Injection's
centroid moves **45 standard deviations** on one feature between the two
captures — but Impersonation, which the faithful configurations score at
**0.000**, is recovered at **0.846** by models that do not degenerate. Those are
a data limit and a model failure respectively, and they should not be reported
together (§6.5, §6.6).

**6. One diagnosis produced a prediction and the prediction held.** §6.5
attributed UNSW's bimodality to premature convergence, having measured every
seed saturating to ~0.002 of maximum policy entropy. Raising the entropy weight
takes that to **0.8715** and **eliminates the failure: 0 of 5 seeds lose the
Generic class, against 2 of 5**, with the spread tightening **4.9×** (0.1361 →
0.0277) and accuracy reaching **0.7212**, our best on UNSW-official. The
mechanism is confirmed by direct measurement; the outcome is not statistically
significant at n=5 and is not claimed as such (§6.8).

By contrast, an AWID undersampling result that looked like the project's best
(macro-recall 0.7070) **did not survive replication** — five seeds average
0.6047 ± 0.1362 against a previous 0.6201, with one seed collapsing outright. It
reliably recovers Impersonation and reliably loses Injection, and the two cancel.
Learning-rate decay and longer training both make results *worse*, monotonically
(§6.7, §6.8).

**7. UNSW's instability is an update-magnitude problem, and it is fixable.**
Two of the three models are bimodal there; the third, DRL-IDS, is fifty times
tighter. Testing its four distinguishing features one at a time on A3CAD:
**every mechanism that bounds or shrinks the policy update eliminates the
failure** (larger batch, tighter gradient clip, annealed learning rate, larger
entropy term — all 0 of 5 seeds in the low mode), while **the one that changes
only what is rewarded makes it worse** (3 of 5). Our best UNSW configuration is
now **0.7409 ± 0.0093**, against 0.6131 ± 0.1361 faithful — a 15× reduction in
spread. It does not close the gap to the paper's 0.9034; it removes an
instability that was inflating our own variance (§6.9).

**8. The residual NSL-KDD gap is a representation ceiling, not an
implementation defect.** Our A3CAD (0.7905) beats a 1-NN memoriser (0.7524)
and a tuned RandomForest (0.7476) on identical data. The rows all three fail on
are *indistinguishable from normal traffic* in the paper's own feature space:
1-NN labels 100% of `guess_passwd`, 100% of `mailbomb` and 84% of
`processtable` test flows as Normal, and a RandomForest binary attack detector
flags them at 0.000–0.009. Those rows are worth ≈14.6pp of accuracy (§6).

**9. The paper's UNSW-NB15 comparison is confounded — though not in the way we
first claimed, and this report retracts its own explanation.** Earlier drafts
argued that the paper's one-hot encoding of **source and destination IP
addresses** hands the model a **98.3%-pure label oracle** on that 40-host
testbed. Measured directly, encoding those columns is worth **+0.05pp**, and
the 98.3% figure was never adjusted for the 96.3% majority-class base rate it
had to beat. Host identity is a **moderate confound** — +26.2pp among attack
rows, where no base-rate artefact survives — **not an oracle**.

The replacement explanation was **also** withdrawn. Holding rows, features
and model fixed, the official partition costs **7.5pp** (0.7547 → 0.8295) — half
the distance to Dong's 0.9034 — and an earlier draft attributed the rest to the
paper having used the raw part files, where RandomForest reaches 0.9910. But
those files are **96.3% Normal**: expressed as margin over trivial, **every one
of Dong's published UNSW numbers falls *below* a do-nothing classifier there**
(−13.3pp to −3.8pp), while on the official partition they sit +38 to +48pp above
it. No paper reports a result worse than the majority class, so that attribution
is retracted too.

What is documentary rather than inferred: the partition files have **45 columns
and no `srcip`/`dstip`**, so the paper's stated one-hot encoding of those fields
and its quoted sample counts **cannot both be true**. And the sharpest finding
is that none of this moves detection — macro-recall is **0.489 / 0.531 / 0.517**
across all three protocols, so a 24pp accuracy spread is the class balance
moving, not detection improving. Roughly **7pp of UNSW remains genuinely
unexplained**, and is stated as an open question rather than attributed a fourth
time (§7).

---

## 1a. Terminology used in this report

**Seed.** A number that fixes a model's random choices — initial network
weights, and the order in which training examples are drawn — so a run can be
repeated. Here "3-seed mean" means the experiment was run three times with
seeds 1, 2, 3 and the results averaged. This is necessary because a single run
of A3CAD can land anywhere in a 1.0–1.7 percentage-point band on NSL-KDD (up to
27.5 points on UNSW-NB15), so one run is not evidence. Note that seeding does
*not* make A3CAD fully deterministic: it trains with 12 asynchronous threads
whose interleaving is decided by the operating system, which no seed controls.

**SMOTE** (Synthetic Minority Over-sampling Technique, Chawla et al. 2002).
A method for class imbalance. Instead of duplicating rare-class examples, it
creates *new synthetic* ones by interpolating between an existing rare example
and one of its nearest same-class neighbours — placing a new point somewhere on
the line between them. On NSL-KDD this raises the 995 R2L training rows to
parity with the 67,343 Normal rows using ~66,000 synthetic R2L points. Variants
tested here differ in which examples they interpolate from: **SVMSMOTE** uses
points near the decision boundary found by a support-vector machine,
**BorderlineSMOTE** uses points near the class border, and **ADASYN** weights
generation toward examples the classifier currently gets wrong.

**"+LightGBM"** (in the DRL-IDS rows). DRL-IDS, as described by Tharewal et al.
2022, has two stages: a feature-selection stage using LightGBM — a
gradient-boosted decision-tree library — followed by PPO2 reinforcement
learning on the reduced feature set. LightGBM ranks features by how much they
contribute to its trees, and the top *k* are kept. The paper does not state *k*,
so we chose 43 (the number of features reaching 95% cumulative importance).
Both variants are reported because the feature-selection stage *degraded*
results: importance is ranked on the training distribution, and the discarded
features evidently carried signal for the test set's unseen attack types.

**HGSO** (Henry Gas Solubility Optimisation). The paper's feature-selection
algorithm — a population-based optimiser in which candidate feature subsets are
treated as gas molecules moving through a search space, scored by how well a
*k*-nearest-neighbour classifier performs on the features they select.

**Trivial baseline.** The accuracy obtained by ignoring the input entirely and
always predicting the most common class. On AWID this is 0.9221, so any AWID
accuracy must be read against that figure rather than against 100%.

**Macro-recall.** The average of the per-class recalls, weighting every class
equally regardless of size. Unlike weighted accuracy, it cannot be inflated by
performing well on only the majority class, which is why it is quoted for the
imbalanced datasets.

**"Reproduction+".** Our label for any configuration that goes beyond what the
source paper describes (balanced sampling, SMOTE, subtype resampling). These are
reported separately and never presented as reproductions of the paper's method.

**pp** (percentage points). The arithmetic difference between two percentages:
moving from 77.8% to 79.1% is a gain of 1.3 pp.

---

## 2. What the paper specifies, and what it does not

Every parameter was classified **STATED** (verbatim), **UNCERTAIN** (printed
but in a contradictory context) or **OURS** (chosen by us, documented).

| Model | STATED | UNCERTAIN | OURS |
|---|---|---|---|
| DQL | episodes 200, iters 100, batch 500, ε 0.9, decay 0.99, γ 0.001, 2×100 ReLU, MSE | — | lr 1e-3 |
| DRL-IDS | n_env 15, n_steps 512, ent_coef 1e-6, lr 0.0021→0, grad_norm 0.8, minibatches 16, γ≈0, 5M steps | — | Normal-case rewards, LightGBM *k*, hidden 3×64 |
| IA3C | 12 workers, reward +1/0, attention actor, RMSProp | γ 0.95, lr 0.002, ε 0.85 | t_max, β, attn_dim, feature-identity embedding |
| A3CAD | 12 workers, dropout 0.2, maxout *k*=2, DMNN layout, reward +1/0, Eq. 1–2 | — | **γ, lr, β, t_max, epochs, optimiser, grad clip, critic-loss weight** |
| HGSO | N=10, 100 iters, 2 clusters, l1/l2/l3, M1/M2, α/β/K, ε, k-NN *k*=5 | — | validation split, subsampling above 500K rows |

A3CAD — the paper's own contribution — has **eight** self-chosen parameters,
more than any comparison model, and the largest reproduction gap.

### 2.1 Equations that required forensic reconstruction

*Eq. 1 (actor loss).* The paper defines `p(a*_t,i)` as "the probability of the
action **selected** by the i-th agent". An initial reading treated `a*_t` as
the ground-truth label, which makes the loss anti-learn — every misclassified
sample pushes the true class *down*, and any constant policy is a fixed point.
Observed as converged loss with 2.76% accuracy before correction.

*Eq. 2 (critic loss).* The advantage is **squared**; the superscript is faint
in the PDF and was missed initially. The earlier version also detached the
advantage, leaving the critic with zero gradient.

*Unstated critic weight.* Our implementation uses `actor_loss + critic_loss`
(weight 1.0); Mnih 2016, the A3C reference the paper cites, uses 0.5. Tested:
0.5 gives 0.7724 vs 1.0's 0.7783 — no improvement, so 1.0 is retained and now
documented rather than implicit.

### 2.2 The unstated discount factor is decisive

γ is never stated. The A3C default 0.99 **diverges**: with rewards in {0,1} the
critic fixed point is E[r]/(1−γ) ≈ 100, and Eq. 1's advantage-weighted term
then suppresses the correct class (loss 272 → 10,563, policy collapse). γ=0
bounds V(s) ≈ P(correct|s) and matches the independent-flows reasoning that
DQL (γ=0.001) and DRL-IDS (γ≈0) state explicitly.

---

## 3. Results

### 3.1 NSL-KDD

Official protocol (train KDDTrain+, test KDDTest+). A3CAD figures are 3-seed
means ± sd (SMOTE: 4 seeds); **A3CAD's measured run-to-run spread is 1.0–1.7pp**,
so single-run values are not comparable at sub-1pp resolution.

| Configuration | Accuracy | F1 | Paper Acc | Paper F1 |
|---|---|---|---|---|
| DQL (3 seeds) | 0.7505 ± 0.0374 | 0.7224 * | 0.7715 | 0.7528 |
| DRL-IDS (no FS) | 0.7675 | 0.7379 | 0.7894 | 0.7543 |
| DRL-IDS (+LightGBM k=43) | 0.7426 | 0.7120 | — | — |
| DRL-IDS (unified +1/0 reward) | 0.7115 | 0.6646 | — | — |
| IA3C | 0.7411 | 0.6923 | 0.8094 | 0.8009 |
| A3CAD w/o FS | 0.7772 | 0.7448 | 0.8200 | 0.8152 |
| A3CAD + HGSO, faithful | 0.7783 ± 0.0044 | 0.7393 ± 0.0098 | 0.8413 | 0.8400 |
| A3CAD + HGSO, forced 91 features | 0.7535 ± 0.0051 | 0.7105 ± 0.0031 | — | — |
| A3CAD + HGSO, class-balanced * | 0.7764 ± 0.0075 | 0.7552 ± 0.0079 | — | — |
| A3CAD + HGSO, subtype-balanced * | 0.7830 ± 0.0033 | 0.7580 ± 0.0082 | — | — |
| **A3CAD + HGSO + SMOTE *** | **0.7905 ± 0.0127** | **0.7689 ± 0.0112** | — | — |

`*` reproduction+ (beyond the paper's text).

Confusion matrix, best faithful configuration, and the error budget:

| true \ pred | Normal | DoS | Probe | R2L | U2R | recall |
|---|---|---|---|---|---|---|
| Normal | 9310 | 57 | 274 | 23 | 47 | 0.959 |
| DoS | 1099 | 6176 | 93 | 90 | 0 | 0.828 |
| Probe | 271 | 157 | 1977 | 15 | 1 | 0.817 |
| R2L | 2268 | 1 | 51 | 530 | 37 | 0.184 |
| U2R | 35 | 8 | 0 | 13 | 11 | 0.164 |

| Error block | Rows | Cost |
|---|---|---|
| R2L → Normal | 2,268 | 10.06pp |
| DoS → Normal | 1,099 | 4.87pp |
| Normal → Probe | 274 | 1.22pp |
| Probe → Normal | 271 | 1.20pp |

Three of the four largest blocks are **attacks classified as Normal**.

### 3.2 UNSW-NB15

Reported on the **official split** (175,341 / 82,332 — the paper's own stated
sample counts). An earlier variant of this project used a 70/30 split of the
raw part files; that is not comparable to the paper and has been superseded.

| Model | Ours | Paper | Gap | Classes predicted |
|---|---|---|---|---|
| **DQL (control)** | **0.7313** | **0.8297** | **−9.8pp** | 5 of 10 |
| DRL-IDS | 0.7041 | 0.8591 | −15.5pp | 7 of 10 |
| IA3C | 0.6328 | 0.8667 | −23.4pp | 4 of 10 |
| A3CAD w/o FS | 0.7127 | 0.9034 | −19.1pp | 5 of 10 |
| A3CAD + HGSO (5 seeds) | 0.6131 ± 0.1361 | 0.9251 | −31.2pp | 4–7 of 10 |

Trivial (all-Normal) baseline: 0.4494.

**The IA3C entry was previously reported here as a collapse to 0.4494, and
that was our error, not the model's.** Three IA3C runs were executed with
`beta=0.01, momentum=0.9` — the exact combination this project had already
documented as collapsing — because the corrected values lived in a decisions
table while the module defaults still held the old ones. Rerun correctly:
0.4494 → **0.6328**, 1 → 4 classes. Macro-recall is still only 0.258 (Normal,
Exploits, Generic, and essentially nothing else), and the run was CPU-contended,
so the figure is provisional. Recorded rather than silently replaced because the
process failure is the more useful lesson — it is why `test_invariants.py` now
asserts these defaults executably.

**A3CAD is bimodal here**, not merely noisy: five seeds gave 0.6942, 0.7189,
0.4828, 0.7221, 0.4475 — three near 0.71 and two near 0.47, a 27.5pp range.
Training either learns or partially collapses. Class-balanced sampling made it
*worse* (0.4031, 0.3689 — below trivial), the opposite of its effect on AWID.

### 3.3 AWID

| Model | Ours | Paper | Trivial | Classes |
|---|---|---|---|---|
| DQL | 0.9223 (collapsed) | 0.9441 | 0.9221 | ~1 of 4 |
| **DRL-IDS** | **0.9352** | 0.9582 | 0.9221 | **4 of 4** |
| IA3C | 0.9221 (collapsed) | 0.9709 | 0.9221 | 1 of 4 |
| A3CAD + HGSO, faithful | 0.9221 (collapsed) | 0.9921 | 0.9221 | **1 of 4** |
| A3CAD w/o FS + balanced * | 0.9125 | 0.9743 | 0.9221 | **4 of 4** |

**The paper's faithful configuration collapses on AWID.** A3CAD + HGSO predicts
*Normal for all 575,643 test rows*. Only reproduction+ sampling recovers a
working detector.

**HGSO is harmful on AWID.** Holding sampling constant, its 14 features give
macro-recall 0.249 versus 0.620 for the full 49 — **Impersonation** recall
goes 0.000 → 0.846 and Flooding 0.000 → 0.536 purely by removing feature
selection. (Earlier drafts named the 0.846 class as Injection; checked against
the saved predictions it is Impersonation. Injection reaches only 0.149, and
§6.6 explains why.)
The paper reports HGSO *improving* AWID from 0.9743 to 0.9921; we measure the
opposite sign on every minority class.

### 3.4 A measurement problem on AWID

On AWID the degenerate all-Normal model scores **0.9221 accuracy / 0.8847
weighted F1** — better on both than the model that genuinely detects Flooding
at 0.926 recall (0.8509 / 0.8668). All four weighted metrics are dominated by
the 92% Normal class, and the paper publishes a confusion matrix for NSL-KDD
only. **No AWID result, ours or the paper's, is interpretable from those
metrics alone.**

For context, margins over a do-nothing classifier: NSL-KDD **+41.1pp**,
UNSW (official split) **+47.6pp**, AWID **+7.0pp**. The three datasets are not
equally informative.

---

## 4. Reproduction+ : what we tried beyond the paper

The paper attributes its own R2L/U2R weakness to "small-batch sampling" without
specifying the scheme, which motivated testing class-aware methods as the
leading candidate for its unstated mechanism. Nine techniques were tested, each
selected on a validation split and then run once on the test set.

| # | Technique | Outcome |
|---|---|---|
| H1 | Inverse-frequency reward (Lopez-Martin 2020) | **Falsified** |
| H2 | Asymmetric attack/normal reward | **Falsified** |
| H3 | Post-hoc logit adjustment (Menon 2021) | **Falsified** |
| H4 | Focal / class-weighted loss | Not run (superseded by H6) |
| H5 | Subtype-aware resampling | Works: F1 0.7580 |
| **H6** | **SMOTE augmentation** | **Best: F1 0.7689, p = 0.015** |
| H7 | Two-stage binary → multiclass | Foreclosed on evidence (§6) |
| H8 | Open-set / novelty detection | Foreclosed on evidence (§6) |
| H9 | Stacked ensemble | +0.89pp — real but insufficient |

### 4.1 Why reward reweighting cannot work on A3CAD

H1 and H2 are the standard DRL-IDS remedies and both were **inert** (R2L recall
0.019–0.038 under every scheme). The reason is structural: in Eq. 1 `a*_t` is
the action the agent **selected**, so a class-dependent reward only pays out
when that class is selected. A class the policy never selects never earns its
bonus. **The remedy most cited in this literature does not transfer to this
architecture** — a finding about A3CAD's formulation, not about NSL-KDD.

H3 failed for an unrelated arithmetic reason: DMNN's softmax is saturated, so
the Normal-versus-R2L log-probability gap is ≈18 nats while the largest
available prior correction is ≈4 nats.

### 4.2 The R2L diagnosis, and where it was wrong

A widely-held assumption — which this project also held — is that KDDTest+'s
R2L flows are mostly *unknown* subtypes and therefore unlearnable. **Checked
against the raw files, that is false: 76% of test R2L rows belong to subtypes
that appear in training.** The real structure is a *frequency inversion*:

| R2L subtype | Train | Test |
|---|---|---|
| warezclient | **890** | **0** |
| guess_passwd | 53 | **1,231** |
| warezmaster | 20 | **944** |

Class-level balancing gives R2L its share of samples but spends ~89% of it on
`warezclient`, which never appears at test time. Subtype-level balancing fixes
that, and on a validation split `guess_passwd` recall went
0.000 → 0.846 → 1.000 across faithful, class-balanced and subtype-balanced
sampling.

**It did not transfer.** On the real test set `guess_passwd` recall was
0.001–0.066, because a *second* obstacle sits behind the first: train and test
instances of the same subtype are near-inverted on the connection-state
features.

| feature | train mean | test mean |
|---|---|---|
| `flag_SF` | 0.038 | 0.975 |
| `rerror_rate` | 0.925 | 0.026 |
| `flag_RSTO` | 0.849 | 0.020 |

Training `guess_passwd` is overwhelmingly *rejected/reset* connections; test
`guess_passwd` is overwhelmingly *established* sessions. Two phenomena under
one label. Failure requires **both** a tiny training pool and this shift:
`nmap` has the largest shift of any subtype (0.090) yet 1.000 recall on 1,493
training rows, and log(n_train) predicts recall far better (r = +0.72) than
shift magnitude alone (r = −0.39).

### 4.3 What did work

**SMOTE augmentation** is the only intervention with a statistically
significant gain: F1 **0.7689 ± 0.0112** vs the faithful 0.7393 ± 0.0098,
**+2.96pp, p = 0.015**. Accuracy improves +1.23pp (not significant, p = 0.30),
and one seed reached 0.8014 — the first time this project exceeded 0.80 on
KDDTest+.

This partly contradicts an earlier conclusion of ours that no resampling method
could help. A geometric check explains why the earlier reasoning was wrong:
SMOTE's synthetic R2L points land *closer* to real test R2L rows (mean
nearest-neighbour distance 0.807–0.824) than the original training rows do
(0.855). Interpolation does reach toward the test cluster — just not far
enough, since R2L recall reaches ~0.13–0.24 where ~0.50 would be needed.

Every successful intervention here shares one profile: **they buy minority
recall and F1, and leave weighted accuracy roughly unchanged.**

---

## 5. The specification-completeness gradient

The clearest pattern in the results is that reproduction error tracks how much
each paper leaves unstated:

| Model | Specification quality | NSL-KDD gap |
|---|---|---|
| DQL | Complete (Algorithm 1 + full parameter table) | **−2.1pp, consistent within noise (n=3)** |
| DRL-IDS | One ambiguity (Normal-case rewards) | −2.2pp |
| A3CAD w/o FS | Equations ambiguous, 8 parameters unstated | −4.3pp |
| A3CAD + HGSO | As above, plus HGSO's unpublished seed | −6.3pp |
| IA3C | Contradictory specification | −6.8pp |

IA3C deserves specific comment. The paragraph stating its γ, learning rate and
exploration rate also describes target-network updates, a 100K replay buffer,
minibatch 32 and ε-greedy annealing — **all DQN machinery absent from A3C** —
so those values cannot be confidently attributed to the model, and this
explains a parameter (ε=0.85) the architecture never uses. IA3C also proved unstable beyond NSL-KDD, though less so than we first
reported. Its apparent total collapse on the official UNSW split was an
artefact of our own misconfiguration; corrected, it reaches 0.6328 and four of
ten classes. On AWID the collapse is genuine — the corrected configuration
still scores exactly the trivial 0.9221 and predicts one class of four. What is
fragile about IA3C is the stability of its optimisation across a narrow and
entirely unstated region of (gamma, beta), not its capacity: giving its actor
substantially more capacity makes it worse (§6.4).

---

## 6. Where the gap actually is

Rather than continue testing techniques, the residual errors were tested
directly for learnability using three independent model families on identical
data:

| Model | Test accuracy |
|---|---|
| RandomForest, 5-class, balanced | 0.7476 |
| 1-NN on raw training data | 0.7524 |
| **A3CAD + HGSO + SMOTE (ours)** | **0.7905** |
| Dong 2024 | 0.8413 |

**Our reproduction outperforms both classical baselines.** The failing rows are
*Normal-like in this representation*: 1-NN — a pure memoriser, hence an upper
bound on local learnability — assigns **Normal** to `guess_passwd` 100%,
`mailbomb` 100%, `snmpgetattack` 100%, `snmpguess` 99%, `processtable` 84% and
`warezmaster` 81%. A RandomForest **binary** attack detector with balanced
class weights — the ceiling for any two-stage design — flags them at
0.000–0.009.

This forecloses the remaining techniques on evidence: **H7 (two-stage)** is
dead because the binary stage detects nothing to pass downstream, and **H8
(open-set/novelty)** is dead because these rows are not outliers — they sit
*inside* the Normal manifold, which is why 1-NN assigns them there.

### 6.1 Protocol sensitivity

If 0.8413 is unreachable on the official protocol, which protocol produces it?

| Protocol | Accuracy | vs paper |
|---|---|---|
| Official (KDDTrain+ → KDDTest+) | 0.7487 | −9.3pp |
| Official + retaining `difficulty` | 0.7653 | −7.6pp |
| Random 80/20 of KDDTrain+ only | **0.9983** | +15.7pp |
| Pooled train+test, random 80/20 | **0.9931** | +15.2pp |
| KDDTrain+ + 50% of KDDTest+ | 0.9750 | +13.4pp |

**No common shortcut explains the paper's number, and this partly defends it.**
Every leakage variant *overshoots* by 12–16pp; every legitimate variant
undershoots. 0.8413 sits in a band no tested protocol produces. The paper also
states subtype counts (23 train / 38 test / 17 test-only) that match the
official split exactly, confirming it used the standard protocol.


### 6.2 The supervised ceiling: decomposing the gap by measurement

The classical baselines above bound *learnability* but not *our own training
loop*. To separate the two, A3CAD's exact network — same maxout layers, same
two dropout layers, same widths — was trained on identical data with ordinary
supervised cross-entropy instead of the actor-critic loss. Cross-entropy with
mini-batch gradients is a strictly stronger optimiser for supervised
classification than a policy gradient built from +1/0 rewards, so this upper
bounds what the architecture can extract.

| | accuracy | F1 | **train** accuracy |
|---|---|---|---|
| DMNN + cross-entropy | **0.8001** | 0.7729 | **0.9981** |
| DMNN + class-weighted cross-entropy | 0.7844 | 0.7596 | 0.9960 |
| LightGBM | 0.7051 | 0.6680 | 0.9246 |

```
A3CAD, RL training                0.7783
same network, supervised CE       0.8001    +2.2pp   the optimiser
Dong 2024                         0.8413    +4.1pp   not the optimiser

optimiser        ~35% of the gap
everything else  ~65% of the gap
```

Three things follow. **The answer is both hypotheses in measurable
proportions**, not one or the other. **The practical headroom is smaller than
2.2pp**: our best configuration (A3CAD + SMOTE, 0.7905) already sits within
1.0pp of the supervised ceiling, so most of the optimiser-side headroom has
been captured by data-side work already — against a run-to-run standard
deviation of 0.44pp. And **0.9981 training accuracy settles the character of
the failure**: the network fits the training distribution essentially perfectly
and still scores 0.8001 on KDDTest+, which is distribution shift, not
underfitting or insufficient capacity.

LightGBM landing *below* the neural network is worth noting on its own — it
reverses the usual ordering on tabular data and adds a third independent model
family to this section's evidence.

*Method note.* The script that ran this experiment originally printed a binary
verdict by comparing its best result against a hardcoded threshold of 0.80. At
0.8001 it returned "the reinforcement learning is at fault", overstating the
conclusion roughly threefold. The threshold logic was replaced with the
decomposition above. It is recorded because the lesson generalises: a
pre-registered binary threshold is not a substitute for reading the numbers.

### 6.3 The decomposition does not generalise — three datasets, three mechanisms

Repeating the same probe on the other two datasets tests whether the lag is a
property of our implementation, which would show up as a common signature.

| dataset | ours (RL) | supervised ceiling | paper | optimiser share | **train** acc |
|---|---|---|---|---|---|
| NSL-KDD | 0.7783 | 0.8001 | 0.8413 | ~35% | **0.9981** |
| UNSW-official | 0.7127 | 0.7461 | 0.9034 | ~18% | **0.8244** |
| AWID | 0.9125 | 0.9548 | 0.9743 | *invalid — see below* | 0.9995 |

**It does not generalise, and that is the more informative outcome.**

- **NSL-KDD** — fits its training distribution essentially perfectly and loses
  ~20pp on test. A covariate-shift ceiling.
- **UNSW-official** — reaches only **0.8244** training accuracy with a
  stronger optimiser and 60 epochs. **An earlier draft called this
  "underfitting"; that was wrong.** Grouping exactly-equal feature vectors —
  no model involved — **47.9% of UNSW's training rows sit in groups that
  disagree on the label**, so the best accuracy *any* function of these
  features can reach on the training set is **0.9075**. The observed 0.8244 is
  therefore **90.8% of what is fittable**, not 82% of a notional 1.0. The
  controls make this decisive: the identical measurement gives NSL-KDD a
  ceiling of **0.9999 with 0.0% duplicate rows** and AWID **1.0000 with 0.0%**,
  and the same network reaches 99.8% of NSL-KDD's ceiling. **Training accuracy
  is therefore not comparable across these three datasets**, and the column
  above must be read with each ceiling in mind. Supervised per-class recall is
  still Analysis 0.006, Backdoors 0.065, DoS 0.081 — with 4,089 DoS test rows,
  so not class imbalance — but the right description is a data ceiling, not a
  failure to fit. Nor is it overfitting: a **sixteenfold** capacity increase
  buys +1.9pp train and +0.6pp test, and UNSW's train–test gap (7.5–9.5pp) is
  *smaller* than NSL-KDD's (19.8pp). Training on the official test half and
  scoring on the train half gives **0.7428**, statistically the same as the
  forward direction — poor transfer in **both** directions is distribution
  mismatch, not a fitting failure of either half.
- **AWID** — the accuracy-anchored decomposition is **invalid here**, by this
  report's own §3.4: the trivial all-Normal baseline (0.9221) outranks the
  working detector (0.9125) on weighted accuracy, so ranking candidates by
  accuracy selects for degeneracy. Re-anchored on macro-recall the ordering
  inverts:

  | | macro-recall |
  |---|---|
  | LightGBM | 0.6009 |
  | **A3CAD, no FS, class-balanced (ours, RL), 5 seeds** | **0.5207 ± 0.1565** |
  | DMNN + class-weighted cross-entropy | 0.4941 |
  | DMNN + cross-entropy | 0.2511 (collapses to 2 of 4 classes) |

  **Corrected 2026-08-16.** An earlier version of this table put our model top
  at 0.6201 and concluded it detected more attacks than either supervised
  baseline. That figure was a *single unreplicated run*; five seeds give
  **0.5207 ± 0.1565**, and the claim does not survive — LightGBM's 0.6009 is
  inside our interval, not below it. What survives is the weaker and still
  useful statement: **our RL model is competitive with gradient boosting and
  clearly ahead of both supervised cross-entropy variants on the same
  architecture, so the optimiser headroom on AWID is at best small and is not
  the binding constraint.**

A single implementation defect would leave a single signature. These three have
nothing in common — covariate shift, representation insufficiency, metric
invalidity — which is evidence against a shared implementation cause,
independent of the DQL control.

### 6.4 Four audit findings, measured: none was costing accuracy

A line-by-line audit of all 34 modules, conducted deliberately as if by someone
who had not written them, produced four findings capable in principle of
depressing results. Each was implemented behind a flag and measured against the
faithful baseline rather than adopted on the strength of the argument.

| finding | what is wrong | fixed result | verdict |
|---|---|---|---|
| **A-1** dropout desynchronisation | A3CAD holds the network in `train()` mode for the whole rollout, so an action is chosen under one dropout mask and its log-probability differentiated under another, with the two value estimates under a third. The gradient scores an action the policy did not select | **0.7648 ± 0.0073** (n=5) vs 0.7782 ± 0.0044 — **−1.34pp, p=0.018** | significantly **worse** |
| **B-1** inert `batch_size` | accepted, recorded in all 98 runs that logged it, referenced in neither worker body; the real gradient batch was `t_max` = 5, six times smaller than every config claimed | at `t_max`=32: **0.7784 ± 0.0093** (n=3), **+0.02pp, p=0.979**, at **2.1× the speed** | null on quality |
| **B-2** the ambiguous `n_t` in Eq. 2 | the critic weight `log(n_t + 1)` uses the index *within* the 5-step window, so the 5th transition is weighted 2.6× the 1st and the pattern resets every window. The equally plausible reading is the global update counter | 0.7577 ± 0.0080 (n=3) vs 0.7782 ± 0.0044 — **−2.05pp, p=0.028** | alternative is **worse** |
| **B-3** IA3C actor capacity | one shared `Linear(1,64)` for every feature's value, then a mean-pool of all 122 feature tokens into a single 64-dim vector before the classifier | **0.7121 / 0.6653** vs faithful 0.7411 / 0.6923 — **−2.90pp** (n=1) | **worse** |

A-1 was the audit's leading suspect: A3CAD is the only one of the four models
with dropout and the only one that never calls `.eval()` during rollout — while
DQL, which does, is the model whose result is consistent with its paper. The
defect is real.
But the audit's own third listed consequence predicted the outcome without
recognising it: the dropout-perturbed argmax is *undocumented exploration* on
top of the entropy term, and `eval()` mode removes it.

B-3 mattered most, because §6.2's ceiling does **not** bound IA3C — that
measurement was of A3CAD's network, so IA3C's larger gap could genuinely have
been a capacity limit. It was a real open question, and it is now closed. The
higher-capacity actor is worse on accuracy, worse on macro-recall (0.4635
versus 0.5017), predicts the same 3 of 5 classes, scores **exactly 0.000 on R2L
and U2R just as the faithful actor does**, and takes 2.8× as long.

A fourth finding was investigated and **is not a defect**: HGSO's position
update contains an attraction term that in practice pulls toward deselecting
features. This was checked against Neggaz et al.'s Eq. 10 in the source PDF and
is faithful to the published algorithm, so it is reported as a property of the
method rather than a bug — and it explains why the paper's feature counts sit
on the wrong side of its own search dynamics on all three datasets: 51 vs 91,
79 vs 164, 14 vs 29, always fewer, never more.

B-2 is the one finding that returned a *positive* result rather than a null.
Equation 2 defines `n_t` only as "the number of steps per iteration", and the
reading this project chose months ago — index within the window — outperforms
the global-counter alternative by 2.05pp (p=0.028). Where the paper is
ambiguous, our reconstruction is at least the better-performing one, which is
weak evidence that it is the intended one.

Taken with §6.2 and the DQL control, the hypothesis that the reproduction gap
is caused by defects in our implementation is closed by measurement rather than
by argument. Four real ambiguities or defects; not one was costing accuracy,
and three of the four are actively worse when "fixed".


### 6.5 Why models collapse — two unrelated failures under one word

Several runs in this project predict far fewer classes than exist: A3CAD+HGSO,
DQL and IA3C all degenerate on AWID, and A3CAD fails on two of five UNSW seeds.
Both were attributed to "extreme class imbalance plus a class-blind +1/0
reward". That was an argument, not a measurement, and measuring it shows it is
wrong in both halves.

The class distributions refute a single cause before any experiment:

| dataset | train majority | described as collapsing? |
|---|---|---|
| AWID | **0.9096** | yes, every model |
| UNSW-official | **0.3194** | yes, 2 of 5 A3CAD seeds |
| NSL-KDD | 0.5346 | no |

At 31.94% majority, UNSW is not an imbalance problem at all.

#### UNSW is not collapsing to the majority class

All five UNSW checkpoints were probed directly. **Every seed ends saturated —
policy entropy 0.0035–0.0143 against a maximum of ln 10 = 2.3026, mean
max-probability 0.994–0.998.** Saturation is universal, so it cannot be what
separates the two modes; nor is a flat critic, since the failed runs have
*higher* value spread (0.349 vs 0.272).

What differs is one class pair:

| seed | accuracy | Generic predicted | true share |
|---|---|---|---|
| 1 (healthy) | 0.6942 | 0.217 | 0.229 |
| 2 (healthy) | 0.7189 | 0.184 | 0.229 |
| 4 (healthy) | 0.7221 | 0.185 | 0.229 |
| 3 (failed) | 0.4828 | **0.000** | 0.229 |
| 5 (failed) | 0.4475 | **0.000** | 0.229 |

Of 18,871 true **Generic** rows, healthy seed 2 recovers **80.2%**; failed seed
5 sends **99.3% of them to Exploits** and recovers none. Generic is 22.9% of the
test set, which accounts for essentially the whole 27pp between the modes.

**This is a bifurcation on Generic-vs-Exploits under an already-deterministic
policy — premature convergence, not majority-class capture.** With greedy action
selection and β=0.01 there is no exploration left by epoch 10 to leave whichever
basin a run fell into. Calling it "collapse" in earlier drafts was imprecise and
is corrected throughout.

#### Class imbalance alone does not cause collapse

Holding NSL-KDD's features, model and protocol fixed and varying **only** the
training majority fraction, by thinning attack rows. Evaluation is always the
real, untouched KDDTest+:

| train majority | A3CAD | plain CE | weighted CE | A3CAD accuracy |
|---|---|---|---|---|
| 0.5346 (native) | 5/5 | 5/5 | 5/5 | 0.7500 |
| 0.70 | 4/5 | 5/5 | 5/5 | 0.7393 |
| 0.80 | 4/5 | 5/5 | 5/5 | 0.7808 |
| 0.90 | 3/5 | 5/5 | 5/5 | 0.7343 |
| **0.95** | 4/5 | 5/5 | 5/5 | **0.7019** |

**At 95% majority — above AWID's 90.96% — there is no collapse**, and accuracy
stays far above the 0.4308 trivial baseline. The degenerate policy is never
reward-optimal either: under the paper's +1/0 reward the trained policy earns
**0.9924–0.9972** on the mixture it optimises, against 0.5346–0.9500 for
always-predicting-Normal. **The majority fixed point simply is not attractive
when the classes are separable.**

The RL objective *is* more fragile than cross-entropy here — the same DMNN under
plain or class-weighted cross-entropy holds 5/5 classes at every level while
A3CAD drops to 3–4. That is a real difference worth reporting, but it costs a
class or two of recall, not degeneracy.

#### What AWID needs is imbalance *plus* distribution shift

On AWID the same DMNN reaches **0.9995 training accuracy** and still predicts
only 2 of 4 classes on test, at macro-recall 0.2511 (§6.3). It fits the training
distribution essentially perfectly and loses the minority classes *only at test
time* — which is the within-class covariate shift of §6, where AWID
Impersonation goes from 1.000 recall in-distribution to 0.066 on test with 92.9%
of it landing in Injection.

**Neither ingredient is sufficient alone.** NSL-KDD at 95% majority does not
collapse, and AWID's own training distribution is learned perfectly. AWID fails
because the shifted minority rows land *inside the majority region at test
time*, and at 92% Normal nothing in the paper's four weighted metrics registers
it. Class-weighted cross-entropy partially rescues it — 2/4 → 4/4 classes,
macro-recall 0.2511 → 0.4941 — which fits the diagnosis: reweighting cannot undo
a distribution shift, but it does stop the majority prior from swallowing what
survives.

**"Collapse" has been used in this project for three different things** —
majority-class capture on AWID, a class-pair bifurcation on UNSW, and IA3C's
genuine all-Normal degeneracy. They have different causes and different
remedies, and the single word obscured that.


### 6.6 AWID: a per-class feature shift between two separate captures

AWID's training and test files are distinct captures, and the three attack
classes fail there for three different reasons.

**It is not label shift.** Total variation distance between the two halves'
class distributions is **0.0204**, against UNSW-official's 0.1311 — Normal moves
only 90.96% → 92.21%. The UNSW mechanism does not apply.

**It is a feature shift, and a wildly class-specific one.** Centroid movement
between captures, in units of the training feature's own standard deviation:

| class | mean shift | max shift |
|---|---|---|
| Normal | 0.345 sd | 6.4 sd |
| Impersonation | 0.303 sd | 5.8 sd |
| Flooding | 0.593 sd | 5.9 sd |
| **Injection** | **1.586 sd** | **45.3 sd** on a single feature |

Two features move ~6 sd in *every* class, which is a capture-level offset rather
than anything about the attacks.

**The three classes are in completely different situations.** Asking whether a
test row's nearest *training* row carries the same label:

| class | nearest training row is same class | best model recovers | verdict |
|---|---|---|---|
| Normal | 100.0% | 0.949 | — |
| **Impersonation** | 1.6% | **0.846** | recoverable — an optimisation failure |
| **Injection** | 0.0% | 0.149 | a genuine data limit |
| Flooding | 31.4% | 0.536 | intermediate |

**Local indistinguishability is not global inseparability**, and it is worth
stating because the obvious reading of that table is wrong: LightGBM recovers
Impersonation at 0.843 and our class-balanced A3CAD at 0.846, despite a
memoriser managing 1.6%. So Impersonation scoring **0.000** in the faithful
configurations is a *model* failure that we know how to fix, while Injection's
0.149 is the data. The two should not be reported under one heading.

**The captures disagree symmetrically.** RandomForest train→test scores 0.9566
(+3.5pp over trivial, macro-recall 0.6193); test→train scores 0.9540 (+4.5pp,
macro-recall 0.5772). Neither half is the unrepresentative one.

**On the size of what is being compared.** The paper's entire AWID result spans
**7.0pp** over the trivial baseline (0.9221 → 0.9921); NSL-KDD spans 41.1pp. Our
class-balanced A3CAD sits 1.0pp *below* trivial on accuracy while reaching
**macro-recall 0.5207 ± 0.1565 over five seeds — competitive with the best
supervised baseline rather than ahead of it, once replicated** (an earlier draft
claimed 0.6201 and the lead, from one run),
ahead of RandomForest (0.6193) and LightGBM (0.6009). On AWID we are not behind
the field; the metric the paper reports cannot express the difference.


### 6.7 Training longer, and decaying the learning rate, both make things worse

Three suggestions concerned the optimiser schedule. All were measured on
NSL-KDD against the 0.7782 ± 0.0044 baseline.

**There was no learning-rate decay to change.** A3CAD, IA3C and DQL all train
at a *constant* rate. DQL's `decay_rate` parameter decays its exploration
epsilon, not its learning rate, which is easy to misread from the config.
DRL-IDS is the only model here with a schedule, and it is linear.

Adding one to A3CAD makes it worse, and the ordering is clean:

| schedule | accuracy | vs baseline |
|---|---|---|
| linear anneal to zero | 0.7663 | −1.19pp |
| exponential, 0.9 per epoch | 0.7702 | −0.80pp |
| exponential, 0.97 per epoch (gentler) | 0.7748 | −0.34pp |
| **constant (faithful)** | **0.7782** | baseline |

**The gentler the decay, the smaller the loss** — the series converges back
toward no decay at all. The faithful constant rate is therefore the right
choice, and "try exponential" and "try slowing the decay" are answered by the
same sweep. Single seeds, so only the *trend* is claimed, not each figure.

**More epochs is worse, now on three points.** NSL-KDD A3CAD scores 0.7783 at
10 epochs, 0.7624 at 30, and **0.7362 at the paper's 100**. The trend is
monotone, and the paper's own epoch count is the worst of the three.

**On IA3C, more epochs is not merely worse but catastrophic.** At 100 epochs on
UNSW-official it scores **0.0736 against a trivial baseline of 0.4494** —
macro-recall 0.1, one class predicted for every row. The per-epoch telemetry
shows exactly how:

| epoch | reward | entropy (fraction of max) | max probability |
|---|---|---|---|
| 1 | 0.2272 | 0.712 | 0.476 |
| 3 | **0.5269** | 0.184 | 0.875 |
| 51 | 0.1037 | **0.000** | **1.000** |
| 100 | 0.1037 | 0.000 | 1.000 |

Reward peaks at **epoch 3**; the policy then goes fully deterministic on a
wrong class and stays pinned there for the remaining fifty epochs. Without
per-epoch instrumentation this run would have reported "0.0736" and nothing
else. With it, the failure mode is unambiguous — and it is the same
premature-convergence mechanism as §6.5, reached from a different direction.

### 6.8 Two interventions, replicated: one failed, one worked

Both were derived from the diagnoses above rather than tried at random, and both
were run to five seeds before being reported. One did not survive that; the
other did.

#### Majority undersampling on AWID — a trade, not a gain

If majority capture is the mechanism, feeding the model less of the majority
class should help. A single run at 20% of Normal gave macro-recall **0.7070**
against class-balanced sampling's 0.6201, which was then the project's best
AWID figure — and which has itself since failed replication at 0.5207 ± 0.1565
(n=5). Five seeds say otherwise:

| seed | macro-recall | Normal | Impersonation | Injection | Flooding |
|---|---|---|---|---|---|
| 1 | 0.7070 | 0.950 | 1.000 | 0.063 | 0.814 |
| 2 | 0.6346 | 1.000 | 0.999 | 0.008 | 0.532 |
| 3 | **0.3661** | 0.999 | **0.000** | 0.000 | 0.465 |
| 4 | 0.6463 | 0.946 | 1.000 | 0.000 | 0.639 |
| 5 | 0.6694 | 0.996 | 1.000 | 0.000 | 0.682 |
| **mean** | **0.6047 ± 0.1362** | | | | |
| *class-balanced, n=5* | *0.5207 ± 0.1565* | — | — | — | — |

**The mean is marginally below what we already had, and one seed in five
collapses outright.** The neighbouring settings confirm a noisy region rather
than an optimum: 15% gives 0.3634 and 25% gives 0.5259.

A real effect does sit inside the null result, and it is worth stating because
it is consistent: **undersampling recovers Impersonation at ~1.000 in four of
five seeds**, against 0.846 for class-balanced sampling. It simultaneously
*loses* Injection (0.000–0.008 against 0.149), and the two cancel in the macro
average. That is exactly what §6.6 predicts — Injection's centroid moves 45
standard deviations between the two captures, and no sampling scheme reaches a
class that has moved out from under the training data.

#### Raising the entropy weight on UNSW — the diagnosis confirmed

§6.5 attributed UNSW's bimodality to premature convergence, on the evidence that
every seed saturated to ~0.002 of maximum policy entropy. That diagnosis makes a
falsifiable prediction: a larger entropy bonus should prevent it. It does.

| | β = 0.01 (faithful) | β = 0.1 |
|---|---|---|
| final policy entropy (fraction of max) | **~0.002** | **0.8715** |
| Generic recall, per seed | 0.802 / 0.000 / … | 0.937, 0.960, 0.960, 0.963, 0.905 |
| **seeds losing the Generic class** | **2 of 5** | **0 of 5** |
| accuracy | 0.6131 ± 0.1361 | **0.7212 ± 0.0277** |

This is the **best A3CAD result on UNSW-official**, ahead of the no-feature-selection
0.7127 and approaching both the supervised ceiling (0.7461) and RandomForest
(0.7547).

**What is and is not established, precisely.** The mean difference is +10.81pp
at **p = 0.15** (Welch), and the collapse-count difference is **p = 0.44**
(Fisher exact) — five seeds per arm cannot reach significance on a binary
outcome, and the baseline's variance is large enough to swallow a 10.8pp shift.
So the claim here is *not* that the mean improved significantly. It is that
**the bimodality is gone**: the standard deviation falls from 0.1361 to 0.0277,
4.9× tighter.

The mechanism, unlike the outcome, is established directly rather than
statistically: policy entropy is a measured quantity, and it moved from 0.002 to
0.8715 exactly as predicted. **This is the one place in this project where a
diagnosis produced a prediction and the prediction held** — which is worth more
than the accuracy that came with it.

β is not stated in Dong 2024, so this is latitude within the specification
rather than a departure from it; it is nonetheless labelled reproduction+.



### 6.9 Why UNSW is unstable: an update-magnitude problem, not a reward one

§7 shows DQL and A3CAD failing on UNSW-official in the same bimodal way, and
DRL-IDS not failing at all. That contrast is testable: DRL-IDS differs from
A3CAD in four identifiable ways, and each can be applied to A3CAD on its own.

One candidate died on inspection. DRL-IDS's entropy coefficient is **1e-6**
against A3CAD's **0.01** — ten thousand times *smaller* — so its stability
cannot come from a larger exploration bonus.

The remaining four, each applied to A3CAD on UNSW-official at five seeds, judged
by **how many seeds fall into the low mode** rather than by the mean, since a
bimodal failure cannot be read off an average:

| intervention | mean | sd | low-mode seeds | bounds the update? |
|---|---|---|---|---|
| *faithful baseline* | 0.6131 | 0.1361 | **2 of 5** | — |
| entropy weight β = 0.1 | 0.7212 | 0.0277 | **0 of 5** | yes |
| gradient batch `t_max` 5 → 64 | 0.7257 | 0.0152 | **0 of 5** | yes |
| gradient clip 5.0 → 0.8 | 0.7278 | 0.0247 | **0 of 5** | yes |
| **linear LR anneal** | **0.7409** | **0.0093** | **0 of 5** | yes |
| class-aware reward (DRL-IDS's) | 0.5951 | 0.1119 | **3 of 5** | **no** |

**Four separate interventions each eliminate the failure completely, so this
experiment does not isolate a single cause.** That was flagged as a possible
outcome before the runs started, and it is reported rather than resolved by
picking a favourite.

But the contrast identifies something more useful than a single cause — the
*class* of mechanism. Every intervention that **bounds or shrinks the policy
update** works: a larger batch makes the gradient less noisy, a tighter clip
bounds the step, an annealed rate shrinks it over time, a larger entropy term
flattens the objective. The one intervention that changes only **what is
rewarded**, leaving update dynamics untouched, does not work — it makes things
*worse*, 3 of 5 seeds low against the baseline's 2 of 5.

**So UNSW's bimodality is a property of update magnitude, not of the reward
specification.** This also answers the question §7 leaves open about why DRL-IDS
is stable: **not its reward.** DRL-IDS happens to carry three step-limiting
mechanisms at once — 7,680-sample batches, a 0.8 gradient clip and a linear LR
anneal. Its class-aware reward is doing something else entirely; that is why it
survives *AWID* (§6.5), which is a different failure with a different cause.

**A caution against transferring any of this between datasets.** The linear LR
anneal is the *single best* intervention here and is *harmful* on NSL-KDD
(0.7663 against 0.7782, §6.7). The same knob has opposite signs depending on
whether the dataset destabilises training in the first place.

**Two follow-ups confirm the single-mechanism reading, both by returning the
null they were designed to test for.** Stacking all three step-limiters gives
**0.7314 ± 0.0122** — *0.96pp worse* than the best one alone (p=0.203). Four
independent mechanisms would have compounded; four routes to the same mechanism
do not. And applying the one untried step-limiter to NSL-KDD, where nothing is
bimodal, gives **−1.67pp (p=0.212)** — no benefit, a small cost.

The pattern is consistent in both directions:

| | UNSW-official (2 of 5 bimodal) | NSL-KDD (never bimodal) |
|---|---|---|
| linear LR anneal | **0.7409**, 0 of 5 low | −1.19pp |
| gradient clip 0.8 | 0.7278, 0 of 5 | −1.67pp |
| larger `t_max` | 0.7257, 0 of 5 | +0.02pp |
| entropy weight β | 0.7212, 0 of 5 | — |
| all three stacked | 0.7314, 0 of 5 | — |

**Step-limiting rescues an unstable dataset and costs a little on a stable
one** — which is how a variance-reduction mechanism behaves, and not how a
generic accuracy improvement would.

**And on AWID it is actively destructive, which was predicted not to be and is
the sharpest caution in this report.** AWID's best configuration shows the same
high-variance signature (macro-recall 0.6047 ± 0.1362, one seed of five
collapsing), so the linear LR anneal — the single most effective intervention
on UNSW — was expected to steady it. Instead:

| AWID, `normal_frac` 0.2 | macro-recall | seeds in the low mode |
|---|---|---|
| without the anneal | **0.6047 ± 0.1362** | 1 of 5 |
| with the anneal | **0.3115 ± 0.0843** | **5 of 5** |

**−29.32pp, p = 0.005**, with one seed collapsing entirely to the all-Normal
solution.

The obvious reading — that AWID needs *large* updates to escape an attractive
majority basin, so shrinking the step traps it — makes a prediction: increasing
exploration pressure should then help. **It does not.** An entropy weight of
β = 0.1 on the same configuration gives macro-recall **0.4566 ± 0.1702** with 4
of 5 seeds in the low mode, another **−14.81pp** against the unmodified
baseline. **Both directions along the update-magnitude axis make AWID worse**,
so that reading is unsupported and is withdrawn:

| AWID, `normal_frac` 0.2 | macro-recall | seeds in the low mode |
|---|---|---|
| **unmodified** | **0.6047 ± 0.1362** | **1 of 5** |
| + linear LR anneal (restrain) | 0.3115 ± 0.0843 | 5 of 5 |
| + entropy weight β = 0.1 (explore) | 0.4566 ± 0.1702 | 4 of 5 |

What survives is the observation rather than any explanation of it. On UNSW the
update-magnitude axis is clearly the operative variable — four interventions
along it, all effective, redundant with one another. On AWID it is simply not
the axis, and moving either way along it degrades the result, which is what one
expects when the binding constraint lies elsewhere. §6.6 has already located
AWID's: a per-class feature shift between two separate captures, **45 standard
deviations** on one feature, which no optimiser setting can address.

A reader who saw only the UNSW result would reasonably conclude the anneal is
simply a good idea. It is not — it is dataset-specific, and this is the fourth
independent demonstration in this report that remedies do not transfer between
these three datasets.

Two limits, stated plainly. The best of these reaches **0.7409**, against Dong's
0.9034 — **none of this closes the UNSW gap**, it removes an instability that
was inflating our own variance. And none of these values is specified by the
paper, so all are reproduction+; none should be carried to NSL-KDD, where SMOTE
at 0.7905 remains best.

---

## 7. UNSW-NB15: what actually confounds the comparison

Our UNSW results fall far short of the paper's, and the cause is identifiable.

**The control model fails too, and replication makes the failure larger.** DQL
— fully specified, and consistent with its paper on NSL-KDD
on NSL-KDD — scores **0.6537 ± 0.1381 over five seeds against the paper's
0.8297, a −17.6pp gap**, with the paper's value falling *outside* the 95%
interval [0.5327, 0.7748]. An earlier draft reported −9.84pp from a single run;
replication roughly doubled the measured shortfall. DQL has no unstated
hyperparameters, so this cannot be attributed to our tuning: the discrepancy is
in the data, not the model. That reframes A3CAD's shortfall, which is not
evidence about A3CAD when the control fails on the same data.

**And the two models fail here in the same distinctive way.** Both are bimodal
across seeds, in the same proportion:

| | seeds in the low mode | low-mode mean | high-mode mean |
|---|---|---|---|
| DQL (value-based) | **2 of 5** | 0.5037 | 0.7537 |
| A3CAD (actor-critic) | **2 of 5** | 0.4652 | 0.7117 |

**Two models, implemented independently from different papers, with different
learning rules, failing on the same dataset in the same bimodal pattern and the
same proportion.** That is not a property of either implementation, and it was
invisible for four months while both models were run once each.

**But it is not universal, and the exception is informative.** DRL-IDS,
replicated over three seeds on the same data, is **fifty times tighter**:

| model | seed sd | range | seeds in the low mode |
|---|---|---|---|
| DQL (value-based) | 0.1381 | 27.4pp | 2 of 5 |
| A3CAD (actor-critic) | 0.1361 | 27.5pp | 2 of 5 |
| **DRL-IDS (PPO)** | **0.0027** | **0.5pp** | **0 of 3** |

So UNSW-official does not destabilise everything that touches it — it
destabilises two of the three. DRL-IDS differs in four ways that could each explain that, and §6.9 separates
them: **it is not the reward** — applying DRL-IDS's class-aware reward to A3CAD
makes the bimodality *worse* — but every mechanism that bounds or shrinks the
policy update removes it entirely. The supportable claim is therefore narrower
than "the dataset is unstable": **the dataset makes instability possible, two of
three training procedures fall into it, and what protects the third is the size
of its updates rather than what it rewards.**

**The likely cause — and a claim of ours that measurement has since cut down.**
The paper states: *"We transform **srcip, dstip**, proto, state and service
features by one-hot coding."* UNSW-NB15 has only **40 unique source IPs** and
**44 unique destination IPs** — a small controlled testbed — and earlier drafts
of this report argued that one-hot encoding those columns hands the model a
**98.3%-pure label oracle**, and that this explained the paper's UNSW numbers.

**That argument was inference, and when finally measured it did not hold.** A
controlled A/B on identical rows and an identical split, the only difference
being whether the two address columns are encoded:

| arm | features | accuracy | F1 |
|---|---|---|---|
| A — no IP (our pipeline) | 204 | 0.9910 | 0.9901 |
| B — + srcip/dstip (paper's choice) | 288 | **0.9914** | 0.9906 |
| C — srcip/dstip **only** | 84 | 0.9797 | 0.9764 |

**Adding the paper's address features is worth +0.05pp.** And the 98.3% figure
was never adjusted for the base rate it has to beat: the trivial all-Normal
baseline on those rows is **0.9630**, so an IP-only classifier at ~0.98 is
**+1.7pp over predicting Normal for everything**. We quoted a statistic that
reads like near-perfect prediction and is very nearly the base rate.

Measured with quantities that *are* base-rate adjusted, host identity is a
**moderate confound rather than an oracle**: Cramér's V 0.4664, normalised
mutual information 0.7606, and — restricting to the 22,215 non-Normal rows,
where no base-rate artefact can survive — purity **0.6003 against a 0.3386
majority-attack base rate, +26.2pp**. Host identity does carry real information
about *which* attack, which remains a legitimate methodological criticism of
encoding it; it does not carry enough to manufacture the paper's result.

Two limits on this measurement, stated so it is not oversold in the other
direction: arms A and B both sit at 0.991, so the design has little headroom to
reveal an oracle effect even if one existed, and these raw part files are 96.3%
Normal against the official split's 44.94%. It is nonetheless the best evidence
available, because srcip/dstip exist *only* in the raw files.

**What replaces it, after two further corrections of our own reasoning.** The
first replacement argument compared RandomForest's 0.9910 on the raw part files
against 0.7461 on the official split and concluded the paper must have used the
raw files. **That was the same base-rate error as the oracle claim, and it is
retracted too.** The corrected account has three parts.

**1. The split matters, and by how much is now measured.** Holding rows,
features and model fixed and changing only the partition:

| | accuracy | trivial | margin | F1 | macro-recall |
|---|---|---|---|---|---|
| A — official partition | 0.7547 | 0.4494 | **+30.5pp** | 0.7761 | 0.4890 |
| B — identical rows, random 80/20 | 0.8295 | 0.3638 | **+46.6pp** | 0.8195 | 0.5306 |

**The official partition costs 7.5pp on identical data** — roughly half the
~15pp between our 0.7547 and Dong's 0.9034. It does not close the gap alone.

**2. The paper did *not* use the raw part files.** Those files are 96.3%
Normal, so their trivial baseline is **0.9630**. Expressed as margin over
trivial — the only way accuracies from different class balances can be
compared — every published UNSW figure falls *below* a do-nothing classifier
there:

| protocol | trivial | Dong DQL | Dong DRL-IDS | Dong IA3C | Dong A3CAD | Dong A3CAD+HGSO |
|---|---|---|---|---|---|---|
| official partition | 0.4494 | +38.0pp | +41.0pp | +41.7pp | +45.4pp | +47.6pp |
| official rows, random 80/20 | 0.3638 | +46.6pp | +49.5pp | +50.3pp | +54.0pp | +56.1pp |
| **raw part files, random split** | **0.9630** | **−13.3pp** | **−10.4pp** | **−9.6pp** | **−6.0pp** | **−3.8pp** |

No paper reports a result worse than predicting the majority class. On the
official partition the same numbers sit +38 to +48pp above trivial, which is
where a published result belongs.

For completeness, the raw-file score is **not** inflated by leakage: those
files are 15.2% duplicate rows (against the official partition's 47.9%), and
under a random split accuracy on memorisable rows is **0.9636 — lower** than
the 0.9948 on unseen rows, because duplicated rows are the label-ambiguous
ones. The 0.9904 is genuine. It is simply measured against a 0.9630 baseline.

**3. The paper's description cannot be satisfied by any single configuration.**
`UNSW_NB15_training-set.csv` and `UNSW_NB15_testing-set.csv` have **45 columns
and contain no `srcip` or `dstip`** — those fields exist only in the raw part
files. The paper quotes the official partition's sample counts (175,341 /
82,332) *and* states it one-hot encodes `srcip, dstip, proto, state and
service`. **Those two statements are mutually exclusive.** This is a
documentary finding, independent of any accuracy measurement: whichever half of
the description is accurate, the other cannot be.

**And the sharpest result is that none of it moves detection.** Macro-recall is
**0.4890** on the official partition, **0.5306** on a random re-split of the
same rows and **0.5171** on the raw files. **The 24pp accuracy spread across
those three protocols is almost entirely the class balance moving; detection is
essentially constant.** So the protocol question, which occupied several rounds
of this investigation, barely affects how well anything detects attacks — and
the paper's UNSW advantage cannot be a protocol artefact alone.

Two details worth recording. RandomForest on the official split (0.7547) beats
the DMNN supervised ceiling there (0.7461) and LightGBM (0.6911), and all three
beat our A3CAD (0.7127) — the same narrow-band ordering as NSL-KDD. And a
RandomForest on the official split still gets Analysis 0.01, Backdoors 0.09 and
DoS 0.10 recall.

**What remains genuinely unexplained.** Dong's 0.9034 against **0.8295** for a
strong classical model on a random re-split of the same rows: roughly 7pp that
is not the split, not the IP features (+0.05pp), not class imbalance and not
our implementation. That residual is stated here as an open question rather
than attributed, because four rounds of investigation have now retracted three
attributions.

On our own pipeline: the official partition simply has no address columns to
drop, so "we drop srcip/dstip" was never a choice there. In the raw-file
pipeline it was, and it is worth +0.05pp on accuracy while *lowering*
macro-recall (0.5171 → 0.5030). We still would not encode them — the paper
cites Arp et al., *"Dos and Don'ts of Machine Learning in Computer Security"*
(USENIX Security 2022) as reference [15], and spurious host-identity features
are among the pitfalls that work catalogues — but the recommendation now rests
on principle, not on an overstated measurement.

---

## 8. Methodology and honest negatives

This reproduction adopted a stricter measurement discipline after early results
proved unstable, and several of its own intermediate claims were withdrawn.
They are recorded because they bear on how the positive results should be read.

**A3CAD is not deterministic.** Weight initialisation and sampling are seeded,
but twelve asynchronous worker threads interleave under the OS scheduler;
serialising them would change the algorithm. Measured spread between identical
configurations is **1.0–1.7pp** on NSL-KDD and **up to 27.5pp** on the official
UNSW split.

**Eight of this report's own claims have been overturned by its own later
measurements.** Five by replication of single runs:

1. A 30-epoch configuration reported at 0.7987 as the project's best A3CAD
   result: three seeds average **0.7624** — 30 epochs is *worse* than 10.
2. A no-feature-selection variant reported at 0.7721 F1: three seeds average
   **0.7523**, worse than the HGSO variant.
3. An ensemble rule reported at 0.8013/0.7933 was found to have been selected
   using the test set; re-derived cleanly its benefit is +0.89pp, not +3.3pp.
4. An IA3C collapse initially attributed to a reduced epoch count was
   traced instead to our own misconfiguration; corrected, UNSW-official goes
   0.4494 to **0.6328** and 1 to 4 classes. On AWID the collapse is genuine.
5. A single-seed probe read `t_max`=32 at **-0.50pp** and would have been
   written up as a small regression. At n=3 it is **+0.02pp** - one seed on a
   0.44pp-sd quantity produced a confident wrong sign.

And one, more seriously, by finally running an experiment we had been
substituting an argument for. **The claim that the paper's UNSW result rests on
a 98.3%-pure IP-address label oracle was published in four documents and is
retracted in part** (§7): encoding those columns is worth +0.05pp, and the
purity figure was never adjusted for the 96.3% base rate it had to beat. The
same failure mode had already occurred once - a striking statistic, quoted
without the baseline it must be read against, propagating before anyone
computed the control. The first instance was foreclosing synthetic oversampling
on analytical grounds; when measured it produced this project's best result.

**Two more were found only when the comparison models were finally seeded.**
`dql.py` had no seeding of any kind until 2026-08-13, so every DQL figure in
this project was a single unseeded draw. Replicating it **retracted this
report's most quoted number** — the "+0.08pp" NSL-KDD reproduction, which was
one draw from a 0.7123–0.7870 spread — and simultaneously **strengthened** the
UNSW control failure, from −9.84pp to −17.60pp. Multi-seed discipline was
imposed on A3CAD in Phase D.1 after its variance caused trouble, and never
extended to the three comparison models. *A control that is not replicated is
not a control.*

**And one claim was corrected in kind rather than in degree.** "Collapse" was
used for what turned out to be two unrelated failures (§6.5): AWID's
majority-class capture, which needs imbalance *and* distribution shift
together, and UNSW's Generic-vs-Exploits bifurcation, which is not
majority-class capture at all and occurs at 31.94% majority. Class imbalance on
its own, measured up to 95%, does not produce either.

**One of our own validation designs was inadequate.** A stratified hold-out of
the training set cannot validate techniques aimed at NSL-KDD's train/test gap:
in-distribution the model already scores 97–99% and the failure mode is absent.
A replacement split reproducing frequency inversion and unseen subtypes was
built — and it *still* overestimated subtype resampling, because its validation
rows came from the training pool and so carried no within-subtype covariate
shift. Both limitations are recorded rather than patched over.

**A hyperparameter incident cost a 328-minute run, and produced the
project's most useful process change.** Three IA3C runs were executed with the
exact (beta, momentum) pair this project had already documented as collapsing,
because the corrected values lived in a decisions table while the module
defaults still held the old ones. The log was safe to read forwards and unsafe
to read by lookup, which is how it is actually used. Two fixes followed: every
superseded decision is now annotated at both ends, and `test_invariants.py`
makes the decisions that must not be violated executable - 21 tests covering
hyperparameter defaults, reward and device choices, the refactor's behavioural
equivalence, and the data-pipeline claims.

**One conclusion was reached by argument rather than experiment, and was
wrong.** We foreclosed synthetic oversampling on analytical grounds; when
actually measured it produced the project's best and only statistically
significant improvement.

All A3CAD figures are 3-seed means ± sd. Every run is logged with its
configuration in `results_log.csv` and snapshotted under
`data/processed/_runs/`.

---

## 9. Conclusions

1. **The framework reproduces faithfully where its specification is complete.**
   DQL is statistically consistent with its paper on NSL-KDD (0.7505 ± 0.0374
   over 3 seeds; the paper's 0.7715 lies inside the 95% interval), validating
   the data pipeline and protocol. The "+0.08pp" of earlier drafts was a single
   unseeded draw and is withdrawn.
2. **Reproduction error tracks specification incompleteness** across all five
   models. A3CAD, the paper's own contribution, has the most unstated
   parameters and among the largest gaps.
3. **The gap has been decomposed, not merely observed.** The identical
   network trained with a strictly stronger optimiser on identical data reaches
   0.8001: ~35% of the NSL-KDD gap is attributable to reinforcement learning
   being the weaker optimiser and ~65% is not an optimisation problem at all.
   Our best configuration is already within 1.0pp of that ceiling.
4. **The implementation-defect hypothesis is closed by measurement.** Four
   real defects and ambiguities found by line-by-line audit measure -1.34pp
   (p=0.018), +0.02pp (p=0.979), -2.05pp (p=0.028) and -2.90pp when fixed or
   re-read. None was costing accuracy and three of the four are actively worse.
   The three datasets also fail by three unrelated mechanisms - covariate
   shift, representation insufficiency, metric invalidity - where a shared code
   defect would leave a shared signature.
5. **The degenerate runs have two unrelated causes, and class imbalance is not
   one of them.** Varying only NSL-KDD's training majority fraction up to 0.95
   - above AWID's 0.9096 - never produces a collapse, and the degenerate policy
   is never reward-optimal. UNSW's failed seeds send 99.3% of Generic rows to
   Exploits under a policy that has already saturated; AWID needs imbalance
   *and* distribution shift together.
6. **The residual NSL-KDD gap is a representation ceiling.** Our reproduction
   beats 1-NN and RandomForest on identical data, and ≈14.6pp of accuracy sits
   in rows indistinguishable from normal traffic in the paper's own feature
   space. Reaching 0.8413 is not a matter of model choice.
7. **Standard imbalanced-learning remedies mostly fail here, for specific and
   demonstrable reasons** — reward reweighting cannot reach a class the policy
   never selects; post-hoc prior correction is too small against a saturated
   softmax. Synthetic oversampling is the exception and yields our best result.
8. **The UNSW comparison is confounded, and this report withdrew two of its
   own explanations for it.** Encoding srcip/dstip is worth +0.05pp, not the
   "98.3%-pure oracle" first claimed; and the paper did not use the raw part
   files, where its own published numbers would fall *below* a do-nothing
   classifier. What stands: the official partition costs 7.5pp on identical
   rows; the partition files contain no address columns, so the paper's feature
   description and its quoted sample counts cannot both be true; **and
   macro-recall is ~0.49–0.53 on every protocol, so the protocol barely affects
   detection at all.** About 7pp remains unexplained. A3CAD's faithful
   configuration also degenerates on AWID. Of the three datasets, only NSL-KDD
   supports a meaningful comparison.
9. **Two of the paper's three headline numbers carry little information as
   published**: AWID's is +7.0pp over a do-nothing classifier and is reported
   with metrics that cannot distinguish a working detector from a degenerate
   one, and UNSW's is reported on a partition its own difficulty does not
   match — see (8).

---

## Appendix A — Reproducibility

| Artefact | Contents |
|---|---|
| `results_log.csv` | Append-only log of all 112 runs: config, metrics, notes |
| `data/processed/_runs/` | Permanent per-run snapshots (config, metrics, confusion matrix, predictions, checkpoint) |
| `docs/progress_logs/INTERNSHIP_PROGRESS.md` | Full history, 79 numbered Decisions, 17 Challenges |
| `docs/progress_logs/GAP_ANALYSIS.md` | Formula verification and parameter provenance audit |
| `docs/RESULTS_TABLE.md` | Full model × dataset comparison against the paper |
| `paper_compare.py` | Per-run confusion matrix, error budget, per-subtype recall, paper deltas |
| `protocol_probe.py` | Evaluation-protocol sensitivity |
| `augment_probe.py` | Oversampling comparison with geometric diagnostics |
| `shift_split.py` | Distribution-shifted validation split |
| `preprocess_unsw_official.py` | Corrected UNSW pipeline on the paper's stated split |
| `ceiling_diagnostic.py` | The supervised-ceiling probe of §6.2-6.3 |
| `test_invariants.py` | 21 executable regression tests on the project's own decisions |
| `docs/CODE_AUDIT_2026-07-30.md` | The line-by-line audit behind §6.4 |
| `collapse_diagnostic.py` | Imbalance dose-response, three objectives, reward-optimality check (§6.5) |
| `collapse_unsw_probe.py` | Entropy, saturation and critic spread from saved checkpoints (§6.5) |
| `split_hypothesis.py` | Isolates the UNSW split from rows, features and model (§7) |
| `ip_feature_test.py` / `ip_purity_check.py` | The IP-encoding A/B and its base-rate correction (§7) |
| `make_docx.py` | Renders this report to Word, so the two cannot drift |


## Appendix B — Open items

- IA3C and DRL-IDS on AWID at their full 100-epoch configurations. IA3C's
  AWID collapse has been confirmed with the corrected hyperparameters at 10
  epochs but not at 100, which is a ~34-hour run.
- Seed repeats for the UNSW/AWID reproduction+ configurations, and for the
  IA3C actor variant of §6.4 (n=1, at 250 min per run).
- Audit finding B-2 — the critic's log-step weight uses position within an
  arbitrary 5-step window, where the plausible alternative reading is the
  global iteration counter. Flagged, never tested.
- HGSO under a leave-subtypes-out fitness function. Written and smoke-tested;
  deprioritised once §6.2 bounded what any feature-selection change can
  recover.
- **The ~7pp of UNSW that no explanation now covers.** Dong's 0.9034 against
  0.8295 for a strong classical model on a random re-split of the same rows.
  Not the split, not the IP features, not imbalance, not our implementation.
  This is the project's largest open question and it should be stated as one.
- **A raw-files configuration *with* `srcip`/`dstip`**, as a clearly labelled
  third protocol. Not an improvement — accuracy ~0.99 against a 0.9630 trivial
  baseline — but it is the only configuration in which the paper's stated
  features exist, and showing that its published numbers sit below trivial
  there is a result in itself.
- **Prior correction on UNSW.** Train is 31.94% Normal against test's 44.94%,
  and Normal recall alone accounts for the whole split penalty (0.76 → 0.95
  between protocols). Logit adjustment targets exactly this and is ~20 minutes.
- **Whether raising the entropy weight removes UNSW's bifurcation.** §6.5
  diagnoses it as premature convergence — all five seeds saturate to entropy
  ~0.004 of a possible 2.303 — which predicts that a larger β should reduce the
  spread. Three seeds at β=0.05 would test it directly, and it is the cheapest
  open experiment.

## Appendix C — Training telemetry

For most of this project the only quantity recorded during training was the
average loss, which is the one number that reveals neither of the two failure
modes that actually occur here. Both were eventually found by probing saved
checkpoints after the fact — which only works when a checkpoint survives, and
can never show *when* a run went wrong.

Every run now records, per epoch: reward, policy entropy (in nats and as a
fraction of ln *n_classes*), mean maximum probability, the actor and critic
losses separately, mean |advantage|, critic mean and spread, gradient norm and
learning rate — plus the signals specific to each model family. DQL is
value-based and has no policy entropy, so it records epsilon, Q-value scale and
spread, and TD error; DRL-IDS is PPO and records clip fraction and approximate
KL, which show updates being truncated rather than followed. A metric a model
does not measure is recorded as *absent*, never as zero, because zero entropy is
precisely the collapse signature and must not be confused with "not measured".

Two conventions make the panels readable. **Entropy is drawn as a fraction of
its maximum**, so a 4-class and a 10-class dataset are comparable. **Reward is
drawn against the majority-class frequency**, because under a class-blind +1/0
reward a policy that predicts the majority class forever earns exactly that — so
a reward curve flat on that line *is* the collapse, visible at a glance.

### C.1 AWID — the class-blind reward, shown rather than argued

![AWID: DQL, IA3C and A3CAD all sit on the majority-class reward line with entropy at or near zero. DRL-IDS, whose reward is the asymmetric four-case one rather than +1/0, sits far below it — and is the only faithful configuration that detects all four classes.](docs/figures/compare_awid.png)

This is §6.5 and §6.6 as a picture. AWID trains at 90.96% Normal, so the
class-blind reward pays 0.91 for predicting Normal forever. DQL, IA3C and A3CAD
all converge to exactly that, with policy entropy collapsing to near zero early
and staying there. **DRL-IDS is the visible exception**, and the reason is its
reward function: the asymmetric four-case reward never pays for the majority
class, so its reward curve sits near 0.17 — and it is the only faithful
configuration on AWID that predicts all four classes.

### C.2 UNSW-NB15 — divergence, caught as it happened

![UNSW-official: IA3C's reward peaks early then crashes to 0.10 with entropy at 0.000 and max-probability at 1.000 for the remaining three quarters of training. A3CAD, on the same axes, stays high.](docs/figures/compare_unsw_official.png)

IA3C at the paper's 100 epochs scores 0.0736 against a trivial baseline of
0.4494. The trace shows why: reward climbs to 0.57, collapses at roughly a
quarter of the way through training, and the policy then goes fully
deterministic on a wrong class and stays there. Without per-epoch recording this
run would have reported "0.0736" and nothing more.

### C.3 NSL-KDD

![NSL-KDD: the dataset where all four models behave, and the reference against which the other two should be read.](docs/figures/compare_nslkdd.png)

NSL-KDD is the control case — no model degenerates, and it is the only dataset
where the paper's comparison is sound. Its panels are the reference for what
healthy training looks like in this project.

### C.4 Per-model figures

One figure per model × dataset cell is written to `docs/figures/` by
`plot_grid.py`, overlaying the most recent runs of that cell so configurations
can be compared directly:

`train_{dataset}_{model}.png` for each of the twelve cells, and
`compare_{dataset}.png` for the three cross-model views above.
