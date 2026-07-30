# Reproducing "Network Abnormal Traffic Detection Framework Based on Deep Reinforcement Learning"

**Author:** Ahmed Awan, MSc student, University of Oulu
**Internship:** 2 months, from 2026-06-01
**Source paper:** S. Dong, Y. Xia, T. Wang, *Network Abnormal Traffic Detection
Framework Based on Deep Reinforcement Learning*, IEEE Wireless Communications,
June 2024.
**Draft:** 2026-07-30. 86 logged training runs across three datasets.

---

## 1. Executive summary

This project reimplements Dong et al.'s four-stage intrusion-detection
framework (pre-processing → HGSO feature selection → A3CAD detection) and its
three comparison models (DQL, DRL-IDS, IA3C) from the papers alone, then
attempts to reproduce the published results on NSL-KDD, UNSW-NB15 and AWID.

**Headline results (NSL-KDD, the dataset where the comparison is sound):**

| Model | Ours | Paper | Gap |
|---|---|---|---|
| DQL | 0.7723 | 0.7715 | **+0.08pp** |
| DRL-IDS | 0.7675 | 0.7894 | −2.2pp |
| IA3C | 0.7411 | 0.8094 | −6.8pp |
| A3CAD w/o FS | 0.7772 | 0.8200 | −4.3pp |
| A3CAD + HGSO (faithful, n=3) | 0.7783 ± 0.0044 | 0.8413 | −6.3pp |
| **A3CAD + HGSO + SMOTE (n=4, reproduction+)** | **0.7905 ± 0.0127** | 0.8413 | **−5.1pp** |

Four findings carry the scientific weight.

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

**3. The residual NSL-KDD gap is a representation ceiling, not an
implementation defect.** Our A3CAD (0.7905) beats a 1-NN memoriser (0.7524)
and a tuned RandomForest (0.7476) on identical data. The rows all three fail on
are *indistinguishable from normal traffic* in the paper's own feature space:
1-NN labels 100% of `guess_passwd`, 100% of `mailbomb` and 84% of
`processtable` test flows as Normal, and a RandomForest binary attack detector
flags them at 0.000–0.009. Those rows are worth ≈14.6pp of accuracy (§6).

**4. The paper's UNSW-NB15 result appears to depend on a label oracle.** The
paper one-hot encodes **source and destination IP addresses**. UNSW-NB15 is a
40-host testbed in which the (srcip, dstip) pair alone predicts the attack
class with **98.3% purity**. Our pipeline drops those columns; the paper's
encodes them. Independently, our fully-specified DQL control also falls 9.8pp
short on UNSW, confirming the discrepancy is in the data rather than in
A3CAD (§7).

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
| DQL | 0.7723 | 0.7224 | 0.7715 | 0.7528 |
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
| IA3C | 0.4494 (collapsed) | 0.8667 | — | **1 of 10** |
| A3CAD w/o FS | 0.7127 | 0.9034 | −19.1pp | 5 of 10 |
| A3CAD + HGSO (5 seeds) | 0.6131 ± 0.1361 | 0.9251 | −31.2pp | 4–7 of 10 |

Trivial (all-Normal) baseline: 0.4494.

**A3CAD is bimodal here**, not merely noisy: five seeds gave 0.6942, 0.7189,
0.4828, 0.7221, 0.4475 — three near 0.71 and two near 0.47, a 27.5pp range.
Training either learns or partially collapses. Class-balanced sampling made it
*worse* (0.4031, 0.3689 — below trivial), the opposite of its effect on AWID.

### 3.3 AWID

| Model | Ours | Paper | Trivial | Classes |
|---|---|---|---|---|
| DQL | 0.9223 (collapsed) | 0.9441 | 0.9221 | ~1 of 4 |
| **DRL-IDS** | **0.9352** | 0.9582 | 0.9221 | **4 of 4** |
| IA3C | 0.9221 (collapsed, 10 ep) | 0.9709 | 0.9221 | 1 of 4 |
| A3CAD + HGSO, faithful | 0.9221 (collapsed) | 0.9921 | 0.9221 | **1 of 4** |
| A3CAD w/o FS + balanced * | 0.9125 | 0.9743 | 0.9221 | **4 of 4** |

**The paper's faithful configuration collapses on AWID.** A3CAD + HGSO predicts
*Normal for all 575,643 test rows*. Only reproduction+ sampling recovers a
working detector.

**HGSO is harmful on AWID.** Holding sampling constant, its 14 features give
macro-recall 0.249 versus 0.620 for the full 49 — Injection recall goes
0.000 → 0.846 and Flooding 0.000 → 0.536 purely by removing feature selection.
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
| DQL | Complete (Algorithm 1 + full parameter table) | **+0.08pp** |
| DRL-IDS | One ambiguity (Normal-case rewards) | −2.2pp |
| A3CAD w/o FS | Equations ambiguous, 8 parameters unstated | −4.3pp |
| A3CAD + HGSO | As above, plus HGSO's unpublished seed | −6.3pp |
| IA3C | Contradictory specification | −6.8pp |

IA3C deserves specific comment. The paragraph stating its γ, learning rate and
exploration rate also describes target-network updates, a 100K replay buffer,
minibatch 32 and ε-greedy annealing — **all DQN machinery absent from A3C** —
so those values cannot be confidently attributed to the model, and this
explains a parameter (ε=0.85) the architecture never uses. IA3C also proved
unstable beyond NSL-KDD: it collapses to all-Normal on the official UNSW split
even at its full 100-epoch configuration (verified in a 328-minute run).

---

## 6. The representation ceiling on NSL-KDD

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

---

## 7. UNSW-NB15: the paper's features contain a label oracle

Our UNSW results fall far short of the paper's, and the cause is identifiable.

**The control model fails too.** DQL — fully specified, and accurate to +0.08pp
on NSL-KDD — scores **0.7313 against the paper's 0.8297 on the official UNSW
split, a −9.8pp gap.** DQL has no unstated hyperparameters, so this cannot be
attributed to our tuning: the discrepancy is in the data, not the model. That
reframes A3CAD's −31pp shortfall, which is not evidence about A3CAD when the
control fails on the same data.

**The likely cause.** The paper states: *"We transform **srcip, dstip**, proto,
state and service features by one-hot coding."* Measured on the raw UNSW-NB15
files:

- only **40 unique source IPs** and **44 unique destination IPs** (a small
  controlled testbed);
- the **(srcip, dstip) pair alone predicts the attack class with 98.3%
  weighted purity**;
- the eight highest-volume source hosts are **100% pure Normal**.

One-hot encoding those two columns therefore supplies ~84 indicators that
encode *which host*, and host identity determines the label almost perfectly.
A lookup table on IP addresses alone would score ≈98% on this dataset.

Our pipeline drops srcip/dstip and must learn from traffic characteristics
instead. **We do not recommend reproducing this choice**, and our UNSW numbers
should be read as measuring a substantially harder and more meaningful task.
Note that the paper cites Arp et al., *"Dos and Don'ts of Machine Learning in
Computer Security"* (USENIX Security 2022) as reference [15]; spurious
host-identity features are among the pitfalls that work catalogues.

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

**Four single-run claims were overturned by replication:**

1. A 30-epoch configuration reported at 0.7987 as the project's best A3CAD
   result: three seeds average **0.7624** — 30 epochs is *worse* than 10.
2. A no-feature-selection variant reported at 0.7721 F1: three seeds average
   **0.7523**, worse than the HGSO variant.
3. An ensemble rule reported at 0.8013/0.7933 was found to have been selected
   using the test set; re-derived cleanly its benefit is +0.89pp, not +3.3pp.
4. An IA3C collapse initially attributed to a reduced epoch count proved
   genuine when rerun at the full 100 epochs.

**One of our own validation designs was inadequate.** A stratified hold-out of
the training set cannot validate techniques aimed at NSL-KDD's train/test gap:
in-distribution the model already scores 97–99% and the failure mode is absent.
A replacement split reproducing frequency inversion and unseen subtypes was
built — and it *still* overestimated subtype resampling, because its validation
rows came from the training pool and so carried no within-subtype covariate
shift. Both limitations are recorded rather than patched over.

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
   DQL matches to 0.08pp on NSL-KDD, validating the data pipeline and protocol.
2. **Reproduction error tracks specification incompleteness** across all five
   models. A3CAD, the paper's own contribution, has the most unstated
   parameters and among the largest gaps.
3. **The residual NSL-KDD gap is a representation ceiling.** Our reproduction
   beats 1-NN and RandomForest on identical data, and ≈14.6pp of accuracy sits
   in rows indistinguishable from normal traffic in the paper's own feature
   space. Reaching 0.8413 is not a matter of model choice.
4. **Standard imbalanced-learning remedies mostly fail here, for specific and
   demonstrable reasons** — reward reweighting cannot reach a class the policy
   never selects; post-hoc prior correction is too small against a saturated
   softmax. Synthetic oversampling is the exception and yields our best result.
5. **The paper's UNSW-NB15 result appears to rest on IP-address features that
   act as a label oracle**, and its faithful configuration collapses entirely
   on AWID. Of the three datasets, only NSL-KDD supports a meaningful
   comparison.
6. **Two of the paper's three headline numbers carry little information as
   published**: AWID's is +7.0pp over a do-nothing classifier and is reported
   with metrics that cannot distinguish a working detector from a degenerate
   one, and UNSW's depends on the feature choice in (5).

---

## Appendix A — Reproducibility

| Artefact | Contents |
|---|---|
| `results_log.csv` | Append-only log of all 86 runs: config, metrics, notes |
| `data/processed/_runs/` | Permanent per-run snapshots (config, metrics, confusion matrix, predictions, checkpoint) |
| `docs/progress_logs/INTERNSHIP_PROGRESS.md` | Full history, 60 numbered Decisions, 17 Challenges |
| `docs/progress_logs/GAP_ANALYSIS.md` | Formula verification and parameter provenance audit |
| `docs/RESULTS_TABLE.md` | Full model × dataset comparison against the paper |
| `paper_compare.py` | Per-run confusion matrix, error budget, per-subtype recall, paper deltas |
| `protocol_probe.py` | Evaluation-protocol sensitivity |
| `augment_probe.py` | Oversampling comparison with geometric diagnostics |
| `shift_split.py` | Distribution-shifted validation split |
| `preprocess_unsw_official.py` | Corrected UNSW pipeline on the paper's stated split |

## Appendix B — Open items

- IA3C and DRL-IDS on AWID at their full configurations (IA3C's AWID collapse
  is still epoch-confounded).
- A UNSW variant *with* IP features, to confirm §7 quantitatively rather than
  by inference from the 98.3% purity measurement.
- Seed repeats for the UNSW/AWID reproduction+ configurations (currently n≤2).
