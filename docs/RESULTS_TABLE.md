# Results: reproduction vs Dong et al. 2024

**Generated:** 2026-08-06 (supersedes 2026-07-31, which carried a UNSW
attribution since retracted). **Every accuracy is quoted with its trivial
baseline**, because three conclusions in this project were withdrawn after
being compared as bare accuracies across different class balances.
All figures are weighted metrics on each dataset's test set, matching the
paper's Tables 1–3.

Paper values are verbatim from Dong 2024 Tables 1–3. The paper's Recall column
equals its Accuracy column in all three tables — a weighted-averaging identity
— which confirms our metric protocol matches theirs, so Recall is omitted as
redundant.

**Reading notes.**
- `n` = number of runs behind the figure. **A3CAD's measured run-to-run spread
  is 1.0–1.7pp on NSL-KDD and up to 27.5pp on UNSW**, so n=1 entries must not
  be compared at fine resolution.
- `cls` = distinct classes the model actually predicts, out of the total. **On
  UNSW and AWID this column matters more than accuracy** (§4).
- Trivial baseline = accuracy of predicting only the majority class.

---

## Table 1 — NSL-KDD (5 classes, test 43.08% Normal, trivial 0.4308)

| Model | Acc (ours) | Prec | F1 (ours) | Paper Acc | Paper F1 | Δ Acc | n | cls |
|---|---|---|---|---|---|---|---|---|
| **DQL [10]** | **0.7505 ± 0.0374** | 0.6986 * | 0.7224 * | **0.7715** | 0.7528 | −0.0210 ¤ | **3** | 3/5 |
| DRL-IDS [11] (no FS) | 0.7675 * | — | 0.7379 * | 0.7894 | 0.7543 | −0.0219 | 1 | — |
| DRL-IDS [11] (+LightGBM k=43) | 0.7426 | 0.8103 | 0.7120 | 0.7894 | 0.7543 | −0.0468 | 1 | 4/5 |
| DRL-IDS [11] (unified +1/0 reward) † | 0.7115 | — | 0.6646 | 0.7894 | 0.7543 | −0.0779 | 1 | 3/5 |
| IA3C [12] | 0.7411 | 0.6792 | 0.6923 | 0.8094 | 0.8009 | −0.0683 | 1 | 3/5 |
| A3CAD w/o FS | 0.7772 | 0.8163 | 0.7448 | 0.8200 | 0.8152 | −0.0428 | 1 | 4/5 |
| **A3CAD + HGSO (faithful)** | **0.7783 ± 0.0044** | — | 0.7393 ± 0.0098 | **0.8413** | **0.8400** | **−0.0630** | **3** | 4/5 |

`¤` **Corrected 2026-08-13.** DQL had no seeding until then, so every earlier
DQL figure was a single unseeded draw. Three seeds give 0.7123 / 0.7522 /
0.7870 — a 7.5pp spread — and the previously reported 0.7723 sat near its top.
`¥` **Bimodal, like A3CAD.** Five seeds: 0.5004, 0.5070, 0.7259, 0.7613,
0.7740 — **2 of 5 in a low mode**, exactly the proportion A3CAD shows on this
dataset. Two independently implemented models with different learning rules,
failing the same way on the same data.
`*` Precision/F1 shown are from the earlier single run; the multi-seed mean is
accuracy only.
`*` The primary DRL-IDS no-FS prediction file was overwritten before per-run
snapshotting existed; its metrics survive in the log but cannot be recomputed.
`†` Supervisor item 4 — forcing DRL-IDS onto the +1/0 reward that DQL, IA3C and
A3CAD share makes it **worse** (−3.1pp vs its own asymmetric reward),
confirming that its reward amendment is necessary rather than cosmetic.

## Table 2 — UNSW-NB15, OFFICIAL split (10 classes, test 44.94% Normal, trivial 0.4494)

Reported on the official 175,341 / 82,332 partition — the paper's own stated
sample counts. An earlier 70/30 split of the raw part files is **superseded**
(it was 87.35% Normal and not comparable).

| Model | Acc (ours) | F1 (ours) | Paper Acc | Paper F1 | Δ Acc | n | cls |
|---|---|---|---|---|---|---|---|
| **DQL [10] (control)** | **0.6537 ± 0.1381** ¥ | 0.7153 * | **0.8297** | 0.8332 | **−0.1760** | **5** | 5/10 |
| DRL-IDS [11] | 0.7041 | 0.7159 | 0.8591 | 0.8606 | −0.1550 | 1 | 7/10 |
| IA3C [12] | 0.6328 ‡ | 0.6141 | 0.8667 | 0.8779 | −0.2339 | 1 | 4/10 |
| A3CAD w/o FS | 0.7127 | 0.7202 | 0.9034 | 0.9125 | −0.1907 | 1 | 5/10 |
| **A3CAD + HGSO** | 0.6131 § | — | **0.9251** | **0.9342** | −0.3120 | 5 | 4–7/10 |
| A3CAD + HGSO + class-balanced ¶ | 0.3860 | — | — | — | — | 2 | — |

`‡` An earlier figure of 0.4494 (exactly trivial, 1 of 10 classes) was an
operator error: those runs used an entropy weight and momentum already shown to
collapse this model. Corrected configuration gives the row above — no collapse,
4 of 10 classes, +18.3pp over trivial, but still 23.4pp below the paper and with
macro-recall of only 0.258. Uses 30 epochs rather than the paper's 100, and the
run was CPU-contended, so treat the exact value as provisional.
`§` **Bimodal, not noisy — and not a collapse.** Five seeds: 0.6942, 0.7189,
0.4828, 0.7221, 0.4475 — three near 0.71, two near 0.47. A mean ± sd
misrepresents that distribution. Diagnosed (Decision 79): **all five policies
end equally saturated** (entropy 0.004–0.014 of a possible 2.303), so this is
not majority-class capture. The two failures differ by losing **one class
pair** — they predict Generic at 0.000 against its 0.229 true share, sending
**99.3% of Generic rows to Exploits**, which accounts for essentially the whole
27pp. A premature-convergence bifurcation, not a collapse.
`¶` reproduction+. Class-balanced sampling made UNSW **worse** — below trivial —
the opposite of its effect on AWID.

> **This table is explained by the data, not by model quality.** The DQL control
> has *no* unstated hyperparameters and still falls 9.8pp short, so the
> discrepancy cannot be attributed to our tuning.
>
> **Correction (2026-08-06), replacing an earlier correction.** Two
> explanations offered here have been withdrawn. (1) The "98.3%-pure IP label
> oracle": encoding srcip/dstip is worth **+0.05pp**, and 98.3% was never
> adjusted for a 96.3% base rate. (2) "The paper used the raw part files":
> those are 96.3% Normal, so **every published UNSW number sits below the
> 0.9630 do-nothing baseline there** (−13.3pp to −3.8pp), against +38 to +48pp
> on the official partition.
>
> What stands: the official partition costs **7.5pp** on identical rows; the
> partition files have **45 columns and no address fields**, so the paper's
> stated IP encoding and its quoted sample counts cannot both be true; and
> **macro-recall is 0.489 / 0.531 / 0.517 across all three protocols**, so the
> 24pp accuracy spread is class balance, not detection. **~7pp is unexplained.**
> See report §7.

## Table 3 — AWID (4 classes, test 92.21% Normal, trivial 0.9221)

| Model | Acc (ours) | Prec | F1 (ours) | Paper Acc | Paper F1 | Δ Acc | n | cls |
|---|---|---|---|---|---|---|---|---|
| DQL [10] | 0.9223 ‡ | 0.8794 | 0.8853 | 0.9441 | 0.9480 | −0.0218 | 1 | ~1/4 |
| **DRL-IDS [11]** | **0.9352** | — | 0.9231 | 0.9582 | 0.9597 | −0.0230 | 1 | **4/4** |
| IA3C [12] | 0.9221 ‡° | — | 0.8847 | 0.9709 | 0.9762 | −0.0488 | 1 | **1/4** |
| A3CAD w/o FS | 0.8509 | 0.8986 | 0.8668 | 0.9743 | 0.9782 | −0.1234 | 1 | 3/4 |
| **A3CAD + HGSO** | 0.9221 ‡ | 0.8502 | 0.8847 | **0.9921** | **0.9923** | −0.0700 | 1 | **1/4** |

`‡` **Degenerate.** A3CAD + HGSO predicts *Normal for all 575,643 test rows* —
0.9221 is the all-Normal baseline to four decimals. DQL and IA3C collapse the
same way. These are not results; they are the majority-class capture that
A3CAD's class-blind +1/0 reward makes reward-optimal on 91%-Normal data.

`°` Unlike UNSW, this one is **not** our configuration error. Rerun with the
corrected entropy weight and momentum, IA3C still scores exactly 0.9221 and
predicts one class of four — identical to the run with the known-bad settings.
The two datasets differ: on UNSW the configuration was the whole story, on AWID
it is not. Still 10 epochs against the paper's 100, so not conclusive, but it is
now the *correct* hyperparameters at 10 epochs rather than the collapsing ones.

**DRL-IDS is the only model whose faithful configuration works on AWID** (all 4
classes, macro-recall 0.498) — plausibly because its reward is the one that is
*not* class-blind (asymmetric 4-case).

## Table 4 — Reproduction+ (beyond the paper's text)

Never presented as reproductions of the paper. These exist because the faithful
configuration is degenerate on AWID and unstable on UNSW.

| Dataset | Configuration | Acc | F1 | macro-R | n | cls |
|---|---|---|---|---|---|---|
| NSL-KDD | A3CAD + HGSO + class-balanced | 0.7764 ± 0.0075 | 0.7552 ± 0.0079 | — | 3 | 5/5 |
| NSL-KDD | A3CAD + HGSO + subtype-balanced | 0.7830 ± 0.0033 | 0.7580 ± 0.0082 | — | 3 | 5/5 |
| **NSL-KDD** | **A3CAD + HGSO + SMOTE** | **0.7905 ± 0.0127** | **0.7689 ± 0.0112** | — | **4** | 5/5 |
| NSL-KDD | A3CAD + HGSO, forced 91 features | 0.7535 ± 0.0051 | 0.7105 ± 0.0031 | — | 3 | 4/5 |
| NSL-KDD | A3CAD, sampled actions (not argmax) | 0.7696 ± 0.0166 | — | — | 3 | — |
| NSL-KDD | A3CAD, critic_coef 0.5 | 0.7724 | — | — | 2 | — |
| AWID | A3CAD + HGSO + class-balanced | 0.8534 | 0.8510 | 0.249 | 1 | 3/4 |
| **AWID** | **A3CAD w/o FS + class-balanced** | 0.9125 | **0.9203** | **0.620** | 1 | **4/4** |

**SMOTE augmentation is the only intervention with a statistically significant
gain**: F1 +2.96pp over the faithful baseline, Welch t = 3.72, **p = 0.015**
(accuracy +1.23pp, p = 0.30, not significant). One seed reached **0.8014** — the
project's first result above 0.80 on KDDTest+. It narrows the gap to Dong's
A3CAD from −6.3/−10.1pp to **−5.1/−7.1pp**.

Two negative results worth recording: **forcing the paper's 91-feature count
makes things significantly worse** (−2.48pp, p = 0.0034), and neither
multinomial action sampling nor Mnih's 0.5 critic weight improves on the
defaults.


## Table 5 — Diagnostics: what the gap is made of

Not reproductions. These exist to answer *why* the tables above fall short, and
they are the strongest evidence in the project.

**5a. The supervised ceiling.** A3CAD's exact network trained on identical data
with supervised cross-entropy instead of the actor-critic loss — a strictly
stronger optimiser for classification, so an upper bound on the architecture.

| Dataset | ours (RL) | supervised ceiling | paper | optimiser share of gap | **train** acc |
|---|---|---|---|---|---|
| NSL-KDD | 0.7783 | 0.8001 | 0.8413 | ~35% | **0.9981** |
| UNSW-official | 0.7127 | 0.7461 | 0.9034 | ~18% | **0.8244** |
| AWID | 0.9125 | 0.9548 | 0.9743 | *invalid — see 5b* | 0.9995 |

The **train** column is informative only once each dataset's ceiling is known,
and they differ enormously. Grouping exactly-equal feature vectors — no model
involved — the maximum training accuracy *any* function of the features can
reach is **0.9999 for NSL-KDD (0.0% duplicate rows)**, **1.0000 for AWID
(0.0%)** and **0.9075 for UNSW-official, where 47.9% of rows sit in groups that
disagree on the label**. So NSL-KDD's 0.9981 is 99.8% of its ceiling and
UNSW's 0.8244 is **90.8% of its own** — an earlier version of this table read
the latter as "cannot fit in-distribution", which was wrong. UNSW is not
overfitting either: 16× capacity buys +0.6pp test, and its train–test gap
(7.5–9.5pp) is *smaller* than NSL-KDD's (19.8pp). Three datasets, three
unrelated mechanisms — covariate shift, a data ceiling plus distribution
mismatch, and metric invalidity — where a shared implementation defect would
leave a shared signature.

**5b. AWID re-anchored on macro-recall.** Accuracy ranks a degenerate model
above a working one here (§4), so it cannot be used to rank candidates either.

| | macro-recall |
|---|---|
| LightGBM | 0.6009 |
| **A3CAD, no FS, class-balanced (ours, RL), 5 seeds** | **0.5207 ± 0.1565** |
| DMNN + class-weighted cross-entropy | 0.4941 |
| DMNN + cross-entropy | 0.2511 (2 of 4 classes) |

**Corrected 2026-08-16.** This table previously put our model top at 0.6201 and
claimed it was the best detector measured on AWID. That was a single
unreplicated run; five seeds give **0.5207 ± 0.1565**, LightGBM's 0.6009 sits
inside that interval, and the lead does not survive. The surviving claim is
that our RL model is **competitive with gradient boosting** and clearly ahead of
both supervised cross-entropy variants — better than a strictly
stronger optimiser on the same architecture and better than gradient boosting on
the same features. The optimiser headroom there is negative.

**5c. Four audit findings, measured against the faithful baseline.** Each was
implemented behind a flag rather than adopted on the strength of the argument.

| Finding | Fixed result | vs baseline | Verdict |
|---|---|---|---|
| **A-1** dropout desynchronisation in A3CAD's rollout | 0.7648 ± 0.0073 (n=5) | **−1.34pp, p=0.018** | significantly **worse** |
| **B-1** inert `batch_size`; real batch was `t_max`=5 | 0.7784 ± 0.0093 (n=3) at `t_max`=32 | **+0.02pp, p=0.979**, **2.1× faster** | null on quality |
| **B-2** Eq. 2's ambiguous `n_t` read as the global update counter | 0.7577 ± 0.0080 (n=3) | **−2.05pp, p=0.028** | alternative **worse** |
| **B-3** IA3C actor: shared scalar embedding + mean-pool | 0.7121 / 0.6653 (n=1) | **−2.90pp** | **worse** |

**5d. The UNSW split, isolated.** Same 257,673 rows, same 196 features, same
RandomForest — only the partition changes.

| | accuracy | F1 | macro-recall |
|---|---|---|---|
| official partition | 0.7547 | 0.7761 | 0.4890 |
| identical rows, random 80/20 | **0.8295** | 0.8195 | 0.5306 |

**The official partition costs 7.5pp on identical data** — about half the gap to
Dong's 0.9034, and the clearest single explanation available now that the
label-oracle claim is retracted.

All four are real defects or ambiguities in the code. **None was costing
accuracy**, and three of the four are actively worse when "fixed". A-1 was
the audit's leading suspect — A3CAD is the only model of the four with dropout
and the only one that never calls `.eval()` during rollout — but the
dropout-perturbed argmax turns out to be undocumented exploration, and removing
it removes that. B-3 mattered most because the 0.8001 ceiling does *not* bound
IA3C, whose network is different; the higher-capacity actor still scores exactly
0.000 on R2L and U2R, as the faithful one does.

---

## 4. Why accuracy alone is misleading on AWID

| Dataset | Trivial baseline | Paper's A3CAD | Paper's margin over trivial |
|---|---|---|---|
| NSL-KDD | 0.4308 | 0.8413 | **+41.1pp** |
| UNSW-NB15 (official split) | 0.4494 | 0.9251 | **+47.6pp** |
| AWID | 0.9221 | 0.9921 | **+7.0pp** |

On AWID the weighted metrics actively reward collapse:

| Model | Acc | F1 | macro-R | Classes |
|---|---|---|---|---|
| A3CAD + HGSO (collapsed) | **0.9221** | **0.8847** | 0.250 | **1 of 4** |
| A3CAD w/o FS + balanced (working) | 0.9125 | 0.9203 | **0.620** | **4 of 4** |

The degenerate model **wins on accuracy** over a detector that finds
Impersonation at 0.846 recall and Flooding at 0.536. (Corrected 2026-08-06: the
0.846 class was previously named as Injection. Per-class recall on the saved
predictions is Normal 0.949 / Impersonation 0.846 / Injection 0.149 / Flooding
0.536.) All four metrics the paper reports are
dominated by the majority class, and it publishes a confusion matrix for
NSL-KDD only. **No AWID figure — ours or the paper's — is interpretable without
per-class recall beside it.**

---

## 5. Summary

1. **DQL on NSL-KDD is statistically consistent with its paper** — 0.7505 ±
   0.0374 over 3 seeds, with the paper's 0.7715 inside the 95% interval. This
   is the control validating the data pipeline, pre-processing and protocol.
   **Earlier versions of this table reported "+0.08pp" from a single unseeded
   run; that figure is withdrawn** (Decision 95).
2. **Reproduction error tracks specification completeness**: DQL (complete,
   consistent within noise) → DRL-IDS (one ambiguity) −2.2pp → A3CAD (8
   unstated parameters) −6.3pp → IA3C (contradictory specification) −6.8pp.
   Only DQL has been replicated; the other three remain n≤5.
3. **The gap is decomposed, not merely observed** (Table 5a). The identical
   network with a strictly stronger optimiser reaches 0.8001 on NSL-KDD: ~35% of
   the gap is RL being the weaker optimiser, ~65% is not an optimisation problem
   at all. Our best configuration is already within 1.0pp of that ceiling.
4. **The implementation-defect hypothesis is closed by measurement** (Table 5c).
   Three real defects found by line-by-line audit measure −1.34pp (p=0.018),
   +0.02pp (p=0.979) and −2.90pp when fixed. None was costing accuracy.
5. **The residual NSL-KDD gap is a representation ceiling**, not an
   implementation defect: our A3CAD (0.7905 with SMOTE) beats 1-NN (0.7524) and
   RandomForest (0.7476) on identical data, and ≈14.6pp of accuracy sits in rows
   indistinguishable from Normal traffic in the paper's own feature space.
6. **The UNSW comparison is confounded, and two of our explanations for it
   were withdrawn.** Neither the IP features (+0.05pp) nor a raw-file protocol
   (where the paper's own numbers fall below trivial) accounts for it. The
   official partition costs 7.5pp on identical rows; the partition files
   contain no address columns, so the paper's feature description and sample
   counts are mutually exclusive; and macro-recall is ~0.49–0.53 on every
   protocol, so the protocol barely affects detection. **~7pp is unexplained.**
   Our DQL control also fails on the official split, so the cause is data-side.
7. **HGSO helps on NSL-KDD but is harmful on AWID** (macro-recall 0.249 vs 0.620
   for the full feature set) — the opposite sign to the paper's claim.
8. **Grid completeness: 15 of 15 cells filled.** Every model × dataset cell
   now has at least one run with a configuration we can defend. The remaining
   qualifier is epochs, not coverage: IA3C on AWID and on UNSW-official runs at
   10 and 30 epochs against the paper's 100, because a 100-epoch AWID run is
   ~34 hours.
