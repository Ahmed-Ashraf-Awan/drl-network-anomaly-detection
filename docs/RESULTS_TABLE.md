# Results: reproduction vs Dong et al. 2024

**Generated:** 2026-07-30 (supersedes the 2026-07-28 version, which used a
non-comparable UNSW split and predated the AWID baselines).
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
| **DQL [10]** | **0.7723** | 0.6986 | 0.7224 | **0.7715** | 0.7528 | **+0.0008** | 1 | 3/5 |
| DRL-IDS [11] (no FS) | 0.7675 * | — | 0.7379 * | 0.7894 | 0.7543 | −0.0219 | 1 | — |
| DRL-IDS [11] (+LightGBM k=43) | 0.7426 | 0.8103 | 0.7120 | 0.7894 | 0.7543 | −0.0468 | 1 | 4/5 |
| DRL-IDS [11] (unified +1/0 reward) † | 0.7115 | — | 0.6646 | 0.7894 | 0.7543 | −0.0779 | 1 | 3/5 |
| IA3C [12] | 0.7411 | 0.6792 | 0.6923 | 0.8094 | 0.8009 | −0.0683 | 1 | 3/5 |
| A3CAD w/o FS | 0.7772 | 0.8163 | 0.7448 | 0.8200 | 0.8152 | −0.0428 | 1 | 4/5 |
| **A3CAD + HGSO (faithful)** | **0.7783 ± 0.0044** | — | 0.7393 ± 0.0098 | **0.8413** | **0.8400** | **−0.0630** | **3** | 4/5 |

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
| **DQL [10] (control)** | **0.7313** | 0.7153 | **0.8297** | 0.8332 | **−0.0984** | 1 | 5/10 |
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
`§` **Bimodal, not noisy.** Five seeds: 0.6942, 0.7189, 0.4828, 0.7221, 0.4475
— three near 0.71, two near 0.47 (barely above trivial). Training either learns
or partially collapses; a mean ± sd misrepresents the distribution.
`¶` reproduction+. Class-balanced sampling made UNSW **worse** — below trivial —
the opposite of its effect on AWID.

> **This table is explained by the data, not by model quality.** The DQL control
> has *no* unstated hyperparameters and still falls 9.8pp short, so the
> discrepancy cannot be attributed to our tuning. The paper one-hot encodes
> **srcip and dstip**; UNSW-NB15 is a 40-host testbed in which the
> (srcip, dstip) pair alone predicts the attack class with **98.3% purity**, and
> its busiest source hosts are 100% pure Normal. Our pipeline drops those
> columns. See report §7.

## Table 3 — AWID (4 classes, test 92.21% Normal, trivial 0.9221)

| Model | Acc (ours) | Prec | F1 (ours) | Paper Acc | Paper F1 | Δ Acc | n | cls |
|---|---|---|---|---|---|---|---|---|
| DQL [10] | 0.9223 ‡ | 0.8794 | 0.8853 | 0.9441 | 0.9480 | −0.0218 | 1 | ~1/4 |
| **DRL-IDS [11]** | **0.9352** | — | 0.9231 | 0.9582 | 0.9597 | −0.0230 | 1 | **4/4** |
| IA3C [12] | 0.9221 ‡ | — | 0.8847 | 0.9709 | 0.9762 | −0.0488 | 1 | **1/4** |
| A3CAD w/o FS | 0.8509 | 0.8986 | 0.8668 | 0.9743 | 0.9782 | −0.1234 | 1 | 3/4 |
| **A3CAD + HGSO** | 0.9221 ‡ | 0.8502 | 0.8847 | **0.9921** | **0.9923** | −0.0700 | 1 | **1/4** |

`‡` **Degenerate.** A3CAD + HGSO predicts *Normal for all 575,643 test rows* —
0.9221 is the all-Normal baseline to four decimals. DQL and IA3C collapse the
same way. These are not results; they are the majority-class capture that
A3CAD's class-blind +1/0 reward makes reward-optimal on 91%-Normal data.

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

The degenerate model **wins on accuracy** over a detector that finds Injection
at 0.846 recall and Flooding at 0.536. All four metrics the paper reports are
dominated by the majority class, and it publishes a confusion matrix for
NSL-KDD only. **No AWID figure — ours or the paper's — is interpretable without
per-class recall beside it.**

---

## 5. Summary

1. **DQL on NSL-KDD reproduces to +0.08pp** — the control validating the data
   pipeline, pre-processing and protocol on that dataset.
2. **Reproduction error tracks specification completeness**: DQL (complete)
   +0.08pp → DRL-IDS (one ambiguity) −2.2pp → A3CAD (8 unstated parameters)
   −6.3pp → IA3C (contradictory specification) −6.8pp.
3. **The residual NSL-KDD gap is a representation ceiling**, not an
   implementation defect: our A3CAD (0.7905 with SMOTE) beats 1-NN (0.7524) and
   RandomForest (0.7476) on identical data, and ≈14.6pp of accuracy sits in rows
   indistinguishable from Normal traffic in the paper's own feature space.
4. **The UNSW comparison is confounded by the paper's use of IP-address
   features**, which act as a 98.3%-pure label oracle on that 40-host testbed.
   Our DQL control fails there too, confirming a data-side cause.
5. **HGSO helps on NSL-KDD but is harmful on AWID** (macro-recall 0.249 vs 0.620
   for the full feature set) — the opposite sign to the paper's claim.
6. **Grid completeness: 14 of 15 cells filled.** Only DRL-IDS on AWID's paper
   row lacked a run at the last revision and now has one; the remaining gap is
   IA3C on AWID at its full 100-epoch configuration (the 10-epoch run
   collapsed and is epoch-confounded).
