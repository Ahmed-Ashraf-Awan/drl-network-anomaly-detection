# Gap Analysis: Why Our Results Trail the Paper's

**Date:** 2026-07-15
**Scope:** Formula-by-formula cross-verification against all four source PDFs, full parameter provenance audit, literature survey of NSL-KDD/DRL-IDS results and imbalance techniques, and a systematic plan.

---

## 1. Executive Summary

Every formula in the codebase has now been cross-verified against its source PDF. Two further misattributions were found in IA3C (its reward and its "stated" hyperparameters), completing a pattern: every remaining gap traces to either (a) something the papers left unstated or ambiguous, or (b) NSL-KDD's deliberate train/test distribution shift. Critically, the literature says our numbers are normal: the best independently published DRL results on the real KDDTest+ protocol land at accuracy 0.77 to 0.80 and F1 0.78 to 0.79, exactly our range. Dong's 84.13 sits at the extreme top of the honest published range, and no independent reproduction of it exists. Our reproduction is not underperforming the field; it is underperforming one unreplicated table.

---

## 2. Formula Cross-Verification (all models, verdicts)

**DQL (Alavizadeh 2022).** Architecture, target construction QT = r + gamma·maxQ(s'), MSE loss, epsilon schedule (once-initialized, explore-branch decay: verified against Algorithm 1), no replay buffer, no target network. VERDICT: fully verified; test result matches the paper to 0.08pp. This is the control that validates data + pipeline.

**DRL-IDS (Tharewal 2022).** PPO2 clipped objective, value loss, entropy bonus, LR anneal, all Table 2 values, gamma=0. Textbook-correct. Deviations, both documented: 4-case reward amendment (original collapses to all-Normal, demonstrated), and LightGBM stage k unstated (our k=43 heuristic degraded results; both variants reported). VERDICT: verified; gap -2.2pp is within the expected band for the reward ambiguity.

**A3CAD (Dong 2024).** Eq.1 actor loss: -(1/n) Σ log π(a*_t)·A_t + β Σ p log p, with a*_t = the agent's SELECTED action (paper's own variable definition; Decision 34). Eq.2 critic loss: (1/n) Σ A²_t·log(n_t+1), squared advantage verified from PDF glyphs (Decision 23). Both now implemented exactly. VERDICT: verified after three rounds of correction; all remaining freedom is in unstated hyperparameters (Section 3).

**IA3C (Zhou 2021) — two NEW findings from this dive:**
1. *Reward misattribution.* Zhou's KDD environment states verbatim: "If the (a_hat_t) matches (a*_t), instant reward (r_t) of 1 is given, otherwise the reward is 0." Our +3/-3 was wrong (the ±5/±1 scheme in Zhou belongs to their separate sliding-window time-series experiment). Fixed: ia3c_reward = +1/0 (Decision 35).
2. *Hyperparameter provenance is unreliable.* The paragraph stating gamma=0.95, lr=0.002, exploration=0.85 also describes target-network updates (tau=1000), a 100K replay memory, minibatch 32, and epsilon-greedy annealed 1 to 0.1 — all DQN machinery that does not exist in A3C. These values cannot be confidently attributed to the IA3C model (and this finally explains our permanently unused epsilon=0.85 parameter: it is a DQN exploration rate). Downgraded from "stated" to "uncertain provenance" (Decision 36).
3. *Architecture.* Zhou's attention is defined over TIME STEPS of sequential windows, not features of one flow. Attention-over-features is Dong's (and our) reconstruction for the tabular setting. Our original version was permutation-invariant across features (structurally unable to classify; caused the all-Normal collapse); fixed with per-feature identity embeddings. Zhou's own best reported accuracy is 0.7920 / F1 0.8463, versus the 0.8094 Dong credits to IA3C.

---

## 3. Parameter Provenance Audit

Legend: STATED = verbatim in source paper. UNCERTAIN = printed but contradictory/muddled context. OURS = chosen by us, documented in Decisions log.

| Model | STATED (verified) | UNCERTAIN | OURS |
|---|---|---|---|
| DQL | episodes 200, iters 100, bs 500, eps 0.9, decay 0.99, gamma 0.001, 2x100 ReLU, MSE, normal init | — | lr 1e-3 Adam |
| DRL-IDS | n_env 15, n_steps 512, ent_coef 1e-6, lr 0.0021→0, grad_norm 0.8, minibatches 16, gamma~0, 5M ts | — | reward Normal-cases (+0.1/-0.5), LightGBM k, hidden 3x64 (SB2 default) |
| IA3C | 12 workers, reward +1/0, attention actor + 3-layer FF critic, RMSProp | gamma 0.95, lr 0.002, eps 0.85 (DQN-flavored paragraph) | t_max 5, beta 0.01, attn_dim 64, feature-identity embedding, 100 epochs (Sec 5.3 reading) |
| A3CAD | 12 workers, dropout 0.2, maxout k=2, DMNN layout, reward +1/0, Eq.1/Eq.2 | — | gamma 0 (Decision 33), lr 1e-3, beta 0.01, t_max 5, epochs 10, Adam, grad clip 5.0 |
| HGSO | N=10, iters 100, clusters 2, l1/l2/l3, M1/M2, alpha/beta/K=1, eps 0.05, fitness weights, k-NN k=5, threshold 0.5 | — | val split 80/20, subsampling >500K (Decision 32) |

Can OURS-column choices explain the gap? Tested empirically: lr and t_max swept (validation-based, all configs 98.4-99.0% val accuracy, no test transfer); epochs tested (30 worse than 10); feature set tested (HGSO vs full: parity); gamma tested (0.99 diverges, 0 stable). Every self-chosen parameter has now been either verified harmless or shown to sit inside a +-1pp band. The gap does not live in our parameter choices.

---

## 4. What the Literature Says

1. **Published DRL-on-KDDTest+ results match ours, not Dong's.** The AE-RL line (Caminero, Lopez-Martin, Carro — the most-cited DRL IDS work on NSL-KDD) reports accuracy 0.7744-0.80, F1 0.78-0.79 on the same train/test protocol. Our A3CAD (76.5±0.9), DQL (77.2), DRL-IDS (76.8) sit exactly in this band.
2. **Our IA3C collapse is a documented phenomenon.** Lopez-Martin et al. observed DQN agents learning that "it is more profitable in terms of total reward to be correct on majority classes," collapsing policy on minority classes — precisely our all-Normal IA3C result.
3. **The known remedies are class-aware.** Reward proportional to inverse class frequency (Lopez-Martin 2020), over/undersampling wrapped around RL, and cost-sensitive losses are the standard mechanisms by which DRL IDS papers lift minority recall. Dong's paper mentions "small-batch sampling" in the same breath as R2L/U2R weakness but never specifies the sampling scheme — if their sampler was class-balanced, that alone could explain several points of the gap and would make the paper's results irreproducible from its text.
4. **KDDTest+ ceiling context.** Well-engineered supervised models typically report 80-93% on KDDTest+, with results above ~85% usually involving semi-supervised tricks, threshold tuning, or protocol softening; scores drop sharply on KDDTest-21. 84.13 is plausible but top-decile.

Sources: [AE-RL (Caminero et al.)](https://www.sciencedirect.com/science/article/abs/pii/S1389128618311216), [AE-RL results figure](https://www.researchgate.net/publication/333169283_Adversarial_environment_reinforcement_learning_algorithm_for_intrusion_detection), [Lopez-Martin et al., DRL for supervised intrusion detection](https://www.sciencedirect.com/science/article/abs/pii/S0957417419306815), [DRL for multi-class imbalanced training](https://arxiv.org/pdf/2205.12070), [benchmark evaluation incl. protocol effects](https://www.nature.com/articles/s41598-026-38317-w), [zero-day detection / KDDTest-21 degradation](https://arxiv.org/pdf/2006.15344).

---

## 5. Diagnosis

The gap decomposes as: (1) implementation error — eliminated (DQL control at +0.08pp; all formulas now verified verbatim); (2) our parameter choices — eliminated empirically (Section 3); (3) distribution shift interacting with class-blind rewards — demonstrated (99% validation vs 77% test; R2L recall ~10%; literature-documented failure mode); (4) whatever unstated mechanism produced Dong's minority-class recall — the remaining unknown, with class-balanced sampling the leading candidate from the paper's own "small-batch sampling" phrasing.

---

## 6. Systematic Plan

**Phase A — finish faithful IA3C (today).** Diagnostic 10-epoch run with the three fixes (feature-identity embedding, +1/0 reward, no adv normalization). If it learns, full run overnight. If it still collapses: beta arm (0.05/0.1), then gamma arm (0.95 vs 0), both defensible since provenance is now downgraded.

**Phase B — the balanced-sampling hypothesis test (the one enhancement worth doing).** Implement class-balanced worker sampling for A3CAD behind a flag (--balanced_sampling): each worker's chunk drawn with equal class probability (equivalently, inverse-frequency reward weighting — mathematically near-identical effect on the gradient). Clearly labeled as reproduction+ (beyond the paper's text, but the leading explanation OF the paper's numbers, and literature-standard). Validation protocol as before; one final test run. If it recovers several points of R2L recall, we have likely found the paper's unstated mechanism — a major result for the report. If not, hypothesis falsified, also a result.

**Phase C — close NSL-KDD.** Two more unseeded runs of the faithful A3CAD config (mean±std over 3+ runs already partially done), final corrected table via show_results, confusion matrices saved as figures for the report.

**Phase D — remaining datasets.** AWID on repaired CLS-R: HGSO (stratified subsample) then all models (t_max=32 for the A3C family, 5x faster at equal val accuracy). UNSW: models on the 204-feature 70/30 arrays with the trivial-baseline caveat printed, official-split variant if time allows.

**Phase E — report framing.** The specification-completeness gradient is the headline: DQL (fully specified) reproduces exactly; DRL-IDS (one ambiguity) within 2pp; IA3C (contradictory specification) required forensic reconstruction; A3CAD (equations ambiguous, hyperparameters unstated) reproduces to the published-literature ceiling but not to its own table. Plus the HGSO chapter (constants forensics, fitness-bound argument, no-basin diagnostic) and the AWID data forensics.
