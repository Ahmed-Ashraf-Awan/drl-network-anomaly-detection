# Project Audit: DRL Abnormal Traffic Detection Reimplementation

**Date:** 2026-07-07
**Scope:** Full re-evaluation of preprocessing, HGSO, RL environment, all four models, evaluation methodology, and the paper itself. Every code file was re-read line by line; data arrays on disk were inspected; the paper PDF was re-extracted to verify equations.

---

## Executive Summary

The implementation is well engineered in structure (unified `fit(env)` API, single source of truth for data routing, documented decisions log, leakage-safe scaling). However, this audit found **two critical correctness bugs in A3CAD's loss functions**, **one fatal evaluation problem (the AWID test set contains zero attack samples)**, **a comparability problem that invalidates UNSW comparisons against the paper**, and **a silent label-mapping bug that would corrupt any AWID model run**. None of the completed NSL-KDD work is invalidated, but A3CAD must be fixed before any A3CAD training run, and AWID must not be run at all until its data is repaired.

| # | Severity | Finding | Affects |
|---|----------|---------|---------|
| C1 | Critical | AWID test set has 1,189 rows, 0 attack samples. Any model scores ~99.9% trivially | All AWID results |
| C2 | Critical | A3CAD critic loss uses detached advantage: critic receives zero gradient, never trains | a3cad.py |
| C3 | Critical | Paper Eq.2 is A² × log(n+1), not A × log(n+1). Code implements neither correctly | a3cad.py |
| C4 | Critical | A3CAD actor loss omits the advantage factor A_t that the paper states Eq.1 uses | a3cad.py |
| C5 | Critical | UNSW 70/30 raw split: trivial all-Normal classifier scores 87.35%, making paper comparison (88 to 93% range) nearly meaningless | All UNSW results |
| H1 | High | AWID -1 labels + LabelEncoder remap: predictions silently shifted to wrong classes; -1 also negative-indexes the last class in actor losses | dql, ia3c, a3cad on AWID |
| H2 | High | AWID training data has no Injection class; dataset extraction likely incomplete | AWID |
| H3 | High | Stale pre-rewrite result pickles (June 9 to 10) still on disk; show_results.py reports them as current | Results reporting |
| H4 | High | No random seeds set in any model file; all results are single unreproducible runs | All models |
| H5 | High | IA3C realistic runtime is days, not the estimated 20 to 45 minutes | ia3c.py |
| H6 | High | HGSO subsample is not stratified (comment claims it is); on AWID a 5,000-row sample contains ~35 attack rows | hgso.py |
| M1-M9 | Medium | Listed in Section 4 | Various |

---

## 1. Critical Findings

### C1. The AWID test set cannot measure anything

Inspection of `data/processed/awid/`:

```
train: 662,940 rows  {Normal: 658,442, Impersonation: 3,877, Flooding: 618, unmapped(-1): 3}
test :   1,189 rows  {Normal: 1,188, unmapped(-1): 1}
```

The test set contains not a single attack sample. A model that outputs "Normal" for every input scores 99.92% accuracy, which is above the paper's A3CAD target of 99.21%. Any AWID result produced on this test set is uninterpretable and would be embarrassing if presented. The progress log already noted "extraction of test archive may be partial"; this confirms it is not partial but effectively empty.

**Fix (do before any AWID run):**
1. Re-download or re-extract the AWID-CLS test archive fully. The AWID-CLS-R (reduced) test set is the standard benchmark split in the literature, has published row counts (~575K rows), and contains all four classes including Injection.
2. Strongly consider switching from CLS-F to CLS-R entirely. CLS-R has complete, documented train and test splits, Injection present in training (~65K rows), and is what most published AWID results use. The current train file set (662,940 rows, no Injection) matches neither CLS-R nor a complete CLS-F, which supports the incomplete-extraction hypothesis (H2).
3. After repair, verify: all 4 classes present in both splits before spending any training time.

### C2. A3CAD's critic never trains

`a3cad.py` line 221 and 236:

```python
adv = (R_t - value.squeeze(1)).detach()          # detached
critic_loss = (adv * torch.log(step_nums + 1)).mean()
```

`adv` is detached and `log(step_nums+1)` is a constant. The critic loss therefore has no gradient path to any parameter. The critic head stays at random initialization for the entire run, which makes `value_next` (used inside R_t) noise, which makes the advantage noise. As currently written, A3CAD is a supervised cross-entropy classifier with an entropy regularizer and a dead critic. It might still produce decent accuracy (because the actor loss is supervised, see C4), but it is not the paper's algorithm and the "RL" component is inert.

### C3. Paper Eq.2 is squared advantage

Re-extraction of the paper PDF shows Eq.2 renders as:

L_Critic = (1/n) Σ A²(t,i) × log(n(t,i) + 1)

The superscript 2 was lost in earlier readings. This changes the interpretation entirely: Eq.2 is the standard squared-error critic loss (A² = (R − V)²) with a log-step weighting schedule. That is a perfectly sensible, trainable objective. The previously recorded view that Eq.2 is "an unusual formulation acting as automatic learning rate decay" was based on the unsquared misreading, and the detachment in C2 was presumably a workaround for the fact that the unsquared version diverges (the critic could drive V to infinity to make the loss arbitrarily negative).

**Fix for C2+C3 together:**

```python
adv_c = R_t - value.squeeze(1)                       # NOT detached
critic_loss = (adv_c.pow(2) * torch.log(step_nums + 1)).mean()
```

### C4. A3CAD actor loss omits A_t

The paper body text states verbatim: "the loss function LActor is calculated with At." The current implementation:

```python
actor_loss = (-log_probs + beta * neg_entropy).mean()   # no advantage anywhere
```

This is plain cross-entropy on true labels. The paper's Eq.1 (per its own description and the project's original notes) is −(1/n) Σ log π(a*(t,i)) × A_t + β Σ p log p. The advantage weighting is what couples the reward signal to the actor; without it, the reward function and the entire environment interaction are decorative for the actor too. Combined with C2, no reward information reaches any trainable parameter in A3CAD as written.

**Fix:**

```python
adv_a = (R_t - value.squeeze(1)).detach()            # detached is correct here
actor_loss = (-(log_probs * adv_a) + beta * neg_entropy).mean()
```

Verify Eq.1 visually in the PDF once more before finalizing (the glyph extraction is mangled around the A_t position; the body text is the stronger evidence). Log this as a Decision entry either way.

### C5. UNSW results are not comparable to the paper's numbers

The 70/30 stratified split of the raw 2.54M-row corpus produces a test set that is 87.35% Normal (665,630 of 762,015). Consequences:

1. A trivial all-Normal classifier scores 87.35% accuracy. The paper's reported range for all four models is 86.12% to 92.51%. On this split, beating the paper's DQL number (88.21%) requires only marginally more than predicting the majority class. Accuracy comparisons against Table values are close to meaningless.
2. The official split CSVs (175,341 / 82,332) have a roughly 45% Normal test set, a completely different difficulty level. The paper's numbers were almost certainly produced on one of these two regimes, and we do not know which.
3. The 70/30 split also mixes flows from the same capture sessions across train and test (the raw files are temporally ordered; stratified random splitting destroys the temporal boundary), which inflates results relative to the official split. This is a recognized pitfall in IDS research.

The 204-feature fidelity was won at the cost of metric comparability. Both cannot be fully satisfied at once, so make the trade-off explicit rather than implicit:

**Fix:** Evaluate on both regimes and report both. Concretely: keep the current 204-feature 70/30 arrays as the "paper-features" run, and additionally build a second UNSW variant using the official split CSVs (196 features). Report side by side with the trivial-baseline accuracy printed in the same table. This turns a weakness into a defensible methodological finding for the report: "the paper's feature count and its likely evaluation split are mutually inconsistent; here are results under both readings."

Also note: with 1.78M training rows, UNSW training time for the A3C-family models will be roughly 14x NSL-KDD. Budget accordingly or subsample the training set (document it if so).

---

## 2. High-Severity Findings

### H1. AWID label handling will silently corrupt models

Three interacting problems, all triggered by the 3 unmapped (-1) rows in AWID train and the absent Injection class:

1. `make_env` loads train_y containing -1. In `a3cad.py` and `ia3c.py` the true label indexes the policy tensor: `policy[range(T), a_true]`. Python negative indexing makes label -1 select the LAST class (Flooding). The model is silently trained that those samples are Flooding.
2. `self.le.fit(env.y)` on AWID train fits LabelEncoder on classes [-1, 0, 2, 3]. `predict()` then maps network argmax outputs (0..3) through `inverse_transform`, producing [-1, 0, 2, 3]. The network was trained with raw labels as direct indices (0..3 meaning Normal/Injection/Impersonation/Flooding), so every prediction of class 1, 2, 3 is remapped to a wrong label at evaluation. On NSL-KDD and UNSW the encoder happens to be the identity so nothing broke, which is why this never surfaced.
3. The reward comparison `action == -1` is never true, so those rows always emit negative/zero reward regardless of the action.

**Fix:** Drop rows with label < 0 in `make_env` (one line: `keep = y >= 0`). Remove LabelEncoder from all four models entirely; the models already use raw integer labels as indices, so `predict` should return argmax directly. The encoder adds no value and is the only place a silent remap can happen.

### H2. AWID training set is missing an entire class

Even with a repaired test set, no model can ever detect Injection when zero Injection samples exist in training. Accuracy on a proper test set would be capped at (1 − Injection share). The paper reports AWID results over 4 classes, so its training data contained Injection. This again points to incomplete extraction and again argues for CLS-R (Injection present in its training split). Treat H2 and C1 as one repair task.

### H3. Stale results on disk masquerade as current

`nslkdd_a3cad/`, `nslkdd_ia3c/`, `nslkdd_drlids/`, `nslkdd_dqn/`, and all `unsw_*` model dirs contain results from June 9 to 10, produced by the pre-rewrite implementations (different data routing, some loading HGSO data for baselines, the CLI-flag bug active). `show_results.py` prints them indistinguishably from current results. `results.csv` (June 10) is entirely stale.

**Fix:** Move all June 9 to 10 model output dirs into `data/processed/_archive_prerewrite/` now. Add a `run_date` and `git-style config hash` to every result pickle going forward (5 lines in each `run_dataset`). Add the a3cad_nohgso row to `show_results.py` (it currently has no row for the ablation) and print each result's file date.

### H4. Nothing is reproducible

No `torch.manual_seed`, no `np.random.seed` in any model file (DQL uses bare `np.random.rand`, DRL-IDS bare `np.random.choice`). Threading adds unavoidable nondeterminism for the A3C family, but the current state means even DQL cannot be rerun to the same number. Given that the project already attributes its main HGSO deviation to "unpublished random seed variance", the reimplementation should not repeat the same sin.

**Fix:** Accept a `--seed` argument in every model file, set `torch.manual_seed`, `np.random.seed`, and pass the seed into `make_env`. Then run each model with 3 seeds and report mean ± std. This is the single cheapest way to make the final report scientifically stronger than the paper itself, and it directly answers the supervisor-level question "is your 77% vs their 79% a real gap or noise?" (For DQL: 200 episodes took ~minutes, so 3 seeds is cheap. For expensive models, 3 seeds on NSL-KDD only.)

### H5. IA3C runtime expectations are wrong by two orders of magnitude

Per epoch, IA3C performs one `env.step()`, one full attention forward (O(D²) with D=122 tokens giving a 122×122 attention matrix per sample), plus a fresh `IA3CNet` construction and `load_state_dict` every 5 samples, times 125,973 samples, times 100 epochs, on CPU threads that contend for one lock and the GIL. That is roughly 12.6M env steps, 2.5M model constructions, and 25M attention forward passes. Days, not the previously estimated 20 to 45 minutes.

**Fixes, in order of payoff:**
1. `torch.set_num_threads(1)` inside each worker (12 threads each spawning multi-threaded matmuls oversubscribes the CPU badly; this alone can give 2 to 5x).
2. Construct the local model once per worker, then only `load_state_dict` per sync (removes 2.5M allocations).
3. Sync every k×t_max steps (e.g. 20 samples) instead of every 5; A3C tolerates staleness.
4. If still too slow: reduce n_epochs with a convergence check (track running train accuracy; Zhou states "converged after 100 epochs" but on their hardware/dataset), or batch t_max samples through the network in one forward instead of per-sample calls (the env loop already collects 5 states; the action-selection forward can be done on the batch of collected states in one call rather than per sample if actions are computed sequentially only where needed).
5. The same fixes 1 to 3 apply verbatim to `a3cad.py` (same worker structure).

### H6. HGSO fitness subsampling is not stratified

`hgso.py` comment says "5K stratified subsample" but the code is `rng.choice(len(X_tr), max_eval_samples, replace=False)`, plain uniform. On AWID (99.3% Normal), a 5,000-row sample contains on average ~29 Impersonation and ~5 Flooding rows; the k-NN error term is then almost entirely Normal-vs-Normal, and HGSO selects features on that basis. This materially undermines the AWID HGSO run (19/49 features selected).

**Fix:** Use `sklearn.model_selection.train_test_split(..., stratify=y)` per evaluation or precompute stratified index pools. Rerun AWID HGSO after the data repair (necessary anyway since the input data will change).

Additional HGSO fidelity note: Hashim 2019's escape mechanism re-initializes the worst N_w agents (N_w = N × (0.1 + 0.2×rand)) uniformly at random each iteration; the implementation instead perturbs one worst agent per cluster with small Gaussian noise (l3=0.01). Random re-initialization is a much stronger diversification operator. With only 10 agents, the weak version plausibly contributes to the consistent convergence to the 60 to 61 feature basin (vs paper's 91). Decision 20 attributed the gap entirely to seed variance after three experiments; this is a fourth, untested hypothesis and a cheap one to test (swap the perturbation for re-initialization, rerun NSL-KDD once). Also worth noting for the writeup: with L2=100 and S in (0,1), the global-best term routinely produces position deltas far beyond [0,1] which then clip to the bounds; positions saturate and the effective search is closer to binary flipping than the continuous dynamics Hashim describes.

---

## 3. Model-by-Model Assessment

### DQL (dql.py) — sound, two fidelity questions
The implementation is coherent and the completed NSL-KDD run (0.7723 vs paper 0.7916) is credible. Open items:
1. Epsilon resets to 0.9 at the start of every episode and floors at ~0.33 within each episode. If Alavizadeh decays epsilon across episodes (typical), the agent here explores at 33 to 90% random forever, which suppresses Q-value quality. Check the paper's Algorithm/Table once; if ambiguous, add `--eps_schedule {episode,iteration}` and compare on NSL-KDD (cheap).
2. No target network and no replay buffer. If the paper describes either (their "batch of 500 from memory" phrasing suggests a buffer), note the deviation explicitly in the Decisions log; with gamma=0.001 the target-network effect is tiny, so this is a documentation fix, not a rerun.
3. The gamma × max Q(next batch) term links unrelated flows, but with gamma=0.001 its magnitude is ~0.1% of reward; harmless, faithful.

### IA3C (ia3c.py) — algorithmically correct, operationally impractical
Policy gradient on sampled actions, entropy bonus, locked async updates: all correct. Issues: runtime (H5); the comment "Monte-Carlo returns" is wrong (it is 1-step TD bootstrapping, R_t = r + γV(s')); terminal-step bootstrapping is not masked, so the last transition of each worker chunk bootstraps V(zero-vector) instead of 0 (add `if terminated: R_t = r` masking; with γ=0.95 this is a real if small bias); `epsilon=0.85` is accepted, stored, printed, and never used anywhere (either implement whatever Zhou uses it for or delete it and note why); advantage normalization over T=5 samples is extremely noisy (harmless but consider normalizing over larger accumulations after the H5 batching fix).

### DRL-IDS (drl_ids.py) — the cleanest of the four
PPO machinery is textbook-correct (clipping, minibatching, LR anneal, grad clip all match Table 2). With gamma=0, random-with-replacement rollout sampling is a faithful simplification. Remaining items: the +0.1/−0.5 Normal-class reward modification (Decision 15) makes this "DRL-IDS as amended"; since the original collapses to all-Normal, run it once with the original reward on NSL-KDD anyway and report both numbers, which demonstrates the collapse instead of asserting it. Unseeded `np.random.choice` (H4). 5M timesteps at batch 7,680 on GPU is the one model where the 1 to 3 hour estimate is realistic.

### A3CAD (a3cad.py) — must not be run before C2/C3/C4 fixes
Beyond the critical loss bugs: same worker inefficiencies as IA3C (H5 fixes apply); `batch_size` is accepted and passed but never used inside the worker (delete or implement); terminal bootstrap unmasked (same fix as IA3C); n_epochs=10 default vs IA3C's 100 makes the two models' training budgets incomparable (state this in the report, or justify via convergence curves); after the loss fixes, retest that training is stable, since a live critic changes dynamics.

---

## 4. Medium-Severity Findings

M1. **OHE and hex label-encoding use train+test unions.** Building the OHE column set (and AWID hex value maps) from concatenated train+test leaks the test category vocabulary into the training representation. Values do not leak and this is common practice, but strict protocol fits the encoder on train with unknown-handling. Cost of fixing now exceeds benefit; document it as a known limitation in the report instead.

M2. **Observation space violates its own bounds.** MinMax fit on train means test values outside the train min/max range scale outside [0,1] (and AWID's -1 codes for unseen hex values scale below 0). `spaces.Box(0,1)` is then advertised incorrectly. No model here cares, but either clip test features into [0,1] or widen the Box bounds so the env contract is honest.

M3. **Metric choice hides the classes that matter.** All models report weighted precision/recall/F1. Weighted recall equals accuracy by construction (the DQL result showing recall = accuracy = 0.7723 is that identity, not a coincidence). On NSL-KDD, R2L (0.8%) and U2R (0.04%) vanish inside weighted averages. IDS literature standard is detection rate (per-class recall) plus false alarm rate. Add to every `score()`: macro F1, per-class recall, and FAR = FP_normal / actual_normals. Confusion matrices are already saved; surface them in show_results.

M4. **UNSW pending-item is stale.** The progress log says "rerun UNSW preprocessing (stale 196-feature arrays)" but the arrays on disk are already the 204-feature, 1.78M-row version, and `unsw_hgso` (113 features) was built from them. Remove the stale pending item; the real UNSW work is C5.

M5. **NSL-KDD test difficulty should be framed in the report.** The NSL-KDD test set deliberately contains 17 attack subtypes absent from training; ~43% Normal. The 84.13% paper target and any shortfall should be discussed against this distribution shift, and the fallback heuristic mapping for unknown subtypes (which the paper never describes) is itself a reimplementation decision worth a Decisions-log entry (it currently is not logged).

M6. **`shuffle` in eval envs.** Test envs are created with `shuffle=False` but evaluation bypasses the env entirely via `model.score(test_env.X, test_env.y)`. Harmless, but then creating test *envs* at all is dead code; either evaluate through the env API or just load the arrays.

M7. **A3CAD/IA3C worker chunking means "episode" != documented episode.** ids_env docs say one episode = one full dataset pass, but workers create sub-envs over 1/12th chunks, so an "episode" is a chunk pass. Purely documentation, but tighten it before the report, since the environment design was a supervisor discussion point.

M8. **`results.csv` and `Meeting_Report` figures.** Any figure generated before June 26 references pre-rewrite results. Regenerate everything from post-fix runs only.

M9. **requirements.txt / Python 3.14 note.** PyTorch on Python 3.14 with CUDA 12.8 is a bleeding-edge combination; pin exact versions in requirements.txt now (torch, gymnasium, sklearn, numpy) so the environment is reconstructible at report time.

---

## 5. What Is Solid (keep, and say so in the report)

1. The data-routing insight (only A3CAD uses HGSO; baselines use full preprocessed features) is correct per the paper and now enforced in one place.
2. Scaler fit on train only; label alias fix recovering 1,746 UNSW rows; the AWID 49-feature investigation; the UNSW 204-feature column-level diff. These are genuinely good forensic reimplementation work.
3. The Decisions/Challenges logs are the right way to run a reproduction study. The fixes from this audit should each become numbered decisions (23 onward).
4. DRL-IDS Normal-collapse diagnosis and the documented reward amendment.
5. Forcing CPU for threaded A3C after diagnosing CUDA stream corruption.

---

## 6. Paper-Level Critique (material for the final report/discussion section)

1. **The RL framing is largely ornamental in A3CAD.** The actor is trained on ground-truth labels (supervised imitation); the reward is 1[correct]; with Eq.1's A_t weighting, the reward only modulates per-sample weights of a cross-entropy loss. A supervised DMNN classifier is the natural ablation the paper never runs. After fixing C2 to C4, running A3CAD once with adv frozen to 1.0 gives exactly that ablation almost for free, and would be a genuinely novel contribution of your reimplementation.
2. **Episode/MDP structure is degenerate.** Flows are independent; s(t+1) does not depend on a(t). Two of the four papers implicitly admit this (gamma near 0), while IA3C uses gamma=0.95 and A3CAD (per Mnih default assumption) 0.99, discounting across a nonexistent temporal structure. Worth one paragraph in the report; it explains why all four models tend toward "classifier + noise".
3. **Unreported essentials:** random seeds, optimizers and learning rates (A3CAD), train/test protocol for UNSW, metric averaging method (macro vs weighted, which changes numbers by whole points on imbalanced data), and HGSO's exact variant. Your author emails cover some; keep the list current, and structure the final report's deviation table around exactly these gaps.
4. **Equation typography matters:** Eq.2's superscript 2 survives only in careful extraction. Note in the report that the published PDF is ambiguous enough that two readings produce a divergent vs convergent algorithm.

---

## 7. Prioritized Action Plan (internship ends ~Aug 1; ~3.5 weeks left)

**Week of Jul 7 (correctness):**
1. Archive stale result dirs; add run_date+config to result pickles (H3). ~30 min.
2. Fix A3CAD losses (C2, C3, C4) + verify Eq.1 in PDF. ~1 h.
3. `make_env`: drop y<0 rows; remove LabelEncoder from all models (H1). ~1 h.
4. Seeding everywhere + `--seed` flag (H4). ~1 h.
5. Worker performance fixes: set_num_threads(1), reuse local model, sync every 20 steps (H5), terminal bootstrap masking. ~2 h.
6. Metrics: add macro F1, per-class recall, FAR to score(); extend show_results (M3, a3cad_nohgso row). ~1 h.

**Week of Jul 13 (NSL-KDD results, the flagship dataset):**
7. Run IA3C, DRL-IDS, A3CAD (HGSO), A3CAD (no HGSO) on NSL-KDD; DQL + fast models with 3 seeds.
8. DRL-IDS original-reward run (collapse demonstration); A3CAD adv=1 supervised ablation.

**Week of Jul 20 (data repairs + second dataset):**
9. AWID: re-extract or switch to CLS-R (C1, H2); rerun preprocessing, stratified-HGSO (H6), then models.
10. UNSW: build official-split (196-feature) variant; run models on whichever regimes time allows, always reporting the trivial-baseline accuracy alongside (C5). If time is short, prefer completing AWID and reporting UNSW on one regime with the caveat documented.

**Final week:** results tables, deviation table, seed-variance analysis, report writing. The paper-level critiques in Section 6 belong in the discussion chapter and will likely be the most valued part academically.

---

## 8. One-Line Fix Reference

| File | Change |
|------|--------|
| a3cad.py | `adv_a=(R_t-V).detach(); actor_loss=(-(logπ(a*)·adv_a)+β·neg_ent).mean()` |
| a3cad.py | `critic_loss=((R_t-V).pow(2)·log(n+1)).mean()` with V NOT detached |
| a3cad.py / ia3c.py | mask terminal bootstrap: `R_t = r` when terminated |
| a3cad.py / ia3c.py | `torch.set_num_threads(1)` in worker; build local model once; sync every 20 steps |
| ids_env.py | in make_env: `keep = y>=0; X,y = X[keep],y[keep]` |
| all models | delete LabelEncoder; predict returns argmax directly; add `--seed`, torch/np seeding |
| all models | score(): add macro F1, per-class recall, FAR |
| hgso.py | stratified subsampling; optional Hashim worst-agent re-initialization |
| show_results.py | a3cad_nohgso row; print result file dates; archive stale dirs |
| ia3c.py | remove or implement unused `epsilon`; fix "Monte-Carlo" comment |
| a3cad.py | remove unused `batch_size` |
