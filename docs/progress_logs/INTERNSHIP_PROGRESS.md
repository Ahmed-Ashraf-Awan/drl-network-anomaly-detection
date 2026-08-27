# Internship Progress Log
**Student:** Ahmed Awan
**Institution:** University of Oulu
**Duration:** 2 months (started week of 2026-06-01)
**Goal:** Reimplement and reproduce results from Dong, Xia, Wang 2024 — *Network Abnormal Traffic Detection Framework Based on Deep Reinforcement Learning* (IEEE Wireless Communications)

---

## Quick Reference

| Phase | Task | Status | Week |
|-------|------|--------|------|
| 1 | Paper familiarisation + supervisor presentation | Complete | Wk 1 |
| 2 | Environment setup + dataset downloads + key paper reading | Complete | Wk 2 |
| 3 | Pre-processing pipeline (NSL-KDD, UNSW-NB15, AWID) | Complete | Wk 2–3 |
| 4 | HGSO feature selection (all 3 datasets) | Complete | Wk 3 |
| 5 | RL environment + baseline models + A3CAD implementation | In Progress | Wk 3–4 |
| 6 | Evaluation — reproduce Tables 1–4 | Pending | Wk 4 |

---

## Phase 1 — Paper Familiarisation and Supervisor Presentation
**Week:** 1 (2026-06-01)
**Status:** Complete

Read the assigned paper in full and delivered a 14-slide presentation to the supervisor covering the paper's pipeline, architecture, datasets, results, and a proposed 6-phase reimplementation plan.

The paper proposes a 4-stage pipeline: Data Collection → Pre-processing → HGSO Feature Selection → A3CAD Detection. A3CAD extends the standard A3C reinforcement learning algorithm with three innovations: an entropy exploration term in the actor loss, a log-steps convergence term in the critic loss, and a DMNN (Deep Maxout Neural Network) architecture. The model uses 12 parallel CPU threads. Datasets used: NSL-KDD, UNSW-NB15, AWID. Target results: NSL-KDD 84.13% accuracy / 84.00% F1, UNSW-NB15 92.51% accuracy, AWID 99.21% accuracy.

**Deliverables:** `DRL_Abnormal_Traffic_Detection.pptx`, `Presentation_Script.md`, `paper_mindmap.html`

---

## Phase 2 — Environment Setup and Dataset Downloads
**Week:** 2 (2026-06-08)
**Status:** Complete

### 2.1 Environment Setup

Python 3.14.5 installed via official installer. Virtual environment created with `python -m venv venv`. PyTorch initially installed as CPU-only build; reinstalled with CUDA 12.8 support for RTX 4050 Laptop GPU (supervisor approved GPU use as a deviation from the paper's CPU-only design). Note: always use `python -m pip install` to install into the venv — bare `pip` installs into the system Python.

**Final environment:** Python 3.14.5, PyTorch (CUDA 12.8) on RTX 4050, NumPy, Pandas, scikit-learn, gymnasium, tqdm, matplotlib, seaborn, joblib.

### 2.2 Dataset Downloads

**NSL-KDD** — UNB download link dead; sourced from Kaggle (identical files). `KDDTrain+.txt` (125,973 rows), `KDDTest+.txt` (22,544 rows). Verified.

**UNSW-NB15** — Downloaded from Nour Moustafa's OneDrive: `UNSW_NB15_training-set.csv`, `UNSW_NB15_testing-set.csv`, and `UNSW-NB15_1.csv` through `UNSW-NB15_4.csv`. 175,341 train rows, 82,332 test rows. Verified.

**AWID** — AWID2 (2015, WEP-based, 154+ features). Downloaded via University of Aegean registration. 4 training capture files (662,940 rows total), 1 test file (1,189 rows).

### 2.3 Baseline Paper Reading

All three reference papers (DQL [10], DRL-IDS [11], IA3C [12]) read in full. Implementation notes extracted — see Phase 5 for per-model parameter tables.

---

## Phase 3 — Pre-processing Pipeline
**Week:** 2–3 (2026-06-08)
**Status:** Complete (all three datasets)

Pipeline: (1) data cleaning — drop IP/port, constant, and high-null columns; (2) one-hot encoding of categorical features; (3) min-max normalisation using training-set statistics applied to test set.

### 3.1 NSL-KDD

41 raw features + label. 3 categorical columns (protocol_type, service, flag); 1 constant column (num_outbound_cmds, always 0). Label mapping: 23 fine-grained attack subtypes → 5 coarse classes (Normal=0, DoS=1, Probe=2, R2L=3, U2R=4). OHE applied jointly on train+test to guarantee column alignment.

**Result:** 122 features (matches paper). Class imbalance: Normal 53.5%, DoS 36.5%, Probe 9.3%, R2L 0.8%, U2R 0.04%. Saved to `data/processed/nslkdd/`.

Note: `num_outbound_cmds` retained despite being constant — the paper's 122-feature count requires it. After MinMax normalisation it becomes all-zeros; HGSO will not select it (confirmed: it was selected in the HGSO run, see Phase 4 note).

### 3.2 UNSW-NB15

**Feature count investigation (fully resolved):** Paper reports 204 features. The official pre-split CSVs give only 196 features because they drop Unix timestamps (stime, ltime) and have lower OHE cardinality (133 proto vs 135, 11 state vs 16). Decision: use raw 4-part files and apply a 70/30 stratified split on the full 2.5M-row corpus. This exactly reproduces the paper's 204 features: 40 numeric + 164 OHE (proto=135, state=16, service=13).

**Bug:** "Backdoor" (raw data) vs "Backdoors" (class list) mismatch silently lost 1,746 samples. Fixed with explicit alias in label map.

**Result:** 204 features, 1,778,032 training rows, 70/30 split. Saved to `data/processed/unsw/`.

### 3.3 AWID

**Feature count investigation (fully resolved):** Initial run gave 29 features. Three errors identified: (1) null threshold too aggressive (>50% → 77 cols dropped; correct threshold >90% → 27 cols dropped); (2) only 2 of 5 MAC address columns dropped (cols 75–79 are all MAC addresses); (3) timestamp col 3 was dropped unnecessarily — paper only removes network address columns, not timestamps. Revised strategy (null >90%, drop all 5 MAC cols, keep timestamp, numeric constant detection) gives exactly 49 features.

Non-numeric hex columns (frame subtypes/control values) label-encoded. Median imputation for residual NaN. Label map: Normal=0, Injection=1, Impersonation=2, Flooding=3.

**2026-07-07 update (Decision 28):** switched from the partially extracted CLS-F files to the complete AWID-CLS-R benchmark split. The same cleaning recipe (null >90%, all 5 MAC columns, keep timestamp, numeric constant detection) lands on exactly 49 features on CLS-R as well — strong evidence the paper also used CLS-R. Verified: 1,795,575 train / 575,643 test rows, all four classes in both splits (train: Normal 90.96%, Injection 3.64%, Impersonation 2.70%, Flooding 2.70%), zero unmapped labels.

**Result:** 49 features (matches paper). Saved to `data/processed/awid/`.

---

## Phase 4 — HGSO Feature Selection
**Week:** 3 (2026-06-15)
**Status:** Complete (all 3 datasets)

HGSO parameters: N=10 agents, 100 iterations, k=2 clusters, fitness = 0.99×error_rate + 0.01×(n_sel/n_total), k-NN (k=5) evaluator, patience=20 early stopping. γ term (Hashim 2019 Eq.5) implemented: `γ = β × exp(-(F_best + ε)/(F_i + ε))`.

### 4.1 NSL-KDD (Complete — corrected algorithm, Decision 26)

**2026-07-07: all results below supersede the pre-correction runs (archived).** The original implementation misassigned the roles of the l1/l2/l3/M1/M2 constants (Decision 26), collapsing the population onto the initial best within 1-2 iterations; its 61/122 "result" was statistically indistinguishable from random initialization (expected 50% selection). Corrected runs (100 iterations, no early stop, full-data fitness, no subsampling):

| Run | Selected | Fitness | Runtime |
|-----|----------|---------|---------|
| Production (seed 42) | 51/122 | 0.009721 | 71.0 min |
| Restart (seed 7) | 51/122 | 0.009760 | 81.0 min |
| Restart (seed 123) | 51/122 | 0.009367 | 66.7 min |
| Paper target | 91/122 | — | — |

All three seeds show healthy search dynamics (counts traverse 39-67 during the run; the Eq.6 escape step produces late improvements around iteration 90 in two of three runs).

**91-feature discrepancy resolved as a property of the stated objective, not the implementation:**

1. *Fitness bound:* the best found solution decomposes as val-error ~0.56% + penalty 0.01x(51/122)=0.00418. Any 91-feature subset carries penalty 0.00746 and would need val-error < 0.23% to win — less than half the error of the best subset found anywhere in the space by a working optimizer. The paper's 91 cannot be the argmin of fitness = 0.99xerror + 0.01xratio on this data.
2. *Count stability with set diversity:* all three seeds land on exactly 51 features but with largely different sets (pairwise overlap 18-25 of 51; only 7 features common to all three). NSL-KDD's OHE features are highly redundant, so many 51-feature subsets achieve near-identical k-NN error; the count is pinned by the sparsity penalty while the specific features are interchangeable.
3. Most likely explanations for the paper's 91: a different (unstated) evaluation protocol, or the number not being a converged optimum. Noted for the author email and report discussion.
4. *High-init diagnostic (2026-07-14, seed 42, init_p=0.75):* population initialized at ~89/122 selected. The optimizer shed 20 features in the FIRST iteration, wandered the 63-69 band, and finished at 69 features with fitness 0.010096 — worse than all three uniform-init runs. Even when started at the paper's answer, the stated objective abandons it, and the best high-count solution found loses to the ~51-feature optima. No basin exists around 91 under fitness = 0.99xerror + 0.01xratio. Question closed.

Pipeline uses the seed-42 arrays (51 features) in `data/processed/nslkdd_hgso/`. Restart masks kept in `restart_seed7.pkl` / `restart_seed123.pkl` (seed 123 has the best fitness, 0.009367 — best-of-N selection is an option, noted for the report).

### 4.2 UNSW-NB15 (Complete)

Selected 113/204 features, fitness=0.023359. Early stop at iteration 21 — the 5,000-row subsampling (1,778,032 rows total) biases HGSO toward sparser solutions. Paper reports 164. Saved to `data/processed/unsw_hgso/`.

### 4.3 AWID (Complete)

Selected 19/49 features, fitness=0.003878. Paper reports 29. Stochastic variance expected on small dataset. Saved to `data/processed/awid_hgso/`.

---

## Phase 5 — RL Environment + Model Implementations
**Week:** 3–4 (2026-06-20)
**Status:** In Progress

### 5.1 RL Environment (ids_env.py) — Complete

`ids_env.py` created: a Gymnasium-compatible `IDSEnvironment` wrapping the preprocessed arrays into a standard RL loop. One episode = one full pass through the dataset (shuffled on reset). Terminates when all samples have been presented.

**Interface:** `reset() → (obs, info)`, `step(action) → (obs, reward, terminated, truncated, info)`. Info dict always contains `true_label`.

**Reward functions (per paper citations):**

| Function | Model | Reward |
|----------|-------|--------|
| `a3c_reward` | IA3C (Zhou 2021) | +3 correct, −3 incorrect |
| `ppo_reward` | DRL-IDS (Tharewal 2022) | +1 correct attack, −1 missed/wrong type, +0.1 correct normal, −0.5 false alarm |
| `dql_reward` | DQL (Alavizadeh 2022) | +1 correct, 0 incorrect |
| `a3cad_reward` | A3CAD (Dong 2024) | +1 correct, 0 incorrect (paper-verbatim) |

**Data routing in `make_env(dataset, model, use_hgso)`:**
- IA3C, DRL-IDS (ppo), DQL → `data/processed/{dataset}/` (full preprocessed features)
- A3CAD (default) → `data/processed/{dataset}_hgso/` (HGSO-selected features)
- A3CAD with `use_hgso=False` → `data/processed/{dataset}/` (ablation — A3CAD without HGSO contribution)

Only A3CAD uses HGSO. All three baselines use the full preprocessed feature set. This is the critical data routing clarification from Dong 2024: HGSO is A3CAD's specific contribution, not a shared preprocessing step for the baselines.

### 5.2 Model Architecture Overview

All four models share the same API: `fit(env)`, `predict(X)`, `score(X, y)`, `save(path)`, `load(path)`. Workers in IA3C and A3CAD create their own local `IDSEnvironment` from their data chunk and interact with it via `env.step()` per transition. DQL and DRL-IDS access `env.X` and `env.y` directly for batch/rollout processing.

### 5.3 DQL (Complete — NSL-KDD)

**Architecture:** Input(D) → Dense(100, ReLU) → Dense(100, ReLU) → Dense(n_classes, ReLU). ReLU on output layer ensures non-negative Q-values (paper-stated). Normal weight initialisation.

**Hyperparameters (Alavizadeh 2022, Table 3):**

| Parameter | Value |
|-----------|-------|
| n_episodes | 200 |
| n_iterations | 100 |
| batch_size | 500 |
| epsilon | 0.9 |
| decay_rate | 0.99 |
| gamma | 0.001 |
| lr | 1e-3 (Adam, not stated in paper) |

**Training loop:** Each episode resets the env (reshuffles data). Within the episode, consecutive windows of 500 samples are processed (current and next batch as state and next-state). Epsilon decays from 0.9 to ~0.33 over 100 iterations per episode, then resets to 0.9 for the next episode.

**NSL-KDD result (200 episodes, preprocessed 122 features):**

| Metric | Result |
|--------|--------|
| Accuracy | 0.7723 |
| Precision | 0.6986 |
| Recall | 0.7723 |
| F1-Score | 0.7224 |

### 5.4 IA3C (Implementation Complete — Training Pending)

**Architecture:** Self-attention actor (feature-as-token, single-head Q/K/V with attn_dim=64, mean pool → softmax) + 3-layer feedforward critic (128 hidden units, ReLU). Forces CPU — GPU threading causes silent tensor corruption across CUDA's shared default stream; Zhou 2021 uses 12 CPU threads explicitly.

**Hyperparameters (Zhou 2021):**

| Parameter | Value | Source |
|-----------|-------|--------|
| gamma | 0.95 | stated |
| lr | 0.002 | stated |
| n_workers | 12 | stated |
| n_epochs | 100 | stated |
| epsilon | 0.85 | stated |
| beta (entropy) | 0.01 | Mnih 2016 default |
| t_max | 5 | Mnih 2016 default |
| attn_dim | 64 | not stated |

**Policy gradient:** Actions sampled via `torch.multinomial(policy, 1)` — standard policy gradient, not epsilon-greedy. Gradient on sampled actions, not true labels. Reward: +3/−3 from `a3c_reward`. Gradient clipping at max_norm=5.0.

**Workers:** Each epoch, indices are shuffled and split into n_workers disjoint chunks. Each worker creates a local `IDSEnvironment(X_chunk, y_chunk, shuffle=False)` and steps through t_max transitions at a time, then pushes gradients asynchronously to the global model.

### 5.5 DRL-IDS (Implementation Complete — Training Pending)

**Architecture:** Shared MLP trunk (3 × Linear(64, ReLU)) with separate actor head (Linear(64, n_classes)) and critic head (Linear(64, 1)). Actions sampled from Categorical distribution over actor logits.

**Hyperparameters (Tharewal 2022, Table 2):**

| Parameter | Value | Source |
|-----------|-------|--------|
| n_env | 15 | Table 2 |
| n_steps | 512 | Table 2 |
| ent_coef | 1e-6 | Table 2 |
| learning_rate | 0.0021 → 0.0 linear | Table 2 |
| max_grad_norm | 0.8 | Table 2 |
| n_minibatches | 16 | Table 2 |
| total_timesteps | 5,000,000 | Paper |
| gamma | 0.0 | Paper: "close to 0" |
| clip_eps | 0.2 | SB2 default |
| noptepochs | 4 | SB2 default |

Batch = n_env × n_steps = 7,680 per update. n_updates = 5M / 7,680 ≈ 651. Reward via `ppo_reward` from env (+0.1 for correct Normal added to prevent Normal-class gradient collapse — original paper gives 0 for both correct-Normal and false alarm, removing majority-class signal). Optional LightGBM feature selection (`--lgbm_k N`) available but off by default.

### 5.6 A3CAD (Implementation Complete — Training Pending)

**Architecture (Dong 2024, Figure 5):** Input(D) → Dense(100, ReLU) → Dense(100, ReLU) → MaxoutLinear(100, k=2, Dropout 0.2) → MaxoutLinear(100, k=2, Dropout 0.2) → Actor: Linear(100, n_classes) + Softmax; Critic: Linear(100, 1).

`MaxoutLinear` computes `out_features` neurons each as `max` over `k=2` linear units (element-wise max of two parallel linear transforms).

**Hyperparameters:**

| Parameter | Value | Source |
|-----------|-------|--------|
| n_workers | 12 | stated |
| dropout | 0.2 | stated |
| maxout k | 2 | stated |
| gamma | 0.99 | Mnih 2016 default |
| lr | 1e-3 | not stated |
| beta | 0.01 | not stated |
| t_max | 5 | not stated |
| n_epochs | 10 | not stated |

**Actor loss (Eq.1):** `-(1/n) Σ log π(a*_t) + β Σ p log p` — uses TRUE labels `a*_t` in the log π term (paper's design: ground-truth labels passed directly to the actor gradient — supervised imitation rather than standard RL policy gradient).

**Critic loss (Eq.2):** `(1/n) Σ A_t × log(step_num + 1)` — unusual formulation; acts as automatic learning rate decay (early steps get larger signal, later steps get smaller).

**Reward:** `a3cad_reward` — +1 if greedy argmax matches true label, 0 otherwise (paper-verbatim). Note: this differs from IA3C's +3/−3.

**Data routing:** Default run uses HGSO-selected features. Ablation run (`--no_hgso`) uses full preprocessed features. Output directories: `{dataset}_a3cad/` and `{dataset}_a3cad_nohgso/` respectively.

**Workers:** Same structure as IA3C — disjoint chunks, local IDSEnvironment, env.step() per transition. Greedy action (argmax) is passed to env.step() for reward; true label from info dict is used in the actor loss gradient.

---

## Pending Items

| Item | Priority | Notes |
|------|----------|-------|
| Rerun HGSO on NSL-KDD (corrected algorithm, Decision 26) | High | `python hgso.py --dataset nslkdd` — all 100 iterations, expect longer runtime than 60 min |
| Rerun HGSO on UNSW-NB15 and AWID after Decision 26 | High | AWID only after test-set repair |
| Run IA3C on NSL-KDD | High | `python ia3c.py --dataset nslkdd` |
| Run DRL-IDS on NSL-KDD | High | `python drl_ids.py --dataset nslkdd` — ~1–3 hrs |
| Run A3CAD on NSL-KDD (HGSO) | High | `python a3cad.py --dataset nslkdd` |
| Run A3CAD on NSL-KDD (no HGSO) | High | `python a3cad.py --dataset nslkdd --no_hgso` |
| Rerun UNSW-NB15 preprocessing | Medium | Saved arrays are stale (old 196-feature run); `python preprocessing.py --dataset unsw` |
| Rerun UNSW-NB15 HGSO | Medium | After preprocessing rerun; consider patience=None to run all 100 iterations |
| Run all 4 models on UNSW-NB15 | Medium | After HGSO rerun |
| Run all 4 models on AWID | Medium | Data ready |
| Generate results table | Low | `python show_results.py --csv` after all model runs |
| ~~Validate the minority-override ensemble rule on a held-out validation split~~ | Done | See C.9. Direction replicates cleanly (+0.89pp acc/+2.43pp F1), but 0.8013/0.7933 is a test-informed overestimate — do not report it. A train-set hold-out cannot validate this class of rule; a subtype-held-out split is proposed instead |
| ~~Train A3CAD on seed-123 HGSO features~~ | Done | See C.6 — 0.7696/0.7339, no benefit from the better-fitness mask |
| ~~Balanced-sampling epoch resweep (20, 30 epochs, HGSO + no-FS)~~ | Done | See C.7 — no epoch effect survives the measured ~1.7pp noise floor |
| Add a `--seed` flag and run 3–5 seeds per A3CAD configuration | High | Every A3CAD comparison in this log is n=1 against a ~1.7pp run-to-run spread; C.7 reversed itself once same-session anchors were added. Blocks any further single-run tuning from being trustworthy |
| Build a subtype-held-out validation split (unknown R2L/U2R subtypes) | High | C.9 showed a stratified train hold-out has no distribution shift, so it cannot validate minority-class rules. Needed before any further ensemble/rule work |
| Save each run to a variant-labelled output path | Medium | Root cause of the C.8 data loss — `a3cad.py` still writes every same-config run to one shared directory |
| Restore primary (non-overwritten) A3CAD-HGSO and DRL-IDS result files | Low | Current on-disk files are the lr=5e-4/t_max=5 sweep-winner (A3CAD) and LightGBM k=43 (DRL-IDS) variants, not the headline runs quoted earlier in this log — save future runs to variant-labeled paths to avoid this |
| Run the Claude Code autonomous task queue (seed-123, epoch resweep, ensemble-rule validation) | High | See `CLAUDE.md` at project root — written 2026-07-26 for an unattended Claude Code session with the local torch/CUDA env. Scoped to NSL-KDD only; stops and reports before any new architectures or UNSW/AWID work |

---

## Decisions Log

| # | Decision | Reasoning |
|---|----------|-----------|
| 1 | Use GPU (RTX 4050) instead of paper's CPU threading | Supervisor approved. GPU used for DQL and DRL-IDS. IA3C and A3CAD force CPU (threading + CUDA causes corruption). |
| 2 | Source NSL-KDD from Kaggle | UNB link dead. Identical files, widely used in research. |
| 3 | Use AWID2 not AWID3 | Paper cites 2015 dataset with 154 features — matches AWID2. |
| 4 | Retain `num_outbound_cmds` in NSL-KDD (122 features) | Constant column but needed to match paper's 122-feature count. After MinMax it is all-zeros; HGSO may select it (confirmed: selected in the production run, but as a zero-variance feature it carries no information). |
| 5 | Use raw UNSW-NB15 part files (204 features, 70/30 stratified split) [**SUPERSEDED by Decision 49** — the paper's own stated sample counts (175,341/82,332) identify the OFFICIAL split, so this trade preserved a feature count at the cost of split comparability, which was the wrong way round. UNSW results must come from `unsw_official`.] | The 8-feature gap in the official split CSVs (missing timestamps + fewer OHE columns from lower categorical cardinality) is a larger deviation than using a 70/30 split. Raw files exactly reproduce the paper's 204 features. |
| 6 | Add "Backdoor" alias to UNSW-NB15 label map | Raw data uses singular form; class list uses plural. 1,746 samples recovered. |
| 7 | Apply DRL-IDS architecture to Dong 2024 datasets | Tharewal 2022 designed for ORNL IIoT (26 features, 8 classes). Dong 2024 ran PPO2 on NSL-KDD/UNSW/AWID. Faithfully reimplement the PPO2 + LightGBM FS architecture on our datasets. |
| 8 | DQL input dimension: 122 features (preprocessed), not original paper's 41 | Alavizadeh used 41 raw features. Dong 2024 uses 122 post-OHE for all models. DQL is a baseline in Dong 2024's framework. |
| 9 | DQL gamma = 0.001 | Alavizadeh found 0.001 best — flows are independent samples, so myopic discounting is appropriate. |
| 10 | IA3C beta = 0.01 [**SUPERSEDED by Decisions 37 and 38 — beta = 0.1.** This value is not merely outdated, it is one of the two settings that make IA3C collapse to all-Normal. Leaving it unmarked here is what allowed three invalid IA3C runs and a 328-minute wasted rerun in Phase G (Decision 62). Do not use 0.01.] | Zhou 2021 does not state the numerical value. Mnih 2016 (standard A3C) uses 0.01. |
| 11 | DQL optimizer: Adam, lr=1e-3 | Standard DQN default. Author email sent. |
| 12 | DRL-IDS gamma = 0.0 | Paper says "close to 0" for independent flows. 0.0 is the literal interpretation. |
| 13 | IA3C attn_dim=64, critic_hidden=128 | Neither stated. 64 is standard small attention head. Author email sent. |
| 14 | IA3C forced to CPU | Python threading shares CUDA's default stream; causes silent tensor corruption. Paper uses CPU threading. |
| 15 | DRL-IDS ppo_reward: add +0.1 correct Normal, −0.5 false alarm | Original reward gives 0 for both correct-Normal and false alarm, removing all gradient signal from the majority class (53% of NSL-KDD). Small asymmetric penalties maintain learning without overriding attack detection priority. |
| 16 | UNSW HGSO: consider patience=None | Early stopping fired at iter 21 for UNSW, selecting 99/204 vs paper's 164. Running all 100 iterations is truer to the original HGSO paper. |
| 17 | IA3C: multinomial sampling, not epsilon-greedy | A3C is a policy gradient method. Epsilon-greedy/argmax produces biased gradients and collapses the policy to deterministic single-class output. |
| 18 | A3CAD actor loss uses true labels (a*_t) [**SUPERSEDED by Decision 34** — a*_t is the agent's SELECTED action, not the ground-truth label. The reading recorded here anti-learns: it converged with 2.76% test accuracy.] | Paper's Eq.1 explicitly uses ground-truth labels in log π — supervised imitation design. Reward is computed separately using the greedy action (argmax). |
| 19 | AWID 49 features (revised preprocessing) | Three errors in initial run: wrong null threshold (>50% instead of >90%), incomplete MAC column removal (2 of 5 instead of all 5), unnecessary timestamp removal. Revised strategy matches paper exactly. |
| 20 | HGSO feature count deviation accepted as stochastic seed variance [**SUPERSEDED by Decision 26** — the deviation was premature convergence caused by mis-assigned HGSO constants, not seed variance. Further refined by Decision 63: the surviving gap is driven by a saturated fitness objective in which the nominally-1% sparsity penalty becomes 43-59% of the total.] | Three experiments (full data rerun, L2=1, sigmoid binarization) all converge to 60–61 NSL-KDD features vs paper's 91. 61 features has genuinely lower k-NN fitness — different local optimum, not a bug. Paper's seed is unpublished. |
| 21 | All four models use fit(env) — data routing via ids_env.make_env() | Unified training API. env provides X, y, reward_fn, n_classes, n_features. Only A3CAD loads from HGSO dir; baselines load from preprocessed dir. Single source of truth for data routing and reward definitions. |
| 22 | A3CAD --no_hgso flag for ablation | A3CAD is compared against itself without HGSO in the paper's results tables. Output saved to `{dataset}_a3cad_nohgso/` to keep both results. |
| 23 | A3CAD critic loss corrected to A_t^2 x log(n+1) with live gradient | Re-extraction of the paper PDF shows Eq.2 squares the advantage (superscript lost in earlier reading). Squared TD error weighted by log-step schedule is a proper trainable objective; previous implementation detached the advantage, so the critic received zero gradient. |
| 24 | A3CAD actor loss now advantage-weighted: -log pi(a*_t) x A_t | Paper text states "the loss function LActor is calculated with At". Without the A_t factor the reward signal never reached the actor and A3CAD degenerated to plain cross-entropy. Advantage detached in the actor term (standard actor-critic). |
| 25 | make_env drops rows with label < 0; LabelEncoder removed from all four models | Unmapped rows (label -1, e.g. 3 AWID training rows) negative-index policy tensors (silently training them as the last class) and can never be predicted. LabelEncoder fit on AWID's non-contiguous classes [-1,0,2,3] silently remapped predictions to wrong labels at evaluation; models use raw class indices throughout, so argmax is the prediction. |
| 26 | HGSO constants' roles corrected against Neggaz 2020 (SUPERSEDES Decision 20) | l1/l2/l3 are initialization scales (H0=l1*rand, P0=l2*rand per particle, C0=l3*rand per cluster), not movement gains; 0.1/0.2 are the worst-agent fraction bounds M1/M2 (Eq.6), not decay coefficients; temperature is exp(-t/t_max) with no coefficient; Eq.5's second term is alpha*(S*x_best - x) with alpha=1 and S inside the product; escape mechanism re-initializes N*(rand*(M2-M1)+M1) worst agents uniformly per iteration. The old code's effective gain of ~100*S on the global-best pull collapsed the population onto the initial best within 1-2 iterations, so selected-feature counts never left the initialization expectation of ~50% (61/122, 113/204). The 61-vs-91 gap was premature convergence from misassigned constants, not seed variance. Patience default set to None (Neggaz stop criterion is max iterations only). All three HGSO runs must be redone. |
| 27 | DQL epsilon: no per-episode reset, decay only in the exploration branch | Alavizadeh 2022 Algorithm 1 initializes epsilon once (Table 3) and decays it inside the "with probability e" branch only; the episode loop resets states but not epsilon (Figure 5 shows one continuous decay curve). Also verified: Algorithm 1 has no replay buffer and no target network, so dql.py's single-network design is faithful. |
| 28 | AWID switched from CLS-F to CLS-R (reduced benchmark split) | The CLS-F extraction was interrupted: only 4 of the train capture files and 1 test file (1,189 rows, all Normal) were ever extracted, which produced a test set with zero attack samples and a training set with no Injection class. CLS-R extracts fully and matches the published benchmark exactly: 1,795,575 train / 575,643 test rows, 155 columns, all 4 classes in both splits (Injection: 65,379 train / 16,682 test). Full CLS-F (4.3 GB compressed) is infeasible for in-memory preprocessing. Note: the 49-feature cleaning recipe (Decision 19) was derived on the partial CLS-F data; feature count must be re-validated on CLS-R. |
| 29 | HGSO fitness subsampling is stratified per class | The code comment claimed stratified sampling but used uniform sampling. On AWID (99+% Normal) a uniform 5,000-row sample contains almost no attack rows, so the k-NN error term measured Normal-vs-Normal only. Proportional per-class sampling with a 1-sample minimum per class. |
| 30 | Terminal bootstrap masked; worker efficiency corrections (IA3C, A3CAD) | R_t = r at the terminal step instead of bootstrapping V(zero-vector) — the terminal observation is an artificial zeros placeholder, not a real state. Local model constructed once per worker with weights re-synced per cycle (was: full network construction every t_max steps). torch.set_num_threads(1) during threaded training to prevent 12 workers x multi-threaded matmul oversubscription. None of these change the papers' algorithms. |
| 31 | All pre-rewrite results and Decision-26-invalidated HGSO outputs archived | Moved to data/processed/_archive_prerewrite/: all June 9-10 model outputs (produced by pre-rewrite implementations with wrong data routing and the CLI-flag bug) and all three *_hgso directories (produced by the collapsed HGSO dynamics). show_results.py now prints each result's run date and includes the A3CAD w/o FS row (present in the paper's tables). |
| 32 | HGSO fitness subsampling (5,000 rows, stratified) on datasets above 500K rows — documented deviation | No subsampling exists in Dong 2024, Neggaz 2020, or Hashim 2019; the faithful protocol is k-NN fitness on the full internal train/val split every evaluation. NSL-KDD (126K rows) runs fully faithful with no subsampling. AWID (1.79M) and UNSW (1.78M) make the faithful protocol computationally infeasible (~1.4M x 360K distance computations per evaluation, ~1,100 evaluations per run — months of compute). Neggaz's benchmark datasets were all small; Dong does not state how AWID/UNSW-scale fitness evaluation was handled, which is itself a reproducibility gap in the paper. Mitigation: the subsample is stratified per class (Decision 29) and drawn fresh each evaluation. |
| 33 | A3CAD gamma = 0 (not stated in paper); gradient clipping added (max_norm 5.0) | First corrected-loss run with gamma=0.99 (Mnih default) diverged: loss 272 -> 10,563 over 10 epochs, policy collapsed to constant U2R (accuracy 0.0023 = exactly the 52 U2R test rows). Mechanism: with rewards in {0,1}, the critic fixed point is E[r]/(1-gamma) ~ 100; during the transient the advantage is large and systematically signed, and Eq.1's advantage-weighted log pi(a*) term then actively suppresses true-label probabilities. gamma=0 bounds V(s) ~ P(correct|s) and adv in [-1,1], and is consistent with the independent-flows reasoning of DQL (gamma=0.001) and DRL-IDS (gamma~0). Clipping matches ia3c.py and standard A3C practice. |
| 34 | A3CAD Eq.1: a*_t is the agent's SELECTED action, not the ground-truth label (SUPERSEDES Decision 18) | The paper defines its own variable: "p(a*t,i) is the probability of the action selected by the i-th agent", and "best label value" means the argmax of the policy distribution. With this reading Eq.1 is a coherent policy gradient (correct selection: adv=1-V>0 reinforced; wrong selection: adv=-V<0 suppressed; entropy term supplies exploration, its paper-stated purpose). The previous reading (ground-truth labels in log pi) anti-learns: every misclassified sample pushes the true class DOWN, and any constant policy is a fixed point once the critic converges — observed empirically as converged loss (~0.01) with 2.76% test accuracy. True labels from the sampling tuple are consumed by the reward computation only. |
| 35 | IA3C reward corrected to +1/0 (Zhou 2021 KDD environment, verbatim) | Zhou: "If the (a_hat_t) matches (a*_t), instant reward (r_t) of 1 is given, otherwise the reward is 0." The +3/-3 previously attributed to Zhou was a misattribution; the +-5/+-1 scheme in Zhou belongs to their separate sliding-window time-series experiment. ids_env.py: new ia3c_reward (+1/0); a3c_reward kept as documented legacy. |
| 36 | IA3C gamma/lr/epsilon downgraded from "stated" to "uncertain provenance"; per-feature identity embedding added to the attention actor | Zhou's paragraph stating 0.95/0.002/0.85 also describes target-network updates, a 100K replay buffer, minibatch 32, and epsilon-greedy annealing — DQN machinery absent from A3C — so the values cannot be confidently attributed to IA3C (this also explains the never-used epsilon parameter: it is a DQN exploration rate). Separately, Zhou's attention operates over TIME STEPS of sequential windows; attention-over-features is a reconstruction for the tabular setting, and without per-feature identity embeddings it is permutation-invariant across features (sees an unordered set of values), structurally unable to classify — the cause of IA3C's all-Normal collapse (43.08% = Normal share). Fixed with a learned (D x attn_dim) feature-identity embedding. Full analysis in GAP_ANALYSIS.md. |
| 37 | IA3C beta = 0.1, selected via 2x2 stability ablation (10-epoch cells, gamma x beta) | With the corrected +1/0 reward and feature-identity embedding: (gamma=0.95, beta=0.01) collapses to all-Normal; (gamma=0, beta=0.01) collapses; (gamma=0, beta=0.1) collapses; ONLY (gamma=0.95, beta=0.1) learns multi-class (53.2% acc / 0.487 F1 at 10 epochs). IA3C samples actions from the policy, so exploration self-extinguishes as the distribution concentrates unless the entropy bonus is strong; and unlike A3CAD (greedy), the gamma=0.95 bootstrap variance appears to help rather than hurt. beta was never stated by Zhou; 0.1 is our ablation-selected value. Full 100-epoch run uses gamma=0.95, beta=0.1. |
| 38 | IA3C final config: lr=0.002, momentum=0, beta=0.1, gamma=0.95 — optimizer ablation completed | The (0.95, 0.1) cell of Decision 37 collapsed by epoch 100: root cause is effective step size lr/(1-momentum) = 0.02 with our momentum=0.9 (value never stated; Zhou only says "with momentum"). Either stabilizer alone fixes it: (lr 5e-4, mom 0.9) -> 74.35% and (lr 0.002, mom 0) -> 74.61%, both 3/5 classes, train_acc ~96.5%. beta=0.01 at momentum 0 captures from epoch 1 (train_acc = Normal share) — beta=0.1 is REQUIRED regardless of optimizer, making the never-stated entropy coefficient the most decisive parameter in the model. Chosen primary config deviates least from printed values: lr=0.002 (printed), gamma=0.95 (printed), momentum=0 (ours, Mnih-consistent), beta=0.1 (ours, ablation-required). Train-accuracy probe added to fit() (train_acc + classes_predicted every 10 epochs). |
| 39 | `--hgso_variant` flag added to `ids_env.make_env()` / `a3cad.py` (2026-07-26) | Seed 123's HGSO restart (best fitness of the three, 0.009367) had never been used to actually train a model — only seed 42's mask was wired into `{dataset}_hgso/`. Rather than overwrite the default arrays to test it, added an optional variant suffix so `data/processed/{dataset}_hgso_{variant}/` can be loaded on demand (`--hgso_variant seed123`), leaving the default path and all prior results untouched. |
| 40 | Ensemble analysis done via cached `y_pred` arrays, not retraining (2026-07-26) | Every `*_result.pkl` already stores the test-set predictions from `score()`, so majority-vote and rule-based ensembles could be computed directly from disk without touching torch. Wrote `ensemble_analysis.py` with a pure-numpy reimplementation of sklearn's weighted precision/recall/F1 for this reason. |
| 41 | The paper's own model is weak on R2L/U2R — the gap is DoS/Probe, not minority classes (2026-07-26) | Dong 2024's discussion of its Figure 6 confusion matrix states verbatim that the framework "is weak in detecting the smaller number of R2L and U2R, which is due to the low number of R2L and U2R samples." So 0.8413 cannot be coming from minority recall: with R2L/U2R near ours, it requires Normal/DoS/Probe ≈0.97. Our DoS recall is 0.828 and Probe 0.817. **Supersedes the framing in Phase B / GAP_ANALYSIS §5 that "the entire gap is minority-class recall."** Ceiling arithmetic on KDDTest+: DoS→0.97 is worth +4.70pp (alone ≈ the whole gap), Probe→0.97 +1.64pp, whereas U2R→1.00 is worth only +0.19pp (52 rows) and should not absorb effort. |
| 42 | R2L is a train/test frequency inversion, not an unknown-subtype problem (2026-07-26) | Checked the raw KDDTrain+/KDDTest+ subtype columns directly: **2,199 of 2,902 R2L test rows (76%) are subtypes that DO appear in training**. The failure is a frequency inversion — 89% of training R2L is `warezclient` (890 rows) which appears **zero** times in test, while 75% of test R2L is `guess_passwd` (1,231) + `warezmaster` (944), which have **73 training rows between them**. **Falsifies the repeated claim in Phase B that test R2L is "mostly UNKNOWN subtypes" and therefore unreachable by resampling.** It also explains why class-level balanced sampling only partly helped: balancing at class granularity sends 89% of the upweighted R2L mass to a subtype with no test relevance. Motivates subtype-granularity resampling (Phase D H5). |
| 60 | **The paper's UNSW feature set contains a near-perfect label oracle: one-hot encoded IP addresses** (2026-07-30) [**RECOMMENDATION STANDS, REPRODUCTION STANCE CORRECTED by Decision 61** — the measurement and the advice not to adopt IP features are unchanged, but declining to implement the paper's configuration left its row unmeasured; it must be reproduced and reported alongside the criticism.] | Dong states: "We transform **srcip, dstip**, proto, state and service features by one-hot coding." Measured on the raw UNSW-NB15 part files: there are only **40 unique source IPs and 44 unique destination IPs** (it is a small controlled testbed), and **the (srcip, dstip) pair alone predicts `attack_cat` with 98.3% weighted purity** — the eight highest-volume source hosts are **100% pure Normal**. So one-hot encoding those two columns supplies ~84 indicator features that encode *which host*, and host identity determines the label almost perfectly. A lookup table on IP addresses alone would score ≈98% on this dataset. **This plausibly explains the paper's UNSW result (0.9251) and our inability to approach it** — our pipeline drops srcip/dstip (correctly), so it must learn from traffic characteristics instead. Note the irony: the paper cites Arp et al., "Dos and Don'ts of Machine Learning in Computer Security" (USENIX Security 2022) as reference [15], and spurious host-identity features are among the pitfalls that work catalogues. **Recommendation: do not reproduce this choice.** Our UNSW numbers should be reported as measuring a genuinely harder (and more meaningful) task than the paper's, with this explanation attached. |
| 59 | The DQL control FAILS on the official UNSW split — so the UNSW gap is a pipeline/feature issue, not an A3CAD issue (2026-07-30) | DQL is the only fully-specified model and reproduced NSL-KDD to **+0.08pp**, which is what validated that pipeline. On the official UNSW split it scores **0.7313 vs the paper's 0.8297 — a −9.8pp gap.** Since DQL has no unstated hyperparameters, a 9.8pp shortfall cannot be attributed to our tuning choices: **the UNSW data pipeline does not reproduce the paper's setup.** This reframes the −29pp A3CAD shortfall on UNSW: it is not evidence about A3CAD, because the control model fails on the same data. Decision 60 identifies the likely cause. Methodological value: running the fully-specified control on every dataset is what makes the other numbers interpretable, and it should have been done for UNSW/AWID before any A3CAD comparison was attempted there. |
| 71 | **The macro-recall HGSO objective changes what is selected but makes results significantly WORSE** (2026-07-30) | H.3, the fix proposed for Decision 63. Feature counts move substantially — NSL-KDD 51→66, UNSW 79→101, AWID 14→11, UNSW-official 77→**11** — so the objective genuinely alters the search. But retraining on those features is worse on every measure: **NSL-KDD 0.7520 ± 0.0044 acc / 0.7081 ± 0.0043 F1 (n=3) versus the 51-feature baseline's 0.7783 ± 0.0044 / 0.7393 ± 0.0098 — −2.63pp accuracy (p=0.002) and −3.12pp F1 (p=0.019)**. AWID is unchanged at 0.9220, still the collapsed value. **The diagnosis was right and the remedy was wrong.** Decision 63 catalogued four defects; macro-recall addressed saturation and majority-bias but left defect 4 — fitness measured *in-distribution*, where 5-NN scores 99.4-99.8% for any subset — untouched, and defect 4 is the one that matters. The UNSW-official collapse to 11 of 196 features suggests the macro-recall objective becomes degenerate on 10 classes and should be understood before anyone retries this. The leave-subtypes-out objective in `hgso_subtype_fitness.py` addresses defect 4 directly and is smoke-tested but NOT yet searched under — and Decision 72 since bounded the headroom that any feature-selection change can recover, so it is deprioritised rather than queued. |
| 70 | **IA3C's AWID collapse is genuine — the corrected configuration does not rescue it** (2026-07-30) | H.4. Rerun on AWID with the Decision 38 values (beta=0.1, momentum=0) that fixed the UNSW-official collapse. **Result: 0.9221 / 0.8847 — exactly the trivial baseline, 1 of 4 classes, macro-recall 0.250. Identical to the run with the known-bad config.** So the two datasets differ: on UNSW-official the configuration was the whole story (0.4494 → 0.6328, 1 → 4 classes), on AWID it is not. Caveat: 10 epochs against the paper's 100, so this is not conclusive — but it is now the *correct hyperparameters* at 10 epochs, where before it was the known-collapsing ones. A 100-epoch AWID run is ~34 h and remains out of scope. Consistent with Decisions 36-38: IA3C's stability depends on a narrow, entirely unstated region of (gamma, beta), and what works on one dataset does not transfer. |
| 69 | **IA3C correction confirmed: the collapse was the configuration, not the model** (2026-07-30) | Rerun of IA3C on the official UNSW split with the Decision 38 values (beta=0.1, momentum=0) instead of the module defaults that Decision 62 identified as known-collapsing. **Before: 0.4494 accuracy / 0.2787 F1, exactly the trivial baseline, 1 of 10 classes. After: 0.6328 / 0.6141, +18.3pp over trivial, 4 of 10 classes.** So Decision 58's "IA3C genuinely collapses" was indeed an artifact of my own configuration error, and Decision 62's retraction is confirmed by measurement rather than inference. **The corrected result is still 23.4pp below the paper's 0.8667**, and macro-recall is only 0.258 — it learns Normal, Exploits and Generic and essentially nothing else (Fuzzers 0.01, everything else 0.00). Two caveats on the number itself: (a) 30 epochs rather than the paper's 100, for tractability; (b) this run took 200.6 min against 90 min for the identical earlier configuration, because I ran CPU-heavy audit work alongside it — violating the project's own rule that contention alters A3C thread interleaving and therefore results. The qualitative outcome (no collapse, 4 classes, +18pp over trivial) is robust to that, but the exact figure should be treated as provisional and reconfirmed on an uncontended rerun before it is quoted as final. Recorded rather than quietly re-run because the process error is the more useful lesson. |
| 68 | **Codebase review and cleanup (2026-07-30)** | Senior-developer/red-team pass over all 34 modules. **Defects found and fixed: (1) `gymnasium` was missing from `requirements.txt`** despite `ids_env.py` importing it, so a fresh clone could not run at all; `lightgbm` and `imbalanced-learn` were also absent. **(2) `fit()` was duplicated three times** (`a3cad.py`, `a3cad_ext.py`, `a3cad_select.py`), `_epoch_indices` twice and `_worker` twice — debt I introduced when a batch was executing against `a3cad.py` and I could not edit it. Collapsed to one training loop by adding `_epoch_indices()` and `_worker_fn()` hooks to `A3CAD`; `A3CADSelect` now subclasses `A3CADExt`. Verified behaviour-preserving: the refactored sampler is bit-identical to the pre-refactor code on all four paths (balanced/unbalanced × base/ext). **(3) A latent bug I introduced during that refactor**: removing `import torch` from `a3cad_ext.py` left `logit_adjusted_predict` broken, and the module still imported cleanly because the use sits inside a function body — import checks cannot catch this class of error, only execution can. Caught, fixed, and now covered by a test. **(4) Four unused imports** removed. **(5) `ia3c.py` docstrings** still described the +-3 reward superseded by Decision 35 (behaviour was correct; docs were not). **New: `test_invariants.py`** — 19 executable regression tests covering the hyperparameter defaults whose violation caused Decision 62, the reward and device decisions, the refactor's behavioural equivalence, and the data-pipeline claims of Decisions 43/48. All pass. This exists because the two worst incidents in this project both came from a decision recorded only in prose while the code contradicted it. **Structure:** 13 batch files and a stray log moved out of the root; `README.md` added mapping every module, the shared-module import graph, and the conventions. A `src/` package restructure was considered and **rejected** — every root module is a CLI entry point, `ids_env`/`run_logger` are each imported by 9 files, and 88 logged runs' notes reference the current commands, so the churn would risk the project's reproducibility for aesthetic gain. Reasoning recorded in README so the decision is revisitable. |
| 67 | **Decisions-log audit (2026-07-30): five superseded decisions carried no marker, one of them the direct cause of the Decision 62 incident** | Follow-up to Decision 66, this time auditing the log against ITSELF rather than against the code. Parsed all 65 decisions and cross-checked every contested hyperparameter and every superseding claim. **Five entries were contradicted or invalidated by later work while still reading as current advice.** Most seriously, **Decision 10 ("IA3C beta = 0.01")** sat unmarked despite Decisions 37 and 38 establishing beta = 0.1 — and 0.01 is not merely outdated, it is one of the two settings that make IA3C collapse to all-Normal. Anyone consulting the log for IA3C's entropy weight would have found the value that breaks it, which is exactly what happened in Phase G: three invalid runs plus a 328-minute rerun spent testing the wrong hypothesis. The other four: **Decision 5** (UNSW raw part files / 70-30 split, superseded by 49), **Decision 18** (actor loss uses true labels, superseded by 34 — the reading that converged at 2.76% accuracy), **Decision 20** (HGSO count as seed variance, superseded by 26 and refined by 63), and **Decision 60** (recommendation to skip the paper's IP encoding — measurement stands, reproduction stance corrected by 61). Also fixed: Decision 45 quoted 0.7830 as our best result, now 0.7905. All six superseded entries now carry an inline marker naming the superseding decision and, where the old value is actively harmful, saying so. **Root cause and process fix: this project records corrections by appending a new decision that says "SUPERSEDES Decision N", but never annotated Decision N itself — so the log was safe to read forwards and unsafe to read by lookup, which is how it is actually used.** Every future supersession must mark both ends. |
| 66 | **Consistency audit (2026-07-30): three sources of truth had drifted, two stale-doc defects, one immaterial label split** | Systematic re-check of whether documented Decisions are actually honoured in code. **(a) SEVERE — results drift caused by my own Phase D.0.3 change.** Routing seeded runs to `{..}_seed{N}/` directories left the shared paths that `show_results.py` reads frozen at whatever last wrote them. `show_results.py` therefore reports NSL-KDD A3CAD as **0.7558** (a July-15 lr-sweep artifact), `results.csv` said **0.7733** (a single July-9 run), and the report says **0.7783** faithful / **0.7905** best — three mutually inconsistent numbers spanning 3.5pp, with the two lowest being the ones a reader would hit first by running the script. Fixed: `results.csv` rewritten from current multi-seed values with 24 rows covering all three datasets plus `n_seeds` and `note` columns (old version backed up); `show_results.py` given a prominent header warning naming the authoritative sources. **(b) Stale docstrings contradicting Decision 35.** `ia3c.py` still documented "Reward: +3/-3 ... via env.reward_fn = a3c_reward" in two places and imported `a3c_reward`. Runtime behaviour was verified CORRECT (`REWARD_FNS['ia3c']` is `ia3c_reward`, returning +1/0), so this was documentation-only — but it is the identical pattern that caused the Decision 62 incident, where a doc/code divergence in the same file wasted a 328-minute run. Docstrings corrected, vestigial import removed. **(c) Label-convention split, quantified and immaterial.** `d_experiment.py`/`select_experiment.py` score against `test_y_fixed.npy` (Decision 43) while `a3cad.py`/`dql.py`/`ia3c.py`/`drl_ids.py` go through `make_env` and score against the legacy `test_y.npy`. Measured on the three faithful seeds: max delta **0.0001**, 3-seed mean identical to four decimal places (0.7783 either way), because only 15 of 22,544 rows differ. The headline SMOTE-vs-faithful comparison is unaffected. Left as-is rather than regenerating arrays, since mutating `test_y.npy` would silently invalidate every historical result for a 0.01pp correction. **Verified clean:** Decision 14 (CPU forced in both threaded models), Decision 30 (`set_num_threads(1)` in all four A3C variants), Decision 33 (gradient clipping in all three), Decision 35 (runtime reward), Decision 29 (stratified fitness subsampling). |
| 64 | **AWID pre-processing exonerated; the Impersonation failure is a within-class train→test shift — the same mechanism as NSL-KDD's guess_passwd** (2026-07-30) | Closes Decision 28's outstanding item (the 49-feature recipe was derived on partial CLS-F data and never re-validated on CLS-R). `awid_revalidate.py` chunk-samples the raw CLS-R file to a balanced 25k-per-class subsample — a head() slice is useless because the file is ordered by capture and the first 400k rows contain **zero** Impersonation frames — then scores every one of the 105 dropped columns for how well it alone separates Impersonation. **Result: no dropped column separates it (max |AUC−0.5| = 0.061). The recipe is not the cause.** The suspicion that dropping all five MAC columns removed the signature of a MAC-spoofing attack is wrong: those columns carry no separating power, and the surviving columns carry plenty — cols 70, 6, 3 and 37 each reach AUC ≈0.87 on balanced data. **The decisive test:** one RandomForest, trained on a balanced 20k-per-class subsample, evaluated two ways — **in-distribution (held-out slice of TRAIN) Impersonation recall 1.000; on the real test set 0.066**, with **92.9% of test Impersonation predicted as Injection**. All four classes are perfectly separable in-distribution. **So AWID fails for exactly the reason NSL-KDD's R2L fails (Decision 44): a covariate shift *within* a single class label, where the test instances of one attack class resemble the training instances of a different one.** This is now observed on two independent datasets, which materially strengthens the thesis: the reproduction gap is driven by within-class train→test shift, not by model choice, feature selection or pre-processing. It also means AWID's headline numbers cannot be improved by better features or better sampling — the same conclusion Decision 45 reached for NSL-KDD, now with a second dataset supporting it. |
| 63 | **HGSO's search is sound; its OBJECTIVE is poorly conditioned — four compounding defects** (2026-07-30) | Asked whether our HGSO implementation explains the poor feature selection. Investigated directly. **The optimiser itself is working**: on NSL-KDD its 51-feature subset achieves in-distribution k-NN error 0.01150 against a mean of 0.01880 for ten random subsets of the same size, and it beats the best of those ten draws. So it is not broken post-Decision-26. **The fitness function, however, is badly suited to this problem in four ways that compound.** (1) **The objective is saturated.** In-distribution 5-NN accuracy is 99.4–99.8% for essentially any reasonable subset, so the error term is 0.002–0.024 and differences between good and mediocre subsets are near sampling noise. (2) **The nominally-1% sparsity term therefore dominates.** Decomposing the recorded best fitness: sparsity is **43% of the total objective on NSL-KDD, 59% on AWID, 14% on UNSW**. A weight declared as w2=0.01 against w1=0.99 is in practice roughly half the objective. This fully explains why we select fewer features than the paper on all three datasets, and why removing the penalty (β=0) raises NSL-KDD from 51 to 66. **The decisive demonstration: all 122 features give in-distribution error 0.01050 — BETTER than HGSO's 51-feature error of 0.01150 — yet fitness 0.020395 versus 0.015565. The objective actively prefers a subset that classifies worse, because it is cheaper.** (3) **The error is unweighted accuracy** (`1 - clf.score(...)`), so on AWID's ~91%-Normal stratified validation subsample it is majority-dominated: a subset that separates Normal from attacks while confusing Injection/Impersonation/Flooding still scores ~0.99. This is the mechanism behind Decision 47 (HGSO harmful on AWID — Injection recall 0.000 with feature selection, 0.846 without). (4) **Fitness is measured only in-distribution**, on an internal 80/20 split of training data, so it cannot see the train→test shift that dominates real performance — the same blindness that invalidated the Phase C.9 validation split. **Net effect: HGSO reliably finds a sparse subset, but on these datasets sparsity and test-set usefulness are unrelated** — which matches every measurement (HGSO ≈ no-FS on NSL-KDD at 0.7783 vs 0.7772, HGSO harmful on AWID). Secondary observation: the search improves at only **2 of 99 iterations (NSL-KDD), 4 of 99 (UNSW), 1 of 99 (AWID)**, so ~90% of a 70-minute run is spent not improving; given how flat the objective is this is expected rather than a dynamics bug, but it is wasted compute. **PARTIAL CORRECTION (2026-07-30, same day).** The claim that "the objective prefers a subset that classifies worse" is dataset-specific, not general. It holds on NSL-KDD as measured (all 122 features: error 0.01050 vs the selected 51's 0.01150). On AWID the opposite is true: on a natural-distribution 40k probe, the 14 selected features beat all 49 on *both* objectives (accuracy error 0.00100 vs 0.00138; macro-recall error 0.00681 vs 0.00909) — fewer features genuinely score better there, which is the expected curse-of-dimensionality effect on a k-NN distance metric. So defect (2) is real but its consequence varies by dataset. Measured effect of the macro-recall fix on AWID: the sparsity term's share of the objective falls from **74.3% to 29.8%** for the selected subset and from 88.0% to 52.6% for the full set, and the error term grows ~7×, so the objective is far better conditioned — **but in this probe the fix does not change which subset is preferred.** Whether it changes what HGSO actually selects is an empirical question answered only by rerunning the search, which is Decision 65. **Caveat this places on Decision 53:** the "forced 91 features" test took the top 91 by our own position ranking, and that ranking was produced by a sparsity-dominated search — so it tested "our ranking truncated at 91", not "the paper's 91 features". The -2.48pp result stands as measured but is weaker evidence about feature count per se than previously stated. |
| 62 | **Decision 58 RETRACTED — the IA3C collapses were an operator error, not a finding** (2026-07-30) | All three Phase E/G IA3C runs (UNSW official ×2, AWID ×1) used **beta=0.01 and momentum=0.9**, taken from `ia3c.py`'s module defaults. Those defaults were never updated after Decision 37/38, and **they are the exact combination Decision 38 documented as collapsing to all-Normal**: "beta=0.01 at momentum 0 captures from epoch 1... beta=0.1 is REQUIRED regardless of optimizer", and momentum 0.9 gives an effective step size lr/(1−momentum) = 0.02 that diverges. So Decision 58's conclusion ("the collapse is real and not caused by the epoch reduction") was **testing the wrong hypothesis** — the epoch count was never the problem, the hyperparameters were, and a 328-minute rerun was spent confirming a self-inflicted failure. Defaults in `ia3c.py` corrected to the ablation-selected values with a comment recording why. Reruns with the correct configuration are in Phase H. **Process lesson: a per-model "known-good configuration" must live in the code as the default, not only in a decision log** — a documented finding that is not encoded in the defaults will be silently violated by anyone (including its author) who later runs the script without flags. |
| 61 | **We should reproduce the paper's IP-address encoding, not just decline it** (2026-07-30) | Supervisor question, and it is correct. Decision 60 established that the paper's UNSW feature set one-hot encodes srcip/dstip, that these predict the label with 98.3% purity on a 40-host testbed, and concluded "do not reproduce this choice". That is the right *recommendation* but the wrong *reproduction stance*: a reproduction study should implement what the paper describes, report the number it yields, and critique it separately — otherwise the paper's row is simply missing from the table and the criticism rests on inference rather than measurement. Corrected approach: build the IP-encoded variant, report it as an explicitly-labelled paper-faithful row alongside our no-IP row, and quantify the difference. This converts the leakage claim from an argument into a measurement. |
| 58 | IA3C genuinely collapses on the official UNSW split — not an epoch artifact (2026-07-29/30) [**RETRACTED — see Decision 62**] | A 30-epoch IA3C run on official UNSW collapsed to all-Normal (0.4494 = trivial exactly, 1 of 10 classes). Because I had reduced epochs from the 100 that Decision 38 established as its working configuration, that first result was not attributable to IA3C. Rerun at the **full 100 epochs (328 min)**: **identical collapse — 0.4494 / 0.2787, 1 of 10 classes.** So the collapse is real and not caused by the epoch reduction. IA3C also collapsed on AWID (0.9221 = trivial, 1 of 4) at 10 epochs; that one remains epoch-confounded and untested at 100. Consistent with Decisions 36-38: IA3C's stability depends on a narrow, entirely unstated (gamma, beta) region, and what works on NSL-KDD does not transfer. |
| 57 | **SMOTE augmentation is the first intervention with a statistically significant gain — and the project's best NSL-KDD result** (2026-07-29/30, extended to n=4 on 2026-07-30) | Plain SMOTE + A3CAD, **4 seeds**: 0.7976, 0.8014, 0.7728, 0.7901 → **0.7905 ± 0.0127 accuracy / 0.7689 ± 0.0112 F1**, versus the faithful baseline's 0.7783 ± 0.0044 / 0.7393 ± 0.0098. **F1 +2.96pp, Welch t = 3.72, p = 0.0148 — significant, and the significance strengthened when the 4th seed was added.** Accuracy +1.22pp is not significant (p = 0.15). This narrows the gap to Dong's 0.8413/0.8400 from −6.3/−10.1pp to **−5.1/−7.1pp**, and one seed reached 0.8014 — the first time this project has exceeded 0.80 on KDDTest+. Ranking of all NSL-KDD A3CAD configurations by 3-seed mean F1: SMOTE 0.7708 > subtype resampling 0.7580 > class-balanced 0.7552 > faithful 0.7393 > forced-91-features 0.7105. Note this vindicates the supervisor's instinct to test augmentation despite Decision 44 having foreclosed it on (partly incorrect) analytical grounds. |
| 56 | Multinomial action sampling and Mnih's critic weight both fail to improve A3CAD (2026-07-29) | Testing Decisions 51 and 52. **Sampling instead of argmax** (3 seeds): 0.7604, 0.7595, 0.7890 → 0.7696 ± 0.0166, versus greedy's 0.7783 ± 0.0044 — slightly worse and ~4× more variable. So the paper's greedy formulation is not what caps performance, and the biased-gradient concern from Decision 17, while theoretically sound, does not manifest as a measurable loss here. **critic_coef = 0.5** (Mnih 2016's value weight) (2 seeds): 0.7702, 0.7745 → 0.7724, versus 1.0's 0.7783 — no improvement. A combined run (sampling + critic 0.5 + subtype resampling) gave 0.7892 / 0.7690, the best single observation among these, but n=1 and inside the noise band. Both questions resolved as negative; the undocumented critic coefficient stays at 1.0, now recorded rather than implicit. |
| 55 | A3CAD training on the official UNSW split is BIMODAL (2026-07-29/30) | Five seeds of the identical configuration: 0.6942, 0.7189, 0.4828, 0.7221, 0.4475 → mean 0.6131 ± **0.1361**, range **27.5pp**. The distribution is not noisy-around-a-mean but **bimodal**: three runs land near 0.71 and two near 0.47 (just above the 0.4494 trivial baseline), i.e. training either learns or partially collapses. Reporting a mean ± sd for this configuration would be misleading, and any single-seed UNSW number is close to meaningless. Class-balanced sampling made it *worse*, not better (0.4031, 0.3689 — both below trivial), the opposite of its effect on AWID, so the collapse remedy that works on one dataset actively harms another. This 10-class, 44.9%-Normal problem is far less stable for A3CAD than 5-class NSL-KDD. |
| 53 | **Forcing HGSO to the paper's 91 features makes results significantly WORSE** (2026-07-28/29) | Supervisor request: force the feature count to the paper's and check. `hgso.py --force_k` binarises to the top-k by final position instead of Eq.10's >0.5 rule (same search, different threshold), with the continuous position now saved so any k can be derived without repeating the 70-minute search. **NSL-KDD, 3 seeds each: 91 features gives 0.7535 ± 0.0051 acc / 0.7105 ± 0.0031 F1, versus 0.7783 ± 0.0044 / 0.7393 ± 0.0098 for our default 51. Delta −2.48pp accuracy, Welch t = −6.38, p = 0.0034 — significant.** A β=0 control (sparsity penalty removed, HGSO then picks 66 features naturally) also underperforms at 0.7445 (n=1). **So the paper's larger feature count is not the source of its advantage — on our pipeline more features actively hurt.** The 40 features beyond our 51 are exactly the ones HGSO ranked lowest, and adding them injects noise. Two consequences: (a) the 51-vs-91 discrepancy is not a defect to be "fixed" by matching the count; (b) it further constrains what the paper's unstated ingredient can be, since it is not simply "more features". Also worth noting: β explains part of the 51→66 gap but not the rest of the way to 91. |
| 54 | Synthetic oversampling transfers to A3CAD as an F1 gain, not an accuracy gain (2026-07-29) | Follow-up to Decision 50, now with the real model rather than the RandomForest probe. A3CAD + SVMSMOTE (n=2): 0.7710 / 0.7532 and 0.7840 / 0.7610 → mean **0.7775 acc / 0.7571 F1**, versus the faithful baseline's 0.7783 / 0.7393 (n=3). **Accuracy is unchanged (−0.1pp, well inside noise); F1 improves ~+1.8pp**, driven by R2L recall rising to 0.20-0.23 from the faithful 0.02-0.11. A single plain-SMOTE run scored 0.7976 / 0.7752 — the highest A3CAD accuracy observed in the project — but it is n=1 against a measured ~1.7pp noise floor and three separate single-run claims have already been overturned by replication in this project, so it is **not** being reported as a result until replicated. The pattern matches every other successful intervention here (balanced sampling, subtype resampling): they buy minority recall and F1, and leave weighted accuracy roughly where it was. |
| 51 | A3CAD uses greedy action selection while IA3C samples — an internal inconsistency our own Decision 17 argues against (2026-07-28) | Deep-dive code re-verification. `a3cad.py` selects actions with `policy.argmax()`; `ia3c.py` uses `torch.multinomial()`. Decision 17 justified the IA3C choice explicitly: "A3C is a policy gradient method. Epsilon-greedy/argmax produces biased gradients and collapses the policy to deterministic single-class output." **That argument applies to A3CAD equally, yet the two models do opposite things.** A3CAD is greedy because Decision 34 reads Dong's `a*_t` ("the best label value", "the action selected by the i-th agent") as the policy argmax — so the paper's own formulation appears to specify a biased-gradient estimator. Two readings are possible: either the paper means greedy selection and its estimator is biased, or `a*_t` denotes a sampled action and our reading of Eq.1 is still not right. Testable rather than arguable: `a3cad_select.py` adds `--action_select sample`, identical in every other respect. Queued. |
| 52 | The A3CAD critic-loss coefficient is an undocumented OURS parameter (2026-07-28) | `a3cad.py` computes `total_loss = actor_loss + critic_loss` — an implicit critic weight of **1.0**. Mnih 2016, the A3C reference Dong cites, uses **0.5** for the value loss. Dong states no coefficient. So 1.0 is a choice of ours that was never recorded in the parameter-provenance audit (GAP_ANALYSIS §3 lists gamma, lr, beta, t_max, epochs, optimiser and grad clip for A3CAD, but not this). Now explicit and sweepable via `a3cad_select.py --critic_coef`. Adding it to the OURS column brings A3CAD's count of self-chosen parameters to eight, which reinforces the specification-completeness finding rather than changing it. |
| 50 | Synthetic oversampling DOES help R2L — Decision 44's absolute claim was overreach (2026-07-28) | Supervisor asked (2026-07-28) whether data augmentation could address the imbalance. Decision 44 had asserted, from analysis rather than experiment, that "no resampling or reweighting method can fix R2L". **Measured, that is too strong.** RandomForest on NSL-KDD, official protocol: baseline 0.7470 acc / 0.7053 F1 / R2L recall 0.044; **SVMSMOTE 0.7638 / 0.7330 / 0.126**; SMOTE 0.7614 / 0.7278 / 0.105; ADASYN 0.7613 / 0.7301 / 0.119. So augmentation gives **+1.7pp accuracy, +2.8pp F1, and roughly triples R2L recall**. The accompanying geometric diagnostic also refuted the mechanism I had predicted: synthetic SMOTE/SVMSMOTE points land *closer* to the real test R2L rows (mean nearest-neighbour distance 0.807-0.824) than the original training rows do (0.855) — interpolation does reach toward the test cluster. **Corrected claim:** augmentation produces a real but bounded gain. R2L recall reaches ~0.13 where ~0.50 is needed to close the gap to the paper, because interpolating among 53 unrepresentative rows reaches the near edge of the test cluster rather than its centre. BorderlineSMOTE and ADASYN move synthetic points *away* (1.017, 0.993) — they target the decision boundary, which on this problem is in the wrong place. Lesson recorded: Decision 44 foreclosed H4/H6 on argument, and the argument was partly wrong; the experiment should have been run before the conclusion was written. |
| 49 | **Our UNSW-NB15 setup does not match the paper's, on TWO counts** (2026-07-28) | Re-reading the paper's experimental-setup text word by word: **(a) Split.** "There are 2540044 samples in the dataset, **175341 samples in the training set and 82332 samples in the test set**" — those are exactly the official `UNSW_NB15_training-set.csv` / `testing-set.csv` row counts, which we have on disk. Decision 5 instead used a 70/30 stratified split of the raw part files (1,778,032 / 762,015) to preserve a 204-feature count. **The paper used the official split; we did not.** (b) **Features.** "We transform **srcip, dstip**, proto, state and service features by one-hot coding... a total of 204 features." The paper one-hot encodes **source and destination IP addresses**; `UNSW_DROP_COLS` in our `preprocessing.py` drops srcip/dstip/sport/dsport outright. Both pipelines reach 204 features but by completely different routes: ours is proto(135) + state(16) + service(13) + 40 numeric; theirs includes OHE'd IPs. **Consequence: every UNSW comparison in this project is invalid as a reproduction** and must be redone on the official split. Note also that OHE of IP addresses is questionable on UNSW-NB15 — its testbed has fixed attacker/victim addresses, so an IP indicator can act as a label proxy; this may inflate the paper's UNSW figure and should be tested, not assumed. Separately, the paper's own description is internally inconsistent: srcip/dstip exist only in the raw part files, while the quoted sample counts come from the official split CSVs, which do not contain them. |
| 48 | NSL-KDD pre-processing and protocol verified EXACTLY against the paper's text (2026-07-28) | Deep-dive re-verification found **no discrepancy** on NSL-KDD. Paper: "32 continuous features, 6 binary features, and 3 symbolic features... max-min regularization to [0,1]... binary features we leave as they are... one-hot encoding, where protocol_type has 3, service has 70, and flag has 11 values... a total of 122 features." Ours: 38 numeric (32+6) + OHE protocol 3 / service 70 / flag 11 = **122 exactly**, MinMax fit on train only (train range exactly [0,1]; only 7 test values across 6 rows, 0.03%, exceed 1.0 — negligible), and **zero test-only categorical values**, so no one-hot vocabulary gap. Protocol also matches: paper states "23 types of traffic in the training set and 38 types in the test set... 2 exist only in the training set and 17 exist only in the test set", which is precisely our data (23/38, 17 unseen). **This closes off both "different pre-processing" and "different protocol" as explanations for the NSL-KDD gap**, and therefore strengthens Decision 45's representation-ceiling conclusion: the gap survives an exact match of the paper's stated data pipeline. |
| 47 | HGSO is actively harmful on AWID — opposite sign to the paper's claim (2026-07-28) | With class-balanced sampling held constant, HGSO's 14 selected features give macro-recall **0.249** and only 3 of 4 classes predicted, versus **0.620** and 4 of 4 for the full 49 features. The two classes HGSO destroys are Injection (recall 0.000 → 0.846 when feature selection is removed) and Flooding (0.000 → 0.536). Dong reports HGSO *improving* A3CAD on AWID from 0.9743 to 0.9921; we measure the opposite sign on every minority class. Consistent with the NSL-KDD result that HGSO's 51-feature subset costs minority recall (Phase D.4), and with our HGSO consistently selecting far fewer features than the paper on all three datasets (51 vs 91, 79 vs 164, 14 vs an unstated AWID count). The most likely explanation remains that our HGSO converges to a different, sparser local optimum than the paper's unpublished seed — but on AWID that sparsity is destructive, not merely different. |
| 46 | On UNSW/AWID the paper's four weighted metrics cannot distinguish a working detector from a degenerate one (2026-07-28) | AWID test is 92.21% Normal. A model predicting **only** Normal scores accuracy 0.9221 and weighted F1 **0.8847** — *higher on both* than the A3CAD w/o FS run that genuinely detects Flooding at 0.926 recall (0.8509 / 0.8668). Weighted precision/recall/F1 are all dominated by the majority class, so none of the four metrics Dong reports can detect majority-class collapse; and no AWID confusion matrix is published (Figure 6 is NSL-KDD only). Our faithful A3CAD+HGSO on AWID collapsed exactly this way: 1 of 4 classes predicted, accuracy equal to the all-Normal baseline to four decimals. **Every UNSW/AWID figure in this project must therefore be reported with its trivial baseline, per-class recall, and the number of classes actually predicted.** This is a reporting-standard consequence, not an accusation about the paper's result — but it does mean the paper's AWID number (+7.0pp over trivial) and UNSW number (+5.2pp over trivial) carry much less information than NSL-KDD's, where Normal is only 43.1% of the test set. |
| 45 | The residual gap is a REPRESENTATION ceiling, demonstrated with three independent model families (2026-07-27) | The test rows we fail on are not merely hard for A3CAD — they are indistinguishable from Normal traffic in the paper's own 122-feature representation. **1-NN** fitted on raw training data (a memoriser, so an upper bound on what is locally learnable) predicts *Normal* for: `guess_passwd` 100%, `mailbomb` 100%, `snmpguess` 99%, `snmpgetattack` 100%, `processtable` 84%, `warezmaster` 81%. A **RandomForest binary Normal-vs-Attack detector** (300 trees, balanced class weights — the upper bound for any two-stage/H7 design) detects them as attacks at rates of `processtable` 0.009, `mailbomb` 0.000, `guess_passwd` 0.000, `snmpguess` 0.000, `snmpgetattack` 0.000. Overall test accuracy: 1-NN **0.7524**, 5-class RandomForest **0.7476**, our A3CAD **0.7830** (superseded: 0.7905 with SMOTE, Decision 57) (now 0.7905 with SMOTE, Decision 57), paper **0.8413**. **Our reproduction beats both classical baselines on identical data**, and all three families converge in the 0.748-0.783 band. The ~3,300 undetectable rows are worth ≈14.6pp of accuracy. **Consequence: 0.8413 is not reachable from the paper's stated preprocessing plus stated architecture by any classifier choice** — it would require information absent from the 122 features (e.g. different preprocessing, retained `difficulty`, additional/temporal features, or a different train/test protocol). This forecloses H7 (two-stage) and H8 (open-set novelty — these rows are not anomalous, they sit inside the Normal manifold) on evidence rather than assumption. |
| 44 | R2L's true ceiling is a WITHIN-subtype covariate shift, not frequency inversion alone (2026-07-27) | H5 (subtype-aware resampling) lifted `guess_passwd` recall to **1.000 on the shift-validation split but 0.001-0.066 on KDDTest+** — the mechanism works, the transfer does not. Cause, measured on the 122 MinMax features: train and test `guess_passwd` are near-inverted on the connection-state features. `flag_SF` 0.038 → 0.975, `rerror_rate` 0.925 → 0.026, `srv_rerror_rate` 0.925 → 0.023, `flag_RSTO` 0.849 → 0.020. Training `guess_passwd` is overwhelmingly *rejected/reset* connections; test `guess_passwd` is overwhelmingly *established* (SF) sessions with no errors. Two different phenomena under one label. Mean absolute feature-mean shift is 0.0784 for `guess_passwd` and 0.0283 for `warezmaster`, versus 0.009-0.017 for the well-classified subtypes (smurf, back, satan). **Failure requires BOTH a tiny training pool and a within-subtype shift**: `nmap` has the largest shift of all (0.0904) yet 1.000 recall on 1,493 training rows, and log(n_train) correlates with recall at r=+0.72 versus r=−0.39 for shift alone. `guess_passwd` (n=53) and `warezmaster` (n=20) are the only high-volume test subtypes with <100 training rows, and together they are **2,175 of the 2,887 R2L test rows (75%)**. **Consequence: no resampling or reweighting method can fix R2L on NSL-KDD** — rebalancing changes how often those 53 rows are seen, not whether they represent the 1,231 test rows whose signature is inverted. **[PARTIALLY RETRACTED 2026-07-28 — see Decision 50. This was stated more strongly than the evidence supported, and a direct test of synthetic oversampling (which had not been run when this was written) contradicts the absolute form of the claim.]** This supersedes the optimistic reading of Decision 42: the frequency inversion is real and worth fixing, but a second, harder obstacle sits behind it. It also means the remaining accessible accuracy is in DoS/Probe (Decision 41), not R2L. |
| 43 | `ps` mislabelled as R2L; `httptunnel` follows a minority convention (2026-07-26) | `preprocessing.py` maps `ps` → R2L, but `ps` is a privilege-escalation attack and is **U2R** in the canonical KDD taxonomy (15 test rows — a genuine bug). Separately `httptunnel` (133 test rows) → R2L, whereas the most common NSL-KDD convention places it in U2R, yielding the widely-quoted KDDTest+ counts R2L 2,754 / U2R 200; ours are R2L 2,902 / U2R 52. Both subtypes are test-only, so **training counts are unaffected and match Dong exactly** (Normal 53.46%, smallest class 0.04%, both verbatim in the paper) — the training pipeline is confirmed correct. Test-set per-class recalls are not literature-comparable until resolved; Phase D reports both conventions. |
| 72 | **THE CENTRAL DIAGNOSTIC: the gap is ~35% weak RL optimisation and ~65% something optimisation cannot fix** (2026-07-30) | `ceiling_diagnostic.py`. The question the whole project turned on — is our RL machinery the bottleneck, or is the 122-feature representation? — was made decidable by training **A3CAD's exact DMNN** (same maxout layers, same two Dropout(0.2), same widths) on **identical NSL-KDD data**, changing only the optimiser: supervised cross-entropy instead of the actor-critic loss. Cross-entropy with mini-batch gradients is a strictly stronger optimiser for supervised classification than a policy gradient built from +1/0 rewards, so it upper-bounds what this architecture can extract. **Results: DMNN + cross-entropy 0.8001 acc / 0.7729 F1 (train 0.9981); DMNN + class-weighted CE 0.7844 / 0.7596 (train 0.9960); LightGBM 0.7051 / 0.6680 (train 0.9246).** **Decomposition against A3CAD's 3-seed RL baseline of 0.7783 and Dong's 0.8413: +2.2pp is attributable to the optimiser (35% of the gap), +4.1pp survives a strictly stronger optimiser on identical architecture and data (65%).** **The answer is BOTH, in measurable proportions — not the binary the experiment was designed around.** Three consequences. (a) The RL-side audit findings are worth measuring: 2.2pp is the *maximum* recoverable by any training-loop fix, which bounds A-1 (dropout desynchronisation) and B-1 (dead `batch_size`, real batch is t_max=5) from above. (b) **Our best existing RL configuration, A3CAD+SMOTE at 0.7905 ± 0.0127, is already within 1.0pp of the supervised ceiling** — most of the 2.2pp optimiser headroom has already been captured by data-side work, so the realistic remaining RL gain is under 1pp. (c) The 4.1pp remainder is not an optimisation problem, so feature-selection and training-loop work cannot reach 0.8413; this corroborates the representation ceiling (Decision 45) and the within-class covariate shift (Decisions 44, 64) as the operative causes. **Two supporting observations.** DMNN+CE reaches **0.9981 train accuracy** — the network fits the training distribution essentially perfectly and still scores 0.8001 on KDDTest+, which is the definition of a distribution-shift ceiling rather than an underfitting or capacity problem. And **LightGBM (0.7051) is markedly WORSE than the neural net**, reversing the usual tabular-data ordering and adding a third independent model family to Decision 45's evidence. **Process note:** the script's own built-in verdict logic printed `H_rl` because it compared 0.8001 against a hardcoded 0.80 threshold — a knife-edge call on an arbitrary constant that overstated the conclusion by a factor of ~3. The threshold logic has been replaced in the script with the decomposition above so it cannot mislead a future reader. This is logged rather than quietly corrected because the lesson — never let a pre-registered binary threshold stand in for reading the actual numbers — is the more useful artifact. |
| 73 | **The gap decomposition does NOT generalise - each dataset fails by a different mechanism, and on AWID our RL model is already the best detector measured** (2026-07-31) | I.1: Decision 72's diagnostic repeated on UNSW-official (60 epochs) and AWID (15 epochs; train accuracy reaches 0.998 after one epoch on 1.8M rows). This is the supervisor's question 3 - *is the lag consistent across datasets, which would implicate the implementation?* - in its strongest available form. **The answer is no, and that is the more informative outcome.** **UNSW-official**: our 0.7127 -> DMNN+CE **0.7461** -> paper 0.9034, i.e. **18% optimiser / 82% not**, more data-side than NSL-KDD. The decisive number is not the test score but the **train** score: **0.8244**. A strictly stronger optimiser, 60 epochs, and the network cannot fit the training set - against **0.9981** on NSL-KDD. So the two datasets fail by opposite mechanisms: NSL-KDD fits its training distribution perfectly and loses ~20pp to covariate shift; UNSW-official never separates the classes at all. Per-class recall locates it - Analysis 0.006, Backdoors 0.065, DoS 0.081 supervised, and DoS has 4089 test rows, so this is not class imbalance. This independently corroborates Decision 60: the paper's one-hot IP encoding supplies separability our feature set does not have. **AWID**: the script's accuracy-anchored decomposition returned 68% optimiser / 32% not - **and that reading is invalid, by this project's own Decision 46.** AWID's trivial all-Normal baseline (0.9221) outranks our working detector (0.9125) on weighted accuracy, so ranking candidates by accuracy is exactly the error Decision 46 documented. **Re-anchored on macro-recall the ordering inverts: A3CAD no-FS class-balanced 0.6201 > LightGBM 0.6009 > DMNN class-weighted CE 0.4941 > DMNN cross-entropy 0.2511 (which collapses to 2 of 4 classes).** Our RL model detects more attacks than a strictly stronger optimiser on the same architecture AND than gradient boosting on the same features. **On AWID there is no optimiser headroom to recover - it is already negative.** The script has been corrected to print the macro-recall decomposition alongside the accuracy one and to say plainly that accuracy is not a valid basis on this dataset; the erroneous first reading is recorded here rather than silently replaced, because it is the *second* time in two days that a hardcoded metric choice inside this script produced a confident wrong answer (Decision 72 was the first). **Consequences.** (a) The reproduction gap has no single cause: covariate shift on NSL-KDD, representation insufficiency on UNSW-official, metric invalidity on AWID. Any write-up claiming one explanation for all three is wrong. (b) **The cross-dataset consistency test comes back negative, which argues against a shared implementation defect** - a common bug would produce a common signature, and these three signatures have nothing in common. (c) LightGBM sits *below* the neural net on both NSL-KDD (0.7051 vs 0.8001) and UNSW-official (0.6911 vs 0.7461) and *above* it on AWID, so the tabular-data ordering itself is dataset-dependent here. |
| 74 | **Audit finding B-3 refuted: giving IA3C's actor more capacity makes it WORSE** (2026-07-31) | I.4. The audit argued IA3C's actor destroys per-feature information twice over - one shared `Linear(1,64)` for every feature's value, so feature identity enters only as an additive constant, then a mean-pool of all 122 feature tokens into a single 64-dim vector before the classifier head - and that this fits IA3C's symptoms (largest NSL-KDD gap, macro-recall 0.258 on UNSW). `AttentionActorV2` removes both: per-feature scale and offset, attention-weighted pooling by a learned query. **Result: 0.7121 / 0.6653 against the faithful actor's 0.7411 / 0.6923 - 2.90pp accuracy and 2.70pp F1 WORSE.** Macro-recall falls 0.5017 -> 0.4635; both versions predict 3 of 5 classes and both score exactly 0.000 on R2L and U2R, so the extra capacity did not buy a single minority-class detection. Runtime rose from ~90 min to 250.8 min for a worse model. **Caveat: n=1.** `ia3c.py` has no `--seed`, and at 250 min a seed set is not affordable; the effect is larger than any seed spread observed for A3CAD (sd 0.0044) but IA3C's own run-to-run spread is unmeasured, so this is directional, not a p-value. **Why this matters more than the number.** B-3 was the last of the three audit findings that could plausibly have explained a model-specific gap, and it joins A-1 and B-1 in failing. The DMNN ceiling of 0.8001 (Decision 72) did NOT bound IA3C, because that measurement was of a different architecture - so this was a genuinely open question and it has now been closed by measurement rather than by argument. **IA3C's gap is not an actor-capacity defect.** Consistent with Decisions 36-38: what is fragile about IA3C is its optimisation stability across a narrow, unstated (gamma, beta) region, not the expressiveness of its network. Labelled reproduction+ and kept in the codebase behind `--actor_arch perfeature` as a documented negative result. |
| 75 | **All three audit findings are now measured, and none of them was costing accuracy - the implementation-defect hypothesis is closed empirically** (2026-07-31) | I.2/I.3, completing the programme Decision 72 scoped. **A-1 (dropout desynchronisation), n=5: SIGNIFICANTLY WORSE.** 0.7648 +/- 0.0073 against the faithful 0.7782 +/- 0.0044, **-1.34pp, p=0.018** (F1 -0.99pp, p=0.263). The audit called this the single most suspicious asymmetry in the codebase - A3CAD is the only one of the four models with dropout and the only one that never calls `.eval()` during rollout, while DQL, which does, is the one that reproduces to +0.08pp. The theoretical defect is real: the action is chosen under one dropout mask and its log-probability differentiated under another, so the gradient scores an action the policy did not select. **But removing it hurts.** The audit's own third listed consequence predicted the direction without recognising it - the dropout-perturbed argmax is undocumented exploration on top of the entropy term, and eval() mode deletes that exploration. Faithful behaviour retained; `--rollout_eval` kept as a documented negative result. **B-1 (`t_max`, the batch that actually exists), n=3: NULL on quality, 2.1x FASTER.** `--batch_size` was inert in all 98 logged runs and the real gradient batch was `t_max`=5. At `t_max`=32 - the value every config falsely claimed - the result is **0.7784 +/- 0.0093 vs 0.7782 +/- 0.0044, +0.02pp, p=0.979** (F1 +0.29pp, p=0.763), at **9.8 min/run against 20.8**. So the dead parameter cost nothing in accuracy and, had it worked, would have halved training time for free. Recommended for future sweeps on that basis alone, and flagged as reproduction+ if used for a reported number. **Process finding, and the reason the seed rule exists.** The n=1 probe read `t_max`=32 at **-0.50pp** and would have been written up as a small regression. At n=3 it is **+0.02pp**. A single seed on a 0.44pp-sd quantity produced a confident wrong sign, and PHASE_I_PLAN.md's escalate-if-it-exceeds-one-sd rule is what caught it. This is the fourth time in this project a single-run result has been overturned by replication (Phase C's 0.7987, D.3's 0.7721, the 0.8013 ensemble, now this). **The joint conclusion across Decisions 72, 74 and 75.** Three independent implementation defects were found by line-by-line audit, all three are real as code, and all three measure at or below zero when fixed: A-1 -1.34pp (p=0.018), B-1 +0.02pp (p=0.979), B-3 -2.90pp. Together with the DQL control at +0.08pp, the supervised ceiling of 0.8001 on the identical architecture, and three datasets failing by three unrelated mechanisms (Decision 73), **the hypothesis that the reproduction gap is caused by defects in our implementation is closed by measurement, not by argument.** |
| 76 | **PARTIAL RETRACTION of the UNSW "label oracle" claim (Decisions 60/61): the 98.3% purity figure was never base-rate adjusted, and direct measurement does not support it** (2026-07-31) | J.0. Appendix B listed "a UNSW variant *with* IP features, to confirm the oracle quantitatively rather than by inference" as an open item. Run at last, it **contradicts our own claim**. **The controlled A/B** (`ip_feature_test.py`, RandomForest, 600k raw rows, identical split, the ONLY difference being whether srcip/dstip are one-hot encoded): arm A no-IP **0.9910**, arm B +IP **0.9914**, arm C IP-only **0.9797**. **Adding the paper's address features is worth +0.05pp.** **The arithmetic behind the original claim was right and its presentation was wrong.** An IP-only lookup does score ~98% - but the trivial all-Normal baseline on those rows is **0.9630**, so 98% purity is **+1.71pp over predicting Normal for everything**. We quoted a number that sounds like near-perfect prediction and is in fact almost entirely the base rate. `ip_purity_check.py` was written to settle it with measures that ARE base-rate adjusted: Cramer's V **0.4664**, normalised mutual information **0.7606**, and - the decisive view - restricted to the 22,215 non-Normal rows, where no base-rate artefact can survive, the address pair reaches purity **0.6003 against a 0.3386 majority-attack base rate, +26.2pp**. **So the honest conclusion is a moderate confound, not a label oracle.** Host identity does carry real information about *which* attack (+26.2pp among attacks), which is a legitimate methodological criticism and remains worth stating. It does not carry enough to manufacture the paper's result, and one-hot encoding it on top of the full feature set changes nothing measurable. **Every document asserting "98.3%-pure label oracle" as the explanation for the UNSW gap is corrected** - REPORT.md SS7 and its executive summary, RESULTS_TABLE.md, PROGRESS_REPORT.md, SESSION_STATE.md. **One caveat on the caveat, stated so this is not oversold in the other direction.** Arms A and B both sit at 0.991, so the design has no headroom to reveal an oracle effect even if one existed; and these raw part files are 96.3% Normal, unlike the official split's 44.94%. The measurement is nonetheless the best available, because srcip/dstip exist *only* in the raw files. **What replaces the discarded explanation, and it is better evidenced.** RandomForest reaches **0.9910 on a random split of the raw part files** while the supervised ceiling on the **official** split is **0.7461** (Decision 73) - a ~24pp difference attributable to the split alone. Dong reports 0.9034-0.9251 on UNSW. **The paper's numbers are far more consistent with a random split of the raw part files than with the official train/test partition**, even though its stated sample counts match the official one. That is now the leading hypothesis for the UNSW gap and it is directly testable. **Process note.** This is the second claim in this project reached by inference and overturned when finally measured (Decision 50 was the first, on oversampling). Both were ours, both were confident, and both were listed as open items that we nearly did not run. The pattern is specific: an analytical argument produces a striking statistic, the statistic is quoted without the baseline it must be read against, and it propagates into four documents before anyone computes the control. |
| 77 | **Audit finding B-2 measured: our reading of Eq. 2's ambiguous n_t is the better one** (2026-07-31) | J.1, the last untested audit finding. Eq. 2 weights the squared advantage by log(n_t + 1) and defines n_t only as "the number of steps per iteration". Our reading makes n_t the index *within* the current t_max window, so the 5th transition is weighted log6/log2 = 2.6x the 1st and the pattern **resets every 5 steps** - weighting by position in an arbitrary window has no obvious justification, which is why the audit flagged it. The equally plausible reading is the **global update counter**, giving one near-constant weight per window that grows slowly over training: a completely different schedule. **Result: the alternative is significantly worse. 0.7577 +/- 0.0080 vs 0.7782 +/- 0.0044, -2.05pp, p=0.028; F1 0.7107 +/- 0.0064 vs 0.7393 +/- 0.0098, -2.85pp, p=0.018** (n=3 each, Welch). Implemented behind `--step_weight global` and verified live before the runs - a smoke fit changed the loss from 0.269 to 0.657, so the flag genuinely alters the objective rather than silently doing nothing. **This completes the audit programme: all four findings are now measured.** A-1 -1.34pp (p=0.018), B-1 +0.02pp (p=0.979), B-2 -2.05pp (p=0.028), B-3 -2.90pp. Every one is a real ambiguity or defect in the code; **not one of them was costing accuracy, and three of the four are actively worse when "fixed".** For B-2 specifically the finding is positive rather than merely null: where the paper is ambiguous, the reading this project chose months ago outperforms the alternative, which is weak evidence that it is the intended one. |
| 78 | **The UNSW gap is substantially the evaluation SPLIT - measured on identical rows, features and model** (2026-07-31) | `split_hypothesis.py`, testing the hypothesis that replaced the retracted label oracle (Decision 76). The earlier comparison - RandomForest 0.9910 on raw part files vs a 0.7461 supervised ceiling on the official partition - confounded rows, class mixture and feature construction all at once. This isolates the split: same 257,673 rows, same 196 features, same RandomForest, changing **only** the partition. **A official partition 0.7547. B identical rows pooled and re-split at random 80/20: 0.8295. +7.5pp from the split alone.** Macro-recall 0.4890 -> 0.5306; Normal recall 0.76 -> 0.95. **Interpretation, stated carefully.** The official partition costs ~7.5pp on identical data, which is roughly half the ~15pp between our 0.7547 and Dong's 0.9034 - so the split is a large and now-measured contributor, but **it does not close the gap by itself**. A random re-split of the official rows reaches 0.8295, still 7pp below the paper. What *does* exceed the paper's range is the raw part files, where RandomForest reaches 0.9910 (Decision 76) - those are 96.3% Normal against the official split's 44.94%, a far easier problem. **The most consistent single account of Dong's 0.9034-0.9251 is therefore a random split of the raw part files rather than the official partition**, even though the paper quotes the official partition's sample counts. That remains an inference about what the paper did, and is labelled as one - but unlike the oracle claim it now rests on two measurements rather than on an unadjusted statistic. **Also worth recording:** RandomForest on the official split (0.7547) beats the DMNN supervised ceiling there (0.7461) and LightGBM (0.6911), and every one of them beats our A3CAD (0.7127) - the same ordering as NSL-KDD, where no model of any family escapes a narrow band. Analysis 0.01, Backdoors 0.09, DoS 0.10 recall under a RandomForest on the official split confirms Decision 73's finding that these classes are not separable in this feature space, not merely under-sampled. |
| 79 | **DIAGNOSIS OF THE COLLAPSES: there are two unrelated failures, we had been calling both "collapse", and neither is caused by class imbalance on its own** (2026-07-31) | `collapse_diagnostic.py` and `collapse_unsw_probe.py`. The standing explanation - "extreme imbalance plus a class-blind +1/0 reward" - was an argument, never a measurement, and it turns out to be wrong in both halves. **First, the class distributions already refute a single cause: AWID trains at 90.96% majority, UNSW-official at 31.94%, and both are described in our own results table as collapsing.** **(a) UNSW is NOT a collapse to the majority class.** All five checkpoints were probed directly (free - they are in `_runs/`). **Every seed, healthy and failed alike, ends saturated: policy entropy 0.0035-0.0143 against a maximum of ln 10 = 2.3026, mean max-probability 0.994-0.998.** Saturation is therefore universal and cannot be what separates the modes; nor is a flat critic, since the failed runs have *higher* value spread (0.349 vs 0.272). What actually differs is **one class pair**: healthy seeds predict Generic at 0.184-0.217 against its true 0.229 share, the two failed seeds predict it at **exactly 0.000**. Tracing it, of 18,871 true Generic rows healthy seed 2 recovers **80.2%** while failed seed 5 sends **99.3% of them to Exploits**. Generic is 22.9% of the test set, which accounts for essentially the whole 27pp between the two modes. **So this is a bifurcation on Generic-vs-Exploits under a policy that has already gone deterministic - a premature-convergence failure, not majority-class capture.** With greedy action selection and beta=0.01 there is no exploration left by epoch 10 to escape whichever basin the run fell into. Our results table's "collapsed" label for UNSW is imprecise and is corrected. **(b) Class imbalance alone does NOT cause collapse - measured, and it is a negative result.** Holding NSL-KDD's features, model and protocol fixed and varying ONLY the training majority fraction by thinning attack rows: at 0.5346 / 0.70 / 0.80 / 0.90 / **0.95** majority, A3CAD predicts **5 / 4 / 4 / 3 / 4** of 5 classes and scores 0.7500 / 0.7393 / 0.7808 / 0.7343 / **0.7019**. **Even at 95% majority - above AWID's 90.96% - there is no collapse**, and accuracy stays far above the 0.4308 trivial baseline. Nor is the degenerate policy ever reward-optimal: the trained policy earns **0.9924-0.9972** under the paper's +1/0 reward on the mixture it optimises, against 0.5346-0.9500 for always-Normal. The majority fixed point is not attractive when the classes are separable. **(c) The RL objective IS more fragile than cross-entropy, but only mildly.** At every imbalance level the same DMNN trained with plain cross-entropy holds **5/5** classes and class-weighted CE holds **5/5**, while A3CAD drops to 3-4. So the actor-critic loss degrades faster under imbalance - a real and reportable difference - but the effect is a couple of classes' recall, not degeneracy. **(d) What AWID actually needs, then, is imbalance PLUS distribution shift.** On AWID the same DMNN reaches **0.9995 training accuracy** and still predicts only 2 of 4 classes on test with macro-recall 0.2511 (Decision 73) - it fits the training distribution essentially perfectly and loses the minority classes only at test time. That is Decision 64's within-class covariate shift, where Impersonation goes from 1.000 recall in-distribution to 0.066 on test with 92.9% of it landing in Injection. **Neither ingredient is sufficient alone: NSL-KDD at 95% majority does not collapse, and AWID's own training distribution is learned perfectly. AWID fails because the shifted minority rows land inside the majority region at test time, and at 92% Normal nothing in the weighted metrics registers it.** Class-weighted cross-entropy partially rescues it (2/4 -> 4/4 classes, macro-recall 0.2511 -> 0.4941), which is consistent: reweighting cannot undo the shift but does stop the majority prior from swallowing what remains. **Consequence for the write-up.** "Collapse" has been used for three different things in this project - majority-class capture on AWID, a class-pair bifurcation on UNSW, and IA3C's genuine all-Normal degeneracy. They have different causes and different remedies, and the single word obscured that for weeks. |
| 80 | **CORRECTION to Decision 73 and section 6.3: UNSW is NOT underfitting. 47.9% of its training rows are duplicates, and the achievable ceiling is 0.9075, not 1.0** (2026-08-06) | `unsw_fit_diagnostic.py`, prompted by the question of whether overfitting rather than underfitting explains UNSW. Decision 73 read the DMNN's 0.8244 training accuracy as "cannot fit even in-distribution" and called it representation insufficiency. That reading was wrong, and the correct one is neither over- nor underfitting. **(a) The data imposes a hard ceiling.** Grouping exactly-equal feature vectors - no model involved - **175,341 UNSW training rows collapse to 100,997 distinct vectors, with 47.9% of rows sitting in multi-row groups that disagree on the label.** The best accuracy ANY function of these features can reach on the training set is **0.9075**. Against that, the observed 0.8244 is **90.8% of what is fittable**, not 82% of a notional 1.0. **The control makes this decisive: the identical measurement gives NSL-KDD a ceiling of 0.9999 with 0.0% duplicate rows, and AWID 1.0000 with 0.0%.** The same network reaches 0.9981 on NSL-KDD - 99.8% of its ceiling. So the three datasets are not comparable on raw training accuracy at all, and Decision 73's cross-dataset table was comparing a number against different ceilings without saying so. **(b) It is not overfitting either.** A capacity sweep at 0.25x / 1x / 4x width gives train 0.8009 / 0.8169 / 0.8199 and test 0.7393 / 0.7215 / 0.7449. **A sixteenfold capacity increase buys +1.9pp train and +0.6pp test**, and the train-test gap does not widen monotonically (0.062 / 0.095 / 0.075). Capacity is not the binding constraint in either direction. For scale, the UNSW train-test gap is **7.5-9.5pp against NSL-KDD's 19.8pp** - the dataset where we do *not* claim overfitting has by far the larger gap. **(c) The two halves disagree symmetrically.** Training on the official TEST half and scoring on the TRAIN half gives **0.7428** - statistically indistinguishable from the forward direction's 0.7215-0.7461. **Poor transfer in BOTH directions is distribution mismatch, not a fitting failure of either half.** Note also that the test half is markedly *easier to fit* (0.8705 vs 0.8169) despite being 47% the size, consistent with its different composition. **(d) Leakage is real but small.** 1,291 of 82,332 test rows (1.6%) appear verbatim in training; **473 of those carry a DIFFERENT label** and are unlearnable by construction. Too small to matter for the headline numbers, but it is contamination and it is now on the record. **What this changes.** Section 6.3's "cannot fit even in-distribution" and "the features do not separate the classes" overstate the case and are corrected: the features separate the classes about as well as duplicate-ridden data permits. Combined with the quota-built partition and its 1.41x prior shift on Normal (Decision 81), the UNSW story is now entirely data-side and entirely characterised - and none of it is about A3CAD, which is why the DQL control fails identically. **Method note: 47.9% duplicate rows should have been checked before any modelling conclusion was drawn about this dataset. It costs seconds and it invalidates a comparison that stood for two decisions.** |
| 81 | **The paper's UNSW description is internally contradictory, and that resolves the whole UNSW puzzle** (2026-08-06) | Checked directly against the files. **`UNSW_NB15_training-set.csv` and `UNSW_NB15_testing-set.csv` have 45 columns and contain NO srcip or dstip.** Those two fields exist only in the raw part files (`UNSW-NB15_1..4.csv`, 49 columns). **So the paper cannot have done both of the things it says it did.** It quotes the official partition's sample counts (175,341 / 82,332), and it states *"We transform srcip, dstip, proto, state and service features by one-hot coding."* **Those two statements are mutually exclusive.** Either it used the official partition and could not have encoded IP addresses, or it used the raw part files and needed a split of its own devising - in which case the quoted counts are not the data it ran on. **The second reading is the one the measurements support.** RandomForest reaches **0.9910** on a random split of the raw files against **0.7547** on the official partition (Decision 78), and Dong reports **0.9034-0.9251** - which sits with the raw files, not the partition. Decision 78 already concluded that from difficulty alone; this makes it a documentary finding rather than an inference from accuracy, because the IP-encoding sentence is only *possible* on the raw files. **Consequence for our own setup, and it is not a choice we can reverse.** Our `unsw_official` pipeline reads the 45-column partition files, so "we drop srcip/dstip" is not a decision there at all - the columns are absent. The drop was a real choice only in the raw-file pipeline, made on leakage grounds (Decision 60), questioned by Decision 61, and finally measured at **+0.05pp** by Decision 76. So the feature that the paper's method section makes so much of is worth essentially nothing, and the discrepancy that actually matters is the partition. **Recommendation for the write-up: report both protocols, and do not swap.** The official partition stays the faithful headline - it is the standard benchmark, and it is what the paper's stated counts describe. A raw-files random split is added as a clearly-labelled variant, because it is the only configuration consistent with the paper's own feature description. Silently moving to the easier protocol because it produces better numbers is precisely the protocol-shopping this report criticises elsewhere (Decision 44, section 6.1), and would be indefensible. |
| 82 | **RETRACTION of Decision 78's "the paper used the raw part files" - I made the base-rate error a THIRD time, and the raw-split leakage worry was also wrong** (2026-08-06) | `raw_split_check.py`, run to check whether building our own split from the raw files (so srcip/dstip become available) is sound. It answered a different and more useful question. **(a) The leakage worry was wrong.** Raw files are **15.2% duplicate rows**, far *below* the official partition's 47.9%. Under a random 80/20, 14.0% of test rows appear verbatim in training - but accuracy on those memorisable rows is **0.9636, LOWER than the 0.9948 on unseen rows.** Duplicated rows are the label-ambiguous ones, so they are harder, not easier. **The 0.99 on raw files is genuine, not memorisation.** **(b) But it is also nearly meaningless, and this retracts Decision 78.** The raw files are 96.3% Normal, so the trivial baseline there is **0.9630** and RandomForest's 0.9904 is **+2.7pp over doing nothing** - against **+30.5pp** for the same forest on the official partition. **Expressed as margin over trivial, every one of Dong's published UNSW numbers falls BELOW the raw-file baseline: DQL -13.3pp, DRL-IDS -10.4pp, IA3C -9.6pp, A3CAD -6.0pp, A3CAD+HGSO -3.8pp.** No paper reports a result worse than a do-nothing classifier. **So the paper did NOT use the raw part files at their natural class balance**, and Decision 78's "most consistent single account" is retracted. On the official partition the same numbers are +38 to +48pp over trivial, which is where a published result should sit. **(c) The error is the same one, for the third time.** Decision 78 compared 0.9910 on raw files against 0.7547 on the partition and concluded the paper's 0.9034-0.9251 "fits the raw files better" - **comparing raw accuracies across protocols with wildly different class balance, exactly the mistake Decision 76 caught in the 98.3%-purity claim and Decision 73 caught in the AWID accuracy anchoring.** Three occurrences now, all mine, all the same shape: a number quoted without the baseline it must be read against. The countermeasure is now a rule rather than a resolution - **no accuracy figure enters this project's documents without its trivial baseline beside it.** **(d) What actually survives, and it is the sharpest UNSW finding yet.** Macro-recall is **0.4890 / 0.5306 / 0.5171** on the official partition, a random re-split of the same rows, and the raw files respectively. **The 24pp accuracy spread across those three protocols is almost entirely the class balance moving; detection is essentially constant.** So the protocol question, which has occupied several decisions, barely matters for how well anything actually detects attacks - and the paper's UNSW advantage over us cannot be a protocol artefact alone. Decision 81's documentary contradiction (the partition files have no srcip/dstip, so the paper cannot have done both things it says) stands and is unaffected. **Where the remaining ~7pp comes from - Dong's 0.9034 against 0.8295 for a strong classical model on a re-split of the same rows - is now genuinely open.** |
| 83 | **Structural fix for the recurring base-rate error: run_logger now records the trivial baseline and macro-recall for every run** (2026-08-06) | Decisions 73, 76 and 82 were withdrawn for the same reason - an accuracy compared across datasets whose class balances differ. On AWID a do-nothing classifier scores **0.9221**; on the raw UNSW files **0.9630**. The failure recurred three times *while being understood each time*, so a resolution to be careful is demonstrably insufficient and the fix has to be structural. ** now computes  and  from y_true/y_pred and writes both to **, and prints the margin over trivial after every run. Fields are appended after the existing columns so all 112 historical rows still parse; when predictions are absent the fields are left **blank rather than guessed**.  gains four checks, including that a degenerate all-majority model and a perfect one - identical on trivial baseline - are separated by macro-recall 0.50 vs 1.00, which is exactly the distinction all three retracted claims missed. **Also adopted as an editorial rule**: no accuracy enters this project's documents without its trivial baseline beside it. REPORT.md and RESULTS_TABLE.md now state that rule in their front matter, so a reader can hold the document to it. |
| 84 | **AWID diagnosed: not label shift but a severe per-class FEATURE shift between two separate captures, and the three classes fail for three different reasons** (2026-08-06) | `awid_diagnostic.py`. AWID's train and test files are distinct captures, and the failure had never been characterised beyond "within-class covariate shift" (Decision 64). **(a) Label shift is ruled out.** Total variation distance between the two halves' class distributions is **0.0204**, against UNSW-official's 0.1311. The prior barely moves (Normal 90.96% -> 92.21%), so the UNSW mechanism does not apply here at all. **(b) The shift is in the FEATURES, and it is wildly class-specific.** Centroid distance between captures, in units of the training feature's own standard deviation: Normal 0.345 mean / 6.4 max, Impersonation 0.303 / 5.8, Flooding 0.593 / 5.9, and **Injection 1.586 mean with a maximum of 45.3 standard deviations on a single feature**. Two features (f0, f13) move ~6 sd in *every* class, which is a capture-level offset rather than anything about the attacks. **(c) Nearest-training-neighbour: the three classes are in completely different situations.** For sampled test rows, is the nearest *training* row the same class? **Normal 100.0%, Impersonation 1.6%, Injection 0.0%, Flooding 31.4%** - 98% of test Impersonation rows and 100% of test Injection rows sit nearer to a Normal training row than to any same-class one. 1-NN overall scores 0.9230 against a 0.9180 trivial baseline, i.e. **+0.5pp**. **(d) But "1-NN fails" does NOT mean "impossible", and the script's own wording overstated this.** LightGBM recovers Impersonation at **0.843** and our class-balanced A3CAD at **0.846**, despite 1-NN managing 1.6%. Local indistinguishability is not global inseparability. The three classes therefore fail for three different reasons: **Impersonation is locally invisible but globally separable** - models that avoid degenerating do recover it, so its 0.000 in the faithful configs is an optimisation failure, not a data limit; **Injection is genuinely near-unrecoverable** (45 sd shift, LightGBM 0.072, our best 0.149); **Flooding is intermediate** (1-NN 31.4%, ours 0.536). **(e) The captures disagree symmetrically.** RandomForest train->test 0.9566 (+3.5pp over trivial, macro-recall 0.6193); test->train 0.9540 (+4.5pp, macro-recall 0.5772). Neither half is 'the unrepresentative one'. **(f) Documentation error found and fixed.** REPORT.md and RESULTS_TABLE.md both described the 0.846 recall as **Injection**; checked against the saved predictions it is **Impersonation** (Normal 0.949 / Impersonation 0.846 / Injection 0.149 / Flooding 0.536). The error made AWID look better than it is, since Injection is the class that actually fails. Corrected in both. **Bottom line for the write-up.** The paper's whole AWID result spans **7.0pp** over trivial (0.9221 -> 0.9921); by comparison NSL-KDD spans 41.1pp. Our class-balanced A3CAD sits 1.0pp *below* trivial on accuracy while achieving **macro-recall 0.6201, the best of any model measured on this dataset** - ahead of RandomForest's 0.6193 and LightGBM's 0.6009. On AWID we are not behind; the metric the paper reports simply cannot express that. |
| 85 | **Per-epoch training telemetry: every metric that matters is now recorded during training, not reconstructed afterwards** (2026-08-06) | For most of this project the only per-epoch record was `avg_loss` - the single number that reveals neither saturation nor collapse. Two failures went undiagnosed for weeks as a direct result. **A3CAD's UNSW bimodality** turned out to be every policy saturating to entropy ~0.004 of a possible 2.303 (Decision 79) while the loss curve looked healthy throughout. **AWID's majority-class capture** is visible immediately in the reward signal - a class-blind +1/0 reward pays 0.92 for predicting Normal forever - but the reward was never logged. Both were eventually found by probing saved checkpoints *after* the fact, which only works if a checkpoint survives and can never show WHEN the divergence began. **New `train_metrics.py`** records, per epoch, averaged across all workers and steps: **reward**, **policy entropy** (in nats and as a fraction of ln n_classes, so it is comparable across datasets), **mean max-probability** (saturation), **actor and critic loss separately**, **mean |advantage|**, **critic mean and spread** (a state-independent V(s) makes the advantage pure noise), and **pre-clip gradient norm**. Every quantity is already computed inside the worker's existing forward/backward pass, so the cost is a few float adds under the same lock the gradient push already takes; accumulation is sums-and-counts, so memory is constant. Wired into **A3CAD, A3CADSelect and IA3C**, printed each epoch, and written to **`epoch_metrics.csv` in every run snapshot** by `run_logger`, so a run's trajectory is preserved rather than only its final score. Four invariant tests cover step-weighted averaging, reset between epochs, one history row per epoch, and that every declared field is populated. **Together with Decision 83 this closes the project's two recurring blind spots**: results were being recorded without the baseline needed to interpret them, and training was being recorded without the trajectory needed to diagnose it. Both are now automatic rather than remembered. |
| 86 | **The telemetry was only half-stored, and checking exposed a latent bug that had made every recent checkpoint unloadable** (2026-08-06) | Follow-up to Decision 85, prompted by the question "are these actually stored?". They were not, in three of five cases. **(a) Only `a3cad.py` and `ia3c.py` passed `history` to `run_logger`.** `d_experiment.py`, `select_experiment.py` and `holdout_train.py` printed the telemetry and discarded it - **including `select_experiment.py`, the runner the planned entropy sweep uses**, so the sweep would have printed exactly the measurement it needed and thrown it away. All three now persist it. **(b) `A3CAD.save()` did not store the history either**, so `load()` returned a model whose trajectory was gone - the same forensic dead end that made the UNSW saturation take weeks to find. Now saved and restored. **(c) A latent regression, found only because (b) forced the first checkpoint round-trip since 2026-07-31.** The audit B-1 fix added `effective_batch` to the config *record* written by `save()`; `load()` does `cls(**cfg)`, so **every checkpoint written after that commit raised `TypeError: unexpected keyword argument 'effective_batch'` and could not be loaded at all.** It went unnoticed for days because nothing in the workflow loads a checkpoint - `collapse_unsw_probe.py` happened to read July-29 checkpoints, which predate it. `load()` now filters the saved config to the constructor's own signature and reports what it dropped, so extending the record can never break loading again. **Affected: every A3CAD checkpoint from the I.2/I.3/J.1 runs.** The results are unaffected (metrics were computed before saving and are in `results_log.csv`), but those checkpoints could not have been re-analysed. **(d) New `run_logger.read_history(run_dir)`** returns a run's per-epoch trajectory, and returns `[]` for runs predating the telemetry so callers need not special-case them. **Three new invariant tests**, the important one being an **AST check that every model runner passes `history=` to `log_run`** - guarding the class of omission rather than the three instances, exactly as the inert-parameter test does for worker signatures. A fourth asserts a checkpoint round-trips, which would have caught (c) the day it was introduced. 33 tests pass. |
| 87 | **results_log.csv was silently misaligned for 20 runs -- the header never grew when two columns were added** (2026-08-10) | Found while checking on the Phase K chain, because every run printed "no y_true/y_pred supplied". Two defects, both mine, both from Decision 83. **(a) The header was stale.** `writeheader()` fires only when the file does not exist, so adding `trivial` and `macro_recall` to `MASTER_LOG_FIELDS` changed the ROW layout from 12 fields to 14 while leaving the 12-column header in place. Every row written afterwards parsed **shifted by two**: `config_json` read the (blank) trivial value, `notes` read macro_recall, `run_dir` read the config JSON, and the real notes and run_dir fell into an unnamed overflow key. **20 rows affected**, including all 12 Phase-K runs and ~21 h of compute. **No data was lost** - the rows were complete, only the header was wrong - and the file has been repaired in place with a timestamped backup: 112 legacy rows padded with two blanks, 20 realigned. `run_logger` now migrates its own header when fields are added, and warns rather than guessing if columns were reordered or removed. **(b) `score()` never returned `y_true`.** `_baseline_and_macro` needs both arrays, and every model returned only `y_pred`, so the trivial baseline and macro-recall that Decision 83 exists to record were **blank on every real run** while passing their unit tests, which supplied both. Added to `score()` in all four models. **The lesson is narrow and worth stating: both guards were tested with synthetic inputs and neither was tested against a real run.** A test that constructs its own inputs cannot catch a producer that never supplies them. |
| 88 | **Majority undersampling is the best AWID result in this project, and the entropy diagnosis of Decision 79 is CONFIRMED** (2026-08-10) | Phase K1/K2, from the supervisor's suggestions. Read on macro-recall throughout; AWID accuracy is invalid (trivial 0.9221). **(a) AWID, keeping only 20% of Normal: macro-recall 0.7070 against the previous best of 0.6201**, with **Impersonation recall 1.000** (0.846 before) and Flooding 0.814 (0.536). Injection stays at 0.063, exactly as Decision 84 predicted - it is the class with the 45-sd feature shift and is not recoverable by sampling. **But the curve is not monotonic**: 10% -> 0.3073, 20% -> 0.7070, 40% -> 0.2562, 70% -> 0.3243, all n=1. A jump that large between neighbouring settings is the known instability, not a smooth response, so 20% may be a lucky draw and needs seeds before it is reported as a result. **(b) NSL-KDD control behaves as predicted**: keeping 20%/50% of Normal gives 0.7891/0.7849 against the 0.7782 baseline - small gains, no dramatic effect, consistent with a dataset that does not degenerate. **(c) The entropy weight confirms Decision 79 exactly.** End-of-training policy entropy as a fraction of maximum: baseline **~0.002**, beta=0.05 **0.0352** (still saturates), beta=0.1 **0.8715**, beta=0.25 **0.9924**. Generic recall - the class the failed seeds lost entirely - goes 0.000 (collapsed) / 0.802 (healthy) to **0.937 at beta=0.1**. All three beta runs landed in the healthy mode; none collapsed. **The bifurcation was premature convergence, the entropy bonus was too weak to prevent it, and raising it fixes the mechanism.** This is the first prediction in this project derived from a diagnosis and then confirmed by the experiment it predicted. **(d) Learning-rate decay HURTS, and the trend is clean**: linear 0.7663, exp 0.9 0.7702, exp 0.97 0.7748, against the constant-rate baseline of 0.7782. Slower decay is uniformly better, converging back toward no decay at all - so the faithful constant is the right choice and the supervisor's items 1 and 2 are answered by the same sweep. **(e) 100 epochs on NSL-KDD gives 0.7362**, far below 10 epochs' 0.7783, continuing the trend that 30 epochs already showed (0.7624). More training is worse on this dataset, three points now. |
| 89 | **IA3C DIVERGES at the paper's 100 epochs, and Phase K4 was stopped on the strength of it** (2026-08-11) | K3's last run: IA3C on UNSW-official at 100 epochs with the corrected configuration scores **0.0736 against a trivial baseline of 0.4494**, macro-recall 0.1, one class predicted for every row. Far below chance, and far below its own 0.6328 at 30 epochs. **The telemetry built in Decisions 85-86 makes the mechanism unambiguous on its first real use.** Reward peaks at **epoch 3** (0.5269, entropy 0.184 of maximum), then the policy goes fully deterministic - entropy **0.000**, max-probability **1.000** - on a wrong class, and stays pinned there from roughly epoch 50 to 100. Without per-epoch recording this run would have reported "0.0736" and nothing else. It is the same premature-convergence mechanism as Decision 79, reached from a different direction and now visible as it happens. **Phase K4 stopped 0.9 h in.** It was AWID at 100 epochs: A3CAD (~28 h) then IA3C (~34 h), and K3 had already overrun its estimate by 2x, so the realistic cost was 100+ hours. Spending 34 of those watching IA3C repeat this failure on a dataset where it already sits exactly at trivial is not defensible, and "more epochs is worse" now has three NSL-KDD points (0.7783 / 0.7624 / 0.7362). **Replaced by K5 (~8 h)**: five seeds at AWID `normal_frac` 0.2 plus its neighbours 0.15 and 0.25, and five seeds at UNSW beta=0.1. Both convert an n=1 lead into something reportable - the AWID undersampling curve is non-monotone (0.3073 / 0.7070 / 0.2562 / 0.3243) so 20% may be a favourable draw, and the beta success criterion is *how many seeds lose the Generic class*, which needs five. **Choosing 8 hours of seeds over 100 hours of epochs is the same judgement this project has had to make repeatedly: replication of a real effect beats coverage of a question already answered.** |
| 90 | **The AWID undersampling headline did NOT survive replication - seventh claim in this project overturned by seeds** (2026-08-11) | K5a. `normal_frac` 0.2 gave macro-recall **0.7070 at n=1** and was flagged in Decision 88 as possibly a favourable draw. It was. **Five seeds: 0.7070, 0.6346, 0.3661, 0.6463, 0.6694 - mean 0.6047 +/- 0.1362**, against the previous best of 0.6201 (itself n=1). The mean is if anything slightly *below* what we already had, and **one seed in five collapses outright** (Impersonation 0.000). The neighbours confirm a noisy region rather than an optimum: 0.15 -> 0.3634, 0.25 -> 0.5259. **But a real and consistent effect sits inside the null result.** Undersampling recovers **Impersonation at ~1.000 in four of five seeds**, against 0.846 for class-balanced sampling - that part replicates. It simultaneously *loses* Injection (0.000-0.008 against 0.149), and the two cancel in the macro average. So it is a genuine trade between two classes, not a gain, and it is consistent with Decision 84: sampling cannot touch Injection, whose centroid moves 45 sd between captures. **Process note: this is the seventh claim of ours overturned by replication, and the first that was hedged correctly in advance.** Decision 88 stated plainly that the curve was non-monotone, that every point was n=1, and that 20% might be a lucky draw - and the seeds were run before the number entered the report as a result. The earlier six were published first and corrected afterwards. |
| 91 | **beta=0.1 eliminates the UNSW bifurcation: 0 of 5 seeds lose Generic, against 2 of 5, and the spread tightens 4.9x** (2026-08-11) | K5b, completing the test Decision 79 predicted. **Generic recall across five seeds: 0.937, 0.960, 0.960, 0.963, 0.905 - minimum 0.905, zero collapses.** The faithful beta=0.01 lost the class entirely on 2 of 5 seeds. Accuracy **0.7212 +/- 0.0277 against 0.6131 +/- 0.1361, +10.81pp**, and this is now the **best A3CAD result on UNSW-official**, ahead of the no-FS 0.7127 and approaching the supervised ceiling of 0.7461 and RandomForest's 0.7547. **What is and is not statistically established, stated precisely.** The mean difference is **p=0.1513** (Welch) and the collapse-count difference **p=0.444** (Fisher exact) - n=5 per arm cannot reach significance on a binary outcome, and the baseline's variance is so large that a 10.8pp mean shift does not clear it. **So the claim is not "the mean improved significantly"; it is that the bimodality is gone**: the standard deviation falls from 0.1361 to 0.0277, 4.9x tighter (Levene p=0.1357). **The mechanism, unlike the outcome, is confirmed directly rather than inferred.** End-of-training policy entropy goes from **~0.002 of maximum at beta=0.01 to 0.8715 at beta=0.1** - a measured quantity, not a statistical inference, and precisely the intervention Decision 79 predicted from having diagnosed the failure as premature convergence. **This is the one place in the project where a diagnosis produced a prediction and the prediction held.** Labelled reproduction+: beta is not stated in Dong 2024, so this is latitude within the specification rather than a deviation from it. |
| 92 | **Telemetry now covers every model x dataset cell, and the AWID figure shows the class-blind reward paying for collapse** (2026-08-12) | Phase L, 8/8 runs in 407.8 min: DQL and DRL-IDS on all three datasets and IA3C on NSL-KDD and AWID, each the first run of that model with per-epoch telemetry. DQL and DRL-IDS are not A3C-shaped and needed their own signals - DQL is value-based and has no policy entropy, so it records epsilon, Q mean/spread and TD error; DRL-IDS is PPO and records clip fraction and approximate KL, which reveal updates being truncated rather than followed in a way no loss curve does. `train_metrics` now counts per field so a metric a model never reports reads **NaN rather than 0.0** - important, because zero entropy IS the collapse signature and must not be indistinguishable from 'not measured'. **`plot_grid.py` writes 15 figures**: one per cell plus a cross-model comparison per dataset, with the x-axis normalised to fraction of training so DRL-IDS's 5 PPO updates and IA3C's 100 epochs share an axis. **The AWID comparison figure states this project's AWID argument as a picture.** DQL, IA3C and A3CAD all sit ON or above the majority-class reward line (0.9096) with entropy at or near zero for most of training - a class-blind +1/0 reward pays 0.91 for predicting Normal forever, and every model taking that reward saturates. **DRL-IDS is the visible exception**: its reward sits near 0.17 because its reward function is the asymmetric 4-case one, so it is never paid for the majority class - and it is the only faithful configuration that works there (4 of 4 classes). Argued in Decision 79; now shown. **One new result worth its own note: IA3C on NSL-KDD at 10 epochs scores exactly trivial (0.4308, 1 of 5 classes)**, where the 100-epoch run reaches 0.7411. Combined with Decision 89, where 100 epochs on UNSW *diverges* to 0.0736, IA3C's epoch requirement is **dataset-specific in opposite directions** - too few and it never leaves the majority class, too many and it locks onto a wrong one. |
| 93 | **The DQL CONTROL was never seeded and never replicated, and it swings 19.9pp on UNSW-official** (2026-08-12) | Phase L re-ran DQL on UNSW-official at the identical faithful configuration and got **0.5322 against the 0.7313 recorded on 2026-07-29**. Inspection: **`dql.py` had no seeding of any kind** - no `--seed`, no `torch.manual_seed`, no `np.random.seed` - so network initialisation and the epsilon-greedy action draw were both free. **Every DQL figure in this project is a single unseeded draw.** **This matters more than an ordinary variance finding, because DQL is the control.** The report's UNSW argument runs: *our fully-specified control also falls 9.8pp short, therefore the cause is data-side, not A3CAD*. That -9.8pp rests on one run of a quantity that apparently moves by 20pp. The conclusion may well survive - the alternative readings of 0.5322 and 0.7313 are both far below the paper's 0.8297 - but **the interval was never established and the claim is currently stated with more confidence than the evidence supports.** **Also unreplicated and now visible**: DRL-IDS AWID 0.9352 -> 0.9315 and NSL-KDD 0.7115 -> 0.7316 across the same kind of re-run. Those are small; UNSW is not. **Fixed and queued.** `dql.py` gains `--seed`, applied before the network is constructed, verified bit-reproducible across repeats and genuinely different across seeds, and recorded in the run config. Phase N runs five seeds on UNSW-official and **three on NSL-KDD - because the +0.08pp reproduction is the single most load-bearing number in the report and has never been replicated either**. **The lesson generalises past DQL.** This project imposed multi-seed discipline on A3CAD in Phase D.1 after its variance bit us, and never extended it to the three comparison models. A control that is not replicated is not a control. |
| 94 | **The raw-file UNSW protocol manufactures a paper-beating number from a WORSE detector - and what the IP columns are worth is not resolvable at n=1** (2026-08-13) | Phase M, task #23, 4/4 runs in 491 min. This is the only configuration in which the paper's stated feature list is possible, since the official partition files have 45 columns and no address fields (Decision 81). Trivial baseline here is **0.9455** against the official partition's 0.4494. **(a) The headline, and the sharpest statement of this project's central argument.** A3CAD with the paper's srcip/dstip encoding scores **0.9780 - beating Dong's 0.9034** - while its macro-recall falls to **0.3365** against ~0.49 on the official partition, and its margin over a do-nothing classifier collapses from +26.3pp to **+3.3pp**. **The protocol alone manufactures a number that beats the paper, from a detector that finds fewer attacks.** Previously demonstrated with a RandomForest probe; now with our own model. If the goal were to match the published figure we could report 0.9780 and stop, and it would be indefensible. **(b) Every model is worse at detection on this protocol.** Macro-recall across the four Phase M runs is 0.10-0.35, against ~0.49 on the official partition for the same models. The raw-file protocol is uniformly *less* informative despite uniformly higher accuracy. **(c) What the address columns are worth is NOT answered, and three measurements disagree on the sign.** A3CAD: **+2.20pp accuracy, +10.05pp macro-recall**. DQL: **-3.15pp accuracy, -25.39pp macro-recall**. RandomForest (Decision 76): **+0.05pp accuracy, -1.41pp macro-recall**. Three models, three different signs and magnitudes, **n=1 each** - and Decision 93 has just established that DQL alone swings 19.9pp between unseeded runs of an identical configuration. **These numbers cannot support a claim about the IP features in either direction.** The RandomForest estimate remains the most trustworthy of the three only because it is deterministic and seeded, not because it was replicated. **What this does and does not change.** Decision 76's retraction of the 'label oracle' stands - nothing here restores it. Decision 81's documentary contradiction stands, and is unaffected by any accuracy. What is now *additionally* clear is that the protocol question and the feature question are separable: **the protocol effect is large and consistent (accuracy up, detection down), while the feature effect is small and unresolved.** Reporting the A3CAD +10.05pp macro-recall as evidence for the IP features would repeat exactly the n=1 error that Decisions 88 and 90 already cost this project. |
| 95 | **THE +0.08pp REPRODUCTION IS RETRACTED AS A PRECISE CLAIM. The control survives; the precision does not. And DQL turns out to be bimodal on UNSW exactly as A3CAD is** (2026-08-13) | Phase N, 8/8 in 102.8 min - the first replication DQL has ever had. Three results, in ascending order of how much they change. **(a) NSL-KDD: the headline number was a lucky draw.** Three seeds give **0.7123 / 0.7522 / 0.7870 - mean 0.7505 +/- 0.0374, a 7.5pp range**. The reported 0.7723 was one draw near the top of that distribution, and "reproduces to **+0.08 percentage points**" - quoted in the report's opening paragraph, its executive summary, its conclusions and three other documents - **is not supportable**. Against the paper's 0.7715 the corrected figure is **-2.10pp**. **But the control ITSELF survives, and this must not be overstated in the other direction.** The paper's 0.7715 lies **inside** the 95% confidence interval on our mean, [0.7082, 0.7929]. So the correct statement is *DQL is statistically consistent with its paper on NSL-KDD*, which still validates the shared pre-processing, data pipeline and evaluation protocol - the job the control exists to do. What is lost is the *precision*, and with it the rhetorical force of "0.08pp". Every occurrence is being corrected rather than softened. **(b) UNSW: the control's failure is CONFIRMED and considerably larger than reported.** Five seeds give mean **0.6537 +/- 0.1381** against the paper's 0.8297 - **-17.60pp, not the -9.84pp** derived from a single run - and the paper's value falls **outside** the 95% interval [0.5327, 0.7748]. The claim that our fully-specified control also fails on UNSW is therefore *strengthened*, not weakened, by replication. **(c) The new finding, and the most important one: DQL is BIMODAL on UNSW-official, with the same signature as A3CAD.** DQL's five seeds split **2 of 5 in a low mode** (0.5004, 0.5070; mean 0.5037) and 3 in a high mode (0.7259, 0.7613, 0.7740; mean 0.7537). A3CAD's five seeds split **2 of 5 low** (0.4475, 0.4828; mean 0.4652) and 3 high (mean 0.7117). **Two models, independently implemented from different papers, with different learning rules - value-based versus actor-critic - fail on the same dataset in the same bimodal way, in the same proportion.** That is not a property of either implementation. It is the strongest single piece of evidence in this project that UNSW-official induces training instability, and it was invisible while both models were run once each. **Process.** DQL had no seeding until yesterday, so this is the first time any of it could be measured. The project imposed multi-seed discipline on A3CAD in Phase D.1 and never extended it to the three comparison models; two of this project's headline numbers were single unseeded draws for four months. **A control that is not replicated is not a control** - and the correction here happens to strengthen the overall argument while destroying its most quotable number. |
| 96 | **All four models are now seedable; DRL-IDS replication queued, IA3C's deferred and stated** (2026-08-13) | Direct consequence of Decision 95. Having found the DQL control swinging 19.9pp between unseeded runs, the obvious question is what else was never seeded - and the answer was **DRL-IDS and IA3C, both of them, entirely**. Every published figure for those two models is a single unseeded draw at n<=4. **`drl_ids.py` and `ia3c.py` now take `--seed`**, applied before their networks are constructed, recorded in the run config. DRL-IDS verified bit-reproducible across repeats and distinct across seeds. IA3C is seeded the same way but carries A3CAD's caveat: 12 asynchronous workers interleave under the OS scheduler, so seeding removes the initialisation component of the spread and not the scheduling one. **Phase O queued: three seeds per dataset for DRL-IDS (~1 h).** It is ~5 min/run, so the cost of closing this gap for a third model is under an hour. The AWID cell is the interesting one - DRL-IDS is the only faithful configuration that works there (4 of 4 classes), and that claim currently rests on one unseeded run. **IA3C's seed set is deferred, and the reason is stated rather than glossed:** at 10-100 epochs per dataset a three-seed set costs roughly 15 hours, and IA3C's behaviour is already known to be dataset-specific in opposite directions (Decisions 89, 92). **Every IA3C figure in the report therefore remains n=1 unseeded and should be read as such** - the report says so rather than leaving the reader to assume otherwise. |
| 97 | **DRL-IDS replicates cleanly and is NOT bimodal on UNSW - so the instability is a property of two models out of three, not of the dataset alone** (2026-08-13) | Phase O, 9/9 in 45.1 min, DRL-IDS's first replication. **It is the stable one, by a wide margin.** NSL-KDD **0.7628 +/- 0.0175**, UNSW-official **0.6994 +/- 0.0027**, AWID **0.9275 +/- 0.0041** - seed ranges of 3.3pp, **0.5pp** and 0.8pp. **(a) Its headline figures replicate.** NSL-KDD 0.7628 against the 0.7675 reported from one run; AWID 0.9275 against 0.9352. Both well inside the spread. Nothing in the report needs correcting for DRL-IDS, which is worth stating explicitly after Decision 95 corrected DQL's. **(b) The claim that DRL-IDS is the only faithful configuration that works on AWID SURVIVES replication: 4 of 4 classes in all three seeds.** That claim carries weight in this report - it is the evidence that the class-blind +1/0 reward is what causes the AWID collapses, since DRL-IDS is the one model whose reward is not class-blind - and it previously rested on a single unseeded run. Its macro-recall does vary substantially (0.2573 / 0.3499 / 0.3599, mean 0.3224 +/- 0.0566), so **the earlier figure of 0.498 quoted in places was a high draw and should not be used**; the robust claim is the class count, not the macro-recall value. **(c) The finding that refines Decision 95.** UNSW-official seed spreads, now measured for three models: **DQL sd 0.1381 (27.4pp range, 2 of 5 seeds in a low mode), A3CAD sd 0.1361 (27.5pp, 2 of 5), DRL-IDS sd 0.0027 (0.5pp, 0 of 3).** DRL-IDS is roughly **fifty times tighter** and shows no low mode at all. **So UNSW-official does not destabilise everything that touches it - it destabilises two of the three, and the exception is informative.** **What DRL-IDS does differently, as candidate mechanisms rather than a conclusion**: PPO's ratio clipping explicitly bounds how far a single update can move the policy; it anneals its learning rate linearly where the other two hold it constant; and its reward is the asymmetric four-case one rather than +1/0. Any of the three could be responsible and this experiment does not separate them. **Decision 95's phrasing - 'UNSW-official induces training instability' - is therefore too broad and is narrowed here: the dataset makes instability POSSIBLE, and two of three training procedures fall into it.** That is a weaker claim and the one the evidence supports. |
| 98 | **UNSW's bimodality is an UPDATE-MAGNITUDE problem, not a reward problem: four independent step-limiting interventions each eliminate it, and the one reward intervention makes it worse** (2026-08-14) | Phase P, 20/20 in 527 min, designed to separate the four ways DRL-IDS differs from A3CAD. The entropy explanation was dead before the batch started - DRL-IDS's entropy coefficient is **1e-6 against A3CAD's 0.01, ten thousand times smaller**, so its stability cannot come from a bigger exploration bonus. **Results, on UNSW-official, 5 seeds per arm, against the faithful 0.6131 +/- 0.1361 with 2 of 5 seeds in the low mode. The outcome measure is the low-mode COUNT, not the mean.** **Gradient batch (t_max 5 -> 64): 0.7257 +/- 0.0152, 0 of 5 low.** **Gradient clip (5.0 -> 0.8, DRL-IDS's value): 0.7278 +/- 0.0247, 0 of 5.** **Linear LR anneal: 0.7409 +/- 0.0093, 0 of 5** - the tightest of all, 15x tighter than faithful, and **the best A3CAD result on UNSW-official in this project**. Together with beta=0.1 from Decision 91 (0.7212 +/- 0.0277, 0 of 5), that is **four separate interventions each fully eliminating the bimodality**. **The experiment therefore does NOT isolate a single cause, which was flagged in advance as a possible outcome and is reported as such.** But it does something better than isolating one: it identifies the CLASS. **Class-aware reward (DRL-IDS's asymmetric four-case, replacing +1/0): 0.5951 +/- 0.1119, 3 of 5 low - WORSE than faithful.** That is the decisive contrast. Every intervention that **bounds or shrinks the policy update** - larger batch (less noisy gradient), tighter clip (bounded step), annealed rate (shrinking step), larger entropy term (flatter objective) - removes the failure. The one intervention that changes only **what is rewarded**, leaving update dynamics untouched, does not remove it and in fact deepens it. **So the bimodality is a property of update magnitude, not of the reward specification.** This also settles the open question from Decision 97, which listed the reward as a candidate explanation for DRL-IDS's stability: **it is not the reward.** DRL-IDS is stable because of its 7,680-sample batches, its 0.8 clip and its LR anneal - three step-limiting mechanisms at once - and its class-aware reward is doing something else entirely (it is why DRL-IDS survives AWID, Decision 92, which is a different failure). **A dataset-dependence worth recording**: the linear LR anneal **hurts on NSL-KDD** (0.7663 against 0.7782, Decision 88) and is the **single best intervention on UNSW-official**. The same knob is harmful on a stable dataset and the most helpful thing available on an unstable one, which is a caution against transferring any of these settings between datasets. **None of this closes the gap to Dong's 0.9034** - the best of these is 0.7409 - and none of it is faithful to the paper, which specifies none of these values. All are labelled reproduction+. |
| 99 | **Third codebase audit: no result-affecting fault found, and this time the checks are executable** (2026-08-14) | Requested after Phase P. The first two audits (Decisions 66-68) read the code; this one **tests** it, on the specific classes of defect that have actually damaged this project. **Mechanical sweep of all 53 modules**: zero bare `except:`, zero `except Exception: pass`, zero mutable default arguments, zero TODO/FIXME/HACK markers, zero hardcoded absolute paths. The 14 `np.random.*` call sites all sit in code paths whose global RNG is seeded by the `--seed` wiring added in Decisions 93 and 96. **Semantic checks, each one a defect that would silently corrupt results:** the test environment preserves row order on all three datasets (identity permutation - a shuffled test set would misalign `y_pred` against `y_true` and destroy every metric while looking fine); the HGSO mask has identical width on train and test for all three datasets; nothing is fitted on test data in any of the three pre-processing modules; `predict()` returns identical results batched and unbatched across its 1024-row boundary; `eval()` genuinely disables dropout (two eval passes bit-identical, two train passes not); acting with the true label always returns reward 1.0, so the reward is scored against the current row before the pointer advances; every training row is seen exactly once per epoch and the 12 worker chunks partition it with zero overlap; features and labels stay paired inside a worker's chunk; class-balanced sampling equalises exactly and oversamples only where a class is short; `normal_frac` reduces the majority class and leaves every other class untouched; `optimizer.zero_grad()` leaves `.grad` as None so the async push clones rather than accumulating a stale buffer. **End-to-end sanity: A3CAD reaches 1.0000 on a trivially separable synthetic task** (chance 0.25), which rules out a wiring fault in the training loop as a class. **Two real defects found, both harmless to results, both fixed.** `fix_rb.py` was a stale one-off patch script left in the repository that raised on import; deleted. `check_preprocessing.py` loaded all three datasets at *import* time, so importing it did real work and printed; moved under `main()`. **Conclusion, stated as a negative result because that is what it is:** after three audits, 99 decisions and 194 logged runs, **no defect has been found that explains the gap to the paper**. Four audit findings were measured and none was costing accuracy (Decisions 75, 77); the four datasets' failures have four separate data-side explanations; and the training loop is verifiably correct on a task it can solve. The remaining gap is not in this code. |
| 100 | **The step-limiters are REDUNDANT with each other, confirming one mechanism - and they cost accuracy where there is no instability to fix** (2026-08-14) | Phase Q, 8/8 in 158 min. Both arms were designed so that the NULL is the informative outcome, and both returned it. **Q1 - stacking.** All three step-limiters together (linear LR + `t_max` 64 + clip 0.8) give **0.7314 +/- 0.0122, 0 of 5 seeds low** - against the best single intervention's 0.7409 +/- 0.0093. **Stacking is 0.96pp WORSE than the best one alone (p=0.203), not better.** If the four interventions acted through four mechanisms, combining them should have compounded; it did not. **That is direct evidence for Decision 98's single-mechanism reading: they are four ways of doing the same thing, and doing it three times over adds nothing.** **Q2 - transfer.** `grad_clip` 0.8 was the one step-limiter never tried on NSL-KDD, where Decision 98 predicts no benefit because the dataset is not bimodal. Result: **0.7615 +/- 0.0163 against 0.7782 +/- 0.0044, -1.67pp (p=0.212)** - no benefit, and directionally a small cost. **The full picture across both datasets is now consistent in both directions.** On UNSW-official, where the faithful configuration is bimodal on 2 of 5 seeds, every step-limiter removes it: LR anneal 0.7409, clip 0.7278, `t_max` 0.7257, beta 0.7212, all **0 of 5**. On NSL-KDD, where nothing is bimodal, the same knobs are neutral to mildly harmful: LR anneal **-1.19pp**, clip **-1.67pp**, `t_max` **+0.02pp**. **Step-limiting rescues an unstable dataset and costs a little on a stable one**, which is what a variance-reduction mechanism should do and is not what a generic accuracy improvement would look like. **Practical consequence.** The best UNSW-official configuration remains the single linear LR anneal at **0.7409 +/- 0.0093** - no combination beats it - and none of these settings should be carried to NSL-KDD, where 0.7905 (SMOTE) remains best. **The right setting is dataset-dependent, and the deciding question is whether that dataset destabilises training in the first place.** |
| 101 | **Prior correction is CLOSED as an avenue for UNSW: even with perfect knowledge of the test prior it is worth +1.00pp, and it costs macro-recall** (2026-08-14) | The last open item from task C, and the one failure mode in this project that is correctable in principle. UNSW-official's partition is quota-built - 31.94% Normal in training against 44.94% in test, a 1.41x shift, TV distance 0.1311 (Decision 80) - and Normal recall alone accounts for the whole 7.5pp the partition costs. Under the standard label-shift assumption the Bayes-optimal fix is to add log(pi_test/pi_train) to each logit (Saerens 2002; Menon 2021). It needs no retraining, so it cost minutes. **ORACLE correction, using the TRUE test prior - an upper bound no deployable method can beat: accuracy 0.7499 -> 0.7599 (+1.00pp), F1 +0.55pp, and macro-recall 0.3776 -> 0.3743 (-0.32pp).** So perfect knowledge of the test prior buys one point of accuracy and slightly *fewer* attacks detected. **That closes the avenue on its own** - the deployable version cannot exceed the oracle. **The deployable estimator diverges, which is a secondary finding.** SLD's EM on the unlabelled test outputs walks onto class 9 within two iterations and pins there (TV 0.9995 from the truth, accuracy 0.0005). Adding damping (0.5) and a prior floor (1e-4) does not rescue it - TV 0.9986. The cause is structural rather than a coding error: the pi/pi_train ratio is unbounded, UNSW-official's rarest training class is **0.074%**, and the model separates several classes barely at all (Analysis 0.01, Backdoors 0.09 recall), so the fixed point is degenerate. **I initially attributed this to a saturated softmax and that was wrong** - this checkpoint's mean max-probability is 0.3633 and its entropy is 83.9% of maximum, i.e. the opposite of saturated. The wrong explanation was checked and discarded before it reached the report. **Why the oracle gains so little, which is the interesting part.** Prior correction assumes p(x|y) is unchanged and only p(y) moves. UNSW-official violates that: **47.9% of its training rows are duplicates that disagree on the label** (Decision 80), and it is a hand-built quota partition rather than a resampling of one population. The shift is not purely in the label prior, so a label-prior fix cannot recover it. **This is consistent with everything else about that dataset and is logged as a closed negative.** |
| 102 | **PREDICTION FALSIFIED: step-limiting destroys AWID, the opposite of its effect on UNSW - so the two datasets' variance has opposite causes** (2026-08-15) | Phase R, 5/5 in 410 min. Decisions 98 and 100 established that every step-limiting intervention removes UNSW's bimodality, and AWID's `normal_frac` 0.2 result showed the same high-variance signature (macro-recall 0.6047 +/- 0.1362, 1 of 5 seeds collapsed, Decision 90). The prediction, stated in the batch file before the runs: **adding the linear LR anneal - the single best step-limiter on UNSW - should collapse that spread.** **It does the opposite, significantly. Macro-recall 0.3115 +/- 0.0843 against 0.6047 +/- 0.1362 without it: -29.32pp, p=0.005, and 5 of 5 seeds now in the low mode against 1 of 5 before.** One seed (2) collapsed completely to the all-Normal solution - accuracy 0.9221, macro-recall 0.2500, every attack class at zero. The intervention that rescues UNSW **destroys** AWID. **The mechanism this implies, offered as the reading rather than as established fact.** On UNSW the failure is *overshoot*: updates are too large, the policy lands in a wrong basin, and bounding the step keeps it out. On AWID the model starts adjacent to an overwhelmingly attractive majority solution - 90.96% Normal, and a class-blind reward paying 0.91 to sit there (Decision 92) - and must take **large** updates to escape it. Annealing the learning rate toward zero freezes it wherever it happens to be, which is usually inside that basin. **Limiting updates prevents overshoot and prevents escape; those are opposite needs, and the same knob serves one and sabotages the other.** **This is the fourth independent demonstration that remedies do not transfer between these three datasets**, and the sharpest, because the remedy in question was not a marginal one - it took UNSW's bimodality from 2 of 5 seeds to 0 of 5 and produced the best UNSW result in the project. **A reader who saw only the UNSW section would reasonably conclude the anneal is simply a good idea.** It is dataset-specific, and stating it as a general recommendation would have been wrong. **Recorded as a falsified prediction rather than folded quietly into the negative results**, because the prediction was written down in advance and its failure is the informative part. AWID's best configuration remains class-balanced sampling without feature selection at macro-recall 0.6201, unchanged by this phase. |
| 103 | **The 'escape' reading of Decision 102 is ALSO unsupported - both directions of the update-magnitude axis hurt AWID, so its variance has a cause we have not identified** (2026-08-15) | Phase S, 5/5 in 404 min. Decision 102 proposed that AWID needs *large* updates to escape a majority basin, which is why the LR anneal trapped it. That reading makes a prediction: entropy pressure, which penalises confident policies directly, should help where step-limiting hurt. **It does not.** **beta=0.1 on AWID + `normal_frac` 0.2: macro-recall 0.4566 +/- 0.1702, 4 of 5 seeds in the low mode - against 0.6047 +/- 0.1362 and 1 of 5 for `normal_frac` alone.** That is **-14.81pp** (p=0.169, not significant, but plainly not an improvement). **So both directions make AWID worse.** Restraining updates: -29.32pp (p=0.005). Increasing exploration pressure: -14.81pp. **The faithful `normal_frac` configuration beats both of its own modifications**, and the mechanistic story offered in Decision 102 - overshoot on UNSW, escape on AWID - **is retracted as unsupported.** The half of it that survives is the observation, not the explanation: interventions that transform UNSW do not transfer to AWID, and neither do their opposites. **What this says about the update-magnitude axis.** On UNSW it is clearly the operative variable: four interventions along it, all effective, redundant with each other (Decisions 98, 100). On AWID it is simply not the axis - moving either way along it degrades the result, which is what one expects when the binding constraint lies elsewhere. Decision 84 already located AWID's binding constraint: **a per-class feature shift between two separate captures, 45 standard deviations on one feature for Injection**, which no optimiser setting can address. **Two falsified predictions in a row on AWID, both recorded.** Each was written into its batch file before the runs. That is the cost of testing mechanisms rather than asserting them, and it is cheaper than publishing the Decision 102 story and having a reader find the counter-example. **Consequence for what to do next**: stop varying optimiser settings on AWID. The project's AWID best remains **class-balanced sampling without feature selection at macro-recall 0.6201 - which is n=1 and has never been replicated**, exactly the defect Decision 95 caught in the DQL control. Replicating it is worth more than another intervention. |
| 104 | **Seed ensembling does not help, and the reason confirms the representation ceiling** (2026-08-15) | A free experiment that should have been run months ago: every run's predictions are already snapshotted, so combining the seeds of one configuration costs no training at all. **Crucially this is the OPPOSITE construction to the ensemble this project retracted in Phase C.2** - that one selected between different configurations by looking at which had non-zero minority recall on KDDTest+, and its apparent +3.3pp shrank to +0.89pp once re-derived honestly. This one combines **all** seeds of a **single fixed** configuration, so nothing is chosen and there is nothing to choose with the test set. **Result: the ensemble beats its own best member in 0 of 6 configurations**, losing by 0.20 to 1.14pp. Faithful baseline: members 0.7739/0.7781/0.7827, vote **0.7799** against a best member of 0.7826. Subtype resampling: vote 0.7829 against 0.7864. It beats the *mean* every time, which is nearly automatic for a noisy set and means nothing. **The interesting part is why it fails, because majority voting over independently seeded runs is close to free variance reduction and normally works.** The members do disagree - 5.8% to 13.0% of test rows - so the ensemble is not arithmetically prevented from helping. It fails because **the errors are shared rather than independent**: the rows one seed gets wrong are largely the rows every seed gets wrong. That is precisely what a representation ceiling predicts and what random noise does not. Decision 45 established the ceiling by showing three model families fail on the same rows; this shows the same thing *within* one model family across seeds, and gets it for free. **So the seed spread of 1.0-1.7pp on NSL-KDD is not the kind of noise an ensemble can average away.** It moves which of the already-learnable rows are captured, not whether the ~14.6pp of Normal-indistinguishable rows can be reached. Recorded as a negative result with a diagnostic payload rather than as a failed idea. |
| 105 | **Test-time adaptation FAILS on NSL-KDD, and the measurement explains why the whole method family cannot work here: the shift is WITHIN-class, not marginal** (2026-08-15) | A deliberately fresh angle. Every remedy this project has tried was on the TRAINING side - resampling, rewards, feature selection, optimiser settings - while the diagnosis has been distribution shift for a hundred decisions. Test-time adaptation is the literature's direct answer, uses only the unlabelled test features (so unlike Decision 101's prior correction it is genuinely deployable), and had never been tried. **Both standard methods make things substantially worse.** Against 0.7799 / macro-recall 0.5304 as trained: **affine alignment** (match each test feature's mean and sd to training) gives **0.6640 / 0.4622, -11.58pp accuracy**; **CORAL** (Sun & Saenko 2016, match second-order structure) gives **0.6395 / 0.4520, -14.04pp**. **The reason was visible before the models ran and is the real result.** Measuring the shift these methods are designed to correct: **the aggregate marginal p(x) barely moves - mean 0.098 sd, maximum 0.540 sd, and ZERO of 51 features move more than one standard deviation.** But per class: Normal 0.241 sd max, DoS 1.639, Probe 2.021, R2L 3.703, and **U2R 21.190 sd**. **So p(x) is nearly fixed while p(x|y) is not.** That is the definition of within-class shift, which Decisions 44 and 64 named from the subtype side (`guess_passwd` recall 1.000 -> 0.038 as `flag_SF` inverts 0.038 -> 0.975), and this measures it in feature space directly. **Marginal alignment corrects the thing that has NOT changed and distorts the features the model was actually fitted on - which is precisely why it costs 11-14 points rather than being merely useless.** **This closes an entire method family on a measured property of the data rather than on trial and error.** Any technique whose adaptation signal is the aggregate test marginal - CORAL, affine alignment, BN-statistic adaptation, importance weighting on p(x) - has nothing to work with here, because the aggregate marginal is already right. Methods that could in principle apply are those operating per class or per subtype, which require the labels we do not have at test time. **The one avenue the diagnosis pointed at turns out to be blocked by the same measurement that made the diagnosis.** |
| 106 | **AWID's HEADLINE DOES NOT REPLICATE: 0.6201 was a favourable draw from a wildly unstable configuration (0.5207 +/- 0.1565, n=5), and class-balancing INVERTS the model on two of five seeds** (2026-08-16) | Phase T, 5/5 in 1468 min - the first replication of the configuration this report quotes as its AWID result. **It does not hold.** **Macro-recall 0.5207 +/- 0.1565 against the reported 0.6201: -9.94pp.** The reported value sits inside the 95% interval [0.3836, 0.6579], so it is *consistent* with the truth in the same sense the DQL control was (Decision 95) - but it was a high draw from a distribution far too wide to quote a point estimate from, and **3 of 5 seeds land in the low mode**. **The accuracy spread is the most extreme instability measured anywhere in this project: 0.0482 to 0.8204, a 77.2pp range, sd 0.3653.** Four of the five seeds score BELOW the 0.9221 trivial baseline. **And two seeds did not merely underperform - they INVERTED.** Seed 1: accuracy 0.1335 with Normal recall **0.099** and Injection recall 0.929. Seed 3: accuracy 0.0482 with Normal recall **0.008** and Impersonation 1.000. **Class-balanced sampling on data that is 90.96% Normal overcorrected into predicting attacks almost everywhere** - the exact opposite failure to the majority-class capture it was introduced to fix, and a failure mode this project had not seen before because the configuration had only ever been run once. **Consequences.** (a) The report's AWID headline is corrected from 0.6201 to **0.5207 +/- 0.1565 (n=5)**. (b) **`normal_frac` 0.2 at 0.6047 +/- 0.1362 is now the best AWID configuration measured**, though it overlaps class-balancing heavily and the honest statement is that every sampling scheme we have lands near 0.55-0.60 with enormous variance. (c) The AWID section's framing - that our model is the best detector measured on that dataset - **needs re-checking against this**, since 0.6201 was the number that beat LightGBM's 0.6009. On the replicated figure it does not. **This is the eighth claim replication has overturned, and the fourth headline number.** The pattern is now unmistakable and worth stating in the report as a methodological finding in its own right: **on these datasets a single run is not evidence, and this project quoted single runs as headline results for four months.** |
| 107 | **What the pooled telemetry says: the models FIT and fail to TRANSFER on NSL-KDD, and fail to FIT on UNSW - and fitting better buys nothing** (2026-08-16) | First analysis pooling the per-epoch telemetry ACROSS runs rather than reading one at a time. 97 runs carry `epoch_metrics.csv`; taking each run's final-epoch training signals against its test score answers a question no single run can: **which training signal predicts the test outcome?** **Two filters were necessary and the first attempt without them was wrong.** Pooling all models produced an apparent -48.9pp train/test 'gap' on AWID, because **DRL-IDS's reward is the asymmetric four-case one, which can be negative and is not an accuracy** - it cannot be compared with a +1/0 reward. Restricting to +1/0 models and to faithful (non-resampled) runs, where the reward IS training accuracy, gives a clean comparison. **The headline numbers.** NSL-KDD: **train 0.9391, test 0.7328, a +20.6pp gap** - and A3CAD alone **0.9820 train against 0.7617 test, +22.0pp**. That reproduces the supervised ceiling probe's +19.8pp (Decision 72) from the RL runs' own telemetry, independently. UNSW-official: **train 0.7250, test 0.6917, a gap of only +3.3pp**. AWID (n=2, faithful runs are rare there): +3.2pp. **So the two datasets fail at opposite ends of the pipeline.** On NSL-KDD the models learn their training distribution almost perfectly and lose twenty-two points crossing to test - a transfer failure. On UNSW they never fit the training data either (0.76 for A3CAD), which is exactly what Decision 80's ceiling predicts: **47.9% of UNSW training rows are duplicates that disagree on the label, capping achievable training accuracy at 0.9075.** **The most useful single result: fitting training better does not buy test accuracy.** Splitting NSL-KDD A3CAD runs at the median of final |advantage| - a training-fit measure, since |R - V(s)| is small when the critic has learned the reward - the better-fitted half trains at 0.9854 and tests at 0.7664; the worse-fitted half trains at 0.9797 and tests at 0.7681. **A 0.6pp difference in training fit produces a -0.2pp difference in test accuracy, and the ~22pp gap is invariant either way.** Nothing on the training side moves it. **A correlation I computed and then discarded.** The first pass reported |advantage| predicting NSL-KDD test accuracy at **r = -0.900**, which would have been a striking result. It is an artefact of pooling A3CAD, DQL and IA3C together, where IA3C's collapsed run at 0.4308 dominates a 14-point sample. Within A3CAD alone (n=9) the same correlation is **+0.085**. **Checked before it reached the report, and recorded here so the discarded version does not resurface.** **Also null:** final policy entropy, max-probability and critic spread each correlate with test accuracy at |r| < 0.24 once dataset is held fixed. **No training-side telemetry signal predicts how far above trivial a run lands.** That is the quantitative form of this project's central conclusion, and it comes from the runs' own instrumentation rather than from a separate probe. |
| 108 | **Domain-generalisation feature selection: the shortcut hypothesis is CONFIRMED and makes U2R recoverable for the first time, but it is a trade rather than a gain** (2026-08-16) | Motivated by measurement rather than hunch. Decision 107 showed nothing on the training side moves the 22pp NSL-KDD gap; Decision 105 showed marginal test-time adaptation cannot help because the shift is within-class. NSL-KDD's concrete form of that: **23 attack subtypes in training, 38 at test, 17 never seen.** A model leaning on a feature that identifies `neptune` will not recognise `mailbomb`, though both are DoS. Treating each **subtype as a domain**, features whose class-conditional mean moves a lot BETWEEN subtypes of one class are shortcuts that cannot survive an unseen subtype. Scored from **training data only** - no test subtype is inspected, so the selection is one a person who had never seen the test set could make. **The shortcut hypothesis is confirmed, and the effect is large and reproducible on the class it should help most.** Dropping the 30 most subtype-unstable of 122 features takes **U2R recall from 0.03 to 0.412 +/- 0.015 over five forest seeds** - **28 of 67 test rows found against about 3** - where dropping 30 features *at random* leaves U2R at 0.04. U2R is the class most dominated by unseen subtypes, and it is the class every model in this project and the paper's own model fail on. **This is the first intervention in the project that materially moves it.** **But in aggregate it is a trade, and the controls say so plainly.** At drop-30: accuracy **0.6808 against the 0.7470 baseline (-6.6pp)**, R2L collapses from 0.04 to 0.023, and macro-recall reaches 0.4977 against the baseline's 0.4848 and a random-drop control's 0.4949 - **a +0.3pp difference from random, i.e. nothing.** At drop-20 the picture is gentler and the same shape: U2R 0.125, R2L 0.103, macro 0.5137 against random-drop's 0.4983 (+1.5pp, about one sd of the random spread), and accuracy still **below** the random control (0.7409 vs 0.7590). **Random dropping beats targeted dropping on accuracy at every level tested.** Without that control the macro-recall movement would have read as a success; with it, the honest statement is that the method reallocates *which* minority class is found rather than finding more overall. And U2R is 67 of 22,544 rows, so 28 rows recovered is at most +0.11pp of accuracy. **Not escalated to A3CAD runs.** The probe's aggregate result is worse than a random control, so spending hours of RL training on it is not justified by the evidence. **Logged as a confirmed mechanism with a negative aggregate outcome** - the shortcut story is right, and acting on it does not pay at the level the report is scored on. |

**Sandbox limitation (2026-07-26):** the execution environment used for this session's improvement pass has no working egress to PyPI (`pip install torch` gets HTTP 403 from the proxy on both pypi.org and download.pytorch.org) and no apt/sudo access, so torch and scikit-learn are not installable there — confirmed empirically, not assumed. Only numpy/pandas-based work (HGSO mask regeneration, ensembling over cached predictions) could be executed directly; anything requiring actual model training was prepared as ready-to-run commands for the local CUDA/torch environment instead (see Phase C).

---

## Challenges Log

| # | Challenge | Resolution |
|---|-----------|------------|
| 1 | Python not installed | Installed Python 3.14.5 via official installer with PATH enabled. |
| 2 | PyTorch installed as CPU-only | Reinstalled with CUDA 12.8 wheel. |
| 3 | NSL-KDD UNB link dead | Sourced from Kaggle — identical dataset. |
| 4 | UNSW-NB15 feature count mismatch (196 vs 204) | Full column-level diff: paper used raw files and kept Unix timestamps (stime, ltime) as numeric features, giving higher OHE cardinality (proto=135, state=16). Official split CSVs drop timestamps and have lower cardinality (proto=133, state=11). Switched to raw part files. |
| 5 | UNSW raw file OOM in sandbox | 2.5M rows × full OHE caused sandbox OOM. Used chunked unique-count analysis (chunksize=100K) to verify feature counts without loading full matrix. `preprocessing.py` runs on user machine with sufficient RAM. |
| 6 | "Backdoor" vs "Backdoors" label mismatch | Explicit alias added to label map. 1,746 samples recovered. |
| 7 | DRL-IDS dataset mismatch | Tharewal's original paper used ORNL IIoT. Applied PPO2 architecture to Dong 2024 datasets with appropriate input dimensions. |
| 8 | DQL gamma = 0.001 is counterintuitive | Independent flow samples make myopic discounting appropriate. Must use 0.001 for faithful reproduction. |
| 9 | numpy/pandas/sklearn DLL lock during HGSO run | Force-reinstalled each package after HGSO completed. |
| 10 | IA3C GPU threading corruption | Python threading shares CUDA's default stream across all 12 workers, causing silent tensor corruption. Fixed by forcing CPU unconditionally. |
| 11 | DRL-IDS Normal-class gradient collapse | Zero reward for both correct-Normal and false alarms removes all gradient signal from the 53% majority class. PPO converged to predicting Normal for everything. Fixed with asymmetric rewards (+0.1 / −0.5). |
| 12 | UNSW HGSO early stopping at iter 21 | Patience=20 added as runtime optimisation degraded UNSW results. All 100 iterations should be forced for faithful HGSO reproduction. |
| 13 | CLI flags silently ignored in model constructors | Python captures default argument values at class definition time. `run_dataset()` called constructors with only input_dim and n_classes, so all CLI flags were ignored. Fixed by passing all hyperparameters explicitly from module-level globals in `run_dataset()`. |
| 14 | AWID feature count 29 vs paper's 49 | Three errors in initial preprocessing strategy. Revised: null >90%, remove all 5 MAC columns (not just 2), keep timestamp. Constant detection done numerically not by string. |
| 15 | `pip` installs to system Python despite activated venv | Bare `pip` uses a different Python than the activated venv. Must use `python -m pip install` to guarantee packages install into the venv. |
| 16 | A3CAD/IA3C worker gradient accumulation after local-model reuse (2026-07-07) | The Decision 30 efficiency change (reuse one local model per worker) introduced unbounded gradient accumulation: backward() ADDS to .grad and load_state_dict syncs weights but not grads, so each async push sent the sum of all past gradients (A3CAD loss grew to ~10^5, policy collapsed). The original per-cycle model reconstruction had masked this by starting with fresh grad buffers. Fixed with local_model.zero_grad(set_to_none=True) before each backward in both a3cad.py and ia3c.py. |
| 17 | Paper target values in show_results.py were incorrect (2026-07-07) | The hardcoded PAPER_TARGETS did not match Dong 2024's actual Tables 1-3 (e.g. DQL NSL-KDD listed as 0.7916; the paper says 0.7715). Replaced with verbatim PDF-extracted values for all five models x three datasets, including the previously missing A3CAD-without-FS column. With correct targets, our DQL NSL-KDD result (0.7723) matches the paper (0.7715) to 0.08pp. Bonus verification: the paper's Recall rows equal its Accuracy rows in all tables (weighted-averaging identity), confirming our weighted-metric protocol matches the paper's. |

---

## Files

| File | Purpose |
|------|---------|
| `requirements.txt` | All Python dependencies with minimum versions |
| `verify_env.py` | Environment verification script |
| `verify_datasets.py` | Dataset verification (row counts, feature counts, class distributions) |
| `preprocessing.py` | Pre-processing pipeline (cleaning, OHE, normalisation) for all 3 datasets |
| `PHASE2_SETUP_GUIDE.md` | Step-by-step setup guide |
| `hgso.py` | HGSO feature selection with γ term (Hashim 2019 Eq.5). Reads from `data/processed/`, saves to `data/processed/{dataset}_hgso/` |
| `ids_env.py` | Gymnasium-compatible RL environment. `IDSEnvironment` wraps data arrays. `make_env(dataset, model)` handles data routing (preprocessed vs HGSO) and reward function selection |
| `baselines.py` | Classical and DL baselines: NaiveBayes, SVM, MLP, CNN, DQN |
| `dql.py` | DQL (Alavizadeh 2022): vanilla DQN, 200 episodes, batch 500, γ=0.001, preprocessed features |
| `ia3c.py` | IA3C (Zhou 2021): async A3C + self-attention actor, 12 CPU workers, 100 epochs, preprocessed features |
| `drl_ids.py` | DRL-IDS (Tharewal 2022): PPO2 in PyTorch, 5M timesteps, optional LightGBM FS, preprocessed features |
| `a3cad.py` | A3CAD (Dong 2024): DMNN + entropy exploration + log-steps critic. Uses HGSO features by default; `--no_hgso` for ablation |
| `show_results.py` | Aggregates all `*_result.pkl` files and prints per-dataset comparison table vs paper targets. `--csv` writes `results.csv` |
| `data/processed/nslkdd/` | Preprocessed NSL-KDD arrays (122 features) |
| `data/processed/unsw/` | Preprocessed UNSW-NB15 arrays (204 features) |
| `data/processed/awid/` | Preprocessed AWID arrays (49 features) |
| `data/processed/nslkdd_hgso/` | HGSO-reduced NSL-KDD arrays (61 features) |
| `data/processed/unsw_hgso/` | HGSO-reduced UNSW-NB15 arrays (113 features) |
| `data/processed/awid_hgso/` | HGSO-reduced AWID arrays (19 features) |
| `data/processed/nslkdd_hgso_seed123/` | HGSO-reduced NSL-KDD arrays from the seed-123 restart mask (51 features, best fitness of the three restarts; added 2026-07-26) |
| `ensemble_analysis.py` | Loads all 7 cached `*_result.pkl` files and computes majority-vote and minority-override ensembles in pure numpy (no torch/sklearn needed). Added 2026-07-26 (Phase C); `ROOT` un-hardcoded and archive-aware 2026-07-26 (C.8) |
| `holdout_split.py` | Carves the stratified 90/10 hold-out from NSL-KDD train (indices only, shared across all feature variants). Added 2026-07-26 (C.9) |
| `holdout_train.py` | Trains one A3CAD variant on the 90% slice and caches its predictions on both the validation slice and KDDTest+. Drives the A3CAD class directly so the slice can be injected without touching shared data routing. Added 2026-07-26 (C.9) |
| `holdout_ensemble.py` | Validation-set variant of `ensemble_analysis.py`: derives the minority-override rule on the 10% slice, then applies it once to KDDTest+. Added 2026-07-26 (C.9) |
| `data/processed/_phaseC2_originals/` | Archived copies of 6 of the 7 Phase C.2 ensemble input predictions (the 7th was lost — see C.8 and the directory's README) |
| `data/processed/_holdout90/` | The 90/10 split indices plus the four 90%-trained A3CAD variants and their cached predictions |
| `run_logger.py` | Shared per-run logger called by all 6 training scripts. Saves a permanent timestamped snapshot per run plus a row in `results_log.csv` (see Phase C.4). Run `python run_logger.py [dataset] [model]` to print a comparison table. Added 2026-07-26 |
| `results_log.csv` | Auto-generated, append-only log of every run of every model (one row per run, never overwritten). Distinct from the hand-curated `results.csv` summary table. |
| `CLAUDE.md` | Operating brief for autonomous Claude Code sessions in this repo: environment notes, the run-logging contract, scientific-integrity rules, and the current NSL-KDD task queue (seed-123 run, balanced-sampling epoch resweep, ensemble-rule validation). Added 2026-07-26. |

---

## Results Summary (In Progress)

Paper targets are verbatim from Dong 2024 Tables 1-3 (corrected 2026-07-07, Challenge 17).

| Model | Dataset | Accuracy (ours) | F1 (ours) | Paper Acc | Paper F1 | Gap (Acc) | Status |
|-------|---------|-----------------|-----------|-----------|----------|-----------|--------|
| DQL | NSL-KDD | 0.7723 | 0.7224 | 0.7715 | 0.7528 | +0.0008 | Done (200 ep, 2026-06-26) |
| DRL-IDS (no FS) | NSL-KDD | 0.7675 | 0.7379 | 0.7894 | 0.7543 | -0.0219 | Done (5M ts, 2026-07-09) |
| DRL-IDS (+LightGBM k=43) | NSL-KDD | 0.7426 | 0.7120 | 0.7894 | 0.7543 | -0.0468 | Done (5M ts, 2026-07-14). Paper describes LightGBM as part of DRL-IDS, but it DEGRADES our result: importance is ranked on the training distribution, and dropped features evidently carried signal for the test set's unknown subtypes. k=43 chosen by 95% cumulative importance (our heuristic; Tharewal's k unstated). Both variants reported. |
| IA3C | NSL-KDD | 0.7411 | 0.6923 | 0.8094 | 0.8009 | -0.0683 | Done (100 ep, 2026-07-15, config per Decision 38; stable 3/5 classes, train_acc 97%) |
| A3CAD w/o FS | NSL-KDD | 0.7772 | 0.7448 | 0.8200 | 0.8152 | -0.0428 | Done (10 ep, 2026-07-09) |
| A3CAD (HGSO, 51 feat) | NSL-KDD | 0.7733 | 0.7355 | 0.8413 | 0.8400 | -0.0680 | Done (10 ep, 2026-07-09) |
| **A3CAD (HGSO) — D.1 seeded, n=3** | NSL-KDD | **0.7783 ± 0.0044** | 0.7393 ± 0.0098 | 0.8413 | 0.8400 | -0.0630 | Faithful config, 2026-07-27 |
| **A3CAD (HGSO) + balanced, n=3** | NSL-KDD | 0.7764 ± 0.0075 | 0.7552 ± 0.0079 | 0.8413 | 0.8400 | -0.0649 | reproduction+, 2026-07-27 |
| **A3CAD (HGSO) + subtype resampling, n=3** | NSL-KDD | **0.7830 ± 0.0033** | **0.7580 ± 0.0082** | 0.8413 | 0.8400 | **-0.0583** | reproduction+, best measured; gain over balanced not significant (p=0.26). 2026-07-27 |
| *reference:* 1-NN on raw train | NSL-KDD | 0.7524 | — | — | — | — | Non-parametric ceiling probe (D.5) |
| *reference:* RandomForest 5-class | NSL-KDD | 0.7476 | — | — | — | — | Classical baseline (D.5) |

**All A3CAD NSL-KDD numbers above ±sd are 3-seed means (Phase D.1/D.3/D.4).**
Earlier single-run figures in this log — including the 0.7987 quoted at the end
of Phase C — are unreplicated point estimates against a measured ~1.7pp noise
floor and should not be cited.

Unseeded rerun variance observed for A3CAD: ~1-1.2pp between identical configs (76.54/76.27 on 07-07 vs 77.33/77.72 on 07-09), and the HGSO vs no-FS ordering flipped — HGSO's contribution is 0 ± 1pp on our pipeline vs the paper's +2.1pp claim. First-run 10-epoch values (2026-07-07): HGSO 0.7654/0.7293, no-FS 0.7627/0.7298.

**Phase B — balanced-sampling hypothesis test (2026-07-16, reproduction+):** class-balanced per-epoch resampling (--balanced_sampling, Decision 39) lifted A3CAD(HGSO) to 0.7762 acc / 0.7546 F1 — the best A3CAD result — with R2L recall 0.051 -> 0.199 (4x) and U2R 0.0 -> 0.288 (first nonzero in any run), Normal nearly unharmed (0.967 -> 0.955). This is precisely the mechanism profile of Dong's unexplained "small-batch sampling," supporting it as the paper's unstated ingredient. Equally decisive is the ceiling: R2L stops at 0.199 because training holds only 995 R2L samples of KNOWN subtypes while the test set's 2,902 R2L flows are mostly UNKNOWN subtypes — resampling re-weights what exists, it cannot teach what is absent. Balanced sampling closes the imbalance share of the gap (~2pp); the remainder is distribution shift no sampler can cross. The no-HGSO balanced twin (2026-07-18) strengthens the finding: 0.7771 acc / 0.7597 F1 — best F1 of the project — with R2L 0.287 and U2R 0.442; the full 122 features generalize better to shifted minority classes than the 51-feature HGSO subset (R2L 0.287 vs 0.199).

**A3CAD NSL-KDD conclusion (2026-07-14):** hyperparameter sweep over the unstated parameters (lr x t_max, validation-based on a 10% train hold-out, test untouched during selection) found all reasonable configs at 98.4-99.0% VALIDATION accuracy — A3CAD is a near-perfect classifier on the training distribution, and the test gap is entirely NSL-KDD's train/test distribution shift. The sweep winner (lr=5e-4, t_max=5) scored 75.58% on the single final test run, within run variance of the default. Final statement: A3CAD (HGSO) reproduces at 76.5 +/- 0.9 accuracy (3 runs: 76.54, 77.33, 75.58) vs paper's 84.13. The ~7.7pp gap survives every defensible variation of the unstated parameters (lr, t_max, epochs, feature set) and is not attributable to implementation error (DQL control: +0.08pp). Operational note: t_max=32 trains ~5x faster at equal validation accuracy — preferred for UNSW/AWID scale runs (t_max unstated in paper; "small-batch sampling" phrasing).
| All models | UNSW-NB15 | — | — | 0.9251 (A3CAD) | — | — | Pending (split-comparability decision first) |
| All models | AWID | — | — | 0.9921 (A3CAD) | — | — | Pending (HGSO rerun on CLS-R first) |

**A3CAD gap analysis (2026-07-07):** confusion matrices show the entire gap is minority-class recall — Normal 0.96-0.97, DoS 0.81, Probe 0.60-0.64, R2L 0.09-0.11, U2R 0.00 on both variants. ~2,550 of 2,902 R2L test flows (where NSL-KDD's unknown subtypes concentrate) are predicted Normal; lifting R2L recall to ~70% would close nearly the whole 7.6pp gap. Since DQL matches the paper on the same data, the discrepancy is A3CAD-specific and feature-set-independent (HGSO 76.54 vs no-FS 76.27 — parity at 58% fewer features, though not the paper's +2.1pp).

**Epochs sensitivity test (2026-07-07):** 30 epochs DEGRADED both variants (HGSO: 76.54 -> 75.50; no-FS: 76.27 -> 74.22) — under-training ruled out; consistent with overfitting to known subtypes under NSL-KDD's train/test distribution shift. 10 epochs retained as the primary configuration (a priori default; sensitivity test reported honestly). DQL's +0.08pp match also confirms the paper evaluated on real KDDTest+ (a random-split protocol would have inflated their DQL into the 90s). Remaining suspects for the ~6pp A3CAD gap: unstated lr/sampling details, or the number not being reachable from the paper's stated description. IA3C and DRL-IDS runs (fully stated hyperparameters) will separate A3CAD-specific irreproducibility from anything systematic. NOTE: the 30-epoch runs overwrote the 10-epoch model/result files; rerun both 10-epoch A3CAD configs to restore the primary artifacts.

---

## Phase C — Systematic Improvement Pass (2026-07-26)

**Scope:** follow-up to GAP_ANALYSIS.md (2026-07-15), executed in a CPU-only sandbox with no PyPI/apt network access (torch and scikit-learn could not be installed — confirmed numpy 2.2.6 and pandas 2.3.3 are the only preinstalled scientific packages). Work was split into what is numpy-only (done now) and what needs torch (prepared, queued for local run).

### C.1 — Seed-123 HGSO feature set regenerated (numpy-only, done)

Three HGSO restarts exist for NSL-KDD (seed 42, the current default; seed 7; seed 123). Seed 123 has the best fitness of the three (0.009367 vs seed 42's 0.009721) but its feature mask (`restart_seed123.pkl`) was never actually used to train a model — only seed 42's 51 features are in `data/processed/nslkdd_hgso/`. Applied seed 123's `best_mask` (same `train_X[:, selected_indices]` slicing `hgso.py` itself uses) to the existing 122-feature preprocessed arrays and saved to a new, non-destructive directory: `data/processed/nslkdd_hgso_seed123/` (51 features, 21/51 overlap with seed 42's set — confirms Decision 20's point that these are different, similarly-scoring local optima, not the same features).

**Code change:** `ids_env.make_env()` and `a3cad.py` gained an `--hgso_variant` flag (e.g. `--hgso_variant seed123`) that loads `data/processed/{dataset}_hgso_{variant}/` instead of the default, so alternate HGSO restarts can be trained and compared without touching the seed-42 arrays other experiments depend on. Default behavior (no flag) is unchanged.

**Queued for local run** (needs the CUDA/torch venv, not available in the sandbox):
```
python a3cad.py --dataset nslkdd --hgso_variant seed123 --n_workers 12 --notes "seed-123 HGSO mask (best fitness of 3 restarts), first time it's been trained"
```
Compare against the existing seed-42 HGSO result (0.7733 acc / 0.7355 F1, or the on-disk sweep-winner snapshot 0.7558/0.7151 — see C.4).

### C.2 — Ensemble analysis over existing checkpoints (done, no retraining needed)

All seven existing `*_result.pkl` files (DQL, IA3C, DRL-IDS, A3CAD x4 variants) cache their test-set `y_pred` arrays alongside the metrics, so ensembling could be done directly from disk without torch — no retraining required. Wrote `ensemble_analysis.py` (project root) reimplementing sklearn's weighted precision/recall/F1 in pure numpy to avoid the missing sklearn dependency.

Per-model recap (accuracy / F1 / recall by class, Normal-DoS-Probe-R2L-U2R):

| Model | Accuracy | F1 | Recall (N/DoS/Probe/R2L/U2R) |
|---|---|---|---|
| DQL | 0.7723 | 0.7224 | 0.966/0.831/0.757/0.000/0.000 |
| IA3C | 0.7411 | 0.6923 | 0.958/0.725/0.826/0.000/0.000 |
| DRL-IDS (on-disk: LightGBM k=43 variant) | 0.7426 | 0.7120 | 0.972/0.718/0.661/0.121/0.000 |
| A3CAD HGSO (on-disk: lr=5e-4/t_max=5 sweep-winner snapshot) | 0.7558 | 0.7151 | 0.967/0.788/0.672/0.051/0.000 |
| A3CAD no-FS | 0.7772 | 0.7448 | 0.967/0.790/0.779/0.120/0.000 |
| A3CAD HGSO, balanced sampling | 0.7762 | 0.7546 | 0.955/0.799/0.691/0.199/0.288 |
| A3CAD no-FS, balanced sampling | 0.7771 | 0.7597 | 0.957/0.823/0.509/0.287/0.442 |

Plain majority-vote ensembles (4-way A3CAD-only, all-7, best-3, best-5) all landed BELOW the single best model (0.73-0.78 F1) — most members share the same majority-class bias, so voting dilutes exactly the minority-class signal that's the whole gap. Falsified as a plain technique.

**What worked:** a rule-based "minority override" — take the 7-model majority vote as the default, but defer to the balanced-sampling models' call whenever either one predicts R2L or U2R (they are the only checkpoints with nonzero U2R recall). Result: **0.8013 accuracy / 0.7933 F1**, recall N/DoS/Probe/R2L/U2R = 0.964/0.791/0.721/0.358/0.500. This beats the best single model (0.7771/0.7597) by +2.4pp accuracy / +3.4pp F1 with zero additional training, and closes roughly half the remaining gap to the paper's 0.8413/0.8400.

**Caveat (flagging honestly, same spirit as the rest of this log):** the override rule was designed after inspecting which models had nonzero minority recall on this same test set — that is mild test-set-informed rule selection, not a rule chosen blind on a held-out split. Before this number goes in the report, validate the rule (or sweep its threshold) on a carved-out validation slice of the training set to confirm it isn't overfit to KDDTest+'s specific error pattern. Recommended as the first Phase C follow-up.

> **SUPERSEDED — see C.9 (2026-07-26).** The caveat above was well founded. On
> a clean pipeline the same mechanism is worth +0.89pp acc / +2.43pp F1, not
> the +2.4/+3.4pp implied here; **0.8013 / 0.7933 must not be quoted as a
> result.** The figure is also no longer exactly reproducible — one of its
> seven input prediction files was destroyed (C.8). Report 0.7704 / 0.7555
> from the clean pipeline instead.

Also noted in passing: the on-disk `nslkdd_a3cad/a3cad_result.pkl` and `nslkdd_drlids/drlids_result.pkl` are not each model's primary-configuration result — they're later runs that overwrote the primary files (the lr=5e-4/t_max=5 sweep winner for A3CAD, the LightGBM k=43 variant for DRL-IDS; both are legitimate documented runs, just not the "headline" numbers quoted earlier in this log). Re-running and saving the primary configs to visibly-labeled filenames (rather than the shared default path) would prevent this ambiguity going forward.

### C.3 — Balanced-sampling epoch/hyperparameter resweep (prepared, needs local run)

The existing `--balanced_sampling` results (0.7762/0.7546 HGSO, 0.7771/0.7597 no-FS) used the epoch count (10) tuned for the *unbalanced* run, where the earlier sensitivity test found 30 epochs degrades performance (overfitting to known subtypes). That finding predates balanced sampling changing the gradient distribution, so it may not transfer. Queued commands (run locally, ~10-30 min each depending on machine):
```
python a3cad.py --dataset nslkdd --balanced_sampling --n_epochs 20 --n_workers 12 --notes "epoch resweep, HGSO, 20 epochs"
python a3cad.py --dataset nslkdd --balanced_sampling --n_epochs 30 --n_workers 12 --notes "epoch resweep, HGSO, 30 epochs"
python a3cad.py --dataset nslkdd --no_hgso --balanced_sampling --n_epochs 20 --n_workers 12 --notes "epoch resweep, no-FS, 20 epochs"
python a3cad.py --dataset nslkdd --no_hgso --balanced_sampling --n_epochs 30 --n_workers 12 --notes "epoch resweep, no-FS, 30 epochs"
```
As of Phase C.4, `--notes` plus `run_logger.py` mean each of these is automatically saved to its own permanent snapshot and a `results_log.csv` row — no more manual backing-up needed before rerunning (the shared `data/processed/nslkdd_a3cad_balanced/` path will still be overwritten each time as before, but the timestamped snapshot under `data/processed/_runs/` will not be).

### C.4 — Per-run logging infrastructure (2026-07-26)

C.2's discovery (on-disk A3CAD-HGSO and DRL-IDS results being later runs that silently overwrote the primary ones) is a symptom of a design gap: every script writes to one fixed path per dataset/variant, so any two runs that share a config (e.g. two `a3cad.py --dataset nslkdd` calls with different `--lr`) clobber each other. Since the whole point of Phase C is running multiple variants of the same model and comparing them later, fixed this properly rather than working around it per-experiment.

**New file: `run_logger.py`** (project root, stdlib + numpy only, no torch/sklearn dependency — works even where those can't be installed). One function, `run_logger.log_run(dataset, model, config, results, variant, notes, model_src_path)`, called at the end of every model script's `run_dataset()`/`run_on_dataset()`. Every call does two things that never get overwritten by a later run:

1. Saves a timestamped snapshot folder under `data/processed/_runs/{dataset}_{model}/{timestamp}__{tag}/` containing `result.pkl` (the full config used + the full results dict — metrics, confusion matrix, y_pred/selected-features — + the notes) and a copy of that run's model checkpoint file.
2. Appends one row to a new project-root file, **`results_log.csv`** — not to be confused with the existing `results.csv` (that one is a hand-maintained summary table of headline numbers vs paper targets, still generated by `show_results.py --csv`). `results_log.csv` is an append-only, auto-generated log of literally every run of every model, with columns `run_id, timestamp, dataset, model, variant, accuracy, precision, recall, f1, config_json, notes, run_dir`. `config_json` holds every hyperparameter as JSON so no schema changes are needed when a model's flags change; `notes` holds whatever was passed via each script's new `--notes` flag.

**Wired into all 6 scripts:** `hgso.py`, `hgso_restarts.py`, `dql.py`, `ia3c.py`, `drl_ids.py`, `a3cad.py` — each gained a `--notes "..."` CLI flag and now calls `log_run()` right after saving its normal result. The existing fixed-path outputs (`{dataset}_{model}/..._result.pkl`) are unchanged and still work with `--load`; the run log is purely additive.

**How to compare runs later:** `python run_logger.py [dataset] [model]` prints every logged run for that filter, sorted by F1 descending, in a scannable table. Or load `results_log.csv` directly (e.g. in a spreadsheet or pandas) — `config_json` lets you filter by exact hyperparameters.

**Usage going forward, for every run:**
```
python a3cad.py --dataset nslkdd --hgso_variant seed123 --notes "testing seed-123 HGSO features (best fitness of 3 restarts, never trained before)"
python a3cad.py --dataset nslkdd --balanced_sampling --n_epochs 20 --notes "epoch resweep under balanced sampling, testing whether the 30-epoch-hurts finding still holds"
```
Unit-tested end to end in the sandbox with a synthetic run (no torch needed for the logger itself); test artifacts removed, `results_log.csv` currently has just the header, ready for the next real run.

### C.5 — Sandbox constraint note

The execution sandbox has no working proxy access to PyPI or `download.pytorch.org` (403 from the egress proxy) and no apt/sudo access, so torch and scikit-learn cannot be installed here — confirmed via direct pip/curl attempts. Everything that only needs numpy (feature-mask regeneration, ensembling over cached predictions, metric computation) was done directly; everything needing actual model training (C.1, C.3, and any AWID/UNSW runs) is prepared as ready-to-run commands for the local CUDA/torch environment described in Phase 2.

---

## Phase C (local execution) — 2026-07-26, autonomous Claude Code session

The commands C.1/C.3 had queued for the local torch environment were executed
here, on the machine described in Phase 2 (12 CPU cores; A3CAD is CPU-only by
Decision 14, so all runs used `--n_workers 12` sequentially, never in
parallel). Every run went through `run_logger` with `--notes`; see
`results_log.csv` and `data/processed/_runs/nslkdd_a3cad/`.

### C.6 — seed-123 HGSO features trained (C.1's queued run, executed)

```
python a3cad.py --dataset nslkdd --hgso_variant seed123 --n_workers 12
```

| Feature mask | HGSO fitness | Accuracy | F1 | Recall N/DoS/Probe/R2L/U2R |
|---|---|---|---|---|
| seed 123 (51 feat, this run) | **0.009367** (best of 3 restarts) | 0.7696 | 0.7339 | 0.968/0.822/0.627/0.102/0.000 |
| seed 42 (51 feat, primary 2026-07-09) | 0.009721 | 0.7733 | 0.7355 | — |
| seed 42 (on-disk sweep-winner snapshot) | 0.009721 | 0.7558 | 0.7151 | 0.967/0.788/0.672/0.051/0.000 |

**Finding (negative, as expected but worth recording):** the restart with the
*better* HGSO fitness produced a *marginally worse* downstream model —
−0.37pp accuracy / −0.16pp F1 against seed 42's primary run, which is well
inside the ±1–1.2pp unseeded A3CAD rerun variance already documented for this
model. seed 123 does land above the seed-42 sweep-winner snapshot (+1.4pp),
but that comparison is confounded by that snapshot being a different lr/t_max
configuration.

The operative conclusion: **k-NN fitness does not rank HGSO restarts by
downstream usefulness.** Two masks sharing only 21 of 51 features and
differing by 3.6% in fitness are statistically indistinguishable after
training. This is consistent with Decision 20 (different local optima, not
better/worse solutions) and with HGSO's overall measured contribution of
0 ± 1pp on this pipeline versus the paper's claimed +2.1pp. It also means
searching for a "better HGSO seed" is not a promising route to closing the
gap — that avenue is now closed with evidence rather than assumption.

### C.7 — Balanced-sampling epoch resweep (C.3's queued runs, executed)

Question: the 10-epoch setting came from a sensitivity test on *unbalanced*
runs (2026-07-07), where 30 epochs degraded both variants (HGSO 76.54 → 75.50,
no-FS 76.27 → 74.22). Balanced sampling changes the per-epoch gradient
distribution, so that finding may not transfer. All four queued runs
completed, **plus two additional 10-epoch runs** — see the methodology note
below, which changed the conclusion substantially.

**Methodology note (this matters more than the result).** The four queued runs
were 20 and 30 epochs only; the 10-epoch reference values available at the
time came from earlier sessions (2026-07-16 / 07-18). A3CAD is unseeded with
~1–1.2pp documented rerun variance, so comparing this session's 20/30-epoch
runs against another session's 10-epoch runs is not a controlled comparison.
Two same-session 10-epoch runs were therefore added as anchors. **Both moved
by roughly the size of the effect being measured, and reversed the reading of
the data.** The first-pass conclusion drafted from the cross-session numbers
("longer training clearly helps HGSO, clearly hurts no-FS") did not survive.

All eight runs, balanced sampling throughout, on KDDTest+:

| Variant | 10 ep (prior session) | 10 ep (this session) | 20 ep | 30 ep |
|---|---|---|---|---|
| HGSO (51 feat) | 0.7762 / 0.7546 | 0.7856 / 0.7644 | 0.7799 / 0.7582 | 0.7987 / 0.7752 |
| no-FS (122 feat) | 0.7771 / 0.7597 | 0.7606 / 0.7408 | 0.7445 / 0.7214 | 0.7561 / 0.7272 |

Per-class recall (N/DoS/Probe/R2L/U2R), this session's runs:

| Run | Recall |
|---|---|
| HGSO bal 10ep | 0.959/0.827/0.668/0.204/0.308 |
| HGSO bal 20ep | 0.959/0.797/0.705/0.210/0.192 |
| HGSO bal 30ep | 0.959/0.828/0.817/0.184/0.192 |
| no-FS bal 10ep | 0.920/0.796/0.778/0.127/0.442 |
| no-FS bal 20ep | 0.972/0.748/0.528/0.160/0.404 |
| no-FS bal 30ep | 0.917/0.803/0.711/0.141/0.442 |

**Measured run-to-run variance.** The two same-config 10-epoch replicate pairs
give a direct estimate rather than a remembered one: HGSO 0.7762 vs 0.7856
(0.94pp) and no-FS 0.7771 vs 0.7606 (1.65pp). So identical configurations
differ by roughly **1–1.7pp accuracy**, somewhat wider than the ±1–1.2pp
previously quoted.

**Finding: no epoch effect is established, in either direction.** Measured
against that variance band, with one run per cell:

- **HGSO**: 30 ep is the highest single number (0.7987), +1.31pp over the
  same-session 10-epoch anchor — but that is inside the 1.65pp replicate
  spread, and the curve is not monotonic (10 ep 0.7856 > 20 ep 0.7799). Not
  established.
- **no-FS**: 30 ep sits 0.45pp *below* the same-session 10-epoch anchor, and
  the spread across all three settings (0.7445–0.7606) is 1.6pp with no
  trend. Flat.
- The apparent "no-FS degrades badly with more epochs" pattern in the
  cross-session view was **an artifact**: the prior session's 0.7771 was
  simply a high draw. Against a same-session anchor the effect disappears.

**What can be defended:** the sharp degradation seen at 30 epochs under
*unbalanced* training (−1.0pp HGSO, −2.1pp no-FS, 2026-07-07) is **not
reproduced under balanced sampling** — here 30 epochs performs at least as
well as 10 for both feature sets. That is a genuine, if modest, transfer
failure of the earlier finding, and it means 10 epochs is no longer
justified as "the value that avoids overfitting" once balanced sampling is
on. It is simply not distinguishable from 20 or 30.

**What cannot be defended:** any claim that a particular epoch count is best,
including the 0.7987 HGSO/30-epoch run being "the best A3CAD result in the
project." It is the highest number observed, but it is within noise of
several others and rests on a single unseeded run. Settling this needs ≥3
seeds per cell (≈9 runs per feature set); that is proposed, not done.

> **RESOLVED by D.1 (2026-07-27) — and the answer is the opposite of the
> single-run reading.** Three seeded runs of the 30-epoch balanced-HGSO
> configuration average **0.7624** (sd 0.0201) versus **0.7764** (sd 0.0075)
> at 10 epochs. 30 epochs is ~1.4pp WORSE and ~2.7× more variable; no seeded
> run reproduced 0.7987. **The 0.7987 figure was a favourable draw and must
> not be quoted as a result.** The project's honest A3CAD baseline is
> ≈0.776-0.778 accuracy, leaving a ~6.4pp gap to Dong's 0.8413.

**Side observation on the minority classes**, consistent across all six runs
and independent of the variance problem: U2R recall is systematically higher
for no-FS (0.404–0.442) than for HGSO (0.192–0.308), and R2L likewise favours
no-FS in the earlier full-data runs. The 51-feature HGSO subset appears to
discard features that the smallest classes depend on — which lines up with
Phase B's observation that the full feature set generalises better to shifted
minority classes.

### C.8 — Data-loss incident during C.7 (reported, not worked around)

The 20-epoch HGSO resweep run overwrote
`data/processed/nslkdd_a3cad_balanced/a3cad_result.pkl`, which held the cached
`y_pred` of the **original 10-epoch balanced-HGSO run (0.7762 / 0.7546)** —
one of the seven inputs to the Phase C.2 minority-override ensemble.

Root cause: `run_logger`'s permanent-snapshot guarantee only covers runs made
*after* the logger was added (2026-07-26). The 10-epoch balanced run dates
from 2026-07-16 and was therefore never snapshotted, while `a3cad.py` still
writes every same-config run to the same shared path. C.3's note that
"no more manual backing-up needed" was true for new runs and wrong for
pre-existing ones.

Detected mid-session; the remaining six Phase C.2 prediction files were copied
to `data/processed/_phaseC2_originals/` before the no-FS resweep run could
overwrite the seventh (that copy was taken with ~25 minutes to spare). The
`nslkdd_a3cad_balanced` predictions are **not recoverable** — its headline
metrics survive in this log but the per-sample array does not, so Phase C.2's
0.8013 / 0.7933 figure can no longer be recomputed bit-for-bit.

A replacement 10-epoch balanced-HGSO run was made later in the session
(0.7856 / 0.7644, recall 0.959/0.827/0.668/0.204/0.308). It is a *replacement,
not the original* — unseeded, and it lands 0.94pp above the destroyed run's
0.7762. It restores a usable member for the ensemble and doubles as the
same-session epoch anchor that corrected C.7.

`ensemble_analysis.py` was also repaired: its `ROOT` was hardcoded to the
2026-07-26 sandbox mount path and could not run locally at all. It now
resolves paths relative to the script and defaults to reading the archived
Phase C.2 inputs, falling back to the live directories per model.

### C.9 — Validating the minority-override ensemble rule (C.2's open caveat)

**The question.** Phase C.2 reported 0.8013 acc / 0.7933 F1 from a rule that
takes the 7-model majority vote as a base but defers to the balanced-sampling
models whenever either calls R2L or U2R. The rule was designed after
inspecting which models had nonzero minority recall *on KDDTest+*, and then
scored on that same KDDTest+ — test-set-informed rule selection. This section
checks it properly.

**Protocol.** New files: `holdout_split.py`, `holdout_train.py`,
`holdout_ensemble.py`.

1. Stratified 90/10 split of `data/processed/nslkdd/train_X.npy` (seed 42),
   reusing the "10% train hold-out, test untouched during selection"
   methodology from the earlier lr × t_max sweep rather than inventing a new
   one. Indices only, in `data/processed/_holdout90/split_idx.pkl` — the
   122-feature, HGSO-51 and seed123-51 training arrays are row-aligned
   (verified), so one split serves all feature variants.
   Result: 113,375 train / 12,598 validation, the latter holding
   **100 R2L and 5 U2R** rows.
2. **Four** A3CAD variants retrained on the 90% slice at 10 epochs (matching
   C.2's configuration): HGSO and no-FS, each balanced and faithful. C.3's
   task queue asked for the two balanced ones; the two faithful ones were
   added because a majority vote over two models is degenerate — a base vote
   needs at least three members for the rule to mean anything. The existing
   checkpoints could not be reused for any of this: they trained on 100% of
   the training data, so scoring them on a slice of it is in-sample.
3. Rule re-derived on the validation slice only (`holdout_ensemble.py`,
   same logic as `ensemble_analysis.py`, different data source), then applied
   once to KDDTest+.

**Per-model, all trained on the 90% slice:**

| Model | VAL acc | VAL F1 | VAL recall N/DoS/Probe/R2L/U2R | TEST acc | TEST F1 |
|---|---|---|---|---|---|
| a3cad_hgso | 0.9883 | 0.9880 | 0.991/0.998/0.954/0.780/0.000 | 0.7642 | 0.7176 |
| a3cad_nohgso | 0.9939 | 0.9935 | 0.997/0.998/0.991/0.680/0.000 | 0.7414 | 0.7026 |
| a3cad_hgso_bal | 0.9752 | 0.9790 | 0.960/0.995/0.985/0.960/0.600 | 0.7543 | 0.7365 |
| a3cad_nohgso_bal | 0.9843 | 0.9861 | 0.975/0.998/0.986/0.960/0.800 | 0.7639 | 0.7382 |

**Step A — derive on validation (KDDTest+ untouched):**

| | acc | F1 | recall N/DoS/Probe/R2L/U2R |
|---|---|---|---|
| majority-vote base | 0.9917 | 0.9924 | 0.988/0.998/0.993/0.950/0.600 |
| minority-override | 0.9789 | 0.9839 | 0.964/0.997/0.991/0.970/0.800 |
| **delta** | **−0.0129** | **−0.0086** | **rule HURTS** |

**Step B — apply that same rule once to KDDTest+, same 90%-trained models:**

| | acc | F1 | recall N/DoS/Probe/R2L/U2R |
|---|---|---|---|
| majority-vote base | 0.7614 | 0.7312 | 0.927/0.826/0.665/0.131/0.269 |
| minority-override | 0.7704 | 0.7555 | 0.920/0.822/0.637/0.252/0.596 |
| **delta** | **+0.0089** | **+0.0243** | **rule HELPS** |

**Reference — literal C.2 setting (full-data models, 7-way vote), not a
validation:** base 0.7751 / 0.7348 → override **0.8079 / 0.7996** (+3.28pp
acc / +6.48pp F1). This is 0.8079/0.7996 rather than C.2's 0.8013/0.7933
because the 10-epoch balanced-HGSO member was destroyed (C.8) and the
30-epoch run stands in for it; the original figure is not recomputable.

**Verdict — the rule is neither cleanly confirmed nor cleanly refuted, and
the reason is itself the finding.**

- **On the validation slice the rule is falsified: it actively hurts**
  (−1.29pp acc). But this is a *diagnosable* failure, not a verdict on the
  mechanism. The validation slice is drawn from the training distribution,
  where A3CAD is already near-perfect (97.5–99.4%) and R2L recall is
  0.68–0.96 *even without balanced sampling*. The minority-class collapse the
  rule was built to repair **does not exist in-distribution**. All the
  override can do there is inject false positives: the balanced models make
  280 and 212 minority calls across 12,598 validation rows that contain only
  105 genuine R2L/U2R samples.
- **A hold-out carved from the training set cannot validate a
  distribution-shift remedy.** NSL-KDD's minority-class problem is that
  KDDTest+'s R2L/U2R flows are largely *unknown subtypes* absent from
  training; any slice of the training data contains only known subtypes by
  construction. This is a structural limitation of the protocol C.3
  specified, and it applies to any future rule aimed at the unknown-subtype
  gap — worth recording before more effort goes into train-split validation.
- **The strongest honest evidence is Step B**, which is a legitimately clean
  end-to-end run: models that never saw the validation rows or the test set,
  a pre-declared rule, applied once. There the override **does help**
  (+0.89pp acc / +2.43pp F1), lifting R2L recall 0.131 → 0.252 and U2R
  0.269 → 0.596. So the *direction* of C.2's effect replicates.
- **But the effect size does not.** C.2's headline was +3.28pp acc / +6.48pp
  F1 in the test-informed configuration versus +0.89pp / +2.43pp measured
  cleanly — the reported benefit is roughly **2.5–3.5× larger than the clean
  estimate**. Part of the difference is the base being a 4-model rather than
  7-model vote, so the two blocks are not strictly comparable; but the
  direction of the bias is what the C.2 caveat predicted.
- Step B still is not fully independent: the rule's *structure* was chosen in
  C.2 with knowledge of KDDTest+, and Step B re-applies that structure to
  fresh models. It shows the structure transfers across model instances; it
  does not show the structure would have been discovered without test-set
  knowledge.

**What should be reported:** the minority-override ensemble as a
reproduction+ technique that gives roughly **+1pp accuracy / +2.4pp F1** over
its own base vote, citing 0.7704 / 0.7555 from the clean pipeline. **The
0.8013 / 0.7933 figure should not be quoted as a headline result** — it is a
test-informed upper bound, and it is no longer exactly reproducible.

---

## Phase D — Systematic Improvement Program (2026-07-26 onward)

Plan: `docs/progress_logs/PHASE_D_PLAN.md`. Approved for full execution
(seed repeats, shift-aware validation, and a literature hypothesis ladder).
The plan's diagnosis section supersedes several earlier framings — see
Decisions 41-43.

### D.0 — Infrastructure and correctness (complete)

`label_maps.py` (label conventions + subtype arrays), `--seed` on `a3cad.py`
with per-seed output directories, `paper_compare.py` (confusion matrix, error
budget, per-subtype recall, paper deltas), `shift_split.py` (shift-aware
validation split), `a3cad_ext.py` (reproduction+ mechanisms, leaving
`a3cad.py` faithful), `d_experiment.py` (runner), `run_batch.py`.

**Seeding does not make A3CAD deterministic.** Weight init and epoch sampling
are now seeded, but 12 asynchronous worker threads interleave under the OS
scheduler, and serialising them would change the algorithm. Corollary for
scheduling: two training jobs must never run concurrently on this 12-core
machine, since contention changes interleaving and makes runs incomparable.

### D.1 — Seeded baselines: the noise floor, measured (complete)

Three seeds per configuration, HGSO features, KDDTest+ (`fixed` label map).

| Configuration | Accuracy mean ± sd | range | F1 mean ± sd |
|---|---|---|---|
| HGSO, balanced, 10 ep | **0.7764 ± 0.0075** | 1.48pp | 0.7552 ± 0.0079 |
| HGSO, balanced, 30 ep | 0.7624 ± 0.0201 | **4.02pp** | 0.7479 ± 0.0100 |
| HGSO, faithful, 10 ep | 0.7783 ± 0.0044 | 0.87pp | 0.7393 ± 0.0098 |

Per-seed accuracy: balanced-10ep {0.7747, 0.7698, 0.7846};
balanced-30ep {0.7429, 0.7831, 0.7613}; faithful-10ep {0.7740, 0.7782, 0.7827}.

**Finding 1 — the C.7 "best result" does not survive replication, and the
epoch question is settled against 30 epochs.** Phase C reported 0.7987 from a
single 30-epoch balanced-HGSO run and called it the project's best A3CAD
result. Three seeded runs of that exact configuration average **0.7624**, i.e.
**1.4pp WORSE** than 10 epochs, and none of the three reaches 0.79. The 0.7987
was a favourable draw from the highest-variance configuration in the sweep.
C.7 had already retracted the "30 epochs helps" claim as unproven; D.1 goes
further and shows the effect runs the other way.

**Finding 2 — longer training buys variance, not accuracy.** The 30-epoch
configuration's spread (sd 0.0201, range 4.02pp) is roughly 2.7× the
10-epoch one. Any single-run comparison at 30 epochs is close to
uninformative, which is exactly the trap C.7 fell into.

**Finding 3 — balanced sampling trades accuracy for F1, and is the only thing
that produces nonzero U2R recall.** Balanced and faithful are tied on accuracy
(0.7764 vs 0.7783, well inside noise) but balanced is +1.6pp on F1
(0.7552 vs 0.7393). The per-class picture explains it: faithful gets
R2L 0.023-0.105 and **U2R 0.000 in all three seeds**, while balanced gets
R2L 0.197-0.205 and U2R 0.164-0.328. Balanced sampling buys minority recall
at a small cost in Normal/DoS recall.

**Finding 4 — the honest current baseline is ≈0.776-0.778 accuracy**, not the
0.7987 quoted at the end of Phase C. Against Dong's 0.8413 the gap is
**≈6.4pp**, wider than the 4.3pp implied by the unreplicated best run.

**Noise floor for Phase D:** sd 0.4-0.8pp for 10-epoch configurations
(2.0pp at 30 epochs). With n=3 the standard error is ≈0.4pp, so a candidate
must clear roughly **+1pp mean accuracy over three seeds** to be credible.
Single-run screening is therefore used only to RANK hypotheses on the
shift-validation split, where the targeted effects (e.g. guess_passwd recall
0.038 → ?) are far larger than the noise; anything promoted from screening is
re-run with three seeds before it is believed.

### D.2 — Hypothesis ladder: screening results

All screening runs used the **shift-aware validation split only** — KDDTest+
was not touched. 51 HGSO features, 10 epochs, seed 1. Selection metric is
macro-recall (the split is deliberately minority-enriched, so its accuracy is
not comparable to KDDTest+).

| Run | acc | macro-R | F1 | recall N/DoS/Probe/R2L/U2R | unseen | `guess_passwd` |
|---|---|---|---|---|---|---|
| baseline faithful | 0.7474 | 0.4499 | 0.7289 | 0.999/0.373/0.840/0.038/0.000 | 0.503 | 0.000 |
| baseline class-balanced | 0.7249 | 0.6853 | 0.7192 | 0.962/0.452/0.715/0.698/0.600 | 0.471 | 0.846 |
| H1 inv-freq reward, p=0.5 | 0.7229 | 0.4345 | 0.6966 | 0.975/0.310/0.850/0.038/0.000 | 0.470 | 0.000 |
| H1 inv-freq reward, p=0.25 | 0.7347 | 0.4383 | 0.7154 | 0.995/0.354/0.824/0.019/0.000 | 0.479 | 0.000 |
| H2 asymmetric reward | 0.7332 | 0.4369 | 0.7083 | 0.995/0.325/0.846/0.019/0.000 | 0.476 | 0.000 |
| **H5 subtype resampling** | **0.7682** | **0.7307** | **0.7747** | 0.983/0.414/0.855/**0.868**/0.533 | **0.539** | **1.000** |
| H5 + H1 combined | 0.7619 | 0.6279 | 0.7717 | 0.954/0.439/0.850/0.830/0.067 | 0.548 | 0.846 |

H3 (post-hoc logit adjustment, applied to the faithful checkpoint — no
training required) swept tau ∈ {0.25, 0.5, 1.0}: accuracy 0.7468 / 0.7465 /
0.7456, macro-recall 0.4496 / 0.4493 / 0.4487, **R2L recall 0.038 at every
tau** — indistinguishable from no adjustment.

(DoS recall is low for every run on this split by construction: `back` and
`pod` are held out of training entirely to create the unseen-subtype regime.)

**H5 confirmed as the winner; H1, H2 and H3 falsified.** And the three
failures share one mechanism, which is the more interesting result:

> **Interventions that reweight the DECISION do not work on A3CAD; only
> interventions that change what the agent SEES do.**
>
> - **H1/H2 fail because of Decision 34.** In Eq.1, `a*_t` is the action the
>   agent *selected*, not the ground-truth label. A class-dependent reward
>   only pays out when that class is selected — so a class the policy never
>   selects never earns its bonus, and the reweighting cannot bootstrap it.
>   R2L recall stayed at 0.019-0.038 under every reward scheme tried. This is
>   a structural property of the paper's own loss formulation, not a tuning
>   failure, and it means the standard DRL-IDS remedy (Lopez-Martin 2020's
>   inverse-frequency reward, cited in GAP_ANALYSIS §4.3 as the leading fix)
>   **does not transfer to A3CAD**.
> - **H3 fails because the policy is saturated.** DMNN's softmax output is
>   near one-hot, so the log-probability gap between Normal and R2L is on the
>   order of 18 nats, while the largest prior correction available
>   (tau=1) is only ~4 nats. Post-hoc prior correction is arithmetically
>   too small to flip these decisions.
> - **H5 works because it changes the training distribution the agent
>   actually experiences**, which is also why plain class-balanced sampling
>   worked partially. H5 simply targets the right granularity.

**H5's specific effect is exactly what Decision 42 predicted.**
`guess_passwd` recall goes **0.000 (faithful) → 0.846 (class-balanced) →
1.000 (subtype-balanced)**, and R2L overall 0.038 → 0.698 → 0.868. Class-level
balancing gives R2L its fair share of samples but spends ~89% of that budget
on `warezclient`; subtype-level balancing splits the budget across subtypes,
so the starved-but-test-critical `guess_passwd` finally gets trained on. H5
also has the best unseen-subtype recall (0.539), so it is not merely
memorising the held-out subtypes.

**Combining H5 with H1 is worse than H5 alone** (macro-recall 0.6279 vs
0.7307, U2R 0.067 vs 0.533) — consistent with H1 being inert-to-harmful here.
Logged as a negative result; no stacking.

### D.3 — Confirming H5 on KDDTest+: the validation gain does not transfer

H5 promoted to the reporting configuration: full KDDTrain+, 3 seeds, evaluated
once on KDDTest+ per seed.

| Run | acc | F1 | macro-R | recall N/DoS/Probe/R2L/U2R | `guess_passwd` | `warezmaster` |
|---|---|---|---|---|---|---|
| H5 HGSO seed 1 | 0.7830 | 0.7643 | 0.5755 | 0.953/0.813/0.707/0.211/0.194 | 0.066 | 0.553 |
| H5 HGSO seed 2 | 0.7798 | 0.7488 | 0.5702 | 0.952/0.850/0.678/0.117/0.254 | 0.001 | 0.354 |
| H5 HGSO seed 3 | 0.7864 | 0.7609 | 0.5695 | 0.953/0.847/0.698/0.155/0.194 | 0.006 | 0.449 |
| **H5 HGSO, 3-seed mean** | **0.7830 ± 0.0033** | **0.7580 ± 0.0082** | | | | |
| H5 **no-FS**, seed 1 | 0.7803 | **0.7721** | 0.6372 | 0.919/0.822/0.703/**0.280**/**0.463** | **0.315** | 0.434 |

Against the D.1 class-balanced baseline (0.7764 ± 0.0075 acc, 0.7552 ± 0.0079
F1): **+0.66pp accuracy, +0.28pp F1**. D.1's criterion for credibility was
≈+1pp over three seeds, so **H5's benefit on KDDTest+ is not established** —
it sits inside the noise band despite a decisive win on the selection split.

**The transfer failure is the finding.** `guess_passwd` recall was **1.000 on
the shift-validation split and 0.001-0.066 on KDDTest+**. Investigating that
produced Decision 44: train and test `guess_passwd` are near-inverted on the
connection-state features (`flag_SF` 0.038 → 0.975, `rerror_rate`
0.925 → 0.026) — training instances are rejected/reset connections, test
instances are established sessions. Resampling can change how often the model
sees the 53 training rows; it cannot make them representative of 1,231 test
rows with an inverted signature.

**This is also a limitation of my own D.0.5 split design, stated plainly.**
`shift_split.py` faithfully reproduced two of the three regimes — frequency
inversion and unseen subtypes — but its validation `guess_passwd` rows were
drawn from the *training* pool, so they carried **no within-subtype covariate
shift**. The split therefore overestimated H5. A future version must hold out
subtype instances by their feature signature (or by capture session), not just
by subtype name. Logged rather than quietly patched: the split did its job for
unseen-subtype generalisation and misled on within-subtype shift, and both
halves of that need to be on the record.

**Secondary observation (RETRACTED by D.4 — see below):** the single no-FS seed
posted the best F1 of the project (0.7721) and recovered `guess_passwd` at
0.315. That did not survive replication.

### D.4 — Replication of the D.3 secondary claim: retracted

| Configuration | Accuracy (mean ± sd) | F1 (mean ± sd) | n |
|---|---|---|---|
| **HGSO + subtype resampling** | **0.7830 ± 0.0033** | **0.7580 ± 0.0082** | 3 |
| HGSO + class resampling (D.1) | 0.7764 ± 0.0075 | 0.7552 ± 0.0079 | 3 |
| no-FS + subtype resampling | 0.7657 ± 0.0210 | 0.7523 ± 0.0239 | 3 |
| no-FS + class resampling | 0.7528 ± 0.0252 | 0.7431 ± 0.0298 | 2 |

**Retraction.** D.3's "no-FS gives the best F1" was a single-seed artifact for
the third time in this project: the three no-FS + subtype seeds are
{0.7803, 0.7752, 0.7417} accuracy and {0.7721, 0.7590, 0.7257} F1. The mean
(0.7657 / 0.7523) is *worse* than HGSO on both metrics, with 6× the variance.
`guess_passwd` recall across those seeds was {0.315, 0.058, 0.248} — the 0.315
highlighted in D.3 was the top of a very wide spread.

**What survives.** Feature selection does trade overall accuracy against
minority recall, consistently across seeds: no-FS + subtype averages R2L 0.249
/ U2R 0.413 / `guess_passwd` 0.207, versus HGSO + subtype at 0.161 / 0.214 /
0.024. So the 51-feature HGSO subset does discard information the rare R2L
subtypes need — but keeping those features costs more elsewhere than it gains,
and adds substantial variance.

**Significance testing (Welch, n=3).** HGSO+subtype vs HGSO+class:
t = 1.41, **p = 0.26 — not significant**. no-FS+subtype vs HGSO+subtype:
t = −1.41, p = 0.29. **So H5's headline benefit on KDDTest+ is not
statistically established either**, notwithstanding its decisive win on the
selection split. Best honest statement: H5 is the best-performing
configuration measured (0.7830, and the lowest variance of any configuration
tested), but its advantage over class-balanced sampling is within noise at
n=3.

### D.5 — Why the remaining gap is a representation ceiling (Decision 45)

Rather than continue down the hypothesis ladder, the residual errors were
tested directly for learnability. Three independent model families on the same
122-feature data:

| Model | Test accuracy |
|---|---|
| 5-class RandomForest (300 trees, balanced) | 0.7476 |
| 1-NN on raw training data | 0.7524 |
| **A3CAD, HGSO + subtype resampling (ours)** | **0.7830** |
| Dong 2024, A3CAD + HGSO | 0.8413 |

**Our reproduction outperforms both classical baselines on identical data**,
and all three families land in a 0.748-0.783 band.

The failing rows are provably Normal-like in this representation. 1-NN — a
pure memoriser, hence an upper bound on local learnability — assigns *Normal*
to `guess_passwd` 100%, `mailbomb` 100%, `snmpgetattack` 100%, `snmpguess`
99%, `processtable` 84%, `warezmaster` 81%. A RandomForest **binary**
Normal-vs-Attack detector with balanced class weights — the ceiling for any
two-stage design — flags them as attacks at 0.000-0.009.

**This forecloses the rest of the ladder on evidence:**
- **H7 (two-stage binary → multiclass): dead.** The binary stage cannot detect
  these attacks at all; a perfect type-classifier behind it would receive
  nothing to classify.
- **H8 (open-set / novelty detection): dead.** These rows are not outliers —
  they sit *inside* the Normal manifold, which is why 1-NN assigns them to
  Normal. An anomaly score keyed on "unlike Normal" cannot separate them.
- **H4/H6 (focal loss, SMOTE/ADASYN): foreclosed by Decision 44.** Every such
  method reweights or interpolates the same 53 `guess_passwd` training rows,
  whose feature signature is inverted relative to the 1,231 test rows.
- **H9 (stacked ensemble): still open but insufficient.** C.9 measured its
  clean benefit at +0.89pp accuracy — real, but an order of magnitude short of
  the 5.8pp gap.

**Conclusion.** The ~3,300 undetectable rows are worth ≈14.6pp of accuracy.
Reaching 0.8413 from the paper's stated preprocessing and architecture is not
a matter of model choice — it requires information the 122 features do not
carry. Combined with GAP_ANALYSIS §4 (independently published DRL results on
the real KDDTest+ protocol cluster at 0.77-0.80, and no independent
reproduction of Dong's table exists), the most defensible reading is that
**0.8413 depends on something unstated in the paper** — a different
preprocessing, feature set, or evaluation protocol — and that our 0.7830 is at
the top of the honestly-reproducible range.

### D.6 — Protocol probe: can a different evaluation protocol explain 0.8413?

Phase D.5 showed 0.8413 is unreachable on the official protocol from the
paper's stated features. The obvious follow-up is which protocol *would*
produce it — NSL-KDD results in the literature vary enormously with the
train/test convention, and several common choices inflate scores. RandomForest
was used as the probe (minutes rather than hours; its offset from A3CAD on the
official protocol is known, so protocol *differences* read across).
`protocol_probe.py`.

| Protocol | RF accuracy | RF F1 | vs paper |
|---|---|---|---|
| P1 official (KDDTrain+ → KDDTest+) | 0.7487 | 0.7094 | −9.3pp |
| P1 + retaining the `difficulty` column | 0.7653 | — | −7.6pp |
| P2 random 80/20 of KDDTrain+ only | **0.9983** | 0.9982 | +15.7pp |
| P3 pooled train+test, random 80/20 | **0.9931** | 0.9932 | +15.2pp |
| P4 KDDTrain+ + 10% of KDDTest+ | 0.9622 | 0.9613 | +12.1pp |
| P4 KDDTrain+ + 25% of KDDTest+ | 0.9691 | 0.9686 | +12.8pp |
| P4 KDDTrain+ + 50% of KDDTest+ | 0.9750 | 0.9748 | +13.4pp |

**Finding: no common protocol shortcut explains 0.8413 — and this partly
defends the paper.** The simplest suspicion about an unreproducible NSL-KDD
number is that the split leaked. It did not, or at least not in any of these
ways: every leakage variant tested **overshoots massively**, landing at
0.96–0.998, 12–16pp *above* the paper. A random split of KDDTrain+ alone gives
0.9983. Meanwhile every legitimate variant undershoots.

**0.8413 sits in a band that none of these protocols produces** — well above
the official protocol's ceiling (0.749 RF / 0.783 A3CAD / 0.7524 1-NN) and
well below every leakage protocol. So it is not explained by a pooled split,
by partial test leakage, by an in-distribution split, or by retaining the
`difficulty` column (which is worth only +1.7pp, not the ~+9pp required).

This narrows what the unstated ingredient can be: it must be something that
adds roughly 6pp of *genuine* generalisation to shifted attack subtypes
without collapsing the problem into the in-distribution regime. Different
pre-processing yielding a richer feature space is the leading remaining
candidate — the paper's 122-feature count matches ours exactly, but feature
*construction* (scaling, encoding of `service`/`flag`, or additional derived
features) is not specified in enough detail to verify.

### Phase E — UNSW-NB15 and AWID (2026-07-27/28)

HGSO was rerun on both under the corrected algorithm (Decision 26); the
previous outputs had been archived as invalid (Decision 31). Selected feature
counts: **UNSW 79/204** (paper: 164), **AWID 14/49**. Both come in well below
the paper's counts — the same pattern as NSL-KDD (51 vs the paper's 91), now
observed on all three datasets.

Model runs used `t_max=32` (≈5× faster at equal validation accuracy at this
scale) on 1.78M/1.80M-row datasets; 6 runs, 963 minutes total.

| Dataset | Model | Accuracy | F1 | Trivial baseline | Δ vs trivial | Classes predicted |
|---|---|---|---|---|---|---|
| AWID | A3CAD + HGSO | 0.9221 | 0.8847 | 0.9221 | **+0.0000** | **1 of 4** |
| AWID | A3CAD w/o FS | 0.8509 | 0.8668 | 0.9221 | −0.0712 | 3 of 4 |
| AWID | DQL | 0.9223 | 0.8853 | 0.9221 | +0.0002 | ~1 of 4 |
| UNSW | A3CAD + HGSO | 0.9723 | 0.9650 | 0.8735 | +0.0988 | 4 of 10 |
| UNSW | A3CAD w/o FS | 0.9712 | 0.9619 | 0.8735 | +0.0977 | 4 of 10 |
| UNSW | DQL | 0.9746 | 0.9672 | 0.8735 | +0.1011 | 5 of 10 |

**Finding 1 — the faithful configuration collapses on AWID.** A3CAD + HGSO
predicts **Normal for all 575,643 test rows**: per-class recall
[1.0, 0.0, 0.0, 0.0], accuracy identical to the all-Normal baseline to four
decimals. DQL collapses the same way (99.97% Normal predictions). This is the
majority-class capture already documented for IA3C (Decision 36) and DRL-IDS
(Challenge 11): AWID training is 91% Normal and A3CAD's paper-stated +1/0
reward is class-blind, so all-Normal is reward-optimal.

**Finding 2 (Decision 46) — on these datasets the paper's own metrics cannot
detect the collapse.** On AWID, the degenerate all-Normal model scores
**0.9221 accuracy / 0.8847 weighted F1**, which is *better on both metrics*
than the no-FS model that genuinely detects Flooding at 0.926 recall
(0.8509 / 0.8668). Weighted metrics are dominated by the 92% Normal class.
Dong reports precisely these four weighted metrics for AWID (0.9921/0.9923)
and does not publish an AWID confusion matrix. **Consequence: no AWID or UNSW
result in this project — or in the paper — is interpretable without per-class
recall alongside it.** Every table in this log now reports the trivial
baseline and the class count.

**Finding 3 — the UNSW numbers are not comparable to the paper's.** Our UNSW
arrays come from a 70/30 stratified split of the raw part files (Decision 5),
which is **in-distribution**, unlike NSL-KDD's official train/test split with
its 17 unseen subtypes. Our 0.9723 therefore *exceeds* the paper's 0.9251, but
that is a statement about split difficulty, not about model quality, and it
must not be presented as beating the paper. It is consistent with the D.6
protocol probe, where removing distribution shift moved NSL-KDD from 0.749 to
0.998. Resolving this needs the official UNSW-NB15 train/test CSVs, whose
8-feature discrepancy was the reason for Decision 5 in the first place — a
genuine trade-off, still open.

**Finding 4 — class imbalance context for the paper's targets.**
~~UNSW test is 87.35% Normal... the paper's headline figures are +5.2pp (UNSW)
and +7.0pp (AWID) over a degenerate classifier.~~

> **CORRECTED 2026-07-28 (Decision 49).** The UNSW half of this claim was
> wrong, because it used OUR split's class balance rather than the paper's.
> The paper uses the **official** UNSW split (175,341 / 82,332 — its stated
> sample counts), in which Normal is **44.94%** of the test set, not 87.35%.
> Against the correct baseline the paper's UNSW result is **+47.6pp over
> trivial**, not +5.2pp — a genuinely strong result, not a near-degenerate
> one. The 87.35%-Normal figure belongs to our raw-part-file 70/30 split
> (Decision 5) and describes only our own runs.
>
> The AWID half stands: AWID test is 92.21% Normal and the paper's 0.9921 is
> **+7.0pp** over trivial there.

So the corrected picture is: NSL-KDD (+41.1pp over trivial) and UNSW
(+47.6pp) are both substantive results in the paper; **AWID (+7.0pp) is the
one whose headline number carries little information**, and it is also the one
where the paper publishes no confusion matrix.

### Phase F — class-balanced sampling on UNSW/AWID (2026-07-28)

4 runs, 666 minutes. Reproduction+ (beyond the paper's text), applied because
the faithful configuration is uninformative on data this imbalanced.

| Dataset | Model | Acc | F1 | macro-R | Classes | Per-class recall |
|---|---|---|---|---|---|---|
| AWID | +HGSO, balanced | 0.8534 | 0.8510 | 0.249 | 3 of 4 | 0.923/0.000/0.073/0.000 |
| AWID | **w/o FS, balanced** | 0.9125 | **0.9203** | **0.620** | **4 of 4** | 0.949/0.846/0.149/0.536 |
| UNSW | **+HGSO, balanced** | 0.9605 | **0.9677** | 0.652 | **10 of 10** | 0.981/0.776/0.191/0.941/0.014/0.426/0.973/0.760/0.826/0.635 |
| UNSW | w/o FS, balanced | 0.8738 | 0.9201 | **0.672** | **10 of 10** | 0.878/0.816/0.344/0.275/0.606/0.413/0.973/0.807/0.841/0.769 |

**Finding 1 — balanced sampling converts both datasets from degenerate to
functional.** AWID goes from **1 of 4** classes predicted (all-Normal collapse)
to **4 of 4** with macro-recall 0.620 — Injection 0.846, Flooding 0.536, first
nonzero values on this dataset. UNSW goes from **4 of 10** to **10 of 10**
classes with macro-recall 0.65-0.67, including Worms (0.635-0.769) and
Shellcode (0.826-0.841), the two rarest classes (0.01% and 0.06% of test).
The Phase D conclusion — that what works on A3CAD is changing *what the agent
sees*, not reweighting its decision — transfers to both other datasets.

**Finding 2 (Decision 47) — HGSO is actively harmful on AWID.** With balanced
sampling held constant, HGSO's 14 features give macro-recall **0.249** and
3 of 4 classes, versus **0.620** and 4 of 4 for the full 49 features. HGSO
discards features Injection and Flooding depend on: Injection recall
0.000 → 0.846 and Flooding 0.000 → 0.536 purely from removing feature
selection. The paper claims HGSO *improves* A3CAD on AWID (0.9743 → 0.9921).
We measure the opposite sign on the classes that matter. On UNSW, HGSO's
79 features give higher accuracy/F1 (0.9605/0.9677 vs 0.8738/0.9201) but
slightly *lower* macro-recall (0.652 vs 0.672) — the same accuracy-versus-
minority-recall trade-off seen on NSL-KDD, not a clear win either way.

**Finding 3 — the AWID gap remains large and is not explained by the collapse.**
Best AWID configuration is 0.9125 / 0.9203 (w/o FS, balanced) against the
paper's 0.9743 w/o FS and 0.9921 with HGSO. Even after fixing the degenerate
behaviour, AWID trails by ~6-8pp, and the trailing configuration is the one
that *removes* the paper's feature-selection stage.

**Finding 4 — the accuracy/F1 inversion recurs.** On AWID the balanced no-FS
model has *lower* accuracy than the collapsed model (0.9125 vs 0.9221) while
being incomparably better as a detector (macro-recall 0.620 vs 0.250, 4 classes
vs 1). This is Decision 46 again: on these datasets accuracy rewards
collapse. Macro-recall and the class count are the honest metrics.

### Phase D summary — 2026-07-27

**24 training runs** (9 baseline seeds, 7 hypothesis screens, 3 logit-adjust
evaluations, 7 confirmation runs), all logged with `--notes` and snapshotted.

**Best measured configuration: A3CAD + HGSO + subtype-aware resampling,
0.7830 ± 0.0033 accuracy / 0.7580 ± 0.0082 F1** (n=3). Gap to Dong's 0.8413:
**−5.8pp**.

**Confirmed**
- Subtype-aware resampling is the best configuration measured, with the lowest
  variance of any tested — though its advantage over class-balanced sampling
  is not significant at n=3 (p=0.26).
- The paper's own text reports weak R2L/U2R (Decision 41), so its 84.13%
  cannot rest on minority recall.
- R2L's dominant obstacle is a within-subtype covariate shift, quantified
  (Decision 44).
- The residual gap is a representation ceiling, shown with three model
  families (Decision 45). **Our A3CAD beats 1-NN (0.7524) and RandomForest
  (0.7476) on identical data.**
- A label bug (`ps` → U2R) fixed; the canonical convention reproduces the
  literature-standard KDDTest+ counts exactly (Decision 43).

**Falsified**
- H1 inverse-frequency reward and H2 asymmetric reward — inert, for a
  structural reason: Eq.1's `a*_t` is the *selected* action, so a class the
  policy never selects never earns its bonus. The remedy GAP_ANALYSIS §4.3
  proposed from Lopez-Martin 2020 **does not transfer to A3CAD**.
- H3 post-hoc logit adjustment — the policy is saturated (~18-nat gap versus
  a ~4-nat correction).
- H7 two-stage and H8 open-set — foreclosed by Decision 45.
- H4/H6 focal loss and SMOTE — foreclosed by Decision 44.
- Phase C's 0.7987 "best result" (by D.1) and D.3's no-FS F1 claim (by D.4) —
  both single-seed artifacts.

**Methodological corrections made during Phase D**
- Three separate single-run claims were overturned by replication. Every
  A3CAD headline number in this log is now a 3-seed mean ± sd.
- My own shift-aware validation split was found to overestimate H5, because it
  reproduced frequency inversion and unseen subtypes but not within-subtype
  covariate shift. Logged rather than quietly patched.

**Proposed next — need approval**
1. **Report-writing on the current evidence.** The specification-completeness
   narrative plus the Decision 44/45 ceiling analysis is arguably a stronger
   contribution than further tuning: it explains *why* the number is not
   reachable rather than merely failing to reach it.
2. **UNSW-NB15 / AWID.** Untouched. The Phase D infrastructure (seeds,
   `paper_compare`, subtype resampling) transfers directly.
3. **Probe whether 0.8413 is reachable under a different protocol** — e.g. a
   random train/test split instead of the official one, or retaining
   `difficulty`. This tests the "something unstated" hypothesis directly. It
   is *not* a reproduction and must be labelled a protocol probe.
4. H9 stacked ensemble under the clean C.9 protocol (+0.89pp measured — real
   but insufficient alone).

---

## Phase C completion summary — 2026-07-26 (autonomous session)

**Scope executed:** NSL-KDD only, per the session brief. 11 training runs, all
logged via `run_logger` with `--notes` and snapshotted under
`data/processed/_runs/nslkdd_a3cad/`. No UNSW-NB15 / AWID work, no new
architectures.

**Runs performed**

| # | Run | Result (acc / F1) |
|---|---|---|
| 1 | A3CAD, seed-123 HGSO mask, 10 ep | 0.7696 / 0.7339 |
| 2 | A3CAD, HGSO, balanced, 20 ep | 0.7799 / 0.7582 |
| 3 | A3CAD, HGSO, balanced, 30 ep | 0.7987 / 0.7752 — **not reproducible, see D.1** |
| 4 | A3CAD, no-FS, balanced, 20 ep | 0.7445 / 0.7214 |
| 5 | A3CAD, no-FS, balanced, 30 ep | 0.7561 / 0.7272 |
| 6 | A3CAD, HGSO, balanced, 10 ep (replacement + anchor) | 0.7856 / 0.7644 |
| 7 | A3CAD, no-FS, balanced, 10 ep (anchor) | 0.7606 / 0.7408 |
| 8–11 | 4 × A3CAD on the 90% hold-out slice (HGSO/no-FS × balanced/faithful) | val 0.975–0.994; see C.9 |

### Confirmed

- **HGSO restart fitness does not predict downstream accuracy** (C.6). The
  best-fitness mask (seed 123) trained to 0.7696 / 0.7339, statistically
  indistinguishable from seed 42. Searching for a better HGSO seed is a dead
  end — closed with evidence.
- **The minority-override ensemble's *direction* replicates on a clean
  pipeline** (C.9). Step B — models trained without the validation rows, a
  pre-declared rule, applied once to KDDTest+ — gives +0.89pp acc / +2.43pp
  F1 over its base vote, lifting R2L recall 0.131 → 0.252 and U2R
  0.269 → 0.596.
- **A3CAD is near-perfect in-distribution and the entire gap is distribution
  shift** — re-confirmed independently here: the 90%-trained models score
  0.975–0.994 on a held-out slice of training data versus 0.741–0.764 on
  KDDTest+, and their R2L recall is 0.68–0.96 in-distribution versus
  0.13–0.25 on test.
- **Run-to-run variance measured directly**: two same-config replicate pairs
  differ by 0.94pp and 1.65pp accuracy, so identical configurations vary by
  ~1–1.7pp — wider than the ±1–1.2pp previously assumed.

### Falsified / corrected

- **C.2's 0.8013 / 0.7933 headline does not hold up as a clean estimate**
  (C.9). Measured without test-set-informed selection the same mechanism is
  worth +0.89pp / +2.43pp, not +3.28pp / +6.48pp — the reported benefit was
  roughly 2.5–3.5× the clean effect. The figure is also no longer exactly
  reproducible (C.8). It should not be quoted as a headline number; use
  0.7704 / 0.7555 from the clean pipeline.
- **"More epochs helps / hurts under balanced sampling" — both directions
  falsified** (C.7). The first-pass reading of the four queued runs was an
  artifact of comparing this session's runs against another session's
  10-epoch baselines. With same-session anchors, no epoch effect survives the
  variance band in either feature set. The only defensible statement is
  negative: the sharp 30-epoch degradation seen under *unbalanced* training
  does not reproduce under balanced sampling.
- **A train-set hold-out cannot validate a distribution-shift remedy**
  (C.9). The rule *hurts* on the validation slice (−1.29pp) — but only
  because the minority-class collapse it repairs does not exist
  in-distribution. This is a structural limitation of the protocol C.3
  specified, and it invalidates train-split validation for any future rule
  aimed at the unknown-subtype gap.

### Incidents

- **One artifact was destroyed** (C.8): the original 10-epoch balanced-HGSO
  predictions, one of the seven Phase C.2 ensemble inputs. Cause: the
  `run_logger` snapshot guarantee only covers runs made after 2026-07-26,
  while `a3cad.py` still writes every same-config run to one shared path. The
  other six were archived to `data/processed/_phaseC2_originals/` mid-session,
  ~25 minutes before the next run would have taken a second one.
- `ensemble_analysis.py` could not run locally at all (hardcoded sandbox
  `ROOT`); fixed.

### Proposed next experiments — need approval

Nothing below was started. Ordered by value per unit of compute.

1. **Seed repeats before any further tuning** (≈9 runs/cell, ~6 h). Every
   A3CAD comparison in this project is n=1 against a ~1.7pp noise floor,
   which is why C.7 reversed itself. Adding a `--seed` flag and running 3–5
   seeds per configuration would put the epoch question, the HGSO-vs-no-FS
   question, and the 0.7987 "best result" claim on a real footing. **This is
   the highest-value next step** — without it, further single-run sweeps risk
   generating more artifacts.
2. **Fix the ensemble-validation protocol.** Since a train-set hold-out
   cannot exercise distribution shift (C.9), a valid check needs a validation
   set that *is* shifted — e.g. hold out entire R2L/U2R **subtypes** from
   training and validate on those, mimicking KDDTest+'s known/unknown split.
   This would let minority-class rules be designed and validated without ever
   touching KDDTest+.
3. **Retrain the 3 non-A3CAD members on the 90% slice** (DQL, IA3C, DRL-IDS;
   DRL-IDS is the expensive one at 5M timesteps). Would allow the full 7-way
   rule to be validated end-to-end rather than the 4-model A3CAD-only
   version used in C.9.
4. **Extend the epoch sweep past 30** for HGSO+balanced, but only after (1).
   The 30-epoch run was the highest single observation and the curve had not
   turned over; with seed repeats this is cheap to settle.
5. **Save every run to a variant-labelled path** rather than a shared
   per-config directory, closing the C.8 failure mode at the source.

Out of scope for this session and still requiring a decision from Ahmed
(flagged in the session brief as promising but unapproved): two-stage
binary→multiclass classification, SMOTE or other synthetic oversampling, and
any UNSW-NB15 / AWID work.

---

*Last updated: 2026-07-26 — Phase C completed locally by an autonomous Claude Code session: seed-123 HGSO trained (no benefit from better fitness), balanced-sampling epoch resweep run and then self-corrected via same-session anchors (no epoch effect survives the ~1.7pp noise floor), and the C.2 minority-override rule validated — direction replicates on a clean pipeline (+0.89pp acc / +2.43pp F1) but the 0.8013/0.7933 headline is a test-informed overestimate and should not be reported. One artifact was lost to a shared-output-path overwrite (C.8). Proposed next experiments listed above await approval.*
