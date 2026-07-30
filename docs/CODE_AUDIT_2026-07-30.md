# Line-by-line code audit — 2026-07-30

Full re-verification of the codebase with fresh eyes, treating every
implementation claim as unproven. Motivated by the persistent gap between our
results and the paper's, on the hypothesis that the cause is a defect rather
than a property of the data.

**Two findings are significant enough to plausibly affect results. One of them
targets exactly the model with the largest gap.**

Severity key — **A**: affects reported results · **B**: correctness/hygiene ·
**C**: documentation or design smell.

---

## A-1. A3CAD selects actions from a dropout-perturbed policy, then scores them under a *different* dropout mask

**File:** `a3cad.py`, `_worker`, lines 199 / 219-221 / 244-245.

`local_model.train()` is set once at line 199 and never switched off during
rollout. DMNN contains **two `Dropout(0.2)` layers**. The worker then performs
three separate forward passes on the same states:

| Line | Purpose | Dropout mask |
|---|---|---|
| 220 | choose the action (`argmax`) | A |
| 244 | compute `log pi(a)` and `V(s_t)` for the loss | **B** |
| 245 | compute `V(s_t+1)` | **C** |

Three consequences, all real:

1. **The policy gradient is inconsistent.** The action is chosen under policy
   π_A but its log-probability is differentiated under π_B. A policy-gradient
   estimator requires both to come from the same policy. As written, the
   gradient updates a policy that did not select the action.
2. **The TD error compares two different value functions.** `V(s_t)` uses mask
   B and `V(s_t+1)` uses mask C, so `td = R - V(s)` mixes value estimates from
   two different sub-networks.
3. **"Greedy" selection is not greedy.** The argmax is taken over a randomly
   perturbed distribution, so it is an undocumented and uncontrolled form of
   exploration — on top of the entropy term that is supposed to provide it.

**Measured at initialisation** (`DMNN(51, 5)`, batch of 8): two `train()`-mode
passes on identical input disagree on the argmax for **1 of 8 samples**, differ
by **0.029 nats** in the log-probability of the chosen action, and give
`V(s)` estimates differing by **0.025**. In `eval()` mode the same passes are
bit-identical. The effect grows as the policy sharpens during training, since
dropping 20% of units from a confident policy perturbs it more.

**Why this is the leading suspect.** Cross-referencing the four models:

| Model | Has dropout | Calls `.eval()` during rollout | NSL-KDD gap |
|---|---|---|---|
| DQL | no | **yes** (`dql.py:153`) | **+0.08pp** |
| DRL-IDS | no | yes (`drl_ids.py:318`) | −2.2pp |
| IA3C | no | no — but harmless, no dropout | −6.8pp |
| **A3CAD** | **yes, ×2** | **no** | **−6.3pp** |

**A3CAD is the only model with dropout, and the only one where the missing
`eval()` has any effect.** The model that reproduces the paper exactly is also
the one that handles this correctly. That is not proof of causation, but it is
the single most suspicious asymmetry in the codebase.

It is also a plausible contributor to the **1.0–1.7pp run-to-run spread**,
which has repeatedly obscured genuine effects.

**Fix.** Use `eval()` for the rollout forward pass and `train()` only for the
update, matching `dql.py`; or better, keep one `train()`-mode forward pass and
reuse its outputs for selection, log-probability and value, so the estimator is
self-consistent. Both are cheap. **Not yet applied — this changes the faithful
reference implementation and must be measured against the current baseline of
0.7783 ± 0.0044 before being adopted.**

---

## A-2. HGSO's position update drifts systematically toward deselecting features

**File:** `hgso.py`, `fit`, line 393.

The global-best attraction term is

```
flag * r2 * alpha * (S[i] * best_pos - positions[i])
```

Solubility `S = K · H · P` is measured in our runs at **0.006 – 0.375**
(mean ≈ 0.23 early, ≈ 0.04 late). Positions live in **[0,1]** with a selection
threshold of 0.5. So `S · best_pos` is typically ≈ 0.1 — near the origin — and
the term reduces to approximately `−x`. The "attraction to the global best" is
in practice an attraction toward **zero**, i.e. toward deselecting features.

`flag` is ±1 with equal probability, so the drift is not obvious from the
expectation. It appears because the dynamics are asymmetric:

- `flag=+1`: `x ← x(1−r2) + 0.1·r2·x_best` — contracts toward ≈0.09, **below
  the 0.5 threshold**
- `flag=−1`: `x ← x(1+r2) − …` — expands upward but **clips at 1**, so upward
  excursions saturate and lose their memory while downward contraction
  accumulates.

**Simulated** with the real constants (122 features, 10 agents, 100
iterations, fitness held neutral to isolate the dynamics):

| iteration | mean position | features above threshold |
|---|---|---|
| init | 0.511 | 63 / 122 |
| 10 | 0.243 | 28 / 122 |
| 50 | 0.150 | 4 / 122 |
| 100 | 0.285 | 18 / 122 |

**Our implementation is faithful to the source.** Neggaz et al. 2020 Eq. 10 was
checked directly in the PDF and is exactly `x_bin = 1 if x > 0.5 else 0`, with
bounds stated as `[0,1]` — there is no sigmoid transfer function to recover,
which was the obvious alternative explanation.

**Implication for the reproduction.** Random initialisation puts ~50% of
features above threshold (61/122 on NSL-KDD). The dynamics push that *down* —
we observe 51/122, and the simulation shows the pressure is much stronger than
that. **Dong reports 91/122 (75%), which is above random initialisation.** The
algorithm as specified drifts away from that region, so the paper's feature
counts appear difficult to reach with the published update rule. The same
pattern holds on every dataset: 51 vs 91, 79 vs 164, 14 vs 29 — always fewer,
never more.

This supersedes the explanations in Decisions 20 and 26. Decision 26 fixed a
genuine constants bug (an effective gain ~100× too large), but the feature-count
gap survived it because the cause is this drift, which is inherent to Eq. 5
operating in a [0,1] binarisation domain.

---

## B-1. `batch_size` is dead code in both A3CAD workers

**Files:** `a3cad.py::_worker`, `a3cad_select.py::_worker_select`.

`batch_size` is an accepted parameter, is recorded in **every** logged run
config, and is exposed as `--batch_size` — but is never referenced in either
function body (verified by AST analysis). The real gradient batch is `t_max`
transitions, i.e. **5**, not the configured 32.

Consequences: `--batch_size` is a no-op, so any sweep over it produces
meaningless results; every run config in `results_log.csv` records a value that
had no effect; and the true batch is 6× smaller than the configuration
suggests, which is a plausible contributor to gradient noise and run variance.

A sweep over `t_max` ∈ {5, 32, 64} is queued (H.7) since `t_max` is the
parameter that actually controls this.

---

## B-2. The critic's log-step weight uses position *within* a 5-step window

**File:** `a3cad.py`, lines 276-277.

```python
step_nums   = torch.arange(1, T + 1)          # 1..5
critic_loss = (td.pow(2) * torch.log(step_nums + 1)).mean()
```

Eq. 2 weights the squared advantage by `log(n_t + 1)`, described as "the number
of steps per iteration". Our reading makes `n_t` the index *inside* the current
`t_max` window, so the 5th transition is weighted `log 6 / log 2 = 2.6×` more
than the 1st — and the pattern resets every 5 steps. Weighting by position in an
arbitrary window has no obvious justification.

The plausible alternative is that `n_t` is the *global* iteration counter, which
would make the weight approximately constant within a window and slowly
increasing over training — a very different schedule. The equation is ambiguous
and this reading was never tested against the alternative. Flagged, not changed.

---

## B-3. IA3C's actor destroys per-feature information

**File:** `ia3c.py`, `AttentionActor.forward`.

```python
E = self.embed(tokens) + self.feat_id   # shared Linear(1, 64) for EVERY feature
...
pooled = ctx.mean(dim=1)                # 122 x 64  ->  64
policy = softmax(self.out_proj(pooled))
```

Two capacity problems compound:

1. **A single shared scalar embedding** maps every feature's value through the
   same `Linear(1, 64)`. Feature identity enters only as an *additive* constant
   (`feat_id`), so the value transformation cannot differ per feature.
2. **Mean-pooling over the feature axis** collapses all 122 feature-tokens into
   one 64-dimensional vector before the classifier head, discarding which
   feature contributed what.

The classification head therefore sees a 64-dim average, against A3CAD's DMNN
which has 100-unit layers over the raw features. This fits IA3C's symptoms
precisely: worst NSL-KDD gap (−6.8pp) and macro-recall of **0.258** on UNSW,
where it learns Normal, Exploits and Generic and essentially nothing else.

Note this architecture is already a documented *reconstruction* (Decision 36) —
Zhou's attention operates over time steps of sequential windows, not over
features of one flow — so there is latitude to change it, but any change is
reproduction+ and must be labelled.

---

## C-1. DRL-IDS never steps the environment

**File:** `drl_ids.py`, line 237.

```python
idx = np.random.choice(n_train, batch_size, replace=True)
```

Rows are drawn directly from `X`; `env.step()` is never called and `make_env`
serves only as a data container, with its `shuffle=True` irrelevant. Rewards are
computed by calling `env.reward_fn` manually.

This is defensible — with γ=0 the problem is a contextual bandit, so there is no
temporal structure to exploit and random sampling is equivalent — and it
explains 5M timesteps completing in ~5 minutes. But it is an undocumented
deviation from "PPO2 interacting with an environment", and it means DRL-IDS is
better described as PPO-style supervised learning with a reward signal.

---

## Verified clean

Checked line by line and found correct:

- **`ids_env.py`** — reward is computed against the current sample *before* the
  pointer advances; `_order` indexing is consistent between `_obs_at` and
  `step`; terminal returns a zero observation and Decision 30 correctly avoids
  bootstrapping from it; `n_classes` is passed explicitly everywhere rather than
  inferred from a chunk that might not contain every class.
- **`preprocessing.py`** — `minmax_normalise` fits the scaler on training data
  only and applies it to test with no refit. One-hot encoding concatenates train
  and test before `get_dummies` purely to align the column vocabulary, which
  moves no label information across the split.
- **`dql.py`** — correct `eval()`/`train()` discipline, epsilon initialised once
  and decayed only in the exploration branch (Decision 27), no replay buffer or
  target network, matching Alavizadeh's Algorithm 1.
- **`a3cad.py` gradient handling** — `zero_grad(set_to_none=True)` before each
  backward prevents the accumulation bug of Challenge 16; the async push under
  lock gives each worker its own optimizer step, which is standard Hogwild-style
  A3C.
- No hardcoded absolute paths, no bare `except:`, no mutable default arguments,
  all 32 modules import cleanly.

---

## What to do next

1. **Test A-1.** Add an `eval()`-during-rollout variant behind a flag and run 3
   seeds against the 0.7783 ± 0.0044 baseline. Cheapest test of the most
   suspicious finding. **This is the highest-value experiment remaining.**
2. **Report A-2 as a result, not a bug.** The drift is a property of the
   published algorithm and it explains a discrepancy open since Decision 20 —
   the paper's feature counts sit on the wrong side of the algorithm's own
   dynamics. This belongs in the write-up.
3. **B-1** — either implement `batch_size` or delete it; do not leave a
   parameter that is logged but inert.
4. **B-2** — test the global-iteration reading of `n_t` against the current one.
5. **B-3** — an IA3C variant with per-feature projections and attention-weighted
   pooling instead of mean-pooling, clearly labelled reproduction+.
