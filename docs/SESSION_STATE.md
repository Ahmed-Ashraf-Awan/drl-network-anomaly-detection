# Session state — 2026-07-30 23:20

Written so nothing depends on conversation context. Pick up from here.

---

## 1. What is running right now

**`ceiling_diagnostic.py`** on NSL-KDD (started ~23:15, ~20 min, output to
`$TEMP/ceiling.log`). Nothing else is running.

**This is the decisive experiment of the project.** It trains A3CAD's exact
DMNN on identical data with supervised cross-entropy instead of the
actor-critic loss, plus LightGBM as a second bound.

- **Result near 0.79** → the 122-feature representation caps performance. No
  implementation fix reaches 0.84. Stop optimising and report the ceiling.
- **Result near 0.84** → our RL training is the bottleneck. The dropout and
  batch-size findings below become critical, and A3CAD's training loop needs
  rebuilding.

**Interpret this before scheduling anything else.** The queued work is
contingent on the answer — see §4.

---

## 2. Audit findings: fixed vs still open

### Fixed and committed

| Finding | Fix |
|---|---|
| `gymnasium` missing from requirements (fresh clone could not run) | added, with `lightgbm` and `imbalanced-learn` |
| `fit()` duplicated 3×, `_epoch_indices` 2×, `_worker` 2× | collapsed to one loop via `_epoch_indices()` / `_worker_fn()` hooks; verified bit-identical on all four paths |
| `import torch` dropped from `a3cad_ext.py` during that refactor | restored; covered by a test that *executes* the function, since it imported fine while broken |
| IA3C defaults were the known-collapsing beta=0.01 / momentum=0.9 | corrected to the Decision 38 values, with a comment saying why |
| Three sources of truth reporting different "current" results (0.7558 / 0.7733 / 0.7783) | `results.csv` rebuilt from multi-seed values; `show_results.py` given a staleness warning |
| 5 superseded decisions carried no marker (incl. Decision 10, the direct cause of the IA3C incident) | all marked inline, naming the superseding decision |
| `ia3c.py` docstrings still described the ±3 reward superseded by Decision 35 | corrected; vestigial import removed |
| `run_batch.py` discarded full stdout (lost the H.2 result entirely) | now saves per-command output to `experiments/logs/batch_output/` |
| 4 unused imports; batch files and stray log cluttering the root | removed / moved to `experiments/` |

`test_invariants.py` (19 tests) now enforces the decisions that must not be
silently violated. All pass.

### Found but deliberately NOT fixed

These change the faithful reference implementation, so they need measurement
before adoption — and if §1 returns "data caps us", most become second-order.

| Finding | Status |
|---|---|
| **A-1 dropout desynchronisation** — A3CAD selects an action under one dropout mask, then scores it under another; `V(s_t)` and `V(s_{t+1})` use different masks | Implemented as `--rollout_eval` in `a3cad_select.py` (`a3cad.py` untouched), smoke-tested, **never measured** |
| **A-2 HGSO downward drift** — `(S·x_best − x)` with S≈0.1 pulls positions toward zero; simulated 63 → 4-18 of 122 features | **Not a bug** — verified faithful to Neggaz Eq.10. Report as a finding |
| **B-1 `batch_size` is dead code** — accepted, logged in every run config, never used; real batch is `t_max=5` | **Open.** Actively misleading, since configs record 32 |
| **B-2 critic log-step weight** uses position within an arbitrary 5-step window | Open, flagged only; the global-iteration reading is untested |
| **B-3 IA3C mean-pools** 122 feature-tokens into one 64-dim vector before the classifier | Open, flagged only |
| **C-1 DRL-IDS never calls `env.step()`** | Design choice, defensible at γ=0, now documented |

Full detail: `docs/CODE_AUDIT_2026-07-30.md`.

---

## 3. Results not yet in the report or results table

Logged in `INTERNSHIP_PROGRESS.md` (Decisions 69-71) and `results_log.csv`, but
**`REPORT.md`, `RESULTS_TABLE.md` and the .docx have not been regenerated**:

- **IA3C UNSW-official corrected**: 0.4494 → **0.6328 / 0.6141**, 4 of 10
  classes, +18.3pp over trivial. Still −23.4pp vs paper, macro-recall 0.258.
  Provisional — the run was CPU-contended (200 min vs 90).
- **IA3C AWID corrected**: still **0.9221**, exactly trivial, 1 of 4 classes.
  The collapse is genuine there, unlike UNSW.
- **HGSO macro-recall (H.3)**: significantly **worse** — NSL-KDD
  0.7520 ± 0.0044 vs 0.7783 ± 0.0044, p=0.002.

---

## 4. Queued work — re-plan after §1 lands

`experiments/batches/batch_h6.txt`, 15 commands, **not started**. Reordered so
the ceiling diagnostic runs first, but it is now running standalone instead.

| If the diagnostic says | Do this |
|---|---|
| **data caps us (~0.79)** | Drop H.6 (HGSO-LSO) and H.7 (t_max) as performance work. Keep H.8 (dropout) as a correctness fix and B-1. Pivot to writing up the ceiling with three model families as evidence |
| **RL is the bottleneck (~0.84)** | H.8 and B-1 become critical. Drop H.6 — features were never the issue. Rebuild A3CAD's training loop, then re-run the full grid |

Also stopped mid-batch, cheap to redo, changes no conclusion: 2 UNSW-official
no-FS seed repeats and 2 AWID no-FS balanced seed repeats (n=1 → n=3).

`hgso_subtype_fitness.py` is written and smoke-tested: the leave-subtypes-out
objective separates feature subsets by 0.076 where the in-distribution one
separated them by 0.001, and correctly ranks all-122 above HGSO-51 for
unseen-subtype recall. Whether HGSO searching under it finds a better subset is
untested.

---

## 5. The central finding, for whoever picks this up

Every model in this project — DQL, DRL-IDS, IA3C, A3CAD, RandomForest, 1-NN —
lands in **0.74-0.79** on NSL-KDD. The paper spans **0.7715-0.8413**. The one
paper value inside our band is DQL, and that is the one we reproduce to
**+0.08pp**.

No model-specific defect explains a band shared by four independent
implementations and two classical baselines. That is why §1 matters more than
any individual bug fix.

Supporting evidence already established:

- **Within-class covariate shift**, on two datasets independently. NSL-KDD
  `guess_passwd`: recall 1.000 in-distribution → 0.038 on test, with `flag_SF`
  inverting 0.038 → 0.975. AWID Impersonation: 1.000 → 0.066, with 92.9% of
  test rows going to *Injection*.
- **Representation ceiling**: ~14.6pp of accuracy sits in rows that 1-NN labels
  Normal 84-100% of the time and a binary RandomForest detector flags at
  0.000-0.009.
- **UNSW label oracle**: the paper one-hot encodes IP addresses on a 40-host
  testbed where the address pair alone predicts the class with 98.3% purity.
  Our DQL control also fails there (−9.8pp), confirming a data-side cause.
- **AWID metrics cannot detect collapse**: the degenerate all-Normal model
  scores 0.9221/0.8847, beating a working detector's 0.9125/0.9203.
