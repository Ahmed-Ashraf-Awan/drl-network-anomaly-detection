# Session state — 2026-07-30, updated after the ceiling diagnostic

Written so nothing depends on conversation context. Pick up from here.

---

## 1. The measurement everything now hangs on

`ceiling_diagnostic.py` on NSL-KDD trained A3CAD's **exact** DMNN on
**identical** data with supervised cross-entropy instead of the actor-critic
loss — a strictly stronger optimiser for supervised classification, so an upper
bound on what this architecture can extract.

| | accuracy | F1 | train acc |
|---|---|---|---|
| DMNN + cross-entropy | **0.8001** | 0.7729 | 0.9981 |
| DMNN + class-weighted CE | 0.7844 | 0.7596 | 0.9960 |
| LightGBM | 0.7051 | 0.6680 | 0.9246 |

```
A3CAD, RL training                0.7783
same DMNN, supervised CE          0.8001    +2.2pp  <- the optimiser
Dong 2024                         0.8413    +4.1pp  <- not the optimiser

optimiser        ~35% of the gap
everything else  ~65% of the gap
our best RL config (A3CAD+SMOTE)  0.7905 — within 1.0pp of the ceiling
```

**Both hypotheses are true in measurable proportions.** The script's own
verdict logic printed `H_rl` because it compared 0.8001 against a hardcoded
0.80 — a knife-edge call that overstated the conclusion roughly threefold. That
logic has been replaced with the decomposition, and the incident is logged as
part of Decision 72 rather than quietly corrected.

**The operative planning number is 0.96pp, not 2.2pp**, because data-side work
has already captured most of the optimiser headroom — against a run-to-run sd
of 0.44pp. Two supporting observations worth keeping: DMNN+CE reaches **0.9981
train accuracy** (a distribution-shift ceiling, not underfitting), and
**LightGBM is markedly worse than the neural net**, reversing the usual
tabular ordering and adding a third model family to Decision 45's evidence.

---

## 2. Cross-dataset: the decomposition does NOT generalise (Decision 73)

Nothing is running.

| dataset | our RL | DMNN+CE | paper | optimiser share | DMNN **train** acc |
|---|---|---|---|---|---|
| NSL-KDD | 0.7783 | 0.8001 | 0.8413 | ~35% | **0.9981** |
| UNSW-official | 0.7127 | 0.7461 | 0.9034 | ~18% | **0.8244** |
| AWID | 0.9125 | 0.9548 | 0.9743 | *invalid, see below* | 0.9995 |

**Three datasets, three unrelated failure mechanisms** — which is evidence
*against* a shared implementation defect, since a common bug would leave a
common signature.

- **NSL-KDD** — fits its training distribution essentially perfectly (0.9981)
  and loses ~20pp on test. A covariate-shift ceiling.
- **UNSW-official** — cannot fit even in-distribution: **0.8244 train** with a
  strictly stronger optimiser and 60 epochs. Analysis 0.006, Backdoors 0.065,
  DoS 0.081 recall *supervised*, and DoS has 4089 test rows, so it is not
  imbalance. Representation insufficiency, corroborating Decision 60's IP
  oracle.
- **AWID** — the accuracy-anchored split (68% optimiser) is **invalid** by this
  project's own Decision 46: the trivial all-Normal baseline (0.9221) outranks
  the working detector (0.9125) on weighted accuracy. Re-anchored on
  macro-recall the ordering inverts:

  | | macro-recall |
  |---|---|
  | **A3CAD no-FS class-balanced (ours, RL)** | **0.6201** |
  | LightGBM | 0.6009 |
  | DMNN + class-weighted CE | 0.4941 |
  | DMNN + cross-entropy | 0.2511 (collapses to 2/4 classes) |

  Our RL model detects more attacks than a strictly stronger optimiser on the
  same architecture and than gradient boosting on the same features. **The
  optimiser headroom on AWID is negative.** `ceiling_diagnostic.py` now prints
  both decompositions and says outright that accuracy is not a valid basis
  there; the wrong first reading is recorded in Decision 73 rather than
  replaced, because it is the second time a hardcoded metric choice inside this
  one script produced a confident wrong answer.

LightGBM sits *below* the neural net on NSL-KDD (0.7051 vs 0.8001) and
UNSW-official (0.6911 vs 0.7461) and *above* it on AWID — the tabular ordering
is itself dataset-dependent here.

---

## 3. Audit findings: fixed vs still open

### Fixed
| Finding | Fix |
|---|---|
| **B-1 `batch_size` was dead code** — accepted by both workers, logged in every run config, referenced by neither body; the real gradient batch is `t_max`=5 | removed from the worker signatures, `effective_batch` added to logged configs, `--batch_size` marked inert. `test_invariants.py` now asserts **no** worker parameter goes unused, guarding the class of defect |
| **B-3 IA3C mean-pooling / shared scalar embedding** | `AttentionActorV2` added behind `--actor_arch perfeature`: per-feature scale and offset, attention-weighted pooling. Own output dir + variant tag. **Written and smoke-tested, not yet measured** |
| stale `_worker_fn` extras in `test_invariants.py` | was failing since `rollout_eval` was added; now 21 tests, all pass |
| everything in the 2026-07-30 cleanup (requirements, triplicated `fit()`, IA3C defaults, three sources of truth, unmarked supersessions) | see Decisions 66-68 |

### Open
| Finding | Status |
|---|---|
| **A-1 dropout desynchronisation** — A3CAD picks an action under one dropout mask and scores it under another | implemented as `--rollout_eval`, smoke-tested, **never measured** (task I.2) |
| **A-2 HGSO downward drift** | **not a bug** — verified faithful to Neggaz Eq.10. Report as a finding |
| **B-2 critic log-step weight** uses position within an arbitrary 5-step window | open, flagged only; the global-iteration reading is untested |
| **C-1 DRL-IDS never calls `env.step()`** | design choice, defensible at gamma=0, documented |

Full detail: `docs/CODE_AUDIT_2026-07-30.md`.

---

## 4. The plan

`docs/progress_logs/PHASE_I_PLAN.md`. It replaces
`experiments/batches/batch_h6.txt` (15 commands, never started), which was
written before the diagnostic and assumed a binary outcome.

Dropped: H.6 leave-subtypes-out HGSO, most of H.7, the remaining n=1→n=3 seed
repeats. Scheduled: I.1 cross-dataset diagnostic (running), I.2 measure A-1 at
n=3, I.3 two-point `t_max` probe, I.4 measure the IA3C actor, I.5 regenerate
the deliverables.

---

## 5. Results not yet in the report or results table

`REPORT.md`, `RESULTS_TABLE.md` and the `.docx` predate Decisions 69-72:

- **IA3C UNSW-official corrected**: 0.4494 → **0.6328 / 0.6141**, 4 of 10
  classes. Still −23.4pp vs paper, macro-recall 0.258. Provisional — the run
  was CPU-contended (200 min vs 90).
- **IA3C AWID corrected**: still **0.9221**, exactly trivial, 1 of 4 classes.
  The collapse is genuine there, unlike UNSW.
- **HGSO macro-recall (H.3)**: significantly **worse** — 0.7520 ± 0.0044 vs
  0.7783 ± 0.0044, p=0.002.
- **Decision 72**, the gap decomposition above.

---

## 6. The central finding, for whoever picks this up

Every model here — DQL, DRL-IDS, IA3C, A3CAD, RandomForest, 1-NN — lands in
**0.74-0.79** on NSL-KDD. The paper spans **0.7715-0.8413**. The one paper
value inside our band is DQL, and that is the one we reproduce to **+0.08pp**.

No model-specific defect explains a band shared by four independent
implementations and two classical baselines — which is why §1 outranks any
individual bug fix. Supporting evidence:

- **Within-class covariate shift**, on two datasets independently. NSL-KDD
  `guess_passwd`: recall 1.000 in-distribution → 0.038 on test, with `flag_SF`
  inverting 0.038 → 0.975. AWID Impersonation: 1.000 → 0.066, 92.9% of test
  rows going to *Injection*.
- **Representation ceiling**: ~14.6pp of accuracy sits in rows that 1-NN labels
  Normal 84-100% of the time and a binary RandomForest flags at 0.000-0.009.
- **UNSW: the confound is the SPLIT, not the IP features** (Decision 76,
  correcting our own earlier claim). Encoding srcip/dstip is worth +0.05pp and
  the 98.3% purity we published was unadjusted for a 96.3% base rate — host
  identity is a moderate confound (+26.2pp among attack rows), not an oracle.
  RandomForest reaches 0.9910 on a random split of the raw part files against a
  0.7461 supervised ceiling on the official partition; Dong reports
  0.9034–0.9251. Our DQL control also fails on the official split (−9.8pp),
  so the cause is data-side either way.
- **AWID metrics cannot detect collapse**: the degenerate all-Normal model
  scores 0.9221/0.8847, beating a working detector's 0.9125/0.9203.
