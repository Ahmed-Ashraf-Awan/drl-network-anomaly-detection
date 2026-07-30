# Phase I plan — the bounded programme

Written 2026-07-30, after the ceiling diagnostic (Decision 72) replaced
guesswork about *why* our models trail the paper with a measurement.

This plan exists because the previously queued batch
(`experiments/batches/batch_h6.txt`, 15 commands) was written **before** that
measurement and assumed a binary outcome. Most of it is now known to be
spending time inside an envelope that has already been measured as small.

---

## 1. What the diagnostic changed

`ceiling_diagnostic.py` trained A3CAD's **exact** DMNN on **identical**
NSL-KDD data with supervised cross-entropy instead of the actor-critic loss.

| | accuracy | F1 | train acc |
|---|---|---|---|
| DMNN + cross-entropy | **0.8001** | 0.7729 | 0.9981 |
| DMNN + class-weighted CE | 0.7844 | 0.7596 | 0.9960 |
| LightGBM | 0.7051 | 0.6680 | 0.9246 |

Decomposition against A3CAD's 3-seed RL baseline and Dong's figure:

```
A3CAD, RL training                0.7783
same DMNN, supervised CE          0.8001    +2.2pp  <- the optimiser
Dong 2024                         0.8413    +4.1pp  <- not the optimiser

optimiser        ~35% of the gap
everything else  ~65% of the gap

our best RL config (A3CAD+SMOTE)  0.7905    already within 1.0pp of the ceiling
```

**The operative number for planning is not 2.2pp, it is 0.96pp.** Data-side
work has already captured most of the optimiser headroom, so every remaining
training-loop fix is competing for under one point — against a run-to-run
standard deviation of 0.44pp. Anything we cannot detect at n=3 is not worth
running at n=3.

## 2. What is dropped, and why

| Dropped | Reason |
|---|---|
| **H.6 leave-subtypes-out HGSO** | Feature selection is a data-side lever, and Decision 71 already showed the previous objective change was significantly *worse*. The remaining data-side headroom to the supervised ceiling is 0.96pp. `hgso_subtype_fitness.py` stays in the repo, smoke-tested, as documented future work |
| **H.7 t_max sweep at 3 values × 3 seeds** | Reduced, not dropped — see I.3. `t_max` is the *real* batch size (audit B-1), so it is the one training-loop knob that was never actually swept, but it gets one pass, not nine runs |
| **Remaining seed repeats (UNSW ×2, AWID ×2)** | n=1 → n=3 on configurations whose conclusions do not turn on the mean. Deferred; noted as a known n=1 limitation in the report instead of spending 4 × 30-240 min |

## 3. What is scheduled

Ordered by (value to the write-up) ÷ (hours).

### I.1 — Generalise the diagnostic to the other two datasets · ~1 h · **highest value**

```
python ceiling_diagnostic.py --dataset unsw_official
python ceiling_diagnostic.py --dataset awid
```

This is the supervisor's question 3 — *is the gap consistent across datasets,
which would indicate the model implementation?* — answered in its strongest
form. If the 35/65 split reappears on datasets with entirely different feature
spaces, class counts and failure modes, the conclusion stops being a property
of NSL-KDD and becomes a property of the reproduction. If it does not, the
NSL-KDD finding is correctly narrowed.

Cheap: supervised training only, no A3C threads. Already generalised, with
macro-recall and classes-predicted reported alongside the weighted metrics,
because on these two datasets the weighted four cannot distinguish a working
detector from a collapsed one (Decision 46).

### I.2 — Measure audit finding A-1 (dropout desynchronisation) · ~2.2 h

```
python select_experiment.py --rollout_eval --seed {1,2,3}
```

Implemented, smoke-tested, never measured. A3CAD is the only model of the four
with dropout and the only one that never calls `.eval()` during rollout, so the
action is chosen under one dropout mask and its log-probability differentiated
under another. Bounded above by the 0.96pp figure, so this is run at n=3
against the 0.7783 ± 0.0044 baseline and reported with its p-value **whatever
the sign** — including "no detectable effect", which is the likely outcome and
is still the answer to the audit's leading suspect.

### I.3 — `t_max`, the batch size that actually exists · ~1.5 h

```
python a3cad.py --dataset nslkdd --t_max {16,32} --seed 1 --n_workers 12
```

Audit B-1: `--batch_size 32` was inert in every run ever logged; the real
gradient batch is `t_max` = 5. Two points, one seed each, purely to see whether
the effect is large enough to justify seeds. If |Δ| < 1 sd it stops there.

### I.4 — IA3C architecture (audit B-3), reproduction+ · ~1 h

IA3C carries the largest NSL-KDD gap (−6.8pp) and mean-pools 122 feature-tokens
into a single 64-dim vector before its classifier head. The DMNN ceiling of
0.8001 does **not** bound IA3C, because that measurement was of a different
architecture — this is the one model whose gap could still be a capacity defect
rather than the shared ceiling. Per-feature projections and attention-weighted
pooling instead of the mean, clearly labelled reproduction+ (the architecture
is already a documented reconstruction, Decision 36).

### I.5 — Regenerate the deliverables · ~1 h, no compute

`REPORT.md`, `RESULTS_TABLE.md` and the `.docx` predate Decisions 69-72. They
must pick up the corrected IA3C UNSW figure (0.6328), the confirmed AWID
collapse, the macro-recall HGSO negative result, and — the headline — the gap
decomposition.

## 4. What this does not include

No new architectures, no two-stage classifiers, no UNSW/AWID re-preprocessing.
The diagnostic bounds what any of those can return on the *reproduction*
question, and they would be new work rather than reproduction work.
