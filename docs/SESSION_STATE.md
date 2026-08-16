# Session state — 2026-08-12

Written so nothing depends on conversation context. Pick up from here.

---

## 1. Running right now

**Phase L** (`experiments/batches/batch_l.txt`, 8 runs, ~5 h) — one
telemetry-bearing faithful run per model × dataset cell. DQL and DRL-IDS had no
per-epoch telemetry until today; IA3C had one run, on UNSW only.

**Phase M** (`batch_m.txt`, 4 runs, ~2 h) is chained behind it via
`run_after.py` — A3CAD and DQL on the raw-file UNSW protocol, with and without
the address columns.

Logs: `$TEMP/l.log`, `$TEMP/m.log`. Nothing else is queued.

---

## 2. The project's conclusions, in order of importance

1. **DQL is statistically consistent with its paper on NSL-KDD** — 0.7505 ± 0.0374
   over 3 seeds, the paper's 0.7715 inside the 95% CI. The "+0.08pp" of earlier
   drafts was one unseeded draw and is retracted (Decision 95).
2. **The gap decomposes: ~35% optimiser, ~65% not.** The identical network
   trained with supervised cross-entropy on identical data reaches 0.8001
   against our 0.7783 and the paper's 0.8413 (Decision 72).
3. **Four audit findings, all measured, none costing accuracy** — −1.34pp,
   +0.02pp, −2.05pp, −2.90pp. Three are worse when "fixed" (Decisions 75, 77).
4. **Three datasets, three unrelated mechanisms** — covariate shift on NSL-KDD;
   47.9% duplicate rows and a quota-built partition on UNSW; a 45-sd per-class
   feature shift between two captures on AWID (Decisions 73, 80, 84).
5. **β = 0.1 eliminates UNSW's bimodality** — 0 of 5 seeds lose Generic against
   2 of 5, entropy 0.002 → 0.8715, accuracy 0.7212 ± 0.0277 vs 0.6131 ± 0.1361.
   **The one place a diagnosis produced a prediction that held** (Decision 91).
6. **Longer training and LR decay both hurt, monotonically.** NSL-KDD: 10 epochs
   0.7783, 30 → 0.7624, 100 → 0.7362. IA3C at 100 epochs *diverges* to 0.0736
   against a 0.4494 trivial baseline (Decisions 88, 89).

---

## 3. Seven of our own claims have been withdrawn

Five to replication, one to finally running an experiment instead of arguing
from a statistic, one corrected in kind rather than degree. **Three shared a
single cause: an accuracy quoted without the baseline it had to beat**
(Decisions 73, 76, 82).

Both structural guards now exist and are enforced by `test_invariants.py`:

- `run_logger` records **`trivial` and `macro_recall`** for every run
  (Decision 83), and **migrates its own header** when fields are added — a
  stale header silently misaligned 20 rows before that was fixed (Decision 87).
- `train_metrics` records **per-epoch reward, policy entropy, max-probability,
  advantage, critic spread, learning rate** and the model-specific signals
  (Decisions 85, 86). An AST test asserts every runner persists it.

---

## 4. What is left

| item | cost | note |
|---|---|---|
| Regenerate figures + report after L/M | ~30 min | `plot_grid.py` then `make_docx.py` |
| Fold Phase L/M results into REPORT.md | ~1 h | |
| Prior correction on UNSW | ~20 min | train 31.94% Normal vs test 44.94%; `logit_adjusted_predict` exists |

Deliberately parked, with reasons: AWID at 100 epochs (~60–100 h, and IA3C
already diverges at 100 on UNSW); HGSO leave-subtypes-out (bounded by the
supervised ceiling); further NSL-KDD modelling (0.7905 is within 1.0pp of it).

---

## 5. Things a newcomer will otherwise get wrong

- **Never compare accuracies across these datasets.** Trivial baselines are
  0.4308 (NSL-KDD), 0.4494 (UNSW-official), 0.9221 (AWID), 0.9455 (raw UNSW).
  On AWID a do-nothing model beats a working detector.
- **AWID must be read on macro-recall.** Our best there (0.5207 ± 0.1565,
  n=5; the 0.6201 of earlier drafts was one run) is *below*
  trivial on accuracy.
- **`--batch_size` is inert** in A3CAD; the real gradient batch is `t_max`.
- **A3CAD is not deterministic even when seeded** — 12 async threads interleave
  under the OS scheduler. Never run two training jobs at once; use
  `run_batch.py` / `run_chain.py` / `run_after.py`.
- **UNSW's official partition files have no `srcip`/`dstip`** (45 columns), so
  the paper's stated feature list is impossible on the split whose sample counts
  it quotes (Decision 81).
