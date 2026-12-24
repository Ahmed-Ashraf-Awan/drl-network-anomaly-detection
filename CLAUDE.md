# CLAUDE.md — operating brief for Claude Code in this repo

Read this file first. Full history lives in `docs/progress_logs/INTERNSHIP_PROGRESS.md`
(all Decisions/Challenges/Phase logs) and `docs/progress_logs/GAP_ANALYSIS.md`
(why our numbers trail the paper). This file only carries operating
instructions for autonomous work in this session — don't duplicate the
history here, read those files when you need the "why."

## What this project is

Reimplementing and reproducing Dong, Xia, Wang 2024 ("Network Abnormal
Traffic Detection Framework Based on Deep Reinforcement Learning", IEEE
Wireless Communications) for Ahmed's University of Oulu MSc internship.
Four models (DQL, IA3C, DRL-IDS, A3CAD) + HGSO feature selection, on three
datasets (NSL-KDD, UNSW-NB15, AWID). Every unstated parameter and formula
ambiguity is logged in the Decisions table of INTERNSHIP_PROGRESS.md —
check there before assuming something is a free choice.

## Environment

Python venv in this directory (`venv/`), PyTorch with CUDA, run everything
with `python -m pip install ...` (bare `pip` installs to system Python, see
Challenge 15). IA3C and A3CAD force CPU internally (threading + CUDA shared
stream causes silent corruption, Decision 14) — this is already handled in
the code, don't try to move them to GPU.

## The run-logging contract (already built, just use it)

Every one of the 5 training scripts (`hgso.py`, `hgso_restarts.py`,
`dql.py`, `ia3c.py`, `drl_ids.py`, `a3cad.py`) already calls
`run_logger.log_run()` automatically after every run. Two rules:

1. **Always pass `--notes "..."` describing the hypothesis being tested**,
   e.g. `--notes "seed-123 HGSO mask, best fitness of 3 restarts, never
   trained before"`. This is what makes runs comparable later — don't skip it.
2. **Never hand-edit `results_log.csv`.** It's append-only and auto-generated.
   To review past runs: `python run_logger.py nslkdd a3cad` (prints a table
   sorted by F1). To compare against paper targets, cross-reference
   `results.csv` (hand-curated headline numbers) and the tables in
   INTERNSHIP_PROGRESS.md.

Every run also gets a permanent snapshot under `data/processed/_runs/` that
nothing can overwrite — this is separate from the shared output paths
(e.g. `data/processed/nslkdd_a3cad/`), which still get overwritten by the
next run the same way they always did. That's fine; the snapshot + log row
is the permanent record.

## Scientific integrity rules (non-negotiable, matches existing project practice)

- **Verify against the source PDFs** before changing any formula or claiming
  a parameter is "stated." The PDFs are not in this repository — it is public
  and they are copyrighted; see "Source papers" in the README for references,
  and keep local copies outside the repo. The Decisions log
  distinguishes STATED / UNCERTAIN / OURS for exactly this reason — keep
  that distinction for anything new too.
- **Label reproduction+ work clearly.** Anything beyond the paper's literal
  text (balanced sampling, ensembling, HGSO seed variants) goes in
  separately-named output paths/variants and gets called out as
  "reproduction+" in notes/docs, never presented as if it were in the paper.
- **Report negative results.** If an experiment doesn't help, say so and
  log it anyway — the epoch-sensitivity test, the plain-majority-vote
  ensembles, and others in the log are exactly this kind of honest negative
  result. Don't only log the wins.
- **No test-set-informed tuning without flagging it.** If a rule or
  hyperparameter is chosen by looking at KDDTest+ predictions, say so
  explicitly (see the minority-override ensemble's caveat in Phase C.2) and
  prefer validating on a held-out slice of the TRAINING set instead.
- **No fabricated numbers.** Every number in `results_log.csv` and any doc
  update must come from an actual run you executed and can point to.

## Scope for this session: NSL-KDD only

Do not start UNSW-NB15 or AWID work this session. Stay on NSL-KDD until the
task queue below is done.

## Task queue (in order — do not skip ahead)

### 1. Train A3CAD on seed-123 HGSO features

Data is already prepared at `data/processed/nslkdd_hgso_seed123/` (51
features, best fitness of the 3 HGSO restarts, 21/51 overlap with the
default seed-42 set). Run:

```
python a3cad.py --dataset nslkdd --hgso_variant seed123 --n_workers 12 \
  --notes "seed-123 HGSO mask, best fitness of 3 restarts (0.009367 vs seed42's 0.009721), never trained before"
```

Compare the result against the existing seed-42 HGSO numbers (0.7733/0.7355
primary run, or 0.7558/0.7151 the current on-disk sweep-winner snapshot —
see INTERNSHIP_PROGRESS.md Phase C.2 for why those two differ). Log the
comparison in INTERNSHIP_PROGRESS.md under Phase C.

### 2. Balanced-sampling epoch/hyperparameter resweep

The existing `--balanced_sampling` results (0.7762/0.7546 HGSO,
0.7771/0.7597 no-FS) used 10 epochs, a value tuned for the *unbalanced* run
where 30 epochs was shown to hurt (Challenge/Decision log, 2026-07-07).
That finding predates balanced sampling and may not transfer. Run all four:

```
python a3cad.py --dataset nslkdd --balanced_sampling --n_epochs 20 --n_workers 12 --notes "epoch resweep, HGSO, 20 epochs"
python a3cad.py --dataset nslkdd --balanced_sampling --n_epochs 30 --n_workers 12 --notes "epoch resweep, HGSO, 30 epochs"
python a3cad.py --dataset nslkdd --no_hgso --balanced_sampling --n_epochs 20 --n_workers 12 --notes "epoch resweep, no-FS, 20 epochs"
python a3cad.py --dataset nslkdd --no_hgso --balanced_sampling --n_epochs 30 --n_workers 12 --notes "epoch resweep, no-FS, 30 epochs"
```

Each is automatically snapshotted separately (run_logger) even though they
share an output directory. After all four, check `python run_logger.py
nslkdd a3cad` and note whether more epochs helps now that balanced sampling
changes the gradient distribution, or whether the earlier overfitting
finding still holds. Update the balanced-sampling paragraph in
INTERNSHIP_PROGRESS.md Phase B/C with whatever is found, including if the
answer is "no improvement" — that's still a real result to log.

### 3. Validate the minority-override ensemble rule properly

Phase C.2's finding (0.8013 acc / 0.7933 F1 via a rule that defers to the
balanced-sampling models on R2L/U2R calls) was checked directly on
KDDTest+ — i.e. the rule was designed by looking at which models had
nonzero minority recall on the SAME set used to report the number. That is
test-set-informed rule selection and needs a real check before it goes in
the report:

1. Carve a stratified 90/10 hold-out from `data/processed/nslkdd/train_X.npy`
   / `train_y.npy` (same style as the existing lr x t_max sweep's "10%
   train hold-out, test untouched during selection" — reuse that
   precedent, don't invent a new split methodology).
2. Retrain the two balanced-sampling A3CAD variants (HGSO and no-FS) with
   that 10% excluded (a fresh run, not the existing checkpoints, since
   those were trained on 100% of the training data — evaluating them on a
   training subset would be in-sample, not a real validation check).
3. Re-derive/confirm the minority-override rule using ONLY the held-out
   10% slice's predictions (build a small validation-set variant of the
   logic in `ensemble_analysis.py` — same structure, different data
   source).
4. Only then, run the confirmed rule once against the real KDDTest+ set for
   the final reported number.
5. Log every step (the hold-out retrain runs via run_logger with
   `--notes`, and the validation-confirmed final result) and write up
   whether the 0.8013/0.7933 number holds up or was partly an artifact of
   tuning on the test set. Either outcome is a valid, reportable finding —
   don't only report it if it confirms the earlier result.

## Stop condition

**Stop after task 3 and report.** Do not move on to new architectures (e.g.
a two-stage binary/multiclass classifier), new data techniques (e.g. SMOTE
oversampling), or UNSW-NB15/AWID work without checking with Ahmed first —
those are noted as promising follow-ups in the Cowork session that produced
this file, but are out of scope for an unattended run.

When you stop, update `docs/progress_logs/INTERNSHIP_PROGRESS.md` with a
dated "Phase C completion summary" (what was run, what the numbers were,
what's confirmed vs falsified) and end with an explicit "proposed next
experiments — need approval" list for anything beyond this queue.
