# Reproducing Dong, Xia & Wang (2024)

Reimplementation of *"Network Abnormal Traffic Detection Framework Based on Deep
Reinforcement Learning"* (IEEE Wireless Communications, June 2024) — four
models plus HGSO feature selection, on NSL-KDD, UNSW-NB15 and AWID.

**Start here:** `docs/PROGRESS_REPORT.md` (what was done and what it means) ·
`docs/RESULTS_TABLE.md` (all numbers vs the paper) ·
`docs/REPORT.md` (the write-up).

---

## Quick start

```bash
python -m pip install -r requirements.txt   # note: python -m pip, not bare pip
python verify_env.py                        # check the environment
python verify_datasets.py                   # check raw data is present
python test_invariants.py                   # regression tests (should be all PASS)
```

Then, in order:

```bash
python preprocessing.py --dataset nslkdd    # raw -> data/processed/nslkdd/
python label_maps.py                        # label conventions + subtype arrays
python hgso.py --dataset nslkdd             # feature selection (~70 min)
python a3cad.py --dataset nslkdd --seed 1 --notes "why I am running this"
python paper_compare.py --all               # rank every logged run
```

**Always pass `--notes`.** Every training script logs to `results_log.csv` and
snapshots itself under `data/processed/_runs/`; the notes field is what makes a
run interpretable six weeks later.

---

## Layout

The project is deliberately **flat**: nearly every `.py` at the root is a CLI
entry point, and the four shared modules are imported by 6–9 others. See
"Why flat?" below.

### Shared modules (imported, not run)

| File | Role |
|---|---|
| `ids_env.py` | Gymnasium environment + all reward functions + data routing (`make_env`). Imported by 9 files. |
| `run_logger.py` | Per-run logging and permanent snapshots. Imported by 9 files. |
| `preprocessing.py` | Raw → processed arrays for all three datasets. |

### Models

| File | Model | Notes |
|---|---|---|
| `a3cad.py` | **A3CAD** (the paper's contribution) | Faithful reference. Exposes `_epoch_indices()` / `_worker_fn()` hooks — extend via those, never by redefining `fit()`. |
| `a3cad_ext.py` | A3CAD + reproduction+ mechanisms | Inverse-frequency and asymmetric rewards, logit adjustment, subtype resampling. |
| `a3cad_select.py` | A3CAD + action-selection / critic-weight variants | Subclasses `A3CADExt`. |
| `dql.py` | DQL (Alavizadeh 2022) | **The control model** — fully specified, reproduces to +0.08pp. |
| `drl_ids.py` | DRL-IDS (Tharewal 2022) | PPO2 + optional LightGBM feature selection. |
| `ia3c.py` | IA3C (Zhou 2021) | Defaults are the *ablation-selected* values, not the paper's printed ones — see the comment on `BETA`. |
| `baselines.py` | Classical baselines | NaiveBayes, SVM, MLP, CNN, DQN. |
| `hgso.py` | HGSO feature selection | `--fitness macro_recall` is the Decision 63 fix; default is paper-faithful. |

### Experiment runners

| File | Purpose |
|---|---|
| `d_experiment.py` | Phase D hypothesis runner (rewards, resampling, augmentation, logit adjustment). |
| `select_experiment.py` | Action-selection and critic-weight experiments. |
| `holdout_train.py` | Trains on a 90% slice, caches predictions on both validation and test. |
| `a3cad_sweep.py`, `hgso_restarts.py` | Hyperparameter sweep and HGSO restart comparison. |
| `run_batch.py` | Runs a queue of commands sequentially. **Never run two training jobs at once** — A3CAD is 12-threaded and contention changes its results. |

### Analysis and validation

| File | Answers |
|---|---|
| `paper_compare.py` | Per-run confusion matrix, error budget, per-subtype recall, deltas vs the paper. **The authoritative results view.** |
| `protocol_probe.py` | Does the train/test protocol explain the gap? |
| `augment_probe.py` | Which oversampling method helps, and why? |
| `ip_feature_test.py` | Do the paper's UNSW IP features act as a label oracle? |
| `awid_revalidate.py` | Did AWID pre-processing discard the Impersonation signal? |
| `shift_split.py`, `holdout_split.py` | Validation splits (shift-aware and stratified). |
| `ensemble_analysis.py`, `holdout_ensemble.py` | Ensemble rules over cached predictions. |
| `label_maps.py` | Label conventions and subtype arrays. |
| `preprocess_unsw_official.py` | UNSW on the **official** split (supersedes the raw-part-file variant). |
| `test_invariants.py` | Regression tests for decisions that must not be silently violated. |
| `show_results.py` | ⚠ Reads legacy shared paths and can be stale — see its header. Prefer `paper_compare.py --all`. |

### Data and outputs

```
data/
  nsl-kdd/ unsw-nb15/ AWID/        raw downloads
  processed/
    nslkdd/ unsw/ awid/            preprocessed arrays + meta.pkl
    unsw_official/                 official-split UNSW (Decision 49)
    *_hgso*/                       HGSO-reduced variants
    _runs/                         permanent per-run snapshots (never overwritten)
    _phaseD/ _phaseG/              experiment outputs
    _shiftval/ _holdout90/         validation splits
docs/
  REPORT.md RESULTS_TABLE.md PROGRESS_REPORT.md
  Internship_Report.docx Results_Tables.docx   final submitted versions
  progress_logs/INTERNSHIP_PROGRESS.md    full history + 67 numbered Decisions
  progress_logs/GAP_ANALYSIS.md           formula and parameter provenance audit
experiments/
  batches/                         batch queue files (historical record)
  logs/
results_log.csv                    append-only log of every run — DO NOT hand-edit
results.csv                        curated headline numbers
```

---

## Conventions that matter

**Faithful vs reproduction+.** Anything beyond the paper's text is labelled
"reproduction+", written to its own output path, and never reported as the
paper's method. Keep that separation.

**Multi-seed or it didn't happen.** A3CAD's run-to-run spread is 1.0–1.7pp on
NSL-KDD and up to 27.5pp on UNSW. Four single-run claims in this project were
overturned by replication. Use `--seed` and report ≥3 seeds.

**Never hand-edit `results_log.csv`.** It is append-only and machine-written.
`results.csv` is the curated summary and may be edited.

**Trivial baselines.** AWID's test set is 92.21% Normal, so 0.9221 accuracy is a
model that learned nothing. Always report accuracy against the majority-class
baseline and alongside per-class recall.

**Encode decisions in code, not only in prose.** Two incidents in this project
came from a documented decision living only in a markdown table while the code
default contradicted it. If a decision matters, add it to
`test_invariants.py`.

---

## Why flat, and not a `src/` package?

Considered and rejected during the 2026-07-30 review:

- Every root `.py` is a CLI entry point, so a package would mean either
  `python -m pkg.module` everywhere (rewriting commands in five documents and
  13 batch files) or `sys.path` manipulation.
- `ids_env` and `run_logger` are each imported by 9 modules; `a3cad` by 6.
  Converting to relative imports touches nearly every file.
- This project's value is its documented, reproducible history — 88 logged runs
  whose notes reference these exact commands. A layout change risks that for
  aesthetic gain.

What was done instead: batch files and stray logs moved out of the root, dead
imports removed, the triple-duplicated training loop collapsed to one, and this
map added so the flat layout is navigable. If the project grows a second
framework or a service boundary, revisit.

---

## Source papers

The PDFs are not redistributed here — they are copyrighted and one carries an
institutional licence. Look them up at these references:

| Ref | Paper |
|---|---|
| **Main** | Dong, Xia & Wang, "Network Abnormal Traffic Detection Framework Based on Deep Reinforcement Learning", *IEEE Wireless Communications*, June 2024. [doi:10.1109/MWC.011.2200320](https://doi.org/10.1109/MWC.011.2200320) |
| DQL [10] | Alavizadeh et al., "Deep Q-Learning Based Reinforcement Learning Approach for Network Intrusion Detection", *Computers*, vol. 11, no. 3, 2022 (open access) |
| DRL-IDS [11] | Tharewal et al., "Intrusion Detection System for Industrial Internet of Things Based on Deep Reinforcement Learning", *Wireless Communications and Mobile Computing*, 2022 (open access) |
| IA3C [12] | Zhou et al., "Application of Improved Asynchronous Advantage Actor Critic Reinforcement Learning Model on Anomaly Detection", *Entropy*, vol. 23, no. 3, 2021 (open access) |
| A3C | Mnih et al., "Asynchronous Methods for Deep Reinforcement Learning", ICML 2016 ([arXiv:1602.01783](https://arxiv.org/abs/1602.01783)) |
| HGSO | "An efficient Henry gas solubility optimization for feature selection", *Expert Systems with Applications*, 2020 |

Parameter provenance — which values came from the papers and which had to be
chosen — is audited in `docs/progress_logs/GAP_ANALYSIS.md`.

---

## Datasets

None are redistributed. NSL-KDD is included under `data/nsl-kdd/` (freely
redistributable). UNSW-NB15 (605 MB) and AWID (13 GB) are excluded on size and
licensing — AWID requires per-user registration with the University of the
Aegean. `python verify_datasets.py` checks what is present.
