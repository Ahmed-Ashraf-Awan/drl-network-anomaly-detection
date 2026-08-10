# ============================================================
# run_logger.py -- shared run-logging utility for all model scripts
# (hgso.py, hgso_restarts.py, dql.py, ia3c.py, drl_ids.py, a3cad.py)
#
# Problem this solves: every one of the five scripts writes its result to a
# single shared path (e.g. data/processed/nslkdd_a3cad/a3cad_result.pkl), so
# the NEXT run with different hyperparameters silently overwrites it. This
# already happened twice on this project (Challenge 17 note: A3CAD's
# lr-sweep run and DRL-IDS's LightGBM run both overwrote their dataset's
# "primary" result file -- see INTERNSHIP_PROGRESS.md Phase C.2).
#
# log_run() gives every run, no matter how it was launched, two permanent
# artifacts that are NEVER overwritten by a later run:
#   1. A timestamped snapshot folder under data/processed/_runs/{dataset}_{model}/
#      containing the full config used, the full results dict (metrics,
#      confusion matrix, y_pred), and a copy of the model checkpoint file.
#   2. One appended row in the project-root master log `results_log.csv`,
#      so every run of every model can be scanned/compared/sorted in one
#      place without opening individual pickles.
#
# Zero dependencies beyond the standard library + numpy (no torch/sklearn),
# so this works even in environments where those aren't installed.
# ============================================================

import os
import csv
import json
import pickle
import shutil
import datetime

BASE       = os.path.dirname(os.path.abspath(__file__))
RUNS_DIR   = os.path.join(BASE, "data", "processed", "_runs")
MASTER_LOG = os.path.join(BASE, "results_log.csv")

# `trivial` and `macro_recall` are appended AFTER the original columns so every
# historical row still parses; readers key by name, not position.
#
# They exist because three conclusions in this project were withdrawn after an
# accuracy was compared across datasets with different class balances
# (Decisions 73, 76, 82). Accuracy alone is not interpretable: on AWID a
# do-nothing classifier scores 0.9221, and on the raw UNSW files 0.9630. Since
# the failure recurred three times despite being understood each time, the
# baseline is now recorded automatically rather than remembered.
MASTER_LOG_FIELDS = [
    "run_id", "timestamp", "dataset", "model", "variant",
    "accuracy", "precision", "recall", "f1",
    "trivial", "macro_recall",
    "config_json", "notes", "run_dir",
]


def _baseline_and_macro(results):
    """Trivial (always-majority) accuracy and macro-recall, from y_true/y_pred
    if the caller supplied them. Returns ("", "") when they are absent rather
    than guessing -- a blank is honest, a wrong number is not."""
    import numpy as np
    y = results.get("y_true")
    yp = results.get("y_pred")
    if y is None or yp is None:
        return "", ""
    try:
        y = np.asarray(y).astype(int).ravel()
        yp = np.asarray(yp).astype(int).ravel()
        if len(y) == 0 or len(y) != len(yp):
            return "", ""
        counts = np.bincount(y)
        trivial = float(counts.max() / counts.sum())
        classes = np.flatnonzero(counts)
        rec = [float(((yp == c) & (y == c)).sum() / counts[c]) for c in classes]
        return round(trivial, 6), round(float(np.mean(rec)), 6)
    except Exception:
        return "", ""


def _json_safe(obj):
    """Recursively convert a config dict to something json.dumps can handle
    (numpy scalars, etc.)."""
    try:
        import numpy as np
    except ImportError:
        np = None
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if np is not None and isinstance(obj, np.generic):
        return obj.item()
    if np is not None and isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


def make_run_id(dataset: str, model: str, variant: str = None) -> str:
    ts  = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    tag = f"{dataset}_{model}" + (f"_{variant}" if variant else "")
    return f"{ts}__{tag}"


def _migrate_header_if_needed():
    """Widen the log's header in place when new fields are added.

    Rows already written keep their values; the new columns are inserted as
    blanks at the right position, which is honest -- those runs genuinely have
    no value for them. Idempotent, and a no-op once the header matches.
    """
    if not os.path.exists(MASTER_LOG):
        return
    with open(MASTER_LOG, newline="", encoding="utf-8") as f:
        raw = list(csv.reader(f))
    if not raw:
        return
    hdr = raw[0]
    if hdr == list(MASTER_LOG_FIELDS):
        return
    missing = [c for c in MASTER_LOG_FIELDS if c not in hdr]
    if not missing or any(c not in MASTER_LOG_FIELDS for c in hdr):
        # Reordered or removed columns are not something to guess at.
        print(f"  [run_logger] WARNING: header does not match "
              f"MASTER_LOG_FIELDS and cannot be migrated automatically")
        return
    idx = {c: i for i, c in enumerate(hdr)}
    out = []
    for row in raw[1:]:
        if len(row) == len(MASTER_LOG_FIELDS):
            out.append(row)                      # already the new layout
        elif len(row) == len(hdr):
            out.append([row[idx[c]] if c in idx else "" for c in MASTER_LOG_FIELDS])
        else:
            print(f"  [run_logger] WARNING: row of unexpected width "
                  f"{len(row)}, left as-is")
            out.append(row + [""] * (len(MASTER_LOG_FIELDS) - len(row)))
    tmp = MASTER_LOG + ".tmp"
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(MASTER_LOG_FIELDS)
        w.writerows(out)
    os.replace(tmp, MASTER_LOG)
    print(f"  [run_logger] log header migrated, added: {', '.join(missing)}")


def log_run(dataset: str, model: str, config: dict, results: dict,
           variant: str = None, notes: str = "", model_src_path: str = None,
           history: list = None):
    """
    Persist one run permanently and append a row to the master comparison log.

    Parameters
    ----------
    dataset : str
        "nslkdd", "unsw", or "awid".
    model : str
        Short model tag: "hgso", "dql", "ia3c", "drlids", or "a3cad".
    config : dict
        Every hyperparameter actually used for this run (JSON-safe or
        numpy-scalar values -- both are handled).
    results : dict
        The model's score() output (accuracy/precision/recall/f1/confusion/
        y_pred), or HGSO's saved selection dict. Only accuracy/precision/
        recall/f1 (if present) are pulled into the CSV row; everything is
        kept in the snapshot pickle regardless.
    variant : str or None
        Short human label distinguishing this run from others of the same
        model/dataset, e.g. "hgso_balanced", "seed123", "lr5e-4_tmax5".
        Used in the run_id and the CSV's `variant` column; does not need to
        be unique (timestamps make run_id unique regardless).
    notes : str
        Free-text description of what was changed/why for this specific run.
        This is the "changes made on each run logged" part -- fill it in via
        each script's --notes CLI flag.
    model_src_path : str or None
        Path to an already-saved model checkpoint file. If given and it
        exists, a copy is placed in this run's snapshot folder so the exact
        weights for this run are recoverable even after the shared path
        (e.g. data/processed/nslkdd_a3cad/a3cad_model.pt) gets overwritten
        by a later run.

    Returns
    -------
    run_dir : str  path to this run's permanent snapshot folder.
    """
    run_id  = make_run_id(dataset, model, variant)
    run_dir = os.path.join(RUNS_DIR, f"{dataset}_{model}", run_id)
    os.makedirs(run_dir, exist_ok=True)

    timestamp = datetime.datetime.now().isoformat()
    config_safe  = _json_safe(config)
    snapshot = {
        "run_id":    run_id,
        "timestamp": timestamp,
        "dataset":   dataset,
        "model":     model,
        "variant":   variant,
        "notes":     notes,
        "config":    config_safe,
        "results":   results,
    }
    with open(os.path.join(run_dir, "result.pkl"), "wb") as f:
        pickle.dump(snapshot, f)

    if model_src_path and os.path.exists(model_src_path):
        dst = os.path.join(run_dir, os.path.basename(model_src_path))
        shutil.copy2(model_src_path, dst)

    # Per-epoch telemetry (reward, policy entropy, advantage, critic spread).
    # Written beside the snapshot so a run's TRAJECTORY survives, not just its
    # final score -- the UNSW saturation and the AWID collapse were both only
    # visible in the trajectory.
    if history:
        try:
            import train_metrics
            train_metrics.write_history(
                os.path.join(run_dir, "epoch_metrics.csv"), history)
        except Exception as exc:
            print(f"  [run_logger] could not write epoch metrics: {exc}")

    trivial, macro = _baseline_and_macro(results)
    # The header is written only when the file is created, so ADDING a field
    # to MASTER_LOG_FIELDS silently changes the row layout while leaving a
    # stale header behind -- every row written afterwards then parses shifted.
    # That happened when `trivial` and `macro_recall` were introduced and cost
    # 20 rows' notes and run_dir until it was noticed. Reconcile instead.
    _migrate_header_if_needed()

    file_exists = os.path.exists(MASTER_LOG)
    with open(MASTER_LOG, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=MASTER_LOG_FIELDS)
        if not file_exists:
            writer.writeheader()
        writer.writerow({
            "run_id":      run_id,
            "timestamp":   timestamp,
            "dataset":     dataset,
            "model":       model,
            "variant":     variant or "",
            "accuracy":    results.get("accuracy", ""),
            "precision":   results.get("precision", ""),
            "recall":      results.get("recall", ""),
            "f1":          results.get("f1", ""),
            "trivial":     trivial,
            "macro_recall": macro,
            "config_json": json.dumps(config_safe, default=str),
            "notes":       notes,
            "run_dir":     os.path.relpath(run_dir, BASE),
        })

    if trivial != "":
        print(f"  [run_logger] trivial baseline {trivial:.4f}  "
              f"macro-recall {macro:.4f}  "
              f"margin {(results.get('accuracy', 0) - trivial) * 100:+.1f}pp")
    else:
        print("  [run_logger] no y_true/y_pred supplied -- trivial baseline and "
              "macro-recall left blank")
    print(f"  [run_logger] Snapshot saved -> {run_dir}")
    print(f"  [run_logger] Appended row   -> {MASTER_LOG}")
    return run_dir


def read_history(run_dir: str):
    """Per-epoch telemetry for one run, as a list of dicts.

    Accepts either a run_dir from results_log.csv or an absolute path. Returns
    [] when the run predates the telemetry, so callers can treat "no history"
    and "empty history" the same way.
    """
    import csv as _csv
    d = run_dir if os.path.isabs(run_dir) else os.path.join(BASE, run_dir)
    path = os.path.join(d, "epoch_metrics.csv")
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        rows = list(_csv.DictReader(f))
    out = []
    for r in rows:
        rec = {}
        for k, v in r.items():
            try:
                rec[k] = float(v) if v not in ("", None) else None
            except ValueError:
                rec[k] = v
        out.append(rec)
    return out


def list_runs(dataset: str = None, model: str = None):
    """Read the master log and return matching rows as a list of dicts.
    Handy for a quick `python -c "import run_logger as rl; ..."` comparison
    without re-opening every snapshot pickle."""
    if not os.path.exists(MASTER_LOG):
        return []
    with open(MASTER_LOG, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if dataset:
        rows = [r for r in rows if r["dataset"] == dataset]
    if model:
        rows = [r for r in rows if r["model"] == model]
    return rows


if __name__ == "__main__":
    # Quick CLI: `python run_logger.py [dataset] [model]` prints the master
    # log filtered to the given dataset/model, sorted by F1 descending.
    import sys
    ds = sys.argv[1] if len(sys.argv) > 1 else None
    md = sys.argv[2] if len(sys.argv) > 2 else None
    rows = list_runs(ds, md)
    if not rows:
        print(f"No runs logged yet in {MASTER_LOG}")
    else:
        def f1_key(r):
            try:
                return float(r["f1"])
            except (ValueError, TypeError):
                return -1.0
        rows.sort(key=f1_key, reverse=True)
        print(f"{'timestamp':<20}{'dataset':<9}{'model':<9}{'variant':<20}"
              f"{'acc':>8}{'f1':>8}   notes")
        for r in rows:
            acc = r["accuracy"]
            f1  = r["f1"]
            try:
                acc = f"{float(acc):.4f}"
            except (ValueError, TypeError):
                pass
            try:
                f1 = f"{float(f1):.4f}"
            except (ValueError, TypeError):
                pass
            print(f"{r['timestamp'][:19]:<20}{r['dataset']:<9}{r['model']:<9}"
                  f"{r['variant']:<20}{str(acc):>8}{str(f1):>8}   {r['notes'][:50]}")
