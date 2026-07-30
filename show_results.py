"""
show_results.py  --  Aggregate and display all model results.

Reads every *_result.pkl saved by baselines.py, dql.py, ia3c.py,
drl_ids.py, and a3cad.py and prints a comparison table per dataset.

Run:
    venv/Scripts/python show_results.py
    venv/Scripts/python show_results.py --dataset nslkdd
    venv/Scripts/python show_results.py --csv          # also write results.csv
"""

import os
import pickle
import argparse

DATA_DIR = os.path.join(os.path.dirname(__file__), "data", "processed")

DATASETS = ["nslkdd", "unsw", "awid"]

# (dir suffix, result file prefix, display name) — order = table row order
# Classical/DL baselines (NaiveBayes, SVM, MLP, CNN, DQN) were dropped from
# this table: never run against the current pipeline, only archived
# pre-rewrite placeholders existed, so they printed as all-dashes rows.
# ─────────────────────────────────────────────────────────────────────────────
# STALENESS WARNING (added 2026-07-30 after an audit)
#
# This script reads the SHARED per-variant output paths
# (data/processed/{dataset}_{model}/). Since Phase D.0.3, seeded runs write to
# their own {..}_seed{N}/ directories instead, so the shared paths are frozen at
# whatever last wrote them — which for NSL-KDD A3CAD is a July-15 lr-sweep
# artifact scoring 0.7558. That is 2.3pp below the current faithful 3-seed mean
# (0.7783) and 3.5pp below the best configuration (0.7905, SMOTE, 4 seeds).
#
# So this script's A3CAD rows are NOT the project's current results and must not
# be quoted. Authoritative sources, in order of preference:
#   1. docs/RESULTS_TABLE.md   — curated model x dataset comparison vs the paper
#   2. python paper_compare.py --all   — ranks every logged run
#   3. results_log.csv         — append-only record of all runs with configs
#
# Kept because its paper-target table and per-dataset layout are still useful.
# ─────────────────────────────────────────────────────────────────────────────

MODEL_DIRS = [
    ("dql",          "dql",    "DQL [10]"),
    ("ia3c",         "ia3c",   "IA3C [12]"),
    ("drlids",       "drlids", "DRL-IDS [11]"),
    ("a3cad_nohgso", "a3cad",  "A3CAD w/o FS"),
    ("a3cad",        "a3cad",  "A3CAD (ours)"),
]

# Paper target values from Dong 2024 Tables 1-3, extracted VERBATIM from the
# PDF on 2026-07-07 (column order: DQL, DRL-IDS, IA3C, A3CAD w/o FS, Proposed).
# Note: the paper's Recall rows equal its Accuracy rows in all three tables —
# the weighted-averaging identity — confirming weighted metrics match the
# paper's protocol.
# Format: (accuracy, f1)
PAPER_TARGETS = {
    "nslkdd": {
        "DQL [10]":      (0.7715, 0.7528),
        "DRL-IDS [11]":  (0.7894, 0.7543),
        "IA3C [12]":     (0.8094, 0.8009),
        "A3CAD w/o FS":  (0.8200, 0.8152),
        "A3CAD (ours)":  (0.8413, 0.8400),
    },
    "unsw": {
        "DQL [10]":      (0.8297, 0.8332),
        "DRL-IDS [11]":  (0.8591, 0.8606),
        "IA3C [12]":     (0.8667, 0.8779),
        "A3CAD w/o FS":  (0.9034, 0.9125),
        "A3CAD (ours)":  (0.9251, 0.9342),
    },
    "awid": {
        "DQL [10]":      (0.9441, 0.9480),
        "DRL-IDS [11]":  (0.9582, 0.9597),
        "IA3C [12]":     (0.9709, 0.9762),
        "A3CAD w/o FS":  (0.9743, 0.9782),
        "A3CAD (ours)":  (0.9921, 0.9923),
    },
}


def load_result(dataset, dir_suffix, file_prefix):
    path = os.path.join(DATA_DIR, f"{dataset}_{dir_suffix}",
                        f"{file_prefix}_result.pkl")
    if not os.path.exists(path):
        return None, None
    import datetime
    mtime = datetime.date.fromtimestamp(os.path.getmtime(path)).isoformat()
    with open(path, "rb") as f:
        return pickle.load(f), mtime


def fmt(val):
    if val is None:
        return "  --  "
    return f"{val:.4f}"


def print_table(dataset, rows):
    targets = PAPER_TARGETS.get(dataset, {})
    col_w = 16

    header = (f"{'Model':<{col_w}}  {'Accuracy':>8}  {'Precision':>9}  "
              f"{'Recall':>6}  {'F1':>6}  {'Paper Acc':>9}  {'Paper F1':>8}  "
              f"{'Run date':>10}")
    sep    = "-" * len(header)

    print(f"\n{'='*len(header)}")
    print(f"  {dataset.upper()}")
    print(f"{'='*len(header)}")
    print(header)
    print(sep)

    csv_rows = []
    for dir_suffix, file_prefix, display in MODEL_DIRS:
        r, run_date = load_result(dataset, dir_suffix, file_prefix)
        if r is None:
            acc = prec = rec = f1 = None
        else:
            acc  = r.get("accuracy")
            prec = r.get("precision")
            rec  = r.get("recall")
            f1   = r.get("f1")

        t = targets.get(display, (None, None))
        t_acc, t_f1 = t

        status = ""
        if acc is not None and t_acc is not None:
            diff = acc - t_acc
            status = f"  ({diff:+.4f})"

        print(f"{display:<{col_w}}  {fmt(acc):>8}  {fmt(prec):>9}  "
              f"{fmt(rec):>6}  {fmt(f1):>6}  {fmt(t_acc):>9}  "
              f"{fmt(t_f1):>8}  {run_date or '   --   ':>10}{status}")

        csv_rows.append({
            "dataset": dataset, "model": display,
            "accuracy": acc, "precision": prec,
            "recall": rec, "f1": f1,
            "paper_accuracy": t_acc, "paper_f1": t_f1,
            "run_date": run_date,
        })

    print(sep)
    return csv_rows


def write_csv(all_rows, path="results.csv"):
    import csv
    fields = ["dataset", "model", "accuracy", "precision",
              "recall", "f1", "paper_accuracy", "paper_f1", "run_date"]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(all_rows)
    print(f"\nCSV saved -> {path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=DATASETS + ["all"], default="all")
    parser.add_argument("--csv",     action="store_true",
                        help="Also write results.csv")
    args = parser.parse_args()

    datasets = DATASETS if args.dataset == "all" else [args.dataset]
    all_rows = []
    for ds in datasets:
        rows = print_table(ds, MODEL_DIRS)
        all_rows.extend(rows)

    if args.csv:
        write_csv(all_rows)


if __name__ == "__main__":
    main()
