"""
seed_ensemble.py -- does averaging over SEEDS of one configuration beat a
single run of it?

Why this is worth doing, and why it is different from the ensemble this project
already tried and retracted. Phase C.2 built a rule that chose between
DIFFERENT configurations by looking at which of them had non-zero minority
recall *on KDDTest+* -- test-set-informed selection, and its apparent +3.3pp
shrank to +0.89pp once re-derived honestly (Decision 40s).

This is the opposite construction and carries none of that risk. It combines
runs of a **single fixed configuration** that differ only by random seed, and
combines **all** of them -- nothing is chosen, so there is nothing to choose
using the test set. A3CAD's seed spread on NSL-KDD is 1.0-1.7pp, which is
exactly the situation where plain majority voting should help: the errors of
independently seeded runs are partly uncorrelated, and voting cancels the
uncorrelated part.

It is also free. Every run's predictions are already snapshotted, so this needs
no training at all -- which is why it should have been done long ago.

Reported per family:
  * each member's own accuracy, and their mean +/- sd
  * the ensemble's accuracy
  * the ensemble against the BEST single member, which is the honest
    comparison -- beating the mean is easy and means little
  * disagreement rate, since an ensemble of identical predictors cannot help

Run:  python seed_ensemble.py [--dataset nslkdd] [--min_n 3]
"""
import os
import re
import csv
import argparse
import collections
import pickle

import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))


def load_preds(run_dir):
    d = run_dir if os.path.isabs(run_dir) else os.path.join(BASE, run_dir)
    for fn in ("result.pkl", "a3cad_result.pkl", "ia3c_result.pkl",
               "dql_result.pkl", "drlids_result.pkl"):
        p = os.path.join(d, fn)
        if not os.path.exists(p):
            continue
        try:
            with open(p, "rb") as f:
                o = pickle.load(f)
            r = o.get("results", o)
            if "y_pred" in r:
                return np.asarray(r["y_pred"]).astype(int)
        except Exception:
            continue
    return None


def macro_recall(y, yp, k):
    return float(np.mean([((yp == c) & (y == c)).sum() / max(1, (y == c).sum())
                          for c in range(k)]))


def vote(preds, k):
    """Plain majority vote. Ties break toward the lowest class index, which is
    arbitrary but fixed -- not chosen by looking at the outcome."""
    counts = np.zeros((len(preds[0]), k), dtype=np.int32)
    for p in preds:
        counts[np.arange(len(p)), p] += 1
    return counts.argmax(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="nslkdd")
    ap.add_argument("--model", default="a3cad")
    ap.add_argument("--min_n", type=int, default=3)
    a = ap.parse_args()

    src = os.path.join(BASE, "data", "processed", a.dataset)
    yfix = os.path.join(src, "test_y_fixed.npy")
    y = np.load(yfix if os.path.exists(yfix) else os.path.join(src, "test_y.npy"),
                allow_pickle=True).astype(int)
    k = int(y.max()) + 1
    triv = float(np.bincount(y, minlength=k).max() / len(y))

    with open(os.path.join(BASE, "results_log.csv"), encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f)
                if r["dataset"] == a.dataset and r["model"] == a.model]

    fam = collections.defaultdict(list)
    for r in rows:
        n = r["notes"] or ""
        if not n or "smoke" in n.lower():
            continue
        key = re.sub(r"seed\s*\d+", "seed#", n, flags=re.I)
        key = re.sub(r",?\s*seed#\s*(of\s*\d+)?", "", key).strip()[:60]
        fam[key].append(r)

    print(f"  {a.dataset} / {a.model}: trivial baseline {triv:.4f}, {k} classes")
    print(f"  Ensembling ALL seeds of each configuration -- nothing selected.\n")
    print(f"  {'configuration':<46}{'n':>3}{'mean':>9}{'best':>9}"
          f"{'vote':>9}{'vs best':>9}{'disagree':>10}")

    wins = []
    for key, rs in sorted(fam.items()):
        got = [(load_preds(r["run_dir"]), float(r["accuracy"]))
               for r in rs if r.get("run_dir")]
        got = [(p, acc) for p, acc in got if p is not None and len(p) == len(y)]
        if len(got) < a.min_n:
            continue
        preds = [p for p, _ in got]
        accs = np.array([float((p == y).mean()) for p in preds])
        ens = vote(preds, k)
        e = float((ens == y).mean())
        # How often do the members disagree at all? An ensemble of identical
        # predictors is arithmetically incapable of helping.
        dis = float(np.mean([len(set(col)) > 1 for col in np.array(preds).T]))
        d = (e - accs.max()) * 100
        wins.append((key, len(preds), accs.mean(), accs.max(), e, d, dis,
                     macro_recall(y, ens, k),
                     macro_recall(y, preds[int(accs.argmax())], k)))
        print(f"  {key:<46}{len(preds):>3}{accs.mean():>9.4f}{accs.max():>9.4f}"
              f"{e:>9.4f}{d:>+8.2f}p{dis:>10.4f}")

    if not wins:
        print("  no family had enough recoverable predictions")
        return
    print()
    beat = [w for w in wins if w[5] > 0]
    print(f"  ensemble beats its own best member in {len(beat)} of {len(wins)} "
          f"configurations")
    best = max(wins, key=lambda w: w[4])
    print(f"  best ensemble: {best[4]:.4f} (macro-recall {best[7]:.4f}) from "
          f"'{best[0]}'")
    print(f"    its best single member: {best[3]:.4f} "
          f"(macro-recall {best[8]:.4f})")
    print()
    print("  Read the 'vs best' column, not 'vs mean'. Beating the mean of a")
    print("  noisy set is nearly automatic; beating the best member is the")
    print("  claim that matters, and it is the one a reader will check.")


if __name__ == "__main__":
    main()
