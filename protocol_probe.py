"""
protocol_probe.py — does the EVALUATION PROTOCOL explain the residual gap?

Phase D.5 established that on the official NSL-KDD protocol (train on
KDDTrain+, test on KDDTest+) three independent model families all land at
0.748-0.783, and that the failing rows are indistinguishable from Normal in
the 122-feature representation. Dong 2024 reports 0.8413.

If the method cannot reach 0.8413 on the official protocol, the natural
question is which protocol it *can* be reached on. NSL-KDD results in the
literature vary enormously with protocol, and several common choices inflate
scores substantially:

  P1  official          train KDDTrain+           -> test KDDTest+
  P2  train-only split  random 80/20 of KDDTrain+ -> in-distribution
  P3  pooled split      pool both files, random 80/20
                        (widely used, and leaks test subtypes into training)
  P4  partial leak      KDDTrain+ plus x% of KDDTest+ -> test remaining
                        KDDTest+, swept over x

RandomForest is used as the probe: it costs minutes rather than hours, and
Phase D.5 measured its offset from A3CAD on the official protocol
(0.7476 vs 0.7830), so protocol DIFFERENCES read across. Absolute values are
RandomForest's, not A3CAD's — any protocol that looks decisive gets re-run
with the real model.

This is a PROTOCOL PROBE, not a reproduction. None of these numbers is a
reproduction of Dong 2024 and none may be reported as one.

Run:  python protocol_probe.py [--jobs N]
"""
import os
import argparse
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

BASE = os.path.dirname(os.path.abspath(__file__))
NSL  = os.path.join(BASE, "data", "processed", "nslkdd")
PAPER = 0.8413


def fit_eval(Xtr, ytr, Xte, yte, jobs, seed=0):
    rf = RandomForestClassifier(n_estimators=200, n_jobs=jobs,
                                random_state=seed, class_weight="balanced")
    rf.fit(Xtr, ytr)
    yp = rf.predict(Xte)
    acc = float((yp == yte).mean())
    # weighted F1 without sklearn's extra import cost
    f1s, sup = [], []
    for c in np.unique(yte):
        tp = int(((yp == c) & (yte == c)).sum())
        fp = int(((yp == c) & (yte != c)).sum())
        fn = int(((yp != c) & (yte == c)).sum())
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * p * r / (p + r) if p + r else 0.0)
        sup.append(int((yte == c).sum()))
    f1 = float(np.average(f1s, weights=sup))
    return acc, f1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args()

    Xtr = np.load(os.path.join(NSL, "train_X.npy"))
    ytr = np.load(os.path.join(NSL, "train_y.npy"), allow_pickle=True).astype(int)
    Xte = np.load(os.path.join(NSL, "test_X.npy"))
    yte = np.load(os.path.join(NSL, "test_y_fixed.npy"),
                  allow_pickle=True).astype(int)

    print(f"  RandomForest protocol probe (paper target {PAPER})")
    print(f"  {'protocol':<44}{'acc':>8}{'F1':>8}{'vs paper':>10}")

    rows = []

    acc, f1 = fit_eval(Xtr, ytr, Xte, yte, args.jobs)
    rows.append(("P1 official (KDDTrain+ -> KDDTest+)", acc, f1))

    a, b, c, d = train_test_split(Xtr, ytr, test_size=0.2, random_state=0,
                                  stratify=ytr)
    acc, f1 = fit_eval(a, c, b, d, args.jobs)
    rows.append(("P2 random 80/20 of KDDTrain+ only", acc, f1))

    Xall = np.vstack([Xtr, Xte])
    yall = np.concatenate([ytr, yte])
    a, b, c, d = train_test_split(Xall, yall, test_size=0.2, random_state=0,
                                  stratify=yall)
    acc, f1 = fit_eval(a, c, b, d, args.jobs)
    rows.append(("P3 pooled train+test, random 80/20", acc, f1))

    for frac in (0.1, 0.25, 0.5):
        idx = np.arange(len(Xte))
        leak, hold = train_test_split(idx, train_size=frac, random_state=0,
                                      stratify=yte)
        acc, f1 = fit_eval(np.vstack([Xtr, Xte[leak]]),
                           np.concatenate([ytr, yte[leak]]),
                           Xte[hold], yte[hold], args.jobs)
        rows.append((f"P4 KDDTrain+ plus {int(frac*100)}% of KDDTest+", acc, f1))

    for name, acc, f1 in rows:
        print(f"  {name:<44}{acc:8.4f}{f1:8.4f}{acc - PAPER:+10.4f}")

    print("\n  Reference points on the OFFICIAL protocol (Phase D.5):")
    print("    RandomForest 0.7476 | 1-NN 0.7524 | A3CAD (ours) 0.7830 | "
          "Dong 0.8413")
    print("  NOTE: probe values are RandomForest's. A3CAD scored +3.5pp over "
          "RandomForest\n        on the official protocol, so read the "
          "protocol DIFFERENCES, not the levels.")


if __name__ == "__main__":
    main()
