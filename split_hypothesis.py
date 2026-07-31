"""
split_hypothesis.py -- is the UNSW gap the evaluation SPLIT rather than the
features?

Why this exists. This project spent weeks attributing the UNSW-NB15 gap to the
paper's one-hot encoding of srcip/dstip. Decision 76 retracted that: encoding
the addresses is worth +0.05pp, and the "98.3% purity" figure was never
adjusted for a 96.3% base rate. What survives is a much larger and much
simpler discrepancy -- RandomForest scores 0.9910 on a random split of the raw
part files while the supervised ceiling on the official partition is 0.7461.

That comparison is not clean on its own: the two differ in rows, class mixture
and feature construction all at once. This script isolates the split by holding
everything else fixed. Same rows, same features, same model -- only the
partition changes:

    A  official   UNSW_NB15_training-set / testing-set, as published
    B  pooled     the identical rows, pooled and re-split at random 80/20

If B >> A, the official partition is doing the work, and a paper reporting
~0.90-0.93 on this data is reporting a number the official split does not
produce -- regardless of which features it encoded.

RandomForest is the probe for the same reason as in ip_feature_test.py: the
question is what the DATA supports, not how well a particular agent exploits
it. Absolute values are RandomForest's, not A3CAD's.

Run:  python split_hypothesis.py [--jobs 6]
"""
import os
import argparse
import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(BASE, "data", "processed", "unsw_official")
CLASSES = ["Normal", "Fuzzers", "Analysis", "Backdoors", "DoS",
           "Exploits", "Generic", "Reconnaissance", "Shellcode", "Worms"]


def weighted_f1(y, yp):
    f1s, sup = [], []
    for c in np.unique(y):
        tp = int(((yp == c) & (y == c)).sum())
        fp = int(((yp == c) & (y != c)).sum())
        fn = int(((yp != c) & (y == c)).sum())
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * p * r / (p + r) if p + r else 0.0)
        sup.append(int((y == c).sum()))
    return float(np.average(f1s, weights=sup))


def evaluate(name, Xtr, ytr, Xte, yte, jobs):
    from sklearn.ensemble import RandomForestClassifier
    clf = RandomForestClassifier(n_estimators=300, n_jobs=jobs,
                                 random_state=0, class_weight=None)
    clf.fit(Xtr, ytr)
    yp = clf.predict(Xte)
    acc, f1 = float((yp == yte).mean()), weighted_f1(yte, yp)
    rec = [float(((yp == c) & (yte == c)).sum() / max(1, (yte == c).sum()))
           for c in range(len(CLASSES))]
    triv = float(np.bincount(yte, minlength=len(CLASSES)).max() / len(yte))
    print("  %-34s acc %.4f  F1 %.4f  macro-recall %.4f  trivial %.4f"
          % (name, acc, f1, float(np.mean(rec)), triv))
    print("  %-34s %s" % ("", "  ".join("%s %.2f" % (c[:4], v)
                                        for c, v in zip(CLASSES, rec))))
    return acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    Xtr = np.load(os.path.join(SRC, "train_X.npy"))
    ytr = np.load(os.path.join(SRC, "train_y.npy"), allow_pickle=True).astype(int)
    Xte = np.load(os.path.join(SRC, "test_X.npy"))
    yte = np.load(os.path.join(SRC, "test_y.npy"), allow_pickle=True).astype(int)

    print("  Same rows, same features, same model. Only the split changes.")
    print("  train %s   test %s   %d classes"
          % (Xtr.shape, Xte.shape, len(CLASSES)))
    print()

    acc_off = evaluate("A  official partition", Xtr, ytr, Xte, yte, a.jobs)
    print()

    X = np.concatenate([Xtr, Xte])
    y = np.concatenate([ytr, yte])
    rng = np.random.default_rng(a.seed)
    idx = rng.permutation(len(X))
    cut = int(0.8 * len(X))
    acc_rnd = evaluate("B  pooled, random 80/20", X[idx[:cut]], y[idx[:cut]],
                       X[idx[cut:]], y[idx[cut:]], a.jobs)

    print()
    print("  " + "=" * 68)
    print("  official partition      %.4f" % acc_off)
    print("  same rows, random split %.4f   (%+.1f pp from the split ALONE)"
          % (acc_rnd, (acc_rnd - acc_off) * 100))
    print()
    print("  Reference points on UNSW:")
    print("    Dong 2024, A3CAD no-FS / +HGSO     0.9034 / 0.9251")
    print("    our A3CAD no-FS, official split    0.7127")
    print("    our DQL control, official split    0.7313  (paper 0.8297)")
    print("    supervised ceiling, official split 0.7461")
    print("    RandomForest, raw part files       0.9910")
    print()
    print("  If B lands near the paper's 0.90-0.93 while A stays near 0.75,")
    print("  the partition explains the gap on its own, and no feature-encoding")
    print("  argument is needed to account for it.")


if __name__ == "__main__":
    main()
