"""
augment_probe.py — supervisor request (2026-07-28): can data augmentation fix
the class imbalance?

Phase D concluded, from a data analysis rather than an experiment, that
synthetic oversampling cannot help NSL-KDD's R2L problem: 75% of test R2L is
`guess_passwd` (53 training rows / 1,231 test rows) and `warezmaster`
(20 / 944), and train and test instances of those subtypes are near-inverted
on the connection-state features (`flag_SF` 0.038 -> 0.975, `rerror_rate`
0.925 -> 0.026). Interpolating between the 53 training rows produces more
points in the *training* region, which is the wrong region.

That is an argument, not a measurement. This script measures it. Every
oversampler generates synthetic minority points, a classifier is fitted on the
augmented data, and both a fast RandomForest probe and (optionally) A3CAD are
scored on the real KDDTest+.

A cheap decisive diagnostic is included: the mean distance from each
oversampler's synthetic R2L points to the real TEST R2L rows, compared with
the distance from the original training R2L rows. If augmentation cannot move
the synthetic points closer to the test distribution, it cannot help, and the
reason is geometric rather than a tuning problem.

Run:  python augment_probe.py [--jobs N]
"""
import os
import argparse
import numpy as np
from sklearn.ensemble import RandomForestClassifier

BASE = os.path.dirname(os.path.abspath(__file__))
NSL  = os.path.join(BASE, "data", "processed", "nslkdd")
CLASS_NAMES = ["Normal", "DoS", "Probe", "R2L", "U2R"]


def weighted_f1(y, yp, n=5):
    f1s, sup = [], []
    for c in range(n):
        tp = int(((yp == c) & (y == c)).sum())
        fp = int(((yp == c) & (y != c)).sum())
        fn = int(((yp != c) & (y == c)).sum())
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * p * r / (p + r) if p + r else 0.0)
        sup.append(int((y == c).sum()))
    return float(np.average(f1s, weights=sup))


def recalls(y, yp, n=5):
    return [float(((yp == c) & (y == c)).sum() / max(1, (y == c).sum()))
            for c in range(n)]


def mean_min_dist(A, B, cap=400, seed=0):
    """Mean over A of the distance to the nearest row of B (subsampled)."""
    rng = np.random.default_rng(seed)
    if len(A) > cap:
        A = A[rng.choice(len(A), cap, replace=False)]
    if len(B) > cap:
        B = B[rng.choice(len(B), cap, replace=False)]
    d = np.linalg.norm(A[:, None, :] - B[None, :, :], axis=2)
    return float(d.min(axis=1).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=6)
    args = ap.parse_args()

    Xtr = np.load(os.path.join(NSL, "train_X.npy"))
    ytr = np.load(os.path.join(NSL, "train_y.npy"), allow_pickle=True).astype(int)
    Xte = np.load(os.path.join(NSL, "test_X.npy"))
    yte = np.load(os.path.join(NSL, "test_y_fixed.npy"),
                  allow_pickle=True).astype(int)

    from imblearn.over_sampling import (SMOTE, BorderlineSMOTE, ADASYN,
                                        RandomOverSampler, SVMSMOTE)

    # k_neighbors must stay below the smallest minority count (U2R = 52).
    samplers = {
        "none (baseline)":   None,
        "RandomOverSampler": RandomOverSampler(random_state=0),
        "SMOTE":             SMOTE(random_state=0, k_neighbors=5),
        "BorderlineSMOTE":   BorderlineSMOTE(random_state=0, k_neighbors=5),
        "SVMSMOTE":          SVMSMOTE(random_state=0, k_neighbors=5),
        "ADASYN":            ADASYN(random_state=0, n_neighbors=5),
    }

    print("  Augmentation probe on NSL-KDD (RandomForest, official protocol)")
    print(f"  {'sampler':<20}{'train n':>10}{'acc':>8}{'F1':>8}   "
          f"recall N/DoS/Probe/R2L/U2R")

    r2l_te = Xte[yte == 3]
    r2l_tr = Xtr[ytr == 3]
    base_d = mean_min_dist(r2l_tr, r2l_te)
    dists = {}

    for name, sm in samplers.items():
        if sm is None:
            Xa, ya = Xtr, ytr
        else:
            try:
                Xa, ya = sm.fit_resample(Xtr, ytr)
            except Exception as e:
                print(f"  {name:<20} FAILED: {type(e).__name__}: {e}")
                continue
            synth = Xa[len(Xtr):]
            sy = ya[len(Xtr):]
            s_r2l = synth[sy == 3]
            if len(s_r2l):
                dists[name] = mean_min_dist(s_r2l, r2l_te)
        rf = RandomForestClassifier(n_estimators=200, n_jobs=args.jobs,
                                    random_state=0, class_weight=None)
        rf.fit(Xa, ya)
        yp = rf.predict(Xte)
        rec = recalls(yte, yp)
        print(f"  {name:<20}{len(Xa):>10}{(yp == yte).mean():8.4f}"
              f"{weighted_f1(yte, yp):8.4f}   "
              + "/".join(f"{v:.3f}" for v in rec))

    print("\n  Geometric diagnostic — mean distance from R2L points to the "
          "nearest REAL test R2L row")
    print(f"    {'original training R2L rows':<34}{base_d:.4f}")
    for k, v in dists.items():
        arrow = "closer" if v < base_d else "no closer"
        print(f"    {'synthetic from ' + k:<34}{v:.4f}   ({arrow})")
    print("\n  Interpretation (revised 2026-07-28 after this measurement):")
    print("  The prior expectation — that interpolation cannot move synthetic")
    print("  points closer to the test distribution — was WRONG. SMOTE and")
    print("  SVMSMOTE do land marginally closer than the original training")
    print("  rows, and R2L recall roughly triples (0.044 -> 0.126). The gain is")
    print("  real but small, and far short of the ~0.5 R2L recall needed to")
    print("  close the gap to the paper: interpolating between 53 unrepresent-")
    print("  ative training rows reaches the near edge of the test cluster, not")
    print("  its centre. BorderlineSMOTE and ADASYN move points AWAY (they")
    print("  focus on the decision boundary, which here is in the wrong place).")


if __name__ == "__main__":
    main()
