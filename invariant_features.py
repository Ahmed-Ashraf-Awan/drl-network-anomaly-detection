"""
invariant_features.py -- domain-generalisation feature selection, using attack
SUBTYPES as domains.

The motivation is the measurement, not a hunch. Decision 107 showed the models
fit NSL-KDD's training set to 0.982 and lose 22 points at test, and that the
gap is invariant to how well training is fitted -- so nothing on the training
side moves it. Decision 105 showed why marginal test-time adaptation cannot
help: the aggregate p(x) barely moves (0.54 sd max) while individual classes
move up to 21 sd. The failure is WITHIN-class shift.

NSL-KDD makes that concrete: 23 attack subtypes in training, 38 at test, 17 of
which are never seen during training. A model that leans on a feature which
happens to identify `neptune` will not recognise `mailbomb`, even though both
are DoS.

That is exactly the setting domain generalisation addresses. Treating each
SUBTYPE as a domain, the features worth keeping are those whose relationship to
the class label is STABLE across domains; the features to drop are those that
separate classes well on average but do so differently in each subtype -- they
are shortcuts that will not survive an unseen subtype.

This is computed from TRAINING DATA ONLY. Test subtypes are never touched, so
there is no leakage: the selection could be made by someone who has never seen
the test set.

Instability score for feature j:
    across the subtypes of each class, how much does that feature's mean move,
    in units of its overall training spread; averaged over classes, weighted by
    subtype support.

A high score means "this feature means different things in different subtypes
of the same class" -- the signature of a shortcut.

Probe with a fast supervised model first: if dropping unstable features cannot
help a strong classifier, it will not help A3CAD, and that costs minutes
instead of hours.

Run:  python invariant_features.py [--drop 10,20,30]
"""
import os
import argparse
import collections

import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
NSL = os.path.join(BASE, "data", "processed", "nslkdd")
CLASSES = ["Normal", "DoS", "Probe", "R2L", "U2R"]


def instability(X, y, sub, min_rows=30):
    """Per-feature: how much its class-conditional mean moves BETWEEN SUBTYPES
    of the same class, in units of the feature's overall training sd."""
    sd = X.std(0) + 1e-9
    score = np.zeros(X.shape[1])
    weight = 0.0
    for c in np.unique(y):
        m = y == c
        subs = [s for s, n in collections.Counter(sub[m]).items() if n >= min_rows]
        if len(subs) < 2:
            continue                      # needs >=2 domains to compare
        means = np.stack([X[m][sub[m] == s].mean(0) for s in subs])
        w = float(m.sum())
        score += w * (means.std(0) / sd)  # spread of the per-subtype means
        weight += w
    return score / max(weight, 1e-9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--drop", default="10,20,30,40")
    ap.add_argument("--jobs", type=int, default=6)
    a = ap.parse_args()

    X = np.load(os.path.join(NSL, "train_X.npy"))
    y = np.load(os.path.join(NSL, "train_y.npy"), allow_pickle=True).astype(int)
    sub = np.load(os.path.join(NSL, "train_subtypes.npy"), allow_pickle=True)
    Xte = np.load(os.path.join(NSL, "test_X.npy"))
    yte = np.load(os.path.join(NSL, "test_y_fixed.npy"),
                  allow_pickle=True).astype(int)

    print(f"  train {X.shape}, {len(set(sub))} subtypes as domains")
    print(f"  test  {Xte.shape}, 38 subtypes of which 17 are unseen in training")
    print("  selection uses TRAINING DATA ONLY -- no test subtype is inspected\n")

    inst = instability(X, y, sub)
    order = np.argsort(-inst)                 # most unstable first
    print("  most subtype-unstable features (candidate shortcuts):")
    for j in order[:6]:
        print(f"    feature {j:>3}  instability {inst[j]:.3f} sd")
    print("  most stable:")
    for j in order[::-1][:3]:
        print(f"    feature {j:>3}  instability {inst[j]:.3f} sd")

    from sklearn.ensemble import RandomForestClassifier

    def probe(keep):
        clf = RandomForestClassifier(n_estimators=200, n_jobs=a.jobs,
                                     random_state=0)
        clf.fit(X[:, keep], y)
        p = clf.predict(Xte[:, keep])
        acc = float((p == yte).mean())
        rec = [float(((p == c) & (yte == c)).sum() / max(1, (yte == c).sum()))
               for c in range(5)]
        return acc, float(np.mean(rec)), rec

    triv = float(np.bincount(yte, minlength=5).max() / len(yte))
    print(f"\n  RandomForest probe (trivial {triv:.4f}); "
          f"drops are of the MOST UNSTABLE features")
    print(f"    {'kept':<26}{'acc':>8}{'macro-R':>10}   per-class recall")
    base = probe(np.arange(X.shape[1]))
    print(f"    {'all 122 (baseline)':<26}{base[0]:>8.4f}{base[1]:>10.4f}   "
          + " ".join(f"{v:.2f}" for v in base[2]))
    for d in [int(x) for x in a.drop.split(",")]:
        keep = np.sort(order[d:])
        acc, mac, rec = probe(keep)
        print(f"    {f'drop {d} most unstable':<26}{acc:>8.4f}{mac:>10.4f}   "
              + " ".join(f"{v:.2f}" for v in rec)
              + f"   {(acc-base[0])*100:+.2f}pp acc, {(mac-base[1])*100:+.2f}pp macro")
    # Control: dropping the same NUMBER of features at random tells us whether
    # any gain is about instability or merely about having fewer features.
    rng = np.random.default_rng(0)
    d = int(a.drop.split(",")[1]) if "," in a.drop else int(a.drop)
    accs = []
    for _ in range(5):
        keep = np.sort(rng.choice(X.shape[1], X.shape[1] - d, replace=False))
        accs.append(probe(keep)[0])
    print(f"    {f'CONTROL: drop {d} at random':<26}{np.mean(accs):>8.4f}"
          f"{'':>10}   mean of 5 draws, sd {np.std(accs):.4f}")


if __name__ == "__main__":
    main()
