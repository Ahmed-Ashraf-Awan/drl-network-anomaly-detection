"""
awid_diagnostic.py -- why do models degenerate on AWID, and why do the numbers
lag the paper?

What is already established. Decision 79 showed AWID needs class imbalance AND
distribution shift together: the same network fits AWID's training set to
0.9995 and still predicts only 2 of 4 classes on test, and NSL-KDD thinned to
95% majority does NOT degenerate. Decision 64 found Impersonation recall going
from 1.000 in-distribution to 0.066 on test, with 92.9% of it landing in
Injection. Decision 47 found HGSO actively harmful here (14 features give
macro-recall 0.249 against 0.620 for all 49).

What is NOT established is the SHAPE of the shift, and that is what this
measures. UNSW's problem turned out to be a quota-built partition with a 1.41x
prior shift on the majority class (Decisions 80-82). AWID's train and test
files are separate captures, so the failure could be:

  A  LABEL SHIFT -- like UNSW, the class mixture differs between halves. If the
     priors barely move, this is ruled out and the cause is feature-side.

  B  FEATURE SHIFT WITHIN A CLASS -- the same attack looks different in the two
     captures. Measured per class as the standardised distance between the
     train and test centroids, so classes can be ranked by how far they moved,
     and the individual features responsible named.

  C  TEST ROWS FALLING INSIDE ANOTHER CLASS -- for a sample of test rows, is
     the nearest TRAINING row the same class? 1-NN is a pure memoriser, so if
     a test row's nearest training neighbour has a different label, no model
     learning from that training set will place it correctly. This is the
     decisive one: it measures the ceiling the shift imposes, without any
     model to blame.

  D  SYMMETRY -- train on the test half and score on the train half. Poor
     transfer in both directions means the captures disagree with each other,
     rather than one being unrepresentative of the other.

Every accuracy is reported with its trivial baseline, per Decision 83.

Run:  python awid_diagnostic.py [--sample 200000]
"""
import os
import argparse
import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(BASE, "data", "processed", "awid")
NAMES = ["Normal", "Impersonation", "Injection", "Flooding"]
N = 4


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=int, default=200000)
    ap.add_argument("--nn_sample", type=int, default=6000)
    ap.add_argument("--jobs", type=int, default=6)
    a = ap.parse_args()
    rng = np.random.default_rng(0)

    Xtr = np.load(os.path.join(SRC, "train_X.npy"), mmap_mode="r")
    ytr = np.load(os.path.join(SRC, "train_y.npy"), allow_pickle=True).astype(int)
    Xte = np.load(os.path.join(SRC, "test_X.npy"), mmap_mode="r")
    yte = np.load(os.path.join(SRC, "test_y.npy"), allow_pickle=True).astype(int)
    print("  train %s   test %s" % (Xtr.shape, Xte.shape))

    # ---- A. label shift ----------------------------------------------------
    ctr = np.bincount(ytr, minlength=N).astype(float)
    cte = np.bincount(yte, minlength=N).astype(float)
    ptr, pte = ctr / ctr.sum(), cte / cte.sum()
    print()
    print("  A. LABEL SHIFT")
    print("     %-16s %10s %10s %9s %9s %7s"
          % ("class", "train n", "test n", "train %", "test %", "ratio"))
    for i in range(N):
        r = pte[i] / ptr[i] if ptr[i] else float("nan")
        print("     %-16s %10s %10s %8.2f%% %8.2f%% %7.2f"
              % (NAMES[i], f"{int(ctr[i]):,}", f"{int(cte[i]):,}",
                 ptr[i] * 100, pte[i] * 100, r))
    print("     total variation distance: %.4f   (UNSW-official: 0.1311)"
          % (0.5 * np.abs(ptr - pte).sum()))

    # ---- B. per-class feature shift ---------------------------------------
    itr = rng.choice(len(ytr), min(a.sample, len(ytr)), replace=False)
    ite = rng.choice(len(yte), min(a.sample, len(yte)), replace=False)
    A, ya = np.asarray(Xtr[np.sort(itr)]), ytr[np.sort(itr)]
    B, yb = np.asarray(Xte[np.sort(ite)]), yte[np.sort(ite)]
    sd = A.std(0) + 1e-9
    print()
    print("  B. FEATURE SHIFT WITHIN EACH CLASS")
    print("     centroid distance between the train and test capture,")
    print("     in units of the training feature's own standard deviation")
    for c in range(N):
        ma, mb = ya == c, yb == c
        if ma.sum() < 10 or mb.sum() < 10:
            print("     %-16s too few rows" % NAMES[c])
            continue
        d = (B[mb].mean(0) - A[ma].mean(0)) / sd
        top = np.argsort(-np.abs(d))[:3]
        print("     %-16s mean |shift| %6.3f   max %6.3f   worst features: %s"
              % (NAMES[c], float(np.abs(d).mean()), float(np.abs(d).max()),
                 ", ".join("f%d %+.1f sd" % (t, d[t]) for t in top)))

    # ---- C. nearest training neighbour ------------------------------------
    print()
    print("  C. IS THE NEAREST *TRAINING* ROW THE SAME CLASS?")
    print("     1-NN is a pure memoriser, so a test row whose nearest training")
    print("     neighbour is another class cannot be placed by ANY model that")
    print("     learns from this training set.")
    from sklearn.neighbors import KNeighborsClassifier
    ktr = rng.choice(len(ya), min(60000, len(ya)), replace=False)
    knn = KNeighborsClassifier(n_neighbors=1, n_jobs=a.jobs).fit(A[ktr], ya[ktr])
    kte = rng.choice(len(yb), min(a.nn_sample, len(yb)), replace=False)
    pred = knn.predict(B[kte])
    truth = yb[kte]
    print("     %-16s %8s  %s" % ("true class", "same", "where it actually lands"))
    for c in range(N):
        m = truth == c
        if m.sum() == 0:
            continue
        same = float((pred[m] == c).mean())
        hist = np.bincount(pred[m], minlength=N) / m.sum()
        where = ", ".join("%s %.0f%%" % (NAMES[j], hist[j] * 100)
                          for j in np.argsort(-hist)[:2] if hist[j] > 0.01)
        print("     %-16s %7.1f%%  %s" % (NAMES[c], same * 100, where))
    triv = float(np.bincount(truth, minlength=N).max() / len(truth))
    print("     1-NN accuracy %.4f (trivial %.4f, margin %+.1fpp)"
          % (float((pred == truth).mean()), triv,
             (float((pred == truth).mean()) - triv) * 100))

    # ---- D. symmetry -------------------------------------------------------
    print()
    print("  D. DO THE TWO CAPTURES DISAGREE SYMMETRICALLY?")
    from sklearn.ensemble import RandomForestClassifier
    fwd = RandomForestClassifier(n_estimators=120, n_jobs=a.jobs,
                                 random_state=0).fit(A, ya)
    rev = RandomForestClassifier(n_estimators=120, n_jobs=a.jobs,
                                 random_state=0).fit(B, yb)
    for tag, clf, X, y in (("train -> test", fwd, B, yb),
                           ("test  -> train", rev, A, ya)):
        p = clf.predict(X)
        t = float(np.bincount(y, minlength=N).max() / len(y))
        rec = [float(((p == c) & (y == c)).sum() / max(1, (y == c).sum()))
               for c in range(N)]
        print("     %-15s acc %.4f (trivial %.4f, margin %+.1fpp)   "
              "macro-recall %.4f" % (tag, float((p == y).mean()), t,
                                     (float((p == y).mean()) - t) * 100,
                                     float(np.mean(rec))))
    print()
    print("  Paper's AWID figures, as margin over the 0.9221 trivial baseline:")
    print("     DQL +2.2pp   DRL-IDS +3.6pp   IA3C +4.9pp   A3CAD +5.2pp   "
          "A3CAD+HGSO +7.0pp")
    print("  Ours: A3CAD no-FS class-balanced 0.9125 (-1.0pp) but macro-recall")
    print("  0.6201, the best of any model measured on this dataset.")


if __name__ == "__main__":
    main()
