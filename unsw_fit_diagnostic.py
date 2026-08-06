"""
unsw_fit_diagnostic.py -- is UNSW-NB15 an OVERFITTING problem after all?

This report has been saying the opposite: that on the official split the models
underfit, because a strictly stronger optimiser reaches only 0.8244 TRAINING
accuracy (against 0.9981 on NSL-KDD). "It cannot even fit the training set" is
the phrase used in section 6.3.

That reading deserves a challenge, because "cannot fit the training set" has
two very different causes:

  * genuine underfitting -- too little capacity or too little optimisation, in
    which case more of either raises train AND test accuracy;

  * an irreducible label ambiguity -- identical or near-identical feature
    vectors carrying different labels, in which case NO model can fit the
    training set, the ceiling is a property of the data, and adding capacity
    buys memorisation of noise, i.e. overfitting, while test accuracy stalls
    or falls.

Both look like "low train accuracy" from the outside, and this project has
twice published a conclusion that an argument supported and a measurement
did not. So:

  A  LABEL AMBIGUITY. Group exactly-equal feature vectors and ask how often
     they disagree on the label. The best any model can do is predict each
     group's majority class, so this is a hard ceiling on train accuracy,
     computed from the data alone with no model involved.

  B  TRAIN/TEST LEAKAGE AND CONFLICT. How many test rows appear verbatim in
     training, and do they carry the same label? Verbatim-but-relabelled rows
     are unlearnable by construction.

  C  CAPACITY SWEEP. Train the same architecture at 1/4x, 1x and 4x width.
     Underfitting predicts test accuracy RISES with capacity. Overfitting
     predicts the train-test gap widens while test stalls or falls.

  D  REVERSE SPLIT. Train on the official TEST set and evaluate on the
     official TRAIN set. If accuracy is poor in BOTH directions the two halves
     disagree with each other, which is distribution mismatch rather than
     either over- or underfitting.

Run:  python unsw_fit_diagnostic.py [--jobs 6]
"""
import os
import argparse
import numpy as np
import torch
import torch.nn as nn

from a3cad import DMNN

BASE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(BASE, "data", "processed", "unsw_official")
N_CLASSES = 10


def group_ceiling(X, y, decimals=None):
    """Max accuracy achievable by ANY function of the features: predict each
    identical-feature group's majority label. No model involved."""
    Q = X if decimals is None else np.round(X, decimals)
    # Hash rows so grouping is O(n) rather than O(n^2).
    keys = np.ascontiguousarray(Q).view(
        np.dtype((np.void, Q.dtype.itemsize * Q.shape[1]))).ravel()
    _, inv, cnt = np.unique(keys, return_inverse=True, return_counts=True)
    n_groups = len(cnt)
    # For each group, the count of its most common label.
    order = np.lexsort((y, inv))
    gi, yi = inv[order], y[order]
    best = 0
    start = 0
    for i in range(1, len(gi) + 1):
        if i == len(gi) or gi[i] != gi[start]:
            best += np.bincount(yi[start:i], minlength=N_CLASSES).max()
            start = i
    ambiguous = int(cnt[cnt > 1].sum())
    return best / len(y), n_groups, ambiguous


def widthed_dmnn(input_dim, scale):
    """DMNN with every hidden width scaled, to sweep capacity."""
    net = DMNN(input_dim, N_CLASSES)
    if scale == 1.0:
        return net
    import torch.nn.functional as F

    class Scaled(nn.Module):
        def __init__(self, d, h):
            super().__init__()
            self.fc1 = nn.Linear(d, h)
            self.fc2 = nn.Linear(h, h)
            self.drop = nn.Dropout(0.2)
            self.actor = nn.Linear(h, N_CLASSES)
            self.critic = nn.Linear(h, 1)

        def forward(self, x):
            x = self.drop(F.relu(self.fc1(x)))
            x = self.drop(F.relu(self.fc2(x)))
            return F.softmax(self.actor(x), dim=-1), self.critic(x)

    return Scaled(input_dim, max(4, int(100 * scale)))


def fit_eval(net, Xtr, ytr, Xte, yte, epochs=40, lr=1e-3, seed=1):
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    lossf = nn.NLLLoss()
    Xt = torch.tensor(Xtr, dtype=torch.float32)
    yt = torch.tensor(ytr, dtype=torch.long)
    for _ in range(epochs):
        net.train()
        perm = torch.randperm(len(Xt))
        for i in range(0, len(Xt), 256):
            b = perm[i:i + 256]
            p, _ = net(Xt[b])
            loss = lossf(torch.log(p + 1e-9), yt[b])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
    net.eval()

    def pred(A):
        out = []
        T = torch.tensor(A, dtype=torch.float32)
        with torch.no_grad():
            for i in range(0, len(T), 8192):
                p, _ = net(T[i:i + 8192])
                out.append(p.argmax(1).numpy())
        return np.concatenate(out)

    return float((pred(Xtr) == ytr).mean()), float((pred(Xte) == yte).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--epochs", type=int, default=40)
    a = ap.parse_args()

    Xtr = np.load(os.path.join(SRC, "train_X.npy"))
    ytr = np.load(os.path.join(SRC, "train_y.npy"), allow_pickle=True).astype(int)
    Xte = np.load(os.path.join(SRC, "test_X.npy"))
    yte = np.load(os.path.join(SRC, "test_y.npy"), allow_pickle=True).astype(int)
    print("  train %s   test %s" % (Xtr.shape, Xte.shape))
    print()

    # ---- A. label ambiguity -------------------------------------------------
    print("  A. LABEL AMBIGUITY -- the ceiling any model faces on TRAIN")
    for dec, tag in ((None, "exact"), (4, "4 dp"), (2, "2 dp")):
        ceil, ng, amb = group_ceiling(Xtr, ytr, dec)
        print("     %-6s duplicates: %6d distinct rows of %s, %s in "
              "multi-row groups" % (tag, ng, f"{len(ytr):,}", f"{amb:,}"))
        print("            max achievable TRAIN accuracy: %.4f" % ceil)
    print()

    # ---- B. train/test overlap ---------------------------------------------
    print("  B. TRAIN/TEST OVERLAP")
    kt = np.ascontiguousarray(Xtr).view(
        np.dtype((np.void, Xtr.dtype.itemsize * Xtr.shape[1]))).ravel()
    ke = np.ascontiguousarray(Xte).view(
        np.dtype((np.void, Xte.dtype.itemsize * Xte.shape[1]))).ravel()
    common, itr, ite = np.intersect1d(kt, ke, return_indices=True)
    print("     %s of %s test rows appear verbatim in training (%.1f%%)"
          % (f"{len(common):,}", f"{len(yte):,}", 100 * len(common) / len(yte)))
    if len(common):
        same = int((ytr[itr] == yte[ite]).sum())
        print("     of those, %s carry the SAME label, %s are RELABELLED"
              % (f"{same:,}", f"{len(common) - same:,}"))
        print("     -> relabelled duplicates are unlearnable by construction")
    print()

    # ---- C. capacity sweep --------------------------------------------------
    print("  C. CAPACITY SWEEP -- underfitting predicts test RISES with width")
    print("     %-10s %-9s %-9s %-9s" % ("width", "train", "test", "gap"))
    for scale in (0.25, 1.0, 4.0):
        net = widthed_dmnn(Xtr.shape[1], scale)
        tr, te = fit_eval(net, Xtr, ytr, Xte, yte, epochs=a.epochs)
        print("     %-10s %-9.4f %-9.4f %-9.4f"
              % ("%.2fx" % scale, tr, te, tr - te))
    print()

    # ---- D. reverse split ---------------------------------------------------
    print("  D. REVERSE SPLIT -- train on the official TEST, score on TRAIN")
    net = widthed_dmnn(Xte.shape[1], 1.0)
    tr_r, te_r = fit_eval(net, Xte, yte, Xtr, ytr, epochs=a.epochs)
    print("     fit on test half %.4f   scored on train half %.4f   gap %.4f"
          % (tr_r, te_r, tr_r - te_r))
    print()
    print("     If both directions are poor, the two halves disagree with each")
    print("     other and the problem is distribution mismatch, not fitting.")
    print()
    print("  Reference: NSL-KDD reaches 0.9981 TRAIN with the same network.")
    print("  UNSW-official reached 0.8244 -- section 6.3 called that")
    print("  underfitting. A and B test whether it is instead a data ceiling.")


if __name__ == "__main__":
    main()
