"""
collapse_diagnostic.py -- why do models collapse to the majority class?

Several runs in this project predict one class for every test row: A3CAD+HGSO,
DQL and IA3C all do it on AWID, and A3CAD does it on two of five UNSW seeds.
The explanation offered so far has been "class imbalance plus a class-blind
+1/0 reward", which is an argument, not a measurement. Two of this project's
claims reached that way have already been overturned (Decisions 50 and 76), so
this script measures it instead.

The first thing the data says is that ONE mechanism cannot cover both cases:

    dataset        train majority   collapses?
    AWID                 0.9096     yes, every model
    UNSW-official        0.3194     yes, 2 of 5 A3CAD seeds -- and 0.32 is
                                    not an imbalance problem at all
    NSL-KDD              0.5346     no

So imbalance is a candidate for AWID and is ruled out for UNSW by the class
distribution alone.

What this script tests, for the AWID-style case:

  ARM 1  Dose-response. Hold NSL-KDD's features, model and protocol fixed and
         vary ONLY the training majority fraction, by thinning attack rows.
         If imbalance drives collapse there is a threshold, and finding it
         converts "AWID is 91% Normal" into a quantity.

  ARM 2  Is collapse RL-specific? At every imbalance level, train the SAME
         network three ways: A3CAD's actor-critic loss, plain supervised
         cross-entropy, and class-weighted cross-entropy. If plain CE collapses
         where weighted CE does not, the cause is the class-blind objective
         rather than reinforcement learning -- which matters, because the +1/0
         reward is the paper's, and every model in the comparison inherits it.

  ARM 3  Is the collapsed policy actually reward-optimal? Under a +1/0 reward,
         always predicting the majority class earns exactly its frequency. This
         reports what the collapsed policy earns against what the trained one
         earns, so "the model got stuck in a bad optimum" can be checked rather
         than assumed.

Evaluation is always on the REAL, untouched KDDTest+ so numbers stay
comparable to the rest of the project; only the training mixture changes.

Run:  python collapse_diagnostic.py [--fracs 0.53,0.70,0.80,0.90,0.95]
                                    [--epochs 10] [--workers 12] [--seed 1]
"""
import os
import argparse
import numpy as np
import torch
import torch.nn as nn

from a3cad import A3CAD, DMNN
from ids_env import IDSEnvironment, a3cad_reward

BASE = os.path.dirname(os.path.abspath(__file__))
NSL = os.path.join(BASE, "data", "processed", "nslkdd")
CLASS_NAMES = ["Normal", "DoS", "Probe", "R2L", "U2R"]
N_CLASSES = 5


def macro_recall(y, yp):
    return float(np.mean([((yp == c) & (y == c)).sum() / max(1, (y == c).sum())
                          for c in range(N_CLASSES)]))


def thin_to_majority(X, y, target, rng):
    """Keep every majority row; thin the others until the majority class is
    `target` of the total. Returns None if the target is below the native
    fraction, since thinning cannot lower it."""
    maj = int(np.bincount(y, minlength=N_CLASSES).argmax())
    idx_maj = np.where(y == maj)[0]
    idx_min = np.where(y != maj)[0]
    native = len(idx_maj) / len(y)
    if target <= native + 1e-9:
        return None, native
    # n_maj / (n_maj + k) = target  ->  k = n_maj (1 - target) / target
    keep = int(round(len(idx_maj) * (1 - target) / target))
    keep = min(keep, len(idx_min))
    # Thin proportionally so the minority classes keep their relative sizes:
    # this varies imbalance-vs-majority WITHOUT also reshuffling which minority
    # class is rarest, so the two effects stay separated.
    sel = []
    for c in range(N_CLASSES):
        if c == maj:
            continue
        ci = idx_min[y[idx_min] == c]
        n = max(1, int(round(len(ci) * keep / len(idx_min)))) if len(ci) else 0
        if n:
            sel.append(rng.choice(ci, min(n, len(ci)), replace=False))
    idx = np.concatenate([idx_maj] + sel)
    rng.shuffle(idx)
    return idx, len(idx_maj) / len(idx)


def train_ce(Xtr, ytr, Xte, epochs, weighted, seed):
    """Same DMNN, supervised. `weighted` is the ONLY difference between the
    two supervised arms."""
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    net = DMNN(Xtr.shape[1], N_CLASSES)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    if weighted:
        cnt = np.bincount(ytr, minlength=N_CLASSES).astype(np.float64)
        w = torch.tensor((cnt.sum() / np.maximum(cnt, 1)) ** 0.5,
                         dtype=torch.float32)
        lossf = nn.NLLLoss(weight=w / w.mean())
    else:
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
    with torch.no_grad():
        out = []
        T = torch.tensor(Xte, dtype=torch.float32)
        for i in range(0, len(T), 4096):
            p, _ = net(T[i:i + 4096])
            out.append(p.argmax(1).numpy())
    return np.concatenate(out)


def line(tag, y, yp, frac):
    n_cls = len(np.unique(yp))
    print("    %-26s acc %.4f  macro-R %.4f  predicts %d/5  %s"
          % (tag, float((yp == y).mean()), macro_recall(y, yp), n_cls,
             "COLLAPSED" if n_cls == 1 else ("degenerate" if n_cls == 2 else "")))
    return n_cls


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fracs", default="0.53,0.70,0.80,0.90,0.95")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()

    Xtr = np.load(os.path.join(NSL, "train_X.npy"))
    ytr = np.load(os.path.join(NSL, "train_y.npy"),
                  allow_pickle=True).astype(int)
    Xte = np.load(os.path.join(NSL, "test_X.npy"))
    yte = np.load(os.path.join(NSL, "test_y_fixed.npy"),
                  allow_pickle=True).astype(int)

    native = np.bincount(ytr, minlength=N_CLASSES).max() / len(ytr)
    print("  NSL-KDD train %s, native majority %.4f" % (Xtr.shape, native))
    print("  Evaluation is always the real KDDTest+ (%d rows); only the"
          % len(yte))
    print("  TRAINING mixture changes.")
    print()
    print("  Reference: AWID trains at 0.9096 majority and every model")
    print("  collapses there; UNSW-official trains at 0.3194 and A3CAD still")
    print("  collapses on 2 of 5 seeds, so imbalance cannot be the whole story.")
    print()

    rows = []
    for frac in [float(x) for x in a.fracs.split(",")]:
        rng = np.random.default_rng(a.seed)
        idx, got = thin_to_majority(Xtr, ytr, frac, rng)
        if idx is None:
            Xs, ys, got = Xtr, ytr, native
        else:
            Xs, ys = Xtr[idx], ytr[idx]
        cnt = np.bincount(ys, minlength=N_CLASSES)
        print("  --- target majority %.2f -> actual %.4f, %s rows  (%s) ---"
              % (frac, got, f"{len(ys):,}",
                 " ".join("%s:%d" % (c[:4], n)
                          for c, n in zip(CLASS_NAMES, cnt))))

        env = IDSEnvironment(Xs, ys, reward_fn=a3cad_reward,
                             n_classes=N_CLASSES, shuffle=True, seed=42)
        m = A3CAD(input_dim=Xs.shape[1], n_classes=N_CLASSES,
                  n_epochs=a.epochs, n_workers=a.workers, seed=a.seed)
        m.fit(env)
        yp_rl = m.score(Xte, yte)["y_pred"]
        n_rl = line("A3CAD (actor-critic)", yte, yp_rl, got)

        yp_ce = train_ce(Xs, ys, Xte, a.epochs * 6, False, a.seed)
        n_ce = line("DMNN + plain CE", yte, yp_ce, got)
        yp_wce = train_ce(Xs, ys, Xte, a.epochs * 6, True, a.seed)
        n_wce = line("DMNN + class-weighted CE", yte, yp_wce, got)

        # ARM 3: what a collapsed policy earns under the paper's +1/0 reward,
        # measured on the TRAINING mixture the agent actually optimises.
        maj = int(cnt.argmax())
        r_collapse = float((ys == maj).mean())
        r_actual = float((m.score(Xs, ys)["y_pred"] == ys).mean())
        print("    reward under +1/0:  always-'%s' %.4f   trained policy %.4f  %s"
              % (CLASS_NAMES[maj], r_collapse, r_actual,
                 "<- collapse is reward-OPTIMAL" if r_collapse >= r_actual
                 else ""))
        print()
        rows.append((got, n_rl, n_ce, n_wce, r_collapse, r_actual))

    print("  " + "=" * 70)
    print("  %-10s %-8s %-8s %-8s %-10s" % ("majority", "A3CAD", "plainCE",
                                            "wtdCE", "collapse=optimal?"))
    for got, n_rl, n_ce, n_wce, rc, ra in rows:
        print("  %-10.4f %-8s %-8s %-8s %-10s"
              % (got, "%d/5" % n_rl, "%d/5" % n_ce, "%d/5" % n_wce,
                 "yes" if rc >= ra else "no"))
    print()
    print("  Read the columns against each other. If plain CE collapses at the")
    print("  same point A3CAD does, collapse is a property of the class-blind")
    print("  objective and not of reinforcement learning -- and the +1/0 reward")
    print("  is the paper's, inherited by all four models.")


if __name__ == "__main__":
    main()
