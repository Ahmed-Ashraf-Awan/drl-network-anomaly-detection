"""
ceiling_diagnostic.py — is the reinforcement-learning machinery the bottleneck,
or is the data?

The problem this answers. Every model in this project lands in a narrow
0.74-0.79 band on NSL-KDD — DQL, DRL-IDS, IA3C, A3CAD, and also RandomForest
(0.7476) and 1-NN (0.7524). The paper spans 0.7715-0.8413. The single paper
value inside our band is DQL, which we reproduce to +0.08pp. Individual
implementation defects (dropout desynchronisation in A3CAD, mean-pooling in
IA3C) cannot explain a pattern that holds across four independent
implementations AND two classical baselines.

Two hypotheses remain, and they demand opposite responses:

  H_rl   Our RL training is systematically weak. Policy-gradient methods are
         poor optimisers for what is really a supervised classification task,
         so every RL model lands near the classical baselines while a properly
         trained network would reach the paper's numbers.
         -> fix the training, the gap closes.

  H_data The 122-feature representation under the official train/test protocol
         supports roughly 0.79, and nothing trained on it does better.
         -> no implementation fix reaches 0.84, and the paper's non-DQL numbers
            require something outside the stated setup.

The discriminator. Train the IDENTICAL network (DMNN — same maxout layers, same
dropout, same widths) on the IDENTICAL data, but with ordinary supervised
cross-entropy instead of the actor-critic loss. Cross-entropy with full-batch
gradients is a strictly stronger optimiser for supervised classification than a
policy gradient built from +1/0 rewards, so this is an upper bound on what the
architecture can extract.

  DMNN+CE lands near 0.79  ->  H_data. The RL machinery is not the bottleneck.
  DMNN+CE lands near 0.84  ->  H_rl.  Our RL training is the bottleneck.

Also fits LightGBM as a second, architecture-independent upper bound, and
reports train accuracy so under- vs over-fitting is visible.

Run:  python ceiling_diagnostic.py [--dataset nslkdd] [--epochs 60]
"""
import os
import argparse
import numpy as np
import torch
import torch.nn as nn

from a3cad import DMNN

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, "data", "processed")
CLASS_NAMES = ["Normal", "DoS", "Probe", "R2L", "U2R"]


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


def report(name, y, yp, y_tr=None, yp_tr=None):
    acc = float((yp == y).mean())
    f1 = weighted_f1(y, yp)
    rec = [float(((yp == c) & (y == c)).sum() / max(1, (y == c).sum()))
           for c in range(len(CLASS_NAMES))]
    tr = f"  train {float((yp_tr == y_tr).mean()):.4f}" if y_tr is not None else ""
    print(f"  {name:<34} test {acc:.4f}  F1 {f1:.4f}{tr}")
    print(f"  {'':<34} recall " + "/".join(f"{v:.3f}" for v in rec))
    return acc, f1


def train_dmnn_ce(Xtr, ytr, Xte, n_classes, epochs, lr, weighted, seed=1):
    """Same DMNN as A3CAD, trained with cross-entropy."""
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    net = DMNN(Xtr.shape[1], n_classes)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    if weighted:
        counts = np.bincount(ytr, minlength=n_classes).astype(np.float64)
        w = torch.tensor((counts.sum() / np.maximum(counts, 1)) ** 0.5,
                         dtype=torch.float32)
        w = w / w.mean()
        lossf = nn.NLLLoss(weight=w)
    else:
        lossf = nn.NLLLoss()

    Xt = torch.tensor(Xtr, dtype=torch.float32)
    yt = torch.tensor(ytr, dtype=torch.long)
    n = len(Xt)
    bs = 256
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(n)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            policy, _ = net(Xt[idx])          # DMNN returns softmax probs
            loss = lossf(torch.log(policy + 1e-9), yt[idx])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()

    net.eval()
    with torch.no_grad():
        def pred(A):
            out = []
            T = torch.tensor(A, dtype=torch.float32)
            for i in range(0, len(T), 4096):
                p, _ = net(T[i:i + 4096])
                out.append(p.argmax(1).numpy())
            return np.concatenate(out)
        return pred(Xte), pred(Xtr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="nslkdd")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args()

    src = os.path.join(DATA, args.dataset)
    Xtr = np.load(os.path.join(src, "train_X.npy"))
    ytr = np.load(os.path.join(src, "train_y.npy"), allow_pickle=True).astype(int)
    Xte = np.load(os.path.join(src, "test_X.npy"))
    yte = np.load(os.path.join(src, "test_y_fixed.npy"), allow_pickle=True).astype(int)
    n_classes = int(max(ytr.max(), yte.max())) + 1

    print(f"  {args.dataset}: train {Xtr.shape}, test {Xte.shape}, "
          f"{n_classes} classes")
    print(f"  Question: does the SAME network trained with cross-entropy")
    print(f"  instead of the actor-critic loss escape the 0.74-0.79 band?")
    print()

    print("  --- DMNN (A3CAD's exact architecture), supervised cross-entropy ---")
    yp, yp_tr = train_dmnn_ce(Xtr, ytr, Xte, n_classes, args.epochs, 1e-3,
                              weighted=False)
    a1, _ = report("DMNN + cross-entropy", yte, yp, ytr, yp_tr)
    yp, yp_tr = train_dmnn_ce(Xtr, ytr, Xte, n_classes, args.epochs, 1e-3,
                              weighted=True)
    a2, _ = report("DMNN + class-weighted CE", yte, yp, ytr, yp_tr)

    print()
    print("  --- LightGBM (architecture-independent upper bound) ---")
    try:
        import lightgbm as lgb
        clf = lgb.LGBMClassifier(n_estimators=400, num_leaves=63,
                                 learning_rate=0.05, n_jobs=args.jobs,
                                 verbose=-1, random_state=0)
        clf.fit(Xtr, ytr)
        a3, _ = report("LightGBM", yte, clf.predict(Xte), ytr, clf.predict(Xtr))
    except Exception as e:
        a3 = None
        print(f"    skipped: {type(e).__name__}: {e}")

    print()
    print("  " + "=" * 66)
    print("  Reference points on this exact data:")
    print("    A3CAD (RL, 3 seeds)   0.7783      1-NN            0.7524")
    print("    A3CAD + SMOTE         0.7905      RandomForest    0.7476")
    print("    DQL (RL)              0.7723      paper A3CAD     0.8413")
    print()
    best = max(x for x in (a1, a2, a3) if x is not None)
    print(f"  Best non-RL / supervised result here: {best:.4f}")
    if best < 0.80:
        print("  -> H_data. A strictly stronger optimiser on the identical")
        print("     architecture and data does NOT escape the band. The RL")
        print("     machinery is not what caps performance; the representation")
        print("     under this protocol is. No implementation fix reaches 0.84.")
    else:
        print("  -> H_rl. Supervised training DOES escape the band, so our RL")
        print("     training is the bottleneck and should be fixed.")


if __name__ == "__main__":
    main()
