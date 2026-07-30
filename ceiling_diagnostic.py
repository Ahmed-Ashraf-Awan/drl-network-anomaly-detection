"""
ceiling_diagnostic.py -- is the reinforcement-learning machinery the bottleneck,
or is the data?

The problem this answers. Every model in this project lands in a narrow
0.74-0.79 band on NSL-KDD -- DQL, DRL-IDS, IA3C, A3CAD, and also RandomForest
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

The discriminator. Train the IDENTICAL network (DMNN -- same maxout layers, same
dropout, same widths) on the IDENTICAL data, but with ordinary supervised
cross-entropy instead of the actor-critic loss. Cross-entropy with full-batch
gradients is a strictly stronger optimiser for supervised classification than a
policy gradient built from +1/0 rewards, so this is an upper bound on what the
architecture can extract.

  DMNN+CE lands near 0.79  ->  H_data. The RL machinery is not the bottleneck.
  DMNN+CE lands near 0.84  ->  H_rl.  Our RL training is the bottleneck.

Also fits LightGBM as a second, architecture-independent upper bound, and
reports train accuracy so under- vs over-fitting is visible.

Runs on all three datasets. The NSL-KDD answer (2026-07-30, Decision 72) was
that the gap decomposes ~35% optimiser / ~65% not-optimiser; repeating it on
UNSW-official and AWID tests whether that split is a property of NSL-KDD or of
the reproduction as a whole, which is the supervisor's cross-dataset question.

On UNSW and AWID the four weighted metrics cannot distinguish a working
detector from a collapsed one (Decision 46), so macro-recall and the number of
classes actually predicted are reported alongside them and are the figures to
read.

Run:  python ceiling_diagnostic.py [--dataset nslkdd|unsw_official|awid]
                                   [--epochs 60]
"""
import os
import argparse
import numpy as np
import torch
import torch.nn as nn

from a3cad import DMNN

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, "data", "processed")
CLASS_NAMES = {
    "nslkdd": ["Normal", "DoS", "Probe", "R2L", "U2R"],
    "awid":   ["Normal", "Impersonation", "Injection", "Flooding"],
}

# Best RL result we have on each dataset, and the paper's figure for the same
# model, so the decomposition below is computed against the right anchors.
# Sources: results.csv (multi-seed where n_seeds > 1).
ANCHORS = {
    "nslkdd":        dict(rl=0.7783, paper=0.8413,
                          note="A3CAD+HGSO 3-seed mean vs Dong Table 2"),
    "unsw_official": dict(rl=0.7127, paper=0.9034,
                          note="A3CAD no-FS (HGSO variant is bimodal, 0.6131) "
                               "vs Dong no-FS"),
    "awid":          dict(rl=0.9125, paper=0.9743, rl_macro=0.6201,
                          note="A3CAD no-FS class-balanced, the only working "
                               "AWID config, vs Dong no-FS. The trivial "
                               "all-Normal baseline here is 0.9221 - HIGHER "
                               "than the working detector, so the accuracy "
                               "decomposition below is not valid on this "
                               "dataset; read the macro-recall block"),
}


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


def report(name, y, yp, n_classes, y_tr=None, yp_tr=None):
    acc = float((yp == y).mean())
    f1 = weighted_f1(y, yp)
    rec = [float(((yp == c) & (y == c)).sum() / max(1, (y == c).sum()))
           for c in range(n_classes)]
    tr = f"  train {float((yp_tr == y_tr).mean()):.4f}" if y_tr is not None else ""
    print(f"  {name:<34} test {acc:.4f}  F1 {f1:.4f}{tr}")
    print(f"  {'':<34} recall " + "/".join(f"{v:.3f}" for v in rec))
    # Decision 46: on UNSW and AWID the weighted metrics above cannot tell a
    # working detector from a collapsed one. These two can.
    print(f"  {'':<34} macro-recall {np.mean(rec):.4f}   "
          f"predicts {len(np.unique(yp))}/{n_classes} classes")
    return acc, f1, float(np.mean(rec))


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
    ap.add_argument("--dataset", default="nslkdd",
                    choices=["nslkdd", "unsw_official", "unsw", "awid"])
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args()

    src = os.path.join(DATA, args.dataset)
    Xtr = np.load(os.path.join(src, "train_X.npy"))
    ytr = np.load(os.path.join(src, "train_y.npy"), allow_pickle=True).astype(int)
    Xte = np.load(os.path.join(src, "test_X.npy"))
    # Decision 43 relabelling exists only for NSL-KDD; elsewhere test_y is the
    # only convention there is.
    yfix = os.path.join(src, "test_y_fixed.npy")
    ypath = yfix if os.path.exists(yfix) else os.path.join(src, "test_y.npy")
    yte = np.load(ypath, allow_pickle=True).astype(int)
    n_classes = int(max(ytr.max(), yte.max())) + 1
    names = CLASS_NAMES.get(args.dataset)
    if names is None:
        try:
            import pickle
            with open(os.path.join(src, "meta.pkl"), "rb") as fh:
                names = pickle.load(fh)["class_names"]
        except Exception:
            names = [f"c{i}" for i in range(n_classes)]

    print(f"  {args.dataset}: train {Xtr.shape}, test {Xte.shape}, "
          f"{n_classes} classes   labels <- {os.path.basename(ypath)}")
    print(f"  classes: {', '.join(names[:n_classes])}")
    trivial = float(np.bincount(yte, minlength=n_classes).max() / len(yte))
    print(f"  trivial (always-majority) baseline: {trivial:.4f}")
    print(f"  Question: does the SAME network trained with cross-entropy")
    print(f"  instead of the actor-critic loss escape our RL results?")
    print()

    print("  --- DMNN (A3CAD's exact architecture), supervised cross-entropy ---")
    yp, yp_tr = train_dmnn_ce(Xtr, ytr, Xte, n_classes, args.epochs, 1e-3,
                              weighted=False)
    macro = {}
    a1, _, macro["DMNN + cross-entropy"] = report(
        "DMNN + cross-entropy", yte, yp, n_classes, ytr, yp_tr)
    yp, yp_tr = train_dmnn_ce(Xtr, ytr, Xte, n_classes, args.epochs, 1e-3,
                              weighted=True)
    a2, _, macro["DMNN + class-weighted CE"] = report(
        "DMNN + class-weighted CE", yte, yp, n_classes, ytr, yp_tr)

    print()
    print("  --- LightGBM (architecture-independent upper bound) ---")
    try:
        import lightgbm as lgb
        clf = lgb.LGBMClassifier(n_estimators=400, num_leaves=63,
                                 learning_rate=0.05, n_jobs=args.jobs,
                                 verbose=-1, random_state=0)
        clf.fit(Xtr, ytr)
        a3, _, macro["LightGBM"] = report(
            "LightGBM", yte, clf.predict(Xte), n_classes,
            ytr, clf.predict(Xtr))
    except Exception as e:
        a3 = None
        print(f"    skipped: {type(e).__name__}: {e}")

    anchor = ANCHORS[args.dataset]
    RL, PAPER = anchor["rl"], anchor["paper"]
    best = max(x for x in (a1, a2, a3) if x is not None)

    print()
    print("  " + "=" * 66)
    print(f"  Anchors: {anchor['note']}")
    print()
    print("  Gap decomposition. Read this as proportions, NOT as a verdict for")
    print("  one hypothesis - an earlier version of this script compared the")
    print("  best result against a hardcoded 0.80 and returned a binary that")
    print("  overstated the conclusion roughly threefold.")
    print(f"    our best RL result             {RL:.4f}")
    print(f"    same DMNN, supervised CE       {best:.4f}   "
          f"({(best - RL) * 100:+.1f}pp from the optimiser alone)")
    print(f"    paper                          {PAPER:.4f}   "
          f"({(PAPER - best) * 100:+.1f}pp unexplained by optimisation)")
    print()
    if PAPER > RL:
        share = max(0.0, min(100.0, (best - RL) / (PAPER - RL) * 100))
        print(f"    optimiser accounts for ~{share:.0f}% of the gap; "
              f"~{100 - share:.0f}% survives a strictly")
        print("    stronger optimiser on identical architecture and data.")
    # Decision 46: on AWID the weighted metrics rank a collapsed model above a
    # working one, so an accuracy-anchored decomposition is meaningless there.
    # Redo it on macro-recall, which is the figure that separates them.
    if "rl_macro" in anchor:
        print("  ---- and again on macro-recall, the metric that works here ----")
        print(f"    our best RL result             {anchor['rl_macro']:.4f}")
        for nm, mr in sorted(macro.items(), key=lambda kv: -kv[1]):
            flag = "  <- best supervised" if mr == max(macro.values()) else ""
            print(f"    {nm:<30} {mr:.4f}{flag}")
        if anchor["rl_macro"] >= max(macro.values()):
            print()
            print("    Our RL model is the BEST detector measured on this")
            print("    dataset. There is no optimiser headroom to recover: a")
            print("    strictly stronger optimiser on the same architecture,")
            print("    and gradient boosting on the same features, both detect")
            print("    FEWER attacks. The accuracy split above is an artifact")
            print("    of ranking on a metric a degenerate model wins.")
    print()
    print("  NSL-KDD reference (Decision 72): 35% optimiser / 65% not.")
    print("  A similar split here means the cause is shared across datasets;")
    print("  a different one means the NSL-KDD finding does not generalise.")


if __name__ == "__main__":
    main()
