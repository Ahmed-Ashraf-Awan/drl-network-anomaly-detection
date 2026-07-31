"""
collapse_unsw_probe.py -- why does A3CAD collapse on 2 of 5 UNSW seeds?

UNSW-official's training set is only 31.94% majority class, so the imbalance
explanation that covers AWID (90.96% majority) cannot apply here. Yet five
seeds of the identical configuration gave 0.6942, 0.7189, 0.4828, 0.7221,
0.4475 -- bimodal, not noisy. Something makes two runs in five fall into a
degenerate solution on data that is not especially imbalanced.

This costs nothing to answer: all five checkpoints are in
data/processed/_runs/, so the collapsed and healthy policies can be compared
directly instead of retraining. For each it reports

  * policy entropy on test inputs -- a saturated policy has entropy near 0,
    which is the signature of the entropy bonus (beta=0.01) losing to the
    reward term early and never recovering;
  * mean maximum softmax probability -- how confident the policy is;
  * how many distinct classes it predicts, and its class histogram;
  * critic spread -- if V(s) is constant across inputs the advantage carries
    no state-dependent signal, so the actor cannot learn to separate states.

The distinction being tested: entropy collapse (an OPTIMISATION failure, where
the policy saturates before it has learned anything) versus a flat critic (a
CREDIT-ASSIGNMENT failure, where the advantage signal is uninformative). They
imply different fixes, and guessing between them is what this project has
repeatedly got wrong.

Run:  python collapse_unsw_probe.py
"""
import os
import glob
import numpy as np
import torch

from a3cad import A3CAD

BASE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(BASE, "data", "processed", "unsw_official")
HGSO = os.path.join(BASE, "data", "processed", "unsw_official_hgso")
RUNS = os.path.join(BASE, "data", "processed", "_runs", "unsw_official_a3cad")
N_CLASSES = 10


def probe(path, X, y):
    m = A3CAD.load(path)
    m.model.eval()
    ent, maxp, vals, preds = [], [], [], []
    with torch.no_grad():
        T = torch.tensor(X, dtype=torch.float32)
        for i in range(0, len(T), 8192):
            p, v = m.model(T[i:i + 8192])
            ent.append((-(p * torch.log(p + 1e-12)).sum(1)).numpy())
            maxp.append(p.max(1).values.numpy())
            vals.append(v.squeeze(1).numpy())
            preds.append(p.argmax(1).numpy())
    ent = np.concatenate(ent)
    maxp = np.concatenate(maxp)
    vals = np.concatenate(vals)
    yp = np.concatenate(preds)
    rec = [((yp == c) & (y == c)).sum() / max(1, (y == c).sum())
           for c in range(N_CLASSES)]
    return dict(acc=float((yp == y).mean()), macro=float(np.mean(rec)),
                ent=float(ent.mean()), ent_max=float(np.log(N_CLASSES)),
                maxp=float(maxp.mean()), v_mean=float(vals.mean()),
                v_sd=float(vals.std()), n_cls=int(len(np.unique(yp))),
                hist=np.bincount(yp, minlength=N_CLASSES))


def main():
    X = np.load(os.path.join(HGSO if os.path.exists(HGSO) else SRC, "test_X.npy"))
    y = np.load(os.path.join(SRC, "test_y.npy"), allow_pickle=True).astype(int)

    runs = sorted(d for d in glob.glob(os.path.join(RUNS, "*"))
                  if "_a3cad_seed" in os.path.basename(d))
    print("  A3CAD on UNSW-official, HGSO features, %d seeds" % len(runs))
    print("  train majority 0.3194 -- NOT an imbalance problem")
    print("  maximum possible entropy for %d classes: %.4f"
          % (N_CLASSES, float(np.log(N_CLASSES))))
    print()
    print("  %-8s %-7s %-8s %-8s %-8s %-16s %s"
          % ("seed", "acc", "macro-R", "entropy", "max p", "critic V", "classes"))

    out = []
    for d in runs:
        ck = os.path.join(d, "a3cad_model.pt")
        if not os.path.exists(ck):
            continue
        seed = os.path.basename(d).split("seed")[-1]
        try:
            r = probe(ck, X, y)
        except Exception as e:
            print("  seed %-4s FAILED: %s: %s" % (seed, type(e).__name__, e))
            continue
        out.append((seed, r))
        print("  %-8s %-7.4f %-8.4f %-8.4f %-8.4f %6.3f +/- %-6.3f %d/10"
              % (seed, r["acc"], r["macro"], r["ent"], r["maxp"],
                 r["v_mean"], r["v_sd"], r["n_cls"]))

    if not out:
        print("  no checkpoints found")
        return

    good = [r for _, r in out if r["acc"] > 0.60]
    bad = [r for _, r in out if r["acc"] <= 0.60]
    print()
    if good and bad:
        print("  %d healthy (acc > 0.60) vs %d collapsed:" % (len(good), len(bad)))
        for name, key in (("policy entropy", "ent"), ("mean max prob", "maxp"),
                          ("critic sd", "v_sd"), ("classes predicted", "n_cls")):
            g = np.mean([r[key] for r in good])
            b = np.mean([r[key] for r in bad])
            print("    %-20s healthy %8.4f   collapsed %8.4f" % (name, g, b))
        print()
        ge, be = np.mean([r["ent"] for r in good]), np.mean([r["ent"] for r in bad])
        gv, bv = np.mean([r["v_sd"] for r in good]), np.mean([r["v_sd"] for r in bad])
        if be < ge * 0.5:
            print("  -> ENTROPY COLLAPSE: the collapsed policies are far more")
            print("     saturated. beta=0.01 loses to the reward term early and")
            print("     greedy action selection then never revisits the other")
            print("     classes. An optimisation failure, not a data one.")
        elif bv < gv * 0.5:
            print("  -> FLAT CRITIC: V(s) barely varies with the input in the")
            print("     collapsed runs, so the advantage carries no")
            print("     state-dependent signal and the actor cannot learn to")
            print("     separate states. A credit-assignment failure.")
        else:
            print("  -> Neither signature dominates: the collapsed policies are")
            print("     not obviously more saturated NOR flatter in the critic.")
            print("     Whatever separates the two modes is not visible in the")
            print("     final checkpoint and needs per-epoch instrumentation.")
    else:
        print("  all runs on the same side of the 0.60 threshold; nothing to"
              " contrast")


if __name__ == "__main__":
    main()
