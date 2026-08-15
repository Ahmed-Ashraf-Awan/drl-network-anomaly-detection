"""
test_time_adapt.py -- unsupervised test-time adaptation, the one family of
methods this project's own diagnosis calls for and has never tried.

The case for it. Every dataset here fails by distribution shift of some kind:
NSL-KDD fits its training distribution to 0.9981 and loses ~20pp on test;
`guess_passwd` goes from 1.000 recall in-distribution to 0.038, with `flag_SF`
inverting 0.038 -> 0.975 between the two halves; AWID's Impersonation goes
1.000 -> 0.066. A hundred decisions have characterised that shift and every
remedy tried so far has been on the TRAINING side -- resampling, rewards,
feature selection, optimiser settings. None of them can help, because the
model is not failing to learn its training distribution; it is failing to
transfer.

Test-time adaptation is the literature's direct answer: adjust the model, or
the inputs, to the *test* distribution using the unlabelled test features only.
No labels, so no leakage of the thing being predicted.

Three methods, in increasing order of how much they assume:

  none      the model as trained, for reference

  affine    Re-standardise each test feature to the training feature's mean and
            standard deviation. Purely marginal, assumes only that each
            feature's *shape* is preserved while its location and scale drift.
            This is what `flag_SF` moving 0.038 -> 0.975 looks like.

  coral     CORAL (Sun & Saenko 2016): whiten the test covariance and recolour
            it with the training covariance, so second-order structure matches
            and not just the marginals. Strictly more than affine, and can
            overreach when the shift is genuinely in p(y|x) rather than p(x).

What this can and cannot do, stated before the numbers. If the shift is
covariate -- p(x) moves, p(y|x) fixed -- alignment should recover real
accuracy. If a class has genuinely moved on top of another (AWID Injection's
centroid moves 45 standard deviations, Decision 84), no input transform
recovers it, and alignment may even hurt by dragging separable classes on top
of each other. The two datasets differ in which of those they are, so the
methods are expected to behave differently, and that difference is the result.

Adaptation statistics come from the test features only, which a deployed
detector genuinely has. This is not the oracle that Decision 101's prior
correction needed.

Run:  python test_time_adapt.py [--dataset nslkdd]
"""
import os
import glob
import argparse
import pickle

import numpy as np
import torch

BASE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(BASE, "data", "processed", "_runs")


def metrics(y, yp, k):
    acc = float((yp == y).mean())
    rec = [float(((yp == c) & (y == c)).sum() / max(1, (y == c).sum()))
           for c in range(k)]
    return acc, float(np.mean(rec)), rec


def affine_align(Xtr, Xte):
    """Match each test feature's mean and sd to the training feature's."""
    mu_s, sd_s = Xtr.mean(0), Xtr.std(0)
    mu_t, sd_t = Xte.mean(0), Xte.std(0)
    sd_t = np.where(sd_t < 1e-8, 1.0, sd_t)
    return ((Xte - mu_t) / sd_t) * np.where(sd_s < 1e-8, 0.0, sd_s) + mu_s


def coral_align(Xtr, Xte, eps=1e-5):
    """CORAL: whiten the target covariance, recolour with the source's."""
    Xs = Xtr - Xtr.mean(0)
    Xt = Xte - Xte.mean(0)
    d = Xs.shape[1]
    Cs = np.cov(Xs, rowvar=False) + eps * np.eye(d)
    Ct = np.cov(Xt, rowvar=False) + eps * np.eye(d)

    def sqrtm(C, inv=False):
        w, V = np.linalg.eigh(C)
        w = np.clip(w, eps, None)
        w = 1.0 / np.sqrt(w) if inv else np.sqrt(w)
        return (V * w) @ V.T

    return (Xt @ sqrtm(Ct, inv=True) @ sqrtm(Cs)) + Xtr.mean(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="nslkdd")
    ap.add_argument("--model", default="a3cad")
    a = ap.parse_args()

    src = os.path.join(BASE, "data", "processed", a.dataset)
    yfix = os.path.join(src, "test_y_fixed.npy")
    y = np.load(yfix if os.path.exists(yfix) else os.path.join(src, "test_y.npy"),
                allow_pickle=True).astype(int)
    k = int(y.max()) + 1
    triv = float(np.bincount(y, minlength=k).max() / len(y))

    cks = sorted(glob.glob(os.path.join(RUNS, f"{a.dataset}_{a.model}",
                                        "*", "*.pt")))
    if not cks:
        raise SystemExit("  no checkpoint found")
    from a3cad import A3CAD
    m = A3CAD.load(cks[-1])
    m.model.eval()
    want = m.model.fc1.in_features

    # Match the feature space the CHECKPOINT expects (HGSO or full).
    for d in (src, src + "_hgso"):
        f = os.path.join(d, "test_X.npy")
        if os.path.exists(f) and np.load(f, mmap_mode="r").shape[1] == want:
            Xte = np.load(f).astype(np.float64)
            Xtr = np.load(os.path.join(d, "train_X.npy")).astype(np.float64)
            feat_dir = os.path.basename(d)
            break
    else:
        raise SystemExit(f"  no test_X with {want} features")

    print(f"  {a.dataset}: {want} features from {feat_dir}, "
          f"{len(y)} test rows, trivial {triv:.4f}")
    shift = np.abs(Xte.mean(0) - Xtr.mean(0)) / (Xtr.std(0) + 1e-9)
    print(f"  marginal shift: mean {shift.mean():.3f} sd, max {shift.max():.3f} sd, "
          f"{int((shift > 1).sum())} of {want} features moved > 1 sd")
    print()

    def run(X):
        with torch.no_grad():
            out = []
            T = torch.tensor(np.asarray(X, dtype=np.float32))
            for i in range(0, len(T), 8192):
                p, _ = m.model(T[i:i + 8192])
                out.append(p.argmax(1).numpy())
        return np.concatenate(out)

    print(f"  {'adaptation':<28}{'acc':>9}{'macro-R':>10}   per-class recall")
    base = None
    for name, X in (("none (as trained)", Xte),
                    ("affine (mean/sd match)", affine_align(Xtr, Xte)),
                    ("CORAL (covariance match)", coral_align(Xtr, Xte))):
        acc, mac, rec = metrics(y, run(X), k)
        if base is None:
            base = (acc, mac)
            d = ""
        else:
            d = f"   {(acc-base[0])*100:+.2f}pp acc, {(mac-base[1])*100:+.2f}pp macro"
        print(f"  {name:<28}{acc:>9.4f}{mac:>10.4f}   "
              + " ".join(f"{v:.2f}" for v in rec) + d)

    print()
    print("  Adaptation uses the unlabelled TEST FEATURES only -- no labels, so")
    print("  this is deployable, unlike the oracle prior of Decision 101.")


if __name__ == "__main__":
    main()
