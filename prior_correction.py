"""
prior_correction.py -- can UNSW's train/test prior shift be corrected post hoc?

The case for trying. UNSW-official's partition is quota-built: training is
31.94% Normal and testing is 44.94%, a 1.41x prior shift on the majority class
(Decision 80). A model that minimises error under the training prior will
systematically under-predict Normal at test time, and that is exactly what is
observed -- Normal recall 0.76 on the official partition against 0.95 on a
random re-split of the same rows, which alone accounts for the whole 7.5pp the
partition costs.

Label shift is the one failure mode in this project that is correctable in
principle. Under the standard assumption that p(x|y) is unchanged and only p(y)
moves, the Bayes-optimal correction is to add log(pi_test / pi_train) to each
class logit -- Saerens et al. 2002, and the same adjustment Menon et al. 2021
use for long-tailed recognition.

This needs no retraining: it reweights a trained model's outputs. So it is
minutes, not hours, and it applies to every saved run.

An honest caveat, stated up front. Using the TEST prior is not something a
deployed detector could do -- it is information from the evaluation set. Two
variants are therefore reported: the ORACLE correction using the true test
prior, which upper-bounds what prior correction can achieve, and an ESTIMATED
correction using EM on the unlabelled test features (Saerens), which a real
system could actually run. If the oracle gains little, the estimated one cannot
gain more and the whole avenue is closed.

Run:  python prior_correction.py [--dataset unsw_official]
"""
import os
import argparse
import pickle

import numpy as np
import torch

BASE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(BASE, "data", "processed", "_runs")


def metrics(y, yp, n_cls):
    acc = float((yp == y).mean())
    rec = [float(((yp == c) & (y == c)).sum() / max(1, (y == c).sum()))
           for c in range(n_cls)]
    f1s, sup = [], []
    for c in range(n_cls):
        tp = int(((yp == c) & (y == c)).sum())
        fp = int(((yp == c) & (y != c)).sum())
        fn = int(((yp != c) & (y == c)).sum())
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * p * r / (p + r) if p + r else 0.0)
        sup.append(int((y == c).sum()))
    return acc, float(np.average(f1s, weights=sup)), float(np.mean(rec)), rec


def em_prior(probs, train_prior, iters=100, tol=1e-7, damping=0.5,
             floor=1e-4):
    """Saerens-Latinne-Decaestecker EM: estimate the test prior from the
    model's own outputs on UNLABELLED test data -- what a deployed system
    could actually run.

    Damped and floored, because the textbook update diverges here. The
    pi/pi_train ratio is unbounded, UNSW-official's rarest training class is
    0.074%, and the model separates several classes barely at all (Analysis
    0.01, Backdoors 0.09 recall). Undamped, the estimate walks onto class 9
    within two iterations and pins there: TV distance 0.9995 from the truth,
    which drove accuracy to 0.0005. Damping and a floor make it converge; they
    do not make it accurate, and the comparison against the ORACLE is what
    decides whether the method is worth anything.
    """
    pi = train_prior.copy()
    for _ in range(iters):
        w = probs * (pi / train_prior)[None, :]
        w /= w.sum(1, keepdims=True)
        new = w.mean(0)
        new = np.clip(new, floor, None)
        new /= new.sum()
        new = damping * new + (1 - damping) * pi      # damped step
        if np.abs(new - pi).max() < tol:
            break
        pi = new
    return pi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="unsw_official")
    ap.add_argument("--model", default="a3cad")
    a = ap.parse_args()

    src = os.path.join(BASE, "data", "processed", a.dataset)
    yte = np.load(os.path.join(src, "test_y.npy"), allow_pickle=True).astype(int)
    ytr = np.load(os.path.join(src, "train_y.npy"), allow_pickle=True).astype(int)
    n_cls = int(max(ytr.max(), yte.max())) + 1

    pi_tr = np.bincount(ytr, minlength=n_cls) / len(ytr)
    pi_te = np.bincount(yte, minlength=n_cls) / len(yte)
    print(f"  {a.dataset}: train prior vs test prior")
    print(f"    majority class {pi_tr.argmax()}: {pi_tr.max():.4f} -> "
          f"{pi_te[pi_tr.argmax()]:.4f}  ({pi_te[pi_tr.argmax()]/pi_tr.max():.2f}x)")
    print(f"    total variation distance: {0.5*np.abs(pi_tr-pi_te).sum():.4f}")
    print()

    # Most recent checkpoint for this cell.
    import glob
    cks = sorted(glob.glob(os.path.join(RUNS, f"{a.dataset}_{a.model}", "*",
                                        "*.pt")))
    if not cks:
        raise SystemExit("  no checkpoint found for that dataset/model")
    ck = cks[-1]
    print(f"  using {os.path.relpath(ck, BASE)}")

    from a3cad import A3CAD
    m = A3CAD.load(ck)
    m.model.eval()

    # A3CAD may have been trained on HGSO-reduced features. Load whichever
    # feature space the CHECKPOINT expects rather than assuming the full one --
    # a silent mismatch here would be a shape error at best and garbage at
    # worst.
    want = m.model.fc1.in_features
    cand = [src, src + "_hgso"]
    for d in cand:
        f = os.path.join(d, "test_X.npy")
        if os.path.exists(f) and np.load(f, mmap_mode="r").shape[1] == want:
            Xte = np.load(f)
            print(f"  features: {want} <- {os.path.basename(d)}")
            break
    else:
        raise SystemExit(f"  no test_X with {want} features under {cand}")
    with torch.no_grad():
        out = []
        T = torch.tensor(Xte, dtype=torch.float32)
        for i in range(0, len(T), 8192):
            p, _ = m.model(T[i:i + 8192])
            out.append(p.numpy())
    probs = np.concatenate(out).astype(np.float64)
    probs = np.clip(probs, 1e-12, 1.0)
    probs /= probs.sum(1, keepdims=True)

    print()
    print(f"  {'variant':<34}{'acc':>8}{'F1':>8}{'macro-R':>9}")
    base = probs.argmax(1)
    a0, f0, m0, _ = metrics(yte, base, n_cls)
    print(f"  {'as trained (no correction)':<34}{a0:>8.4f}{f0:>8.4f}{m0:>9.4f}")

    # Oracle: the true test prior. Upper bound on what this can do.
    adj = probs * (pi_te / np.clip(pi_tr, 1e-12, None))[None, :]
    ao, fo, mo, reco = metrics(yte, adj.argmax(1), n_cls)
    print(f"  {'ORACLE (true test prior)':<34}{ao:>8.4f}{fo:>8.4f}{mo:>9.4f}"
          f"   {(ao-a0)*100:+.2f}pp acc, {(mo-m0)*100:+.2f}pp macro")

    # Estimated: EM on the unlabelled test features. Deployable.
    pi_hat = em_prior(probs, np.clip(pi_tr, 1e-12, None))
    adj2 = probs * (pi_hat / np.clip(pi_tr, 1e-12, None))[None, :]
    ae, fe, me, _ = metrics(yte, adj2.argmax(1), n_cls)
    print(f"  {'ESTIMATED (EM, deployable)':<34}{ae:>8.4f}{fe:>8.4f}{me:>9.4f}"
          f"   {(ae-a0)*100:+.2f}pp acc, {(me-m0)*100:+.2f}pp macro")
    print(f"    EM prior error vs truth: "
          f"{0.5*np.abs(pi_hat-pi_te).sum():.4f} TV")

    triv = float(np.bincount(yte, minlength=n_cls).max() / len(yte))
    print()
    print(f"  trivial baseline {triv:.4f}; read every accuracy against it.")
    print("  If the ORACLE gains little, prior correction is closed as an")
    print("  avenue -- the deployable estimate cannot beat the oracle.")


if __name__ == "__main__":
    main()
