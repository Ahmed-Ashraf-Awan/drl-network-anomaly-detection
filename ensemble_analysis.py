"""
Ensemble analysis over existing NSL-KDD model checkpoints (no torch/sklearn
needed -- reads the cached y_pred arrays already stored in each *_result.pkl
from prior training runs, and combines them with majority voting).

Run from the project root:
    python3 ensemble_analysis.py
"""
import pickle
import numpy as np
import os
import sys

# ROOT was previously hardcoded to the 2026-07-26 sandbox mount point, which
# does not exist on the local machine. Resolve relative to this file instead.
ROOT = os.path.dirname(os.path.abspath(__file__))
CLASS_NAMES = {0: "Normal", 1: "DoS", 2: "Probe", 3: "R2L", 4: "U2R"}

# The shared per-variant output directories are overwritten by every new run
# with the same config (the balanced-sampling epoch resweep of 2026-07-26
# overwrote both _balanced dirs). `_phaseC2_originals/` holds the exact
# prediction files that produced the Phase C.2 ensemble numbers, so results
# stay reproducible.
#   --source current   : whatever is in the shared dirs right now
#   --source phaseC2   : the archived Phase C.2 inputs (default)
# NOTE: the 10-epoch balanced-HGSO member is absent from the archive — it was
# overwritten before it could be copied (see _phaseC2_originals/README.md).
_REL = {
    "dql":               "nslkdd_dql/dql_result.pkl",
    "ia3c":              "nslkdd_ia3c/ia3c_result.pkl",
    "drlids":            "nslkdd_drlids/drlids_result.pkl",
    "a3cad_hgso":        "nslkdd_a3cad/a3cad_result.pkl",
    "a3cad_nohgso":      "nslkdd_a3cad_nohgso/a3cad_result.pkl",
    "a3cad_hgso_bal":    "nslkdd_a3cad_balanced/a3cad_result.pkl",
    "a3cad_nohgso_bal":  "nslkdd_a3cad_nohgso_balanced/a3cad_result.pkl",
}


def resolve_models(source="phaseC2"):
    base = os.path.join(ROOT, "data", "processed")
    arch = os.path.join(base, "_phaseC2_originals")
    out = {}
    for name, rel in _REL.items():
        cur = os.path.join(base, rel)
        old = os.path.join(arch, rel)
        if source == "phaseC2" and os.path.exists(old):
            out[name] = old
        elif os.path.exists(cur):
            out[name] = cur
        else:
            print(f"  [skip] {name}: no prediction file found")
    return out


MODELS = resolve_models(
    "current" if "--source=current" in sys.argv or
                 ("--source" in sys.argv and "current" in sys.argv) else "phaseC2"
)


def weighted_prf1(y_true, y_pred, n_classes=5):
    """Reimplements sklearn's precision_recall_fscore_support(average='weighted',
    zero_division=0) in pure numpy so no sklearn dependency is required."""
    precisions, recalls, f1s, supports = [], [], [], []
    for c in range(n_classes):
        tp = np.sum((y_pred == c) & (y_true == c))
        fp = np.sum((y_pred == c) & (y_true != c))
        fn = np.sum((y_pred != c) & (y_true == c))
        support = np.sum(y_true == c)
        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
        precisions.append(p); recalls.append(r); f1s.append(f1); supports.append(support)
    supports = np.array(supports, dtype=float)
    total = supports.sum()
    precision = float(np.sum(np.array(precisions) * supports) / total)
    recall    = float(np.sum(np.array(recalls) * supports) / total)
    f1        = float(np.sum(np.array(f1s) * supports) / total)
    per_class_recall = dict(zip(range(n_classes), recalls))
    return precision, recall, f1, per_class_recall


def accuracy(y_true, y_pred):
    return float(np.mean(y_true == y_pred))


def majority_vote(preds_list, tie_break_order):
    """preds_list: list of (name, y_pred) in priority order for tie-breaking.
    tie_break_order gives the fallback prediction to use when the mode is
    ambiguous (ties): the array from the model listed FIRST in tie_break_order
    that participates in the tie."""
    names = [n for n, _ in preds_list]
    stacked = np.stack([p for _, p in preds_list], axis=1)  # (n_samples, n_models)
    n = stacked.shape[0]
    out = np.empty(n, dtype=stacked.dtype)
    for i in range(n):
        row = stacked[i]
        vals, counts = np.unique(row, return_counts=True)
        maxcount = counts.max()
        winners = vals[counts == maxcount]
        if len(winners) == 1:
            out[i] = winners[0]
        else:
            # tie: fall back to the highest-priority model whose vote is
            # among the winners
            chosen = None
            for tb_name in tie_break_order:
                if tb_name not in names:
                    continue
                idx = names.index(tb_name)
                if stacked[i, idx] in winners:
                    chosen = stacked[i, idx]
                    break
            out[i] = chosen if chosen is not None else winners[0]
    return out


def main():
    y_true = np.load(os.path.join(ROOT, "data", "processed", "nslkdd",
                                  "test_y.npy"), allow_pickle=True)

    preds = {}
    print(f"{'Model':<20}{'Accuracy':>10}{'F1 (wtd)':>10}   Recall by class (Normal/DoS/Probe/R2L/U2R)")
    print("-" * 100)
    for name, path in MODELS.items():
        with open(path, "rb") as f:
            r = pickle.load(f)
        yp = r["y_pred"]
        preds[name] = yp
        acc = accuracy(y_true, yp)
        _, _, f1, per_class = weighted_prf1(y_true, yp)
        recalls_str = "/".join(f"{per_class[c]:.3f}" for c in range(5))
        print(f"{name:<20}{acc:>10.4f}{f1:>10.4f}   {recalls_str}")

    print()
    print("=" * 100)
    print("ENSEMBLE COMBINATIONS (majority vote, ties broken toward the")
    print("best-individual-F1 model in the combo)")
    print("=" * 100)

    combos = {
        "4x A3CAD variants (hgso/nohgso x faithful/balanced)":
            ["a3cad_hgso", "a3cad_nohgso", "a3cad_hgso_bal", "a3cad_nohgso_bal"],
        "2x balanced A3CAD only (hgso_bal, nohgso_bal)":
            ["a3cad_hgso_bal", "a3cad_nohgso_bal"],
        "All 7 models (algorithmic diversity: DQL, IA3C, DRL-IDS, 4x A3CAD)":
            list(MODELS.keys()),
        "Best-3 by individual F1 (nohgso_bal, hgso_bal, dql)":
            ["a3cad_nohgso_bal", "a3cad_hgso_bal", "dql"],
        "Best-5 excluding IA3C (its all-Normal-leaning collapse)":
            ["a3cad_nohgso_bal", "a3cad_hgso_bal", "dql", "drlids", "a3cad_nohgso"],
    }

    # priority order for tie-breaking: best individual F1 first
    tie_break_order = ["a3cad_nohgso_bal", "a3cad_hgso_bal", "dql", "a3cad_nohgso",
                       "drlids", "a3cad_hgso", "ia3c"]

    for label, members in combos.items():
        preds_list = [(m, preds[m]) for m in members]
        ens = majority_vote(preds_list, tie_break_order)
        acc = accuracy(y_true, ens)
        _, _, f1, per_class = weighted_prf1(y_true, ens)
        recalls_str = "/".join(f"{per_class[c]:.3f}" for c in range(5))
        print(f"\n{label}")
        print(f"  members: {members}")
        print(f"  Accuracy: {acc:.4f}  F1: {f1:.4f}  Recall(N/DoS/Probe/R2L/U2R): {recalls_str}")

    # ------------------------------------------------------------------
    # "Minority-override" rule: majority vote among all 7 as the default,
    # but if either balanced-sampling model (the only ones with nonzero
    # U2R recall) calls R2L(3) or U2R(4), defer to it instead of the
    # majority-vote's Normal-heavy consensus. Tests whether the balanced
    # models' minority signal can be layered on top of the others'
    # majority-class accuracy rather than being outvoted by them.
    # ------------------------------------------------------------------
    all7 = list(MODELS.keys())
    preds_list = [(m, preds[m]) for m in all7]
    base = majority_vote(preds_list, tie_break_order)
    override = base.copy()
    hgso_bal_pred   = preds["a3cad_hgso_bal"]
    nohgso_bal_pred = preds["a3cad_nohgso_bal"]
    for i in range(len(override)):
        nb, hb = nohgso_bal_pred[i], hgso_bal_pred[i]
        if nb in (3, 4):
            override[i] = nb
        elif hb in (3, 4):
            override[i] = hb
    acc = accuracy(y_true, override)
    _, _, f1, per_class = weighted_prf1(y_true, override)
    recalls_str = "/".join(f"{per_class[c]:.3f}" for c in range(5))
    print(f"\nMinority-override (majority-vote base, deferred to balanced models on R2L/U2R calls)")
    print(f"  Accuracy: {acc:.4f}  F1: {f1:.4f}  Recall(N/DoS/Probe/R2L/U2R): {recalls_str}")

    print()
    print("Paper target (A3CAD, HGSO): Accuracy 0.8413  F1 0.8400")
    print("Best single run so far     : a3cad_nohgso_bal  F1 0.7597")


if __name__ == "__main__":
    main()
