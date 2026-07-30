"""
paper_compare.py — full per-run report against Dong 2024's NSL-KDD targets.

Dong reports Accuracy / Precision / Recall / F1 (weighted) in Tables 1-3 plus a
multi-class confusion matrix (Figure 6), so this prints all of that, and adds
the decomposition that actually tells you where a change landed:

  * confusion matrix with per-class recall AND precision
  * error budget — every error block ranked by how many accuracy points it costs
  * ceiling analysis — what each class would be worth if solved perfectly
  * per-subtype recall, split by whether the subtype was SEEN in training
    (Decision 42: 76% of test R2L is a seen subtype, so a low R2L recall is a
    frequency-inversion failure, not an unknown-attack failure)
  * label-convention sensitivity (Decision 43)

Usage:
    python paper_compare.py <path-to-result.pkl> [--label_map fixed|legacy|canonical]
    python paper_compare.py --run <run_dir_under _runs>
    python paper_compare.py --all          # every logged run, ranked
"""
import os
import glob
import pickle
import argparse
import numpy as np

BASE     = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE, "data", "processed")
NSL      = os.path.join(DATA_DIR, "nslkdd")

CLASS_NAMES = ["Normal", "DoS", "Probe", "R2L", "U2R"]

# Dong 2024, Table 1 (NSL-KDD), verbatim.
PAPER = {
    "DQL [10]":     (0.7715, 0.7528),
    "DRL-IDS [11]": (0.7894, 0.7543),
    "IA3C [12]":    (0.8094, 0.8009),
    "A3CAD w/o FS": (0.8200, 0.8152),
    "A3CAD (HGSO)": (0.8413, 0.8400),
}
TARGET = PAPER["A3CAD (HGSO)"]

LABEL_FILES = {
    "legacy":    "test_y.npy",
    "fixed":     "test_y_fixed.npy",
    "canonical": "test_y_canonical.npy",
}


def load_labels(which="fixed"):
    p = os.path.join(NSL, LABEL_FILES[which])
    if not os.path.exists(p):
        p = os.path.join(NSL, "test_y.npy")
        print(f"  [warn] {which} labels not found; using test_y.npy "
              f"(run label_maps.py to generate them)")
    return np.load(p, allow_pickle=True).astype(np.int64)


def per_class(y, yp, n=5):
    out = {}
    for c in range(n):
        tp = int(((yp == c) & (y == c)).sum())
        fp = int(((yp == c) & (y != c)).sum())
        fn = int(((yp != c) & (y == c)).sum())
        sup = int((y == c).sum())
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec  = tp / (tp + fn) if tp + fn else 0.0
        f1   = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        out[c] = dict(precision=prec, recall=rec, f1=f1, support=sup, tp=tp)
    return out


def weighted(pc, total):
    p = sum(v["precision"] * v["support"] for v in pc.values()) / total
    r = sum(v["recall"] * v["support"] for v in pc.values()) / total
    f = sum(v["f1"] * v["support"] for v in pc.values()) / total
    return p, r, f


def report(y, yp, title=""):
    n_total = len(y)
    acc = float((y == yp).mean())
    pc = per_class(y, yp)
    prec, rec, f1 = weighted(pc, n_total)

    print("=" * 78)
    if title:
        print(f"  {title}")
        print("=" * 78)

    print(f"  Accuracy {acc:.4f}   Precision {prec:.4f}   "
          f"Recall {rec:.4f}   F1 {f1:.4f}")
    print(f"  vs Dong A3CAD+HGSO target {TARGET[0]:.4f}/{TARGET[1]:.4f}  "
          f"-> gap {acc - TARGET[0]:+.4f} acc / {f1 - TARGET[1]:+.4f} F1")
    beaten = [k for k, (a, _) in PAPER.items() if acc > a]
    print(f"  Beats paper rows: {', '.join(beaten) if beaten else 'none'}")

    print("\n  Confusion matrix (rows = true, cols = predicted)")
    print(f"  {'true\\pred':<10}" + "".join(f"{c:>9}" for c in CLASS_NAMES)
          + f"{'recall':>9}{'prec':>8}")
    for i in range(5):
        row = [int(((y == i) & (yp == j)).sum()) for j in range(5)]
        print(f"  {CLASS_NAMES[i]:<10}" + "".join(f"{v:9d}" for v in row)
              + f"{pc[i]['recall']:9.3f}{pc[i]['precision']:8.3f}")
    print(f"  {'support':<10}" + "".join(
        f"{int((y == j).sum()):9d}" for j in range(5)))

    # ---- error budget -------------------------------------------------------
    print("\n  Error budget (cost = share of total accuracy lost)")
    blocks = []
    for i in range(5):
        for j in range(5):
            if i == j:
                continue
            k = int(((y == i) & (yp == j)).sum())
            if k:
                blocks.append((k, i, j))
    blocks.sort(reverse=True)
    shown = 0
    for k, i, j in blocks[:8]:
        print(f"    {CLASS_NAMES[i]:>7} -> {CLASS_NAMES[j]:<7} "
              f"{k:6d} rows   {k / n_total * 100:5.2f} pp")
        shown += k
    rest = (y != yp).sum() - shown
    if rest > 0:
        print(f"    {'other':>7}    {'':<7} {rest:6d} rows   "
              f"{rest / n_total * 100:5.2f} pp")
    print(f"    {'TOTAL':>7}    {'':<7} {int((y != yp).sum()):6d} rows   "
          f"{(1 - acc) * 100:5.2f} pp")

    # ---- ceilings -----------------------------------------------------------
    print("\n  Ceiling analysis (perfect recall on one class, others unchanged)")
    for c in range(5):
        gain = (pc[c]["support"] - pc[c]["tp"]) / n_total
        print(f"    {CLASS_NAMES[c]:>7} -> 1.000 : acc {acc + gain:.4f} "
              f"({gain * 100:+.2f} pp)")
    return dict(accuracy=acc, precision=prec, recall=rec, f1=f1, per_class=pc)


def subtype_report(y, yp, top=14):
    sp = os.path.join(NSL, "test_subtypes.npy")
    tp_ = os.path.join(NSL, "train_subtypes.npy")
    if not (os.path.exists(sp) and os.path.exists(tp_)):
        print("\n  [subtype report skipped — run label_maps.py]")
        return
    sub = np.load(sp, allow_pickle=True)
    seen = set(np.unique(np.load(tp_, allow_pickle=True)))
    correct = (y == yp)

    print("\n  Per-subtype recall (SEEN = subtype present in KDDTrain+)")
    print(f"  {'subtype':<16}{'class':>7}{'n':>7}{'recall':>8}   seen?")
    rows = []
    for s in np.unique(sub):
        m = sub == s
        if m.sum() == 0:
            continue
        rows.append((int(m.sum()), s, float(correct[m].mean()),
                     CLASS_NAMES[int(np.bincount(y[m], minlength=5).argmax())],
                     s in seen))
    rows.sort(reverse=True)
    for n_, s, r, cls, sn in rows[:top]:
        print(f"  {s:<16}{cls:>7}{n_:7d}{r:8.3f}   "
              f"{'SEEN' if sn else 'unseen'}")

    m_seen = np.isin(sub, list(seen))
    print(f"\n    SEEN subtypes  : {int(m_seen.sum()):6d} rows, "
          f"recall {correct[m_seen].mean():.3f}")
    print(f"    UNSEEN subtypes: {int((~m_seen).sum()):6d} rows, "
          f"recall {correct[~m_seen].mean():.3f}")


def load_pred(path):
    with open(path, "rb") as f:
        d = pickle.load(f)
    if "results" in d:
        d = d["results"]
    if "y_pred" not in d:
        raise SystemExit(f"No y_pred in {path}")
    return np.asarray(d["y_pred"]).astype(np.int64), d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("result", nargs="?", help="path to a *_result.pkl")
    ap.add_argument("--label_map", choices=list(LABEL_FILES), default="fixed")
    ap.add_argument("--all", action="store_true",
                    help="rank every logged run under data/processed/_runs")
    ap.add_argument("--subtypes", action="store_true", default=True)
    ap.add_argument("--conventions", action="store_true",
                    help="also show the metrics under all three label maps")
    args = ap.parse_args()

    if args.all:
        y = load_labels(args.label_map)
        rows = []
        for p in glob.glob(os.path.join(DATA_DIR, "_runs", "*", "*",
                                        "result.pkl")):
            try:
                yp, _ = load_pred(p)
            except SystemExit:
                continue
            if len(yp) != len(y):
                continue
            pc = per_class(y, yp)
            _, _, f1 = weighted(pc, len(y))
            rows.append((float((y == yp).mean()), f1,
                         os.path.basename(os.path.dirname(p))))
        rows.sort(reverse=True)
        print(f"  {'acc':>7}{'F1':>8}   run  "
              f"(labels: {args.label_map}; target {TARGET[0]}/{TARGET[1]})")
        for a, f, n in rows:
            print(f"  {a:7.4f}{f:8.4f}   {n}")
        return

    if not args.result:
        raise SystemExit("give a result.pkl path, or --all")

    y = load_labels(args.label_map)
    yp, _ = load_pred(args.result)
    if len(yp) != len(y):
        raise SystemExit(f"prediction length {len(yp)} != label length {len(y)}")

    report(y, yp, title=f"{os.path.relpath(args.result, BASE)} "
                        f"[labels: {args.label_map}]")
    if args.subtypes:
        subtype_report(y, yp)

    if args.conventions:
        print("\n  Label-convention sensitivity (Decision 43)")
        for conv in LABEL_FILES:
            yy = load_labels(conv)
            pc = per_class(yy, yp)
            _, _, f1 = weighted(pc, len(yy))
            print(f"    {conv:<10} acc {float((yy == yp).mean()):.4f}  "
                  f"F1 {f1:.4f}  "
                  f"R2L rec {pc[3]['recall']:.3f}  U2R rec {pc[4]['recall']:.3f}")


if __name__ == "__main__":
    main()
