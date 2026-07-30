"""
awid_revalidate.py — re-validate the AWID feature-cleaning recipe against the
CLS-R benchmark split (Decision 28's outstanding item).

Why. The 49-feature cleaning recipe (drop >90%-null columns, drop all five MAC
address columns, drop constants) was derived on a PARTIAL extraction of the
CLS-F files. The project later switched to CLS-R, and Decision 28 explicitly
noted "the feature count must be re-validated on CLS-R" — which was never done.
Meanwhile every model fails on the Impersonation class (recall <= 0.149 for all
six, and a RandomForest probe fails identically at 0.064), so the natural
question is whether the cleaning discarded the features that class depends on.

Impersonation in AWID is MAC-address spoofing (an evil-twin access point), and
the recipe drops all five MAC columns by design. That is defensible — raw
address values are device identifiers and would leak the testbed's device
population, exactly the problem identified in the paper's UNSW pipeline. But
the *detectable* signature of MAC spoofing is not the address value itself; it
is physical-layer and sequencing inconsistency: signal strength that does not
match the claimed device, sequence numbers that jump, retry flags, durations.
If those columns were dropped as "null-heavy" or "constant", Impersonation
becomes undetectable for a reason that has nothing to do with the models.

What this does. Loads a subsample of raw CLS-R training rows with all 155
columns, reconstructs which columns the recipe keeps and drops, then scores
EVERY dropped numeric column for how much it alone separates Impersonation from
the rest. Any dropped column with real separating power is a defect in the
recipe rather than a property of the data.

Run:  python awid_revalidate.py [--rows N]
"""
import os
import argparse
import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
RAW_TRN = os.path.join(BASE, "data", "AWID", "extracted", "AWID-CLS-R-Trn")
LABEL_COL = 154
MAC_COLS = [75, 76, 77, 78, 79]
LABEL_MAP = {"normal": 0, "injection": 1, "impersonation": 2, "flooding": 3}
CLASS_NAMES = ["Normal", "Injection", "Impersonation", "Flooding"]

# The 49 columns the current pipeline keeps (from data/processed/awid/meta.pkl).
KEPT = [3, 4, 5, 6, 7, 8, 13, 14, 15, 17, 19, 25, 28, 37, 46, 47, 49, 50, 60,
        63, 65, 66, 67, 68, 69, 70, 71, 72, 74, 80, 81, 89, 90, 92, 93, 94, 95,
        96, 97, 98, 99, 100, 101, 102, 140, 144, 145, 147, 153]


def auc_one_feature(x, pos):
    """Rank-based AUC of a single feature for separating pos from the rest.
    Returns 0.5 for no separation, 1.0 (or 0.0) for perfect separation."""
    ok = np.isfinite(x)
    if ok.sum() < 100:
        return 0.5
    x, pos = x[ok], pos[ok]
    n1 = int(pos.sum())
    n0 = len(pos) - n1
    if n1 < 20 or n0 < 20:
        return 0.5
    r = pd.Series(x).rank().values
    return float((r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=400000)
    args = ap.parse_args()

    files = sorted(os.listdir(RAW_TRN))
    path = os.path.join(RAW_TRN, files[0])
    # The file is ordered by capture/class — the first 400k rows contain zero
    # Impersonation frames — so a head() slice is useless. Chunk through the
    # whole file and keep a per-class cap instead.
    per_class = max(3000, args.rows // 8)
    print(f"  chunking {path}, keeping up to {per_class:,} rows per class")
    keep = {c: [] for c in range(4)}
    got = {c: 0 for c in range(4)}
    for chunk in pd.read_csv(path, header=None, chunksize=200000,
                            low_memory=False, na_values=["?"]):
        cy = (chunk[LABEL_COL].astype(str).str.strip().str.lower()
              .map(LABEL_MAP).fillna(-1).astype(int))
        for c in range(4):
            need = per_class - got[c]
            if need <= 0:
                continue
            part = chunk[cy == c]
            if len(part):
                part = part.iloc[:need]
                keep[c].append(part)
                got[c] += len(part)
        if all(got[c] >= per_class for c in range(4)):
            break
    df = pd.concat([p for c in range(4) for p in keep[c]], ignore_index=True)
    print(f"  loaded {df.shape}  (per-class collected: {got})")

    y = (df[LABEL_COL].astype(str).str.strip().str.lower()
         .map(LABEL_MAP).fillna(-1).astype(int).values)
    feat = df.drop(columns=[LABEL_COL])
    counts = {CLASS_NAMES[c]: int((y == c).sum()) for c in range(4)}
    print(f"  class counts in this subsample: {counts}")
    if counts["Impersonation"] < 50:
        print("  [!] too few Impersonation rows in this slice to assess; "
              "increase --rows")
        return

    # Reconstruct the recipe's decisions on THIS data
    null_rate = feat.isnull().mean()
    null_heavy = set(null_rate[null_rate > 0.9].index)
    dropped = sorted(set(feat.columns) - set(KEPT))

    print()
    print(f"  recipe reconstruction on CLS-R:")
    print(f"    columns >90% null here : {len(null_heavy)}")
    print(f"    MAC columns            : {MAC_COLS}")
    print(f"    kept by current arrays : {len(KEPT)}")
    print(f"    dropped                : {len(dropped)}")

    imp = (y == 2)
    print()
    print("  Scoring every DROPPED column for Impersonation separability")
    print("  (AUC 0.5 = useless; >=0.70 or <=0.30 = real signal)")
    print(f"  {'col':>5}{'null%':>8}{'uniq':>8}{'AUC':>8}   reason dropped")
    rows = []
    for c in dropped:
        s = pd.to_numeric(feat[c], errors="coerce")
        nr = float(feat[c].isnull().mean())
        nu = int(feat[c].dropna().nunique())
        a = auc_one_feature(s.values.astype(float), imp)
        why = ("MAC address" if c in MAC_COLS else
               ">90% null" if c in null_heavy else
               "constant/near-constant" if nu <= 1 else
               "non-numeric or constant-after-clean")
        rows.append((abs(a - 0.5), c, nr, nu, a, why))
    rows.sort(reverse=True)
    for _, c, nr, nu, a, why in rows[:18]:
        flag = '  <== INFORMATIVE' if abs(a - 0.5) >= 0.20 else ''
        print(f"  {c:>5}{nr*100:>8.1f}{nu:>8}{a:>8.3f}   {why}{flag}")

    strong = [(c, a, why) for _, c, nr, nu, a, why in rows if abs(a - 0.5) >= 0.20]
    print()
    if strong:
        print(f"  {len(strong)} dropped column(s) carry real Impersonation signal:")
        for c, a, why in strong:
            print(f"    col {c}: AUC {a:.3f}, dropped as \"{why}\"")
        print("  -> the cleaning recipe is discarding usable signal for this class.")
    else:
        print("  No dropped column separates Impersonation on its own.")
        print("  -> the recipe is not the cause; Impersonation is genuinely")
        print("     entangled with the other classes in these features.")

    # For contrast: how separable is Impersonation using the KEPT features?
    print()
    print("  For contrast, the best KEPT columns for Impersonation:")
    kr = []
    for c in KEPT:
        if c not in feat.columns:
            continue
        s = pd.to_numeric(feat[c], errors="coerce")
        kr.append((abs(auc_one_feature(s.values.astype(float), imp) - 0.5),
                   c, auc_one_feature(s.values.astype(float), imp)))
    kr.sort(reverse=True)
    for _, c, a in kr[:6]:
        print(f"    col {c}: AUC {a:.3f}")


if __name__ == "__main__":
    main()
