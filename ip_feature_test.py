"""
ip_feature_test.py — reproduce the paper's UNSW-NB15 IP-address encoding and
measure what it is worth (Decision 61).

Background. Dong 2024 states: "We transform srcip, dstip, proto, state and
service features by one-hot coding." Our pipeline drops srcip/dstip, on the
grounds that UNSW-NB15 is a 40-host testbed where address identity is a label
proxy. Decision 60 recommended not reproducing that choice.

That recommendation stands, but declining to run it left the paper's own
configuration unmeasured and the leakage claim resting on inference. This
script measures it directly, as a controlled A/B on identical rows and an
identical split — the ONLY difference is whether the two address columns are
one-hot encoded:

    arm A  "no IP"       proto + state + service one-hot, numeric features
    arm B  "paper-faithful" arm A + srcip + dstip one-hot
    arm C  "IP only"     nothing but the srcip/dstip one-hot columns

Arm C is the decisive one: if address indicators alone approach the paper's
reported accuracy, they are acting as a label oracle regardless of what else
the model sees.

RandomForest is the probe rather than A3CAD. The question here is what
information the FEATURES carry, not how well a particular agent exploits it,
and a forest answers that in minutes instead of hours. Absolute values are
therefore RandomForest's, not A3CAD's.

Run:  python ip_feature_test.py [--rows N] [--jobs N]
"""
import os
import argparse
import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
RAW  = os.path.join(BASE, "data", "unsw-nb15")

# Raw part-file column layout (49 columns, no header row).
COL_SRCIP, COL_DSTIP = 0, 2
COL_PROTO, COL_STATE, COL_SERVICE = 4, 5, 13
COL_ATTACK_CAT = 47

NUMERIC_COLS = [c for c in range(49)
                if c not in (COL_SRCIP, 1, COL_DSTIP, 3, COL_PROTO, COL_STATE,
                             COL_SERVICE, COL_ATTACK_CAT, 48)]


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=600000)
    ap.add_argument("--jobs", type=int, default=6)
    args = ap.parse_args()

    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import train_test_split

    usecols = [COL_SRCIP, COL_DSTIP, COL_PROTO, COL_STATE, COL_SERVICE,
               COL_ATTACK_CAT] + NUMERIC_COLS
    df = pd.read_csv(os.path.join(RAW, "UNSW-NB15_1.csv"), header=None,
                     usecols=usecols, nrows=args.rows, low_memory=False)
    df.columns = [str(c) for c in df.columns]

    y_raw = df[str(COL_ATTACK_CAT)].fillna("Normal").astype(str).str.strip().str.lower()
    classes = sorted(y_raw.unique())
    y = y_raw.map({c: i for i, c in enumerate(classes)}).values

    cat_base = [str(COL_PROTO), str(COL_STATE), str(COL_SERVICE)]
    cat_ip   = [str(COL_SRCIP), str(COL_DSTIP)]
    num      = [str(c) for c in NUMERIC_COLS]

    X_num = df[num].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    X_num = ((X_num - X_num.min()) / (X_num.max() - X_num.min()).replace(0, 1)
             ).astype(np.float32)

    ohe_base = pd.get_dummies(df[cat_base], columns=cat_base, dtype=np.float32)
    ohe_ip   = pd.get_dummies(df[cat_ip],   columns=cat_ip,   dtype=np.float32)

    arms = {
        "A  no IP (our pipeline)":      pd.concat([X_num, ohe_base], axis=1),
        "B  + srcip/dstip (paper)":     pd.concat([X_num, ohe_base, ohe_ip], axis=1),
        "C  srcip/dstip ONLY":          ohe_ip,
    }

    print(f"  rows {len(df):,}   classes {len(classes)}")
    print(f"  unique srcip {df[str(COL_SRCIP)].nunique()}   "
          f"unique dstip {df[str(COL_DSTIP)].nunique()}")
    triv = np.bincount(y).max() / len(y)
    print(f"  trivial (majority-class) baseline {triv:.4f}")
    print()
    print(f"  {'arm':<28}{'features':>10}{'accuracy':>11}{'F1':>9}")

    results = {}
    for name, X in arms.items():
        Xtr, Xte, ytr, yte = train_test_split(
            X.values.astype(np.float32), y, test_size=0.3, random_state=0,
            stratify=y)
        rf = RandomForestClassifier(n_estimators=150, n_jobs=args.jobs,
                                    random_state=0)
        rf.fit(Xtr, ytr)
        yp = rf.predict(Xte)
        acc = float((yp == yte).mean())
        f1 = weighted_f1(yte, yp)
        results[name] = (acc, f1)
        print(f"  {name:<28}{X.shape[1]:>10}{acc:>11.4f}{f1:>9.4f}")

    a = results["A  no IP (our pipeline)"][0]
    b = results["B  + srcip/dstip (paper)"][0]
    c = results["C  srcip/dstip ONLY"][0]
    print()
    print(f"  Adding the paper's address features:  {a:.4f} -> {b:.4f} "
          f"({(b-a)*100:+.2f} pp)")
    print(f"  Address features ALONE:               {c:.4f} "
          f"({(c-triv)*100:+.2f} pp over trivial)")
    print()
    print("  Interpretation: arm C is the diagnostic. Two columns that merely")
    print("  name the communicating hosts should carry no generalisable signal")
    print("  about whether traffic is malicious; if they alone classify well,")
    print("  they are identifying the testbed's fixed attacker/victim machines.")


if __name__ == "__main__":
    main()
