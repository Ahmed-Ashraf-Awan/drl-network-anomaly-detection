"""
preprocess_unsw_raw.py -- build the ONE UNSW configuration in which the paper's
stated feature list is actually possible.

Why this exists. Dong 2024 says *"We transform srcip, dstip, proto, state and
service features by one-hot coding"* and quotes the official partition's sample
counts (175,341 / 82,332). Those two statements are mutually exclusive:
`UNSW_NB15_training-set.csv` and `UNSW_NB15_testing-set.csv` have **45 columns
and contain no srcip or dstip**. Those fields exist only in the raw part files,
which ship without any train/test split at all.

So reproducing the paper's stated features requires the raw files and a split of
our own devising. This builds that, as a clearly labelled THIRD protocol
alongside the official partition -- not as a replacement for it.

Read the output with its baseline. The raw files are ~96% Normal, so the
trivial always-Normal classifier scores ~0.963 here against 0.449 on the
official partition. An accuracy of 0.99 on this protocol is +2.7pp over doing
nothing, where 0.75 on the official partition is +30pp. Decision 82 retracted an
earlier conclusion for exactly this reason, and macro-recall is the figure to
compare across the two.

Output: data/processed/unsw_raw_ip/{train,test}_{X,y}.npy + meta.pkl

Run:  python preprocess_unsw_raw.py [--rows 400000] [--test_frac 0.2]
"""
import os
import argparse
import pickle
import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(BASE, "data", "unsw-nb15")
OUT = os.path.join(BASE, "data", "processed", "unsw_raw_ip")

COL_SRCIP, COL_DSTIP = 0, 2
COL_PROTO, COL_STATE, COL_SERVICE = 4, 5, 13
COL_ATTACK_CAT = 47
# Excluded: the two IP columns and their ports (1, 3) are handled as
# categoricals; 48 is the binary Label, which is the target restated and would
# be a perfect leak.
NUMERIC = [c for c in range(49)
           if c not in (COL_SRCIP, 1, COL_DSTIP, 3, COL_PROTO, COL_STATE,
                        COL_SERVICE, COL_ATTACK_CAT, 48)]

CANON = {"normal": "Normal", "fuzzers": "Fuzzers", "analysis": "Analysis",
         "backdoor": "Backdoors", "backdoors": "Backdoors", "dos": "DoS",
         "exploits": "Exploits", "generic": "Generic",
         "reconnaissance": "Reconnaissance", "shellcode": "Shellcode",
         "worms": "Worms"}
ORDER = ["Normal", "Fuzzers", "Analysis", "Backdoors", "DoS", "Exploits",
         "Generic", "Reconnaissance", "Shellcode", "Worms"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=400000,
                    help="Rows to read. The full four files are ~2.5M; 288 "
                         "one-hot features at that size does not fit "
                         "comfortably, and the class proportions are stable "
                         "across the subsample.")
    ap.add_argument("--test_frac", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no_ip", action="store_true",
                    help="Build the same protocol WITHOUT the address columns, "
                         "as the control that isolates their contribution.")
    a = ap.parse_args()

    parts = sorted(f for f in os.listdir(RAW)
                   if f.startswith("UNSW-NB15_") and f.endswith(".csv"))
    frames, n = [], 0
    for f in parts:
        frames.append(pd.read_csv(os.path.join(RAW, f), header=None,
                                  low_memory=False))
        n += len(frames[-1])
        if n >= a.rows:
            break
    df = pd.concat(frames, ignore_index=True).iloc[:a.rows]
    print(f"  read {len(df):,} raw rows from {len(frames)} part file(s)")

    lab = (df[COL_ATTACK_CAT].fillna("Normal").astype(str).str.strip()
           .str.lower().replace({"": "normal"}).map(CANON))
    unknown = lab.isna().sum()
    if unknown:
        print(f"  WARNING: {unknown} rows with an unrecognised attack_cat, dropped")
        keep = lab.notna()
        df, lab = df[keep], lab[keep]
    y = lab.map({c: i for i, c in enumerate(ORDER)}).to_numpy(np.int64)

    cats = [COL_PROTO, COL_STATE, COL_SERVICE]
    if not a.no_ip:
        cats += [COL_SRCIP, COL_DSTIP]

    X = df[NUMERIC].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    X = X.to_numpy(np.float32)
    names = [f"num_{c}" for c in NUMERIC]
    for c in cats:
        d = pd.get_dummies(df[c].astype(str), prefix=f"c{c}")
        X = np.hstack([X, d.to_numpy(np.float32)])
        names += list(d.columns)
    print(f"  features: {X.shape[1]} "
          f"({'with' if not a.no_ip else 'WITHOUT'} srcip/dstip)")

    rng = np.random.default_rng(a.seed)
    idx = rng.permutation(len(X))
    cut = int((1 - a.test_frac) * len(X))
    tr, te = idx[:cut], idx[cut:]

    # Min-max on TRAIN only, applied to test -- same discipline as every other
    # pipeline here (Decision 48).
    lo = X[tr].min(0)
    hi = X[tr].max(0)
    rngspan = np.where(hi - lo < 1e-12, 1.0, hi - lo)
    Xtr = np.clip((X[tr] - lo) / rngspan, 0, 1).astype(np.float32)
    Xte = np.clip((X[te] - lo) / rngspan, 0, 1).astype(np.float32)

    out = OUT if not a.no_ip else OUT + "_noip"
    os.makedirs(out, exist_ok=True)
    np.save(os.path.join(out, "train_X.npy"), Xtr)
    np.save(os.path.join(out, "train_y.npy"), y[tr])
    np.save(os.path.join(out, "test_X.npy"), Xte)
    np.save(os.path.join(out, "test_y.npy"), y[te])
    triv_tr = float(np.bincount(y[tr]).max() / len(tr))
    triv_te = float(np.bincount(y[te]).max() / len(te))
    with open(os.path.join(out, "meta.pkl"), "wb") as f:
        pickle.dump({"feature_count": int(X.shape[1]),
                     "classes": ORDER, "class_names": ORDER,
                     "feature_names": names,
                     "split": f"random {1-a.test_frac:.0%}/{a.test_frac:.0%}, "
                              f"seed {a.seed}, {len(df):,} raw rows",
                     "with_ip": not a.no_ip,
                     "trivial_train": triv_tr, "trivial_test": triv_te,
                     "note": "THIRD PROTOCOL, reproduction+. The only "
                             "configuration in which the paper's stated "
                             "srcip/dstip encoding is possible, since the "
                             "official partition files have no address "
                             "columns. Read every accuracy against the "
                             "trivial baseline below -- it is ~0.96 here "
                             "versus 0.449 on the official partition."},
                    f)
    print(f"  train {Xtr.shape}  test {Xte.shape}  -> {out}")
    print(f"  trivial baseline: train {triv_tr:.4f}  test {triv_te:.4f}")
    print(f"  class counts (train): "
          + ", ".join(f"{ORDER[i]} {c:,}"
                      for i, c in enumerate(np.bincount(y[tr], minlength=10))))


if __name__ == "__main__":
    main()
