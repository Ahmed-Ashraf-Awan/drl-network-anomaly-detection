"""
preprocess_unsw_official.py — UNSW-NB15 on the OFFICIAL train/test split.

Why this supersedes Decision 5 (see Decision 49, 2026-07-28)
------------------------------------------------------------
Dong 2024 states verbatim: "There are 2540044 samples in the dataset,
**175341 samples in the training set and 82332 samples in the test set**."
Those are exactly the row counts of `UNSW_NB15_training-set.csv` and
`UNSW_NB15_testing-set.csv`. The paper therefore evaluated on the official
partition.

Decision 5 instead built a 70/30 stratified split of the raw part files, to
preserve the paper's stated 204-feature count (Challenge 4: the official CSVs
drop the two timestamp columns and have lower categorical cardinality, giving
196 features rather than 204). That trade was the wrong way round:

  * The split determines the **class balance and the difficulty**. The raw
    70/30 split is 87.35% Normal in test; the official split is **44.94%**.
    A model scoring 0.90 means something completely different in each.
  * The 8-feature difference is cosmetic by comparison, and the paper's own
    feature description is internally inconsistent anyway — it says srcip and
    dstip are one-hot encoded, but those columns exist only in the raw part
    files, which are not the files its sample counts come from.

So this script matches the SPLIT and accepts 196 features. Both variants are
kept on disk; `data/processed/unsw/` (Decision 5) is not modified.

Pre-processing follows the paper's stated recipe as closely as the official
files allow: one-hot encode the categorical features (proto, service, state),
min-max scale the continuous ones to [0,1], leave binary features alone.
srcip/dstip cannot be encoded — they are not present in these files.

Output: data/processed/unsw_official/
"""
import os
import pickle
import numpy as np
import pandas as pd

BASE    = os.path.dirname(os.path.abspath(__file__))
RAW     = os.path.join(BASE, "data", "unsw-nb15")
OUT_DIR = os.path.join(BASE, "data", "processed", "unsw_official")

CAT_COLS  = ["proto", "service", "state"]
DROP_COLS = ["id", "attack_cat", "label"]
BINARY    = ["is_ftp_login", "is_sm_ips_ports"]

# Class order matches data/processed/unsw/meta.pkl so results stay comparable.
CLASSES = ["Normal", "Fuzzers", "Analysis", "Backdoors", "DoS", "Exploits",
           "Generic", "Reconnaissance", "Shellcode", "Worms"]
ALIAS = {"backdoor": "Backdoors"}   # official CSVs use the singular form


def label_to_idx(s):
    s = str(s).strip()
    key = ALIAS.get(s.lower(), s)
    for i, c in enumerate(CLASSES):
        if c.lower() == key.lower():
            return i
    return -1


def main():
    tr = pd.read_csv(os.path.join(RAW, "UNSW_NB15_training-set.csv"))
    te = pd.read_csv(os.path.join(RAW, "UNSW_NB15_testing-set.csv"))
    print(f"  train {tr.shape}   test {te.shape}")
    assert len(tr) == 175341 and len(te) == 82332, \
        "row counts do not match the paper's stated 175341 / 82332"

    y_tr = tr["attack_cat"].map(label_to_idx).values.astype(np.int64)
    y_te = te["attack_cat"].map(label_to_idx).values.astype(np.int64)
    if (y_tr < 0).any() or (y_te < 0).any():
        bad = set(tr.loc[y_tr < 0, "attack_cat"]) | set(te.loc[y_te < 0, "attack_cat"])
        raise RuntimeError(f"unmapped attack_cat values: {bad}")

    Xtr = tr.drop(columns=DROP_COLS)
    Xte = te.drop(columns=DROP_COLS)

    # One-hot over the union of train+test categories so both matrices share
    # columns. This aligns the encoding vocabulary only; no label information
    # crosses the split. `state` has two test-only values (ACC, CLO) which
    # would otherwise produce a column mismatch.
    combined = pd.get_dummies(pd.concat([Xtr, Xte], keys=["train", "test"]),
                              columns=CAT_COLS, dtype=np.float32)
    Xtr = combined.loc["train"]
    Xte = combined.loc["test"]

    num_cols = [c for c in Xtr.columns
                if not any(c.startswith(p + "_") for p in CAT_COLS)
                and c not in BINARY]

    # Min-max fit on TRAIN ONLY, as in the NSL-KDD pipeline. Test values
    # outside the training range are left un-clipped and reported.
    lo = Xtr[num_cols].min()
    hi = Xtr[num_cols].max()
    rng = (hi - lo).replace(0, 1.0)
    Xtr[num_cols] = (Xtr[num_cols] - lo) / rng
    Xte[num_cols] = (Xte[num_cols] - lo) / rng

    Xtr = Xtr.astype(np.float32).values
    Xte = Xte.astype(np.float32).values

    os.makedirs(OUT_DIR, exist_ok=True)
    np.save(os.path.join(OUT_DIR, "train_X.npy"), Xtr)
    np.save(os.path.join(OUT_DIR, "train_y.npy"), y_tr)
    np.save(os.path.join(OUT_DIR, "test_X.npy"), Xte)
    np.save(os.path.join(OUT_DIR, "test_y.npy"), y_te)
    with open(os.path.join(OUT_DIR, "meta.pkl"), "wb") as f:
        pickle.dump({"feature_count": Xtr.shape[1],
                     "classes": CLASSES,
                     "class_names": CLASSES,
                     "feature_names": list(combined.columns),
                     "split": "official UNSW_NB15_training-set / testing-set",
                     "note": "Decision 49 — supersedes the Decision 5 "
                             "raw-part-file 70/30 split for paper comparison"},
                    f)

    triv = np.bincount(y_te, minlength=10).max() / len(y_te)
    print(f"  features: {Xtr.shape[1]}  (paper states 204, reachable only with "
          f"srcip/dstip, absent from these files)")
    print(f"  test values outside [0,1]: {int((Xte > 1).sum() + (Xte < 0).sum())} "
          f"of {Xte.size}")
    print(f"  trivial (all-Normal) baseline: {triv:.4f}   "
          f"[our raw-split variant was 0.8735]")
    print("  train class counts:", np.bincount(y_tr, minlength=10).tolist())
    print("  test  class counts:", np.bincount(y_te, minlength=10).tolist())
    print(f"  saved -> {OUT_DIR}")


if __name__ == "__main__":
    main()
