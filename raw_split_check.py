"""
raw_split_check.py -- if we build our own split from the raw UNSW files so we
CAN use srcip/dstip, is the resulting number trustworthy?

The case for doing it is strong (Decision 81): the official partition files
have 45 columns and no IP fields, so the paper's stated one-hot encoding of
srcip/dstip is only possible on the raw part files, and RandomForest reaches
0.9910 there against 0.7547 on the partition -- which is where Dong's
0.9034-0.9251 sits.

But Decision 80 found that 47.9% of the OFFICIAL partition's rows are exact
duplicates of another row. The raw files are that partition's superset. Under a
RANDOM split, duplicated rows land on both sides, so the test set contains rows
the model has literally memorised. That inflates accuracy without any
generalisation, and it would inflate it for the paper exactly as it does for
us.

This measures, before we commit to the protocol:

  1. how much of the raw data is duplicated at all;
  2. under a random 80/20 split, what fraction of TEST rows appear verbatim in
     TRAIN -- i.e. how much of the score is memorisation;
  3. what accuracy survives once those memorised rows are excluded from
     scoring -- the honest number;
  4. whether adding srcip/dstip changes any of the above.

Run:  python raw_split_check.py [--rows 600000] [--jobs 6]
"""
import os
import argparse
import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(BASE, "data", "unsw-nb15")
COL_SRCIP, COL_DSTIP, COL_PROTO, COL_STATE, COL_SERVICE, COL_CAT = 0, 2, 4, 5, 13, 47


def load(rows):
    parts = sorted(f for f in os.listdir(RAW)
                   if f.startswith("UNSW-NB15_") and f.endswith(".csv"))
    frames, n = [], 0
    for f in parts:
        df = pd.read_csv(os.path.join(RAW, f), header=None, low_memory=False)
        frames.append(df)
        n += len(df)
        if n >= rows:
            break
    return pd.concat(frames, ignore_index=True).iloc[:rows]


def build(df, with_ip):
    y = (df[COL_CAT].fillna("Normal").astype(str).str.strip().str.lower()
         .replace({"": "normal"}))
    cats = [COL_PROTO, COL_STATE, COL_SERVICE] + ([COL_SRCIP, COL_DSTIP] if with_ip else [])
    num = [c for c in range(49)
           if c not in (COL_SRCIP, 1, COL_DSTIP, 3, COL_PROTO, COL_STATE,
                        COL_SERVICE, COL_CAT, 48)]
    X = df[num].apply(pd.to_numeric, errors="coerce").fillna(0).to_numpy(np.float32)
    for c in cats:
        X = np.hstack([X, pd.get_dummies(df[c].astype(str)).to_numpy(np.float32)])
    codes, names = pd.factorize(y)
    return X, codes.astype(int), list(names)


def keys(X):
    Q = np.ascontiguousarray(X)
    return Q.view(np.dtype((np.void, Q.dtype.itemsize * Q.shape[1]))).ravel()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=600000)
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    df = load(a.rows)
    print("  raw rows loaded: %s" % f"{len(df):,}")

    for with_ip in (False, True):
        tag = "WITH srcip/dstip" if with_ip else "without IP"
        X, y, names = build(df, with_ip)
        k = keys(X)
        uniq, cnt = np.unique(k, return_counts=True)
        dup_rows = int(cnt[cnt > 1].sum())
        print()
        print("  === %s : %d features ===" % (tag, X.shape[1]))
        print("     %s distinct rows of %s -- %.1f%% of rows are duplicates"
              % (f"{len(uniq):,}", f"{len(y):,}", 100 * dup_rows / len(y)))

        rng = np.random.default_rng(a.seed)
        idx = rng.permutation(len(X))
        cut = int(0.8 * len(X))
        tr, te = idx[:cut], idx[cut:]
        common, itr, ite = np.intersect1d(k[tr], k[te], return_indices=True)
        # np.intersect1d de-duplicates; count every test row whose key is in train.
        in_train = np.isin(k[te], k[tr])
        print("     random 80/20: %s of %s test rows (%.1f%%) appear VERBATIM"
              % (f"{int(in_train.sum()):,}", f"{len(te):,}",
                 100 * in_train.mean()))
        print("                   in the training half -- memorisable, not learned")

        from sklearn.ensemble import RandomForestClassifier
        clf = RandomForestClassifier(n_estimators=200, n_jobs=a.jobs,
                                     random_state=0)
        clf.fit(X[tr], y[tr])
        yp = clf.predict(X[te])
        acc_all = float((yp == y[te]).mean())
        fresh = ~in_train
        acc_fresh = float((yp[fresh] == y[te][fresh]).mean()) if fresh.any() else float("nan")
        acc_mem = float((yp[~fresh] == y[te][~fresh]).mean()) if (~fresh).any() else float("nan")
        triv = float(np.bincount(y[te]).max() / len(te))
        nc = len(np.unique(y))
        rec = [float(((yp == c) & (y[te] == c)).sum() / max(1, (y[te] == c).sum()))
               for c in range(nc)]
        print("     RandomForest accuracy  ALL test rows      %.4f  (trivial %.4f)"
              % (acc_all, triv))
        print("                            rows seen in train %.4f  <- memorised"
              % acc_mem)
        print("                            UNSEEN rows only   %.4f  <- the honest number"
              % acc_fresh)
        print("     macro-recall over %d classes: %.4f" % (nc, float(np.mean(rec))))

    print()
    print("  " + "=" * 68)
    print("  Dong reports 0.9034-0.9251 on UNSW. Compare against the UNSEEN-rows")
    print("  number, not the all-rows number: if a random split of duplicated")
    print("  data is what produces ~0.99, then that protocol rewards memorising")
    print("  repeated flows, and any result on it -- ours or the paper's --")
    print("  measures recall of the training set as much as detection.")


if __name__ == "__main__":
    main()
