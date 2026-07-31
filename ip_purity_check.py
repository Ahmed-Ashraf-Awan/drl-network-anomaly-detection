"""
ip_purity_check.py -- is the "98.3% pure (srcip, dstip) label oracle" real, or
an artefact of not adjusting for the base rate?

Why this exists. This project claimed, in the report and in three other
documents, that UNSW-NB15's address pair "predicts the attack class with 98.3%
purity", and used that to argue the paper's UNSW result rests on a label
oracle. The claim was never base-rate adjusted. When `ip_feature_test.py` was
finally run, an IP-only classifier scored 0.9797 -- against a trivial
majority-class baseline of 0.9630 on the same rows. 98% purity is close to
what predicting "Normal" for everything already achieves.

This script quantifies that properly:

  * purity of the address pair vs the base rate it must beat;
  * Cramer's V and normalised mutual information, which ARE base-rate adjusted;
  * how much of the ATTACK signal the address pair recovers, measured only on
    non-Normal rows, where a genuine oracle would show up and a base-rate
    artefact would not.

Run:  python ip_purity_check.py [--rows N]
"""
import os
import argparse
import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(BASE, "data", "unsw-nb15")
COL_SRCIP, COL_DSTIP, COL_ATTACK_CAT = 0, 2, 47


def load(rows):
    parts = sorted(f for f in os.listdir(RAW)
                   if f.startswith("UNSW-NB15_") and f.endswith(".csv")
                   and "features" not in f.lower() and "LIST" not in f)
    frames, n = [], 0
    for f in parts:
        df = pd.read_csv(os.path.join(RAW, f), header=None, low_memory=False,
                         usecols=[COL_SRCIP, COL_DSTIP, COL_ATTACK_CAT])
        frames.append(df)
        n += len(df)
        if n >= rows:
            break
    df = pd.concat(frames, ignore_index=True).iloc[:rows]
    df.columns = ["srcip", "dstip", "attack_cat"]
    df["attack_cat"] = (df["attack_cat"].fillna("Normal").astype(str)
                        .str.strip().str.lower().replace({"": "normal"}))
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=600000)
    a = ap.parse_args()

    df = load(a.rows)
    y = df["attack_cat"].values
    pair = df["srcip"].astype(str) + "|" + df["dstip"].astype(str)

    base = pd.Series(y).value_counts(normalize=True)
    print("  rows %s   classes %d   unique pairs %d"
          % (f"{len(df):,}", base.size, pair.nunique()))
    print("  base rate of the majority class ('%s'): %.4f"
          % (base.index[0], base.iloc[0]))
    print()

    # ---- purity, and the base rate it has to beat -------------------------
    grp = pd.crosstab(pair, y)
    purity = grp.max(axis=1).sum() / grp.values.sum()
    print("  A. Purity of the (srcip, dstip) pair")
    print("     weighted purity          %.4f" % purity)
    print("     majority-class base rate %.4f" % base.iloc[0])
    print("     lift over base rate      %+.2f pp" % ((purity - base.iloc[0]) * 100))
    print("     -> purity is nearly uninformative when one class holds %.1f%%"
          % (base.iloc[0] * 100))
    print()

    # ---- base-rate-adjusted association measures --------------------------
    obs = grp.values.astype(float)
    n = obs.sum()
    exp = obs.sum(1, keepdims=True) @ obs.sum(0, keepdims=True) / n
    chi2 = ((obs - exp) ** 2 / np.maximum(exp, 1e-12)).sum()
    v = float(np.sqrt(chi2 / (n * (min(obs.shape) - 1))))

    def ent(p):
        p = p[p > 0]
        return float(-(p * np.log(p)).sum())

    hy = ent(obs.sum(0) / n)
    hyx = float(sum(obs[i].sum() / n * ent(obs[i] / max(obs[i].sum(), 1e-12))
                    for i in range(obs.shape[0])))
    nmi = (hy - hyx) / hy if hy > 0 else 0.0
    print("  B. Base-rate-adjusted association (pair vs class)")
    print("     Cramer's V                    %.4f" % v)
    print("     normalised mutual information %.4f" % nmi)
    print("     (0 = pair says nothing about the class, 1 = pair determines it)")
    print()

    # ---- the decisive view: attacks only ----------------------------------
    # A genuine oracle identifies WHICH ATTACK. Restricting to non-Normal rows
    # removes the majority class entirely, so nothing here can be a base-rate
    # artefact.
    m = y != "normal"
    ya, pa = y[m], pair[m]
    ga = pd.crosstab(pa, ya)
    pur_a = ga.max(axis=1).sum() / ga.values.sum()
    base_a = pd.Series(ya).value_counts(normalize=True).iloc[0]
    print("  C. Attacks only (%s rows, %.1f%% of the sample) -- the decisive view"
          % (f"{int(m.sum()):,}", m.mean() * 100))
    print("     weighted purity          %.4f" % pur_a)
    print("     majority-attack base rate %.4f" % base_a)
    print("     lift over base rate      %+.2f pp" % ((pur_a - base_a) * 100))
    print()
    print("  Read C, not A. If the address pair were the label oracle this")
    print("  project claimed, it would separate the attack classes from each")
    print("  other -- not merely reflect that most traffic is normal.")


if __name__ == "__main__":
    main()
