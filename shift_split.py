"""
shift_split.py — build a DISTRIBUTION-SHIFTED validation split from KDDTrain+.

Why this exists (Phase C.9 result). A plain stratified hold-out of the training
set cannot validate any technique aimed at NSL-KDD's train/test gap: in-
distribution the model already scores 97-99% and R2L recall is 0.68-0.96, so
the failure mode being fixed simply is not present, and the C.9 check
"falsified" a rule that demonstrably helps on the real test set.

This split reproduces the two regimes that actually make KDDTest+ hard
(Decisions 41-42), using only training data:

  REGIME A — frequency inversion (the dominant R2L failure).
    In KDDTrain+, 89% of R2L is `warezclient`, which appears ZERO times in
    KDDTest+; meanwhile `guess_passwd` (53 train / 1231 test) and
    `warezmaster` (20 / 944) dominate the test set. Measured per-subtype
    recall on the real test set: guess_passwd 0.038, warezmaster 0.504.
    Mirrored here by excluding `warezclient` from validation and drawing
    validation R2L from the rare subtypes, while training keeps warezclient.

  REGIME B — unseen subtypes.
    KDDTest+ has 17 subtypes absent from training (3,750 rows, our recall on
    them 0.402 vs 0.878 on seen ones). Mirrored by removing whole subtypes
    from the training side and placing them only in validation.

HELD-OUT-ENTIRELY subtypes (present in validation, absent from training):
    DoS   : back (956), pod (201)
    Probe : nmap (1493)
    U2R   : rootkit (10)

WHAT THIS SPLIT IS AND IS NOT
    It is a RANKING tool for choosing between hypotheses on minority-class and
    unseen-subtype recall. It is NOT an estimator of KDDTest+ accuracy: only
    105 non-warezclient R2L rows exist in all of KDDTrain+, so a validation set
    with KDDTest+'s 13% R2L share would have to be ~390 rows total. The split
    is therefore deliberately R2L/unseen-enriched, and the selection metrics
    are macro-recall, R2L recall and unseen-subtype recall — not overall
    accuracy, which is not comparable to the test set's.

Models trained here are never the reported models. Final numbers always come
from training on the full KDDTrain+ and evaluating once on KDDTest+.

Output: data/processed/_shiftval/split.pkl  (indices + provenance)

Run from the project root:
    python shift_split.py
"""
import os
import pickle
import numpy as np

BASE     = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE, "data", "processed")
NSL      = os.path.join(DATA_DIR, "nslkdd")
OUT_DIR  = os.path.join(DATA_DIR, "_shiftval")

SEED = 42
CLASS_NAMES = ["Normal", "DoS", "Probe", "R2L", "U2R"]

# Subtypes removed from training entirely and placed only in validation.
HELD_OUT_SUBTYPES = ["back", "pod", "nmap", "rootkit"]

# R2L subtypes that go (partly) to validation. warezclient is deliberately
# EXCLUDED from validation to mirror its total absence from KDDTest+.
R2L_VAL_SPLIT = {          # subtype: fraction of its rows sent to validation
    "guess_passwd": 0.5,
    "warezmaster":  0.5,
    "imap":         0.5,
    "ftp_write":    0.5,
    "multihop":     0.5,
    "phf":          0.5,
    "spy":          0.5,
}

N_VAL_NORMAL   = 2000      # sampled from the 67,343 training Normal rows
N_VAL_DOS_SEEN = 500       # seen-subtype DoS, to keep both regimes present
N_VAL_PRB_SEEN = 300
N_VAL_U2R_SEEN = 5


def main():
    y   = np.load(os.path.join(NSL, "train_y.npy"), allow_pickle=True).astype(np.int64)
    sub = np.load(os.path.join(NSL, "train_subtypes.npy"), allow_pickle=True)
    rng = np.random.default_rng(SEED)

    n = len(y)
    val = np.zeros(n, dtype=bool)      # -> validation
    drop = np.zeros(n, dtype=bool)     # -> excluded from training (held-out subtypes)

    # REGIME B: whole subtypes held out of training.
    for s in HELD_OUT_SUBTYPES:
        m = sub == s
        val[m] = True
        drop[m] = True

    # REGIME A: rare R2L subtypes split between train and validation;
    # warezclient stays wholly in training.
    for s, frac in R2L_VAL_SPLIT.items():
        idx = np.flatnonzero(sub == s)
        if len(idx) == 0:
            continue
        rng.shuffle(idx)
        k = max(1, int(round(frac * len(idx))))
        k = min(k, len(idx) - 1) if len(idx) > 1 else len(idx)
        val[idx[:k]] = True

    # Seen-subtype filler so validation contains both regimes, not only novelty.
    def take(mask, k):
        idx = np.flatnonzero(mask & ~val & ~drop)
        if len(idx) == 0 or k <= 0:
            return
        rng.shuffle(idx)
        val[idx[:min(k, len(idx))]] = True

    take(y == 0, N_VAL_NORMAL)
    take((y == 1) & ~np.isin(sub, HELD_OUT_SUBTYPES), N_VAL_DOS_SEEN)
    take((y == 2) & ~np.isin(sub, HELD_OUT_SUBTYPES), N_VAL_PRB_SEEN)
    take((y == 4) & ~np.isin(sub, HELD_OUT_SUBTYPES), N_VAL_U2R_SEEN)

    val_idx   = np.flatnonzero(val)
    train_idx = np.flatnonzero(~val & ~drop)

    assert len(np.intersect1d(val_idx, train_idx)) == 0

    train_subs = set(np.unique(sub[train_idx]))
    unseen_mask_val = ~np.isin(sub[val_idx], list(train_subs))

    os.makedirs(OUT_DIR, exist_ok=True)
    payload = {
        "train_idx": train_idx,
        "val_idx": val_idx,
        "seed": SEED,
        "held_out_subtypes": HELD_OUT_SUBTYPES,
        "r2l_val_split": R2L_VAL_SPLIT,
        "val_unseen_mask": unseen_mask_val,
        "val_subtypes": sub[val_idx],
        "purpose": ("ranking tool for minority/unseen recall under simulated "
                    "train->test shift; NOT a KDDTest+ accuracy estimator"),
    }
    with open(os.path.join(OUT_DIR, "split.pkl"), "wb") as f:
        pickle.dump(payload, f)

    print(f"  Training rows : {len(train_idx)}  "
          f"(excluded {int(drop.sum())} rows of held-out subtypes)")
    print(f"  Validation    : {len(val_idx)}")
    print()
    print(f"  {'class':<8}{'train':>8}{'val':>8}   val subtypes")
    for c in range(5):
        tm, vm = (y[train_idx] == c), (y[val_idx] == c)
        subs = sorted(set(sub[val_idx][vm]))
        print(f"  {CLASS_NAMES[c]:<8}{int(tm.sum()):8d}{int(vm.sum()):8d}   "
              f"{', '.join(subs) if subs else '-'}")
    print()
    print(f"  Validation rows whose subtype is UNSEEN in this training split: "
          f"{int(unseen_mask_val.sum())} ({unseen_mask_val.mean()*100:.1f}%)")
    print(f"  R2L in training : "
          f"{int((y[train_idx] == 3).sum())} rows, "
          f"{int((sub[train_idx] == 'warezclient').sum())} of them warezclient "
          f"(absent from validation, mirroring its absence from KDDTest+)")
    print(f"  Saved -> {os.path.join(OUT_DIR, 'split.pkl')}")


if __name__ == "__main__":
    main()
