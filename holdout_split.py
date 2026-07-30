"""
holdout_split.py — carve a stratified 90/10 hold-out from the NSL-KDD TRAINING
set, for validating ensemble/decision rules without touching KDDTest+.

Methodology precedent: the existing lr x t_max A3CAD sweep used a "10% train
hold-out, test untouched during selection" protocol (INTERNSHIP_PROGRESS.md,
A3CAD NSL-KDD conclusion 2026-07-14). This reuses that same protocol rather
than inventing a new split methodology.

Only INDICES are saved. The preprocessed (122-feature), HGSO seed-42
(51-feature) and HGSO seed-123 (51-feature) training arrays are all row-aligned
(verified: identical train_y across all three), so a single index split applies
to every feature variant.

Output: data/processed/_holdout90/split_idx.pkl
    {"train_idx", "val_idx", "seed", "method", "class_counts_train",
     "class_counts_val"}

Run from the project root:
    python holdout_split.py
"""
import os
import pickle
import numpy as np

BASE     = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE, "data", "processed")
OUT_DIR  = os.path.join(DATA_DIR, "_holdout90")

SEED     = 42
VAL_FRAC = 0.10


def main():
    y_nofs = np.load(os.path.join(DATA_DIR, "nslkdd", "train_y.npy"),
                     allow_pickle=True)
    y_hgso = np.load(os.path.join(DATA_DIR, "nslkdd_hgso", "train_y.npy"),
                     allow_pickle=True)
    y_s123 = np.load(os.path.join(DATA_DIR, "nslkdd_hgso_seed123", "train_y.npy"),
                     allow_pickle=True)

    # Hard requirement for a single shared index split: the feature variants
    # must be row-aligned. Fail loudly rather than silently mis-slicing.
    if not (np.array_equal(y_nofs, y_hgso) and np.array_equal(y_nofs, y_s123)):
        raise RuntimeError(
            "train_y differs between feature variants — the arrays are not "
            "row-aligned, so one index split cannot be shared across them."
        )

    y = y_nofs.astype(np.int64)
    n = len(y)
    rng = np.random.default_rng(SEED)

    train_idx, val_idx = [], []
    for c in np.unique(y):
        idx_c = np.flatnonzero(y == c)
        rng.shuffle(idx_c)
        n_val = int(round(VAL_FRAC * len(idx_c)))
        # Guarantee at least one validation sample per class even for U2R
        # (52 training samples total -> 5 in the slice).
        n_val = max(1, min(n_val, len(idx_c) - 1))
        val_idx.append(idx_c[:n_val])
        train_idx.append(idx_c[n_val:])

    train_idx = np.sort(np.concatenate(train_idx))
    val_idx   = np.sort(np.concatenate(val_idx))

    assert len(train_idx) + len(val_idx) == n
    assert len(np.intersect1d(train_idx, val_idx)) == 0

    cc_train = {int(c): int((y[train_idx] == c).sum()) for c in np.unique(y)}
    cc_val   = {int(c): int((y[val_idx]   == c).sum()) for c in np.unique(y)}

    os.makedirs(OUT_DIR, exist_ok=True)
    out_path = os.path.join(OUT_DIR, "split_idx.pkl")
    with open(out_path, "wb") as f:
        pickle.dump({
            "train_idx": train_idx,
            "val_idx": val_idx,
            "seed": SEED,
            "method": f"stratified {int((1-VAL_FRAC)*100)}/{int(VAL_FRAC*100)} "
                      f"split of NSL-KDD train, per-class shuffle, seed {SEED}",
            "class_counts_train": cc_train,
            "class_counts_val": cc_val,
        }, f)

    print(f"  Total training rows : {n}")
    print(f"  90% train slice     : {len(train_idx)}")
    print(f"  10% validation slice: {len(val_idx)}")
    print(f"  Class counts (train): {cc_train}")
    print(f"  Class counts (val)  : {cc_val}")
    print(f"  Saved -> {out_path}")
    print()
    print("  NOTE: U2R has only 52 training samples total, so the validation")
    print("  slice holds ~5 of them. Any rule validated on U2R here rests on a")
    print("  handful of samples — treat U2R conclusions as indicative only.")


if __name__ == "__main__":
    main()
