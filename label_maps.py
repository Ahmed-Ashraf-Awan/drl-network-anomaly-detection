"""
label_maps.py — regenerate NSL-KDD label vectors under each subtype→class
convention, and export the raw subtype strings for per-subtype analysis.

Background (Decision 43). `preprocessing.py` mapped `ps` to R2L; `ps` is a
privilege-escalation attack and is U2R in the canonical KDD taxonomy — a bug,
15 test rows. Separately `httptunnel` (133 test rows) was mapped to R2L, while
the most common NSL-KDD convention places it in U2R, giving the widely-quoted
KDDTest+ counts R2L 2,754 / U2R 200 that most published per-class numbers use.

Both subtypes appear ONLY in the test set, so `train_y.npy` is byte-identical
under every convention and is not rewritten here. Only the test labels differ.

This does **not** overwrite `test_y.npy`. Historical results stay exactly
reproducible against the array they were scored on; the corrected vectors are
written alongside as new files and selected explicitly by `paper_compare.py`.

Outputs (into data/processed/nslkdd/, and the label vectors also into each
nslkdd_hgso* variant dir, which is row-aligned with it):
    test_y_fixed.npy      — `ps` corrected to U2R          (R2L 2887 / U2R  67)
    test_y_canonical.npy  — `ps` + `httptunnel` to U2R     (R2L 2754 / U2R 200)
    test_subtypes.npy     — raw subtype string per test row
    train_subtypes.npy    — raw subtype string per train row
    subtype_meta.pkl      — seen/unseen sets and per-subtype counts

Run from the project root:
    python label_maps.py
"""
import os
import pickle
import numpy as np
import pandas as pd

BASE      = os.path.dirname(os.path.abspath(__file__))
DATA_DIR  = os.path.join(BASE, "data", "processed")
RAW_DIR   = os.path.join(BASE, "data", "nsl-kdd")
SUBTYPE_COL = 41          # 0-indexed: the attack-name column in the raw files

from preprocessing import NSL_LABEL_MAP, NSL_LABEL_MAP_CANONICAL

CLASS_NAMES = ["Normal", "DoS", "Probe", "R2L", "U2R"]


def _load_raw(name):
    df = pd.read_csv(os.path.join(RAW_DIR, name), header=None)
    return df[SUBTYPE_COL].str.lower().values


def main():
    tr_sub = _load_raw("KDDTrain+.txt")
    te_sub = _load_raw("KDDTest+.txt")

    nslkdd_dir = os.path.join(DATA_DIR, "nslkdd")
    y_te_legacy = np.load(os.path.join(nslkdd_dir, "test_y.npy"),
                          allow_pickle=True).astype(np.int64)
    y_tr = np.load(os.path.join(nslkdd_dir, "train_y.npy"),
                   allow_pickle=True).astype(np.int64)

    if len(te_sub) != len(y_te_legacy) or len(tr_sub) != len(y_tr):
        raise RuntimeError("Raw file row count does not match the processed "
                           "arrays — row order cannot be assumed.")

    y_fixed = np.array([NSL_LABEL_MAP[s] for s in te_sub], dtype=np.int64)
    y_canon = np.array([NSL_LABEL_MAP_CANONICAL[s] for s in te_sub],
                       dtype=np.int64)

    # Sanity: training labels must be identical under every convention, since
    # the two contested subtypes are test-only. Fail loudly if not.
    y_tr_fixed = np.array([NSL_LABEL_MAP[s] for s in tr_sub], dtype=np.int64)
    if not np.array_equal(y_tr, y_tr_fixed):
        raise RuntimeError("train_y changed under the corrected map — the "
                           "contested subtypes are not test-only after all.")

    seen = set(np.unique(tr_sub))
    unseen_mask = ~np.isin(te_sub, list(seen))

    np.save(os.path.join(nslkdd_dir, "test_y_fixed.npy"), y_fixed)
    np.save(os.path.join(nslkdd_dir, "test_y_canonical.npy"), y_canon)
    np.save(os.path.join(nslkdd_dir, "test_subtypes.npy"), te_sub)
    np.save(os.path.join(nslkdd_dir, "train_subtypes.npy"), tr_sub)

    with open(os.path.join(nslkdd_dir, "subtype_meta.pkl"), "wb") as f:
        pickle.dump({
            "seen_subtypes": sorted(seen),
            "unseen_in_test": sorted(set(np.unique(te_sub)) - seen),
            "train_counts": pd.Series(tr_sub).value_counts().to_dict(),
            "test_counts": pd.Series(te_sub).value_counts().to_dict(),
            "unseen_mask": unseen_mask,
        }, f)

    # Mirror the label vectors into the row-aligned HGSO variant dirs so any
    # script reading from those can use the same conventions.
    import glob
    for d in glob.glob(os.path.join(DATA_DIR, "nslkdd_hgso*")):
        if not os.path.isdir(d):
            continue
        y_there = np.load(os.path.join(d, "test_y.npy"), allow_pickle=True)
        if len(y_there) != len(y_fixed):
            print(f"  [skip] {os.path.basename(d)}: row count differs")
            continue
        np.save(os.path.join(d, "test_y_fixed.npy"), y_fixed)
        np.save(os.path.join(d, "test_y_canonical.npy"), y_canon)

    def counts(y):
        return {CLASS_NAMES[c]: int((y == c).sum()) for c in range(5)}

    print("  KDDTest+ class counts by convention")
    print(f"    legacy (as shipped) : {counts(y_te_legacy)}")
    print(f"    fixed  (ps->U2R)    : {counts(y_fixed)}")
    print(f"    canonical (+httptun): {counts(y_canon)}")
    print(f"    rows changed, legacy->fixed     : {int((y_te_legacy != y_fixed).sum())}")
    print(f"    rows changed, legacy->canonical : {int((y_te_legacy != y_canon).sum())}")
    print()
    print(f"  Train subtypes: {len(seen)}   Test subtypes: {len(set(np.unique(te_sub)))}")
    print(f"  Test rows whose subtype is UNSEEN in training: "
          f"{int(unseen_mask.sum())} ({unseen_mask.mean()*100:.1f}%)")
    print(f"  Saved -> {nslkdd_dir}")


if __name__ == "__main__":
    main()
