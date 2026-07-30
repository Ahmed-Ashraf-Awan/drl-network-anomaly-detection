"""
holdout_ensemble.py — validation-set variant of ensemble_analysis.py.

Same ensemble logic, different data source: predictions come from A3CAD
variants retrained on the 90% slice (holdout_train.py), so the minority-override
rule can be re-derived on the 10% validation slice those models never saw.

Phase C.2 derived the rule by looking at which models had nonzero R2L/U2R
recall on KDDTest+ and then reported the rule's score on that same KDDTest+.
This script separates those two steps:

  STEP A (derive)  — on the 10% validation slice only.
  STEP B (apply)   — the rule, exactly as derived, once on KDDTest+.

Reported side by side:
  * base majority vote vs minority-override, on VALIDATION
  * the same comparison on KDDTest+ using the SAME 90%-trained models
    (an honest end-to-end number: nothing in the pipeline touched KDDTest+)
  * the literal Phase C.2 configuration (full-data models, 7-way vote) for
    reference

Run from the project root, after holdout_train.py has produced its variants:
    python holdout_ensemble.py
"""
import os
import pickle
import numpy as np

from ensemble_analysis import weighted_prf1, accuracy, majority_vote

BASE     = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE, "data", "processed")
HOLD_DIR = os.path.join(DATA_DIR, "_holdout90")

# The four A3CAD variants retrained on the 90% slice. The two balanced ones
# are the rule's override sources; the two faithful ones make the base vote
# non-degenerate (a 2-model "majority" has no majority).
VARIANTS = {
    "a3cad_hgso":       "hgso_ep10",
    "a3cad_nohgso":     "nofs_ep10",
    "a3cad_hgso_bal":   "hgso_balanced_ep10",
    "a3cad_nohgso_bal": "nofs_balanced_ep10",
}
OVERRIDE_SOURCES = ["a3cad_nohgso_bal", "a3cad_hgso_bal"]
MINORITY_CLASSES = (3, 4)   # R2L, U2R
TIE_BREAK = ["a3cad_nohgso_bal", "a3cad_hgso_bal", "a3cad_nohgso", "a3cad_hgso"]


def load_variants():
    out = {}
    for name, tag in VARIANTS.items():
        p = os.path.join(HOLD_DIR, tag, "holdout_result.pkl")
        if not os.path.exists(p):
            print(f"  [missing] {name}: {p}")
            continue
        with open(p, "rb") as f:
            out[name] = pickle.load(f)
    return out


def apply_rule(preds, members, override_sources, minority=MINORITY_CLASSES):
    """Phase C.2's minority-override: majority vote as the base, but defer to
    an override source whenever it calls a minority class."""
    base = majority_vote([(m, preds[m]) for m in members], TIE_BREAK)
    out = base.copy()
    for src in reversed(override_sources):      # earlier sources win ties
        p = preds[src]
        hit = np.isin(p, minority)
        out[hit] = p[hit]
    return base, out


def report(label, y_true, base, override, n_note=""):
    for tag, yp in (("majority-vote base", base), ("minority-override", override)):
        acc = accuracy(y_true, yp)
        _, _, f1, per_class = weighted_prf1(y_true, yp)
        rec = "/".join(f"{per_class[c]:.3f}" for c in range(5))
        print(f"  {label:<28} {tag:<20} acc {acc:.4f}  F1 {f1:.4f}  "
              f"recall(N/DoS/Probe/R2L/U2R) {rec}")
    d_acc = accuracy(y_true, override) - accuracy(y_true, base)
    d_f1  = weighted_prf1(y_true, override)[2] - weighted_prf1(y_true, base)[2]
    verdict = "HELPS" if (d_acc > 0 and d_f1 > 0) else \
              "MIXED" if (d_acc > 0 or d_f1 > 0) else "HURTS"
    print(f"  {'':<28} {'-> override delta':<20} "
          f"acc {d_acc:+.4f}  F1 {d_f1:+.4f}   [{verdict}]{n_note}")
    print()
    return d_acc, d_f1


def main():
    with open(os.path.join(HOLD_DIR, "split_idx.pkl"), "rb") as f:
        split = pickle.load(f)

    res = load_variants()
    if len(res) < 3:
        print("\nNot enough retrained variants found — run holdout_train.py first.")
        return

    members = [m for m in VARIANTS if m in res]
    overrides = [m for m in OVERRIDE_SOURCES if m in res]

    y_val = None
    y_te = np.load(os.path.join(DATA_DIR, "nslkdd", "test_y.npy"),
                   allow_pickle=True).astype(np.int64)
    y_all = np.load(os.path.join(DATA_DIR, "nslkdd", "train_y.npy"),
                    allow_pickle=True).astype(np.int64)
    y_val = y_all[split["val_idx"]]

    print("\n" + "=" * 104)
    print("  PER-MODEL (all trained on the 90% slice only)")
    print("=" * 104)
    print(f"  {'model':<20}{'VAL acc':>9}{'VAL F1':>9}   {'val recall N/DoS/Probe/R2L/U2R':<34}"
          f"{'TEST acc':>9}{'TEST F1':>9}")
    for m in members:
        v, t = res[m]["val"], res[m]["test"]
        _, _, vf1, vrec = weighted_prf1(y_val, v["y_pred"])
        rec = "/".join(f"{vrec[c]:.3f}" for c in range(5))
        print(f"  {m:<20}{v['accuracy']:>9.4f}{vf1:>9.4f}   {rec:<34}"
              f"{t['accuracy']:>9.4f}{t['f1']:>9.4f}")

    cc = split["class_counts_val"]
    print(f"\n  Validation slice class counts: {cc}")
    print(f"  R2L n={cc.get(3)}, U2R n={cc.get(4)} — the rule's whole effect rides on "
          f"these {cc.get(3, 0) + cc.get(4, 0)} rows.")

    print("\n" + "=" * 104)
    print("  STEP A — DERIVE the rule on the validation slice (KDDTest+ untouched)")
    print("=" * 104)
    val_preds = {m: res[m]["val"]["y_pred"] for m in members}
    vb, vo = apply_rule(val_preds, members, overrides)
    d_acc, d_f1 = report("VALIDATION (10% slice)", y_val, vb, vo)

    confirmed = d_acc > 0 and d_f1 > 0
    print(f"  Rule confirmed on validation? {'YES' if confirmed else 'NO'}")

    print("\n" + "=" * 104)
    print("  STEP B — APPLY the same rule once to KDDTest+ (same 90%-trained models)")
    print("=" * 104)
    test_preds = {m: res[m]["test"]["y_pred"] for m in members}
    tb, to = apply_rule(test_preds, members, overrides)
    report("KDDTest+ (clean pipeline)", y_te, tb, to)

    print("=" * 104)
    print("  REFERENCE — literal Phase C.2 setting (full-data models, 7-way vote).")
    print("  Shown for comparison only: those models trained on 100% of the")
    print("  training data, so this is NOT a validation of the rule.")
    print("=" * 104)
    try:
        from ensemble_analysis import MODELS as FULL_MODELS
        full = {}
        for name, path in FULL_MODELS.items():
            with open(path, "rb") as f:
                full[name] = pickle.load(f)["y_pred"]
        fm = list(full.keys())
        fov = [m for m in OVERRIDE_SOURCES if m in full]
        fb, fo = apply_rule(full, fm, fov)
        report("KDDTest+ (full-data 7-way)", y_te, fb, fo,
               n_note="  <- test-set-informed, see Phase C.2 caveat")
    except Exception as e:
        print(f"  [skipped] {e}")


if __name__ == "__main__":
    main()
