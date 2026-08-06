"""
d_experiment.py — Phase D hypothesis runner.

One entry point for every Phase D experiment. Trains an A3CAD variant (faithful
or reproduction+) on a chosen split and reports the metrics that matter for
this project: weighted accuracy/precision/recall/F1 (what Dong 2024 reports),
the full confusion matrix, macro recall, and — on the shift split — recall on
the unseen-subtype rows specifically.

Splits
------
--split full      train on all of KDDTrain+, evaluate on KDDTest+.
                  This is the REPORTING configuration. Use it only to run an
                  already-chosen configuration once.
--split shiftval  train on the shift-aware training slice, evaluate on the
                  shifted validation set (shift_split.py). This is the
                  SELECTION configuration — use it to choose between
                  hypotheses. It never touches KDDTest+.

Selection metric on shiftval is macro recall (and R2L / unseen recall), not
accuracy: the split is deliberately minority-enriched so its accuracy is not
comparable to KDDTest+ (see shift_split.py).

Examples
--------
  # baseline on the selection split
  python d_experiment.py --split shiftval --resample class --notes "D.2 baseline"

  # H1 inverse-frequency reward
  python d_experiment.py --split shiftval --reward invfreq --notes "D.2 H1"

  # H3 costs no training — evaluate an existing checkpoint
  python d_experiment.py --split shiftval --load <model.pt> --logit_adjust 1.0
"""
import os
import argparse
import pickle
import numpy as np

from ids_env import IDSEnvironment, a3cad_reward
from a3cad import A3CAD
from a3cad_ext import (A3CADExt, make_invfreq_reward, make_asymmetric_reward,
                       logit_adjusted_predict)
import run_logger

BASE     = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE, "data", "processed")
NSL      = os.path.join(DATA_DIR, "nslkdd")
OUT_ROOT = os.path.join(DATA_DIR, "_phaseD")
CLASS_NAMES = ["Normal", "DoS", "Probe", "R2L", "U2R"]
N_CLASSES = 5


def per_class(y, yp, n=N_CLASSES):
    out = {}
    for c in range(n):
        tp = int(((yp == c) & (y == c)).sum())
        fp = int(((yp == c) & (y != c)).sum())
        fn = int(((yp != c) & (y == c)).sum())
        sup = int((y == c).sum())
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f = 2 * p * r / (p + r) if p + r else 0.0
        out[c] = dict(precision=p, recall=r, f1=f, support=sup)
    return out


def summarise(y, yp, label, unseen_mask=None):
    pc = per_class(y, yp)
    tot = len(y)
    acc = float((y == yp).mean())
    prec = sum(v["precision"] * v["support"] for v in pc.values()) / tot
    rec = sum(v["recall"] * v["support"] for v in pc.values()) / tot
    f1 = sum(v["f1"] * v["support"] for v in pc.values()) / tot
    present = [c for c in range(N_CLASSES) if pc[c]["support"] > 0]
    macro_rec = float(np.mean([pc[c]["recall"] for c in present]))

    print(f"\n  === {label} ===")
    print(f"  accuracy {acc:.4f}  precision {prec:.4f}  recall {rec:.4f}  "
          f"F1 {f1:.4f}  MACRO-recall {macro_rec:.4f}")
    print(f"  {'class':<8}{'support':>9}{'recall':>9}{'prec':>8}")
    for c in range(N_CLASSES):
        print(f"  {CLASS_NAMES[c]:<8}{pc[c]['support']:9d}"
              f"{pc[c]['recall']:9.3f}{pc[c]['precision']:8.3f}")
    print("  confusion (rows=true):")
    for i in range(N_CLASSES):
        row = [int(((y == i) & (yp == j)).sum()) for j in range(N_CLASSES)]
        print(f"    {CLASS_NAMES[i]:<8}" + "".join(f"{v:8d}" for v in row))
    if unseen_mask is not None and unseen_mask.any():
        corr = (y == yp)
        print(f"  UNSEEN-subtype rows: {int(unseen_mask.sum())}, "
              f"recall {corr[unseen_mask].mean():.3f}    "
              f"SEEN rows: {int((~unseen_mask).sum())}, "
              f"recall {corr[~unseen_mask].mean():.3f}")
    return dict(accuracy=acc, precision=prec, recall=rec, f1=f1,
                macro_recall=macro_rec, y_pred=yp,
                per_class={CLASS_NAMES[c]: pc[c] for c in pc})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=["full", "shiftval"], default="shiftval")
    p.add_argument("--no_hgso", action="store_true")
    p.add_argument("--reward", choices=["a3cad", "invfreq", "asymmetric"],
                   default="a3cad", help="H1 / H2")
    p.add_argument("--invfreq_power", type=float, default=0.5,
                   help="H1 smoothing exponent; 1.0 collapses training on "
                        "NSL-KDD (1770:1 weight ratio), 0.25-0.5 is the "
                        "usable range")
    p.add_argument("--invfreq_max_ratio", type=float, default=None,
                   help="H1: clip w_max/w_min (U2R is worth only +0.19pp)")
    p.add_argument("--resample", choices=["none", "class", "subtype"],
                   default="none", help="H5")
    p.add_argument("--logit_adjust", type=float, default=None, help="H3 tau")
    p.add_argument("--augment", type=str, default=None,
                   choices=["smote", "svmsmote", "borderline", "adasyn", "ros"],
                   help="H6: synthetic oversampling of the training set before "
                        "training. A RandomForest probe measured +1.7pp acc / "
                        "+2.8pp F1 and R2L recall 0.044->0.126 from SVMSMOTE "
                        "(Decision 50); this tests whether that transfers to "
                        "A3CAD.")
    p.add_argument("--n_epochs", type=int, default=10)
    p.add_argument("--n_workers", type=int, default=12)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--t_max", type=int, default=5)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--load", type=str, default=None,
                   help="evaluate an existing checkpoint instead of training")
    p.add_argument("--tag", type=str, default=None)
    p.add_argument("--notes", type=str, default="")
    args = p.parse_args()

    src = NSL if args.no_hgso else os.path.join(DATA_DIR, "nslkdd_hgso")
    X_all = np.load(os.path.join(src, "train_X.npy"))
    y_all = np.load(os.path.join(src, "train_y.npy"),
                    allow_pickle=True).astype(np.int64)
    subs = np.load(os.path.join(NSL, "train_subtypes.npy"), allow_pickle=True)

    unseen_mask = None
    if args.split == "shiftval":
        with open(os.path.join(DATA_DIR, "_shiftval", "split.pkl"), "rb") as f:
            sp = pickle.load(f)
        tr_i, ev_i = sp["train_idx"], sp["val_idx"]
        X_tr, y_tr, sub_tr = X_all[tr_i], y_all[tr_i], subs[tr_i]
        X_ev, y_ev = X_all[ev_i], y_all[ev_i]
        unseen_mask = sp["val_unseen_mask"]
        eval_name = "SHIFT VALIDATION (selection set — never KDDTest+)"
    else:
        X_tr, y_tr, sub_tr = X_all, y_all, subs
        X_ev = np.load(os.path.join(src, "test_X.npy"))
        y_ev = np.load(os.path.join(NSL, "test_y_fixed.npy"),
                       allow_pickle=True).astype(np.int64)
        te_sub = np.load(os.path.join(NSL, "test_subtypes.npy"),
                         allow_pickle=True)
        unseen_mask = ~np.isin(te_sub, list(set(np.unique(subs))))
        eval_name = "KDDTest+ (REPORTING set)"

    if args.augment:
        from imblearn.over_sampling import (SMOTE, SVMSMOTE, BorderlineSMOTE,
                                            ADASYN, RandomOverSampler)
        sm = {"smote": SMOTE(random_state=args.seed or 0, k_neighbors=5),
              "svmsmote": SVMSMOTE(random_state=args.seed or 0, k_neighbors=5),
              "borderline": BorderlineSMOTE(random_state=args.seed or 0,
                                            k_neighbors=5),
              "adasyn": ADASYN(random_state=args.seed or 0, n_neighbors=5),
              "ros": RandomOverSampler(random_state=args.seed or 0)}[args.augment]
        n_before = len(X_tr)
        # Subtype ids are only meaningful for real rows; synthetic rows get a
        # sentinel so subtype-aware resampling cannot be combined with this.
        X_tr, y_tr = sm.fit_resample(X_tr, y_tr)
        sub_tr = np.concatenate([sub_tr,
                                 np.array(["__synthetic__"] * (len(X_tr) - n_before))])
        print(f"  H6 augmentation [{args.augment}]: {n_before} -> {len(X_tr)} rows")

    counts = np.bincount(y_tr, minlength=N_CLASSES)
    if args.reward == "invfreq":
        reward_fn = make_invfreq_reward(counts, power=args.invfreq_power,
                                        max_ratio=args.invfreq_max_ratio)
        print(f"  H1 inverse-frequency reward weights: "
              f"{np.round(reward_fn.weights, 3).tolist()}")
    elif args.reward == "asymmetric":
        reward_fn = make_asymmetric_reward()
        print("  H2 asymmetric reward: +1 attack / +1 normal / "
              "-1 missed attack / -0.5 false alarm")
    else:
        reward_fn = a3cad_reward

    tag = args.tag or (f"{args.split}_{'nofs' if args.no_hgso else 'hgso'}"
                       f"_{args.reward}_{args.resample}_ep{args.n_epochs}"
                       + (f"_seed{args.seed}" if args.seed is not None else "")
                       + (f"_la{args.logit_adjust}"
                          if args.logit_adjust else ""))
    out_dir = os.path.join(OUT_ROOT, tag)
    os.makedirs(out_dir, exist_ok=True)

    print(f"\n{'='*70}\n  Phase D experiment [{tag}]\n{'='*70}")
    print(f"  train {X_tr.shape}  eval {X_ev.shape}  "
          f"features={'122 (no FS)' if args.no_hgso else '51 (HGSO)'}")
    print(f"  train class counts {counts.tolist()}")

    if args.load:
        model = A3CAD.load(args.load)
    else:
        env = IDSEnvironment(X_tr, y_tr, reward_fn=reward_fn,
                             n_classes=N_CLASSES, shuffle=True, seed=42)
        # group ids for subtype-aware resampling
        uniq = {s: i for i, s in enumerate(np.unique(sub_tr))}
        gids = np.array([uniq[s] for s in sub_tr])
        model = A3CADExt(input_dim=X_tr.shape[1], n_classes=N_CLASSES,
                         lr=args.lr, t_max=args.t_max, n_epochs=args.n_epochs,
                         n_workers=args.n_workers, seed=args.seed,
                         resample=args.resample, group_ids=gids)
        model.fit(env)
        model.save(os.path.join(out_dir, "model.pt"))

    if args.logit_adjust is not None:
        prior = counts / counts.sum()
        yp = logit_adjusted_predict(model, X_ev, prior, tau=args.logit_adjust)
        print(f"  H3 logit adjustment applied, tau={args.logit_adjust}")
    else:
        yp = model.predict(X_ev)

    res = summarise(y_ev, yp, eval_name, unseen_mask=unseen_mask)
    res["confusion"] = np.array(
        [[int(((y_ev == i) & (yp == j)).sum()) for j in range(N_CLASSES)]
         for i in range(N_CLASSES)])

    cfg = dict(split=args.split, use_hgso=not args.no_hgso,
               reward=args.reward, resample=args.resample,
               logit_adjust=args.logit_adjust, n_epochs=args.n_epochs,
               lr=args.lr, t_max=args.t_max, seed=args.seed,
               input_dim=int(X_tr.shape[1]))
    with open(os.path.join(out_dir, "result.pkl"), "wb") as f:
        pickle.dump({"config": cfg, "results": res, "notes": args.notes}, f)

    run_logger.log_run(dataset="nslkdd", model="a3cad", config=cfg,
                       results=res, variant=f"phaseD_{tag}",
                       notes=(args.notes or "") +
                             (" [SELECTION split — not a KDDTest+ number]"
                              if args.split == "shiftval" else ""),
                       model_src_path=os.path.join(out_dir, "model.pt")
                       if not args.load else None,
                       history=getattr(model, "history", None))
    print(f"\n  Saved -> {out_dir}")


if __name__ == "__main__":
    main()
