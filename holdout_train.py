"""
holdout_train.py — train an A3CAD variant on the 90% slice from
holdout_split.py, then cache its predictions on BOTH the 10% validation slice
and the real KDDTest+ set.

Why this exists (Phase C.6): the minority-override ensemble rule reported in
Phase C.2 (0.8013 acc / 0.7933 F1) was designed by inspecting which models had
nonzero R2L/U2R recall on KDDTest+ — the same set the number is reported on.
That is test-set-informed rule selection. To check the rule honestly, the
models it defers to must be retrained WITHOUT the validation data, so the rule
can be re-derived on predictions those models have never seen.

The existing balanced-sampling checkpoints cannot be reused for this: they were
trained on 100% of the training data, so evaluating them on any slice of it is
in-sample, not a validation check.

This does not modify a3cad.py — it drives the A3CAD class directly so the 90%
slice can be injected without changing the shared data-routing paths that every
other experiment depends on.

Run from the project root, e.g.:
    python holdout_train.py --balanced_sampling --n_epochs 10
    python holdout_train.py --balanced_sampling --n_epochs 10 --no_hgso
"""
import os
import argparse
import pickle
import numpy as np

from a3cad import A3CAD
from ids_env import IDSEnvironment, a3cad_reward
import run_logger

BASE      = os.path.dirname(os.path.abspath(__file__))
DATA_DIR  = os.path.join(BASE, "data", "processed")
HOLD_DIR  = os.path.join(DATA_DIR, "_holdout90")
N_CLASSES = 5


def load_split():
    with open(os.path.join(HOLD_DIR, "split_idx.pkl"), "rb") as f:
        return pickle.load(f)


def main():
    p = argparse.ArgumentParser(
        description="Train A3CAD on the 90% hold-out slice and cache "
                    "validation + KDDTest+ predictions")
    p.add_argument("--no_hgso", action="store_true",
                   help="Use full 122 preprocessed features instead of HGSO")
    p.add_argument("--balanced_sampling", action="store_true",
                   help="REPRODUCTION+: class-balanced per-epoch resampling")
    p.add_argument("--hgso_variant", type=str, default=None,
                   help="Alternate HGSO restart, e.g. 'seed123'")
    p.add_argument("--n_epochs", type=int, default=10)
    p.add_argument("--n_workers", type=int, default=12)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--t_max", type=int, default=5)
    p.add_argument("--notes", type=str, default="")
    args = p.parse_args()

    use_hgso = not args.no_hgso
    if use_hgso:
        suffix = f"_hgso_{args.hgso_variant}" if args.hgso_variant else "_hgso"
    else:
        suffix = ""
    src_dir = os.path.join(DATA_DIR, f"nslkdd{suffix}")

    tag = ("hgso" if use_hgso else "nofs")
    if use_hgso and args.hgso_variant:
        tag += f"_{args.hgso_variant}"
    if args.balanced_sampling:
        tag += "_balanced"
    tag += f"_ep{args.n_epochs}"

    split     = load_split()
    train_idx = split["train_idx"]
    val_idx   = split["val_idx"]

    X_all = np.load(os.path.join(src_dir, "train_X.npy"))
    y_all = np.load(os.path.join(src_dir, "train_y.npy"), allow_pickle=True)
    X_tr,  y_tr  = X_all[train_idx], y_all[train_idx].astype(np.int64)
    X_val, y_val = X_all[val_idx],   y_all[val_idx].astype(np.int64)

    # Real KDDTest+ — never used for any selection here, only for the single
    # final application of the already-confirmed rule.
    X_te = np.load(os.path.join(src_dir, "test_X.npy"))
    y_te = np.load(os.path.join(src_dir, "test_y.npy"),
                   allow_pickle=True).astype(np.int64)

    print(f"\n{'='*64}")
    print(f"  A3CAD hold-out run [{tag}]")
    print(f"{'='*64}")
    print(f"  Source arrays : {os.path.basename(src_dir)}")
    print(f"  Train (90%)   : {X_tr.shape}")
    print(f"  Val   (10%)   : {X_val.shape}  "
          f"class counts {split['class_counts_val']}")
    print(f"  KDDTest+      : {X_te.shape}")
    print(f"  balanced_sampling={args.balanced_sampling}  "
          f"epochs={args.n_epochs}  workers={args.n_workers}")

    train_env = IDSEnvironment(X_tr, y_tr, reward_fn=a3cad_reward,
                               n_classes=N_CLASSES, shuffle=True, seed=42)

    model = A3CAD(input_dim=X_tr.shape[1], n_classes=N_CLASSES,
                  lr=args.lr, t_max=args.t_max,
                  n_epochs=args.n_epochs, n_workers=args.n_workers,
                  balanced_sampling=args.balanced_sampling)
    model.fit(train_env)

    out_dir = os.path.join(HOLD_DIR, tag)
    os.makedirs(out_dir, exist_ok=True)
    model_path = os.path.join(out_dir, "a3cad_model.pt")
    model.save(model_path)

    print("  Evaluating on the 10% validation slice...")
    val_res = model.score(X_val, y_val)
    print("  Evaluating on KDDTest+ (cached, not used for rule selection)...")
    test_res = model.score(X_te, y_te)

    print(f"\n  Validation slice : acc {val_res['accuracy']:.4f}  "
          f"F1 {val_res['f1']:.4f}")
    print(f"  KDDTest+         : acc {test_res['accuracy']:.4f}  "
          f"F1 {test_res['f1']:.4f}")

    payload = {
        "tag": tag,
        "val": val_res,
        "test": test_res,
        "val_idx": val_idx,
        "config": {
            "use_hgso": use_hgso, "hgso_variant": args.hgso_variant,
            "balanced_sampling": args.balanced_sampling,
            "n_epochs": args.n_epochs, "lr": args.lr, "t_max": args.t_max,
            "n_workers": args.n_workers, "trained_on": "90% stratified slice",
        },
        "notes": args.notes,
    }
    res_path = os.path.join(out_dir, "holdout_result.pkl")
    with open(res_path, "wb") as f:
        pickle.dump(payload, f)
    print(f"  Saved -> {res_path}")

    # Log under the run-logging contract. Metrics logged are the VALIDATION
    # ones (this run's purpose); the KDDTest+ numbers live in the snapshot
    # pickle and are not comparable to full-data runs anyway, since this model
    # saw only 90% of the training data.
    run_config = dict(payload["config"])
    run_config["input_dim"] = int(X_tr.shape[1])
    run_logger.log_run(
        dataset="nslkdd", model="a3cad", config=run_config, results=val_res,
        variant=f"holdout90_{tag}",
        notes=(args.notes or "") + " [metrics are on the 10% validation slice, "
              "not KDDTest+; model trained on the 90% slice only]",
        model_src_path=model_path,
        history=getattr(model, "history", None),
    )


if __name__ == "__main__":
    main()
