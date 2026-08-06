"""
select_experiment.py — runner for the two deep-dive implementation questions
(Decisions 51 and 52).

Separate from d_experiment.py deliberately: that module was executing a batch
when this was written, and editing an imported file mid-batch would change the
behaviour of runs that had not started yet.

  --action_select sample   test multinomial action selection instead of argmax
  --critic_coef 0.5        test Mnih 2016's value-loss weight instead of 1.0

Defaults reproduce a3cad.py exactly (greedy, 1.0).

Example:
    python select_experiment.py --action_select sample --seed 1
"""
import os
import argparse
import pickle
import numpy as np

from ids_env import IDSEnvironment, a3cad_reward
from a3cad_select import A3CADSelect
import run_logger

BASE     = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE, "data", "processed")
NSL      = os.path.join(DATA_DIR, "nslkdd")
OUT_ROOT = os.path.join(DATA_DIR, "_phaseG")
CLASS_NAMES = ["Normal", "DoS", "Probe", "R2L", "U2R"]
N_CLASSES = 5


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--action_select", choices=["greedy", "sample"],
                   default="greedy")
    p.add_argument("--critic_coef", type=float, default=1.0)
    p.add_argument("--rollout_eval", action="store_true",
                   help="Audit finding A-1: run the action-selection forward "
                        "pass in eval() mode so dropout does not desynchronise "
                        "action selection from the log-probability and value "
                        "used in the loss.")
    p.add_argument("--step_weight", choices=["window", "global"],
                   default="window",
                   help="Audit finding B-2: how to read n_t in Eq. 2's "
                        "log(n_t+1) critic weight. 'window' is our original "
                        "reading (index within the t_max window, resets every "
                        "5 steps); 'global' treats n_t as the global update "
                        "counter. The paper says only 'the number of steps "
                        "per iteration'.")
    p.add_argument("--resample", choices=["none", "class", "subtype"],
                   default="none")
    p.add_argument("--no_hgso", action="store_true")
    p.add_argument("--hgso_variant", type=str, default=None)
    p.add_argument("--n_epochs", type=int, default=10)
    p.add_argument("--n_workers", type=int, default=12)
    p.add_argument("--t_max", type=int, default=5)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--tag", type=str, default=None)
    p.add_argument("--notes", type=str, default="")
    args = p.parse_args()

    if args.no_hgso:
        src = NSL
    elif args.hgso_variant:
        src = os.path.join(DATA_DIR, f"nslkdd_hgso_{args.hgso_variant}")
    else:
        src = os.path.join(DATA_DIR, "nslkdd_hgso")

    X_tr = np.load(os.path.join(src, "train_X.npy"))
    y_tr = np.load(os.path.join(src, "train_y.npy"),
                   allow_pickle=True).astype(np.int64)
    X_te = np.load(os.path.join(src, "test_X.npy"))
    y_te = np.load(os.path.join(NSL, "test_y_fixed.npy"),
                   allow_pickle=True).astype(np.int64)
    subs = np.load(os.path.join(NSL, "train_subtypes.npy"), allow_pickle=True)

    tag = args.tag or (f"sel_{args.action_select}_cc{args.critic_coef}"
                       + ("_evalroll" if args.rollout_eval else "")
                       + ("_globalstep" if args.step_weight == "global" else "")
                       + f"_{args.resample}"
                       + (f"_seed{args.seed}" if args.seed is not None else ""))
    out_dir = os.path.join(OUT_ROOT, tag)
    os.makedirs(out_dir, exist_ok=True)

    print(f"\n{'='*70}\n  Phase G select experiment [{tag}]\n{'='*70}")
    print(f"  train {X_tr.shape}  test {X_te.shape}")
    print(f"  action_select={args.action_select}  critic_coef={args.critic_coef}")

    env = IDSEnvironment(X_tr, y_tr, reward_fn=a3cad_reward,
                         n_classes=N_CLASSES, shuffle=True, seed=42)
    uniq = {s: i for i, s in enumerate(np.unique(subs))}
    gids = np.array([uniq[s] for s in subs])

    model = A3CADSelect(input_dim=X_tr.shape[1], n_classes=N_CLASSES,
                        lr=args.lr, t_max=args.t_max, n_epochs=args.n_epochs,
                        n_workers=args.n_workers, seed=args.seed,
                        action_select=args.action_select,
                        critic_coef=args.critic_coef,
                        rollout_eval=args.rollout_eval,
                        step_weight=args.step_weight,
                        resample=args.resample, group_ids=gids)
    model.fit(env)
    model.save(os.path.join(out_dir, "model.pt"))

    res = model.score(X_te, y_te)
    rec = [float(((res["y_pred"] == c) & (y_te == c)).sum()
                 / max(1, (y_te == c).sum())) for c in range(N_CLASSES)]
    print(f"\n  Accuracy {res['accuracy']:.4f}  F1 {res['f1']:.4f}")
    print("  recall " + "/".join(f"{v:.3f}" for v in rec))
    print(f"  classes predicted: {len(np.unique(res['y_pred']))} of {N_CLASSES}")

    cfg = dict(action_select=args.action_select, critic_coef=args.critic_coef,
               rollout_eval=args.rollout_eval, step_weight=args.step_weight,
               resample=args.resample, n_epochs=args.n_epochs, lr=args.lr,
               t_max=args.t_max, seed=args.seed,
               input_dim=int(X_tr.shape[1]),
               hgso_variant=args.hgso_variant, use_hgso=not args.no_hgso)
    with open(os.path.join(out_dir, "result.pkl"), "wb") as f:
        pickle.dump({"config": cfg, "results": res, "notes": args.notes}, f)
    run_logger.log_run(dataset="nslkdd", model="a3cad", config=cfg,
                       results=res, variant=f"phaseG_{tag}", notes=args.notes,
                       model_src_path=os.path.join(out_dir, "model.pt"),
                       history=getattr(model, "history", None))
    print(f"  Saved -> {out_dir}")


if __name__ == "__main__":
    main()
