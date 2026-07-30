"""
a3cad_sweep.py -- Validation-based sweep over A3CAD's UNSTATED hyperparameters.

Dong 2024 does not state lr, t_max, or beta for A3CAD. This script selects
them properly: train on 90% of the training set, evaluate each config on the
held-out 10% (validation), and only the winning config is later run once on
the real test set via a3cad.py. The test set is never touched here.

Honest limitation (report this): the validation slice follows the TRAINING
distribution; NSL-KDD's test set is deliberately shifted, so validation
ranking may not perfectly transfer.

Usage:
    python a3cad_sweep.py --dataset nslkdd
    python a3cad_sweep.py --dataset nslkdd --no_hgso
    python a3cad_sweep.py --dataset nslkdd --lrs 1e-3 5e-4 --t_maxs 5 32
"""

import os
import time
import pickle
import argparse
from sklearn.model_selection import train_test_split

from ids_env import make_env, IDSEnvironment
from a3cad import A3CAD

DATA_DIR = os.path.join(os.path.dirname(__file__), "data", "processed")


def main():
    parser = argparse.ArgumentParser(description="A3CAD hyperparameter sweep "
                                                 "(validation-based, no test peeking)")
    parser.add_argument("--dataset", choices=["nslkdd", "unsw", "awid"],
                        default="nslkdd")
    parser.add_argument("--no_hgso", action="store_true")
    parser.add_argument("--lrs",     type=float, nargs="+",
                        default=[1e-3, 5e-4, 1e-4])
    parser.add_argument("--t_maxs",  type=int, nargs="+", default=[5, 32])
    parser.add_argument("--betas",   type=float, nargs="+", default=[0.01])
    parser.add_argument("--n_epochs", type=int, default=10)
    parser.add_argument("--val_frac", type=float, default=0.1)
    args = parser.parse_args()

    use_hgso = not args.no_hgso
    env = make_env(args.dataset, model="a3cad", split="train",
                   shuffle=True, use_hgso=use_hgso)

    # Stratified 90/10 split of the TRAINING data. Test set untouched.
    X_tr, X_val, y_tr, y_val = train_test_split(
        env.X, env.y, test_size=args.val_frac,
        random_state=42, stratify=env.y)
    print(f"  Sweep on {args.dataset} ({'HGSO' if use_hgso else 'no HGSO'}) | "
          f"train {X_tr.shape} / val {X_val.shape}")

    sub_env = IDSEnvironment(X_tr, y_tr, reward_fn=env.reward_fn,
                             n_classes=env.n_classes, shuffle=True)

    configs = [(lr, tm, b) for lr in args.lrs
                           for tm in args.t_maxs
                           for b  in args.betas]
    print(f"  {len(configs)} configs x {args.n_epochs} epochs each\n")

    results = []
    for i, (lr, tm, beta) in enumerate(configs, 1):
        print(f"{'='*60}\n  Config {i}/{len(configs)}: "
              f"lr={lr} t_max={tm} beta={beta}\n{'='*60}")
        t0 = time.time()
        model = A3CAD(input_dim=env.n_features, n_classes=env.n_classes,
                      lr=lr, t_max=tm, beta=beta, n_epochs=args.n_epochs)
        model.fit(sub_env)
        s = model.score(X_val, y_val)
        elapsed = time.time() - t0
        print(f"  -> VAL acc={s['accuracy']:.4f} f1={s['f1']:.4f} "
              f"({elapsed/60:.1f} min)")
        results.append({"lr": lr, "t_max": tm, "beta": beta,
                        "val_accuracy": s["accuracy"], "val_f1": s["f1"],
                        "confusion": s["confusion"], "runtime_s": elapsed})

    results.sort(key=lambda r: r["val_accuracy"], reverse=True)
    tag = "hgso" if use_hgso else "nohgso"
    out = os.path.join(DATA_DIR, f"{args.dataset}_a3cad_sweep_{tag}.pkl")
    with open(out, "wb") as f:
        pickle.dump(results, f)

    print(f"\n{'='*60}\n  Sweep results (by val accuracy)\n{'='*60}")
    for r in results:
        print(f"  lr={r['lr']:<7} t_max={r['t_max']:<3} beta={r['beta']:<5} "
              f"| val acc {r['val_accuracy']:.4f} | val f1 {r['val_f1']:.4f}")
    best = results[0]
    print(f"\n  Saved -> {out}")
    print(f"  Final test command (run ONCE):")
    print(f"    python a3cad.py --dataset {args.dataset} "
          f"{'--no_hgso ' if not use_hgso else ''}"
          f"--lr {best['lr']} --t_max {best['t_max']} --beta {best['beta']}")


if __name__ == "__main__":
    main()
