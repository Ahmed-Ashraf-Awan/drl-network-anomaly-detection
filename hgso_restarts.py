"""
hgso_restarts.py -- Independent HGSO restarts with different random seeds.

Confirms the stability of the selected-feature count and best fitness across
restarts (the production run uses random_state=42 and is saved separately by
hgso.py; restarts saved here never overwrite it).

Results: data/processed/{dataset}_hgso/restart_seed{N}.pkl

Usage:
    python hgso_restarts.py --dataset nslkdd --seeds 7 123
"""

import os
import time
import pickle
import argparse
import numpy as np

from hgso import HGSO, DATA_DIR
import run_logger


def main():
    parser = argparse.ArgumentParser(description="Independent HGSO restarts")
    parser.add_argument("--dataset", choices=["nslkdd", "unsw", "awid"],
                        default="nslkdd")
    parser.add_argument("--seeds", type=int, nargs="+", default=[7, 123],
                        help="Random seeds, one full run each (default: 7 123)")
    parser.add_argument("--init_p", type=float, default=None,
                        help="DIAGNOSTIC: probability each feature starts "
                             "selected (e.g. 0.75 -> ~91/122). Default: "
                             "faithful uniform init (0.5)")
    parser.add_argument("--notes", type=str, default="",
                        help="Free-text note on what's different about this "
                             "run, saved with the run in results_log.csv")
    args = parser.parse_args()

    in_dir  = os.path.join(DATA_DIR, args.dataset)
    out_dir = os.path.join(DATA_DIR, args.dataset + "_hgso")
    os.makedirs(out_dir, exist_ok=True)

    train_X = np.load(os.path.join(in_dir, "train_X.npy"))
    train_y = np.load(os.path.join(in_dir, "train_y.npy"))

    # Same filtering as hgso.py run_on_dataset
    keep = train_y >= 0
    train_X, train_y = train_X[keep], train_y[keep]

    # Same subsampling rule as hgso.py (Decision 32)
    eval_samples = 5000 if len(train_X) > 500_000 else None

    summary = []
    for seed in args.seeds:
        print(f"\n{'='*60}\n  HGSO restart -- {args.dataset.upper()} "
              f"| seed={seed}\n{'='*60}")
        t0 = time.time()
        sel = HGSO(random_state=seed, max_eval_samples=eval_samples,
                   verbose=True, init_p=args.init_p)
        sel.fit(train_X, train_y)
        elapsed = time.time() - t0

        result = {
            "init_p":           args.init_p,
            "seed":             seed,
            "selected_indices": sel.selected_indices_,
            "best_mask":        sel.best_mask_,
            "best_fitness":     sel.best_fitness_,
            "fitness_history":  sel.fitness_history_,
            "n_selected":       len(sel.selected_indices_),
            "runtime_s":        elapsed,
        }
        tag  = f"_initp{args.init_p}" if args.init_p is not None else ""
        path = os.path.join(out_dir, f"restart_seed{seed}{tag}.pkl")
        with open(path, "wb") as f:
            pickle.dump(result, f)
        print(f"  Saved -> {path}  ({elapsed/60:.1f} min)")
        summary.append(result)

        run_config = {
            "n_agents": sel.n_agents, "max_iter": sel.max_iter,
            "n_clusters": sel.n_clusters, "random_state": seed,
            "init_p": args.init_p, "eval_samples": eval_samples,
            "n_features_before": train_X.shape[1],
        }
        fitness_note = (f"restart seed={seed}, best_fitness={result['best_fitness']:.6f}, "
                        f"{result['n_selected']}/{train_X.shape[1]} features selected")
        full_notes = f"{fitness_note}. {args.notes}".strip()
        run_logger.log_run(dataset=args.dataset, model="hgso", config=run_config,
                           results=result, variant=f"restart_seed{seed}{tag}",
                           notes=full_notes, model_src_path=path)

    print(f"\n{'='*60}\n  Restart summary -- {args.dataset.upper()} "
          f"(production run seed=42 not shown)\n{'='*60}")
    for r in summary:
        print(f"  seed {r['seed']:>4}: {r['n_selected']} features "
              f"| fitness {r['best_fitness']:.6f} "
              f"| {r['runtime_s']/60:.1f} min")


if __name__ == "__main__":
    main()
