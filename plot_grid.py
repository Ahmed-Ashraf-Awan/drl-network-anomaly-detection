"""
plot_grid.py -- one training-telemetry figure per (model x dataset) cell, plus
a cross-model comparison per dataset.

`plot_metrics.py` overlays runs of one model; this walks the whole grid and
writes a figure for every cell that has telemetry, so the training behaviour of
all four models on all three datasets can be looked at side by side.

Two conventions make the panels comparable across models that measure different
things:

  * Metrics a model does not report are NaN, not zero, and are simply absent
    from its panel. DQL has no policy entropy because it is value-based; that
    must not render as "entropy 0", which is the collapse signature.
  * Entropy is plotted as a fraction of ln(n_classes) and reward against the
    training majority-class share. A reward curve flat on that line is a model
    predicting the majority class forever, which is the failure this project
    spent weeks diagnosing after the fact.

Run:
    python plot_grid.py                 # every cell with telemetry
    python plot_grid.py --dataset awid  # one dataset
"""
import os
import argparse
import collections

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import run_logger
import plot_metrics

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "docs", "figures")

DATASETS = ["nslkdd", "unsw_official", "awid"]
MODELS = ["dql", "drlids", "ia3c", "a3cad"]
NICE = {"dql": "DQL", "drlids": "DRL-IDS", "ia3c": "IA3C", "a3cad": "A3CAD"}

# Panels shown in the cross-model comparison. Chosen because every model
# reports at least reward, and the rest degrade gracefully to absent.
COMPARE = [("reward", "mean reward / step"),
           ("entropy_frac", "policy entropy (frac of max)"),
           ("max_prob", "mean max probability"),
           ("critic_loss", "value / critic loss")]


def runs_with_telemetry(dataset, model):
    out = []
    for r in run_logger.list_runs(dataset=dataset, model=model):
        d = r.get("run_dir")
        if not d:
            continue
        h = run_logger.read_history(d)
        if h:
            out.append((r, h))
    return out


def per_cell(dataset, model, keep):
    rows = runs_with_telemetry(dataset, model)
    if not rows:
        return None
    rows = rows[-keep:]
    series = [((r.get("variant") or r["run_id"])[:32], h) for r, h in rows]
    path = os.path.join(OUT, f"train_{dataset}_{model}.png")
    return plot_metrics.plot(series, dataset, path,
                             f"{NICE[model]} on {dataset} "
                             f"-- {len(series)} run(s) with telemetry")


def cross_model(dataset):
    """One figure per dataset: the same four panels for every model."""
    picked = []
    for m in MODELS:
        rows = runs_with_telemetry(dataset, m)
        if rows:
            picked.append((m, rows[-1][1]))          # most recent run
    if len(picked) < 2:
        return None

    fig, axes = plt.subplots(len(COMPARE), 1, figsize=(9, 2.4 * len(COMPARE)),
                             sharex=False)
    axes = axes.ravel()
    for ax, (key, label) in zip(axes, COMPARE):
        drew = False
        for m, h in picked:
            xs = [r["epoch"] for r in h if r.get(key) is not None
                  and r.get(key) == r.get(key)]
            ys = [r[key] for r in h if r.get(key) is not None
                  and r.get(key) == r.get(key)]
            if not ys:
                continue
            # Models train for different numbers of steps (episodes, epochs,
            # PPO updates), so the x-axis is normalised to fraction of training
            # -- otherwise DRL-IDS's 5 updates and IA3C's 100 epochs cannot
            # share an axis.
            n = max(xs)
            ax.plot([x / n for x in xs], ys, marker="o", ms=2.5, lw=1.3,
                    label=NICE[m])
            drew = True
        if not drew:
            ax.set_visible(False)
            continue
        ax.set_ylabel(label, fontsize=8)
        ax.set_xlabel("fraction of training", fontsize=8)
        ax.grid(alpha=0.25, lw=0.5)
        ax.tick_params(labelsize=7)
        if key == "entropy_frac":
            ax.set_ylim(0, 1.02)
            ax.axhline(0.05, color="crimson", ls="--", lw=1)
            ax.text(0.99, 0.05, " saturated", color="crimson", fontsize=6.5,
                    ha="right", va="bottom",
                    transform=ax.get_yaxis_transform())
        if key == "reward" and dataset in plot_metrics.TRAIN_MAJORITY:
            mv = plot_metrics.TRAIN_MAJORITY[dataset]
            ax.axhline(mv, color="crimson", ls="--", lw=1)
            ax.text(0.99, mv, " majority-class reward", color="crimson",
                    fontsize=6.5, ha="right", va="bottom",
                    transform=ax.get_yaxis_transform())

    h_, l_ = axes[0].get_legend_handles_labels()
    fig.legend(h_, l_, loc="lower center", ncol=len(l_), fontsize=8,
               frameon=False)
    fig.suptitle(f"Training telemetry across models -- {dataset}", fontsize=10)
    fig.tight_layout(rect=[0, 0.05, 1, 0.96])
    path = os.path.join(OUT, f"compare_{dataset}.png")
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=None)
    ap.add_argument("--keep", type=int, default=4,
                    help="Most recent N runs to overlay per cell.")
    a = ap.parse_args()
    datasets = [a.dataset] if a.dataset else DATASETS

    made, missing = [], []
    for ds in datasets:
        for m in MODELS:
            p = per_cell(ds, m, a.keep)
            (made if p else missing).append(p or f"{ds}/{m}")
        c = cross_model(ds)
        if c:
            made.append(c)

    print(f"  wrote {len(made)} figure(s) to {OUT}")
    for p in made:
        print(f"    {os.path.basename(p)}")
    if missing:
        print(f"  no telemetry yet for {len(missing)} cell(s): "
              f"{', '.join(missing)}")


if __name__ == "__main__":
    main()
