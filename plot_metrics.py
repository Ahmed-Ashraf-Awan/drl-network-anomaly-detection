"""
plot_metrics.py -- graph the per-epoch training telemetry.

Companion to `train_metrics.py`. Runs record reward, policy entropy, learning
rate, the two loss terms, advantage magnitude and critic spread into
`epoch_metrics.csv` inside their snapshot; this turns those into figures and,
more importantly, into OVERLAYS so configurations can be compared on the same
axes.

Two things make the plots readable rather than decorative:

  * Entropy is drawn as a fraction of ln(n_classes), with the saturation floor
    marked. Raw nats are not comparable between a 4-class and a 10-class
    dataset, and the question is always "how close to deterministic is this
    policy", not "how many nats".
  * Reward is drawn against the majority-class frequency where it is known.
    A class-blind +1/0 reward pays exactly that for predicting the majority
    forever, so a reward curve flat on that line IS the collapse -- visible at
    a glance instead of inferred from a confusion matrix afterwards.

Usage
    python plot_metrics.py --dataset nslkdd --model a3cad --last 6
    python plot_metrics.py --runs <run_dir> <run_dir> ... --labels a b ...
    python plot_metrics.py --dataset awid --model a3cad --out docs/figures
"""
import os
import argparse

import matplotlib
matplotlib.use("Agg")            # headless: write files, never open a window
import matplotlib.pyplot as plt

import run_logger

BASE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_OUT = os.path.join(BASE, "docs", "figures")

# The majority-class share of each training set, so the reward axis can be read
# against the score a do-nothing policy already earns (Decision 83's rule,
# applied to the training curve rather than the final metric).
TRAIN_MAJORITY = {"nslkdd": 0.5346, "unsw_official": 0.3194, "awid": 0.9096}

PANELS = [
    ("reward",       "mean reward / step",      None),
    ("entropy_frac", "policy entropy (fraction of max)", (0, 1.02)),
    ("max_prob",     "mean max probability",    (0, 1.02)),
    ("adv_abs",      "mean |advantage|",        None),
    ("actor_loss",   "actor loss",              None),
    ("critic_loss",  "critic loss",             None),
    ("value_sd",     "critic spread sd(V)",     None),
    ("lr",           "learning rate",           None),
]


def load(run_dirs, labels):
    series = []
    for d, lab in zip(run_dirs, labels):
        h = run_logger.read_history(d)
        if not h:
            print(f"  [skip] no epoch_metrics.csv in {lab}")
            continue
        series.append((lab, h))
    return series


def plot(series, dataset, out_path, title):
    if not series:
        print("  nothing to plot")
        return None
    n = len(PANELS)
    ncol = 2
    nrow = (n + ncol - 1) // ncol
    fig, axes = plt.subplots(nrow, ncol, figsize=(11, 2.5 * nrow), sharex=True)
    axes = axes.ravel()

    for ax, (key, label, ylim) in zip(axes, PANELS):
        drew = False
        for lab, h in series:
            xs = [r.get("epoch") for r in h if r.get(key) is not None]
            ys = [r.get(key) for r in h if r.get(key) is not None]
            if not ys:
                continue
            ax.plot(xs, ys, marker="o", ms=3, lw=1.4, label=lab)
            drew = True
        if not drew:
            ax.set_visible(False)
            continue
        ax.set_ylabel(label, fontsize=8)
        ax.grid(alpha=0.25, lw=0.5)
        ax.tick_params(labelsize=7)
        if ylim:
            ax.set_ylim(*ylim)
        if key == "reward" and dataset in TRAIN_MAJORITY:
            ax.axhline(TRAIN_MAJORITY[dataset], color="crimson", ls="--", lw=1,
                       label="_nolegend_")
            ax.text(0.99, TRAIN_MAJORITY[dataset], " majority-class reward",
                    color="crimson", fontsize=6.5, va="bottom", ha="right",
                    transform=ax.get_yaxis_transform())
        if key == "entropy_frac":
            ax.axhline(0.05, color="crimson", ls="--", lw=1, label="_nolegend_")
            ax.text(0.99, 0.05, " saturated", color="crimson", fontsize=6.5,
                    va="bottom", ha="right",
                    transform=ax.get_yaxis_transform())

    for ax in axes[len(PANELS):]:
        ax.set_visible(False)
    for ax in axes[-ncol:]:
        if ax.get_visible():
            ax.set_xlabel("epoch", fontsize=8)

    handles, labs = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labs, loc="lower center", ncol=min(4, len(labs)),
                   fontsize=7, frameon=False)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout(rect=[0, 0.05, 1, 0.97])
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    return out_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=None)
    ap.add_argument("--model", default="a3cad")
    ap.add_argument("--last", type=int, default=6,
                    help="Plot the N most recent matching runs.")
    ap.add_argument("--runs", nargs="*", default=None,
                    help="Explicit run_dirs, overriding --dataset/--model.")
    ap.add_argument("--labels", nargs="*", default=None)
    ap.add_argument("--out", default=DEFAULT_OUT)
    a = ap.parse_args()

    if a.runs:
        dirs = a.runs
        labels = a.labels or [os.path.basename(d.rstrip("/\\")) for d in dirs]
        dataset, tag = a.dataset, "custom"
    else:
        rows = run_logger.list_runs(dataset=a.dataset, model=a.model)
        rows = [r for r in rows if r.get("run_dir")][-a.last:]
        if not rows:
            raise SystemExit("  no matching runs in results_log.csv")
        dirs = [r["run_dir"] for r in rows]
        labels = [(r.get("variant") or r["run_id"])[:34] for r in rows]
        dataset, tag = a.dataset, f"{a.dataset}_{a.model}"

    series = load(dirs, labels)
    out = os.path.join(a.out, f"training_{tag}.png")
    p = plot(series, dataset, out,
             f"Training telemetry -- {tag} ({len(series)} runs)")
    if p:
        print(f"  wrote {p}  ({len(series)} runs, "
              f"{sum(len(h) for _, h in series)} epochs)")


if __name__ == "__main__":
    main()
