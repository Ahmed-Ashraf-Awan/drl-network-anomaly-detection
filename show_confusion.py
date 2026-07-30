"""
show_confusion.py  --  Print (and optionally plot) a model's confusion matrix.

Every model's score() already computes a confusion matrix and saves it inside
its *_result.pkl (see dql.py / ia3c.py / drl_ids.py / a3cad.py score()).
show_results.py deliberately does not print it (too wide for the summary
table) -- this script pulls it back out for one model at a time.

Run:
    python show_confusion.py --dataset nslkdd --model a3cad
    python show_confusion.py --dataset nslkdd --model a3cad --save
    python show_confusion.py --dataset nslkdd --model all       # every model, one after another
"""

import os
import argparse
import pickle

DATA_DIR = os.path.join(os.path.dirname(__file__), "data", "processed")

# (dir suffix, result file prefix, display name) -- same mapping as show_results.py
MODEL_DIRS = [
    ("dql",          "dql",     "DQL [10]"),
    ("ia3c",         "ia3c",    "IA3C [12]"),
    ("drlids",       "drlids",  "DRL-IDS [11]"),
    ("a3cad_nohgso", "a3cad",   "A3CAD w/o FS"),
    ("a3cad",        "a3cad",   "A3CAD (ours)"),
]
MODEL_KEYS = {m[0]: m for m in MODEL_DIRS}  # lookup by --model value

# Known class orderings (from preprocessing.py label maps / progress log).
# UNSW's 9-attack-type ordering isn't pinned down here -- falls back to
# numbered classes rather than risk a wrong label.
CLASS_NAMES = {
    "nslkdd": ["Normal", "DoS", "Probe", "R2L", "U2R"],
    "awid":   ["Normal", "Injection", "Impersonation", "Flooding"],
}


def load_result(dataset, dir_suffix, file_prefix):
    path = os.path.join(DATA_DIR, f"{dataset}_{dir_suffix}", f"{file_prefix}_result.pkl")
    if not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        return pickle.load(f)


def print_confusion(dataset, model_key, save=False):
    if model_key not in MODEL_KEYS:
        print(f"  [XX] Unknown model '{model_key}'. Choose from: {list(MODEL_KEYS)}")
        return

    dir_suffix, file_prefix, display = MODEL_KEYS[model_key]
    r = load_result(dataset, dir_suffix, file_prefix)
    if r is None or "confusion" not in r:
        print(f"  [--] No saved result for {display} on {dataset.upper()} yet.")
        return

    cm = r["confusion"]
    n = cm.shape[0]
    names = CLASS_NAMES.get(dataset, [f"Class{i}" for i in range(n)])
    if len(names) != n:
        names = [f"Class{i}" for i in range(n)]

    col_w = max(len(x) for x in names) + 2
    col_w = max(col_w, 6)

    print(f"\n{'='*70}")
    print(f"  {display} -- {dataset.upper()}  (rows = true label, cols = predicted)")
    print(f"{'='*70}")

    header = " " * (col_w + 2) + "".join(f"{n_:>{col_w}}" for n_ in names)
    print(header)
    for i, row_name in enumerate(names):
        row = f"{row_name:<{col_w+2}}" + "".join(f"{cm[i, j]:>{col_w}}" for j in range(n))
        print(row)

    # Per-class recall = diagonal / row sum. This is the number the gap
    # analysis is built on (e.g. NSL-KDD R2L/U2R recall collapse).
    print(f"\n  Per-class recall (diagonal / row total):")
    row_sums = cm.sum(axis=1)
    for i, row_name in enumerate(names):
        recall = cm[i, i] / row_sums[i] if row_sums[i] > 0 else float("nan")
        flag = "  <-- weak" if recall < 0.5 else ""
        print(f"    {row_name:<16} {recall:6.2%}   ({int(cm[i,i])}/{int(row_sums[i])} correct){flag}")

    if save:
        try:
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(figsize=(5.5, 5))
            im = ax.imshow(cm, cmap="Blues")
            ax.set_xticks(range(n)); ax.set_xticklabels(names, rotation=45, ha="right")
            ax.set_yticks(range(n)); ax.set_yticklabels(names)
            ax.set_xlabel("Predicted"); ax.set_ylabel("True")
            ax.set_title(f"{display} -- {dataset.upper()}")
            for i in range(n):
                for j in range(n):
                    ax.text(j, i, int(cm[i, j]), ha="center", va="center",
                            color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=8)
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            fig.tight_layout()
            out_dir = os.path.join("docs", "figures")
            os.makedirs(out_dir, exist_ok=True)
            out_path = os.path.join(out_dir, f"confusion_{dataset}_{model_key}.png")
            fig.savefig(out_path, dpi=150)
            plt.close(fig)
            print(f"\n  Saved figure -> {out_path}")
        except ImportError:
            print("\n  [!!] matplotlib not available -- skipped --save (pip install matplotlib)")


def main():
    parser = argparse.ArgumentParser(description="Print a model's saved confusion matrix")
    parser.add_argument("--dataset", choices=["nslkdd", "unsw", "awid"], default="nslkdd")
    parser.add_argument("--model", default="a3cad",
                        help=f"One of {list(MODEL_KEYS)} or 'all'")
    parser.add_argument("--save", action="store_true",
                        help="Also save a PNG heatmap to docs/figures/")
    args = parser.parse_args()

    models = list(MODEL_KEYS) if args.model == "all" else [args.model]
    for m in models:
        print_confusion(args.dataset, m, save=args.save)


if __name__ == "__main__":
    main()
