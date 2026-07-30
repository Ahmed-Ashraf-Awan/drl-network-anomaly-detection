"""
hgso_subtype_fitness.py — HGSO whose fitness measures GENERALISATION TO UNSEEN
ATTACK SUBTYPES instead of in-distribution accuracy.

Why. Decision 63 catalogued four defects in the HGSO objective. The macro-recall
fix (H.3) addressed two of them — saturation and majority-class dominance — and
made results significantly WORSE (NSL-KDD 0.7520 vs 0.7783, p=0.002). That is
because it left the fourth and most important defect untouched:

    fitness is evaluated on an in-distribution split of the training data,
    where 5-NN scores 99.4-99.8% for essentially any feature subset.

An objective that cannot see the train->test shift cannot select features robust
to it. Worse, in-distribution accuracy actively rewards the shortcut features
that the shift later inverts — `flag_SF` and `rerror_rate` separate
`guess_passwd` perfectly in training and then flip sign at test time.

The fix. Partition the TRAINING set by attack subtype and score a feature subset
by how well it classifies subtypes it never saw. Concretely, for each of K
folds: hold out a disjoint group of subtypes, fit k-NN on the rest, and score
macro-recall on the held-out subtypes' rows. Fitness is 1 - mean(macro-recall).

This uses training data only — subtype labels partition the training set, so no
test information leaks. It directly optimises for the property that actually
matters: does this feature subset still work on an attack variant it has not
seen?

Output: data/processed/{dataset}_hgso_lso/ (leave-subtypes-out), loadable via
`a3cad.py --hgso_variant lso`.

Run:  python hgso_subtype_fitness.py --dataset nslkdd
"""
import os
import time
import pickle
import argparse
import numpy as np
from sklearn.neighbors import KNeighborsClassifier

import hgso as H
import run_logger

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, "data", "processed")


class SubtypeHGSO(H.HGSO):
    """HGSO with a leave-subtypes-out generalisation objective."""

    def __init__(self, *args, subtypes=None, n_folds=3, eval_cap=4000,
                 seed=42, **kwargs):
        super().__init__(*args, **kwargs)
        if subtypes is None:
            raise ValueError("subtypes array is required")
        self.subtypes = np.asarray(subtypes)
        self.n_folds = n_folds
        self.eval_cap = eval_cap
        self._folds = None
        self._rs = np.random.default_rng(seed)

    def _build_folds(self, y):
        """Split each class's subtypes into n_folds disjoint groups.

        Partitioning WITHIN a class matters: holding out whole classes would
        make them unpredictable by construction. We want "a subtype of R2L the
        model has not seen", not "R2L has never been seen".
        """
        folds = [set() for _ in range(self.n_folds)]
        for c in np.unique(y):
            subs = [s for s in np.unique(self.subtypes[y == c])]
            self._rs.shuffle(subs)
            for i, s in enumerate(subs):
                # a class with only one subtype cannot contribute a held-out
                # variant; keep it in training for every fold
                if len(subs) > 1:
                    folds[i % self.n_folds].add(s)
        return folds

    def _evaluate(self, X_tr, y_tr, X_val, y_val, mask, rng=None):
        n_sel = int(mask.sum())
        if n_sel == 0:
            return 1.0
        if self._folds is None:
            self._folds = self._build_folds(self._fit_y)

        sub = self._fit_sub
        y = self._fit_y
        X = self._fit_X
        scores = []
        for held in self._folds:
            if not held:
                continue
            te = np.isin(sub, list(held))
            tr = ~te
            if te.sum() < 20 or tr.sum() < 50:
                continue
            # cap both sides for runtime; stratify the training side by class
            tri = np.flatnonzero(tr)
            tei = np.flatnonzero(te)
            if len(tri) > self.eval_cap:
                tri = self._stratified_choice(y[tri], self.eval_cap,
                                              self._rs)  # indices into tri
                tri = np.flatnonzero(tr)[tri]
            if len(tei) > self.eval_cap // 2:
                tei = self._rs.choice(tei, self.eval_cap // 2, replace=False)
            if len(np.unique(y[tri])) < 2:
                continue
            clf = KNeighborsClassifier(n_neighbors=self.knn_k, n_jobs=-1)
            clf.fit(X[tri][:, mask], y[tri])
            yp = clf.predict(X[tei][:, mask])
            recs = [float((yp[y[tei] == c] == c).mean())
                    for c in np.unique(y[tei])]
            scores.append(float(np.mean(recs)))

        if not scores:
            return 1.0
        error = 1.0 - float(np.mean(scores))
        return self.alpha * error + self.beta * (n_sel / len(mask))

    def fit(self, X, y):
        # keep full arrays so _evaluate can build its own subtype folds
        self._fit_X, self._fit_y, self._fit_sub = X, y, self.subtypes
        return super().fit(X, y)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="nslkdd")
    p.add_argument("--n_folds", type=int, default=3)
    p.add_argument("--eval_cap", type=int, default=4000)
    p.add_argument("--notes", type=str, default="")
    args = p.parse_args()

    src = os.path.join(DATA, args.dataset)
    X = np.load(os.path.join(src, "train_X.npy"))
    y = np.load(os.path.join(src, "train_y.npy"), allow_pickle=True).astype(int)
    subs = np.load(os.path.join(src, "train_subtypes.npy"), allow_pickle=True)

    print(f"  {args.dataset}: {X.shape}, {len(np.unique(subs))} attack subtypes")
    print(f"  leave-subtypes-out fitness, {args.n_folds} folds")

    t0 = time.time()
    sel = SubtypeHGSO(verbose=True, subtypes=subs, n_folds=args.n_folds,
                      eval_cap=args.eval_cap, max_eval_samples=None)
    sel.fit(X, y)
    elapsed = time.time() - t0

    idx = sel.selected_indices_
    out = os.path.join(DATA, f"{args.dataset}_hgso_lso")
    os.makedirs(out, exist_ok=True)
    for split in ("train", "test"):
        Xs = np.load(os.path.join(src, f"{split}_X.npy"))
        ys = np.load(os.path.join(src, f"{split}_y.npy"), allow_pickle=True)
        np.save(os.path.join(out, f"{split}_X.npy"), Xs[:, idx])
        np.save(os.path.join(out, f"{split}_y.npy"), ys)
    saved = {"selected_indices": idx, "best_mask": sel.best_mask_,
             "best_fitness": sel.best_fitness_,
             "fitness_history": sel.fitness_history_,
             "best_position": sel.best_position_,
             "n_features_before": X.shape[1], "n_features_after": len(idx),
             "runtime_s": elapsed, "dataset": args.dataset,
             "fitness": "leave_subtypes_out", "n_folds": args.n_folds}
    with open(os.path.join(out, "hgso_result.pkl"), "wb") as f:
        pickle.dump(saved, f)

    print(f"\n  selected {len(idx)}/{X.shape[1]} features in {elapsed/60:.1f} min")
    print(f"  best fitness {sel.best_fitness_:.6f} "
          f"(= 1 - mean held-out-subtype macro-recall, plus sparsity)")
    print(f"  saved -> {out}")
    run_logger.log_run(dataset=args.dataset, model="hgso", config=saved,
                       results={"n_features": len(idx)},
                       variant="lso", notes=args.notes)


if __name__ == "__main__":
    main()
