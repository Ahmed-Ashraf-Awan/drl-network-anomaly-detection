"""
hgso.py
Phase 4 -- Henry Gas Solubility Optimization (HGSO) for feature selection.

Implements HGSO following Neggaz et al. (Expert Systems with Applications, 2020)
with all hyperparameters taken from Dong et al. 2024, Table 2.

Algorithm summary:
    Agents (gas molecules) move through a continuous [0,1] search space.
    Each agent represents a candidate feature subset; position > 0.5 means
    the feature is selected. Fitness is evaluated with k-NN on an 80/20
    internal hold-out of the training data. Agents are divided into k
    clusters (gas types), each with its own Henry solubility constant that
    decays over iterations to control exploration/exploitation balance.

Parameters (roles verified against Neggaz 2020 Eq.2-6 and experimental setup;
values match Dong 2024 Table 2):
    N_AGENTS     = 10        population size
    MAX_ITER     = 100       iterations
    N_CLUSTERS   = 2         number of gas clusters
    L1           = 5e-3      INIT scale for Henry's constant:  H0_j  = l1 x rand   (Eq.2)
    L2           = 1e+2      INIT scale for partial pressure:  P0_ij = l2 x rand   (Eq.2)
    L3           = 1e-2      INIT scale for cluster constant:  C0_j  = l3 x rand   (Eq.2)
    M1           = 0.1       worst-agent fraction lower bound (Eq.6)
    M2           = 0.2       worst-agent fraction upper bound (Eq.6)
    ALPHA        = 0.99      classification error weight in fitness (w1, Eq.11)
    BETA         = 0.01      feature ratio weight in fitness (w2, Eq.11)
    EPSILON      = 0.05      γ stabiliser term (Eq.5)
    ALPHA_MOVE   = 1.0       α in Eq.5 (influence of other particles)
    BETA_MOVE    = 1.0       β in γ definition (Eq.5)
    K_CONST      = 1.0       K in solubility Eq.4
    KNN_K        = 5         k-NN evaluator (k value)
    VAL_SPLIT    = 0.2       internal hold-out fraction
    MAX_EVAL_SAMPLES = None  subsample size for KNN fitness (None = full data)
    PATIENCE     = None      run all MAX_ITER iterations (paper-faithful;
                             Neggaz stop criterion is max iterations only)

Algorithm (Neggaz 2020 / Hashim 2019):
    Temperature (Eq.3):   T(t) = exp(-t / t_max)
    Henry update (Eq.3):  H_j(t+1) = H_j(t) x exp(-C_j x (1/T(t) - 1/T0)),  C_j = l3 x rand per cluster
    Solubility (Eq.4):    S_ij = K x H_j x P_ij,  P_ij = l2 x rand per particle
    Position (Eq.5):      x += F x r1 x gamma x (x_cluster_best - x)
                             + F x r2 x alpha x (S_ij x x_global_best - x)
                          gamma = beta x exp(-(F_best + eps) / (F_i + eps))
                          F = +/-1 direction flag (random per agent per iteration)
    Escape (Eq.6):        N_w = N x (rand x (M2 - M1) + M1) worst agents
                          re-initialized uniformly each iteration
    Binarize (Eq.10):     feature selected if position > 0.5

Fitness: f = 0.99 * (1 - accuracy) + 0.01 * (n_selected / n_total)
Evaluation: k-NN with k=5 on the internal 80/20 hold-out.

Expected selected feature counts (from paper):
    NSL-KDD    : 91  (from 122)
    UNSW-NB15  : 164 (from 196/204)
    AWID       : 29  (from 49)  [pending dataset]

Runtime note:
    HGSO performs 10 agents * 100 iterations = 1000 k-NN evaluations per
    dataset. On NSL-KDD (~100k training samples), expect 30-60 minutes
    depending on hardware. Use --load to skip re-running if results already
    exist.

Usage:
    python hgso.py --dataset nslkdd
    python hgso.py --dataset unsw
    python hgso.py --dataset all
    python hgso.py --dataset nslkdd --load   # load saved results, skip re-run
"""

import os
import time
import pickle
import argparse
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
import run_logger

# ── Hyperparameters (values: Dong 2024 Table 2; roles: Neggaz 2020 Eq.2-6) ────

N_AGENTS    = 10
MAX_ITER    = 100
N_CLUSTERS  = 2
L1          = 5e-3      # init scale: Henry's constant H0_j = L1 * rand  (Eq.2)
L2          = 1e+2      # init scale: partial pressure P0_ij = L2 * rand (Eq.2)
L3          = 1e-2      # init scale: cluster constant C0_j = L3 * rand  (Eq.2)
M1          = 0.1       # worst-agent fraction lower bound (Eq.6)
M2          = 0.2       # worst-agent fraction upper bound (Eq.6)
ALPHA       = 0.99      # fitness: error weight (w1, Eq.11)
BETA        = 0.01      # fitness: feature ratio weight (w2, Eq.11)
EPSILON     = 0.05      # gamma stabiliser (Eq.5)
ALPHA_MOVE  = 1.0       # alpha in Eq.5 (Neggaz: alpha = 1)
BETA_MOVE   = 1.0       # beta in gamma definition (Neggaz: beta = 1)
K_CONST     = 1.0       # K in solubility Eq.4 (Neggaz: K = 1)
KNN_K            = 5
VAL_SPLIT        = 0.2
MAX_EVAL_SAMPLES = None   # no subsampling — use full training data
PATIENCE         = None   # paper-faithful: run all MAX_ITER iterations
T0          = 298.15   # reference temperature for Henry's law (Kelvin)
THRESHOLD   = 0.5      # continuous position threshold for binary selection (Eq.10)

# Set from the CLI. FORCE_K binarises to exactly K features instead of Eq.10's
# >0.5 rule; VARIANT appends a suffix to the output directory so forced-count
# runs never overwrite the paper-faithful arrays. Both default to off.
FORCE_K     = None
VARIANT     = None
# 'accuracy' = paper-faithful Eq.11; 'macro_recall' = Decision 63 fix.
FITNESS_METRIC = 'accuracy'

BASE     = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE, "data", "processed")

# Paper-reported selected feature counts (Table 2) -- used for validation only
EXPECTED_SELECTED = {
    "nslkdd": 91,
    "unsw":   164,
    "awid":   29,
}


# ── HGSO class ─────────────────────────────────────────────────────────────────

class HGSO:
    """
    Henry Gas Solubility Optimization for binary feature selection.

    Positions are continuous in [0, 1]. A feature is selected when its
    corresponding position value exceeds THRESHOLD (0.5).

    Parameters
    ----------
    n_agents, max_iter, n_clusters, l1, l2, l3, c1, c2 :
        Algorithm hyperparameters as specified in Dong 2024, Table 2.
    alpha, beta :
        Fitness function weights. fitness = alpha*error + beta*(n_sel/n_total).
    knn_k :
        Number of neighbours for the k-NN fitness evaluator.
    val_split :
        Fraction of the input training data held out for fitness evaluation.
    random_state :
        Seed for reproducibility.
    verbose :
        Print progress every 10 iterations.
    """

    def __init__(
        self,
        n_agents=N_AGENTS, max_iter=MAX_ITER, n_clusters=N_CLUSTERS,
        l1=L1, l2=L2, l3=L3, m1=M1, m2=M2,
        alpha=ALPHA, beta=BETA, epsilon=EPSILON,
        alpha_move=ALPHA_MOVE, beta_move=BETA_MOVE, k_const=K_CONST,
        knn_k=KNN_K, val_split=VAL_SPLIT,
        max_eval_samples=MAX_EVAL_SAMPLES, patience=PATIENCE,
        random_state=42, verbose=True, init_p=None, force_k=None,
        fitness_metric=FITNESS_METRIC,
    ):
        # 'accuracy' reproduces Eq.11 as written; 'macro_recall' is the
        # Decision 63 fix. See _evaluate for why it matters.
        self.fitness_metric = fitness_metric
        # force_k: NOT paper-faithful. Binarise to exactly this many features
        # (top-k by final position) instead of Eq.10's >0.5 rule. Used to test
        # whether the paper's larger feature counts (91 on NSL-KDD, 164 on
        # UNSW) are themselves the source of its advantage.
        self.force_k     = force_k
        self.n_agents    = n_agents
        self.max_iter    = max_iter
        self.n_clusters  = n_clusters
        self.l1          = l1
        self.l2          = l2
        self.l3          = l3
        self.m1          = m1
        self.m2          = m2
        self.alpha       = alpha
        self.beta        = beta
        self.epsilon     = epsilon
        self.alpha_move  = alpha_move
        self.beta_move   = beta_move
        self.k_const     = k_const
        self.knn_k            = knn_k
        self.val_split        = val_split
        self.max_eval_samples = max_eval_samples
        self.patience         = patience
        self.random_state     = random_state
        self.verbose          = verbose
        # init_p: DIAGNOSTIC ONLY (not paper-faithful). If set, each feature
        # starts selected with probability init_p instead of the uniform
        # init's 0.5 (Neggaz Eq.1). Used to test whether a high-count basin
        # (e.g. around the paper's 91/122) exists under the stated fitness.
        self.init_p           = init_p

        # Populated after fit()
        self.selected_indices_ = None
        self.best_mask_        = None
        self.best_fitness_     = None
        self.fitness_history_  = []

    # ── Fitness evaluation ────────────────────────────────────────────────────

    @staticmethod
    def _stratified_choice(y, n, rng):
        """
        Class-proportional subsample of ~n indices with at least 1 sample
        per class. Plain uniform sampling on heavily imbalanced data (e.g.
        AWID: 99.3% Normal) yields almost no attack rows, so the k-NN error
        term would measure Normal-vs-Normal only.
        """
        classes, counts = np.unique(y, return_counts=True)
        total = len(y)
        parts = []
        for cls, cnt in zip(classes, counts):
            k = min(int(cnt), max(1, int(round(n * cnt / total))))
            cls_idx = np.where(y == cls)[0]
            parts.append(rng.choice(cls_idx, k, replace=False))
        return np.concatenate(parts)

    def _evaluate(self, X_tr, y_tr, X_val, y_val, mask, rng=None):
        """
        Compute fitness for one binary feature mask.

        Returns 1.0 (worst) if no features are selected so the algorithm
        naturally avoids the empty-subset degenerate case.

        If max_eval_samples is set, a random subsample is used for the KNN
        fit to reduce runtime on large datasets (e.g. NSL-KDD with 80k rows).
        The validation set is also subsampled proportionally.
        """
        n_selected = int(mask.sum())
        n_total    = len(mask)

        if n_selected == 0:
            return 1.0

        # Stratified subsample of training data for faster KNN evaluation
        if self.max_eval_samples is not None and len(X_tr) > self.max_eval_samples:
            idx = self._stratified_choice(y_tr, self.max_eval_samples, rng)
            Xf, yf = X_tr[idx][:, mask], y_tr[idx]
        else:
            Xf, yf = X_tr[:, mask], y_tr

        # Stratified validation subsample (capped at 20% of eval size)
        n_val_cap = max(500, self.max_eval_samples // 5) if self.max_eval_samples else len(X_val)
        if len(X_val) > n_val_cap:
            vidx = self._stratified_choice(y_val, n_val_cap, rng)
            Xv, yv = X_val[vidx][:, mask], y_val[vidx]
        else:
            Xv, yv = X_val[:, mask], y_val

        clf = KNeighborsClassifier(n_neighbors=self.knn_k, n_jobs=-1)
        clf.fit(Xf, yf)

        if self.fitness_metric == "macro_recall":
            # FIX (Decision 63/65, not paper-faithful). Plain accuracy is a bad
            # objective on this problem for two compounding reasons:
            #   1. It saturates. In-distribution 5-NN accuracy is 99.4-99.8% for
            #      almost any reasonable subset, so the error term shrinks to
            #      0.002-0.024 and the nominally-1% sparsity term becomes
            #      43% (NSL-KDD) to 59% (AWID) of the total objective. The search
            #      then optimises for FEWER features rather than better ones --
            #      measurably so: all 122 NSL-KDD features score error 0.01050
            #      against the selected 51's 0.01150, yet lose on fitness.
            #   2. It is majority-dominated. On AWID's ~91%-Normal validation
            #      subsample a subset that separates Normal from attacks while
            #      confusing Injection/Impersonation/Flooding still scores ~0.99.
            # Macro-recall weights every class equally and does not saturate, so
            # it fixes both at once: the error term regains a usable range and
            # the sparsity weight returns to the ~1% it was declared to be.
            yp = clf.predict(Xv)
            recalls = []
            for c in np.unique(yv):
                m = yv == c
                recalls.append(float((yp[m] == c).mean()) if m.any() else 0.0)
            error = 1.0 - float(np.mean(recalls))
        else:
            # Paper-faithful: unweighted accuracy (Eq.11 as written).
            error = 1.0 - clf.score(Xv, yv)

        return self.alpha * error + self.beta * (n_selected / n_total)

    # ── Main optimization loop ────────────────────────────────────────────────

    def fit(self, X, y):
        """
        Run HGSO feature selection on (X, y).

        X and y should be the full training set as returned by the
        preprocessing pipeline. An internal 80/20 split is created here
        purely for fitness evaluation; HGSO never sees the test set.
        """
        rng = np.random.default_rng(self.random_state)
        n_features = X.shape[1]

        # 80/20 internal hold-out (from training data only)
        X_tr, X_val, y_tr, y_val = train_test_split(
            X, y,
            test_size=self.val_split,
            random_state=self.random_state,
            stratify=y,
        )

        if self.verbose:
            print(f"  Internal split: {X_tr.shape[0]} train / {X_val.shape[0]} val")
            print(f"  Searching over {n_features} features "
                  f"({self.n_agents} agents, {self.max_iter} iterations)\n")

        # ── Initialise population and gas properties (Neggaz Eq.1-2) ─────────
        if self.init_p is None:
            # Faithful: uniform on [0,1] (Eq.1), expected 50% selection
            positions = rng.uniform(0.0, 1.0, (self.n_agents, n_features))
        else:
            # Diagnostic biased init: selected features start in (0.5, 1],
            # unselected in [0, 0.5); expected fraction selected = init_p
            sel = rng.uniform(0, 1, (self.n_agents, n_features)) < self.init_p
            positions = np.where(
                sel,
                rng.uniform(0.5, 1.0, (self.n_agents, n_features)),
                rng.uniform(0.0, 0.5, (self.n_agents, n_features)),
            )
            if self.verbose:
                print(f"  [DIAGNOSTIC] biased init: init_p={self.init_p} "
                      f"(expected ~{int(self.init_p * n_features)}/{n_features} selected)")
        # Round-robin cluster assignment
        cluster_ids = np.array([i % self.n_clusters for i in range(self.n_agents)])
        # Gas properties, each scaled by its own constant (Eq.2):
        #   H0_j  = l1 * rand   Henry's constant, one per cluster
        #   P0_ij = l2 * rand   partial pressure, one per particle
        #   C0_j  = l3 * rand   decay constant, one per cluster
        H = self.l1 * rng.uniform(0.0, 1.0, self.n_clusters)
        P = self.l2 * rng.uniform(0.0, 1.0, self.n_agents)
        C = self.l3 * rng.uniform(0.0, 1.0, self.n_clusters)

        # Initial fitness evaluation
        fitness = np.array([
            self._evaluate(X_tr, y_tr, X_val, y_val, positions[i] > THRESHOLD, rng)
            for i in range(self.n_agents)
        ])

        best_idx       = int(np.argmin(fitness))
        best_pos       = positions[best_idx].copy()
        best_fitness   = float(fitness[best_idx])
        no_improve_cnt = 0
        self.fitness_history_.clear()

        if self.verbose:
            n_sel = int((best_pos > THRESHOLD).sum())
            print(f"  Init  | best_fitness={best_fitness:.6f} | selected={n_sel}/{n_features}")

        # ── Iteration ─────────────────────────────────────────────────────────
        for t in range(1, self.max_iter + 1):

            # Temperature schedule (Neggaz Eq.3): T(t) = exp(-t / t_max)
            T_t = np.exp(-t / self.max_iter)

            # Update Henry's constant per cluster (Eq.3):
            # H_j(t+1) = H_j(t) * exp(-C_j * (1/T(t) - 1/T0)),  C_j = l3 * rand
            T_safe = max(T_t, 1e-10)
            H = H * np.exp(-C * (1.0 / T_safe - 1.0 / T0))

            # Solubility per particle (Eq.4): S_ij = K * H_j * P_ij
            S = self.k_const * H[cluster_ids] * P   # shape: (n_agents,)

            # Per-cluster best positions
            cluster_bests = {}
            for j in range(self.n_clusters):
                members = np.where(cluster_ids == j)[0]
                cb_i    = members[np.argmin(fitness[members])]
                cluster_bests[j] = positions[cb_i].copy()

            # Update each agent (Eq.5)
            for i in range(self.n_agents):
                j = cluster_ids[i]

                # Direction flag F = +/-1 ("flagging purpose to control search
                # direction", Neggaz Sec.2.1) — random per agent per iteration
                flag = 1 if rng.uniform() < 0.5 else -1

                r1, r2 = rng.uniform(0.0, 1.0, 2)

                # gamma (Eq.5): gamma = beta * exp(-(F_best + eps) / (F_i + eps))
                # Bad agents (F_i >> F_best): ratio -> 0 -> gamma ~ beta
                # Best agent  (F_i ~ F_best): ratio ~ 1  -> gamma ~ beta * e^-1
                gamma_i = self.beta_move * np.exp(
                    -(best_fitness + self.epsilon) / (fitness[i] + self.epsilon)
                )

                # Position update (Eq.5):
                #   x += F*r1*gamma*(x_cluster_best - x)
                #      + F*r2*alpha*(S_i * x_global_best - x)
                # Note: S_i multiplies x_global_best INSIDE the parentheses —
                # the pull target is the solubility-scaled global best.
                delta = (
                    flag * r1 * gamma_i * (cluster_bests[j] - positions[i])
                    + flag * r2 * self.alpha_move * (S[i] * best_pos - positions[i])
                )

                # Clip to [0, 1] — positions represent selection probability
                positions[i] = np.clip(positions[i] + delta, 0.0, 1.0)
                fitness[i] = self._evaluate(
                    X_tr, y_tr, X_val, y_val, positions[i] > THRESHOLD, rng
                )

                # Update global best
                if fitness[i] < best_fitness:
                    best_fitness   = float(fitness[i])
                    best_pos       = positions[i].copy()
                    no_improve_cnt = 0

            # ── Escape from local optimum (Eq.6) ──────────────────────────────
            # Re-initialize the N_w worst agents uniformly at random.
            # N_w = N * (rand * (M2 - M1) + M1)  ->  1 to 2 agents for N=10.
            n_worst = max(1, int(round(
                self.n_agents * (rng.uniform() * (self.m2 - self.m1) + self.m1)
            )))
            worst_idx = np.argsort(fitness)[-n_worst:]
            for wi in worst_idx:
                positions[wi] = rng.uniform(0.0, 1.0, n_features)
                P[wi] = self.l2 * rng.uniform()      # fresh partial pressure
                fitness[wi] = self._evaluate(
                    X_tr, y_tr, X_val, y_val, positions[wi] > THRESHOLD, rng
                )
                if fitness[wi] < best_fitness:
                    best_fitness   = float(fitness[wi])
                    best_pos       = positions[wi].copy()
                    no_improve_cnt = 0

            self.fitness_history_.append(best_fitness)
            no_improve_cnt += 1

            if self.verbose and (t == 1 or t % 10 == 0):
                n_sel = int((best_pos > THRESHOLD).sum())
                print(f"  Iter {t:>3}/{self.max_iter} | "
                      f"best_fitness={best_fitness:.6f} | "
                      f"selected={n_sel}/{n_features}")

            # Early stopping
            if self.patience is not None and no_improve_cnt >= self.patience:
                if self.verbose:
                    n_sel = int((best_pos > THRESHOLD).sum())
                    print(f"  Early stop at iter {t} "
                          f"(no improvement for {self.patience} iters) | "
                          f"selected={n_sel}/{n_features}")
                break

        # ── Store results ─────────────────────────────────────────────────────
        # Keep the continuous best position. Eq.10's 0.5 threshold discards it,
        # but it is the search's own ranking of feature usefulness, and
        # retaining it means any forced feature count can be derived later
        # WITHOUT rerunning the (70+ minute) search. Added 2026-07-28.
        self.best_position_    = best_pos.copy()

        if self.force_k is not None:
            # FORCED COUNT (not paper-faithful; supervisor request 2026-07-28).
            # Same search, different binarisation: instead of thresholding at
            # 0.5, take the force_k highest-ranked features. Equivalent to
            # moving the threshold to the force_k-th largest position value.
            k = min(int(self.force_k), len(best_pos))
            order = np.argsort(-best_pos)
            mask = np.zeros(len(best_pos), dtype=bool)
            mask[order[:k]] = True
            self.best_mask_ = mask
            if self.verbose:
                nat = int((best_pos > THRESHOLD).sum())
                print(f"  [force_k] binarising to top-{k} by position "
                      f"(threshold-0.5 selection would give {nat})")
        else:
            self.best_mask_ = best_pos > THRESHOLD

        self.selected_indices_ = np.where(self.best_mask_)[0]
        self.best_fitness_     = best_fitness

        if self.verbose:
            print(f"\n  HGSO complete.")
            print(f"  Selected {len(self.selected_indices_)}/{n_features} features.")
            print(f"  Best fitness: {best_fitness:.6f}")

        return self

    # ── Transform ─────────────────────────────────────────────────────────────

    def transform(self, X):
        """Apply the learned feature mask to X."""
        if self.selected_indices_ is None:
            raise RuntimeError("HGSO has not been fitted. Call fit() first.")
        return X[:, self.selected_indices_]

    def fit_transform(self, X, y):
        return self.fit(X, y).transform(X)


# ── Dataset runner ─────────────────────────────────────────────────────────────

def run_on_dataset(dataset_key: str, load_existing: bool = False, notes: str = ""):
    """Load preprocessed arrays, run HGSO, save reduced arrays and mask."""

    in_dir  = os.path.join(DATA_DIR, dataset_key)
    suffix  = "_hgso" + (f"_{VARIANT}" if VARIANT else "")
    out_dir = os.path.join(DATA_DIR, dataset_key + suffix)
    os.makedirs(out_dir, exist_ok=True)

    result_path = os.path.join(out_dir, "hgso_result.pkl")

    print("=" * 60)
    print(f"  HGSO Feature Selection -- {dataset_key.upper()}")
    print("=" * 60)

    # ── Check for existing result ─────────────────────────────────────────────
    if load_existing and os.path.exists(result_path):
        print("  Loading existing HGSO result (--load flag set).")
        with open(result_path, "rb") as f:
            saved = pickle.load(f)
        selected = saved["selected_indices"]
        print(f"  Selected {len(selected)} features.")
        _report_and_save(dataset_key, in_dir, out_dir, selected, saved)
        return True

    # ── Load preprocessed data ────────────────────────────────────────────────
    for fname in ["train_X.npy", "train_y.npy", "test_X.npy", "test_y.npy"]:
        if not os.path.exists(os.path.join(in_dir, fname)):
            print(f"  [XX] Missing: {in_dir}/{fname}")
            print(f"       Run preprocessing.py --dataset {dataset_key} first.")
            return False

    train_X = np.load(os.path.join(in_dir, "train_X.npy"))
    train_y = np.load(os.path.join(in_dir, "train_y.npy"))
    test_X  = np.load(os.path.join(in_dir, "test_X.npy"))
    test_y  = np.load(os.path.join(in_dir, "test_y.npy"))

    print(f"  Loaded: train={train_X.shape}, test={test_X.shape}")

    with open(os.path.join(in_dir, "meta.pkl"), "rb") as f:
        meta = pickle.load(f)

    n_features = train_X.shape[1]
    expected   = EXPECTED_SELECTED.get(dataset_key)

    # ── Filter invalid and empty-class labels before HGSO ─────────────────────
    # sklearn's train_test_split with stratify=y requires every class to have
    # at least 2 samples. For AWID, class 1 (Injection) is absent from the
    # training files provided, so we must exclude it. Label -1 (unmapped rows)
    # is also excluded here.
    from collections import Counter
    label_counts = Counter(train_y.tolist())
    valid_classes = {lbl for lbl, cnt in label_counts.items() if lbl >= 0 and cnt >= 2}
    valid_mask = np.isin(train_y, sorted(valid_classes))
    n_removed  = int((~valid_mask).sum())
    if n_removed > 0:
        removed_labels = {lbl: cnt for lbl, cnt in label_counts.items()
                         if lbl not in valid_classes}
        print(f"  Filtering {n_removed} rows with invalid/empty-class labels: "
              f"{removed_labels}")
        train_X = train_X[valid_mask]
        train_y = train_y[valid_mask]

    # ── Run HGSO ──────────────────────────────────────────────────────────────
    # For large datasets (>100K rows), subsample to 5K per fitness evaluation
    # to keep runtime tractable. AWID has 662K training rows; full k-NN on
    # those rows per iteration would take days. The 5K stratified subsample
    # (drawn fresh each call) still captures class diversity and converges well.
    n_train = len(train_X)
    eval_samples = MAX_EVAL_SAMPLES  # module default (None = no subsampling)
    if n_train > 500_000 and eval_samples is None:
        eval_samples = 5000
        print(f"  Large dataset ({n_train:,} rows): using {eval_samples}-sample "
              f"subsample per k-NN fitness evaluation.")
    print()
    t_start = time.time()

    selector = HGSO(verbose=True, max_eval_samples=eval_samples,
                    force_k=FORCE_K, beta=BETA,
                    fitness_metric=FITNESS_METRIC)
    selector.fit(train_X, train_y)

    elapsed = time.time() - t_start
    print(f"\n  Runtime: {elapsed/60:.1f} min ({elapsed:.0f} s)")

    selected = selector.selected_indices_

    # Validation against paper
    if expected is not None:
        marker = "[OK]" if len(selected) == expected else "[!!]"
        print(f"  {marker} Paper expects {expected} features; "
              f"got {len(selected)} features.")

    # ── Save ──────────────────────────────────────────────────────────────────
    saved = {
        "selected_indices":  selected,
        "best_mask":         selector.best_mask_,
        "best_position":     selector.best_position_,
        "force_k":           FORCE_K,
        "fitness_metric":    FITNESS_METRIC,
        "best_fitness":      selector.best_fitness_,
        "fitness_history":   selector.fitness_history_,
        "n_features_before": n_features,
        "n_features_after":  len(selected),
        "runtime_s":         elapsed,
        "dataset":           dataset_key,
    }
    with open(result_path, "wb") as f:
        pickle.dump(saved, f)
    print(f"  HGSO result saved to {out_dir}/hgso_result.pkl")

    _report_and_save(dataset_key, in_dir, out_dir, selected, saved)

    # Also save fitness history as plain numpy for easy plotting
    np.save(os.path.join(out_dir, "fitness_history.npy"),
            np.array(selector.fitness_history_))

    run_config = {
        "n_agents": selector.n_agents, "max_iter": selector.max_iter,
        "n_clusters": selector.n_clusters, "random_state": selector.random_state,
        "init_p": selector.init_p, "eval_samples": eval_samples,
        "n_features_before": n_features,
    }
    fitness_note = f"best_fitness={selector.best_fitness_:.6f}, {len(selected)}/{n_features} features selected"
    full_notes = f"{fitness_note}. {notes}".strip()
    run_logger.log_run(dataset=dataset_key, model="hgso", config=run_config,
                       results=saved, variant=f"{len(selected)}feat",
                       notes=full_notes, model_src_path=result_path)

    return True


def _report_and_save(dataset_key, in_dir, out_dir, selected, saved):
    """Reduce train/test arrays to selected features and save."""

    train_X = np.load(os.path.join(in_dir, "train_X.npy"))
    train_y = np.load(os.path.join(in_dir, "train_y.npy"))
    test_X  = np.load(os.path.join(in_dir, "test_X.npy"))
    test_y  = np.load(os.path.join(in_dir, "test_y.npy"))

    train_X_sel = train_X[:, selected]
    test_X_sel  = test_X[:, selected]

    np.save(os.path.join(out_dir, "train_X.npy"), train_X_sel.astype(np.float32))
    np.save(os.path.join(out_dir, "train_y.npy"), train_y)
    np.save(os.path.join(out_dir, "test_X.npy"),  test_X_sel.astype(np.float32))
    np.save(os.path.join(out_dir, "test_y.npy"),  test_y)

    print(f"\n  Reduced arrays saved to {out_dir}/")
    print(f"    train_X: {train_X.shape} -> {train_X_sel.shape}")
    print(f"    test_X : {test_X.shape} -> {test_X_sel.shape}")

    # Print selected feature names if available
    meta_path = os.path.join(in_dir, "meta.pkl")
    if os.path.exists(meta_path):
        with open(meta_path, "rb") as f:
            meta = pickle.load(f)
        feature_names = meta.get("feature_names")
        if feature_names is not None:
            sel_names = [feature_names[i] for i in selected]
            print(f"\n  Selected feature names ({len(sel_names)}):")
            for i, name in enumerate(sel_names):
                print(f"    [{i:>3}] {name}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="HGSO feature selection (Phase 4)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python hgso.py --dataset nslkdd
  python hgso.py --dataset unsw
  python hgso.py --dataset all
  python hgso.py --dataset nslkdd --load   # reload saved result, no re-run
        """
    )
    parser.add_argument(
        "--dataset", default="all",
        help="Which dataset to process: nslkdd, unsw, awid, unsw_official, "
             "or all. Any key with a data/processed/<key>/ directory works."
    )
    parser.add_argument(
        "--load", action="store_true",
        help="Load saved HGSO result instead of re-running optimization"
    )
    parser.add_argument(
        "--notes", type=str, default="",
        help="Free-text note on what's different about this run, saved with "
             "the run in results_log.csv"
    )
    parser.add_argument(
        "--force_k", type=int, default=None,
        help="NOT paper-faithful: binarise to exactly this many features "
             "(top-k by final position) instead of Eq.10's >0.5 rule. Used to "
             "test whether the paper's larger counts (91 NSL-KDD, 164 UNSW) "
             "are themselves the source of its advantage.")
    parser.add_argument(
        "--variant", type=str, default=None,
        help="Suffix for the output directory, e.g. --variant k91 writes to "
             "data/processed/{dataset}_hgso_k91/. Keeps forced-count runs from "
             "overwriting the paper-faithful arrays.")
    parser.add_argument(
        "--fitness", choices=["accuracy", "macro_recall"], default="accuracy",
        help="Fitness error term. 'accuracy' reproduces Eq.11 as written; "
             "'macro_recall' weights classes equally and does not saturate, "
             "fixing the objective defects in Decision 63.")
    parser.add_argument(
        "--beta", type=float, default=None,
        help="Override the fitness sparsity weight w2 (default 0.01). "
             "--beta 0 removes the feature-count penalty entirely.")
    args = parser.parse_args()

    global FORCE_K, VARIANT, BETA, FITNESS_METRIC
    FITNESS_METRIC = args.fitness
    FORCE_K = args.force_k
    VARIANT = args.variant
    if args.beta is not None:
        BETA = args.beta

    datasets = (
        ["nslkdd", "unsw", "awid"] if args.dataset == "all"
        else [args.dataset]
    )

    results = {}
    for ds in datasets:
        in_dir = os.path.join(DATA_DIR, ds)
        if not os.path.exists(in_dir):
            print(f"\n  [SKIP] {ds.upper()} -- preprocessed data not found at {in_dir}")
            results[ds] = False
            continue
        results[ds] = run_on_dataset(ds, load_existing=args.load, notes=args.notes)

    print("\n" + "=" * 60)
    print("  Summary")
    print("=" * 60)
    for ds, ok in results.items():
        marker2 = "[OK]" if ok else "[XX]" if ok is False else "[--]"
        print(f"  {marker2} {ds.upper()}")
    print("=" * 60)


if __name__ == "__main__":
    main()
