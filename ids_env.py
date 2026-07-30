"""
ids_env.py
Gymnasium-compatible intrusion detection environment.

Wraps preprocessed (or HGSO-selected) network traffic arrays into a standard
RL environment. One episode = one full pass through the dataset. Samples
are shuffled at the start of each episode. The environment terminates
(terminated=True) when every sample in the split has been presented once.

State  : feature vector of one network flow (np.float32, shape=(n_features,))
Action : predicted traffic class (int in [0, n_classes))
Reward : configurable per model — see reward functions below

Reward functions
----------------
a3c_reward   — IA3C (Zhou 2021):               +3 correct, -3 incorrect
ppo_reward   — DRL-IDS (Tharewal 2022):        asymmetric 4-case reward
dql_reward   — DQL (Alavizadeh 2022):          +1 correct, 0 incorrect
a3cad_reward — A3CAD (Dong 2024, paper-stated): +1 correct, 0 incorrect

Data routing (make_env)
-----------------------
  IA3C, DRL-IDS, DQL -> preprocessed data:  data/processed/{dataset}/
  A3CAD (default)    -> HGSO-selected data: data/processed/{dataset}_hgso/
  A3CAD (no_hgso)    -> preprocessed data:  data/processed/{dataset}/

Only A3CAD uses HGSO-selected features. All three baselines use the full
preprocessed feature set. A3CAD is also compared against itself without
HGSO (use_hgso=False) to quantify HGSO's contribution.

Usage
-----
    from ids_env import make_env

    # Baseline (preprocessed data)
    env = make_env("nslkdd", model="ia3c")

    # A3CAD with HGSO (default)
    env = make_env("nslkdd", model="a3cad")

    # A3CAD without HGSO (ablation)
    env = make_env("nslkdd", model="a3cad", use_hgso=False)

    obs, info = env.reset()
    while True:
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        if terminated:
            break
"""

import os
import pickle
import numpy as np
import gymnasium as gym
from gymnasium import spaces


# ── Reward functions ──────────────────────────────────────────────────────────

def ia3c_reward(action: int, true_label: int, n_classes: int) -> float:
    """
    IA3C reward (Zhou 2021, KDD environment, verbatim): "If the (a_hat_t)
    matches (a*_t), instant reward (r_t) of 1 is given, otherwise the
    reward is 0."
    NOTE: the +-5/+-1 scheme elsewhere in Zhou belongs to their separate
    sliding-window TIME-SERIES experiment, not the KDD environment.
    """
    return 1.0 if action == true_label else 0.0


def a3c_reward(action: int, true_label: int, n_classes: int) -> float:
    """
    LEGACY (Decision 35): +3/-3 was previously misattributed to Zhou 2021.
    Kept only so old experiments remain reproducible. Do not use for IA3C.
    """
    return 3.0 if action == true_label else -3.0


def ppo_reward(action: int, true_label: int, n_classes: int) -> float:
    """
    DRL-IDS reward (Tharewal 2022, Table 1).
    Class 0 is Normal; all other classes are attacks.

    Correct attack + correct type  : +1.0
    Missed attack or wrong type    : -1.0
    Correct Normal (no alarm)      : +0.1  (small positive — prevents Normal-
                                            class collapse; not in original
                                            paper but required for stable
                                            training on imbalanced data)
    False alarm (Normal as attack) : -0.5
    """
    is_attack   = true_label != 0
    pred_attack = action != 0

    if is_attack and action == true_label:
        return 1.0
    elif is_attack:
        return -1.0
    elif not is_attack and not pred_attack:
        return 0.1
    else:
        return -0.5


def dql_reward(action: int, true_label: int, n_classes: int) -> float:
    """
    DQL reward (Alavizadeh 2022, Section 3).
    +1 if predicted label matches ground truth, 0 otherwise.
    """
    return 1.0 if action == true_label else 0.0


def a3cad_reward(action: int, true_label: int, n_classes: int) -> float:
    """
    A3CAD reward (Dong 2024, Section "Model Detection").
    "If the best label value and the true label value are consistent,
    the reward r is obtained and the reward is 1." (paper, verbatim)
    +1 correct, 0 incorrect.
    """
    return 1.0 if action == true_label else 0.0


REWARD_FNS = {
    "ia3c":  ia3c_reward,   # Zhou 2021 KDD env: +1/0 (verbatim; Decision 35)
    "ppo":   ppo_reward,    # Tharewal 2022: asymmetric 4-case
    "dql":   dql_reward,    # Alavizadeh 2022: +1/0
    "a3cad": a3cad_reward,  # Dong 2024: +1/0 (paper-stated)
    # Legacy alias kept for backward compatibility (misattributed +3/-3)
    "a3c":   a3c_reward,
}

# Which models default to HGSO-selected features.
# Only A3CAD uses HGSO. Baselines (ia3c, ppo, dql) use preprocessed directly.
_HGSO_DEFAULT = {
    "ia3c":  False,
    "ppo":   False,
    "dql":   False,
    "a3cad": True,
    "a3c":   False,
}


# ── Environment ───────────────────────────────────────────────────────────────

class IDSEnvironment(gym.Env):
    """
    Gymnasium environment for network intrusion detection.

    One episode = one full sequential pass through the dataset.
    At each reset(), the sample order is reshuffled. The episode
    terminates (terminated=True) once all n_samples have been presented.

    Parameters
    ----------
    X : np.ndarray, shape (n_samples, n_features)
        Feature matrix. Min-max normalised.
    y : np.ndarray, shape (n_samples,)
        Integer class labels starting from 0.
    reward_fn : callable(action, true_label, n_classes) -> float
        Reward function. Pass one of a3c_reward, ppo_reward, dql_reward,
        a3cad_reward, or any callable with the same signature.
    n_classes : int or None
        Total number of classes. If None, inferred as y.max() + 1.
        Pass explicitly when some classes are absent from this split
        (e.g. AWID training data has no Injection samples, label 1).
    shuffle : bool
        Whether to shuffle sample order at the start of each episode.
        Default True. Set False for deterministic evaluation.
    seed : int
        Base random seed. Can be overridden per reset() call.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        X: np.ndarray,
        y: np.ndarray,
        reward_fn=a3c_reward,
        n_classes: int = None,
        shuffle: bool = True,
        seed: int = 42,
    ):
        super().__init__()

        self.X          = X.astype(np.float32)
        self.y          = y.astype(np.int64)
        self.reward_fn  = reward_fn
        self.shuffle    = shuffle
        self.n_samples  = len(X)
        self.n_features = X.shape[1]
        self.n_classes  = n_classes if n_classes is not None else int(y.max()) + 1

        self.observation_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(self.n_features,),
            dtype=np.float32,
        )
        self.action_space = spaces.Discrete(self.n_classes)

        self._rng   = np.random.default_rng(seed)
        self._order = np.arange(self.n_samples)
        self._ptr   = self.n_samples  # triggers shuffle on first reset()

    # ── Gymnasium API ─────────────────────────────────────────────────────────

    def reset(self, *, seed: int = None, options: dict = None):
        """
        Start a new episode.

        Shuffles sample order (if shuffle=True) and returns the first
        observation with its true label in info.

        Returns
        -------
        obs  : np.ndarray, shape (n_features,)
        info : dict with key "true_label"
        """
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        if self.shuffle:
            self._rng.shuffle(self._order)
        self._ptr = 0
        obs  = self._obs_at(self._ptr)
        info = {"true_label": int(self.y[self._order[self._ptr]])}
        return obs, info

    def step(self, action: int):
        """
        Take one step in the environment.

        Computes reward for the given action against the true label of
        the current sample, then advances to the next sample.

        Parameters
        ----------
        action : int
            Predicted class index.

        Returns
        -------
        obs        : np.ndarray   — next observation (zeros if terminated)
        reward     : float        — reward for this step
        terminated : bool         — True when all samples have been seen
        truncated  : bool         — always False (no time limit)
        info       : dict         — true_label, correct flag, episode position
        """
        true_label = int(self.y[self._order[self._ptr]])
        reward     = self.reward_fn(int(action), true_label, self.n_classes)

        self._ptr += 1
        terminated = self._ptr >= self.n_samples
        truncated  = False

        if terminated:
            obs = np.zeros(self.n_features, dtype=np.float32)
        else:
            obs = self._obs_at(self._ptr)

        info = {
            "true_label": true_label,
            "correct":    int(action) == true_label,
            "step":       self._ptr,
            "n_samples":  self.n_samples,
        }
        return obs, reward, terminated, truncated, info

    def _obs_at(self, ptr: int) -> np.ndarray:
        return self.X[self._order[ptr]].copy()

    def render(self):
        pass

    def close(self):
        pass


# ── Factory function ──────────────────────────────────────────────────────────

BASE     = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE, "data", "processed")


def make_env(
    dataset_key: str,
    model: str,
    split: str = "train",
    shuffle: bool = True,
    seed: int = 42,
    use_hgso: bool = None,
    hgso_variant: str = None,
) -> IDSEnvironment:
    """
    Load data arrays and return a configured IDSEnvironment.

    Data routing
    ------------
    - IA3C, DRL-IDS (ppo), DQL: preprocessed data (data/processed/{dataset}/)
    - A3CAD with use_hgso=True (default): HGSO-selected (data/processed/{dataset}_hgso/)
    - A3CAD with use_hgso=False: preprocessed data (ablation — A3CAD without HGSO)

    Parameters
    ----------
    dataset_key : str
        "nslkdd", "unsw", or "awid".
    model : str
        "ia3c", "ppo", "dql", or "a3cad".
    split : str
        "train" or "test". Default "train".
    shuffle : bool
        Shuffle samples each episode. Default True.
        Set False for deterministic test-set evaluation.
    seed : int
        Random seed for sample order. Default 42.
    use_hgso : bool or None
        Override the default HGSO routing for this model.
        If None (default), uses _HGSO_DEFAULT[model].
        Relevant mainly for A3CAD: True = HGSO features, False = preprocessed.
    hgso_variant : str or None
        If set (e.g. "seed123"), loads from data/processed/{dataset}_hgso_{variant}/
        instead of the default data/processed/{dataset}_hgso/. Lets alternate HGSO
        restarts (different seeds/feature masks) be evaluated without overwriting
        the default seed-42 arrays. Ignored when use_hgso is False.

    Returns
    -------
    IDSEnvironment

    Raises
    ------
    FileNotFoundError  if data arrays are not found.
    ValueError         if model string is unrecognised.
    """
    reward_fn = REWARD_FNS.get(model)
    if reward_fn is None:
        raise ValueError(
            f"Unknown model '{model}'. Valid options: {list(REWARD_FNS)}"
        )

    # Determine data directory
    if use_hgso is None:
        use_hgso = _HGSO_DEFAULT.get(model, False)

    if use_hgso:
        suffix = f"_hgso_{hgso_variant}" if hgso_variant else "_hgso"
        data_dir = os.path.join(DATA_DIR, f"{dataset_key}{suffix}")
        dir_label = f"{dataset_key}{suffix}"
    else:
        data_dir = os.path.join(DATA_DIR, dataset_key)
        dir_label = dataset_key

    X_path = os.path.join(data_dir, f"{split}_X.npy")
    y_path = os.path.join(data_dir, f"{split}_y.npy")

    if not os.path.exists(X_path):
        if use_hgso:
            hint = f"Run: python hgso.py --dataset {dataset_key}"
        else:
            hint = f"Run: python preprocessing.py --dataset {dataset_key}"
        raise FileNotFoundError(
            f"Data arrays not found at {data_dir}. {hint}"
        )

    X = np.load(X_path)
    y = np.load(y_path, allow_pickle=True)

    # Drop rows with invalid labels (unmapped rows are stored as -1, e.g. 3
    # AWID training rows). Negative labels would negative-index policy tensors
    # during training (label -1 silently selects the LAST class) and can never
    # be predicted, so they are excluded from every split.
    keep = y >= 0
    n_dropped = int((~keep).sum())
    if n_dropped > 0:
        X, y = X[keep], y[keep]
        print(f"  [ids_env] Dropped {n_dropped} rows with invalid (<0) labels "
              f"from {dir_label}/{split}")

    # Load n_classes from meta so classes absent from this split are counted.
    # (e.g. AWID training has no Injection samples but test set does —
    # action space must cover all 4 classes)
    n_classes = None
    meta_path = os.path.join(DATA_DIR, dataset_key, "meta.pkl")
    if os.path.exists(meta_path):
        with open(meta_path, "rb") as f:
            meta = pickle.load(f)
        class_names = meta.get("class_names")
        if class_names is not None:
            n_classes = len(class_names)

    return IDSEnvironment(
        X, y,
        reward_fn=reward_fn,
        n_classes=n_classes,
        shuffle=shuffle,
        seed=seed,
    )
