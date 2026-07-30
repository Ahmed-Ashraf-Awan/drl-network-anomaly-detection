"""
a3cad_ext.py — REPRODUCTION+ extensions to A3CAD (Phase D hypothesis ladder).

Everything here is BEYOND Dong 2024's text. `a3cad.py` remains the faithful
reference implementation and is not modified by this module; nothing in here
is ever reported as if it were the paper's method. Each mechanism sits behind
its own flag, is off by default, and writes to its own output path.

Mechanisms
----------
H1  reward="invfreq"    — reward for a correct call scaled by inverse class
                          frequency. Lopez-Martin et al. 2020 identify class-
                          blind rewards as the cause of DRL-IDS agents learning
                          that "it is more profitable to be correct on majority
                          classes"; inverse-frequency reward is their remedy.
H2  reward="asymmetric" — missed attacks penalised harder than false alarms.
                          Precedent inside this project: Decision 15 fixed
                          exactly this failure in DRL-IDS (ppo_reward).
H3  logit_adjust=TAU    — post-hoc: subtract TAU*log(class prior) at inference
                          (Menon et al. 2021, "Long-tail learning via logit
                          adjustment"). Training-free; applied to a trained
                          model, so it costs one forward pass.
H5  resample="subtype"  — class-balanced resampling operates at SUBTYPE
                          granularity instead of class granularity. Motivated
                          by Decision 42: 89% of training R2L is `warezclient`,
                          which never appears in KDDTest+, so class-level
                          balancing sends most of the upweighted R2L mass to a
                          subtype with zero test relevance, while
                          `guess_passwd` (53 train rows / 1231 test rows) stays
                          starved. Measured test recall for guess_passwd under
                          class-level balancing: 0.038.

Refactored 2026-07-30: this module previously carried a verbatim copy of
`fit()`. `a3cad.py` now exposes `_epoch_indices()` and `_worker_fn()` hooks, so
only the sampling override lives here and there is exactly one training loop in
the codebase. The duplication existed because a batch was executing against
`a3cad.py` when this module was first written; keeping it after that was
technical debt, since three near-identical loops could silently drift apart.
"""
import numpy as np
import torch

from a3cad import A3CAD


# ---- Reward functions (H1, H2) ---------------------------------------------

def make_invfreq_reward(class_counts, power=0.5, max_ratio=None):
    """H1. Correct call on class c is worth w_c; incorrect is worth 0.

        w_c ∝ (N / n_c) ** power,  normalised so E_train[w] = 1.

    `power` is essential, not cosmetic. At power=1.0 on NSL-KDD the weights
    span 1770:1 (Normal 0.003 vs U2R 4.79) and training collapses outright —
    measured on the shift-validation split, 1 epoch: Normal recall 0.000, DoS
    0.000, accuracy 0.060, with nearly everything predicted R2L. Smoothed
    exponents (0.25-0.5) are the standard remedy in the long-tail literature
    (Cui et al. 2019 use an equivalent "effective number" smoothing).

    Normalisation is by the FREQUENCY-weighted mean, so a random training
    sample earns expected reward 1 — matching the scale of the faithful +1/0
    reward and preserving the bounded-value argument behind gamma=0
    (Decision 33). Note this fixes the reward SCALE, not the class RATIO;
    only `power` (or `max_ratio`) controls the ratio.

    `max_ratio` optionally clips w_max/w_min. Worth using on NSL-KDD because
    U2R is 0.04% of training but only 52 of 22,544 test rows — perfect U2R
    recall is worth +0.19pp of accuracy, so paying a large majority-class
    penalty to chase it is a bad trade (Decision 41).
    """
    counts = np.asarray(class_counts, dtype=np.float64)
    counts = np.maximum(counts, 1.0)
    freq = counts / counts.sum()

    w = (counts.sum() / counts) ** power
    if max_ratio is not None:
        w = np.clip(w, w.min(), w.min() * max_ratio)
    w = w / float((freq * w).sum())      # E_train[w] = 1
    w = w.astype(np.float32)

    def reward(action, true_label, n_classes):
        return float(w[true_label]) if action == true_label else 0.0

    reward.weights = w
    return reward


def make_asymmetric_reward(r_attack=1.0, r_normal=1.0,
                           p_missed_attack=-1.0, p_false_alarm=-0.5):
    """H2. Class 0 is Normal; everything else is an attack.

    Defaults mirror `ppo_reward` (Decision 15), which fixed the identical
    all-Normal collapse in DRL-IDS. Unlike the faithful +1/0 reward, a missed
    attack is now strictly worse than a correct Normal, so the agent can no
    longer buy reward by defaulting to the majority class.
    """
    def reward(action, true_label, n_classes):
        is_attack = true_label != 0
        if is_attack and action == true_label:
            return r_attack
        if is_attack:
            return p_missed_attack
        if action == 0:
            return r_normal
        return p_false_alarm
    return reward


# ---- Logit adjustment (H3) --------------------------------------------------

def logit_adjusted_predict(model, X, class_prior, tau=1.0, batch=1024):
    """H3. argmax_c [ log p(c|x) - tau * log prior(c) ].

    DMNN's forward returns softmax probabilities, not logits, but
    log softmax(z) = z - logsumexp(z), and the logsumexp term is constant
    across classes, so subtracting tau*log(prior) from log(policy) is exactly
    equivalent to adjusting the logits.
    """
    prior = np.asarray(class_prior, dtype=np.float64)
    prior = prior / prior.sum()
    adj = torch.tensor(tau * np.log(prior + 1e-12), dtype=torch.float32)

    model.model.eval()
    out = []
    with torch.no_grad():
        xt = torch.tensor(X, dtype=torch.float32, device=model.device)
        for i in range(0, len(xt), batch):
            policy, _ = model.model(xt[i:i + batch])
            scores = torch.log(policy + 1e-12) - adj.to(policy.device)
            out.append(scores.argmax(dim=1).cpu().numpy())
    return np.concatenate(out)


# ---- Extended model (H5) ----------------------------------------------------

class A3CADExt(A3CAD):
    """A3CAD with subtype-aware resampling.

    Parameters
    ----------
    resample : {"none", "class", "subtype"}
        "none"    — faithful: uniform shuffle of the full dataset.
        "class"   — the existing --balanced_sampling behaviour.
        "subtype" — equal mass per (class, subtype) group, so a class's budget
                    is split evenly across its subtypes rather than dominated
                    by whichever subtype happens to be frequent in training.
    group_ids : array of per-row subtype ids, required when resample="subtype".
    """

    def __init__(self, *args, resample="none", group_ids=None, **kwargs):
        kwargs.setdefault("balanced_sampling", resample == "class")
        super().__init__(*args, **kwargs)
        self.resample = resample
        self.group_ids = None if group_ids is None else np.asarray(group_ids)
        if resample == "subtype" and self.group_ids is None:
            raise ValueError("resample='subtype' requires group_ids")

    def _epoch_indices(self, env, rng):
        n = env.n_samples
        if self.resample == "class":
            classes = np.unique(env.y)
            pools = [np.where(env.y == c)[0] for c in classes]
            per = n // len(classes)
            idx = np.concatenate([
                rng.choice(p, per, replace=len(p) < per) for p in pools])
        elif self.resample == "subtype":
            classes = np.unique(env.y)
            per_class = n // len(classes)
            chunks = []
            for c in classes:
                in_c = np.where(env.y == c)[0]
                groups = np.unique(self.group_ids[in_c])
                per_grp = max(1, per_class // len(groups))
                for g in groups:
                    pool = in_c[self.group_ids[in_c] == g]
                    chunks.append(rng.choice(pool, per_grp,
                                             replace=len(pool) < per_grp))
            idx = np.concatenate(chunks)
        else:
            idx = np.arange(n)
        rng.shuffle(idx)
        return idx
