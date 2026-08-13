# ============================================================
# a3cad.py  --  A3CAD: Asynchronous Advantage Actor-Critic
#               Abnormal Detection with Deep Maxout Neural Network
#
# Dong et al. 2024: "Network Abnormal Traffic Detection Framework
# Based on Deep Reinforcement Learning", IEEE Wireless Communications
#
# Architecture (Figure 5 / Section "Model Detection"):
#   Input(D) -> Dense(100,ReLU) -> Dense(100,ReLU)
#            -> Maxout(100,k=2,Dropout=0.2)
#            -> Maxout(100,k=2,Dropout=0.2)
#            -> Actor head: Dense(n_classes, Softmax)
#            -> Critic head: Dense(1)
#
# Parameters stated in paper:
#   n_workers=12 (CPU thread count on test machine)
#   dropout=0.2, maxout k=2, beta=entropy coefficient
#   reward: 1 if prediction matches true label, else 0
#   actor loss (Eq.1): -(1/n) sum log pi(a*_t) * A_t + beta * sum p log p
#     (paper text: "the loss function LActor is calculated with At")
#   critic loss (Eq.2): (1/n) sum A_t^2 * log(step_num + 1)
#     (A_t is SQUARED in the paper PDF -- log-step-weighted squared TD error)
#
# Parameters NOT stated in paper (chosen defaults, Decision 11-13):
#   gamma=0.99 (standard A3C, Mnih 2016)
#   lr=1e-3 (Adam)
#   beta=0.01 (Mnih 2016 A3C default)
#   batch_size=32 (INERT, see audit B-1), t_max=5, n_epochs=10
#
# Data routing:
#   Default (--no_hgso not set): HGSO-selected features ({dataset}_hgso/)
#   Ablation (--no_hgso):        Full preprocessed features ({dataset}/)
#
# A3CAD is the only model that uses HGSO features. It is also run without
# HGSO (--no_hgso) to quantify HGSO's contribution in Table 3 of the paper.
# ============================================================

import os
import argparse
import threading
import pickle
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from sklearn.metrics import (accuracy_score, precision_score,
                              recall_score, f1_score, confusion_matrix)

from ids_env import make_env, IDSEnvironment, REWARD_FNS
import run_logger
import train_metrics

# ---- Hyperparameters -------------------------------------------------------
# GAMMA is NOT stated in Dong 2024. 0.99 (Mnih default) diverges: with
# rewards in {0,1} the critic fixed point is E[r]/(1-gamma) ~ 100, the
# advantage transient is huge and signed, and Eq.1 then drives log pi(a*)
# DOWN at scale (policy collapsed to the rarest class). gamma=0 bounds
# V(s) ~ P(correct|s) in [0,1] and adv in [-1,1], and matches the
# independent-flows argument used by DQL (0.001) and DRL-IDS (~0).
GAMMA      = 0.0    # discount factor (not stated; Decision 33)
LR         = 1e-3   # Adam learning rate
BETA       = 0.01   # entropy coefficient (Mnih 2016 A3C default)

# Learning-rate schedule. The paper states no schedule, and until now A3CAD
# used a CONSTANT rate for all 10 epochs -- worth stating plainly, because
# "which decay are we using" has the answer "none". DRL-IDS is the only model
# here with a schedule (linear anneal, PPO convention); DQL's `decay_rate`
# decays EPSILON, not the learning rate, which is easy to misread.
#   none    constant (the faithful default -- do not change without labelling)
#   linear  lr_t = lr * (1 - t/T), the PPO-style anneal
#   exp     lr_t = lr * decay**t, t in epochs
LR_SCHEDULE = "none"
LR_DECAY    = 0.9    # per-epoch multiplier when LR_SCHEDULE == "exp"
NORMAL_FRAC = 1.0    # keep this fraction of the majority class (1.0 = faithful)

# Gradient-norm clip. 5.0 is standard A3C hygiene and is what this project has
# always used. DRL-IDS -- the one model of the four that is NOT bimodal on
# UNSW-official -- uses 0.8, six times tighter, so this is one of the two large
# untested differences between them (the other is the gradient batch, t_max).
GRAD_CLIP = 5.0
REWARD    = "a3cad"   # which reward function to train against
BATCH_SIZE = 32     # mini-batch size per worker step
T_MAX      = 5      # steps before async gradient push
N_EPOCHS   = 10     # training epochs over full dataset

# Number of workers: paper uses 12 (their i7-8700 thread count).
# Cap at cpu_count to avoid over-subscription on other machines.
N_WORKERS  = min(12, os.cpu_count() or 4)

# Random seed for weight initialisation and sampling (Phase D.0.2). None
# reproduces the historical unseeded behaviour.
#
# IMPORTANT -- seeding does NOT make A3CAD bit-reproducible. Two sources of
# randomness exist: (a) DMNN weight init and the epoch samplers, both seeded
# here, and (b) the interleaving of 12 asynchronous worker threads pushing
# gradients under a lock, which the OS scheduler decides and which no seed can
# fix without serialising the workers (that would change the algorithm). Seeded
# runs therefore still vary; the point is to remove (a) so the residual spread
# is smaller and attributable. Measured empirically in Phase D.1.
SEED = None

N_CLASSES = {"nslkdd": 5, "unsw": 10, "awid": 4, "unsw_official": 10,
             # Third protocol: raw part files with the paper's stated
             # srcip/dstip encoding, and its no-IP control (Decision 81).
             "unsw_raw_ip": 10, "unsw_raw_ip_noip": 10}

DATA_DIR = os.path.join(os.path.dirname(__file__), "data", "processed")


# ---- Maxout layer ----------------------------------------------------------

class MaxoutLinear(nn.Module):
    """
    Linear layer followed by Maxout activation.
    out_features neurons, each computed as max over k linear units.
    Internally uses a Linear(in, out*k) then reshape + max.
    """
    def __init__(self, in_features: int, out_features: int, k: int = 2):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features * k)
        self.out_features = out_features
        self.k = k

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.linear(x)
        x = x.view(x.size(0), self.out_features, self.k)
        x = x.max(dim=2)[0]
        return x


# ---- DMNN (shared body + two heads) ----------------------------------------

class DMNN(nn.Module):
    """
    Deep Maxout Neural Network used as both actor and critic in A3CAD.

    Architecture (paper Section "Model Detection", Figure 5):
      fc1:      Linear(D, 100)  + ReLU          [hidden layer 1]
      fc2:      Linear(100,100) + ReLU          [hidden layer 2]
      maxout1:  MaxoutLinear(100,100,k=2) + Dropout(0.2)   [maxout layer 1]
      maxout2:  MaxoutLinear(100,100,k=2) + Dropout(0.2)   [maxout layer 2]
      actor:    Linear(100, n_classes) + Softmax
      critic:   Linear(100, 1)
    """
    def __init__(self, input_dim: int, n_classes: int):
        super().__init__()
        self.fc1      = nn.Linear(input_dim, 100)
        self.fc2      = nn.Linear(100, 100)
        self.maxout1  = MaxoutLinear(100, 100, k=2)
        self.drop1    = nn.Dropout(0.2)
        self.maxout2  = MaxoutLinear(100, 100, k=2)
        self.drop2    = nn.Dropout(0.2)
        self.actor    = nn.Linear(100, n_classes)
        self.critic   = nn.Linear(100, 1)

    def forward(self, x: torch.Tensor):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.drop1(self.maxout1(x))
        x = self.drop2(self.maxout2(x))
        policy = F.softmax(self.actor(x), dim=-1)   # (batch, n_classes)
        value  = self.critic(x)                      # (batch, 1)
        return policy, value


# ---- Worker -----------------------------------------------------------------

def _worker(worker_id: int,
            global_model: DMNN,
            optimizer: optim.Optimizer,
            lock: threading.Lock,
            X_chunk: np.ndarray,
            y_chunk: np.ndarray,
            reward_fn,
            n_classes: int,
            epoch: int,
            gamma: float,
            beta: float,
            t_max: int,
            worker_losses: list,
            metrics=None,
            grad_clip: float = 5.0):
    """
    One async A3C worker thread.

    Creates a local IDSEnvironment from its data chunk and steps through
    t_max transitions at a time. Uses env.step() for proper RL interaction.

    Reward: a3cad_reward (+1/0) from env.reward_fn (paper-stated).
    Actor loss (Eq.1): -log pi(a*_t) * A_t + beta * neg_entropy, where a*_t
        is the agent's SELECTED (greedy) action -- the paper's own variable
        definition. True labels enter only through the reward.
    Critic loss (Eq.2): A_t^2 * log(step_num + 1) -- squared TD error with
        log-step weighting, gradient flowing through V(s_t).
    """
    device = next(global_model.parameters()).device

    env = IDSEnvironment(
        X_chunk, y_chunk,
        reward_fn=reward_fn,
        n_classes=n_classes,
        shuffle=False,
        seed=epoch * 100 + worker_id,
    )
    obs, info = env.reset()

    input_dim = global_model.fc1.in_features
    n_cls     = global_model.actor.out_features

    total_loss_val = 0.0
    n_updates      = 0
    terminated     = False

    # Local model is constructed ONCE per worker; only the weights are
    # re-synced from the global model each cycle.
    local_model = DMNN(input_dim, n_cls).to(device)

    while not terminated:
        # ---- Sync local weights from global ----
        with lock:
            local_model.load_state_dict(global_model.state_dict())
        local_model.train()

        # ---- Collect t_max transitions via env.step() ----
        # Paper: "Sampling starts from moment t. Each sampling contains:
        #   - traffic features s_t of i agents at moment t
        #   - true label values a*_t of i agents at moment t
        #   - traffic features of i agents at moment t+1"
        states        = []
        next_states   = []
        rewards       = []
        actions_taken = []

        for _ in range(t_max):
            s_t = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)

            # Greedy action = paper's a*_t, the "best label value": the action
            # SELECTED by the agent (argmax of policy). The paper defines
            # p(a*_t,i) as "the probability of the action selected by the
            # i-th agent" -- NOT the ground-truth label. True labels enter
            # only through the reward (consistency check inside env.step).
            with torch.no_grad():
                policy_t, _ = local_model(s_t)
            greedy_action = policy_t.argmax(dim=1).item()

            obs_next, reward, terminated, _, info = env.step(greedy_action)

            states.append(obs.copy())
            next_states.append(obs_next.copy())
            rewards.append(reward)
            actions_taken.append(greedy_action)

            if terminated:
                break
            obs = obs_next

        if len(states) == 0:
            break

        T = len(states)
        s_t  = torch.tensor(np.array(states),      dtype=torch.float32, device=device)
        s_t1 = torch.tensor(np.array(next_states), dtype=torch.float32, device=device)
        actions  = torch.tensor(actions_taken, dtype=torch.long,    device=device)
        reward_t = torch.tensor(rewards,       dtype=torch.float32, device=device)

        # ---- Forward pass ----
        policy, value   = local_model(s_t)
        _, value_next   = local_model(s_t1)

        # ---- Returns and Advantage (1-step TD target) ----
        R_t = reward_t + gamma * value_next.detach().squeeze(1)
        # Terminal state has no successor -- do not bootstrap V(zeros)
        if terminated:
            R_t[-1] = reward_t[-1]
        td  = R_t - value.squeeze(1)   # gradient flows to critic through V(s_t)
        adv = td.detach()              # detached copy for the actor (standard AC)

        # ---- Actor loss (Equation 1) ----
        # L_actor = (1/n) * sum [ -log pi(a*_t) * A_t + beta * sum p(s)*log p(s) ]
        # a*_t = the agent's SELECTED action (paper: "p(a*t,i) is the
        # probability of the action selected by the i-th agent"), i.e. the
        # greedy argmax, NOT the ground-truth label. Correct selection gets
        # adv = 1-V > 0 (reinforced); wrong selection gets adv = -V < 0
        # (suppressed). Exploration comes from the entropy term (paper-stated
        # purpose). Indexing true labels here instead anti-learns: every
        # misclassified sample would push the true class DOWN.
        # Note: "sum p(s)*log p(s)" is negative entropy (-H).
        log_probs   = torch.log(policy[range(T), actions] + 1e-8)
        neg_entropy = (policy * torch.log(policy + 1e-8)).sum(dim=1)
        actor_loss  = (-(log_probs * adv) + beta * neg_entropy).mean()

        # ---- Critic loss (Equation 2) ----
        # L_critic = (1/n) * sum [ A_t^2 * log(n_t + 1) ]
        # A_t is SQUARED (verified against the paper PDF): this is a squared
        # TD error weighted by a log-step schedule. The gradient must flow
        # through V(s_t), so td is NOT detached here.
        # n_t is the step number within the current batch (1-indexed).
        # "+1 is added after log n to avoid the initial value being empty" (paper).
        step_nums   = torch.arange(1, T + 1, dtype=torch.float32, device=device)
        critic_loss = (td.pow(2) * torch.log(step_nums + 1)).mean()

        total_loss = actor_loss + critic_loss

        # Zero LOCAL grads before backward: backward() ACCUMULATES into
        # .grad, and load_state_dict syncs weights but not gradients.
        # Without this, each push sends the sum of all past gradients.
        local_model.zero_grad(set_to_none=True)
        total_loss.backward()

        # ---- Async gradient push to global model ----
        with lock:
            for gp, lp in zip(global_model.parameters(),
                               local_model.parameters()):
                if lp.grad is not None:
                    if gp.grad is None:
                        gp.grad = lp.grad.clone()
                    else:
                        gp.grad += lp.grad
            # Gradient clipping (standard A3C hygiene, same as ia3c.py).
            # Returns the PRE-clip norm, which is worth recording: a norm
            # pinned at max_norm every step means clipping is doing the
            # optimising, not the gradient.
            gnorm = torch.nn.utils.clip_grad_norm_(global_model.parameters(),
                                                   max_norm=grad_clip)
            optimizer.step()
            optimizer.zero_grad()

        if metrics is not None:
            metrics.add(n_steps=T, **train_metrics.worker_metrics(
                policy, adv, value, reward_t, actor_loss, critic_loss,
                n_classes, gnorm))

        total_loss_val += total_loss.item()
        n_updates      += 1

    if n_updates > 0:
        worker_losses[worker_id] = total_loss_val / n_updates


# ---- A3CAD class ------------------------------------------------------------

class A3CAD:
    """
    A3CAD: Asynchronous Advantage Actor-Critic Abnormal Detection.

    Implements the model from Dong et al. 2024.
    Uses Python threading (CPU multi-threading as stated in paper).
    """

    def __init__(self,
                 input_dim: int,
                 n_classes: int,
                 gamma: float    = GAMMA,
                 lr: float       = LR,
                 beta: float     = BETA,
                 batch_size: int = BATCH_SIZE,
                 t_max: int      = T_MAX,
                 n_epochs: int   = N_EPOCHS,
                 n_workers: int  = N_WORKERS,
                 balanced_sampling: bool = False,
                 seed: int = None,
                 lr_schedule: str = "none",
                 lr_decay: float = LR_DECAY,
                 normal_frac: float = 1.0,
                 grad_clip: float = GRAD_CLIP,
                 reward: str = "a3cad"):

        # Seed BEFORE the DMNN is constructed -- weight init is the part of the
        # randomness this actually controls (see the SEED note above).
        self.seed = seed
        if seed is not None:
            torch.manual_seed(seed)
            np.random.seed(seed)

        self.input_dim  = input_dim
        self.n_classes  = n_classes
        self.gamma      = gamma
        self.lr         = lr
        self.beta       = beta
        self.batch_size = batch_size
        self.t_max      = t_max
        self.n_epochs   = n_epochs
        self.n_workers  = n_workers
        self.lr_schedule = lr_schedule
        self.lr_decay    = lr_decay
        # REPRODUCTION+: keep only this fraction of the MAJORITY class each
        # epoch, every other class untouched. 1.0 is the faithful default.
        # Distinct from balanced_sampling, which equalises all classes at once:
        # this varies the majority share continuously so the response CURVE can
        # be measured rather than one point of it sampled. The same setting
        # means very different things per dataset (AWID trains at 90.96%
        # majority, UNSW-official at 31.94%), so the achieved share is printed.
        self.normal_frac = normal_frac
        self.grad_clip   = grad_clip
        # REPRODUCTION+: which reward function to train against. 'a3cad' is the
        # paper's +1/0. 'ppo' is DRL-IDS's asymmetric four-case reward -- the
        # only one here that is not class-blind, and a candidate explanation
        # for DRL-IDS being the stable model on UNSW-official.
        self.reward      = reward
        # Per-epoch telemetry. Only avg_loss used to be recorded, and that is
        # the one number that reveals neither saturation nor collapse.
        self.history    = []
        # REPRODUCTION+ (beyond the paper's text): per-epoch class-balanced
        # resampling. Hypothesis test for Dong's unstated "small-batch
        # sampling" mechanism -- the literature-standard remedy for the
        # majority-class reward capture that caps minority recall
        # (Lopez-Martin 2020). Faithful runs keep this False.
        self.balanced_sampling = balanced_sampling

        # Async A3C with Python threading requires CPU (same as IA3C,
        # Decision 14): multiple threads sharing CUDA's default stream cause
        # silent tensor corruption. The paper uses 12 CPU threads.
        self.device     = torch.device("cpu")
        self.model      = DMNN(input_dim, n_classes).to(self.device)
        self.optimizer  = optim.Adam(self.model.parameters(), lr=lr)
        self.lock       = threading.Lock()

    # ---- Extension hooks -------------------------------------------------
    # These two methods exist so reproduction+ subclasses can change WHAT the
    # agent sees (sampling) and HOW a worker steps (action selection, critic
    # weight) without duplicating fit(). Before this refactor, fit() was copied
    # verbatim into a3cad_ext.py and a3cad_select.py -- three near-identical
    # training loops that could silently drift apart. Overriding a hook is now
    # the only supported way to extend training.

    def _undersample_majority(self, env, idx, rng):
        """Drop a fraction of the majority class from one epoch's indices."""
        if self.normal_frac >= 1.0:
            return idx
        y = env.y[idx]
        maj = int(np.bincount(y).argmax())
        is_maj = y == maj
        maj_pos = np.flatnonzero(is_maj)
        keep_n = max(1, int(round(len(maj_pos) * self.normal_frac)))
        keep = rng.choice(maj_pos, keep_n, replace=False)
        out = np.concatenate([idx[keep], idx[~is_maj]])
        rng.shuffle(out)
        return out

    def _lr_at(self, epoch: int) -> float:
        """Learning rate for `epoch` (0-indexed) under the chosen schedule.

        Kept as a pure function of the epoch so a schedule can be plotted or
        asserted without running training."""
        if self.lr_schedule == "linear":
            # Anneal to zero over the run, as PPO does. Never returns exactly
            # 0 on the final epoch, which would waste it.
            return self.lr * max(1e-8, 1.0 - epoch / max(1, self.n_epochs))
        if self.lr_schedule == "exp":
            return self.lr * (self.lr_decay ** epoch)
        return self.lr

    def _epoch_indices(self, env, rng):
        """Row indices this epoch's workers will be given, in order.

        Faithful behaviour: a uniform shuffle of the full dataset, or -- when
        balanced_sampling is on (reproduction+) -- equal mass per class drawn
        with replacement, so minority classes are oversampled and the majority
        undersampled within each epoch.
        """
        if self.balanced_sampling:
            classes = np.unique(env.y)
            pools   = [np.where(env.y == c)[0] for c in classes]
            per_cls = env.n_samples // len(classes)
            idx = np.concatenate([
                rng.choice(pool, per_cls, replace=len(pool) < per_cls)
                for pool in pools
            ])
        else:
            idx = np.arange(env.n_samples)
        rng.shuffle(idx)
        return idx

    def _worker_fn(self):
        """The worker callable and any extra positional args after the standard
        signature. Subclasses override to swap in a modified worker."""
        return _worker, ()

    def fit(self, env: IDSEnvironment) -> "A3CAD":
        """
        Train the A3CAD agent.

        Each epoch: env.reset() shuffles data, then n_workers threads receive
        disjoint data chunks and step through them using local IDSEnvironments
        (proper async A3C episode interaction, env.step() per transition).

        Parameters
        ----------
        env : IDSEnvironment
            Training environment. For the main run: HGSO-selected data with
            a3cad_reward (+1/0). For ablation: preprocessed data, same reward.
        """
        print(f"  Training A3CAD | input_dim={self.input_dim} | "
              f"n_classes={self.n_classes} | workers={self.n_workers}")
        print(f"  gamma={self.gamma} lr={self.lr} beta={self.beta} "
              f"t_max={self.t_max} epochs={self.n_epochs}")

        # 1 intra-op torch thread per worker thread (avoid oversubscription)
        n_torch_threads = torch.get_num_threads()
        torch.set_num_threads(1)

        for epoch in range(self.n_epochs):
            # Offset the per-epoch sampler by the run seed so different seeds
            # see different epoch orderings/resamples (previously every run
            # used seed=epoch, so the sampling was identical across all runs
            # and ONLY weight init and thread timing differed).
            rng = np.random.default_rng(
                seed=epoch if self.seed is None else epoch + 1000 * self.seed)
            idx = self._epoch_indices(env, rng)
            idx = self._undersample_majority(env, idx, rng)
            if epoch == 0 and self.normal_frac < 1.0:
                ye = env.y[idx]
                print(f"  majority undersampling: keeping {self.normal_frac:.0%}"
                      f" -> {len(idx):,} rows/epoch, majority share "
                      f"{np.bincount(ye).max()/len(ye):.4f}")
            chunks = np.array_split(idx, self.n_workers)

            lr_now = self._lr_at(epoch)
            for grp in self.optimizer.param_groups:
                grp["lr"] = lr_now

            worker_losses = [0.0] * self.n_workers
            metrics = train_metrics.EpochMetrics()
            threads = []

            for wid in range(self.n_workers):
                X_chunk = env.X[chunks[wid]]
                y_chunk = env.y[chunks[wid]]
                worker_fn, extra = self._worker_fn()
                t = threading.Thread(
                    target=worker_fn,
                    args=(wid, self.model, self.optimizer, self.lock,
                          X_chunk, y_chunk, env.reward_fn, env.n_classes,
                          epoch, self.gamma, self.beta, self.t_max,
                          worker_losses, metrics, self.grad_clip) + extra,
                    daemon=True
                )
                threads.append(t)
                t.start()

            for t in threads:
                t.join()

            avg_loss = float(np.mean(worker_losses))
            m = metrics.summary()
            m["epoch"], m["avg_loss"], m["lr"] = epoch + 1, avg_loss, lr_now
            self.history.append(m)
            print(train_metrics.format_line(epoch + 1, self.n_epochs,
                                            avg_loss, m))

        torch.set_num_threads(n_torch_threads)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        self.model.eval()
        with torch.no_grad():
            x_t = torch.tensor(X, dtype=torch.float32, device=self.device)
            preds = []
            for i in range(0, len(x_t), 1024):
                policy, _ = self.model(x_t[i:i+1024])
                preds.append(policy.argmax(dim=1).cpu().numpy())
        # Labels are raw class indices -- argmax IS the predicted label.
        return np.concatenate(preds)

    def score(self, X: np.ndarray, y: np.ndarray) -> dict:
        y_pred = self.predict(X)
        return {
            "accuracy":  accuracy_score(y, y_pred),
            "precision": precision_score(y, y_pred, average="weighted",
                                         zero_division=0),
            "recall":    recall_score(y, y_pred, average="weighted",
                                      zero_division=0),
            "f1":        f1_score(y, y_pred, average="weighted",
                                  zero_division=0),
            "confusion": confusion_matrix(y, y_pred),
            "y_pred":    y_pred,
            "y_true":    y,
        }

    def save(self, path: str):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save({
            "model_state": self.model.state_dict(),
            "config": {
                "input_dim":  self.input_dim,
                "n_classes":  self.n_classes,
                "gamma":      self.gamma,
                "lr":         self.lr,
                "beta":       self.beta,
                # Audit finding B-1: batch_size is INERT. The gradient is
                # computed from the t_max transitions a worker accumulates
                # before each push, so the effective batch is t_max (5), not
                # 32. Kept in the config only so this column stays comparable
                # with the runs already logged; effective_batch is the real one.
                "batch_size": self.batch_size,
                "effective_batch": self.t_max,
                "t_max":      self.t_max,
                "n_epochs":   self.n_epochs,
                "n_workers":  self.n_workers,
                "seed":       self.seed,
            },
            # Without this, load() silently returns a model whose trajectory is
            # gone -- which is exactly how the UNSW saturation stayed hidden.
            "history": self.history,
        }, path)
        print(f"  Saved model -> {path}")

    @classmethod
    def load(cls, path: str) -> "A3CAD":
        ckpt = torch.load(path, map_location="cpu")
        cfg  = dict(ckpt["config"])
        # Checkpoints written before Phase D.0.2 have no "seed" key; those
        # written after do. Tolerate both.
        cfg.setdefault("seed", None)
        # The saved config is a RECORD of the run, so it carries descriptive
        # keys that are not constructor arguments -- `effective_batch` was
        # added by the audit B-1 fix and silently made every checkpoint written
        # afterwards unloadable, because nothing loaded one until now. Filter
        # to the constructor's own signature so adding a field to the record
        # can never break loading again.
        import inspect
        accepted = set(inspect.signature(cls.__init__).parameters) - {"self"}
        dropped  = sorted(set(cfg) - accepted)
        cfg = {k: v for k, v in cfg.items() if k in accepted}
        if dropped:
            print(f"  (config keys not constructor args, ignored: "
                  f"{', '.join(dropped)})")
        obj  = cls(**cfg)
        obj.model.load_state_dict(ckpt["model_state"])
        # Checkpoints written before the telemetry existed have no history.
        obj.history = ckpt.get("history", []) or []
        print(f"  Loaded model <- {path}")
        return obj


# ---- Dataset runner ---------------------------------------------------------

def run_dataset(name: str, load_existing: bool = False, use_hgso: bool = True,
                balanced_sampling: bool = False, hgso_variant: str = None,
                notes: str = ""):
    """
    Train and evaluate A3CAD on one dataset.

    Parameters
    ----------
    name : str
        "nslkdd", "unsw", or "awid".
    load_existing : bool
        If True, load a previously saved model instead of retraining.
    use_hgso : bool
        True  (default): use HGSO-selected features -- main A3CAD result.
        False:           use full preprocessed features -- ablation comparison.
    hgso_variant : str or None
        If set (e.g. "seed123"), trains on data/processed/{name}_hgso_{variant}/
        instead of the default seed-42 HGSO features. Lets the alternate HGSO
        restarts (Decision log: seed 7 / seed 123 had different, sometimes
        better, fitness than the default seed 42) be compared at the model
        level without disturbing the default arrays. Ignored if use_hgso=False.
    notes : str
        Free-text description of what's different about this run (e.g.
        "epoch resweep, testing 20 epochs under balanced sampling"). Stored
        alongside the run in run_logger's permanent, never-overwritten log
        so runs can be told apart later. See --notes on the CLI.
    """
    n_classes = N_CLASSES[name]

    # Output directory reflects which feature set is used.
    # Balanced-sampling (reproduction+) results go to a separate directory
    # so faithful results are never overwritten.
    suffix    = "a3cad" if use_hgso else "a3cad_nohgso"
    if use_hgso and hgso_variant:
        suffix += f"_{hgso_variant}"
    if balanced_sampling:
        suffix += "_balanced"
    # Seeded runs get their own directory (Phase D.0.3). Two runs of the same
    # config used to share one path, so the later silently overwrote the
    # earlier -- that is what destroyed a Phase C.2 ensemble input (C.8).
    # Unseeded runs keep the historical path so existing tooling is unaffected.
    if SEED is not None:
        suffix += f"_seed{SEED}"
    if N_EPOCHS != 10:
        suffix += f"_ep{N_EPOCHS}"
    out_dir   = os.path.join(DATA_DIR, f"{name}_{suffix}")
    model_path  = os.path.join(out_dir, "a3cad_model.pt")
    result_path = os.path.join(out_dir, "a3cad_result.pkl")
    os.makedirs(out_dir, exist_ok=True)

    if use_hgso:
        mode_str = f"HGSO features ({hgso_variant})" if hgso_variant else "HGSO features"
    else:
        mode_str = "preprocessed features (no HGSO)"
    print(f"\n{'='*60}")
    print(f"  A3CAD -- {name.upper()}  [{mode_str}]")
    print(f"{'='*60}")

    # REPRODUCTION+: swap in DRL-IDS's asymmetric four-case reward. make_env
    # picks the reward from the model name, so it is overridden after
    # construction rather than by lying about which model this is.
    train_env = make_env(name, model="a3cad", split="train",
                         shuffle=True, use_hgso=use_hgso, hgso_variant=hgso_variant)
    test_env  = make_env(name, model="a3cad", split="test",
                         shuffle=False, use_hgso=use_hgso, hgso_variant=hgso_variant)

    if REWARD != "a3cad":
        train_env.reward_fn = REWARD_FNS[REWARD]
        test_env.reward_fn  = REWARD_FNS[REWARD]
        print(f"  REPRODUCTION+: training against the '{REWARD}' reward "
              f"instead of the paper's +1/0")

    input_dim = train_env.n_features
    print(f"  Loaded: train={train_env.X.shape}, test={test_env.X.shape}")
    print(f"  Input dim: {input_dim} ({mode_str})")

    if load_existing and os.path.exists(model_path):
        model = A3CAD.load(model_path)
    else:
        model = A3CAD(input_dim=input_dim, n_classes=n_classes,
                      gamma=GAMMA, lr=LR, beta=BETA,
                      batch_size=BATCH_SIZE, t_max=T_MAX,
                      n_epochs=N_EPOCHS, n_workers=N_WORKERS,
                      balanced_sampling=balanced_sampling, seed=SEED,
                      lr_schedule=LR_SCHEDULE, lr_decay=LR_DECAY,
                      normal_frac=NORMAL_FRAC, grad_clip=GRAD_CLIP,
                      reward=REWARD)
        model.fit(train_env)
        model.save(model_path)

    print(f"  Evaluating on test set...")
    results = model.score(test_env.X, test_env.y)

    print(f"\n  Results on {name.upper()} test set:")
    print(f"    Accuracy  : {results['accuracy']:.4f}")
    print(f"    Precision : {results['precision']:.4f}")
    print(f"    Recall    : {results['recall']:.4f}")
    print(f"    F1-Score  : {results['f1']:.4f}")

    with open(result_path, "wb") as f:
        pickle.dump(results, f)
    print(f"  Saved results -> {result_path}")

    # Permanent, never-overwritten snapshot of this exact run (config + full
    # results + a copy of the model weights) plus a row in the master
    # results_log.csv for cross-run comparison. The shared `result_path`
    # above WILL be overwritten by the next run with different settings;
    # this snapshot will not be.
    run_config = {
        "input_dim": input_dim, "n_classes": n_classes,
        "use_hgso": use_hgso, "hgso_variant": hgso_variant,
        "balanced_sampling": balanced_sampling,
        "gamma": GAMMA, "lr": LR, "beta": BETA, "batch_size": BATCH_SIZE,
        "effective_batch": T_MAX,   # batch_size is inert - audit finding B-1
        "lr_schedule": LR_SCHEDULE, "lr_decay": LR_DECAY,
        "normal_frac": NORMAL_FRAC, "grad_clip": GRAD_CLIP, "reward": REWARD,
        "t_max": T_MAX, "n_epochs": N_EPOCHS, "n_workers": N_WORKERS,
        "seed": SEED,
    }
    variant_parts = [suffix]
    run_logger.log_run(
        dataset=name, model="a3cad", config=run_config, results=results,
        variant="_".join(variant_parts), notes=notes, model_src_path=model_path,
        history=getattr(model, "history", None),
    )

    return results


# ---- CLI --------------------------------------------------------------------

def main():
    global GAMMA, LR, BETA, BATCH_SIZE, T_MAX, N_EPOCHS, N_WORKERS, SEED
    global LR_SCHEDULE, LR_DECAY, NORMAL_FRAC, GRAD_CLIP, REWARD
    parser = argparse.ArgumentParser(
        description="A3CAD: A3C with DMNN for network intrusion detection (Dong 2024)")
    parser.add_argument("--dataset", default="nslkdd",
                        help="nslkdd, unsw, awid, unsw_official, unsw_raw_ip, unsw_raw_ip_noip, or all")
    parser.add_argument("--load", action="store_true",
                        help="Load existing trained model instead of retraining")
    parser.add_argument("--no_hgso", action="store_true",
                        help="Use full preprocessed features instead of HGSO-selected "
                             "(ablation run -- compares A3CAD without HGSO contribution)")
    parser.add_argument("--balanced_sampling", action="store_true",
                        help="REPRODUCTION+: class-balanced per-epoch resampling "
                             "(hypothesis test for the paper's unstated sampling "
                             "mechanism; results saved to a separate _balanced dir)")
    parser.add_argument("--hgso_variant", type=str, default=None,
                        help="Use an alternate HGSO restart's features, e.g. "
                             "'seed123' loads data/processed/{dataset}_hgso_seed123/ "
                             "instead of the default seed-42 arrays. Ignored with --no_hgso.")
    parser.add_argument("--notes", type=str, default="",
                        help="Free-text note on what's different about this run, "
                             "saved with the run in results_log.csv")
    parser.add_argument("--gamma",      type=float, default=GAMMA)
    parser.add_argument("--lr",         type=float, default=LR)
    parser.add_argument("--beta",       type=float, default=BETA)
    parser.add_argument("--batch_size", type=int,   default=BATCH_SIZE,
                        help="INERT (audit finding B-1) - kept for backward "
                             "compatibility with logged run configs. The real "
                             "gradient batch is t_max transitions; use --t_max.")
    parser.add_argument("--t_max",      type=int,   default=T_MAX)
    parser.add_argument("--n_epochs",   type=int,   default=N_EPOCHS)
    parser.add_argument("--n_workers",  type=int,   default=N_WORKERS)
    parser.add_argument("--lr_schedule", choices=["none", "linear", "exp"],
                        default=LR_SCHEDULE,
                        help="REPRODUCTION+. The paper states no schedule and "
                             "the faithful default is a CONSTANT rate. "
                             "'linear' anneals toward 0 over the run (the PPO "
                             "convention DRL-IDS already uses); 'exp' "
                             "multiplies by --lr_decay each epoch.")
    parser.add_argument("--lr_decay",    type=float, default=LR_DECAY,
                        help="Per-epoch multiplier for --lr_schedule exp. "
                             "Larger decays more SLOWLY (0.97 is far gentler "
                             "than 0.9).")
    parser.add_argument("--grad_clip",   type=float, default=GRAD_CLIP,
                        help="REPRODUCTION+ when changed. Gradient-norm clip; "
                             "5.0 is the faithful value. DRL-IDS uses 0.8 and "
                             "is the only model not bimodal on UNSW-official.")
    parser.add_argument("--reward",      choices=["a3cad", "ppo"],
                        default="a3cad",
                        help="REPRODUCTION+ when changed. 'a3cad' is the "
                             "paper's class-blind +1/0; 'ppo' is DRL-IDS's "
                             "asymmetric four-case reward.")
    parser.add_argument("--normal_frac", type=float, default=1.0,
                        help="REPRODUCTION+. Keep only this fraction of the "
                             "MAJORITY class each epoch (0.1 = 10 percent), "
                             "other classes untouched. 1.0 is faithful.")
    parser.add_argument("--seed",       type=int,   default=None,
                        help="Seed for weight init and epoch sampling. Does NOT "
                             "make runs bit-identical (12 async worker threads "
                             "interleave nondeterministically) but removes the "
                             "init component of run-to-run variance. Seeded runs "
                             "are saved to their own _seed{N} directory.")
    args = parser.parse_args()

    GAMMA, LR, BETA      = args.gamma, args.lr, args.beta
    BATCH_SIZE, T_MAX    = args.batch_size, args.t_max
    N_EPOCHS, N_WORKERS  = args.n_epochs, args.n_workers
    LR_SCHEDULE, LR_DECAY = args.lr_schedule, args.lr_decay
    NORMAL_FRAC          = args.normal_frac
    GRAD_CLIP            = args.grad_clip
    REWARD               = args.reward
    SEED                 = args.seed

    use_hgso = not args.no_hgso
    datasets = list(N_CLASSES.keys()) if args.dataset == "all" else [args.dataset]
    for ds in datasets:
        run_dataset(ds, load_existing=args.load, use_hgso=use_hgso,
                    balanced_sampling=args.balanced_sampling,
                    hgso_variant=args.hgso_variant, notes=args.notes)


if __name__ == "__main__":
    main()
