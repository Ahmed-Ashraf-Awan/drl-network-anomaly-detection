# ============================================================
# ia3c.py  --  IA3C: Improved A3C with Attention-based Actor
#
# Zhou et al. 2021: "Application of Improved Asynchronous
# Advantage Actor Critic Reinforcement Learning Model on
# Anomaly Detection", Entropy 23(3)
#
# Used as baseline [12] in Dong et al. 2024.
#
# Architecture (Section 7 / Figure 6):
#   Actor  : Self-attention mechanism on input features
#            Input(D) -> embed(attn_dim) -> self-attention
#                     -> pool -> Dense(n_classes, Softmax)
#   Critic : 3-layer feedforward with ReLU
#            Input(D) -> Dense(128,ReLU) -> Dense(128,ReLU) -> Dense(1)
#
# Parameters stated in paper:
#   n_workers=12, gamma=0.95, lr=0.002, epsilon=0.85
#   n_epochs=100 (Section 5.3: "after 100 epochs model converged")
#   Optimizer: RMSProp with momentum (stated for RL section)
#   Policy loss: A_t * log pi(a_t) + beta * H(pi)  [Algorithm 1]
#   Critic loss: (R - V)^2                          [Algorithm 1]
#
# Parameters NOT stated in paper (chosen defaults, asked in Email 2):
#   attn_dim=64 (Q/K/V projection dim -- not specified)
#   beta=0.01   (entropy coeff -- not specified; Mnih 2016 default)
#   t_max=5     (steps before update -- not specified; Mnih default)
#
# Data: IA3C uses full preprocessed features (NOT HGSO-reduced).
# Only A3CAD uses HGSO in Dong et al. 2024.
# ============================================================

import os
import argparse
import threading
import pickle
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from sklearn.metrics import (accuracy_score, precision_score,
                              recall_score, f1_score, confusion_matrix)

from ids_env import make_env, IDSEnvironment
import run_logger
import train_metrics

# ---- Hyperparameters -------------------------------------------------------
GAMMA     = 0.95        # stated (page 19)
LR        = 0.002       # stated (page 19)
EPSILON   = 0.85        # stated (page 19)
N_EPOCHS  = 100         # stated (Section 5.3)
N_WORKERS = 12          # stated (Conclusions)
T_MAX     = 5           # not stated — Mnih 2016 default
# BETA and MOMENTUM below are the ABLATION-SELECTED values from Decision 38,
# not the pre-ablation defaults. This matters: the old defaults
# (beta=0.01, momentum=0.9) are the exact combination Decision 38 showed
# COLLAPSES to all-Normal, and leaving them as defaults caused three wasted
# IA3C runs on UNSW/AWID in Phase G before the cause was spotted.
#   beta=0.1     REQUIRED — at 0.01 the policy self-extinguishes exploration
#                and captures on the majority class from epoch 1.
#   momentum=0   effective step size lr/(1-momentum) is 0.02 at momentum 0.9,
#                which diverges; either lr or momentum must be reduced.
BETA      = 0.1         # not stated — ablation-required (Decision 37/38)
ATTN_DIM  = 64          # not stated — asked in Email 2
MOMENTUM  = 0.0         # ours, Mnih-consistent (Decision 38)

N_CLASSES = {"nslkdd": 5, "unsw": 10, "awid": 4, "unsw_official": 10}

DATA_DIR = os.path.join(os.path.dirname(__file__), "data", "processed")


# ---- Actor: self-attention over feature dimension --------------------------

class AttentionActor(nn.Module):
    """
    Attention-based actor network for sequential/tabular anomaly detection.
    Each input feature is treated as one token; self-attention assigns
    importance weights across features before classification.

    Architecture (inferred from Figure 6 / paper text):
      1. Feature embedding: each scalar feature -> attn_dim vector
         via a shared Linear(1, attn_dim)
      2. Single-head self-attention across D feature tokens
      3. Mean pooling over feature dimension
      4. Classification head: Linear(attn_dim, n_classes) + Softmax
    """
    def __init__(self, input_dim: int, n_classes: int, attn_dim: int = ATTN_DIM):
        super().__init__()
        self.attn_dim  = attn_dim
        self.embed     = nn.Linear(1, attn_dim)          # shared across features
        # Per-feature identity embedding (positional embedding over the
        # feature axis). Without it, the shared scalar embedding followed by
        # attention + mean-pool is PERMUTATION-INVARIANT across features:
        # the actor sees an unordered set of values and cannot know which
        # feature each value belongs to — structurally unable to classify
        # tabular data (observed: collapse to majority class).
        self.feat_id   = nn.Parameter(torch.randn(input_dim, attn_dim) * 0.02)
        self.Wq        = nn.Linear(attn_dim, attn_dim, bias=False)
        self.Wk        = nn.Linear(attn_dim, attn_dim, bias=False)
        self.Wv        = nn.Linear(attn_dim, attn_dim, bias=False)
        self.out_proj  = nn.Linear(attn_dim, n_classes)
        self.scale     = math.sqrt(attn_dim)

    def forward(self, x: torch.Tensor):
        # x: (batch, D)
        batch, D = x.shape
        tokens = x.unsqueeze(2)                          # (batch, D, 1)
        E = self.embed(tokens) + self.feat_id            # (batch, D, attn_dim)

        Q = self.Wq(E)                                   # (batch, D, attn_dim)
        K = self.Wk(E)
        V = self.Wv(E)

        attn = torch.bmm(Q, K.transpose(1, 2)) / self.scale   # (batch, D, D)
        attn = F.softmax(attn, dim=-1)
        ctx  = torch.bmm(attn, V)                        # (batch, D, attn_dim)
        pooled = ctx.mean(dim=1)                         # (batch, attn_dim)
        policy = F.softmax(self.out_proj(pooled), dim=-1)
        return policy


class AttentionActorV2(nn.Module):
    """REPRODUCTION+ actor. Audit finding B-3.

    Not the paper's, and not our reconstruction of it -- a deliberate change to
    two capacity bottlenecks in `AttentionActor`, kept behind
    `--actor_arch perfeature` so the faithful path is untouched:

      1. `AttentionActor` maps EVERY feature's scalar value through the same
         `Linear(1, attn_dim)`. Feature identity enters only as an additive
         constant (`feat_id`), so the value->vector transformation cannot
         differ per feature: a 0.8 in `src_bytes` and a 0.8 in `duration` are
         embedded identically up to an offset. Here each feature gets its own
         scale and offset, so the transformation is per-feature.
      2. `AttentionActor` mean-pools the D context vectors before the head,
         discarding which feature contributed what. Here pooling is
         attention-weighted by a learned query, so the head can concentrate on
         the features that matter for the current flow.

    Why this is worth measuring even after Decision 72. The ceiling diagnostic
    bounded what a better optimiser can recover -- but it measured A3CAD's
    DMNN. It says nothing about IA3C, whose 0.7411 could be an architectural
    capacity limit rather than the shared representation ceiling. IA3C also
    carries the largest NSL-KDD gap (-6.8pp) and a macro-recall of 0.258 on
    UNSW, which is the signature of a head that cannot separate classes rather
    than of data that cannot be separated.

    Latitude for the change comes from Decision 36: this architecture is
    already a documented reconstruction, since Zhou's attention runs over time
    steps of sequential windows, not over the features of a single flow.
    Attribute names `out_proj` and `attn_dim` are preserved because the worker
    introspects them.
    """
    def __init__(self, input_dim: int, n_classes: int, attn_dim: int = ATTN_DIM):
        super().__init__()
        self.attn_dim = attn_dim
        # Per-feature scale and offset, replacing the shared Linear(1, d).
        # Initialised to match what the shared layer does at init (unit scale,
        # small offset) so the change is to capacity, not to initialisation.
        self.w_feat = nn.Parameter(torch.randn(input_dim, attn_dim) * 0.5)
        self.b_feat = nn.Parameter(torch.randn(input_dim, attn_dim) * 0.02)
        self.Wq = nn.Linear(attn_dim, attn_dim, bias=False)
        self.Wk = nn.Linear(attn_dim, attn_dim, bias=False)
        self.Wv = nn.Linear(attn_dim, attn_dim, bias=False)
        # Learned query for attention-weighted pooling, replacing mean().
        self.pool_q = nn.Parameter(torch.randn(attn_dim) * 0.02)
        self.out_proj = nn.Linear(attn_dim, n_classes)
        self.scale = math.sqrt(attn_dim)

    def forward(self, x: torch.Tensor):
        E = x.unsqueeze(2) * self.w_feat + self.b_feat   # (batch, D, attn_dim)

        Q, K, V = self.Wq(E), self.Wk(E), self.Wv(E)
        attn = F.softmax(torch.bmm(Q, K.transpose(1, 2)) / self.scale, dim=-1)
        ctx = torch.bmm(attn, V)                         # (batch, D, attn_dim)

        w = F.softmax(ctx @ self.pool_q / self.scale, dim=1)     # (batch, D)
        pooled = (ctx * w.unsqueeze(2)).sum(dim=1)               # (batch, attn_dim)
        return F.softmax(self.out_proj(pooled), dim=-1)


ACTOR_ARCHS = {"shared": AttentionActor, "perfeature": AttentionActorV2}
ACTOR_ARCH  = "shared"      # faithful by default; --actor_arch overrides
SEED        = None          # unseeded reproduces the historical behaviour


# ---- Critic: 3-layer feedforward with ReLU (Conclusions, page 19) ----------

class FeedforwardCritic(nn.Module):
    def __init__(self, input_dim: int, hidden: int = 128):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.fc3 = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)


# ---- Combined IA3C network (shared access for async workers) ---------------

class IA3CNet(nn.Module):
    def __init__(self, input_dim: int, n_classes: int,
                 attn_dim: int = ATTN_DIM, critic_hidden: int = 128,
                 actor_arch: str = "shared"):
        super().__init__()
        self.actor  = ACTOR_ARCHS[actor_arch](input_dim, n_classes, attn_dim)
        self.critic = FeedforwardCritic(input_dim, critic_hidden)

    def forward(self, x: torch.Tensor):
        policy = self.actor(x)
        value  = self.critic(x)
        return policy, value


# ---- Async worker ----------------------------------------------------------

def _ia3c_worker(worker_id, global_model, optimizer, lock,
                 X_chunk, y_chunk, reward_fn, n_classes,
                 epoch, gamma, beta, t_max,
                 worker_losses, n_workers, metrics=None):
    """
    One async A3C worker thread.

    Creates a local IDSEnvironment from its data chunk and steps through
    t_max transitions at a time. After each t_max steps:
      1. Syncs local model from global
      2. Collects (s_t, a_t, r_t, s_{t+1}) via env.step() — proper RL interaction
      3. Computes A3C actor+critic losses
      4. Pushes gradients to global model asynchronously

    Reward: +1/0 via env.reward_fn = ia3c_reward. Zhou 2021's KDD environment
    states this verbatim; the +-3 scheme previously used here was a
    misattribution from Zhou's separate time-series experiment (Decision 35).
    Actions: sampled from pi (torch.multinomial) — standard policy gradient.
    """
    from ids_env import IDSEnvironment
    device = next(global_model.parameters()).device

    # Worker creates its own environment from its data chunk.
    # shuffle=False: order is already randomised by the epoch/worker seed split
    # in fit(), so no additional shuffling needed inside the worker.
    env = IDSEnvironment(
        X_chunk, y_chunk,
        reward_fn=reward_fn,
        n_classes=n_classes,
        shuffle=False,
        seed=epoch * 100 + worker_id,
    )
    obs, info = env.reset()

    input_dim = global_model.critic.fc1.in_features
    n_cls     = global_model.actor.out_proj.out_features
    attn_dim  = global_model.actor.attn_dim

    total_loss = 0.0
    n_updates  = 0
    terminated = False

    # Local model is constructed ONCE per worker; only the weights are
    # re-synced from the global model each cycle (constructing a fresh
    # network every t_max steps added ~2.5M allocations per full run).
    # The worker rebuilds the network from the global model's shape, so the
    # actor architecture has to be read off the global model too -- otherwise
    # --actor_arch perfeature would silently train faithful workers.
    arch = next(k for k, v in ACTOR_ARCHS.items()
                if type(global_model.actor) is v)
    local_model = IA3CNet(input_dim, n_cls, attn_dim, actor_arch=arch).to(device)

    while not terminated:
        # ---- Sync local weights from global ----
        with lock:
            local_model.load_state_dict(global_model.state_dict())
        local_model.train()

        # ---- Collect t_max transitions via env.step() ----
        states      = []
        next_states = []
        rewards     = []
        true_labels = []
        actions_taken = []

        for _ in range(t_max):
            true_label = info["true_label"]
            s_t = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)

            # Sample action from current policy (standard policy gradient)
            with torch.no_grad():
                policy_t, _ = local_model(s_t)
            action = torch.multinomial(policy_t, num_samples=1).item()

            obs_next, reward, terminated, _, info = env.step(action)

            states.append(obs.copy())
            next_states.append(obs_next.copy())
            rewards.append(reward)
            true_labels.append(true_label)
            actions_taken.append(action)

            if terminated:
                break
            obs = obs_next

        if len(states) == 0:
            break

        T = len(states)
        s_t  = torch.tensor(np.array(states),      dtype=torch.float32, device=device)
        s_t1 = torch.tensor(np.array(next_states), dtype=torch.float32, device=device)
        a_true   = torch.tensor(true_labels,  dtype=torch.long,  device=device)
        actions  = torch.tensor(actions_taken, dtype=torch.long,  device=device)
        reward_t = torch.tensor(rewards,       dtype=torch.float32, device=device)

        # ---- Forward pass (with gradient) ----
        policy, value      = local_model(s_t)
        _,      value_next = local_model(s_t1)

        # 1-step TD target: R_t = r_t + gamma * V(s_{t+1})
        R_t = reward_t + gamma * value_next.detach().squeeze(1)
        # Terminal state has no successor — do not bootstrap V(zeros)
        if terminated:
            R_t[-1] = reward_t[-1]
        adv = (R_t - value.squeeze(1)).detach()
        # NOTE: no advantage normalization — Mnih 2016 / Zhou 2021 do not
        # normalize, and per-5-sample standardization destroys the reward
        # signal (every micro-batch forced to zero mean regardless of
        # whether the policy performed well).

        # Policy loss (Algorithm 1): -A * log pi(a_sampled) + beta * H(pi)
        # Gradient on SAMPLED actions, not true labels.
        log_probs  = torch.log(policy[range(T), actions] + 1e-8)
        entropy    = -(policy * torch.log(policy + 1e-8)).sum(dim=1)
        actor_loss = (-adv * log_probs - beta * entropy).mean()

        # Critic loss (Algorithm 1): (R - V)^2
        critic_loss = ((R_t - value.squeeze(1)) ** 2).mean()

        if metrics is not None:
            metrics.add(n_steps=T, **train_metrics.worker_metrics(
                policy, adv, value, reward_t, actor_loss, critic_loss, n_cls))

        loss = actor_loss + critic_loss

        # Zero LOCAL grads before backward: backward() ACCUMULATES into
        # .grad, and load_state_dict syncs weights but not gradients.
        # Without this, each push sends the sum of all past gradients.
        local_model.zero_grad(set_to_none=True)
        loss.backward()

        # ---- Async gradient push to global ----
        with lock:
            for gp, lp in zip(global_model.parameters(),
                               local_model.parameters()):
                if lp.grad is not None:
                    if gp.grad is None:
                        gp.grad = lp.grad.clone()
                    else:
                        gp.grad += lp.grad
            torch.nn.utils.clip_grad_norm_(global_model.parameters(), max_norm=5.0)
            optimizer.step()
            optimizer.zero_grad()

        total_loss += loss.item()
        n_updates  += 1

    if n_updates > 0:
        worker_losses[worker_id] = total_loss / n_updates


# ---- Main IA3C class -------------------------------------------------------

class IA3C:
    def __init__(self, input_dim, n_classes,
                 gamma=GAMMA, lr=LR, beta=BETA,
                 epsilon=EPSILON, t_max=T_MAX,
                 n_epochs=N_EPOCHS, n_workers=N_WORKERS,
                 attn_dim=ATTN_DIM, momentum=0.9, actor_arch="shared",
                 seed=None):
        self.input_dim  = input_dim
        self.n_classes  = n_classes
        self.gamma      = gamma
        self.lr         = lr
        self.beta       = beta
        self.epsilon    = epsilon
        self.t_max      = t_max
        self.n_epochs   = n_epochs
        self.n_workers  = min(n_workers, os.cpu_count() or 4)
        self.attn_dim   = attn_dim
        self.actor_arch = actor_arch
        self.history    = []      # per-epoch telemetry (train_metrics)
        # Unseeded until 2026-08-13, like DQL and DRL-IDS (Decision 95). As
        # with A3CAD, seeding removes the initialisation component of the
        # variance but NOT the async worker interleaving, so seeded IA3C runs
        # still differ -- the point is to shrink and attribute the spread.
        self.seed       = seed
        if seed is not None:
            torch.manual_seed(seed)
            np.random.seed(seed)
        # Async A3C with Python threading requires CPU.
        # Multiple threads sharing a CUDA default stream cause silent tensor
        # corruption. The paper (Zhou 2021) explicitly uses 12 CPU threads.
        self.device     = torch.device("cpu")
        self.model      = IA3CNet(input_dim, n_classes, attn_dim,
                                  actor_arch=actor_arch).to(self.device)
        # Paper states RMSProp with momentum for the RL network; the momentum
        # VALUE is not stated (0.9 was our default; Mnih 2016 A3C RMSProp
        # uses momentum=0). Exposed as a parameter for the stability ablation.
        # eps=0.1 follows Mnih 2016 A3C to prevent effective-LR explosion
        # when gradients are small (PyTorch default eps=1e-8 amplifies ~20x).
        self.momentum   = momentum
        self.optimizer  = optim.RMSprop(self.model.parameters(),
                                        lr=lr, momentum=momentum, eps=0.1)
        self.lock       = threading.Lock()

    def fit(self, env: IDSEnvironment) -> "IA3C":
        """
        Train the IA3C agent.

        Each epoch: env.reset() shuffles data, then n_workers threads each
        receive a disjoint data chunk and step through it using their own
        local IDSEnvironment (proper async A3C episode interaction).

        Parameters
        ----------
        env : IDSEnvironment
            Training environment (preprocessed data, ia3c_reward: +1/0).
        """
        print(f"  Training IA3C | input_dim={self.input_dim} | "
              f"n_classes={self.n_classes} | workers={self.n_workers}")
        print(f"  gamma={self.gamma} lr={self.lr} beta={self.beta} "
              f"eps={self.epsilon} t_max={self.t_max} epochs={self.n_epochs}")

        # 12 worker threads each spawning multi-threaded torch matmuls
        # oversubscribes the CPU badly; 1 intra-op thread per worker is
        # correct for thread-parallel A3C. Restored after training.
        n_torch_threads = torch.get_num_threads()
        torch.set_num_threads(1)

        for epoch in range(self.n_epochs):
            # Shuffle indices for this epoch and split across workers
            rng = np.random.default_rng(seed=epoch)
            idx = np.arange(env.n_samples)
            rng.shuffle(idx)
            chunks = np.array_split(idx, self.n_workers)

            worker_losses = [0.0] * self.n_workers
            metrics = train_metrics.EpochMetrics()
            threads = []
            for wid in range(self.n_workers):
                X_chunk = env.X[chunks[wid]]
                y_chunk = env.y[chunks[wid]]
                t = threading.Thread(
                    target=_ia3c_worker,
                    args=(wid, self.model, self.optimizer, self.lock,
                          X_chunk, y_chunk, env.reward_fn, env.n_classes,
                          epoch, self.gamma, self.beta,
                          self.t_max, worker_losses, self.n_workers, metrics),
                    daemon=True)
                threads.append(t)
                t.start()
            for t in threads:
                t.join()

            avg_loss = float(np.mean(worker_losses))
            m = metrics.summary()
            m["epoch"], m["avg_loss"] = epoch + 1, avg_loss
            self.history.append(m)
            print(train_metrics.format_line(epoch + 1, self.n_epochs,
                                            avg_loss, m))
            if (epoch + 1) % 10 == 0 or epoch == 0:
                # Train-accuracy probe on a 10K subsample: makes policy
                # capture visible DURING training instead of post mortem.
                probe = np.random.default_rng(epoch).choice(
                    env.n_samples, min(10000, env.n_samples), replace=False)
                preds = self.predict(env.X[probe])
                tacc  = float((preds == env.y[probe]).mean())
                n_cls_used = len(np.unique(preds))
                self.model.train()
                print(f"  Epoch {epoch+1:3d}/{self.n_epochs} | "
                      f"avg_loss={avg_loss:.6f} | train_acc={tacc:.4f} | "
                      f"classes_predicted={n_cls_used}/{self.n_classes}")

        torch.set_num_threads(n_torch_threads)
        return self

    def predict(self, X):
        self.model.eval()
        with torch.no_grad():
            preds = []
            for i in range(0, len(X), 1024):
                xt = torch.tensor(X[i:i+1024], dtype=torch.float32,
                                  device=self.device)
                policy, _ = self.model(xt)
                preds.append(policy.argmax(dim=1).cpu().numpy())
        # Labels are raw class indices — argmax IS the predicted label.
        return np.concatenate(preds)

    def score(self, X, y):
        y_pred = self.predict(X)
        return {
            "accuracy":  accuracy_score(y, y_pred),
            "precision": precision_score(y, y_pred, average="weighted", zero_division=0),
            "recall":    recall_score(y, y_pred, average="weighted", zero_division=0),
            "f1":        f1_score(y, y_pred, average="weighted", zero_division=0),
            "confusion": confusion_matrix(y, y_pred),
            "y_pred":    y_pred,
            "y_true":    y,
        }

    def save(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save({
            "model_state": self.model.state_dict(),
            "config": {
                "input_dim":  self.input_dim,
                "n_classes":  self.n_classes,
                "gamma":      self.gamma,
                "lr":         self.lr,
                "beta":       self.beta,
                "epsilon":    self.epsilon,
                "t_max":      self.t_max,
                "n_epochs":   self.n_epochs,
                "n_workers":  self.n_workers,
                "attn_dim":   self.attn_dim,
            }
        }, path)
        print(f"  Saved model -> {path}")

    @classmethod
    def load(cls, path):
        ckpt = torch.load(path, map_location="cpu")
        cfg  = ckpt["config"]
        obj  = cls(**cfg)
        obj.model.load_state_dict(ckpt["model_state"])
        print(f"  Loaded model <- {path}")
        return obj


def run_dataset(name, load_existing=False, notes=""):
    n_classes   = N_CLASSES[name]
    # The reproduction+ actor gets its own output directory so it can never
    # overwrite the faithful run's model or predictions.
    suffix      = "" if ACTOR_ARCH == "shared" else f"_{ACTOR_ARCH}"
    out_dir     = os.path.join(DATA_DIR, f"{name}_ia3c{suffix}")
    model_path  = os.path.join(out_dir, "ia3c_model.pt")
    result_path = os.path.join(out_dir, "ia3c_result.pkl")
    os.makedirs(out_dir, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"  IA3C -- {name.upper()}")
    print(f"{'='*60}")

    # IA3C uses full preprocessed features (not HGSO-reduced)
    train_env = make_env(name, model="ia3c", split="train", shuffle=True)
    test_env  = make_env(name, model="ia3c", split="test",  shuffle=False)

    input_dim = train_env.n_features
    print(f"  Loaded: train={train_env.X.shape}, test={test_env.X.shape}")
    print(f"  Input dim (preprocessed): {input_dim}")

    if load_existing and os.path.exists(model_path):
        model = IA3C.load(model_path)
    else:
        model = IA3C(input_dim=input_dim, n_classes=n_classes,
                     gamma=GAMMA, lr=LR, beta=BETA, epsilon=EPSILON,
                     t_max=T_MAX, n_epochs=N_EPOCHS, n_workers=N_WORKERS,
                     attn_dim=ATTN_DIM, momentum=MOMENTUM,
                     actor_arch=ACTOR_ARCH, seed=SEED)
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

    run_config = {
        "input_dim": input_dim, "n_classes": n_classes,
        "gamma": GAMMA, "lr": LR, "beta": BETA, "epsilon": EPSILON,
        "t_max": T_MAX, "n_epochs": N_EPOCHS, "n_workers": N_WORKERS,
        "attn_dim": ATTN_DIM, "momentum": MOMENTUM, "seed": SEED,
        "actor_arch": ACTOR_ARCH,
    }
    run_logger.log_run(dataset=name, model="ia3c", config=run_config,
                       results=results, notes=notes, model_src_path=model_path,
                       variant=None if ACTOR_ARCH == "shared" else ACTOR_ARCH,
                       history=getattr(model, "history", None))

    return results


def main():
    global GAMMA, LR, BETA, EPSILON, T_MAX, N_EPOCHS, N_WORKERS, ATTN_DIM
    global ACTOR_ARCH
    global SEED
    parser = argparse.ArgumentParser(
        description="IA3C baseline for network intrusion detection (Zhou 2021)")
    parser.add_argument("--dataset",   default="nslkdd", help="nslkdd, unsw, awid, unsw_official, or all")
    parser.add_argument("--load",      action="store_true")
    parser.add_argument("--gamma",     type=float, default=GAMMA)
    parser.add_argument("--lr",        type=float, default=LR)
    parser.add_argument("--beta",      type=float, default=BETA)
    parser.add_argument("--epsilon",   type=float, default=EPSILON)
    parser.add_argument("--t_max",     type=int,   default=T_MAX)
    parser.add_argument("--n_epochs",  type=int,   default=N_EPOCHS)
    parser.add_argument("--n_workers", type=int,   default=N_WORKERS)
    parser.add_argument("--attn_dim",  type=int,   default=ATTN_DIM)
    parser.add_argument("--actor_arch", choices=["shared", "perfeature"],
                        default="shared",
                        help="REPRODUCTION+ (audit B-3). 'shared' is the "
                             "faithful actor: one Linear(1,d) for every "
                             "feature, mean-pooled over feature tokens. "
                             "'perfeature' gives each feature its own scale "
                             "and offset and pools by learned attention "
                             "instead of the mean. Writes to its own output "
                             "directory.")
    parser.add_argument("--momentum",  type=float, default=0.9,
                        help="RMSProp momentum (paper says 'with momentum', "
                             "value unstated; Mnih 2016 uses 0)")
    parser.add_argument("--seed",      type=int,   default=None,
                        help="Seeds weight init and sampling. Does NOT make "
                             "IA3C bit-reproducible -- 12 async workers "
                             "interleave under the OS scheduler -- but removes "
                             "the init component of the spread.")
    parser.add_argument("--notes",     type=str,   default="",
                        help="Free-text note on what's different about this run, "
                             "saved with the run in results_log.csv")
    args = parser.parse_args()

    GAMMA, LR, BETA    = args.gamma, args.lr, args.beta
    EPSILON, T_MAX     = args.epsilon, args.t_max
    N_EPOCHS, N_WORKERS = args.n_epochs, args.n_workers
    ATTN_DIM           = args.attn_dim
    ACTOR_ARCH         = args.actor_arch
    SEED               = args.seed
    global MOMENTUM
    MOMENTUM           = args.momentum

    datasets = list(N_CLASSES.keys()) if args.dataset == "all" else [args.dataset]
    for ds in datasets:
        run_dataset(ds, load_existing=args.load, notes=args.notes)


if __name__ == "__main__":
    main()
