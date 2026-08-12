# ============================================================
# dql.py  --  DQL: Deep Q-Learning for Network Intrusion Detection
#
# Alavizadeh et al. 2022: "Deep Q-Learning Based Reinforcement
# Learning Approach for Network Intrusion Detection", Computers 11(3)
#
# Used as baseline [10] in Dong et al. 2024.
#
# Architecture (Table 3 / Section 6):
#   Input(D) -> Dense(100, ReLU) -> Dense(100, ReLU) -> Dense(n_classes, ReLU)
#
# All parameters stated in paper (Table 3):
#   n_episodes=200, n_iterations=100, batch_size=500
#   epsilon=0.9, decay_rate=0.99, gamma=0.001
#   2 hidden layers x 100 units, ReLU activation (all layers)
#   Loss: MSE, Weight init: Normal
#
# Parameters NOT stated in paper (chosen defaults):
#   lr=1e-3 (Adam) -- paper uses TF 1.13.2, does not specify optimizer/lr
#
# Data: DQL uses full preprocessed features (NOT HGSO-reduced).
# Only A3CAD uses HGSO in Dong et al. 2024.
# ============================================================

import os
import argparse
import pickle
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

# ---- Hyperparameters (all stated in paper Table 3) -------------------------
N_EPISODES   = 200
N_ITERATIONS = 100
BATCH_SIZE   = 500
EPSILON      = 0.9
DECAY_RATE   = 0.99
SEED         = None   # unseeded reproduces the historical behaviour
GAMMA        = 0.001
LR           = 1e-3        # not stated; Adam default

N_CLASSES = {"nslkdd": 5, "unsw": 10, "awid": 4, "unsw_official": 10,
             "unsw_raw_ip": 10, "unsw_raw_ip_noip": 10}

DATA_DIR = os.path.join(os.path.dirname(__file__), "data", "processed")


class QNetwork(nn.Module):
    """
    Fully connected DQN: Input -> Dense(100,ReLU) -> Dense(100,ReLU) -> Dense(n,ReLU)
    ReLU on output layer ensures non-negative Q-values (stated in paper Section 6).
    Normal weight initialization (stated in Table 3).
    """
    def __init__(self, input_dim: int, n_classes: int):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, 100)
        self.fc2 = nn.Linear(100, 100)
        self.fc3 = nn.Linear(100, n_classes)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=0.05)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))   # ReLU on output to ensure positive Q-values
        return x


class DQL:
    def __init__(self, input_dim, n_classes,
                 n_episodes=N_EPISODES, n_iterations=N_ITERATIONS,
                 batch_size=BATCH_SIZE, epsilon=EPSILON,
                 decay_rate=DECAY_RATE, gamma=GAMMA, lr=LR, seed=None):
        # DQL was UNSEEDED for this project's entire history, which is how a
        # 19.9pp swing on UNSW-official (0.7313 -> 0.5322) on the identical
        # configuration went unnoticed -- on the model used as the reproduction
        # CONTROL. Two unseeded sources: network initialisation and the
        # epsilon-greedy action draw. Seed BEFORE QNetwork is constructed.
        self.seed = seed
        if seed is not None:
            torch.manual_seed(seed)
            np.random.seed(seed)
        self.input_dim    = input_dim
        self.n_classes    = n_classes
        self.n_episodes   = n_episodes
        self.n_iterations = n_iterations
        self.batch_size   = batch_size
        self.epsilon      = epsilon
        self.decay_rate   = decay_rate
        self.history      = []      # per-episode telemetry (train_metrics)
        self.gamma        = gamma
        self.lr           = lr
        self.device       = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model        = QNetwork(input_dim, n_classes).to(self.device)
        self.optimizer    = optim.Adam(self.model.parameters(), lr=lr)
        self.loss_fn      = nn.MSELoss()

    def fit(self, env: IDSEnvironment) -> "DQL":
        """
        Train the DQL agent.

        Each episode starts with env.reset() (which shuffles the data).
        Within the episode, we process the dataset in consecutive windows
        of batch_size (paper Section 6: state = batch of 500 records).
        Reward is queried from env.reward_fn (dql_reward: +1/0).

        Parameters
        ----------
        env : IDSEnvironment
            Training environment. Provides X, y, reward_fn, n_classes.
        """
        n = env.n_samples

        print(f"  Training DQL | input_dim={self.input_dim} | "
              f"n_classes={self.n_classes}")
        print(f"  episodes={self.n_episodes} iters={self.n_iterations} "
              f"bs={self.batch_size} eps={self.epsilon} "
              f"decay={self.decay_rate} gamma={self.gamma}")

        # Epsilon-greedy exploration rate. Alavizadeh 2022 Algorithm 1:
        # epsilon is initialized ONCE (Table 3) and decays across the whole
        # training run; the episode loop resets states but NOT epsilon
        # (Figure 5 shows one continuous decay curve, no sawtooth).
        eps = self.epsilon

        for ep in range(self.n_episodes):
            metrics = train_metrics.EpochMetrics()
            # Reset env to reshuffle data for this episode
            env.reset()
            X_ep = env.X[env._order]
            y_ep = env.y[env._order]

            ep_loss = 0.0
            ep_rew  = 0.0
            n_upd   = 0

            # Process dataset in consecutive windows (paper: "state = batch of records")
            pos = 0
            for _ in range(self.n_iterations):
                # Wrap around if needed
                if pos + self.batch_size >= n:
                    pos = 0

                s_idx  = slice(pos, pos + self.batch_size)
                end2   = min(pos + 2 * self.batch_size, n)
                s_next = slice(pos + self.batch_size, end2)

                st       = torch.tensor(X_ep[s_idx],  dtype=torch.float32, device=self.device)
                st1      = torch.tensor(X_ep[s_next], dtype=torch.float32, device=self.device)
                labels_t = y_ep[s_idx]
                bs_actual = len(st)

                # Q-values for current state
                self.model.eval()
                with torch.no_grad():
                    qv = self.model(st)  # (bs, n_classes)

                # Epsilon-greedy action selection (Algorithm 1):
                # decay fires only inside the exploration branch —
                # "AVi <- Create_random(...); e <- e * decoy_rate"
                if np.random.rand() < eps:
                    av = np.random.randint(0, self.n_classes, size=bs_actual)
                    eps *= self.decay_rate
                else:
                    av = qv.argmax(dim=1).cpu().numpy()

                # Reward from env.reward_fn (dql_reward: +1 correct, 0 incorrect)
                rv = np.array(
                    [env.reward_fn(int(av[i]), int(labels_t[i]), env.n_classes)
                     for i in range(bs_actual)],
                    dtype=np.float32
                )

                # Q-values for next state
                with torch.no_grad():
                    bs1 = len(st1)
                    if bs1 == 0:
                        qv_next = torch.zeros(bs_actual, self.n_classes, device=self.device)
                    else:
                        qv_next_raw = self.model(st1)
                        if bs1 < bs_actual:
                            pad     = torch.zeros(bs_actual - bs1, self.n_classes, device=self.device)
                            qv_next = torch.cat([qv_next_raw, pad], dim=0)
                        else:
                            qv_next = qv_next_raw[:bs_actual]

                # Target Q: QT_i = r_i + gamma * max(Q'(s'))
                rv_t        = torch.tensor(rv, dtype=torch.float32, device=self.device)
                qv_next_max = qv_next.max(dim=1)[0]
                qt          = qv.clone()
                for i in range(bs_actual):
                    qt[i, av[i]] = rv_t[i] + self.gamma * qv_next_max[i]

                self.model.train()
                self.optimizer.zero_grad()
                qv_pred = self.model(st)
                loss    = self.loss_fn(qv_pred, qt.detach())
                loss.backward()
                self.optimizer.step()

                ep_loss += loss.item()
                ep_rew  += rv.sum()
                n_upd   += 1
                pos     += self.batch_size

                # Per-episode telemetry. DQL has no policy entropy -- it is
                # value-based -- so the health signals are different: epsilon
                # (is it still exploring), the Q-value scale and spread (a
                # collapsed Q function is flat across actions), and the TD
                # error actually being minimised.
                with torch.no_grad():
                    metrics.add(
                        n_steps=bs_actual,
                        reward=float(rv.mean()),
                        epsilon=float(eps),
                        q_mean=float(qv.mean()),
                        q_sd=float(qv.std()) if qv.numel() > 1 else 0.0,
                        max_prob=float(
                            torch.softmax(qv, dim=1).max(dim=1).values.mean()),
                        td_error=float((qt - qv).abs().mean()),
                        critic_loss=float(loss.detach()),
                    )

            avg_loss = ep_loss / max(n_upd, 1)
            m = metrics.summary()
            m["epoch"], m["avg_loss"] = ep + 1, float(avg_loss)
            self.history.append(m)
            if (ep + 1) % 20 == 0 or ep == 0:
                print(train_metrics.format_line(ep + 1, self.n_episodes,
                                                avg_loss, m))

        return self

    def predict(self, X):
        self.model.eval()
        with torch.no_grad():
            preds = []
            for i in range(0, len(X), 1024):
                xt = torch.tensor(X[i:i+1024], dtype=torch.float32, device=self.device)
                qv = self.model(xt)
                preds.append(qv.argmax(dim=1).cpu().numpy())
        # Labels are raw class indices (0..n_classes-1) throughout — the
        # network's argmax IS the predicted label. No re-encoding.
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
                "input_dim":    self.input_dim,
                "n_classes":    self.n_classes,
                "n_episodes":   self.n_episodes,
                "n_iterations": self.n_iterations,
                "batch_size":   self.batch_size,
                "epsilon":      self.epsilon,
                "decay_rate":   self.decay_rate,
                "gamma":        self.gamma,
                "lr":           self.lr,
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
    out_dir     = os.path.join(DATA_DIR, f"{name}_dql")
    model_path  = os.path.join(out_dir, "dql_model.pt")
    result_path = os.path.join(out_dir, "dql_result.pkl")
    os.makedirs(out_dir, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"  DQL -- {name.upper()}")
    print(f"{'='*60}")

    # DQL uses full preprocessed features (not HGSO-reduced)
    train_env = make_env(name, model="dql", split="train", shuffle=True)
    test_env  = make_env(name, model="dql", split="test",  shuffle=False)

    input_dim = train_env.n_features
    print(f"  Loaded: train={train_env.X.shape}, test={test_env.X.shape}")
    print(f"  Input dim (preprocessed): {input_dim}")

    if load_existing and os.path.exists(model_path):
        model = DQL.load(model_path)
    else:
        model = DQL(input_dim=input_dim, n_classes=n_classes,
                    n_episodes=N_EPISODES, n_iterations=N_ITERATIONS,
                    batch_size=BATCH_SIZE, epsilon=EPSILON,
                    decay_rate=DECAY_RATE, gamma=GAMMA, lr=LR, seed=SEED)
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
        "n_episodes": N_EPISODES, "n_iterations": N_ITERATIONS,
        "batch_size": BATCH_SIZE, "epsilon": EPSILON,
        "decay_rate": DECAY_RATE, "gamma": GAMMA, "lr": LR, "seed": SEED,
    }
    run_logger.log_run(dataset=name, model="dql", config=run_config,
                       results=results, notes=notes, model_src_path=model_path,
                       history=getattr(model, "history", None))

    return results


def main():
    global N_EPISODES, N_ITERATIONS, BATCH_SIZE, EPSILON, DECAY_RATE, GAMMA, LR
    global SEED
    parser = argparse.ArgumentParser(
        description="DQL baseline for network intrusion detection (Alavizadeh 2022)")
    parser.add_argument("--dataset",      default="nslkdd", help="nslkdd, unsw, awid, unsw_official, unsw_raw_ip, unsw_raw_ip_noip, or all")
    parser.add_argument("--load",         action="store_true")
    parser.add_argument("--n_episodes",   type=int,   default=N_EPISODES)
    parser.add_argument("--n_iterations", type=int,   default=N_ITERATIONS)
    parser.add_argument("--batch_size",   type=int,   default=BATCH_SIZE)
    parser.add_argument("--epsilon",      type=float, default=EPSILON)
    parser.add_argument("--decay_rate",   type=float, default=DECAY_RATE)
    parser.add_argument("--gamma",        type=float, default=GAMMA)
    parser.add_argument("--lr",           type=float, default=LR)
    parser.add_argument("--seed",         type=int,   default=SEED,
                        help="Seeds network init and the epsilon-greedy draw. "
                             "DQL was UNSEEDED until 2026-08-12; on "
                             "UNSW-official the identical configuration varied "
                             "by 19.9pp between two runs.")
    parser.add_argument("--notes",        type=str,   default="",
                        help="Free-text note on what's different about this run, "
                             "saved with the run in results_log.csv")
    args = parser.parse_args()
    SEED = args.seed

    N_EPISODES, N_ITERATIONS = args.n_episodes, args.n_iterations
    BATCH_SIZE               = args.batch_size
    EPSILON, DECAY_RATE      = args.epsilon, args.decay_rate
    GAMMA, LR                = args.gamma, args.lr

    datasets = list(N_CLASSES.keys()) if args.dataset == "all" else [args.dataset]
    for ds in datasets:
        run_dataset(ds, load_existing=args.load, notes=args.notes)


if __name__ == "__main__":
    main()
