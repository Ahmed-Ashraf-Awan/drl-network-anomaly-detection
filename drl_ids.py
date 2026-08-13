# ============================================================
# drl_ids.py  --  DRL-IDS: PPO2 + optional LightGBM feature selection
#
# Based on Tharewal et al. 2022:
#   "Intrusion Detection System for Industrial Internet of Things
#    Based on Deep Reinforcement Learning"
#   Wireless Commun. Mobile Computing, vol. 2022, article 9023719
#
# Original implementation: Stable Baselines 2.10.0 / TensorFlow 1.14.0
# This file: PyTorch PPO2 (SB2/TF1.14 not available for Python 3.14)
#
# Architecture (SB2 PPO2 MlpPolicy defaults):
#   Shared trunk: Input(D) -> Linear(64, ReLU) -> Linear(64, ReLU) -> Linear(64, ReLU)
#   Actor head:  Linear(64, n_classes) + Categorical distribution
#   Critic head: Linear(64, 1)
#
# Hyperparameters from Tharewal Table 2:
#   n_env=15, n_steps=512, ent_coef=1e-6, lr: 0.0021->0.0 (linear)
#   max_grad_norm=0.8, n_minibatches=16, gamma=0.0, clip_eps=0.2, noptepochs=4
#   total_timesteps=5_000_000
#
# Data: DRL-IDS uses full preprocessed features (NOT HGSO-reduced).
# Only A3CAD uses HGSO in Dong et al. 2024.
#
# Reward (ppo_reward from ids_env — Tharewal extended for Normal-class stability):
#   Correct attack (label!=Normal, action==label):     +1.0
#   Missed attack or wrong type (label!=Normal, else): -1.0
#   Correct normal (label==Normal, action==Normal):    +0.1  (stability term)
#   False alarm  (label==Normal, action!=Normal):      -0.5  (stability term)
# ============================================================

import os
import argparse
import pickle
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical
from sklearn.metrics import (accuracy_score, precision_score,
                              recall_score, f1_score, confusion_matrix)

from ids_env import make_env, IDSEnvironment
import run_logger
import train_metrics

# Set from --reward. "ppo" = faithful asymmetric 4-case; "unified" = +1/0.
REWARD_MODE = "ppo"

N_CLASSES = {"nslkdd": 5, "unsw": 10, "awid": 4, "unsw_official": 10}
DATA_DIR  = os.path.join(os.path.dirname(__file__), "data", "processed")


# ============================================================
# LightGBM feature selector (optional preprocessing step)
# ============================================================

class LightGBMSelector:
    """
    Ranks features by LightGBM importance and selects the top-k.
    Used only when --lgbm_k > 0. Otherwise all preprocessed features pass through.
    """

    def __init__(self, k):
        self.k           = k
        self.top_indices = None

    def fit(self, X, y_enc):
        try:
            import lightgbm as lgb
        except ImportError:
            raise ImportError(
                "lightgbm not installed. Run: "
                "venv/Scripts/python -m pip install lightgbm"
            )
        print(f"  LightGBM feature selection | total={X.shape[1]} -> top-{self.k}")
        clf = lgb.LGBMClassifier(n_estimators=100, n_jobs=-1, random_state=42,
                                  verbosity=-1)
        clf.fit(X, y_enc)
        importance = clf.feature_importances_
        self.top_indices = np.argsort(importance)[::-1][:self.k]
        self.top_indices = np.sort(self.top_indices)
        print(f"  Selected feature indices: {self.top_indices}")
        return self

    def transform(self, X):
        return X[:, self.top_indices]

    def fit_transform(self, X, y_enc):
        return self.fit(X, y_enc).transform(X)


# ============================================================
# Neural network: shared trunk + actor head + critic head
# ============================================================

class _PPONet(nn.Module):
    """
    Shared MLP trunk with separate actor and critic heads.
    Layer sizes: 3 x 64 (Stable Baselines 2 MlpPolicy default).
    """

    def __init__(self, input_dim, n_classes, hidden=64):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(input_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden),    nn.ReLU(),
            nn.Linear(hidden, hidden),    nn.ReLU(),
        )
        self.actor_head  = nn.Linear(hidden, n_classes)
        self.critic_head = nn.Linear(hidden, 1)

    def forward(self, x):
        h      = self.trunk(x)
        logits = self.actor_head(h)
        value  = self.critic_head(h).squeeze(-1)
        return logits, value

    def get_action_and_value(self, x):
        logits, value = self(x)
        dist    = Categorical(logits=logits)
        action  = dist.sample()
        log_p   = dist.log_prob(action)
        entropy = dist.entropy()
        return action, log_p, entropy, value

    def evaluate_actions(self, x, actions):
        logits, value = self(x)
        dist    = Categorical(logits=logits)
        log_p   = dist.log_prob(actions)
        entropy = dist.entropy()
        return log_p, entropy, value


# ============================================================
# Main DRL-IDS class
# ============================================================

class DRLIDS:
    """
    PPO2-based intrusion detection agent.
    Implements the same fit/predict/score/save/load interface as other models.
    """

    def __init__(self,
                 input_dim,
                 n_classes,
                 n_env         = 15,
                 n_steps       = 512,
                 ent_coef      = 1e-6,
                 vf_coef       = 0.5,
                 seed          = None,
                 lr_start      = 0.0021,
                 lr_end        = 0.0,
                 max_grad_norm = 0.8,
                 n_minibatches = 16,
                 gamma         = 0.0,
                 clip_eps      = 0.2,
                 noptepochs    = 4,
                 total_timesteps = 5_000_000,
                 lgbm_k        = None,
                 hidden        = 64):

        self.input_dim       = input_dim
        self.n_classes       = n_classes
        self.n_env           = n_env
        self.n_steps         = n_steps
        self.ent_coef        = ent_coef
        self.vf_coef         = vf_coef
        self.lr_start        = lr_start
        self.history         = []   # per-update telemetry (train_metrics)
        # Unseeded until 2026-08-13, like DQL. Decision 95 found the DQL
        # control swinging 19.9pp between unseeded runs of one configuration;
        # PPO has the same exposure through network init and the action draw.
        self.seed            = seed
        if seed is not None:
            torch.manual_seed(seed)
            np.random.seed(seed)
        self.lr_end          = lr_end
        self.max_grad_norm   = max_grad_norm
        self.n_minibatches   = n_minibatches
        self.gamma           = gamma
        self.clip_eps        = clip_eps
        self.noptepochs      = noptepochs
        self.total_timesteps = total_timesteps
        self.lgbm_k          = lgbm_k
        self.hidden          = hidden

        self.device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.net       = _PPONet(input_dim, n_classes, hidden).to(self.device)
        self.optimizer = optim.Adam(self.net.parameters(), lr=lr_start)
        self.lgbm_sel  = LightGBMSelector(lgbm_k) if lgbm_k else None
        self._fitted_input_dim = input_dim

    # ----------------------------------------------------------
    # Training
    # ----------------------------------------------------------

    def fit(self, env: IDSEnvironment) -> "DRLIDS":
        """
        Train the DRL-IDS PPO2 agent.

        Rollout collection uses random sampling from env.X / env.y arrays
        (faithful to the paper's SB2 VecEnv approach which draws random
        transitions across 15 parallel environments). Reward is computed
        via env.reward_fn (ppo_reward: asymmetric 4-case).

        Parameters
        ----------
        env : IDSEnvironment
            Training environment (preprocessed data, ppo_reward).
        """
        X     = env.X
        y_enc = env.y
        n_train = len(X)

        # Optional LightGBM feature selection after loading preprocessed data
        if self.lgbm_sel is not None:
            X = self.lgbm_sel.fit_transform(X, y_enc)
            self._fitted_input_dim = X.shape[1]
            self.net       = _PPONet(self._fitted_input_dim, self.n_classes,
                                     self.hidden).to(self.device)
            self.optimizer = optim.Adam(self.net.parameters(), lr=self.lr_start)

        batch_size    = self.n_env * self.n_steps         # 7 680
        minibatch_sz  = batch_size // self.n_minibatches  # 480
        n_updates     = self.total_timesteps // batch_size
        log_interval  = max(1, n_updates // 20)

        print(f"\n  Training DRL-IDS | input_dim={X.shape[1]} | "
              f"n_classes={self.n_classes}")
        print(f"  n_env={self.n_env} n_steps={self.n_steps} "
              f"batch={batch_size} minibatch={minibatch_sz}")
        print(f"  n_updates={n_updates} total_ts={self.total_timesteps:,} "
              f"gamma={self.gamma} clip={self.clip_eps}")

        for update in range(1, n_updates + 1):
            # Linear learning rate decay (Tharewal Table 2: 0.0021 -> 0.0)
            metrics = train_metrics.EpochMetrics()
            frac = 1.0 - (update - 1) / n_updates
            lr   = self.lr_end + frac * (self.lr_start - self.lr_end)
            for g in self.optimizer.param_groups:
                g["lr"] = lr

            # ---- Rollout collection ----
            # Random sampling from the full training set (SB2 VecEnv behaviour:
            # 15 independent envs each drawing random transitions)
            idx     = np.random.choice(n_train, batch_size, replace=True)
            obs_np  = X[idx].astype(np.float32)
            labs_np = y_enc[idx]

            obs_t = torch.tensor(obs_np, device=self.device)
            with torch.no_grad():
                actions_t, old_logp_t, _, values_t = \
                    self.net.get_action_and_value(obs_t)

            actions_np = actions_t.cpu().numpy()

            # Reward from env.reward_fn (ppo_reward: asymmetric 4-case)
            rewards_np = np.array(
                [env.reward_fn(int(actions_np[i]), int(labs_np[i]), env.n_classes)
                 for i in range(batch_size)],
                dtype=np.float32
            )

            # With gamma=0: returns = rewards (no bootstrapping, paper-stated)
            returns_t    = torch.tensor(rewards_np, device=self.device)
            advantages_t = returns_t - values_t.detach()
            advantages_t = ((advantages_t - advantages_t.mean())
                            / (advantages_t.std() + 1e-8))

            # ---- PPO update (noptepochs passes over the batch) ----
            total_pg_loss  = 0.0
            total_vf_loss  = 0.0
            total_ent_loss = 0.0
            n_mb           = 0

            for _ in range(self.noptepochs):
                perm = torch.randperm(batch_size, device=self.device)
                for mb_start in range(0, batch_size, minibatch_sz):
                    mb = perm[mb_start:mb_start + minibatch_sz]

                    new_logp, entropy, new_values = self.net.evaluate_actions(
                        obs_t[mb], actions_t[mb]
                    )

                    ratio    = torch.exp(new_logp - old_logp_t[mb])
                    adv_mb   = advantages_t[mb]

                    pg_loss1 = -adv_mb * ratio
                    pg_loss2 = -adv_mb * ratio.clamp(1 - self.clip_eps,
                                                      1 + self.clip_eps)
                    pg_loss  = torch.max(pg_loss1, pg_loss2).mean()
                    vf_loss  = 0.5 * (new_values - returns_t[mb]).pow(2).mean()
                    ent_loss = entropy.mean()

                    loss = pg_loss + self.vf_coef * vf_loss - self.ent_coef * ent_loss

                    self.optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(self.net.parameters(),
                                             self.max_grad_norm)
                    self.optimizer.step()

                    total_pg_loss  += pg_loss.item()
                    total_vf_loss  += vf_loss.item()
                    total_ent_loss += ent_loss.item()
                    n_mb           += 1

                    # PPO telemetry. Entropy and reward mean the same thing
                    # here as in the A3C models; clip_frac and approx_kl are
                    # PPO's own health checks -- a clip fraction near 1 or a
                    # large KL means the updates are being truncated rather
                    # than followed, which no loss curve reveals.
                    with torch.no_grad():
                        n_act = self.n_classes
                        metrics.add(
                            n_steps=len(mb),
                            reward=float(returns_t[mb].mean()),
                            entropy=float(ent_loss),
                            entropy_frac=float(ent_loss) / float(np.log(n_act)),
                            actor_loss=float(pg_loss),
                            critic_loss=float(vf_loss),
                            adv_abs=float(adv_mb.abs().mean()),
                            value_mean=float(new_values.mean()),
                            value_sd=float(new_values.std())
                            if new_values.numel() > 1 else 0.0,
                            clip_frac=float(((ratio - 1.0).abs()
                                             > self.clip_eps).float().mean()),
                            approx_kl=float((old_logp_t[mb] - new_logp).mean()),
                            lr=lr,
                        )

            m = metrics.summary()
            m["epoch"] = update
            m["avg_loss"] = total_pg_loss / max(n_mb, 1)
            m["lr"] = lr
            self.history.append(m)
            if update % log_interval == 0 or update == 1:
                ts = update * batch_size
                print(train_metrics.format_line(update, n_updates,
                                                m["avg_loss"], m)
                      + f" | ts={ts:,} lr={lr:.6f}")

        print("  DRL-IDS training complete.")
        return self

    # ----------------------------------------------------------
    # Inference
    # ----------------------------------------------------------

    def predict(self, X):
        if self.lgbm_sel is not None:
            X = self.lgbm_sel.transform(X)
        self.net.eval()
        preds = []
        with torch.no_grad():
            for i in range(0, len(X), 1024):
                xb = torch.tensor(X[i:i + 1024].astype(np.float32),
                                   device=self.device)
                logits, _ = self.net(xb)
                preds.append(logits.argmax(1).cpu().numpy())
        # Labels are raw class indices — argmax IS the predicted label.
        return np.concatenate(preds)

    def score(self, X, y):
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

    # ----------------------------------------------------------
    # Persistence
    # ----------------------------------------------------------

    def save(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        payload = {
            "net_state":  self.net.state_dict(),
            "lgbm_sel":   self.lgbm_sel,
            "cfg": {
                "input_dim":        self.input_dim,
                "n_classes":        self.n_classes,
                "n_env":            self.n_env,
                "n_steps":          self.n_steps,
                "ent_coef":         self.ent_coef,
                "vf_coef":          self.vf_coef,
                "lr_start":         self.lr_start,
                "lr_end":           self.lr_end,
                "max_grad_norm":    self.max_grad_norm,
                "n_minibatches":    self.n_minibatches,
                "gamma":            self.gamma,
                "clip_eps":         self.clip_eps,
                "noptepochs":       self.noptepochs,
                "total_timesteps":  self.total_timesteps,
                "lgbm_k":           self.lgbm_k,
                "hidden":           self.hidden,
            }
        }
        torch.save(payload, path)
        print(f"  Saved -> {path}")

    @classmethod
    def load(cls, path):
        d   = torch.load(path, map_location="cpu")
        obj = cls(**d["cfg"])
        obj.net.load_state_dict(d["net_state"])
        obj.lgbm_sel = d["lgbm_sel"]
        return obj


# ============================================================
# Run helpers
# ============================================================

SEED = None   # unseeded reproduces the historical behaviour


def run_dataset(dataset_name, lgbm_k=None, load_existing=False,
                total_timesteps=5_000_000, notes=""):
    n_classes   = N_CLASSES[dataset_name]
    out_dir     = os.path.join(DATA_DIR, f"{dataset_name}_drlids")
    model_path  = os.path.join(out_dir, "drlids_model.pt")
    result_path = os.path.join(out_dir, "drlids_result.pkl")
    os.makedirs(out_dir, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"  DRL-IDS -- {dataset_name.upper()}")
    print(f"{'='*60}")

    # DRL-IDS uses full preprocessed features (not HGSO-reduced)
    # REWARD_MODE: "ppo" is the faithful DRL-IDS reward (asymmetric 4-case,
    # Decision 15). "unified" swaps in the +1/0 reward that DQL, IA3C and
    # A3CAD all use, so all four models share one reward definition
    # (supervisor request 2026-07-28, item 4). Not paper-faithful for DRL-IDS.
    _rm = "dql" if REWARD_MODE == "unified" else "ppo"
    train_env = make_env(dataset_name, model=_rm, split="train", shuffle=True)
    test_env  = make_env(dataset_name, model=_rm, split="test",  shuffle=False)
    if REWARD_MODE == "unified":
        print("  [reward] using the unified +1/0 reward, not DRL-IDS's "
              "asymmetric 4-case (reproduction+)")

    input_dim = train_env.n_features
    print(f"  Loaded: train={train_env.X.shape}, test={test_env.X.shape}")
    print(f"  Input dim (preprocessed): {input_dim}")

    if load_existing and os.path.exists(model_path):
        model = DRLIDS.load(model_path)
    else:
        model = DRLIDS(input_dim=input_dim, n_classes=n_classes,
                       lgbm_k=lgbm_k, total_timesteps=total_timesteps,
                       seed=SEED)
        model.fit(train_env)
        model.save(model_path)

    print("  Evaluating on test set...")
    results = model.score(test_env.X, test_env.y)

    print(f"\n  Results on {dataset_name.upper()} test set:")
    print(f"    Accuracy  : {results['accuracy']:.4f}")
    print(f"    Precision : {results['precision']:.4f}")
    print(f"    Recall    : {results['recall']:.4f}")
    print(f"    F1-Score  : {results['f1']:.4f}")

    with open(result_path, "wb") as f:
        pickle.dump(results, f)
    print(f"  Saved results -> {result_path}")

    run_config = {
        "input_dim": model.input_dim, "n_classes": model.n_classes,
        "n_env": model.n_env, "n_steps": model.n_steps,
        "ent_coef": model.ent_coef, "vf_coef": model.vf_coef,
        "lr_start": model.lr_start, "lr_end": model.lr_end, "seed": SEED,
        "max_grad_norm": model.max_grad_norm, "n_minibatches": model.n_minibatches,
        "gamma": model.gamma, "clip_eps": model.clip_eps,
        "noptepochs": model.noptepochs, "total_timesteps": model.total_timesteps,
        "lgbm_k": model.lgbm_k, "hidden": model.hidden,
    }
    variant = f"lgbm_k{lgbm_k}" if lgbm_k else "no_lgbm"
    run_logger.log_run(dataset=dataset_name, model="drlids", config=run_config,
                       results=results, variant=variant, notes=notes,
                       model_src_path=model_path,
                       history=getattr(model, "history", None))

    return results


def main():
    parser = argparse.ArgumentParser(
        description="DRL-IDS (PPO2) for Dong et al. 2024")
    parser.add_argument("--dataset",    default="nslkdd",
                        help="nslkdd, unsw, awid, unsw_official, or all")
    parser.add_argument("--lgbm_k",     type=int,  default=None,
                        help="LightGBM top-k feature selection (default: off)")
    parser.add_argument("--timesteps",  type=int,  default=5_000_000,
                        help="Total PPO timesteps (default: 5M)")
    parser.add_argument("--load",       action="store_true",
                        help="Load saved model instead of training")
    parser.add_argument("--reward", choices=["ppo", "unified"], default="ppo",
                        help="'unified' uses the +1/0 reward shared by DQL, "
                             "IA3C and A3CAD instead of DRL-IDS's asymmetric "
                             "4-case reward (supervisor item 4)")
    parser.add_argument("--seed", type=int, default=None,

                        help="Seeds network init and the action draw. "

                             "DRL-IDS was unseeded until 2026-08-13.")
    parser.add_argument("--notes",      type=str, default="",
                        help="Free-text note on what's different about this run, "
                             "saved with the run in results_log.csv")
    args = parser.parse_args()
    global SEED
    SEED = args.seed
    global REWARD_MODE
    REWARD_MODE = args.reward

    datasets = list(N_CLASSES.keys()) if args.dataset == "all" else [args.dataset]
    for ds in datasets:
        run_dataset(ds, lgbm_k=args.lgbm_k, load_existing=args.load,
                    total_timesteps=args.timesteps, notes=args.notes)


if __name__ == "__main__":
    main()
