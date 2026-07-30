# ============================================================
# baselines.py  --  Classical and DL baseline models
#
# Comparison baselines for Dong et al. 2024 Tables 1-4:
#
#   NB   -- Gaussian Naive Bayes (sklearn)
#   SVM  -- Support Vector Machine, RBF kernel (sklearn)
#   MLP  -- Multi-Layer Perceptron (PyTorch, 2x100 ReLU)
#   CNN  -- 1-D Convolutional Network (PyTorch, tabular features as sequence)
#   DQN  -- Deep Q-Network with experience replay + target network (PyTorch)
#            Standard Mnih 2015 DQN; differs from DQL [10] in that DQL uses
#            no replay buffer and no target network.
#
# Architecture choices for unspecified baselines:
#   MLP: same 2x100-unit ReLU topology as DQL to isolate RL benefit
#   CNN: 1-D conv over feature dimension (standard tabular CNN approach)
#   DQN: replay_size=10000, target_update=100, eps decay 1.0->0.05 (Mnih 2015)
# ============================================================

import os
import argparse
import pickle
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from collections import deque
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (accuracy_score, precision_score,
                              recall_score, f1_score, confusion_matrix)

DATASET_CFG = {
    "nslkdd": (5,  91),
    "unsw":   (10, 164),
    "awid":   (4,  29),
}
DATA_DIR = os.path.join(os.path.dirname(__file__), "data", "processed")

MODELS = ["nb", "svm", "mlp", "cnn", "dqn"]


# ============================================================
# Shared helpers
# ============================================================

def _metrics(y_true, y_pred):
    return {
        "accuracy":  accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, average="weighted", zero_division=0),
        "recall":    recall_score(y_true, y_pred, average="weighted", zero_division=0),
        "f1":        f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "confusion": confusion_matrix(y_true, y_pred),
        "y_pred":    y_pred,
    }


# ============================================================
# Naive Bayes
# ============================================================

class NaiveBayes:
    """GaussianNB wrapper with same interface as DRL models."""

    def __init__(self):
        self.clf = GaussianNB()
        self.le  = LabelEncoder()

    def fit(self, X, y):
        print(f"  Training NaiveBayes | samples={len(X)}")
        y_enc = self.le.fit_transform(y)
        self.clf.fit(X, y_enc)
        return self

    def predict(self, X):
        return self.le.inverse_transform(self.clf.predict(X))

    def score(self, X, y):
        return _metrics(y, self.predict(X))

    def save(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({"clf": self.clf, "le": self.le}, f)
        print(f"  Saved -> {path}")

    @classmethod
    def load(cls, path):
        obj = cls()
        with open(path, "rb") as f:
            d = pickle.load(f)
        obj.clf, obj.le = d["clf"], d["le"]
        return obj


# ============================================================
# SVM
# ============================================================

class SVMModel:
    """SVC with RBF kernel. Subsampled to 50k for tractability."""

    MAX_TRAIN = 50_000

    def __init__(self, C=1.0, kernel="rbf"):
        self.C      = C
        self.kernel = kernel
        self.clf    = SVC(C=C, kernel=kernel, decision_function_shape="ovr",
                          cache_size=2000)
        self.le     = LabelEncoder()

    def fit(self, X, y):
        if len(X) > self.MAX_TRAIN:
            idx = np.random.choice(len(X), self.MAX_TRAIN, replace=False)
            X, y = X[idx], np.asarray(y)[idx]
            print(f"  SVM: subsampled to {self.MAX_TRAIN} (full set too large)")
        print(f"  Training SVM | samples={len(X)} C={self.C} kernel={self.kernel}")
        y_enc = self.le.fit_transform(y)
        self.clf.fit(X, y_enc)
        return self

    def predict(self, X):
        return self.le.inverse_transform(self.clf.predict(X))

    def score(self, X, y):
        return _metrics(y, self.predict(X))

    def save(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({"clf": self.clf, "le": self.le,
                         "C": self.C, "kernel": self.kernel}, f)
        print(f"  Saved -> {path}")

    @classmethod
    def load(cls, path):
        with open(path, "rb") as f:
            d = pickle.load(f)
        obj = cls(C=d["C"], kernel=d["kernel"])
        obj.clf, obj.le = d["clf"], d["le"]
        return obj


# ============================================================
# MLP  (2 x 100 hidden units, ReLU — same topology as DQL)
# ============================================================

class _MLPNet(nn.Module):
    def __init__(self, input_dim, n_classes):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 100), nn.ReLU(),
            nn.Linear(100, 100),       nn.ReLU(),
            nn.Linear(100, n_classes),
        )

    def forward(self, x):
        return self.net(x)


class MLPModel:
    def __init__(self, input_dim, n_classes,
                 lr=1e-3, n_epochs=50, batch_size=256):
        self.input_dim  = input_dim
        self.n_classes  = n_classes
        self.lr         = lr
        self.n_epochs   = n_epochs
        self.batch_size = batch_size
        self.device     = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model      = _MLPNet(input_dim, n_classes).to(self.device)
        self.optimizer  = optim.Adam(self.model.parameters(), lr=lr)
        self.le         = LabelEncoder()

    def fit(self, X, y):
        y_enc = self.le.fit_transform(y)
        print(f"  Training MLP | input_dim={self.input_dim} | "
              f"n_classes={self.n_classes} | epochs={self.n_epochs}")
        n = len(X)
        for ep in range(self.n_epochs):
            idx = np.random.permutation(n)
            ep_loss = 0.0
            n_batches = 0
            for i in range(0, n, self.batch_size):
                b = idx[i:i + self.batch_size]
                xb = torch.tensor(X[b], dtype=torch.float32, device=self.device)
                yb = torch.tensor(y_enc[b], dtype=torch.long, device=self.device)
                self.optimizer.zero_grad()
                logits = self.model(xb)
                loss   = F.cross_entropy(logits, yb)
                loss.backward()
                self.optimizer.step()
                ep_loss  += loss.item()
                n_batches += 1
            if (ep + 1) % 10 == 0 or ep == 0:
                print(f"  Epoch {ep+1:3d}/{self.n_epochs} | "
                      f"loss={ep_loss/n_batches:.4f}")
        return self

    def predict(self, X):
        self.model.eval()
        with torch.no_grad():
            preds = []
            for i in range(0, len(X), 1024):
                xb = torch.tensor(X[i:i+1024], dtype=torch.float32, device=self.device)
                preds.append(self.model(xb).argmax(1).cpu().numpy())
        return self.le.inverse_transform(np.concatenate(preds))

    def score(self, X, y):
        return _metrics(y, self.predict(X))

    def save(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save({
            "state": self.model.state_dict(),
            "le":    self.le.classes_,
            "cfg":   {"input_dim": self.input_dim, "n_classes": self.n_classes,
                      "lr": self.lr, "n_epochs": self.n_epochs,
                      "batch_size": self.batch_size}
        }, path)
        print(f"  Saved -> {path}")

    @classmethod
    def load(cls, path):
        d   = torch.load(path, map_location="cpu")
        obj = cls(**d["cfg"])
        obj.model.load_state_dict(d["state"])
        obj.le.classes_ = d["le"]
        return obj


# ============================================================
# CNN  (1-D convolution over feature dimension)
# ============================================================

class _CNNNet(nn.Module):
    """
    Treats the D input features as a sequence of length D with 1 channel.
    Three conv layers downsample the feature sequence, then a FC head classifies.
    """
    def __init__(self, input_dim, n_classes):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=5, padding=2), nn.ReLU(),
            nn.Conv1d(32, 64, kernel_size=3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool1d(16),
        )
        self.fc = nn.Sequential(
            nn.Linear(64 * 16, 128), nn.ReLU(),
            nn.Linear(128, n_classes),
        )

    def forward(self, x):
        x = x.unsqueeze(1)          # (batch, 1, D)
        x = self.conv(x)            # (batch, 64, 16)
        x = x.flatten(1)            # (batch, 1024)
        return self.fc(x)


class CNNModel:
    def __init__(self, input_dim, n_classes,
                 lr=1e-3, n_epochs=50, batch_size=256):
        self.input_dim  = input_dim
        self.n_classes  = n_classes
        self.lr         = lr
        self.n_epochs   = n_epochs
        self.batch_size = batch_size
        self.device     = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model      = _CNNNet(input_dim, n_classes).to(self.device)
        self.optimizer  = optim.Adam(self.model.parameters(), lr=lr)
        self.le         = LabelEncoder()

    def fit(self, X, y):
        y_enc = self.le.fit_transform(y)
        print(f"  Training CNN | input_dim={self.input_dim} | "
              f"n_classes={self.n_classes} | epochs={self.n_epochs}")
        n = len(X)
        for ep in range(self.n_epochs):
            idx = np.random.permutation(n)
            ep_loss = 0.0
            n_batches = 0
            for i in range(0, n, self.batch_size):
                b = idx[i:i + self.batch_size]
                xb = torch.tensor(X[b], dtype=torch.float32, device=self.device)
                yb = torch.tensor(y_enc[b], dtype=torch.long, device=self.device)
                self.optimizer.zero_grad()
                logits = self.model(xb)
                loss   = F.cross_entropy(logits, yb)
                loss.backward()
                self.optimizer.step()
                ep_loss  += loss.item()
                n_batches += 1
            if (ep + 1) % 10 == 0 or ep == 0:
                print(f"  Epoch {ep+1:3d}/{self.n_epochs} | "
                      f"loss={ep_loss/n_batches:.4f}")
        return self

    def predict(self, X):
        self.model.eval()
        with torch.no_grad():
            preds = []
            for i in range(0, len(X), 1024):
                xb = torch.tensor(X[i:i+1024], dtype=torch.float32, device=self.device)
                preds.append(self.model(xb).argmax(1).cpu().numpy())
        return self.le.inverse_transform(np.concatenate(preds))

    def score(self, X, y):
        return _metrics(y, self.predict(X))

    def save(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save({
            "state": self.model.state_dict(),
            "le":    self.le.classes_,
            "cfg":   {"input_dim": self.input_dim, "n_classes": self.n_classes,
                      "lr": self.lr, "n_epochs": self.n_epochs,
                      "batch_size": self.batch_size}
        }, path)
        print(f"  Saved -> {path}")

    @classmethod
    def load(cls, path):
        d   = torch.load(path, map_location="cpu")
        obj = cls(**d["cfg"])
        obj.model.load_state_dict(d["state"])
        obj.le.classes_ = d["le"]
        return obj


# ============================================================
# DQN  (Mnih 2015: replay buffer + target network)
# ============================================================
# Differs from DQL [10] (Alavizadeh 2022):
#   DQL: no replay buffer, no target network, sequential batch processing
#   DQN: experience replay (10k), fixed target network (update every 100 steps)

class _DQNNet(nn.Module):
    def __init__(self, input_dim, n_classes):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 100), nn.ReLU(),
            nn.Linear(100, 100),       nn.ReLU(),
            nn.Linear(100, n_classes),
        )

    def forward(self, x):
        return self.net(x)


class ReplayBuffer:
    def __init__(self, capacity):
        self.buf = deque(maxlen=capacity)

    def push(self, s, a, r, s_next):
        self.buf.append((s, a, r, s_next))

    def sample(self, n):
        batch = random.sample(self.buf, n)
        s, a, r, s_next = zip(*batch)
        return (np.array(s,      dtype=np.float32),
                np.array(a,      dtype=np.int64),
                np.array(r,      dtype=np.float32),
                np.array(s_next, dtype=np.float32))

    def __len__(self):
        return len(self.buf)


class DQN:
    def __init__(self, input_dim, n_classes,
                 gamma=0.99, lr=1e-3,
                 epsilon_start=1.0, epsilon_end=0.05, epsilon_decay=0.995,
                 batch_size=32, replay_size=10_000,
                 target_update=100, n_epochs=20):
        self.input_dim     = input_dim
        self.n_classes     = n_classes
        self.gamma         = gamma
        self.lr            = lr
        self.eps           = epsilon_start
        self.eps_end       = epsilon_end
        self.eps_decay     = epsilon_decay
        self.batch_size    = batch_size
        self.replay_size   = replay_size
        self.target_update = target_update
        self.n_epochs      = n_epochs
        self.device        = torch.device("cpu")
        self.online        = _DQNNet(input_dim, n_classes).to(self.device)
        self.target        = _DQNNet(input_dim, n_classes).to(self.device)
        self.target.load_state_dict(self.online.state_dict())
        self.target.eval()
        self.optimizer     = optim.Adam(self.online.parameters(), lr=lr)
        self.buffer        = ReplayBuffer(replay_size)
        self.le            = LabelEncoder()
        self._step         = 0

    def fit(self, X, y):
        y_enc = self.le.fit_transform(y)
        n     = len(X)
        print(f"  Training DQN | input_dim={self.input_dim} | "
              f"n_classes={self.n_classes} | epochs={self.n_epochs}")
        print(f"  gamma={self.gamma} lr={self.lr} replay={self.replay_size} "
              f"target_update={self.target_update}")

        for ep in range(self.n_epochs):
            idx     = np.random.permutation(n)
            ep_loss = 0.0
            n_upd   = 0

            for i in range(n - 1):
                s      = X[idx[i]]
                s_next = X[idx[i + 1]]
                label  = y_enc[idx[i]]

                # Epsilon-greedy action
                if np.random.rand() < self.eps:
                    a = np.random.randint(self.n_classes)
                else:
                    self.online.eval()
                    with torch.no_grad():
                        st = torch.tensor(s, dtype=torch.float32, device=self.device).unsqueeze(0)
                        a  = self.online(st).argmax(1).item()

                # Reward: 1 if predicted class matches label, 0 otherwise
                r = float(a == label)
                self.buffer.push(s, a, r, s_next)

                # Decay epsilon
                self.eps = max(self.eps_end, self.eps * self.eps_decay)
                self._step += 1

                # Train when buffer is large enough
                if len(self.buffer) >= self.batch_size:
                    bs, ba, br, bs_next = self.buffer.sample(self.batch_size)
                    st      = torch.tensor(bs,      dtype=torch.float32, device=self.device)
                    at      = torch.tensor(ba,      dtype=torch.long,    device=self.device)
                    rt      = torch.tensor(br,      dtype=torch.float32, device=self.device)
                    st_next = torch.tensor(bs_next, dtype=torch.float32, device=self.device)

                    self.online.train()
                    q_online = self.online(st).gather(1, at.unsqueeze(1)).squeeze(1)

                    with torch.no_grad():
                        q_target = rt + self.gamma * self.target(st_next).max(1)[0]

                    loss = F.mse_loss(q_online, q_target)
                    self.optimizer.zero_grad()
                    loss.backward()
                    self.optimizer.step()

                    ep_loss += loss.item()
                    n_upd   += 1

                # Sync target network
                if self._step % self.target_update == 0:
                    self.target.load_state_dict(self.online.state_dict())

            if (ep + 1) % 5 == 0 or ep == 0:
                avg = ep_loss / max(n_upd, 1)
                print(f"  Epoch {ep+1:3d}/{self.n_epochs} | "
                      f"loss={avg:.4f} | eps={self.eps:.3f}")
        return self

    def predict(self, X):
        self.online.eval()
        with torch.no_grad():
            preds = []
            for i in range(0, len(X), 1024):
                xb = torch.tensor(X[i:i+1024], dtype=torch.float32, device=self.device)
                preds.append(self.online(xb).argmax(1).cpu().numpy())
        return self.le.inverse_transform(np.concatenate(preds))

    def score(self, X, y):
        return _metrics(y, self.predict(X))

    def save(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save({
            "online_state":  self.online.state_dict(),
            "le_classes":    self.le.classes_,
            "cfg": {
                "input_dim":     self.input_dim,
                "n_classes":     self.n_classes,
                "gamma":         self.gamma,
                "lr":            self.lr,
                "epsilon_start": self.eps,
                "epsilon_end":   self.eps_end,
                "epsilon_decay": self.eps_decay,
                "batch_size":    self.batch_size,
                "replay_size":   self.replay_size,
                "target_update": self.target_update,
                "n_epochs":      self.n_epochs,
            }
        }, path)
        print(f"  Saved -> {path}")

    @classmethod
    def load(cls, path):
        d   = torch.load(path, map_location="cpu")
        obj = cls(**d["cfg"])
        obj.online.load_state_dict(d["online_state"])
        obj.target.load_state_dict(d["online_state"])
        obj.le.classes_ = d["le_classes"]
        return obj


# ============================================================
# Run helpers
# ============================================================

MODEL_CLS = {
    "nb":  NaiveBayes,
    "svm": SVMModel,
    "mlp": MLPModel,
    "cnn": CNNModel,
    "dqn": DQN,
}

NEEDS_DIMS = {"mlp", "cnn", "dqn"}   # constructors require (input_dim, n_classes)


def run_model(model_name, dataset_name, load_existing=False):
    n_classes, expected_dim = DATASET_CFG[dataset_name]
    hgso_dir    = os.path.join(DATA_DIR, f"{dataset_name}_hgso")
    out_dir     = os.path.join(DATA_DIR, f"{dataset_name}_{model_name}")
    model_path  = os.path.join(out_dir, f"{model_name}_model.pt"
                               if model_name in NEEDS_DIMS else f"{model_name}_model.pkl")
    result_path = os.path.join(out_dir, f"{model_name}_result.pkl")
    os.makedirs(out_dir, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"  {model_name.upper()} -- {dataset_name.upper()}")
    print(f"{'='*60}")

    if not os.path.exists(os.path.join(hgso_dir, "train_X.npy")):
        print(f"  ERROR: HGSO output not found. Run hgso.py --dataset {dataset_name} first.")
        return

    train_X = np.load(os.path.join(hgso_dir, "train_X.npy"))
    test_X  = np.load(os.path.join(hgso_dir, "test_X.npy"))
    train_y = np.load(os.path.join(hgso_dir, "train_y.npy"), allow_pickle=True)
    test_y  = np.load(os.path.join(hgso_dir, "test_y.npy"),  allow_pickle=True)

    input_dim = train_X.shape[1]
    print(f"  Loaded: train={train_X.shape}, test={test_X.shape}")

    cls = MODEL_CLS[model_name]
    if load_existing and os.path.exists(model_path):
        model = cls.load(model_path)
    else:
        if model_name in NEEDS_DIMS:
            model = cls(input_dim=input_dim, n_classes=n_classes)
        else:
            model = cls()
        model.fit(train_X, train_y)
        model.save(model_path)

    print(f"  Evaluating on test set...")
    results = model.score(test_X, test_y)

    print(f"\n  Results on {dataset_name.upper()} test set:")
    print(f"    Accuracy  : {results['accuracy']:.4f}")
    print(f"    Precision : {results['precision']:.4f}")
    print(f"    Recall    : {results['recall']:.4f}")
    print(f"    F1-Score  : {results['f1']:.4f}")

    with open(result_path, "wb") as f:
        pickle.dump(results, f)
    print(f"  Saved results -> {result_path}")
    return results


def main():
    parser = argparse.ArgumentParser(
        description="Classical and DL baselines for Dong et al. 2024")
    parser.add_argument("--model",   choices=MODELS + ["all"], default="mlp")
    parser.add_argument("--dataset", choices=["nslkdd", "unsw", "awid", "all"],
                        default="nslkdd")
    parser.add_argument("--load",    action="store_true")
    args = parser.parse_args()

    models   = MODELS if args.model   == "all" else [args.model]
    datasets = list(DATASET_CFG.keys()) if args.dataset == "all" else [args.dataset]

    for ds in datasets:
        for m in models:
            run_model(m, ds, load_existing=args.load)


if __name__ == "__main__":
    main()
