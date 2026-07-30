"""
Smoke test for baselines.py (NB, SVM, MLP, CNN, DQN).
All tests use random 5-class data on 91-feature input (NSL-KDD shape).
Run:  venv/Scripts/python smoke_test_baselines.py
"""
import sys
import numpy as np
import torch
sys.path.insert(0, '.')
from baselines import NaiveBayes, SVMModel, MLPModel, CNNModel, DQN

INPUT_DIM = 91
N_CLASSES = 5
CLASSES   = ['Normal', 'DoS', 'Probe', 'R2L', 'U2R']

np.random.seed(42)
torch.manual_seed(42)

N_TRAIN = 400
N_TEST  = 100
X_train = np.random.randn(N_TRAIN, INPUT_DIM).astype('float32')
X_test  = np.random.randn(N_TEST,  INPUT_DIM).astype('float32')
y_train = (CLASSES * (N_TRAIN // N_CLASSES + 1))[:N_TRAIN]
y_test  = (CLASSES * (N_TEST  // N_CLASSES + 1))[:N_TEST]


def check(name, model):
    model.fit(X_train, y_train)
    r = model.score(X_test, y_test)
    acc = r['accuracy']
    assert 0.0 <= acc <= 1.0, f"{name}: acc={acc} out of [0,1]"
    print(f"  [{name}] accuracy={acc:.4f}  PASSED")


print("\n=== NaiveBayes ===")
check("NB", NaiveBayes())

print("\n=== SVM ===")
check("SVM", SVMModel())

print("\n=== MLP ===")
check("MLP", MLPModel(INPUT_DIM, N_CLASSES, n_epochs=3, batch_size=64))

print("\n=== CNN ===")
check("CNN", CNNModel(INPUT_DIM, N_CLASSES, n_epochs=3, batch_size=64))

print("\n=== DQN forward pass ===")
net = DQN(INPUT_DIM, N_CLASSES)
xt = torch.randn(8, INPUT_DIM)
qv = net.online(xt)
assert qv.shape == (8, N_CLASSES), f"Q shape wrong: {qv.shape}"
assert torch.isfinite(qv).all(), "Q-values contain NaN/Inf"
print(f"  Q shape: {qv.shape}, all finite: True  PASSED")

print("\n=== DQN training (2 epochs) ===")
net.n_epochs = 2
check("DQN", net)

print("\n=== All baseline smoke tests PASSED ===")
