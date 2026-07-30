import numpy as np, sys, torch
sys.path.insert(0, '.')
from a3cad import A3CAD, DMNN

model = DMNN(91, 5)
x = torch.randn(16, 91)
policy, value = model(x)
print(f'policy: {policy.shape}, sum: {policy.sum(1).mean().item():.4f}')
assert policy.shape == (16, 5), "policy shape wrong"
assert value.shape == (16, 1), "value shape wrong"
assert abs(policy.sum(1).mean().item() - 1.0) < 1e-4, "policy does not sum to 1"

X = np.random.randn(300, 91).astype('float32')
y = ['Normal', 'DoS', 'Probe', 'R2L', 'U2R'] * 60
m = A3CAD(91, 5, n_epochs=2, n_workers=4, t_max=5)
m.fit(X, y)
r = m.score(X[:60], y[:60])
print(f'Accuracy: {r["accuracy"]:.4f}')
print('PASSED')
