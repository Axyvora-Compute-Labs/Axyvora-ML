"""Quantum machine learning on the built-in simulator, next to classical baselines.

1. a hybrid classifier (quantum layer + linear layer) on two interleaved moons, against an MLP with at least as
   many parameters;
2. the same data with a quantum kernel and with an RBF kernel, in the same classifier;
3. VQE: the ground-state energy of molecular hydrogen;
4. QAOA: a maximum cut, checked by brute force;
5. noise: what a device with 1 % two-qubit errors does to an expectation value, and zero-noise extrapolation.
Run: python examples/34_quantum_ml.py

Expected output (Apple M2):
    moons: hybrid 0.986 (30 parameters), MLP 0.980 (32 parameters)
    moons: quantum kernel 0.594, RBF kernel 0.984      [this feature map does not suit this data]
    H2: VQE -1.857275, exact -1.857275 hartree
    max cut: QAOA 8 (010101), best 8; average sample 7.80
    noise: ideal 0.7363, noisy 0.6129, extrapolated 0.7316
"""

import numpy as np

import axyvora as ax
import axyvora.nn as nn
from axyvora.quantum import (
    Circuit,
    NoiseModel,
    Param,
    QuantumKernelClassifier,
    VariationalLayer,
    Z,
    library,
    qaoa,
    strongly_entangling,
    vqe,
    zero_noise_extrapolation,
)

rng = np.random.default_rng(0)


def moons(n):
    t, label = rng.uniform(0, np.pi, n), rng.integers(0, 2, n)
    x = np.where(label[:, None] == 0, np.c_[np.cos(t), np.sin(t)], np.c_[1 - np.cos(t), 0.5 - np.sin(t)])
    return ((x + rng.normal(0, 0.15, (n, 2)) - [0.5, 0.25]) * 1.2).astype(np.float32), label


x, y = moons(200)
x_test, y_test = moons(1000)


def fit(model, steps=150):
    opt = ax.optim.Adam(model.parameters(), lr=0.05)
    for _ in range(steps):
        loss = nn.functional.cross_entropy(model(ax.tensor(x)), ax.tensor(y))
        opt.zero_grad()
        loss.backward()
        opt.step()
    accuracy = (model(ax.tensor(x_test)).numpy().argmax(1) == y_test).mean()
    return accuracy, sum(p.numpy().size for p in model.parameters())


# 1. hybrid model against an MLP
ax.manual_seed(0)
hybrid, n_hybrid = fit(nn.Sequential(VariationalLayer(2, layers=4, reupload=True), nn.Linear(2, 2)))
mlp, n_mlp = fit(nn.Sequential(nn.Linear(2, 6), nn.Tanh(), nn.Linear(6, 2)))
print(f"moons: hybrid {hybrid:.3f} ({n_hybrid} parameters), MLP {mlp:.3f} ({n_mlp} parameters)")

# 2. kernels
quantum = QuantumKernelClassifier().fit(x, y).score(x_test, y_test)
rbf = QuantumKernelClassifier(kernel=lambda a, b: np.exp(-2 * ((a[:, None] - b[None]) ** 2).sum(-1)))
print(f"moons: quantum kernel {quantum:.3f}, RBF kernel {rbf.fit(x, y).score(x_test, y_test):.3f}")

# 3. chemistry
h = library.hydrogen()
result = vqe(h, strongly_entangling(Circuit(2), Param("w", (2, 2, 3))), seed=0)
exact = h.ground_state()[0]
print(f"H2: VQE {result.energy:.6f}, exact {exact:.6f} hartree")

# 4. optimisation
edges = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0), (0, 3), (1, 4)]
best = max(sum((k >> a & 1) != (k >> b & 1) for a, b in edges) for k in range(64))
cut = qaoa(edges, layers=3, seed=0)
print(f"max cut: QAOA {cut.cut:.0f} ({cut.partition}), best {best}; average sample {cut.expected_cut:.2f}")

# 5. noise
w = Param("w", (3, 3, 3))
qc = strongly_entangling(Circuit(3), w)
values = rng.normal(size=(3, 3, 3))
device = NoiseModel(one_qubit=0.001, two_qubit=0.01)
ideal = qc.expval(Z(0))(w=values).item()
noisy = device.apply(qc).expval(Z(0))(w=values).item()
better = zero_noise_extrapolation(qc, Z(0), device)(w=values).item()
print(f"noise: ideal {ideal:.4f}, noisy {noisy:.4f}, extrapolated {better:.4f}")

assert hybrid > 0.9 and result.energy < exact + 1e-4 and cut.cut == best
assert abs(better - ideal) < abs(noisy - ideal)
