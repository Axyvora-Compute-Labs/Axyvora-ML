# Quantum machine learning

`axyvora.quantum` builds parameterised quantum circuits, simulates them exactly on the CPU, and
differentiates them. A circuit is one operation of the framework: it trains inside ordinary models, and it
goes through `jit`, `vmap`, `.axm` files, ONNX and the model server.

**What it is not.** This is a simulator. Memory doubles with every qubit, and there is no quantum speed-up.
It has not been run on quantum hardware; [OpenQASM](#openqasm) is the way there. For most datasets a
classical model of the same size is as good or better: use this to research, teach and prototype quantum
models, and compare with a classical baseline, as the [example](#measured) does.

## Circuits

```python
import numpy as np
import axyvora as ax
from axyvora.quantum import Circuit, Param, X, Z

x, w = Param("x", 2), Param("w", (3, 2))
qc = Circuit(2).ry(x, [0, 1])
for row in w:
    qc.rx(row, [0, 1]).cx(0, 1)
print(qc.draw())

f = qc.expval([Z(0), X(0) @ X(1)])                       # exact expectation values
rng = np.random.default_rng(0)
weights = ax.tensor(rng.normal(size=(3, 2)), requires_grad=True)
y = f(x=rng.normal(size=(5, 2)), w=weights)              # (5, 2): a batch of circuits
y.sum().backward()
```

* Every qubit starts in `|0>`. **Qubit 0 is the leftmost bit** of a bit string and the most significant bit
  of a state index (Qiskit prints them the other way round).
* Angles are numbers, entries of a `Param`, or sums and products of them: `2 * w[0] + 0.3`, `x[0] * x[1]`.
* Parameters broadcast over leading batch dimensions.
* Gates: `x y z h s sdg t tdg sx`, `rx ry rz p u`, `cx cy cz ch swap iswap ccx ccz cswap`,
  `crx cry crz cp rxx ryy rzz`, `mcp(angle, wires)` and `mcx(controls, target)` with any number of controls,
  `pauli_rot(angle, "XZY", wires)` and `unitary(matrix, wires)`.
* `expval`, `probs`: differentiable functions. `state`, `sample`, `counts`: NumPy results.
* `compose`, `inverse`, `copy`, `depth`, `count_ops`, `draw`.

Gradients of all angles come from one reverse sweep (the adjoint method), so they cost a small multiple of
the forward pass however many parameters there are. Second and higher derivatives use exact
parameter-shift rules, with two or four circuits per angle, and are slower.

`expval(..., shots=1000)` returns estimates from that many measurements instead, with first-order
gradients from the shift rule, as hardware would give. Observables that can be measured together share shots.

## Hybrid models

```python
import axyvora as ax
from axyvora.quantum import VariationalLayer

model = ax.nn.Sequential(ax.nn.Linear(8, 4), ax.nn.Tanh(), VariationalLayer(4, layers=2), ax.nn.Linear(4, 3))
x = ax.randn(16, 8)
model(x).sum().backward()
ax.export(model, x, path="hybrid.axm", dynamic_batch=True)     # then: axyvora serve hybrid.axm
```

`VariationalLayer(n)` takes `n` features and returns one `<Z>` per qubit. `QuantumLayer(function, input="x")`
wraps any circuit function: its other parameters become trainable weights. `ax.onnx.export` writes noiseless
circuits up to 12 qubits as standard ONNX operators.

## Algorithms

```python
from axyvora.quantum import Circuit, Param, QuantumKernelClassifier, library, qaoa, strongly_entangling, vqe

h = library.hydrogen()                                        # H2 at 0.735 angstrom, 2 qubits
result = vqe(h, strongly_entangling(Circuit(2), Param("w", (2, 2, 3))), seed=0)
print(result.energy, h.ground_state()[0])                     # -1.857275 -1.857275 (hartree)

best = qaoa([(0, 1), (1, 2), (2, 3), (3, 0), (0, 2)], seed=0)
print(best.cut, best.partition)                               # 4.0 and the side of each node
```

`vqe(..., optimizer="qng")` uses the quantum natural gradient. `QuantumKernelClassifier` is kernel ridge
classification on `|<phi(a)|phi(b)>|^2`, with the `zz_feature_map` or any circuit of yours; pass
`kernel=` a classical kernel to compare them under the same classifier. `library` also has `qft`, `grover`,
`real_amplitudes`, and the `ising`, `heisenberg` and `maxcut` Hamiltonians.

## Time evolution and state analysis

```python
import numpy as np
from axyvora.quantum import (Circuit, Param, Z, classical_shadow, entanglement_entropy, gradient_variance, library,
                             strongly_entangling)

h = library.ising(4)
qc = library.trotter(Circuit(4), h, time=0.8, steps=20)       # exp(-i h t); time may be a Param
print(entanglement_entropy(qc.state(), [0, 1]))               # in bits, between the two halves

shadow = classical_shadow(qc, snapshots=5000, seed=0)         # random measurements, once
print(shadow.expvals([Z(0), Z(0) @ Z(1), Z(2) @ Z(3)]))       # then any observable of few qubits

deep = strongly_entangling(Circuit(6), Param("w", (12, 6, 3)))
print(gradient_variance(deep.expval(Z(0)), samples=100, seed=0)["w"].mean())
```

* `trotter` splits the evolution into one rotation per term. The error falls with `1 / steps**2` (`order=2`).
* `reduced_density_matrix`, `entanglement_entropy`, `purity` and `fidelity` take what `Circuit.state` returns, with or
  without noise.
* `classical_shadow` estimates many observables from the same runs. On hardware that saves runs; here `expval` is exact.
* `gradient_variance` finds barren plateaus before you train: where the variance falls exponentially with the number of
  qubits, a random start will not learn.

## Noise

```python
from axyvora.quantum import Circuit, NoiseModel, Z, zero_noise_extrapolation

qc = Circuit(2).h(0).cx(0, 1).rx(0.4, 1).cx(0, 1)
device = NoiseModel(one_qubit=0.001, two_qubit=0.01, readout=0.02)
noisy = device.apply(qc).expval(Z(1))().item()                # exact under that noise
better = zero_noise_extrapolation(qc, Z(1), NoiseModel(two_qubit=0.01))().item()
```

Circuits with channels are simulated with density matrices, which need the memory of twice as many qubits.
Extrapolation reduces gate errors, not readout errors.

## OpenQASM

```python
from axyvora.quantum import Circuit, qasm

text = Circuit(2).h(0).cx(0, 1).to_qasm()                     # version=3 keeps parameters as inputs
bell = qasm.loads(text)
print(bell.counts(1000, seed=0))
```

`loads` reads OpenQASM 2.0 with the `qelib1.inc` gates. Custom `gate` definitions, `if`, `reset` and
mid-circuit measurement raise an error. From the shell:

```text
axyvora quantum draw circuit.qasm
axyvora quantum run circuit.qasm --shots 1000 --error 0.01
```

## Limits

| | |
|---|---|
| Qubits | 30 at most; in practice the memory for `2**n` amplitudes per circuit of a batch (checked before running) |
| Noise | density matrices: about half as many qubits |
| Hardware | none tested; export OpenQASM |
| GPU | circuits are simulated on the CPU |
| Mid-circuit measurement, classical control | not supported |
| ONNX | noiseless circuits up to 12 qubits |

## Measured

Value and gradient of every weight of a two-layer strongly entangling circuit with `<Z>` on every qubit, in
float64, against PennyLane 0.45.1 on the same Apple M2 (8 GB, Low Power Mode, other work running; the
libraries alternate, so the ratios are meaningful and the absolute times are not). Both give the same gradients
to 1e-8. `python benchmarks/features.py --only quantum` repeats it.

| Qubits | Batch | Axyvora | PennyLane `lightning.qubit` (C++, adjoint) | PennyLane `default.qubit` (backprop) |
|---:|---:|---:|---:|---:|
| 4 | 1 | 0.36 ms | 3.4 ms | 13 ms |
| 4 | 32 | 0.51 ms | 51 ms | 14 ms |
| 8 | 1 | 0.78 ms | 5.6 ms | 26 ms |
| 8 | 32 | 2.9 ms | 92 ms | 52 ms |
| 12 | 1 | 1.5 ms | 10.3 ms | |
| 12 | 8 | 3.2 ms | 57 ms | |
| 16 | 1 | 5.5 ms | 66 ms | |
| 20 | 1 | 227 ms | 1,178 ms | |

Axyvora runs whole groups of gates as one matrix product, and a batch in one pass. These are small calls, where a
part of PennyLane's time is Python around its simulator, and one circuit on one machine: measure your own. Memory
doubles with every qubit, for both.

[`examples/34_quantum_ml.py`](https://github.com/Axyvora-Compute-Labs/Axyvora-ML/blob/main/examples/34_quantum_ml.py)
on the two-moons data set, one seed: a hybrid model with 30 parameters reaches 0.986 test accuracy and an MLP with
32 parameters 0.980, a difference too small to mean anything. The quantum kernel with the standard feature map
reaches 0.594 where an RBF kernel reaches 0.984: a quantum kernel has to suit the data like any other.
