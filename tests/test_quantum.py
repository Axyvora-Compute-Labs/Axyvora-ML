"""``axyvora.quantum``: the simulator against brute-force matrices, derivatives, transforms, export, algorithms."""

import json
import math
import os
import subprocess
import sys
import tracemalloc

import numpy as np
import pytest

import axyvora as ax
from axyvora import cli
from axyvora.autograd import gradcheck, gradgradcheck
from axyvora.quantum import (
    Circuit,
    CircuitError,
    NoiseModel,
    Param,
    QuantumKernelClassifier,
    QuantumLayer,
    VariationalLayer,
    X,
    Y,
    Z,
    fold,
    kernel_matrix,
    library,
    metric_tensor,
    minimize,
    pauli,
    qaoa,
    qasm,
    strongly_entangling,
    vqe,
    zero_noise_extrapolation,
)
from axyvora.quantum import _program as P
from axyvora.quantum import _simulator as sim
from axyvora.quantum import observables as obs

FACTORS = {"X": P._X, "Y": P._Y, "Z": P._Z, "1": np.diag([0, 1.0]), "0": np.diag([1.0, 0])}


# -- an independent simulator: full matrices, one basis state at a time --------------------------------- #
def embed(u, wires, n):
    k, size = len(wires), 2 ** n
    out = np.zeros((size, size), complex)
    for c in range(size):
        bits = [c >> (n - 1 - q) & 1 for q in range(n)]
        j = int("".join(str(bits[w]) for w in wires), 2)
        for i in range(2 ** k):
            b = list(bits)
            for t, w in enumerate(wires):
                b[w] = i >> (k - 1 - t) & 1
            out[int("".join(map(str, b)), 2), c] += u[i, j]
    return out


def exp_hermitian(coef, g):
    values, vectors = np.linalg.eigh(g)
    return vectors @ np.diag(np.exp(-1j * coef * values)) @ vectors.conj().T


def reference(text, angles, amplitudes=None):
    program = P.parse(text)
    n = program.n_qubits
    v = np.zeros(2 ** n, complex)
    v[0] = 1
    if amplitudes is not None:
        v = amplitudes.astype(complex)
    rho = np.outer(v, v.conj())
    for ins in program.instructions:
        if ins.name in P.CHANNELS:
            kraus = [embed(k, ins.wires, n) for k in P.channel_kraus(ins.name, ins.data)]
            rho = sum(k @ rho @ k.conj().T for k in kraus)
            continue
        if ins.name in P.ROTATIONS or ins.name == "pauli":
            spec, g = P.rotation_spec(ins), np.eye(1)
            for f in spec.factors:
                g = np.kron(g, FACTORS[f])
            u = exp_hermitian(spec.coef * (angles[ins.slot] if ins.slot is not None else ins.value), g)
        else:
            u = P.fixed_matrix(ins)
        u = embed(u, ins.wires, n)
        rho = u @ rho @ u.conj().T
    return rho


def random_program(rng, n, length, noisy):
    out, slots = [f"qubits {n}"], 0
    for _ in range(length):
        r = rng.random()
        if noisy and r < 0.2:
            name = rng.choice(list(P.CHANNELS))
            k = P.CHANNELS[name][0]
            out.append(f"{name}({','.join(repr(float(v)) for v in rng.random(k) / k)}) {rng.integers(n)}")
            continue
        if r < 0.55:
            name = rng.choice([g for g, v in P.FIXED.items() if v.wires <= n])
            out.append(f"{name} {' '.join(map(str, rng.permutation(n)[:P.FIXED[name].wires]))}")
            continue
        if r < 0.85:
            name = rng.choice([g for g, v in P.ROTATIONS.items() if len(v.factors) <= n])
            k, word = len(P.ROTATIONS[name].factors), ""
        else:
            k, name = rng.integers(1, n + 1), "pauli"
            word = "[" + "".join(rng.choice(list("XYZ10"), k)) + "]"
        if rng.random() < 0.8:
            angle, slots = f"a{slots}", slots + 1
        else:
            angle = repr(float(rng.normal()))
        out.append(f"{name}{word}({angle}) {' '.join(map(str, rng.permutation(n)[:k]))}")
    return "; ".join(out), slots


def random_observable(rng, n):
    terms = []
    for _ in range(rng.integers(1, 5)):
        word = [f"{p}{q}" for q, p in enumerate(rng.choice(list("IXYZ"), n)) if p != "I"]
        terms.append(" ".join([repr(float(rng.normal()))] + word))
    return " + ".join(terms)


@pytest.fixture(params=["layers", "blocks", "blocks, nothing stored"])
def engine(request, monkeypatch):
    if request.param == "layers":
        return sim.LayerEngine
    monkeypatch.setattr(sim, "block_qubits", lambda n, density: 2)  # many blocks, and gates wider than a block
    if request.param != "blocks":
        monkeypatch.setattr(sim, "KEEP", 0)
    return sim.BlockEngine


@pytest.mark.parametrize("dtype", ["complex128", "complex64"])
def test_random_circuits_match_brute_force(engine, dtype, monkeypatch):
    rng = np.random.default_rng(0)
    for trial in range(45):
        noisy = trial % 3 == 0
        n = int(rng.integers(1, 4 if noisy else 5))
        text, slots = random_program(rng, n, int(rng.integers(0, 12)), noisy)
        batch = int(rng.integers(1, 3))
        angles = rng.normal(size=(batch, slots)) * 2
        amps = rng.normal(size=(batch, 2 ** n)) if trial % 4 == 1 else None
        wires = rng.permutation(n)[:rng.integers(1, n + 1)]
        observables = [random_observable(rng, n) for _ in range(rng.integers(1, 4))]
        measure = "probs " + " ".join(map(str, wires)) if trial % 5 == 0 else "expval " + "; ".join(observables)
        want = []
        for b in range(batch):
            rho = reference(text, angles[b], None if amps is None else amps[b])
            if measure.startswith("probs"):
                p, row = np.diag(rho).real, np.zeros(2 ** len(wires))
                for k in range(2 ** n):
                    row[int("".join(str(k >> (n - 1 - q) & 1) for q in wires), 2)] += p[k]
            else:
                row = [np.trace(obs._parse_observable(o).matrix(n) @ rho).real for o in observables]
            want.append(row)
        want = np.array(want)
        built = engine(P.parse(text), np.dtype(dtype))
        monkeypatch.setattr(sim, "engine", lambda *_, built=built: built)
        real = built.rdtype
        a = None if amps is None else amps.astype(real)
        got, keep = sim.run(text, measure, angles.astype(real), a, keep=True)
        tol = 1e-10 if dtype == "complex128" else 2e-4
        np.testing.assert_allclose(got, want, atol=tol * max(1, np.abs(want).max()), err_msg=text)
        if dtype == "complex64":
            continue
        g = rng.normal(size=want.shape)
        grad = sim.run_vjp(text, measure, angles, g, a, keep)
        z = angles if a is None else np.concatenate([angles, a], 1)
        numeric = np.zeros_like(z)
        for j in range(z.shape[1]):
            for sign in (1, -1):
                moved = z.copy()
                moved[:, j] += sign * 1e-5
                r, _ = sim.run(text, measure, moved[:, :slots], None if a is None else moved[:, slots:])
                numeric[:, j] += sign * (r * g).sum(1) / 2e-5
        np.testing.assert_allclose(grad, numeric, atol=1e-6 * max(1, np.abs(numeric).max(initial=0)), err_msg=text)


@pytest.mark.parametrize("keep", [1 << 27, 1 << 18, 0])
def test_engines_agree_on_larger_circuits(keep, monkeypatch):
    """Weights shared by a batch, inputs of its own, several pieces, and every amount of memory for the tape."""
    rng = np.random.default_rng(1)
    monkeypatch.setattr(sim, "KEEP", keep)
    monkeypatch.setattr(sim, "CHUNK", 1 << 9)
    for noisy, n in ((False, 8), (False, 7), (True, 4)):
        text, slots = random_program(rng, n, 60, noisy)
        angles = np.repeat(rng.normal(size=(1, slots)), 5, axis=0)
        angles[:, ::7] = rng.normal(size=angles[:, ::7].shape)
        amplitudes = rng.normal(size=(5, 2 ** n)) if n == 7 else None
        measure, g = f"expval {random_observable(rng, n)}; 1.0 Z0", rng.normal(size=(5, 2))
        results = []
        for kind in (sim.LayerEngine, sim.BlockEngine):
            built = kind(P.parse(text), np.dtype("complex128"))
            monkeypatch.setattr(sim, "engine", lambda *_, built=built: built)
            value, kept = sim.run(text, measure, angles, amplitudes, keep=True)
            results.append((value, sim.run_vjp(text, measure, angles, g, amplitudes, kept)))
            np.testing.assert_allclose(sim.run_vjp(text, measure, angles, g, amplitudes), results[-1][1], atol=1e-13)
        np.testing.assert_allclose(results[1][0], results[0][0], atol=1e-11)
        np.testing.assert_allclose(results[1][1], results[0][1], atol=1e-11)


def test_large_batches_do_not_keep_every_state():
    f = library.strongly_entangling(Circuit(6), Param("w", (8, 6, 3))).expval(Z(0))
    w = ax.tensor(np.random.default_rng(0).normal(size=(4000, 8, 6, 3)).astype("f"), requires_grad=True)
    f(w)  # compiled outside the measurement
    tracemalloc.start()
    f(w).sum().backward()
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert w.grad.shape == w.shape and peak < 2 * sim.KEEP, f"{peak / 2 ** 20:.0f} MiB"


# -- the circuit builder ---------------------------------------------------------------------------------- #
def small():
    x, w = Param("x", 2), Param("w", (3, 2))
    qc = Circuit(2).ry(x, [0, 1])
    for row in w:
        qc.rx(row, [0, 1]).cx(0, 1)
    return qc


def expressions():
    a, b = Param("a", 2), Param("b", ())
    qc = Circuit(2).ry(2 * a[0] + 0.3, 0).rx(a[0] * a[1] * b, 1).crx(b, 0, 1).rz(math.pi - a[1], 0)
    return qc.rxx(a[1] * 0.5, 0, 1).ry(b * b, 0)


def test_bell_state_and_known_values():
    bell = Circuit(2).h(0).cx(0, 1)
    np.testing.assert_allclose(bell.state(), np.array([1, 0, 0, 1]) / math.sqrt(2), atol=1e-15)
    np.testing.assert_allclose(bell.expval([Z(0) @ Z(1), X(0) @ X(1), Y(0) @ Y(1), Z(0)])().numpy(),
                               [1, 1, -1, 0], atol=1e-6)
    assert set(bell.counts(500, seed=0)) == {"00", "11"}
    # qubit 0 is the leftmost bit
    np.testing.assert_allclose(Circuit(2).x(0).probs()().numpy(), [0, 0, 1, 0], atol=1e-7)


def test_angle_expressions():
    f = expressions().expval(Z(0))
    got = f.angles(a=np.array([0.2, 0.5]), b=0.7).numpy().ravel()
    np.testing.assert_allclose(got, [0.7, 0.07, 0.7, math.pi - 0.5, 0.25, 0.49], atol=1e-6)


def test_param_shapes_and_slices():
    w = Param("w", (2, 2, 3))
    qc = strongly_entangling(Circuit(2), w[1:2]).ry(w[0, 1, 2], 0)
    f = qc.expval(Z(0))
    v = np.random.default_rng(0).normal(size=(2, 2, 3))
    angles = f.angles(w=v).numpy().ravel()
    np.testing.assert_allclose(angles, list(v[1].reshape(-1)) + [v[0, 1, 2]], atol=1e-6)


def test_first_and_second_derivatives():
    f = expressions().expval([Z(0) + 0.5 * X(1), Y(0) @ Z(1)])
    rng = np.random.default_rng(1)
    a = ax.tensor(rng.normal(size=(3, 2)), dtype=ax.float64, requires_grad=True)
    b = ax.tensor(0.7, dtype=ax.float64, requires_grad=True)
    assert gradcheck(lambda a, b: f(a=a, b=b), (a, b))
    assert gradgradcheck(lambda a, b: f(a=a, b=b), (a, b))


def test_probability_derivatives():
    f = small().probs([1])
    rng = np.random.default_rng(1)
    x = ax.tensor(rng.normal(size=(2, 2)), dtype=ax.float64, requires_grad=True)
    w = ax.tensor(rng.normal(size=(3, 2)), dtype=ax.float64, requires_grad=True)
    assert gradcheck(lambda x, w: f(x=x, w=w), (x, w))
    np.testing.assert_allclose(f(x=x, w=w).numpy().sum(-1), 1, atol=1e-12)


def test_jit_and_vmap_match_eager():
    f = small().expval([Z(0), Z(1)])
    rng = np.random.default_rng(2)
    x = ax.tensor(rng.normal(size=(6, 2)).astype("f"))
    w = ax.tensor(rng.normal(size=(4, 3, 2)).astype("f"))
    want = f(x=x, w=w[0]).numpy()
    np.testing.assert_allclose(ax.jit(lambda a, b: f(x=a, w=b))(x, w[0]).numpy(), want, atol=1e-6)
    np.testing.assert_allclose(ax.vmap(lambda a: f(x=a, w=w[0]))(x).numpy(), want, atol=1e-6)
    np.testing.assert_allclose(ax.vmap(lambda b: f(x=x, w=b))(w).numpy()[0], want, atol=1e-6)


def test_inverse_fold_and_copy():
    qc = small().sx(0).iswap(0, 1).t(1)
    v = {"x": [0.3, 0.4], "w": np.random.default_rng(0).normal(size=(3, 2))}
    np.testing.assert_allclose(qc.copy().compose(qc.inverse()).probs()(**v).numpy(), [1, 0, 0, 0], atol=1e-6)
    np.testing.assert_allclose(fold(qc, 3).probs()(**v).numpy(), qc.probs()(**v).numpy(), atol=1e-6)
    with pytest.raises(CircuitError, match="odd"):
        fold(qc, 2)


def test_draw():
    text = Circuit(3).h(0).cx(0, 2).rx(Param("a", 1)[0], 1).draw()
    lines = text.splitlines()
    assert lines[0].startswith("q0: ─H─●") and "RX(a[0])" in lines[2] and "X" in lines[4]
    assert len(lines) == 5


@pytest.mark.parametrize("build, message", [
    (lambda: Circuit(0), "qubit"),
    (lambda: Circuit(31), "30"),
    (lambda: Circuit(2).x(2), "does not exist"),
    (lambda: Circuit(2).cx(1, 1), "(?i)differ|distinct|twice|same"),
    (lambda: Circuit(1).unitary([[1, 1], [0, 1]], 0), "unitary"),
    (lambda: Circuit(1).channel("depolarize", 1.5, 0), "."),
    (lambda: Circuit(2).rx(Param("a", 1)[0], 0).to_qasm(), "values"),
    (lambda: small().expval(Z(5)), "qubit 5"),
    (lambda: Param("shots", 2), "none of"),
    (lambda: Param("lambda"), "keyword"),
    (lambda: small().expval(Z(0))(x=np.zeros(3), w=np.zeros((3, 2))), "shape"),
])
def test_errors_name_the_problem(build, message):
    with pytest.raises(CircuitError, match=message):
        build()


def test_missing_and_unknown_arguments_raise_type_errors():
    f = small().expval(Z(0))
    with pytest.raises(TypeError, match="missing circuit parameters: .'w'"):
        f(x=[1.0, 2.0])
    with pytest.raises(TypeError, match="'v'"):
        f(x=[1.0, 2.0], v=1.0)


def test_observables():
    h = 0.5 * Z(0) @ Z(1) - 2 * X(0) + 1
    want = 0.5 * np.kron(P._Z, P._Z) - 2 * np.kron(P._X, np.eye(2)) + np.eye(4)
    np.testing.assert_allclose(h.matrix(2), want)
    np.testing.assert_allclose(pauli("XY").matrix(2), np.kron(P._X, P._Y))
    assert h.ground_state()[0] == pytest.approx(np.linalg.eigvalsh(want)[0])


# -- shots and noise -------------------------------------------------------------------------------------- #
def test_shots_estimate_values_and_gradients():
    rng = np.random.default_rng(0)
    x, w = rng.normal(size=(4, 2)), rng.normal(size=(3, 2))
    out = []
    for shots in (None, 20000):
        t = ax.tensor(w, requires_grad=True)
        y = small().expval([Z(0), X(0) @ X(1)], shots=shots, seed=1)(x=x, w=t)
        y.sum().backward()
        out.append((y.numpy(), t.grad.numpy()))
    assert 0 < np.abs(out[0][0] - out[1][0]).max() < 5 / math.sqrt(20000)
    assert 0 < np.abs(out[0][1] - out[1][1]).max() < 0.12


def test_shots_of_terms_that_share_a_measurement():
    """Words measured in one setting were filed under another one, which gave wrong estimates without an error."""
    from axyvora.quantum._shots import measurement_groups

    qc = Circuit(2).ry(0.9, 0).ry(0.4, 1).cx(0, 1).rx(0.3, 1)
    observables = [X(0) @ X(1), Z(0) @ Z(1), X(0), Z(1), X(1) + 0.5 * Z(0) - 0.25, Y(1)]
    for bases, words in measurement_groups(observables):
        assert all(bases[q] == p for word in words for q, p in word)
    exact = qc.expval(observables)().numpy()
    np.testing.assert_allclose(qc.expval(observables, shots=100_000, seed=0)().numpy(), exact, atol=0.015)


def test_noise_model_and_extrapolation():
    v = {"x": [0.3, 0.4], "w": np.random.default_rng(0).normal(size=(3, 2))}
    ideal = small().expval(Z(0))(**v).item()
    readout = NoiseModel(readout=0.1).apply(small()).expval(Z(0))(**v).item()
    assert readout == pytest.approx(0.8 * ideal, abs=1e-6)
    model = NoiseModel(one_qubit=0.002, two_qubit=0.01)
    noisy = model.apply(small()).expval(Z(0))(**v).item()
    mitigated = zero_noise_extrapolation(small(), Z(0), model)(**v).item()
    assert abs(mitigated - ideal) < 0.1 * abs(noisy - ideal)
    rho = model.apply(small()).state(**v)
    assert rho.shape == (4, 4) and np.trace(rho).real == pytest.approx(1)
    with pytest.raises(CircuitError, match="readout"):
        NoiseModel(readout=0.6)


# -- library ---------------------------------------------------------------------------------------------- #
def test_qft_is_the_fourier_matrix():
    n, size = 3, 8
    k = np.arange(size)
    f = np.exp(2j * np.pi * np.outer(k, k) / size) / math.sqrt(size)
    for j in range(size):
        qc = Circuit(n)
        for q in range(n):
            if j >> (n - 1 - q) & 1:
                qc.x(q)
        np.testing.assert_allclose(qc.compose(library.qft(n)).state(), f[:, j], atol=1e-12)


def test_grover_finds_the_marked_strings():
    counts = library.grover(4, ["0110"]).counts(400, seed=0)
    assert next(iter(counts)) == "0110" and counts["0110"] > 360


def test_controlled_phases_on_many_qubits():
    qc = Circuit(4).h(range(4)).mcp(0.7, [0, 2, 3])
    want = np.full(16, 0.25, complex)
    want[[0b1011, 0b1111]] *= np.exp(0.7j)
    np.testing.assert_allclose(qc.state(), want, atol=1e-14)
    flipped = Circuit(4).x([0, 1, 2]).mcx([0, 1, 2], 3).probs()().numpy()
    np.testing.assert_allclose(flipped, np.eye(16)[0b1111], atol=1e-6)
    # without matrices: these gates on 14 qubits would need 4 GiB each
    qc = library.grover(14, ["01" * 7], iterations=3)
    p = qc.probs()().numpy()[int("01" * 7, 2)]
    assert p == pytest.approx(math.sin(7 * math.asin(2 ** -7)) ** 2, rel=1e-3)
    assert len(qc.probs().program) < 5000
    with pytest.raises(CircuitError, match="at least one"):
        qc.mcp(0.1, [])


@pytest.mark.parametrize("noise", ["", "; amplitude_damp(0.3) 1; depolarize(0.2) 3"])
def test_fixed_rotations_on_many_qubits(engine, noise, monkeypatch):
    text = f"qubits 4; h 0; ry(a0) 1; sx 2; h 3; pauli[1Y0X](0.7) 0 1 2 3{noise}; pauli[ZY11](-1.3) 3 0 2 1; ry(a1) 2"
    built = engine(P.parse(text), np.dtype("complex128"))
    monkeypatch.setattr(sim, "engine", lambda *_: built)
    angles, words = np.array([[0.4, -0.9]]), ["X0 Y1", "Z1 Z2", "Y3", "X2 Y0"]
    measure = "expval " + "; ".join("1.0 " + w for w in words)
    rho = reference(text, angles[0])
    want = [np.trace(obs._parse_observable("1.0 " + w).matrix(4) @ rho).real for w in words]
    np.testing.assert_allclose(sim.run(text, measure, angles)[0][0], want, atol=1e-12)
    g, eps = np.ones((1, 4)), 1e-6
    numeric = [(sim.run(text, measure, angles + e)[0] - sim.run(text, measure, angles - e)[0]).sum() / (2 * eps)
               for e in eps * np.eye(2)]
    np.testing.assert_allclose(sim.run_vjp(text, measure, angles, g)[0], numeric, atol=1e-8)


def test_compiled_circuits_are_cached_within_a_memory_limit():
    cache = P.SizedCache(100)
    made = []
    for key in (1, 2, 1, 3, 1, 2):  # 40 bytes each: two fit
        assert cache.get(key, lambda key=key: made.append(key) or [key], lambda v: 40) == [key]
    assert made == [1, 2, 3, 2] and cache.used == 80
    assert cache.get("large", lambda: "x", lambda v: 1000) == "x" and cache.used == 1000  # kept until the next one
    assert cache.get(5, lambda: 5, lambda v: 40) == 5 and cache.used == 40


def test_hamiltonians():
    assert library.hydrogen().ground_state()[0] == pytest.approx(-1.857275, abs=1e-5)  # full CI, STO-3G
    assert library.heisenberg(2).ground_state()[0] == pytest.approx(-3)  # the singlet
    cut = library.maxcut([(0, 1), (1, 2, 2.0)])
    assert np.diag(cut.matrix(3)).real[0b010] == pytest.approx(3)


# -- OpenQASM --------------------------------------------------------------------------------------------- #
def every_gate():
    a = Param("a", 3)
    qc = Circuit(3).h(0).ry(a[0], 1).crx(a[1], 0, 2).cry(a[2], 1, 0).crz(a[0], 2, 1).rxx(a[0], 0, 2)
    qc.ryy(a[1], 1, 2).rzz(a[2], 0, 1).pauli_rot(a[0] * a[1], "XYZ", [0, 1, 2]).sx(1).iswap(0, 1).cp(a[1], 1, 2)
    qc.u(a[0], a[1], a[2], 1).ccz(0, 1, 2).swap(0, 2).compose(Circuit(3).sx(0).iswap(1, 2).inverse())
    u = np.linalg.qr(np.random.default_rng(0).normal(size=(2, 2, 2)) @ [1, 1j])[0]
    qc.unitary(u, 1).ccx(2, 0, 1).cswap(0, 1, 2).cy(0, 1).ch(1, 2).t(0).p(a[2], 0)
    return qc.mcp(a[0] * a[2], [2, 0, 1]).mcx([1, 2], 0)._add("pauli", (1, 2, 0), a[1], word="0Y1")


def test_qasm_round_trip():
    v = np.random.default_rng(3).normal(size=3)
    again = qasm.loads(every_gate().to_qasm(a=v))
    assert abs(np.vdot(every_gate().state(a=v), again.state())) == pytest.approx(1, abs=1e-12)
    assert "input float[64] a_0;" in every_gate().to_qasm(version=3)


def test_qasm_matches_qiskit():
    pytest.importorskip("qiskit")
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Statevector

    v = np.random.default_rng(3).normal(size=3)
    circuit = QuantumCircuit.from_qasm_str(every_gate().to_qasm(a=v, measure=False)).reverse_bits()
    assert abs(np.vdot(Statevector(circuit).data, every_gate().state(a=v))) == pytest.approx(1, abs=1e-9)


def test_qasm_reads_registers_and_expressions():
    qc = qasm.loads('OPENQASM 2.0; include "qelib1.inc"; // comment\nqreg a[1]; qreg b[2]; creg c[2];\n'
                    "h b; rx(-pi/2 + cos(0)) a[0]; cx a[0], b[1]; barrier b; measure b -> c;")
    want = Circuit(3).h([1, 2]).rx(1 - math.pi / 2, 0).cx(0, 2)
    np.testing.assert_allclose(qc.state(), want.state(), atol=1e-14)


@pytest.mark.parametrize("body", [
    "gate g a { x a; } g q[0];", "nope q[0];", "x q[7];", "rx(__import__('os')) q[0];", "rx(9**9**9**9) q[0];",
    "measure q[0] -> c[0]; x q[0];", "if (c==1) x q[0];", "cx q[0];",
])
def test_qasm_rejects(body):
    with pytest.raises(CircuitError):
        qasm.loads("OPENQASM 2.0; qreg q[2]; creg c[2]; " + body)


# -- layers and deployment -------------------------------------------------------------------------------- #
def hybrid():
    ax.manual_seed(0)
    return ax.nn.Sequential(ax.nn.Linear(5, 3), ax.nn.Tanh(), VariationalLayer(3, reupload=True), ax.nn.Linear(3, 2))


def test_hybrid_model_learns():
    rng = np.random.default_rng(0)
    x = rng.uniform(-1, 1, size=(128, 2)).astype("f")
    y = (x[:, 0] * x[:, 1] > 0).astype(np.int64)  # XOR: no linear model beats chance
    ax.manual_seed(0)
    model = ax.nn.Sequential(VariationalLayer(2, layers=3, reupload=True), ax.nn.Linear(2, 2))
    opt = ax.optim.Adam(model.parameters(), lr=0.05)
    for _ in range(120):
        loss = ax.nn.functional.cross_entropy(model(ax.tensor(x)), ax.tensor(y))
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert (model(ax.tensor(x)).numpy().argmax(1) == y).mean() > 0.9


def test_quantum_layer_weights():
    layer = QuantumLayer(small().expval(Z(0)), weights={"w": np.zeros((3, 2))})
    assert [n for n, _ in layer.named_parameters()] == ["w"]
    assert layer(ax.tensor([[0.0, 0.0]])).numpy().ravel() == pytest.approx([1.0])
    with pytest.raises(CircuitError, match="no parameter"):
        QuantumLayer(small().expval(Z(0)), input="z")


def test_export_runs_in_a_fresh_process(tmp_path):
    model, x = hybrid(), np.random.default_rng(0).normal(size=(4, 5)).astype("f")
    want = model(ax.tensor(x)).numpy()
    path = str(tmp_path / "hybrid.axm")
    ax.export(model, ax.tensor(x), path=path, dynamic_batch=True)
    code = ("import sys, json, numpy as np, axyvora as ax; x = np.array(json.load(sys.stdin), 'f')\n"
            "out = ax.InferenceSession(sys.argv[1]).run(x); out = out[0] if isinstance(out, (list, tuple)) else out\n"
            "print(json.dumps([np.asarray(out).tolist(), 'axyvora.nn' in sys.modules]))")
    batch = np.concatenate([x, x])
    run = subprocess.run([sys.executable, "-c", code, path], input=json.dumps(batch.tolist()), capture_output=True,
                         text=True)
    assert run.returncode == 0, run.stderr
    got, _ = json.loads(run.stdout)
    np.testing.assert_allclose(got, np.concatenate([want, want]), atol=1e-5)


def test_onnx_runtime_parity(tmp_path):
    ort = pytest.importorskip("onnxruntime")
    model, x = hybrid(), np.random.default_rng(0).normal(size=(4, 5)).astype("f")
    path = str(tmp_path / "hybrid.onnx")
    ax.onnx.export(model, ax.tensor(x), path)
    session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    got = session.run(None, {session.get_inputs()[0].name: x})[0]
    np.testing.assert_allclose(got, model(ax.tensor(x)).numpy(), atol=1e-5)


def test_onnx_runtime_matches_on_random_circuits(tmp_path):
    ort = pytest.importorskip("onnxruntime")
    from axyvora.quantum._ops import Measure

    rng, path = np.random.default_rng(0), str(tmp_path / "circuit.onnx")
    for trial in range(16):
        n = int(rng.integers(1, 5))
        text, slots = random_program(rng, n, 9, False)
        k = int(rng.integers(1, n + 1))  # and a random unitary, for the general case
        u = np.linalg.qr(rng.normal(size=(2 ** k, 2 ** k, 2)) @ [1, 1j])[0].reshape(-1)
        text += f"; unitary({','.join(repr(float(v)) for z in u for v in (z.real, z.imag))}) "
        text += " ".join(map(str, rng.permutation(n)[:k])) + f"; ry(a{slots}) 0"
        measure = "probs 0" if trial % 4 == 0 else "expval " + random_observable(rng, n)
        lead = [(), (3,), (2, 2)][trial % 3]
        inputs = [rng.normal(size=lead + (slots + 1,)).astype("f")]
        if trial % 5 == 1:
            inputs.append(rng.normal(size=lead + (2 ** n,)).astype("f"))

        def circuit(*z, text=text, measure=measure):
            return Measure.apply(*z, program=text, measure=measure)

        want = circuit(*map(ax.tensor, inputs)).numpy()
        ax.onnx.export(circuit, tuple(map(ax.tensor, inputs)), path)
        session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        got = session.run(None, {i.name: x for i, x in zip(session.get_inputs(), inputs)})[0]
        np.testing.assert_allclose(got, want, atol=2e-4 * max(1, np.abs(want).max()), err_msg=text[:300])


# -- algorithms ------------------------------------------------------------------------------------------- #
def test_vqe_reaches_the_ground_state():
    h = library.hydrogen()
    result = vqe(h, strongly_entangling(Circuit(2), Param("w", (2, 2, 3))), seed=0)
    assert h.ground_state()[0] - 1e-9 <= result.energy < h.ground_state()[0] + 1e-4


def test_natural_gradient_and_metric():
    w = Param("w", (2, 2))
    qc = library.real_amplitudes(Circuit(2), w).crx(2 * w[0, 0], 0, 1)
    v = np.random.default_rng(0).normal(size=(2, 2))
    psi, d, eps = qc.state(w=v), [], 1e-5
    for i in range(4):
        e = np.zeros(4)
        e[i] = eps
        e = e.reshape(2, 2)
        d.append((qc.state(w=v + e) - qc.state(w=v - e)) / (2 * eps))
    d = np.array(d)
    o = d.conj() @ psi
    np.testing.assert_allclose(metric_tensor(qc.expval(Z(0)), w=v), (d.conj() @ d.T - np.outer(o, o.conj())).real,
                               atol=1e-8)
    ansatz = library.real_amplitudes(Circuit(2), w)
    result = vqe(library.ising(2), ansatz, optimizer="qng", steps=100, seed=0)
    assert result.energy == pytest.approx(library.ising(2).ground_state()[0], abs=1e-3)


def test_minimize_checks_its_input():
    with pytest.raises(CircuitError, match="one output"):
        minimize(small().expval([Z(0), Z(1)]))
    with pytest.raises(CircuitError, match="no parameters"):
        minimize(Circuit(1).expval(Z(0)))


def test_qaoa_solves_a_small_maxcut():
    edges = [(0, 1), (1, 2), (2, 3), (3, 0), (0, 2)]
    result = qaoa(edges, seed=0)
    best = max(sum((k >> a & 1) != (k >> b & 1) for a, b in edges) for k in range(16))
    assert result.cut == best == sum(result.partition[a] != result.partition[b] for a, b in edges)
    assert result.expected_cut > 0.75 * best


def test_kernel_classifier():
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 2, size=(80, 2))
    y = np.where(x[:, 0] * x[:, 1] > 1, "in", "out")
    clf = QuantumKernelClassifier().fit(x[:50], y[:50])
    k = kernel_matrix(clf._map, x)
    np.testing.assert_allclose(np.diag(k), 1, atol=1e-12)
    np.testing.assert_allclose(k, k.T, atol=1e-12)
    assert np.linalg.eigvalsh(k)[0] > -1e-10
    assert clf.score(x[50:], y[50:]) > 0.75
    with pytest.raises(RuntimeError, match="fit"):
        QuantumKernelClassifier().predict(x)


# -- command line ----------------------------------------------------------------------------------------- #
def test_cli(tmp_path, capsys):
    path = tmp_path / "bell.qasm"
    path.write_text(Circuit(2).h(0).cx(0, 1).to_qasm())
    assert cli.main(["quantum", "draw", str(path)]) == 0
    assert "─H─●─" in capsys.readouterr().out
    assert cli.main(["quantum", "run", str(path), "--shots", "100", "--seed", "0", "--json"]) == 0
    counts = json.loads(capsys.readouterr().out)
    assert set(counts) == {"00", "11"} and sum(counts.values()) == 100
    env = {**os.environ, "PYTHONIOENCODING": "cp1252"}  # a pipe on Windows cannot hold the box characters
    run = subprocess.run([sys.executable, "-m", "axyvora", "quantum", "draw", str(path)], capture_output=True, env=env)
    assert run.returncode == 0 and b"-H-*-" in run.stdout, run.stderr
    path.write_text("not qasm")
    assert cli.main(["quantum", "run", str(path)]) == 1
    assert "OpenQASM 2.0" in capsys.readouterr().err
