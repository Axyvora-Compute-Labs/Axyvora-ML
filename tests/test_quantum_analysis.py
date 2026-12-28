"""Time evolution, state analysis, barren plateaus and classical shadows, against dense linear algebra."""

import numpy as np
import pytest

import axyvora as ax
from axyvora.quantum import (
    Circuit,
    CircuitError,
    NoiseModel,
    Param,
    X,
    Y,
    Z,
    classical_shadow,
    entanglement_entropy,
    fidelity,
    gradient_variance,
    library,
    purity,
    reduced_density_matrix,
    strongly_entangling,
)

H = 0.7 * X(0) @ Y(1) - 0.4 * Z(1) @ Z(2) + 0.9 * X(2) + 0.3 * Z(0) + 1.5


def _exact(h, t, start):
    w, v = np.linalg.eigh(h.matrix(3))
    return v @ (np.exp(-1j * w * t) * (v.conj().T @ start))


def test_trotter_converges_with_its_order():
    begin = lambda: Circuit(3).h(0).rx(0.4, 1)  # noqa: E731
    want = _exact(H, 1.3, begin().state())
    for order, rate in ((1, 2), (2, 4)):
        errors = []
        for steps in (16, 32):
            got = library.trotter(begin(), H, 1.3, steps, order).state()
            got = got * np.exp(-1j * 1.5 * 1.3)  # the constant of H, a global phase
            errors.append(np.linalg.norm(got - want))
        assert errors[0] / errors[1] == pytest.approx(rate, rel=0.1)
    commuting = Z(0) @ Z(1) + 0.5 * Z(2)
    got = library.trotter(begin(), commuting, 2.0).state()
    np.testing.assert_allclose(got, _exact(commuting, 2.0, begin().state()), atol=1e-12)


def test_trotter_is_differentiable_in_time():
    f = library.trotter(Circuit(3).h(0), H, Param("t"), steps=50).expval(Z(1))
    t = ax.tensor(np.array(0.6), requires_grad=True)
    f(t=t).sum().backward()
    psi = _exact(H, 0.6, Circuit(3).h(0).state())
    h, z = H.matrix(3), Z(1).matrix(3)
    assert t.grad.item() == pytest.approx((1j * psi.conj() @ (h @ z - z @ h) @ psi).real, abs=5e-3)
    with pytest.raises(CircuitError, match="qubit 2"):
        library.trotter(Circuit(2), H, 1.0)
    with pytest.raises(CircuitError, match="Hermitian"):
        library.trotter(Circuit(1), 1j * Z(0), 1.0)


def test_reduced_states_and_entropy():
    rng = np.random.default_rng(0)
    a, b = (v / np.linalg.norm(v) for v in rng.normal(size=(2, 4)) + 1j * rng.normal(size=(2, 4)))
    np.testing.assert_allclose(reduced_density_matrix(np.kron(a, b), [2, 3]), np.outer(b, b.conj()), atol=1e-12)
    psi = rng.normal(size=16) + 1j * rng.normal(size=16)
    psi /= np.linalg.norm(psi)
    rho = np.outer(psi, psi.conj())
    for wires in ([0], [3, 1], [2, 0, 3]):
        part = reduced_density_matrix(psi, wires)
        np.testing.assert_allclose(part, reduced_density_matrix(rho, wires), atol=1e-12)
        z = reduced_density_matrix(psi, wires[:1])
        assert (z[0, 0] - z[1, 1]).real == pytest.approx((psi.conj() @ Z(wires[0]).matrix(4) @ psi).real)
        rest = [q for q in range(4) if q not in wires]
        assert entanglement_entropy(psi, wires) == pytest.approx(entanglement_entropy(psi, rest))
    assert entanglement_entropy(Circuit(2).h(0).cx(0, 1).state(), [0]) == pytest.approx(1)
    assert entanglement_entropy(Circuit(2).h(0).state(), [0]) == pytest.approx(0, abs=1e-9)
    for bad in ([], [0, 0], [4]):
        with pytest.raises(CircuitError):
            reduced_density_matrix(psi, bad)
    with pytest.raises(CircuitError, match="normalised"):
        purity(np.ones(4))


def test_fidelity_and_purity_under_noise():
    qc = Circuit(2).h(0).cx(0, 1)
    noisy = NoiseModel(two_qubit=0.1).apply(qc)
    psi, rho = qc.state(), noisy.state()
    assert purity(psi) == 1 and 0.25 < purity(rho) < 1
    direct = (psi.conj() @ rho @ psi).real
    pure = np.outer(psi, psi.conj())
    for a, b in ((psi, rho), (rho, psi), (pure, rho), (rho, pure)):
        assert fidelity(a, b) == pytest.approx(direct, abs=1e-6)
    assert fidelity(rho, rho) == pytest.approx(1) and fidelity([1, 0], [0, 1]) == 0


def test_shadows_estimate_many_observables_within_their_error():
    qc = Circuit(4).h(0).cx(0, 1).ry(0.7, 2).cx(1, 2).rx(1.1, 3)
    observables = [Z(0) @ Z(1), X(0) @ X(1), Y(3), 0.5 * Z(2) - X(3) + 2.0, X(0) @ Z(2)]
    exact = np.array([qc.expval(o)().item() for o in observables])
    shadow = classical_shadow(qc, 20000, seed=0)
    assert len(shadow) == 20000
    np.testing.assert_allclose(shadow.expvals(observables), exact, atol=5 * 3 / np.sqrt(20000))
    np.testing.assert_allclose(shadow.expvals(observables, groups=9), exact, atol=8 * 3 / np.sqrt(20000))
    noisy = NoiseModel(two_qubit=0.2).apply(qc)
    assert classical_shadow(noisy, 20000, seed=1).expval(Z(0) @ Z(1)) == pytest.approx(
        noisy.expval(Z(0) @ Z(1))().item(), abs=0.1)
    with pytest.raises(CircuitError, match="qubit 5"):
        shadow.expval(Z(5))


def test_gradient_variance_shows_a_barren_plateau():
    def variance(n, observable):
        qc = strongly_entangling(Circuit(n), Param("w", (2 * n, n, 3)))
        return gradient_variance(qc.expval(observable), 100, seed=0)["w"].mean()

    whole = [variance(n, _parity(n)) for n in (2, 6)]
    assert whole[1] < whole[0] / 5
    x, w = Param("x", 2), Param("w", 2)
    f = Circuit(2).ry(x, [0, 1]).ry(w, [0, 1]).expval(Z(0))
    out = gradient_variance(f, 4000, seed=0, x=np.zeros(2))  # d cos(w0) / dw0 = -sin(w0): variance 1/2, and 0
    np.testing.assert_allclose(out["w"], [0.5, 0], atol=0.03)
    with pytest.raises(CircuitError, match="unknown"):
        gradient_variance(f, y=1)


def _parity(n):
    out = Z(0)
    for q in range(1, n):
        out = out @ Z(q)
    return out
