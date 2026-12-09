"""NumPy's BLAS gives right answers on this machine.

Almost everything in Axyvora ends in a matrix product, and NumPy hands those to the BLAS it was
built with (OpenBLAS in the wheels, Accelerate or MKL elsewhere). A BLAS that computes wrong
results for the CPU it runs on makes unrelated tests fail far from the cause (k-NN, clustering,
training), so check the products themselves against NumPy's own loops (``einsum`` without
``optimize`` never calls BLAS) and name the culprit when they disagree.
"""

import numpy as np
import pytest

SHAPES = [(300, 2, 300), (200, 2, 200), (64, 64, 64), (257, 33, 129), (1, 512, 512), (512, 512, 1), (3, 3, 3)]


def _blas_info():
    try:
        config = np.show_config(mode="dicts")  # NumPy >= 1.25
        blas = config["Build Dependencies"]["blas"]
        return f"{blas.get('name')} {blas.get('version', '')}".strip()
    except Exception:
        return "see numpy.show_config()"


@pytest.mark.parametrize("dtype, rtol", [(np.float64, 1e-12), (np.float32, 1e-5)])
@pytest.mark.parametrize("m, k, n", SHAPES)
def test_matrix_products_match_numpys_own_loops(m, k, n, dtype, rtol):
    rng = np.random.default_rng(m * 1000 + k * 10 + n)
    a = rng.standard_normal((m, k)).astype(dtype)
    b = rng.standard_normal((k, n)).astype(dtype)
    want = np.einsum("ik,kj->ij", a.astype(np.float64), b.astype(np.float64), optimize=False)
    scale = np.einsum("ik,kj->ij", np.abs(a).astype(np.float64), np.abs(b).astype(np.float64),
                      optimize=False)  # bounds the rounding error
    for name, got in [("a @ b", a @ b), ("a @ b.T.T (transposed operand)", a @ np.ascontiguousarray(b.T).T),
                      ("(b.T @ a.T).T", (b.T @ a.T).T)]:
        err = np.abs(got.astype(np.float64) - want)
        bad = err > rtol * scale + np.finfo(dtype).tiny
        assert not bad.any(), (
            f"{name} for {m}x{k} @ {k}x{n} {np.dtype(dtype).name}: {int(bad.sum())} wrong entries, worst "
            f"{err.max():.3g} (NumPy {np.__version__}, BLAS {_blas_info()}). NumPy's BLAS computes wrong "
            "results on this CPU: upgrade NumPy (newer wheels bundle a fixed OpenBLAS) or set "
            "OPENBLAS_CORETYPE to an older core type.")


@pytest.mark.parametrize("dtype, rtol", [(np.float64, 1e-12), (np.float32, 1e-5)])
def test_matrix_vector_products_match_numpys_own_loops(dtype, rtol):
    rng = np.random.default_rng(7)
    for m, n in [(300, 2), (2, 300), (513, 257)]:
        a = rng.standard_normal((m, n)).astype(dtype)
        v = rng.standard_normal(n).astype(dtype)
        want = np.einsum("ij,j->i", a.astype(np.float64), v.astype(np.float64), optimize=False)
        scale = np.einsum("ij,j->i", np.abs(a).astype(np.float64), np.abs(v).astype(np.float64), optimize=False)
        err = np.abs((a @ v).astype(np.float64) - want)
        assert (err <= rtol * scale + np.finfo(dtype).tiny).all(), (
            f"matrix-vector {m}x{n} {np.dtype(dtype).name}: worst error {err.max():.3g} "
            f"(NumPy {np.__version__}, BLAS {_blas_info()})")
