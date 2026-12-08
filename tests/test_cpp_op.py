"""library.cpp_op: C++ kernels compiled into custom ops (autograd, jit, export, caching, errors)."""

import os
import sys
import threading

import numpy as np
import pytest

import axyvora as ax
from axyvora.library import CppOpError, cpp_op, find_cxx, opcheck

pytestmark = [
    pytest.mark.skipif(find_cxx() is None, reason="needs a C++ compiler (c++, clang++ or g++)"),
    pytest.mark.skipif(sys.platform == "win32", reason="cpp_op builds are untested on Windows"),
]

SWISH = """
void forward(const scalar_t* x, scalar_t* y, int64_t n) {
    for (int64_t i = 0; i < n; ++i) y[i] = x[i] / (1 + std::exp(-x[i]));
}
void backward(const scalar_t* x, const scalar_t* y, const scalar_t* g, scalar_t* dx, int64_t n) {
    for (int64_t i = 0; i < n; ++i) {
        scalar_t s = 1 / (1 + std::exp(-x[i]));
        dx[i] = g[i] * (s + x[i] * s * (1 - s));
    }
}
"""
R = np.random.default_rng(0)


@pytest.fixture
def cache(tmp_path):
    return str(tmp_path / "cache")


def test_elementwise_op_forward_backward_and_opcheck(cache):
    swish = cpp_op("cpptest::swish", SWISH, cache_dir=cache)
    x = R.normal(size=(3, 4)).astype(np.float32)
    y = swish(ax.tensor(x))
    assert y.dtype == np.float32
    np.testing.assert_allclose(y.numpy(), x / (1 + np.exp(-x)), rtol=1e-6)
    report = opcheck(swish, x)  # float64 finite differences, ax.jit, .axm round trip, ONNX export
    assert report["gradients"] == "ok" and report["jit"] == "ok" and report["export"] == "ok"
    xt = ax.tensor(x, requires_grad=True)
    (swish(xt) * 2.0).sum().backward()
    s = 1 / (1 + np.exp(-x))
    np.testing.assert_allclose(xt.grad.numpy(), 2 * (s + x * s * (1 - s)), rtol=1e-5)
    y64 = swish(ax.tensor(x.astype(np.float64)))
    assert y64.dtype == np.float64  # the double build ran


def test_two_inputs_broadcast_with_attributes(cache):
    op = cpp_op("cpptest::scaled_add", """
        void forward(const scalar_t* a, const scalar_t* b, scalar_t* out, int64_t n, double alpha) {
            for (int64_t i = 0; i < n; ++i) out[i] = a[i] + static_cast<scalar_t>(alpha) * b[i];
        }
        void backward(const scalar_t* a, const scalar_t* b, const scalar_t* out, const scalar_t* g,
                      scalar_t* da, scalar_t* db, int64_t n, double alpha) {
            for (int64_t i = 0; i < n; ++i) { da[i] = g[i]; db[i] = static_cast<scalar_t>(alpha) * g[i]; }
        }""", inputs=2, attrs={"alpha": 1.0}, cache_dir=cache)
    a = ax.tensor(R.normal(size=(4, 3)).astype(np.float32), requires_grad=True)
    b = ax.tensor(R.normal(size=(3,)).astype(np.float32), requires_grad=True)  # broadcast over rows
    out = op(a, b, alpha=0.5)
    np.testing.assert_allclose(out.numpy(), a.numpy() + 0.5 * b.numpy(), rtol=1e-6)
    out.sum().backward()
    np.testing.assert_allclose(a.grad.numpy(), np.ones((4, 3)))
    np.testing.assert_allclose(b.grad.numpy(), np.full(3, 0.5 * 4))  # summed back over the broadcast rows
    np.testing.assert_allclose(op(a, b).numpy(), a.numpy() + b.numpy(), rtol=1e-6)  # the default alpha
    assert opcheck(op, a.numpy(), b.numpy(), alpha=2.0)["gradients"] == "ok"
    with pytest.raises(TypeError, match="unknown attribute"):
        op(a, b, beta=1.0)
    with pytest.raises(TypeError, match="takes 2 input"):
        op(a)


def test_rows_kind_softmax(cache):
    softmax = cpp_op("cpptest::softmax", """
        void forward(const scalar_t* x, scalar_t* y, int64_t rows, int64_t cols) {
            for (int64_t r = 0; r < rows; ++r) {
                const scalar_t* xr = x + r * cols; scalar_t* yr = y + r * cols;
                scalar_t m = *std::max_element(xr, xr + cols), s = 0;
                for (int64_t c = 0; c < cols; ++c) { yr[c] = std::exp(xr[c] - m); s += yr[c]; }
                for (int64_t c = 0; c < cols; ++c) yr[c] /= s;
            }
        }
        void backward(const scalar_t* x, const scalar_t* y, const scalar_t* g, scalar_t* dx,
                      int64_t rows, int64_t cols) {
            for (int64_t r = 0; r < rows; ++r) {
                const scalar_t* yr = y + r * cols; const scalar_t* gr = g + r * cols; scalar_t dot = 0;
                for (int64_t c = 0; c < cols; ++c) dot += yr[c] * gr[c];
                for (int64_t c = 0; c < cols; ++c) dx[r * cols + c] = yr[c] * (gr[c] - dot);
            }
        }""", kind="rows", cache_dir=cache)
    x = R.normal(size=(2, 3, 5)).astype(np.float32)
    ref = ax.softmax(ax.tensor(x), axis=-1).numpy()
    np.testing.assert_allclose(softmax(ax.tensor(x)).numpy(), ref, rtol=1e-6, atol=1e-7)
    assert opcheck(softmax, x)["gradients"] == "ok"
    assert softmax(ax.tensor(np.zeros((0, 4), np.float32))).shape == (0, 4)  # empty: the kernel is not called


def test_the_library_is_cached_and_threads_can_call_it(cache):
    cpp_op("cpptest::cached", SWISH, cache_dir=cache)
    built = sorted(f for f in os.listdir(cache) if f.endswith(".so") or f.endswith(".dll"))
    assert len(built) == 1
    op = cpp_op("cpptest::cached", SWISH, cache_dir=cache)  # same source: no new build
    assert sorted(f for f in os.listdir(cache) if f.endswith(".so") or f.endswith(".dll")) == built
    cpp_op("cpptest::cached", SWISH, cache_dir=cache, flags=("-DVARIANT=1",))  # new flags: a new build
    assert len([f for f in os.listdir(cache) if f.endswith(".so") or f.endswith(".dll")]) == 2

    x = R.normal(size=(1000,)).astype(np.float32)
    want = x / (1 + np.exp(-x))
    errors = []

    def work():
        for _ in range(20):
            if not np.allclose(op(ax.tensor(x)).numpy(), want, rtol=1e-6):
                errors.append("mismatch")

    threads = [threading.Thread(target=work) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []


def test_compile_errors_and_bad_arguments(cache):
    with pytest.raises(CppOpError, match="write them with scalar_t"):  # float-only code built twice
        cpp_op("cpptest::bad", "void forward(const float* x, float* y, int64_t n) { for (int64_t i = 0; i < n; ++i) "
                               "y[i] = x[i]; }", cache_dir=cache)
    op = cpp_op("cpptest::f32", "void forward(const float* x, float* y, int64_t n) { for (int64_t i = 0; i < n; ++i) "
                                "y[i] = 2 * x[i]; }", dtypes=("float32",), cache_dir=cache)
    assert op(ax.tensor(np.ones(3))).dtype == np.float32  # float64 input computed by the float32 build
    x = ax.tensor(np.ones(3, np.float32), requires_grad=True)
    assert op(x).requires_grad is False  # no backward kernel: like any custom op without one, not differentiable
    with pytest.raises(CppOpError, match="failed"):
        cpp_op("cpptest::syntax", "void forward(const scalar_t* x, scalar_t* y, int64_t n) { oops }", cache_dir=cache)
    with pytest.raises(ValueError, match="kind"):
        cpp_op("cpptest::k", SWISH, kind="matrix", cache_dir=cache)
    with pytest.raises(ValueError, match="dtypes"):
        cpp_op("cpptest::d", SWISH, dtypes=("int32",), cache_dir=cache)
    with pytest.raises(ValueError, match="one shape"):
        rows = cpp_op("cpptest::rows", "void forward(const scalar_t* a, const scalar_t* b, scalar_t* y, int64_t r, "
                                       "int64_t c) { for (int64_t i = 0; i < r * c; ++i) y[i] = a[i] + b[i]; }",
                      kind="rows", inputs=2, cache_dir=cache)
        rows(ax.tensor(np.ones((2, 3), np.float32)), ax.tensor(np.ones((3,), np.float32)))
