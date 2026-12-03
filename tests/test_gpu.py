"""GPU backend, reduced precision and kernel generation.

* float16 and bfloat16-simulation tests run everywhere (CPU);
* code-generation tests validate the generated fused-kernel expressions on CPU;
* tests marked ``cuda`` compare CPU and GPU execution and need an NVIDIA GPU with
  CuPy (``pip install axyvora-ml[cuda]``); without one they are skipped with an
  explicit reason. CI runs them in ``.github/workflows/gpu.yml`` on a GPU runner.
"""

import numpy as np
import pytest

import axyvora as ax
import axyvora.nn as nn
import axyvora.nn.functional as F
from axyvora import gpu
from axyvora.compiler import codegen
from axyvora.compiler.fused_ops import FusedElementwise
from axyvora.ops.attention import attention

cuda = pytest.mark.skipif(not gpu.is_available(), reason="no CUDA GPU / CuPy on this machine (hardware-gated test)")
R = np.random.default_rng(0)

OPS = {
    "matmul": lambda a: a @ a.swapaxes(-1, -2), "linear": lambda a: F.linear(a, a[0]),
    "softmax": lambda a: F.softmax(a, -1), "log_softmax": lambda a: F.log_softmax(a, -1), "gelu": F.gelu,
    "gelu_tanh": lambda a: F.gelu(a, approximate="tanh"), "silu": F.silu, "sigmoid": ax.sigmoid, "tanh": ax.tanh,
    "exp": ax.exp, "layer_norm": lambda a: F.layer_norm(a, (a.shape[-1],)), "rms_norm": lambda a: F.rms_norm(
        a, (a.shape[-1],)), "sum": lambda a: a.sum(-1), "var": lambda a: a.var(-1),
    "logsumexp": lambda a: ax.logsumexp(a, -1), "softplus": F.softplus, "erf": ax.erf, "relu": ax.relu,
    "attention": lambda a: attention(a[None], a[None], a[None], scale=0.3, causal=True),
    "getitem": lambda a: a[:, 1:3, ::-1], "concat": lambda a: ax.concatenate([a, a * 2], -1),
}
CONV = {
    "conv2d": lambda a, w: F.conv2d(a, w, padding=1), "conv_transpose": lambda a, w: F.conv_transpose2d(
        a, w.swapaxes(0, 1)), "maxpool": lambda a, w: F.max_pool2d(a, 2), "avgpool": lambda a, w: F.avg_pool2d(a, 2),
}


# --------------------------------------------------------------------------- #
# float16 / bfloat16 (CPU)
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("name", sorted(OPS))
def test_float16_forward_and_backward_match_float32(name):
    x = R.standard_normal((2, 4, 4)).astype(np.float32)
    ref = OPS[name](ax.tensor(x)).numpy()
    h = ax.tensor(x.astype(np.float16), requires_grad=True)
    out = OPS[name](h)
    out.sum().backward()
    assert out.dtype == np.float16 and h.grad.dtype == np.float16
    np.testing.assert_allclose(out.numpy().astype(np.float32), ref, rtol=2e-2, atol=2e-2)
    r = ax.tensor(x, requires_grad=True)
    OPS[name](r).sum().backward()
    np.testing.assert_allclose(h.grad.numpy().astype(np.float32), r.grad.numpy(), rtol=5e-2, atol=5e-2)


@pytest.mark.parametrize("name", sorted(CONV))
def test_float16_convolution_and_pooling(name):
    x, w = R.standard_normal((2, 3, 6, 6)).astype(np.float32), R.standard_normal((4, 3, 3, 3)).astype(np.float32)
    ref = CONV[name](ax.tensor(x), ax.tensor(w)).numpy()
    h = ax.tensor(x.astype(np.float16), requires_grad=True)
    out = CONV[name](h, ax.tensor(w.astype(np.float16)))
    out.sum().backward()
    assert out.dtype == np.float16 and h.grad.dtype == np.float16
    np.testing.assert_allclose(out.numpy().astype(np.float32), ref, rtol=2e-2, atol=5e-2)


def test_half_model_trains():
    ax.manual_seed(0)
    model = nn.Sequential(nn.Linear(4, 16), nn.GELU(), nn.LayerNorm(16), nn.Linear(16, 2)).half()
    x = ax.tensor(R.standard_normal((32, 4)).astype(np.float16))
    y = ax.tensor((x.numpy()[:, 0] > 0).astype(np.int64))
    opt = ax.optim.SGD(model.parameters(), lr=0.1)
    losses = []
    for _ in range(60):
        loss = F.cross_entropy(model(x).astype(np.float32), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))
    assert all(p.dtype == np.float16 for p in model.parameters())
    assert losses[-1] < 0.5 * losses[0]


def test_round_to_bfloat16():
    x = np.array([1.0, 1 + 2 ** -8, 1 + 3 * 2 ** -8, -2.5, 3.0e38, np.inf, -np.inf, 1e-40], dtype=np.float32)
    out = ax.dtypes.round_to_bfloat16(x)
    np.testing.assert_array_equal(out[:4], [1.0, 1.0, 1 + 2 ** -6, -2.5])  # ties to even
    assert np.isinf(out[5]) and np.isinf(out[6]) and out[6] < 0
    assert np.isnan(ax.dtypes.round_to_bfloat16(np.float32(np.nan)))
    torch = pytest.importorskip("torch")
    vals = (R.standard_normal(10000) * 10.0 ** R.integers(-20, 20, 10000)).astype(np.float32)
    ref = torch.tensor(vals).to(torch.bfloat16).float().numpy()
    np.testing.assert_array_equal(ax.dtypes.round_to_bfloat16(vals), ref)


# --------------------------------------------------------------------------- #
# kernel generation (validated on CPU)
# --------------------------------------------------------------------------- #
PROGRAMS = [
    (("Mul", (), (("i", 0), ("i", 1))), ("Add", (), (("s", 0), ("i", 2))), ("Relu", (), (("s", 1),))),
    (("Gelu", (("approximate", "none"),), (("i", 0),)), ("Mul", (), (("s", 0), ("i", 1)))),
    (("Gelu", (("approximate", "tanh"),), (("i", 0),)), ("Sigmoid", (), (("s", 0),)),
     ("Maximum", (), (("s", 1), ("i", 1)))),
    (("PowScalar", (("exponent", 3.0),), (("i", 0),)), ("Silu", (), (("s", 0),)), ("Exp", (), (("s", 1),)),
     ("Sub", (), (("s", 2), ("i", 1))), ("Abs", (), (("s", 3),)), ("Sqrt", (), (("s", 4),))),
    (("Neg", (), (("i", 0),)), ("Tanh", (), (("s", 0),)), ("Reciprocal", (), (("i", 1),)),
     ("Div", (), (("s", 1), ("s", 2)))),
]


@pytest.mark.parametrize("k", range(len(PROGRAMS)))
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_generated_expression_matches_interpreter(k, dtype):
    prog = PROGRAMS[k]
    n = 1 + max(a[1] for _, _, args in prog for a in args if a[0] == "i")
    shapes = [(3, 4), (4,), ()][:n]
    # cast last: under NumPy 1.x promotion, float32 0-d array + Python float gives float64
    xs = [(R.standard_normal(s) * 0.5 + (1.5 if j else 0)).astype(dtype) for j, s in enumerate(shapes)]
    desc = codegen.build(prog, [x.dtype for x in xs])
    assert desc is not None and desc["c"].startswith("y = ")
    fn = codegen.numpy_function(prog, n)
    np.testing.assert_allclose(fn(*xs), FusedElementwise.forward(None, *xs, program=prog), rtol=1e-6, atol=1e-6)


def test_codegen_golden_c_and_rejections():
    prog = PROGRAMS[0]
    assert codegen.build(prog, [np.float32] * 3)["c"] == "y = max(((x0 * x1) + x2), (T)0);"
    assert codegen.build(prog, [np.float32, np.float64, np.float32]) is None  # mixed dtypes
    assert codegen.build(prog, [np.int32] * 3) is None  # integers
    assert codegen.build((("Floor", (), (("i", 0),)),), [np.float32]) is None  # op without a template


def test_gpu_api_without_hardware():
    if gpu.is_available():
        pytest.skip("a GPU is present; covered by the cuda tests")
    assert gpu.device_count() == 0
    for fn in (gpu.memory_allocated, gpu.empty_cache, gpu.synchronize, gpu.memory_summary,
               lambda: gpu.get_device_name(0), lambda: gpu.time_kernel(lambda: None)):
        with pytest.raises(gpu.GPUUnavailableError):
            fn()
    with pytest.raises(RuntimeError, match="CuPy"):
        ax.tensor([1.0]).to("cuda")


# --------------------------------------------------------------------------- #
# CPU / GPU consistency (needs CUDA)
# --------------------------------------------------------------------------- #
@cuda
@pytest.mark.parametrize("name", sorted(OPS))
@pytest.mark.parametrize("dtype", [np.float32, np.float16])
def test_cpu_gpu_consistency(name, dtype):  # pragma: no cover - requires a GPU
    x = R.standard_normal((2, 4, 4)).astype(dtype)
    c = ax.tensor(x, requires_grad=True)
    g = ax.tensor(x, device="cuda", requires_grad=True)
    oc, og = OPS[name](c), OPS[name](g)
    oc.sum().backward()
    og.sum().backward()
    assert og.device == ax.device("cuda") and og.dtype == oc.dtype
    tol = 1e-4 if dtype == np.float32 else 2e-2
    np.testing.assert_allclose(og.cpu().numpy(), oc.numpy(), rtol=tol, atol=tol)
    np.testing.assert_allclose(g.grad.cpu().numpy(), c.grad.numpy(), rtol=tol * 10, atol=tol * 10)


@cuda
def test_gpu_training_matches_cpu_and_memory_api():  # pragma: no cover - requires a GPU
    ax.manual_seed(0)
    cpu_model = nn.Sequential(nn.Conv2d(1, 4, 3), nn.BatchNorm2d(4), nn.ReLU(), nn.Flatten(), nn.Linear(4 * 4 * 4, 3))
    import copy

    gpu_model = copy.deepcopy(cpu_model).to("cuda")
    x = R.standard_normal((8, 1, 6, 6)).astype(np.float32)
    y = R.integers(0, 3, 8)
    for model, dev in ((cpu_model, "cpu"), (gpu_model, "cuda")):
        opt = ax.optim.Adam(model.parameters(), lr=1e-2)
        for _ in range(5):
            loss = F.cross_entropy(model(ax.tensor(x, device=dev)), ax.tensor(y, device=dev))
            opt.zero_grad()
            loss.backward()
            opt.step()
    for pc, pg in zip(cpu_model.parameters(), gpu_model.parameters()):
        np.testing.assert_allclose(pg.cpu().numpy(), pc.numpy(), rtol=1e-3, atol=1e-4)
    gpu.synchronize()
    assert gpu.memory_allocated() > 0 and gpu.memory_reserved() >= gpu.memory_allocated()
    assert "GPU memory" in gpu.memory_summary() and gpu.device_count() >= 1
    gpu.empty_cache()
    assert gpu.time_kernel(lambda: gpu_model(ax.tensor(x, device="cuda"))) > 0


@cuda
@pytest.mark.parametrize("k", range(len(PROGRAMS)))
def test_generated_cuda_kernel_matches_cpu(k):  # pragma: no cover - requires a GPU
    import cupy

    prog = PROGRAMS[k]
    n = 1 + max(a[1] for _, _, args in prog for a in args if a[0] == "i")
    xs = [(R.standard_normal((64, 32)) * 0.5 + (1.5 if j else 0)).astype(np.float32) for j in range(n)]
    ref = FusedElementwise.forward(None, *xs, program=prog)
    kernel = codegen.cuda_kernel(prog, [x.dtype for x in xs])
    assert kernel is not None
    out = FusedElementwise.forward(None, *[cupy.asarray(x) for x in xs], program=prog)
    np.testing.assert_allclose(cupy.asnumpy(out), ref, rtol=1e-5, atol=1e-6)
