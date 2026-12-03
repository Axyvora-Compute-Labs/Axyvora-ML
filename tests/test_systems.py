"""Milestone 3: caching allocator, hardware-aware scheduling, compiler autotuning, tensor parallelism and
Triton code generation."""

import ast
import os

import numpy as np
import pytest

import axyvora as ax
import axyvora.nn as nn
from axyvora import distributed as dist
from axyvora import hardware as hw
from axyvora.compiler import codegen
from axyvora.distributed import tensor_parallel as tp
from axyvora.llm import CausalLM, LLMConfig, generate
from axyvora.memory import CachingAllocator, size_class


# --------------------------------------------------------------------------- #
# memory pool
# --------------------------------------------------------------------------- #
def test_size_classes_round_up_and_are_shared():
    assert size_class(1) == 512 and size_class(512) == 512 and size_class(513) == 1024
    big = size_class(5 * 1024 * 1024 + 1)
    assert big >= 5 * 1024 * 1024 + 1 and big - 5 * 1024 * 1024 < 1024 * 1024 + 1
    assert size_class(3 * 1024 * 1024) == size_class(3 * 1024 * 1024 - 100)


def test_caching_allocator_reuses_buffers_and_tracks_stats():
    pool = CachingAllocator()
    a = pool.empty((256, 256), np.float32)
    a[...] = 7
    raw_ptr = a.__array_interface__["data"][0]
    pool.release(a)
    b = pool.empty((255, 257), np.float32)  # 262140 bytes: same size class (262144) -> same buffer
    assert b.__array_interface__["data"][0] == raw_ptr and b.shape == (255, 257)
    z = pool.zeros(10, np.int64)
    assert z.sum() == 0 and z.dtype == np.int64
    s = pool.stats()
    assert s["hits"] == 1 and s["misses"] == 2 and s["live_buffers"] == 2
    assert s["peak_allocated_bytes"] >= s["allocated_bytes"] > 0
    with pytest.raises(ValueError):
        pool.release(np.zeros(3))
    pool.release(b)
    pool.release(z)
    assert pool.stats()["allocated_bytes"] == 0 and pool.stats()["cached_bytes"] > 0
    pool.empty_cache()
    assert pool.stats()["cached_bytes"] == 0


def test_allocator_scope_and_cache_limit():
    pool = CachingAllocator(max_cached_bytes=2 * size_class(4096))
    with pool.scope():
        bufs = [pool.empty(1024, np.float32) for _ in range(4)]
        assert pool.stats()["live_buffers"] == 4
    assert pool.stats()["live_buffers"] == 0
    assert pool.stats()["cached_bytes"] <= 2 * size_class(4096)  # least recently released were dropped
    del bufs


# --------------------------------------------------------------------------- #
# hardware-aware scheduling
# --------------------------------------------------------------------------- #
def test_inventory_reports_the_machine():
    inv = hw.inventory()
    assert inv["logical_cores"] >= 1 and inv["numpy"] == np.__version__
    assert isinstance(inv["blas"], dict) and isinstance(inv["gpus"], list)


def test_plan_batch_size_respects_the_latency_budget():
    def fake_model(batch):  # cost grows with the batch size
        return np.tanh(np.ones((len(batch), 20000))).sum()

    lat1 = hw.measure(lambda: fake_model(np.zeros(1)), repeat=3) * 1000
    plan = hw.plan_batch_size(fake_model, lambda n: np.zeros(n), latency_budget_ms=lat1 * 6, repeat=3)
    within = {n: v for n, v in plan.table.items() if v[0] <= lat1 * 6}
    if within:  # the plan is the best throughput among sizes that met the budget (pure logic, load-independent)
        assert plan.latency_ms <= lat1 * 6
        assert plan.throughput == max(v[1] for v in within.values())
    assert plan.batch_size in plan.table and sorted(plan.table) == list(plan.table)
    assert plan.throughput == pytest.approx(plan.batch_size / (plan.latency_ms / 1000))
    fixed = hw.plan_batch_size(fake_model, lambda n: np.zeros(n), latency_budget_ms=1e9, sizes=[1, 4], repeat=2)
    assert set(fixed.table) == {1, 4}


def test_choose_device_and_threads():
    m = nn.Linear(8, 4)
    res = hw.choose_device(m, np.ones((2, 8), np.float32))
    assert res["device"] in res["seconds"] and "cpu" in res["seconds"]
    out = hw.set_num_threads(2)
    assert out["threads"] == 2 and os.environ["OMP_NUM_THREADS"] == "2"


# --------------------------------------------------------------------------- #
# compiler autotuning
# --------------------------------------------------------------------------- #
def test_autotune_picks_a_correct_config_and_caches(tmp_path, monkeypatch):
    monkeypatch.setenv("AXYVORA_CACHE_DIR", str(tmp_path))
    ax.manual_seed(0)
    enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(32, 4, 64, dropout=0.0, batch_first=True),
                                num_layers=2).eval()
    x = ax.tensor(np.random.default_rng(0).standard_normal((2, 16, 32)).astype(np.float32))
    tuned = ax.compile(enc, autotune=x)
    with ax.no_grad():
        ref = enc(x).numpy()
    np.testing.assert_allclose(tuned(x).numpy(), ref, rtol=1e-4, atol=1e-5)
    assert not tuned.from_cache and len(tuned.table) >= 5 and tuned.speedup >= 1.0
    assert {"passes", "attention_block"} <= set(tuned.config)
    assert "best:" in tuned.summary()
    again = ax.compiler.autotune(enc, x)
    assert again.from_cache and again.config == tuned.config
    np.testing.assert_allclose(again(x).numpy(), ref, rtol=1e-4, atol=1e-5)
    from axyvora.ops import attention

    assert attention._BLOCK_ELEMS == 1 << 22  # the global default is restored after each call


def test_autotune_without_attention_searches_passes_only(tmp_path, monkeypatch):
    monkeypatch.setenv("AXYVORA_CACHE_DIR", str(tmp_path))
    m = nn.Sequential(nn.Linear(16, 32), nn.BatchNorm1d(32), nn.GELU(), nn.Linear(32, 4)).eval()
    x = np.random.default_rng(0).standard_normal((8, 16)).astype(np.float32)
    tuned = ax.compiler.autotune(m, x, use_cache=False)
    assert all(c["attention_block"] == 1 << 22 for c, _ in tuned.table)
    with ax.no_grad():
        np.testing.assert_allclose(tuned(x).numpy(), m(ax.tensor(x)).numpy(), rtol=1e-4, atol=1e-5)


# --------------------------------------------------------------------------- #
# Triton code generation (validated on CPU with a NumPy stand-in for triton.language)
# --------------------------------------------------------------------------- #
class _V(np.ndarray):
    def to(self, dtype):
        return self


class _Ptr:
    """A pointer to a NumPy buffer: ``ptr + offsets`` addresses lanes, as in Triton."""

    def __init__(self, array):
        self.array = array

    def __add__(self, offs):
        return (self.array, offs)

    @property
    def dtype(self):
        return type("D", (), {"element_ty": np.float64})


class _TL:
    """Just enough of ``triton.language`` to execute generated element-wise kernels with NumPy."""

    float32 = np.float64
    constexpr = int
    exp, log, sqrt, abs, sin, cos = (staticmethod(f) for f in (np.exp, np.log, np.sqrt, np.abs, np.sin, np.cos))
    maximum, minimum = staticmethod(np.maximum), staticmethod(np.minimum)

    @staticmethod
    def program_id(axis):
        return 0

    @staticmethod
    def arange(a, b):
        return np.arange(a, b)

    @staticmethod
    def load(addr, mask):
        array, offs = addr
        out = np.zeros(offs.shape)
        out[mask] = array[offs[mask]]
        return out.view(_V)

    @staticmethod
    def store(addr, val, mask):
        array, offs = addr
        array[offs[mask]] = np.asarray(val)[mask]

    @staticmethod
    def sigmoid(x):
        return 1 / (1 + np.exp(-x))

    @staticmethod
    def erf(x):
        from axyvora.ops.elementwise import erf_array

        return erf_array(np.asarray(x))


@pytest.mark.parametrize("program", [
    (("Mul", (), (("i", 0), ("i", 1))), ("Add", (), (("s", 0), ("i", 2))), ("Tanh", (), (("s", 1),))),
    (("Gelu", (("approximate", "tanh"),), (("i", 0),)), ("Silu", (), (("s", 0),))),
    (("Gelu", (("approximate", "none"),), (("i", 0),)), ("Sigmoid", (), (("s", 0),)),
     ("Maximum", (), (("s", 1), ("i", 1)))),
    (("Abs", (), (("i", 0),)), ("PowScalar", (("exponent", 1.5),), (("s", 0),)), ("Exp", (), (("s", 1),))),
])
def test_triton_source_matches_numpy_reference(program):
    n_in = 1 + max(k for _, _, args in program for kind, k in args if kind == "i")
    src = codegen.triton_source(program, n_in)
    tree = ast.parse(src)  # valid Python
    fn_def = next(node for node in tree.body if isinstance(node, ast.FunctionDef))
    assert any(getattr(d, "attr", None) == "jit" for d in fn_def.decorator_list)
    n = 37
    rng = np.random.default_rng(0)
    xs = [rng.standard_normal(n) for _ in range(n_in)]
    y = np.zeros(n)
    ns = {"tl": _TL, "triton": type("T", (), {"jit": staticmethod(lambda f: f)})}
    exec(src.split("\n", 3)[3], ns)  # noqa: S102 - generated from the fixed template table; imports replaced
    with np.errstate(divide="ignore", invalid="ignore"):  # the emulation also computes the masked padding lanes
        ns["axyvora_fused"](*[_Ptr(x) for x in xs], _Ptr(y), n, BLOCK=64)
    np.testing.assert_allclose(y, codegen.numpy_function(program, n_in)(*xs), rtol=1e-10, atol=1e-12)


def test_triton_source_unsupported_op_returns_none():
    assert codegen.triton_source((("Floor", (), (("i", 0),)),), 1) is None


# --------------------------------------------------------------------------- #
# tensor parallelism (multi-process, CPU)
# --------------------------------------------------------------------------- #
def _tp_build(kv):
    ax.manual_seed(0)
    return CausalLM(LLMConfig(arch="llama", vocab_size=61, hidden_size=64, intermediate_size=128, num_layers=2,
                              num_heads=4, num_kv_heads=kv, max_position_embeddings=128))


def _tp_run(m):
    ids = np.arange(20).reshape(2, 10) % 61
    logits = m(ids)
    (logits ** 2).mean().backward()
    grads = {n: p.grad.numpy() for n, p in m.named_parameters()}
    return logits.numpy(), grads, generate(m, ids[0], max_new_tokens=6, eos_token_id=None)


def _tp_worker(kv):
    return (dist.get_rank(),) + _tp_run(tp.parallelize_llm(_tp_build(kv)))


@pytest.mark.parametrize("world,kv", [(2, 2), (4, 4)])
def test_tensor_parallel_llm_matches_single_process(world, kv):
    ref_logits, ref_grads, ref_gen = _tp_run(_tp_build(kv))
    for rank, logits, grads, gen in dist.launch(_tp_worker, world, args=(kv,), timeout=120):
        np.testing.assert_allclose(logits, ref_logits, rtol=1e-5, atol=1e-6)
        np.testing.assert_array_equal(gen, ref_gen)
        for name, g in grads.items():
            ref = ref_grads[name]
            if g.shape != ref.shape:  # this rank's shard of a split weight
                axis = next(i for i, (a, b) in enumerate(zip(g.shape, ref.shape)) if a != b)
                ref = tp.shard(ref, axis, rank, world)
            np.testing.assert_allclose(g, ref, rtol=1e-5, atol=1e-7, err_msg=name)


def _mlp_worker():
    ax.manual_seed(1)
    m = nn.Sequential(nn.Linear(8, 16), nn.GELU(), nn.Linear(16, 3))
    tp.parallelize_mlp(m, [("0", "2")])
    x = ax.tensor(np.random.default_rng(0).standard_normal((5, 8)).astype(np.float32))
    return m(x).numpy()


def test_parallel_mlp_and_validation():
    ax.manual_seed(1)
    ref = nn.Sequential(nn.Linear(8, 16), nn.GELU(), nn.Linear(16, 3))
    x = ax.tensor(np.random.default_rng(0).standard_normal((5, 8)).astype(np.float32))
    for out in dist.launch(_mlp_worker, 2, timeout=60):
        np.testing.assert_allclose(out, ref(x).numpy(), rtol=1e-5, atol=1e-6)
    with pytest.raises(ValueError):
        tp.shard(np.zeros((5, 3)), 0, 0, 2)
    # without a process group, a "parallel" layer is the plain layer
    col = tp.ColumnParallelLinear.from_linear(nn.Linear(4, 6), gather_output=True)
    assert col.weight.shape == (6, 4)
