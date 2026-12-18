"""Tests for ``axyvora.accel``: backends, optimize(), graph breaks, memory limits, benchmark harness, CLI."""

import json
import os
import subprocess
import sys

import numpy as np
import pytest

import axyvora as ax
import axyvora.nn as nn
import axyvora.nn.functional as F
from axyvora.accel import base as accel_base
from axyvora.accel.memory import model_bytes

rng = np.random.default_rng(0)
HAS_ORT = ax.accel.get_backend("onnxruntime").availability() is None
HAS_TORCH = ax.accel.get_backend("torch-eager").availability() is None


def mlp():
    ax.manual_seed(0)
    return nn.Sequential(nn.Linear(16, 32), nn.GELU(), nn.LayerNorm(32), nn.Linear(32, 4)).eval()


def x_of(batch, features=16, seed=0):
    return np.random.default_rng(seed).standard_normal((batch, features)).astype(np.float32)


def eager(model, x):
    with ax.no_grad():
        return model(ax.tensor(x)).numpy()


# --------------------------------------------------------------------------- #
# registry and availability
# --------------------------------------------------------------------------- #
def test_backends_listing_reports_availability_with_reasons():
    rows = {r["name"]: r for r in ax.accel.backends()}
    for name in ("eager", "jit", "compile", "export", "onnxruntime", "torch-eager", "torch-compile", "torchscript",
                 "torch-onnxrt", "tensorrt", "tf-eager", "tf-xla"):
        assert name in rows
    assert rows["eager"]["available"] and rows["compile"]["available"]
    assert rows["compile"]["modes"] == ["default", "reduce-overhead", "max-autotune"]
    for r in rows.values():
        assert r["available"] or r["reason"]  # unavailable always says why
    assert not rows["tensorrt"]["available"]  # needs torch_tensorrt and an NVIDIA GPU
    assert [r["framework"] for r in ax.accel.backends()][0] == "axyvora"  # native backends listed first


def test_missing_optional_dependency_degrades_gracefully():
    class Fancy(ax.accel.Backend):
        name = "test-fancy"
        requires = ("definitely_not_a_module_xyz",)

    ax.accel.register_backend(Fancy, replace=True)
    try:
        info = {r["name"]: r for r in ax.accel.backends()}["test-fancy"]
        assert not info["available"] and "definitely_not_a_module_xyz" in info["reason"]
        with pytest.raises(ax.accel.BackendUnavailable, match="definitely_not_a_module_xyz"):
            ax.accel.optimize(mlp(), "test-fancy")
    finally:
        accel_base._REGISTRY.pop("test-fancy", None)


def test_unknown_backend_mode_precision_and_framework_errors():
    m = mlp()
    with pytest.raises(KeyError, match="unknown backend"):
        ax.accel.optimize(m, "no-such-backend")
    with pytest.raises(ValueError, match="modes"):
        ax.accel.optimize(m, "compile", "fastest-please")
    with pytest.raises(ax.accel.BackendUnavailable, match="bfloat16"):
        ax.accel.optimize(m, "compile", precision="bf16")
    with pytest.raises(ValueError, match="example_inputs"):
        ax.accel.optimize(m, "export")
    with pytest.raises(ValueError, match="already registered"):
        ax.accel.register_backend(type("Dup", (ax.accel.Backend,), {"name": "eager"}))
    if HAS_TORCH:
        with pytest.raises(TypeError, match="runs torch models"):
            ax.accel.optimize(m, "torch-eager")


def test_parse_and_format_bytes():
    p = ax.accel.parse_bytes
    assert p(1024) == 1024 and p("1KiB") == 1024 and p("1kb") == 1000 and p("1.5GiB") == 3 * 2 ** 29
    assert p("64MB") == 64_000_000 and p(" 2 m ") == 2 * 2 ** 20
    with pytest.raises(ValueError):
        p("lots")
    assert ax.accel.format_bytes(3 * 2 ** 20) == "3.00 MiB"


# --------------------------------------------------------------------------- #
# optimize(): every native backend matches eager, at several batch sizes
# --------------------------------------------------------------------------- #
NATIVE = [("eager", "default"), ("jit", "default"), ("compile", "default"), ("compile", "reduce-overhead"),
          ("compile", "max-autotune"), ("export", "default"), ("export", "plain")]


@pytest.mark.parametrize("backend,mode", NATIVE + ([("onnxruntime", "default"), ("onnxruntime", "basic")]
                                                   if HAS_ORT else []))
def test_optimize_matches_eager(backend, mode):
    m = mlp()
    om = ax.accel.optimize(m, backend, mode, example_inputs=x_of(8))
    assert om.accuracy["ok"] and om.accuracy["max_rel"] <= 1e-4
    assert om.compile_seconds >= 0
    for b in (1, 5, 8):
        x = x_of(b, seed=b)
        y = om(ax.tensor(x))
        assert isinstance(y, ax.Tensor) and y.shape == (b, 4)  # drop-in: same output type as the model
        np.testing.assert_allclose(y.numpy(), eager(m, x), rtol=1e-4, atol=1e-5)
        np.testing.assert_allclose(om.run(x)[0], eager(m, x), rtol=1e-4, atol=1e-5)
    assert om.first_call_seconds is not None


def test_dynamic_batch_shares_one_graph_and_static_specialises():
    m = mlp()
    dyn = ax.accel.optimize(m, "compile", example_inputs=x_of(8))
    static = ax.accel.optimize(m, "compile", example_inputs=x_of(8), dynamic=False)
    for b in (1, 3, 8, 13):
        dyn(x_of(b))
        static(x_of(b))
    assert dyn.stats()["graphs"] == 1
    assert static.stats()["graphs"] == 4


def test_fp16_runs_on_a_copy_within_tolerance():
    m = mlp()
    w = m[0].weight.numpy().copy()
    om = ax.accel.optimize(m, "compile", precision="fp16", example_inputs=x_of(8))
    assert om.accuracy["ok"] and om.accuracy["tolerance"] == 1e-2
    assert m[0].weight.numpy().dtype == np.float32 and np.array_equal(m[0].weight.numpy(), w)  # untouched


def test_accuracy_check_raises_or_warns(caplog):
    class Broken(ax.accel.Backend):
        name = "test-broken"

        def build(self, model, example, **kw):
            class R(ax.accel.Runner):
                def __call__(self, *a):
                    return ax.tensor(np.zeros((a[0].shape[0], 4), np.float32))

            return R()

    ax.accel.register_backend(Broken, replace=True)
    try:
        with pytest.raises(ax.accel.AccuracyError, match="differs from eager"):
            ax.accel.optimize(mlp(), "test-broken", example_inputs=x_of(4))
        om = ax.accel.optimize(mlp(), "test-broken", example_inputs=x_of(4), check="warn")
        assert not om.accuracy["ok"] and "differs from eager" in caplog.text
    finally:
        accel_base._REGISTRY.pop("test-broken", None)


def test_auto_picks_a_measured_accurate_backend():
    om = ax.accel.optimize(mlp(), "auto", example_inputs=x_of(8), candidates=["eager", "compile", "export"])
    assert om.backend in ("eager", "compile", "export") and om.accuracy["ok"]
    assert {c["backend"] for c in om.candidates} == {"eager", "compile", "export"}
    assert all("p50_ms" in c for c in om.candidates)


def test_codegen_executor_is_bit_identical_to_the_interpreter():
    m = mlp()
    a, b = ax.compile(m), ax.compile(m, executor="codegen")
    for n in (1, 7):
        x = ax.tensor(x_of(n))
        assert np.array_equal(a(x).numpy(), b(x).numpy())
    ex = b._cache[next(iter(b._cache))][1]
    assert isinstance(ex, ax.compiler.CodegenExecutor) and "def _run(" in ex.source
    assert len(b.profile(x, runs=2).by_node) == len(ex.plan)  # profiling falls back to the interpreter
    with pytest.raises(ValueError, match="executor"):
        ax.compile(m, executor="llvm")


# --------------------------------------------------------------------------- #
# graph breaks
# --------------------------------------------------------------------------- #
class Branchy(nn.Module):
    def __init__(self):
        super().__init__()
        self.a, self.b = nn.Linear(8, 8), nn.Linear(8, 8)

    def forward(self, x):
        h = self.a(x)
        if h.sum().item() > 0:  # data-dependent branch
            h = self.b(h)
        return h


class InPlace(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = nn.Linear(8, 8)

    def forward(self, x):
        h = self.a(x)
        h.add_(1.0)
        return h


def test_explain_reports_data_dependent_branch_with_location_and_fix():
    rep = ax.accel.explain(Branchy().eval(), x_of(4, 8))
    assert rep.num_breaks == 1 and not rep.ok
    br = rep.breaks[0]
    assert br.kind == "data-dependent"
    assert "test_accel.py" in br.location and "h.sum().item()" in br.location
    assert "ax.where" in br.suggestion and "export" in br.affects
    assert "data-dependent" in rep.format() and json.dumps(rep.to_dict())


def test_explain_reports_in_place_updates_and_training_mode():
    rep = ax.accel.explain(InPlace(), x_of(2, 8))  # also left in training mode
    kinds = {b.kind: b for b in rep.breaks}
    assert "in-place" in kinds and "h.add_(1.0)" in kinds["in-place"].location
    assert kinds["training-mode"].severity == "warning"
    assert rep.num_breaks == 1


def test_clean_model_has_no_breaks_and_export_paths_are_checked():
    rep = ax.accel.explain(mlp(), x_of(4))
    assert rep.ok and rep.graph_count == 1 and rep.ops.get("Linear") == 2


def test_jit_survives_a_data_dependent_branch_but_export_does_not():
    m = Branchy().eval()
    om = ax.accel.optimize(m, "jit", example_inputs=x_of(4, 8))
    assert om.accuracy["ok"] and om.graph_breaks.num_breaks == 1
    from axyvora.jit import ConcretizationError

    with pytest.raises(ConcretizationError):
        ax.accel.optimize(m, "export", example_inputs=x_of(4, 8))


@pytest.mark.skipif(not HAS_TORCH, reason="torch not installed")
def test_torch_graph_breaks_are_explained():
    import torch

    class TB(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = torch.nn.Linear(8, 8)

        def forward(self, x):
            h = self.lin(x)
            if h.sum().item() > 0:
                h = h * 2
            return h + 1  # an op after the break on either branch, so a second graph always exists

    torch.manual_seed(0)
    rep = ax.accel.explain(TB().float(), x_of(4, 8))  # float(): another test module may change the default dtype
    assert rep.framework == "torch" and rep.num_breaks >= 1 and rep.graph_count >= 2
    assert any("torch.where" in b.suggestion or "capture_scalar_outputs" in b.suggestion for b in rep.breaks)


# --------------------------------------------------------------------------- #
# memory limits
# --------------------------------------------------------------------------- #
def big_mlp():
    ax.manual_seed(0)
    return nn.Sequential(nn.Linear(64, 512), nn.GELU(), nn.Linear(512, 512), nn.GELU(), nn.Linear(512, 8)).eval()


def test_measure_peak_sees_numpy_allocations():
    def two_buffers():
        # bound to a name, so NumPy cannot elide the temporary and write the product into it
        # (older NumPy does that for `np.ones(n) * 2`, which halves the peak)
        a = np.ones(2 ** 20, np.float32)
        return a * 2

    _, peak, retained = ax.accel.measure_peak(two_buffers)
    assert peak >= 8 * 2 ** 20 * 0.99 and retained >= 4 * 2 ** 20 * 0.99


@pytest.mark.parametrize("backend", ["eager", "compile"])
def test_memory_limit_micro_batches_and_stays_under_the_limit(backend):
    m, x = big_mlp(), x_of(2048, 64)
    free = ax.accel.optimize(m, backend, example_inputs=x)
    _, unlimited_peak, _ = ax.accel.measure_peak(free.run, x)
    fixed = model_bytes(m) + x.nbytes
    limit = int(fixed + 0.4 * unlimited_peak) + (model_bytes(m) if backend == "compile" else 0)
    om = ax.accel.optimize(m, backend, memory_limit=limit, example_inputs=x)
    rep = om.memory
    assert rep.fits and rep.measured_bytes <= limit and 1 <= rep.micro_batch < 2048 and rep.chunks >= 2
    assert om.micro_batch == rep.micro_batch
    np.testing.assert_allclose(om.run(x)[0], eager(m, x), rtol=1e-5, atol=1e-6)
    y = om(ax.tensor(x))
    assert isinstance(y, ax.Tensor) and y.shape == (2048, 8)
    _, peak, _ = ax.accel.measure_peak(om.run, x)  # independent re-measurement
    assert fixed + peak <= limit * 1.02


def test_memory_limit_that_cannot_fit_raises_with_a_breakdown():
    m, x = big_mlp(), x_of(256, 64)
    with pytest.raises(ax.accel.MemoryLimitError, match="exceed the limit"):
        ax.accel.optimize(m, "eager", memory_limit="100KB", example_inputs=x)
    if HAS_ORT:
        with pytest.raises(ax.accel.BackendUnavailable, match="memory_limit"):
            ax.accel.optimize(m, "onnxruntime", memory_limit="1GB", example_inputs=x)


def test_generous_limit_needs_no_split():
    m, x = big_mlp(), x_of(64, 64)
    om = ax.accel.optimize(m, "compile", memory_limit="1GiB", example_inputs=x)
    assert om.memory.micro_batch == 64 and om.micro_batch is None and om.memory.fits


def test_training_plan_picks_the_fastest_strategy_that_fits_and_matches_full_batch_gradients():
    ax.manual_seed(0)
    deep = nn.Sequential(*[mod for _ in range(6) for mod in (nn.Linear(128, 128), nn.GELU())], nn.Linear(128, 10))
    x = x_of(256, 128)
    y = np.random.default_rng(1).integers(0, 10, 256)

    def loss_fn(out, t):
        return F.cross_entropy(out, t)

    from axyvora.accel.memory import _CLEAR_WIN

    loose = ax.accel.plan_training_memory(deep, loss_fn, (x, y), "1GiB")
    plain, other = loose.table  # it stops after the first two strategies that fit
    assert plain["strategy"] == "plain" and plain["fits"] and other["fits"]
    # the simpler strategy is kept unless the other one is clearly faster; which one is faster
    # depends on the machine, so the test checks the rule against the plan's own measurements
    clearly_faster = other["step_ms"] < plain["step_ms"] * (1 - _CLEAR_WIN)
    assert loose.label == (other["strategy"] if clearly_faster else "plain")
    plain_total = plain["total_bytes"]
    tight = ax.accel.plan_training_memory(deep, loss_fn, (x, y), int(plain_total * 0.85))
    assert tight.label != "plain"
    chosen = next(r for r in tight.table if r["strategy"] == tight.label)
    assert chosen["fits"] and chosen["total_bytes"] <= int(plain_total * 0.85)
    assert not tight.table[0]["fits"]
    assert all(p.grad is None for p in deep.parameters())  # planning leaves no gradients behind

    # accumulated micro-batch gradients equal the full-batch gradients
    from axyvora.accel.memory import _train_step

    _train_step(deep, loss_fn, (x, y), 1, False)
    full = [p.grad.numpy().copy() for p in deep.parameters()]
    for p in deep.parameters():
        p.grad = None
    _train_step(deep, loss_fn, (x, y), 4, True)
    for g, p in zip(full, deep.parameters()):
        np.testing.assert_allclose(p.grad.numpy(), g, rtol=1e-4, atol=1e-6)
    for p in deep.parameters():
        p.grad = None
    opt = ax.optim.SGD(deep.parameters(), lr=0.1)
    first = tight.step(opt, x, y)
    for _ in range(5):
        last = tight.step(opt, x, y)
    assert last < first
    with pytest.raises(ax.accel.MemoryLimitError, match="no strategy fits"):
        ax.accel.plan_training_memory(deep, loss_fn, (x, y), "10KB")


# --------------------------------------------------------------------------- #
# benchmark harness
# --------------------------------------------------------------------------- #
def test_time_calls_and_geomean():
    st = ax.accel.time_calls(lambda: sum(range(100)), min_time=0.02, rounds=3, warmup=1)
    assert st["rounds"] == 3 and st["iters"] >= 3
    assert 0 < st["min_ms"] <= st["p50_ms"] <= st["p95_ms"] <= st["p99_ms"]
    assert st["round_std_ms"] >= 0
    assert ax.accel.geomean([1.0, 4.0]) == pytest.approx(2.0)
    assert np.isnan(ax.accel.geomean([]))


def test_benchmark_sweep_writes_results_and_skips_unavailable_backends(tmp_path):
    cfg = ax.accel.BenchConfig(models=["mlp"], backends=["eager", "compile", "ort", "tensorrt", "tf-xla"],
                               modes={"compile": ["default", "reduce-overhead"]}, batch_sizes=[1, 4],
                               precisions=["fp32", "fp16", "bf16"], rounds=2, min_time=0.02, warmup=1,
                               out_dir=str(tmp_path))
    rep = ax.accel.run_benchmark(cfg, progress=lambda msg: None)
    ok = rep.ok_rows()
    assert {(r["backend"], r["mode"]) for r in ok} >= {("eager", "default"), ("compile", "default"),
                                                      ("compile", "reduce-overhead")}
    for r in ok:
        assert r["accuracy_ok"] and r["p50_ms"] > 0 and r["throughput"] > 0 and r["compile_s"] >= 0
        assert r["p50_ms"] <= r["p95_ms"] <= r["p99_ms"]
        assert r["peak_mb"] is not None or r["backend"] == "onnxruntime"
        assert r["speedup"] is not None and r["speedup_vs_axyvora_eager"] is not None
        assert r["speedup_vs_fp32"] is not None
        if r["precision"] == "fp32":
            assert r["speedup_vs_fp32"] == pytest.approx(r["speedup"])
    eager_rows = [r for r in ok if r["backend"] == "eager"]
    assert all(r["speedup"] == pytest.approx(1.0) for r in eager_rows)
    assert {r["precision"] for r in eager_rows} == {"fp32", "fp16"}
    assert "eager/default/fp16" in rep.summary["geomean_speedup_vs_fp32"]
    skipped = {r["backend"]: r["reason"] for r in rep.rows if r["status"] == "skipped"}
    assert "torch_tensorrt" in skipped["tensorrt"] and "tensorflow" in skipped["tf-xla"]
    assert any(r["precision"] == "bf16" and "bfloat16" in (r["reason"] or "") for r in rep.rows)
    assert not rep.summary["errors"]
    assert "eager/default/fp32" in rep.summary["geomean_speedup"]
    for name in ("results.json", "results.csv", "summary.md"):
        assert (tmp_path / name).is_file()
    data = json.loads((tmp_path / "results.json").read_text())
    assert data["env"]["numpy"] == np.__version__ and data["config"]["seed"] == 0 and len(data["rows"]) == len(rep.rows)
    md = (tmp_path / "summary.md").read_text()
    assert "| compile | reduce-overhead | fp32 |" in md and "Geometric-mean speed-up" in md and "Skipped" in md
    header = (tmp_path / "results.csv").read_text().splitlines()[0].split(",")
    assert header[:6] == ["model", "framework", "backend", "mode", "precision", "batch"]


def test_benchmark_with_memory_limit_reports_micro_batches():
    spec = ax.accel.get_model("mlp")
    # weights + the compiled copy + inputs, plus room for the activations of a fraction of the batch
    limit = 2 * model_bytes(spec.build()) + spec.make_inputs(256, 0)[0].nbytes + 400_000
    cfg = ax.accel.BenchConfig(models=["mlp"], backends=["compile"], batch_sizes=[256], rounds=1, min_time=0.01,
                               warmup=0, memory_limit=str(limit), explain=False)
    row = ax.accel.run_benchmark(cfg, progress=lambda m: None).ok_rows()[0]
    assert row["micro_batch"] is not None and row["micro_batch"] < 256 and row["accuracy_ok"]


def test_bench_config_rejects_unknown_settings():
    with pytest.raises(ValueError, match="unknown benchmark settings"):
        ax.accel.BenchConfig.from_dict({"modles": ["mlp"]})


def test_custom_model_factory_and_unknown_model(tmp_path, monkeypatch):
    (tmp_path / "my_models.py").write_text(
        "import numpy as np, axyvora.nn as nn\n"
        "def make():\n"
        "    m = nn.Sequential(nn.Linear(4, 2)).eval()\n"
        "    rows = lambda batch, seed: np.random.default_rng(seed).standard_normal((batch, 4)).astype('float32')\n"
        "    return m, lambda batch, seed: (rows(batch, seed),)\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    spec = ax.accel.get_model("my_models:make")
    assert spec.make_inputs(3, 0)[0].shape == (3, 4)
    with pytest.raises(KeyError, match="built in are"):
        ax.accel.get_model("resnet50")
    assert ax.accel.get_model("resnet").name == "cnn" and ax.accel.get_model("bert").name == "transformer"


@pytest.mark.skipif(not HAS_TORCH, reason="torch not installed")
def test_torch_twins_match_and_torch_backends_run():
    import torch

    for name in ("mlp", "cnn", "transformer"):
        spec = ax.accel.get_model(name)
        am = spec.build()
        tm = spec.torch_twin(am)
        x = spec.make_inputs(3, 0)
        got = accel_base.reference_outputs(tm, x)
        ref = accel_base.reference_outputs(am, x)
        assert ax.accel.compare_outputs(got, ref)["max_rel"] < 1e-5, name
    tm = ax.accel.get_model("mlp").torch_twin(ax.accel.get_model("mlp").build())
    x = x_of(4, 256)
    for backend in ("torch-eager", "torchscript"):
        reason = ax.accel.get_backend(backend).availability("cpu")
        if reason is not None:  # TorchScript: gone from recent PyTorch, which must be reported, not crash
            assert backend == "torchscript" and not hasattr(torch.jit, "trace") and "torch.jit.trace" in reason
            with pytest.raises(ax.accel.BackendUnavailable, match="torch-compile"):
                ax.accel.optimize(tm, backend, example_inputs=x)
            continue
        om = ax.accel.optimize(tm, backend, example_inputs=x)
        assert om.accuracy["ok"] and isinstance(om(torch.from_numpy(x)), torch.Tensor)
    om = ax.accel.optimize(tm, "torch-eager", precision="bf16", example_inputs=x)
    assert om.accuracy["ok"] and om.accuracy["tolerance"] == 5e-2


@pytest.mark.slow
@pytest.mark.skipif(not HAS_TORCH, reason="torch not installed")
def test_torch_compile_dynamic_batch_does_not_recompile():
    spec = ax.accel.get_model("mlp")
    tm = spec.torch_twin(spec.build())
    try:
        om = ax.accel.optimize(tm, "torch-compile", example_inputs=spec.make_inputs(8, 0))
    except Exception as e:  # pragma: no cover - e.g. no C++ compiler for Inductor on this machine
        pytest.skip(f"torch.compile unavailable here: {e}")
    assert om.accuracy["ok"]
    graphs = om.stats()["graphs"]
    for b in (3, 16, 32):
        om.run(*spec.make_inputs(b, 1))
    assert om.stats()["graphs"] == graphs


# --------------------------------------------------------------------------- #
# command line
# --------------------------------------------------------------------------- #
def _cli(*args, cwd=None):
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([os.path.join(os.path.dirname(__file__), "..", "src"),
                                                       os.environ.get("PYTHONPATH", "")]))
    return subprocess.run([sys.executable, "-m", "axyvora.accel", *args], capture_output=True, text=True, env=env,
                          cwd=cwd, timeout=600)


def test_cli_backends_models_explain_and_bench(tmp_path):
    out = _cli("backends", "--json")
    assert out.returncode == 0, out.stderr
    assert {"eager", "compile", "tensorrt"} <= {r["name"] for r in json.loads(out.stdout)}
    out = _cli("models")
    assert out.returncode == 0 and "transformer" in out.stdout
    out = _cli("explain", "--model", "mlp")
    assert out.returncode == 0 and "0 break(s)" in out.stdout
    cfg = tmp_path / "bench.json"
    cfg.write_text(json.dumps({"backends": ["eager", "compile"], "rounds": 2}))
    out = _cli("bench", "--quick", "--config", str(cfg), "--batch", "1,4", "--min-time", "0.02", "--out",
               str(tmp_path / "res"), "--no-explain")
    assert out.returncode == 0, out.stderr
    assert "| compile | default | fp32 |" in out.stdout
    assert (tmp_path / "res" / "results.csv").is_file()
    rows = json.loads((tmp_path / "res" / "results.json").read_text())["rows"]
    assert {r["batch"] for r in rows} == {1, 4} and all(r["status"] == "ok" for r in rows)
