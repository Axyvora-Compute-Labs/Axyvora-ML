"""Benchmarks for the TensorFlow-style features: each one against the baseline it replaces or extends.

::

    python benchmarks/features.py                 # all sections, ~1-2 minutes
    python benchmarks/features.py --quick         # shorter timings (smoke run)
    python benchmarks/features.py --only tape,js --out results/features.json

Every number is measured on this machine when the script runs; ratios say more than absolute
times on a busy or throttled machine (the report prints a warning when it detects one). A
section whose dependency is missing (node, a C++ compiler) is reported as skipped, not dropped.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import tracemalloc

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)

import numpy as np  # noqa: E402
from harness import environment, measure  # noqa: E402

import axyvora as ax  # noqa: E402
import axyvora.nn as nn  # noqa: E402

MIN_TIME = 0.5


def _ms(fn, **kw):
    return measure(fn, min_time=kw.pop("min_time", MIN_TIME), **kw).median_ms


def _row(results, section, name, value, unit, note=""):
    results.append({"section": section, "metric": name, "value": value, "unit": unit, "note": note})


# --------------------------------------------------------------------------- #
def bench_tape(results):
    """GradientTape + apply_gradients vs loss.backward() + step() on an MLP training step."""
    ax.manual_seed(0)
    model = nn.Sequential(nn.Linear(256, 512), nn.ReLU(), nn.Linear(512, 512), nn.ReLU(), nn.Linear(512, 1))
    opt = ax.optim.SGD(model.parameters(), lr=1e-3)
    x, y = ax.randn(64, 256), ax.randn(64, 1)
    params = list(model.parameters())

    def classic():
        opt.zero_grad()
        ((model(x) - y) ** 2).mean().backward()
        opt.step()

    def tape():
        with ax.GradientTape() as t:
            loss = ((model(x) - y) ** 2).mean()
        opt.apply_gradients(zip(t.gradient(loss, params), params))

    a, b = _ms(classic), _ms(tape)
    _row(results, "tape", "backward_step_ms", a, "ms", "MLP 256-512-512-1, batch 64")
    _row(results, "tape", "tape_apply_gradients_ms", b, "ms", f"{b / a:.2f}x the classic step")

    xs = ax.tensor(np.random.default_rng(0).normal(size=(32, 8)))
    w = ax.tensor(np.random.default_rng(1).normal(size=(8, 4)))

    def jac():
        with ax.GradientTape() as t:
            t.watch(xs)
            out = ax.tanh(xs @ w)
        t.batch_jacobian(out, xs)

    def jacrev():
        ax.func.jacrev(lambda v: ax.tanh(v @ w))(xs)

    _row(results, "tape", "batch_jacobian_ms", _ms(jac), "ms", "(32, 4) wrt (32, 8): 4 backward passes")
    _row(results, "tape", "jacrev_full_ms", _ms(jacrev), "ms", "func.jacrev: full (32,4,32,8) Jacobian")


# --------------------------------------------------------------------------- #
def bench_ragged(results):
    """Mean of token embeddings per sequence: ragged rows vs padding + mask, forward and backward.

    Two length distributions: skewed (a few long rows, so padding is mostly waste) and uniform
    lengths 32..64 (padding wastes little), so the report shows where ragged helps and where not.
    """
    rng = np.random.default_rng(0)
    ax.manual_seed(0)
    emb = nn.Embedding(5000, 64)
    for label, lengths in (("skewed", np.minimum(rng.zipf(1.6, size=256), 512)),
                           ("uniform", rng.integers(32, 65, size=256))):
        ids = rng.integers(0, 5000, size=int(lengths.sum()))
        rt = ax.ragged.RaggedTensor.from_row_lengths(ids, lengths)
        padded = rt.to_tensor().numpy()
        mask = ax.tensor((np.arange(padded.shape[1])[None, :] < lengths[:, None]).astype(np.float32))
        pids = ax.tensor(padded)
        counts = ax.tensor(lengths.astype(np.float32)[:, None])

        def ragged(rt=rt):
            emb.zero_grad()
            ax.ragged.reduce_mean(ax.ragged.map_values(emb, rt), 1).sum().backward()

        def dense(pids=pids, mask=mask, counts=counts):
            emb.zero_grad()
            ((emb(pids) * mask[:, :, None]).sum(1) / counts).sum().backward()

        a, b = _ms(dense), _ms(ragged)
        fill = lengths.sum() / padded.size
        _row(results, "ragged", f"{label}_padded_mask_ms", a, "ms",
             f"256 rows, max len {padded.shape[1]}, {fill:.0%} of the padded tensor is real tokens")
        _row(results, "ragged", f"{label}_ragged_ms", b, "ms", f"{a / b:.2f}x faster than padding" if b < a else
             f"{b / a:.2f}x slower than padding")


# --------------------------------------------------------------------------- #
def bench_pipeline(results):
    """Pipeline.map with worker threads (I/O-like work) and batching throughput vs DataLoader."""
    from axyvora.data import DataLoader, Pipeline, TensorDataset

    def io(v):
        time.sleep(0.002)  # a read from disk or network
        return v

    n = 200
    t0 = time.perf_counter()
    sum(1 for _ in Pipeline.range(n).map(io))
    serial = time.perf_counter() - t0
    t0 = time.perf_counter()
    sum(1 for _ in Pipeline.range(n).map(io, num_parallel_calls=8))
    par = time.perf_counter() - t0
    _row(results, "pipeline", "map_serial_items_per_s", n / serial, "items/s", "2 ms of I/O per item")
    _row(results, "pipeline", "map_8_threads_items_per_s", n / par, "items/s", f"{serial / par:.1f}x the serial map")

    def cpu(v):
        a = np.random.default_rng(int(v)).normal(size=(128, 128))
        return float(np.linalg.svd(a, compute_uv=False)[0])

    t0 = time.perf_counter()
    sum(1 for _ in Pipeline.range(64).map(cpu))
    cs = time.perf_counter() - t0
    t0 = time.perf_counter()
    sum(1 for _ in Pipeline.range(64).map(cpu, num_parallel_calls=4))
    cp = time.perf_counter() - t0
    _row(results, "pipeline", "cpu_map_4_threads_speedup", cs / cp, "x",
         "128x128 SVD per item (NumPy releases the GIL in LAPACK; BLAS threads compete)")

    x = np.random.default_rng(0).normal(size=(20000, 32)).astype(np.float32)
    y = np.arange(20000)
    p = Pipeline.from_tensor_slices((x, y)).batch(128)
    dl = DataLoader(TensorDataset(x, y), batch_size=128)
    a = _ms(lambda: sum(1 for _ in p), min_time=1.0)
    b = _ms(lambda: sum(1 for _ in dl), min_time=1.0)
    _row(results, "pipeline", "pipeline_batch_epoch_ms", a, "ms", "20k x 32 float32, batch 128")
    _row(results, "pipeline", "dataloader_epoch_ms", b, "ms", f"Pipeline is {b / a:.2f}x the DataLoader's speed")


# --------------------------------------------------------------------------- #
def bench_text(results):
    """TextVectorization: adapt and transform throughput."""
    rng = np.random.default_rng(0)
    words = [f"w{i}" for i in range(5000)]
    texts = [" ".join(rng.choice(words, size=rng.integers(5, 40))) + "." for _ in range(5000)]
    vec = ax.nn.preprocessing.TextVectorization(max_tokens=2000, output_sequence_length=32)
    t0 = time.perf_counter()
    vec.adapt(texts)
    adapt = time.perf_counter() - t0
    tf = _ms(lambda: vec(texts[:1000]))
    _row(results, "text", "adapt_docs_per_s", len(texts) / adapt, "docs/s", "~22 words per document")
    _row(results, "text", "vectorize_docs_per_s", 1000 / (tf / 1e3), "docs/s", "int ids, padded to 32")


# --------------------------------------------------------------------------- #
class _Branches(nn.Module):
    def __init__(self, d=256, width=2048, n=6):
        super().__init__()
        self.up = nn.ModuleList([nn.Linear(d, width) for _ in range(n)])
        self.down = nn.ModuleList([nn.Linear(width, d) for _ in range(n)])

    def forward(self, x):
        hs = [ax.relu(u(x)) for u in self.up]
        out = x
        for h, d in zip(hs, self.down):
            out = out + d(h)
        return out


def bench_schedule(results):
    """compile(schedule="memory"): simulated and measured (tracemalloc) peak, and time per call."""
    ax.manual_seed(0)
    model = _Branches().eval()
    x = ax.randn(256, 256)
    plain, sched = ax.compile(model), ax.compile(model, schedule="memory")
    plain(x), sched(x)
    rep = sched.report["schedule"]
    peaks = {}
    for name, cm in (("default", plain), ("memory", sched)):
        tracemalloc.start()
        cm(x)
        peaks[name] = tracemalloc.get_traced_memory()[1] / 2 ** 20
        tracemalloc.stop()
    mib = 1 / 2 ** 20
    _row(results, "schedule", "simulated_peak_default_mb", rep["peak_before"] * mib, "MiB", "6 branches, d=256, w=2048")
    _row(results, "schedule", "simulated_peak_memory_mb", rep["peak_after"] * mib, "MiB")
    _row(results, "schedule", "measured_peak_default_mb", peaks["default"], "MiB", "tracemalloc, one call")
    _row(results, "schedule", "measured_peak_memory_mb", peaks["memory"], "MiB")
    a, b = _ms(lambda: plain(x)), _ms(lambda: sched(x))
    _row(results, "schedule", "time_default_ms", a, "ms")
    _row(results, "schedule", "time_memory_ms", b, "ms", f"{b / a:.2f}x the default order's time")


# --------------------------------------------------------------------------- #
def bench_checkpoint(results):
    """save_sharded / load_sharded (single process) vs ax.save / ax.load of the state dict."""
    from axyvora.distributed import load_sharded, save_sharded

    ax.manual_seed(0)
    model = nn.Sequential(*[nn.Linear(1024, 1024) for _ in range(12)])  # ~50 MB of float32
    mb = sum(p.numel() for p in model.parameters()) * 4 / 2 ** 20
    with tempfile.TemporaryDirectory() as d:
        t_save = _ms(lambda: save_sharded(os.path.join(d, "ckpt"), model), min_time=1.0, min_iters=3)
        t_load = _ms(lambda: load_sharded(os.path.join(d, "ckpt"), model), min_time=1.0, min_iters=3)
        path = os.path.join(d, "full.axt")
        b_save = _ms(lambda: ax.save(model.state_dict(), path), min_time=1.0, min_iters=3)
        b_load = _ms(lambda: model.load_state_dict(ax.load(path)), min_time=1.0, min_iters=3)
    _row(results, "checkpoint", "sharded_save_mb_per_s", mb / (t_save / 1e3), "MB/s", f"{mb:.0f} MB, 1 rank")
    _row(results, "checkpoint", "sharded_load_mb_per_s", mb / (t_load / 1e3), "MB/s")
    _row(results, "checkpoint", "ax_save_mb_per_s", mb / (b_save / 1e3), "MB/s", "ax.save(state_dict)")
    _row(results, "checkpoint", "ax_load_mb_per_s", mb / (b_load / 1e3), "MB/s", "ax.load + load_state_dict")


# --------------------------------------------------------------------------- #
JS_TIMER = """
import { pathToFileURL } from "node:url";
const mod = await import(pathToFileURL(process.argv[2]).href);
const batch = Number(process.argv[3]), iters = Number(process.argv[4]);
const x = new Float32Array(batch * mod.INPUT_SIZE).map((_, i) => Math.sin(i));
for (let i = 0; i < 200; i++) mod.predict(x);
const t0 = process.hrtime.bigint();
for (let i = 0; i < iters; i++) mod.predict(x);
console.log(Number(process.hrtime.bigint() - t0) / 1e3 / iters);
"""


def _js_models():
    ax.manual_seed(0)
    mlp = nn.Sequential(nn.Linear(64, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 10))
    cnn = nn.Sequential(nn.Conv2d(1, 8, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(8, 16, 3, padding=1),
                        nn.ReLU(), nn.MaxPool2d(2), nn.Flatten(), nn.Linear(16 * 7 * 7, 10))
    return [("mlp", "64-256-256-10 MLP", mlp.eval(), (64,), ((1, 20000), (64, 300))),
            ("cnn", "MNIST-size CNN: 2x (3x3 conv, ReLU, 2x2 max pool), dense", cnn.eval(), (1, 28, 28),
             ((1, 2000), (32, 100)))]


def bench_js(results):
    """deploy.to_javascript in Node vs NumPy (InferenceSession), for an MLP and a small CNN."""
    node = shutil.which("node")
    if node is None:
        _row(results, "js", "skipped", None, "", "node is not installed")
        return
    with tempfile.TemporaryDirectory() as d:
        timer = os.path.join(d, "timer.mjs")
        with open(timer, "w") as f:
            f.write(JS_TIMER)
        for key, desc, model, shape, runs in _js_models():
            mod = os.path.join(d, f"{key}.mjs")
            ax.deploy.to_javascript(model, np.zeros((1,) + shape, np.float32), mod)
            sess = ax.export(model, np.zeros((1,) + shape, np.float32), dynamic_batch=True).session()
            for batch, iters in runs:
                if MIN_TIME < 0.5:  # --quick
                    iters = max(10, iters // 10)
                out = subprocess.run([node, timer, mod, str(batch), str(iters)], capture_output=True, text=True,
                                     timeout=600)
                js_us = float(out.stdout.strip())
                size = batch * int(np.prod(shape))
                xb = np.sin(np.arange(size, dtype=np.float32)).reshape((batch,) + shape)
                np_us = _ms(lambda xb=xb, sess=sess: sess.run(xb)) * 1e3
                _row(results, "js", f"{key}_node_batch{batch}_us", js_us, "us", f"{desc}, float32 weights")
                _row(results, "js", f"{key}_numpy_session_batch{batch}_us", np_us, "us",
                     f"JS is {np_us / js_us:.2f}x NumPy's speed" if js_us else "")


JS_CLIENT_TIMER = """
import { pathToFileURL } from "node:url";
const [mod, url, batchArg, itersArg] = process.argv.slice(2);
const { ModelClient, tensor } = await import(pathToFileURL(mod).href);
const batch = Number(batchArg), iters = Number(itersArg);
const client = new ModelClient(url);
const flat = new Float32Array(batch * 784).map((_, i) => Math.sin(i));
const rows = Array.from({ length: batch }, (_, b) => Array.from(flat.subarray(b * 784, (b + 1) * 784)));
const input = tensor(flat, [batch, 784]);
async function median(call) {
  for (let i = 0; i < Math.max(3, iters / 10); i++) await call();
  const times = [];
  for (let i = 0; i < iters; i++) {
    const t0 = performance.now();
    await call();
    times.push(performance.now() - t0);
  }
  return times.sort((a, b) => a - b)[times.length >> 1];
}
const predict = await median(() => client.predict("mlp", rows));
const infer = await median(() => client.infer("mlp", input));
console.log(JSON.stringify({ predict, infer }));
"""


def bench_js_client(results):
    """serving.javascript_client in Node against a local ModelServer: JSON predict() vs binary infer(),
    with the Python ModelClient (JSON) as the reference. Sequential requests, median per request."""
    node = shutil.which("node")
    if node is None:
        _row(results, "js_client", "skipped", None, "", "node is not installed")
        return
    from axyvora.serving import ModelClient, ModelServer, javascript_client

    ax.manual_seed(0)
    model = nn.Sequential(nn.Linear(784, 256), nn.ReLU(), nn.Linear(256, 10)).eval()
    sess = ax.export(model, np.zeros((1, 784), np.float32), dynamic_batch=True).session()
    # batch_timeout_ms=0: no micro-batching wait, so the numbers are the protocol's and the client's cost
    with tempfile.TemporaryDirectory() as d, ModelServer({"mlp": sess}, port=0, batch_timeout_ms=0,
                                                         access_log=False) as server:
        mod, timer = os.path.join(d, "client.mjs"), os.path.join(d, "timer.mjs")
        javascript_client(mod)
        with open(timer, "w") as f:
            f.write(JS_CLIENT_TIMER)
        py = ModelClient(server.url)
        for batch, iters in ((1, 300), (64, 60)):
            if MIN_TIME < 0.5:  # --quick
                iters = max(10, iters // 10)
            out = subprocess.run([node, timer, mod, server.url, str(batch), str(iters)], capture_output=True,
                                 text=True, timeout=600)
            if out.returncode != 0:
                raise RuntimeError(out.stderr.strip()[-500:])
            js = json.loads(out.stdout)
            x = np.sin(np.arange(batch * 784, dtype=np.float32)).reshape(batch, 784)
            py_ms = _ms(lambda x=x: py.predict("mlp", x))
            note = f"MLP 784-256-10, batch {batch}, one request at a time"
            _row(results, "js_client", f"node_predict_json_batch{batch}_ms", js["predict"], "ms", note)
            _row(results, "js_client", f"node_infer_binary_batch{batch}_ms", js["infer"], "ms",
                 f"binary is {js['predict'] / js['infer']:.2f}x faster than JSON from Node" if js["infer"] else "")
            _row(results, "js_client", f"python_predict_json_batch{batch}_ms", py_ms, "ms",
                 "the Python ModelClient, for reference")


# --------------------------------------------------------------------------- #
SWISH = """
void forward(const scalar_t* x, scalar_t* y, int64_t n) {
    for (int64_t i = 0; i < n; ++i) y[i] = x[i] / (1 + std::exp(-x[i]));
}
"""


def bench_cpp(results):
    """library.cpp_op (swish, 1M floats) vs the same expression in NumPy and the built-in ax.silu."""
    from axyvora.library import cpp_op, find_cxx

    if find_cxx() is None:
        _row(results, "cpp", "skipped", None, "", "no C++ compiler")
        return
    with tempfile.TemporaryDirectory() as d:
        t0 = time.perf_counter()
        op = cpp_op("bench::swish", SWISH, cache_dir=d)
        compile_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        cpp_op("bench::swish", SWISH, cache_dir=d)
        cached_ms = (time.perf_counter() - t0) * 1e3
        native = None
        for flag in ("-march=native", "-mcpu=native"):  # x86 / most compilers, then Apple clang on arm64
            try:
                native = cpp_op("bench::swish_native", SWISH, cache_dir=d, flags=(flag,))
                break
            except Exception:  # noqa: BLE001 - the compiler does not take this flag
                continue
        x = np.random.default_rng(0).normal(size=1 << 20).astype(np.float32)
        xt = ax.tensor(x)
        a = _ms(lambda: x / (1 + np.exp(-x)))
        b = _ms(lambda: op(xt))
        c = _ms(lambda: native(xt)) if native is not None else None
        s = _ms(lambda: nn.functional.silu(xt))
    _row(results, "cpp", "first_compile_s", compile_s, "s", "float32 + float64 builds")
    _row(results, "cpp", "cached_load_ms", cached_ms, "ms", "same source: loaded from the cache")
    _row(results, "cpp", "numpy_expression_ms", a, "ms", "x / (1 + exp(-x)), 1M float32")
    _row(results, "cpp", "cpp_op_O3_ms", b, "ms", f"{a / b:.2f}x NumPy's speed")
    _row(results, "cpp", "cpp_op_native_ms", c, "ms", f"{a / c:.2f}x NumPy's speed (-march/-mcpu=native)" if c
         else "the compiler takes neither -march=native nor -mcpu=native")
    _row(results, "cpp", "builtin_silu_ms", s, "ms", "nn.functional.silu")


CPP_TIMER = """
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include "model.hpp"
int main(int argc, char** argv) {
  const std::size_t batch = std::strtoul(argv[1], nullptr, 10);
  const int iters = std::atoi(argv[2]);
  std::vector<float> x(batch * model::INPUT_SIZE), y(batch * model::OUTPUT_SIZE);
  for (std::size_t i = 0; i < x.size(); ++i) x[i] = std::sin(static_cast<float>(i));
  model::Session s;
  for (int i = 0; i < std::max(20, iters / 10); ++i) s.run(x.data(), batch, y.data());
  std::vector<double> rounds;
  for (int r = 0; r < 5; ++r) {
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) s.run(x.data(), batch, y.data());
    rounds.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters);
  }
  std::sort(rounds.begin(), rounds.end());
  std::printf("%.3f\\n", rounds[2]);
}
"""


def bench_cpp_export(results):
    """deploy.to_cpp (the generated header, -O2) vs NumPy (InferenceSession), for the JS section's MLP and CNN.
    Also the header's size and its compile time."""
    from axyvora.library import find_cxx

    cxx = find_cxx()
    if cxx is None:
        _row(results, "cpp_export", "skipped", None, "", "no C++ compiler")
        return
    exe = "timer.exe" if os.name == "nt" else "timer"
    with tempfile.TemporaryDirectory() as d:
        with open(os.path.join(d, "timer.cpp"), "w") as f:
            f.write(CPP_TIMER)
        for key, desc, model, shape, runs in _js_models():
            for quantize in (None, "int8"):
                tag = key + ("_int8" if quantize else "")
                src = ax.deploy.to_cpp(model, np.zeros((1,) + shape, np.float32), os.path.join(d, "model.hpp"),
                                       quantize=quantize)
                t0 = time.perf_counter()
                proc = subprocess.run(cxx.split() + ["-std=c++17", "-O2", "timer.cpp", "-o", exe], cwd=d,
                                      capture_output=True, text=True, timeout=900)
                build_s = time.perf_counter() - t0
                if proc.returncode != 0:
                    raise RuntimeError(proc.stderr[-2000:])
                _row(results, "cpp_export", f"{tag}_header_kb", len(src.encode()) / 1024, "KB",
                     f"{desc}{', int8 weights' if quantize else ''}")
                _row(results, "cpp_export", f"{tag}_compile_s", build_s, "s", f"{cxx} -O2, header + timer")
                sess = ax.export(model, np.zeros((1,) + shape, np.float32), dynamic_batch=True).session()
                for batch, iters in runs:
                    iters = max(10, iters // 10) if MIN_TIME < 0.5 else iters  # --quick
                    out = subprocess.run([os.path.join(d, exe), str(batch), str(iters)], capture_output=True,
                                         text=True, timeout=600)
                    cpp_us = float(out.stdout.strip())
                    msg = ""
                    if quantize is None:
                        size = batch * int(np.prod(shape))
                        xb = np.sin(np.arange(size, dtype=np.float32)).reshape((batch,) + shape)
                        np_us = _ms(lambda xb=xb, sess=sess: sess.run(xb)) * 1e3
                        _row(results, "cpp_export", f"{key}_numpy_session_batch{batch}_us", np_us, "us")
                        msg = f"{np_us / cpp_us:.2f}x NumPy's speed"
                    _row(results, "cpp_export", f"{tag}_cpp_batch{batch}_us", cpp_us, "us", msg)


# --------------------------------------------------------------------------- #
def bench_module_call(results):
    """Module.__call__ overhead: the functional-API hook unset (normal) vs set; Model vs Sequential."""
    from axyvora.nn.modules import module as _module

    lin = nn.Linear(4, 4)
    x = ax.randn(1, 4)
    loop = 2000
    plain = _ms(lambda: [lin(x) for _ in range(loop)]) / loop * 1e3
    prev = _module._symbolic_hook
    _module._symbolic_hook = (lambda a, k: False, None)  # a building session elsewhere: the check runs
    try:
        hooked = _ms(lambda: [lin(x) for _ in range(loop)]) / loop * 1e3
    finally:
        _module._symbolic_hook = prev
    _row(results, "module", "linear_call_us", plain, "us", "nn.Linear(4, 4) on (1, 4), hook unset")
    _row(results, "module", "linear_call_hook_set_us", hooked, "us", f"+{hooked - plain:.2f} us per call")

    ax.manual_seed(0)
    inp = nn.Input((64,))
    out = nn.Linear(128, 10)(nn.ReLU()(nn.Linear(64, 128)(inp)))
    functional = nn.Model(inp, out)
    seq = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 10))
    xb = ax.randn(8, 64)
    a, b = _ms(lambda: seq(xb)), _ms(lambda: functional(xb))
    _row(results, "module", "sequential_forward_us", a * 1e3, "us", "64-128-10 MLP, batch 8")
    _row(results, "module", "functional_model_forward_us", b * 1e3, "us", f"{b / a:.2f}x Sequential's time")


# --------------------------------------------------------------------------- #
def bench_dashboard(results):
    """Dashboard metrics API on a run with 200k logged values: first read vs an incremental poll."""
    import urllib.request

    from axyvora.tracking import Tracker, serve_dashboard

    with tempfile.TemporaryDirectory() as d:
        run = Tracker(d).start_run("bench")
        for i in range(200_000):
            run.log_metric("loss", 1.0 / (i + 1), i)
        srv = serve_dashboard(d, port=0, block=False)
        try:
            rid = json.load(urllib.request.urlopen(srv.url + "api/runs"))["runs"][0]["id"]

            def full():
                offset, more = 0, True
                while more:
                    r = json.load(urllib.request.urlopen(f"{srv.url}api/metrics?run={rid}&offset={offset}"))
                    offset, more = r["offset"], r["more"]
                return offset

            end = full()
            t_full = _ms(full, min_time=1.0, min_iters=3)
            for i in range(10):
                run.log_metric("loss", 0.1, 200_000 + i)
            t_inc = _ms(lambda: urllib.request.urlopen(f"{srv.url}api/metrics?run={rid}&offset={end}").read())
        finally:
            srv.shutdown()
            run.end()
    _row(results, "dashboard", "first_read_ms", t_full, "ms", "200k metric lines (~13 MB), all chunks")
    _row(results, "dashboard", "incremental_poll_ms", t_inc, "ms", "10 new lines since the last offset")


def _pp_model(width, depth):
    ax.manual_seed(0)
    return nn.Sequential(*[m for _ in range(depth) for m in (nn.Linear(width, width), nn.GELU())],
                         nn.Linear(width, 10))


def _pp_batch(width, batch):
    rng = np.random.default_rng(0)
    return rng.normal(size=(batch, width)).astype(np.float32), rng.integers(0, 10, batch)


def _pp_worker(schedule, micro_batches, steps, width, depth, batch):
    """One rank of a pipelined training run: median step time, then one step under tracemalloc."""
    from axyvora.distributed import pipeline_parallel as pp

    x, y = _pp_batch(width, batch)
    pipe = pp.parallelize(_pp_model(width, depth), micro_batches=micro_batches,
                          loss_fn=nn.functional.cross_entropy, schedule=schedule)
    opt = ax.optim.SGD(pipe.parameters(), lr=1e-3)
    for _ in range(2):
        pipe.train_step(x, y, optimizer=opt)
    times = []
    for _ in range(steps):
        t0 = time.perf_counter()
        pipe.train_step(x, y, optimizer=opt)
        times.append(time.perf_counter() - t0)
    stats = dict(pipe.last_stats)
    _, peak, _ = ax.accel.measure_peak(pipe.train_step, x, y, optimizer=opt)
    return {"step_s": float(np.median(times)), "peak": peak, "params": sum(p.data.nbytes for p in pipe.parameters()),
            "wait_s": stats["wait_s"], "step_last_s": stats["step_s"]}


def bench_pipeline_parallel(results):
    """Pipeline parallelism on one machine: 1F1B and GPipe over 2 and 4 processes vs one process."""
    from axyvora.distributed import launch
    from axyvora.distributed import pipeline_parallel as pp

    width, depth, batch, mb = 1024, 8, 256, 8
    steps = 3 if MIN_TIME < 0.5 else 8
    desc = f"{depth} x Linear({width}) + GELU, batch {batch}"
    x, y = _pp_batch(width, batch)

    def single(micro_batches):
        model = _pp_model(width, depth)
        opt = ax.optim.SGD(model.parameters(), lr=1e-3)
        pipe = pp.PipelineParallel(model, micro_batches=micro_batches, loss_fn=nn.functional.cross_entropy)
        for _ in range(2):
            pipe.train_step(x, y, optimizer=opt)
        times = []
        for _ in range(steps):
            t0 = time.perf_counter()
            pipe.train_step(x, y, optimizer=opt)
            times.append(time.perf_counter() - t0)
        _, peak, _ = ax.accel.measure_peak(pipe.train_step, x, y, optimizer=opt)
        return float(np.median(times)), peak, sum(p.data.nbytes for p in model.parameters())

    base_s, base_peak, base_params = single(1)
    _row(results, "pipeline_parallel", "one_process_step_ms", base_s * 1e3, "ms", f"{desc}, all BLAS threads")
    _row(results, "pipeline_parallel", "one_process_peak_mb", base_peak / 2 ** 20, "MiB",
         f"traced allocations during a step; parameters {base_params / 2 ** 20:.1f} MiB")
    mb_s, _, _ = single(mb)
    _row(results, "pipeline_parallel", "micro_batched_one_process_step_ms", mb_s * 1e3, "ms",
         f"{mb} micro-batches, no pipeline: {mb_s / base_s:.2f}x (the cost of smaller matrix products)")
    threads = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
    saved = {k: os.environ.get(k) for k in threads}
    try:
        # fewer micro-batches: a larger bubble, but larger (more efficient) matrix products
        for schedule, n, m in (("1f1b", 2, mb), ("1f1b", 4, mb), ("gpipe", 4, mb), ("1f1b", 4, 2)):
            for k in threads:  # the ranks share the machine's cores
                os.environ[k] = str(max(1, (os.cpu_count() or n) // n))
            ranks = launch(_pp_worker, n, args=(schedule, m, steps, width, depth, batch), timeout=600)
            step = max(r["step_s"] for r in ranks)
            name = f"{schedule}_{n}_stages_{m}_micro"
            _row(results, "pipeline_parallel", f"{name}_step_ms", step * 1e3, "ms",
                 f"{m} micro-batches, {os.environ['OMP_NUM_THREADS']} BLAS threads per rank: "
                 f"{base_s / step:.2f}x the one-process speed")
            _row(results, "pipeline_parallel", f"{name}_max_rank_peak_mb", max(r["peak"] for r in ranks) / 2 ** 20,
                 "MiB", f"largest per-rank parameters {max(r['params'] for r in ranks) / 2 ** 20:.1f} MiB; "
                 f"rank 0 waited {ranks[0]['wait_s'] / ranks[0]['step_last_s']:.0%} of a step "
                 f"(bubble in theory {(n - 1) / (m + n - 1):.0%})")
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


# --------------------------------------------------------------------------- #
def bench_numeric(results):
    """axyvora.numeric: what the automatic choice gives over plain NumPy, and what dispatch costs.

    ``benchmarks/numeric.py`` has every backend and category; these are the headline rows. Each
    pair is timed in alternation (three rounds, median of each side), so a slow spell of the
    machine hits both sides. The note names the backend that ran: on a core-only install that is
    NumPy, with a ratio near 1."""
    import axyvora.numeric as nx

    rng = np.random.default_rng(0)

    def ran(fn):
        fn()
        return nx.last_dispatch().backend

    def pair(ref, fn, **kw):
        a, b = [], []
        for _ in range(3):
            a.append(_ms(ref, min_time=MIN_TIME / 3, **kw))
            b.append(_ms(fn, min_time=MIN_TIME / 3, **kw))
        return float(np.median(a)), float(np.median(b))

    small = rng.standard_normal(16)
    plain, routed = pair(lambda: np.nanmean(small), lambda: nx.nanmean(small, backend="numpy"))
    chosen = ran(lambda: nx.nanmean(small))
    _, auto = pair(lambda: np.nanmean(small), lambda: nx.nanmean(small))
    _row(results, "numeric", "dispatch_overhead_us", (routed - plain) * 1e3, "us",
         f"nanmean of 16 values: np.nanmean {plain * 1e3:.1f} us, nx.nanmean(backend='numpy') "
         f"{routed * 1e3:.1f} us, automatic ({chosen}) {auto * 1e3:.1f} us")

    a, b = rng.standard_normal(2**20), rng.standard_normal(2**20)
    expr = "a * b + sin(a) ** 2 - 0.5 * exp(-b * b)"
    chosen = ran(lambda: nx.evaluate(expr, a=a, b=b))
    ref, t = pair(lambda: a * b + np.sin(a) ** 2 - 0.5 * np.exp(-b * b), lambda: nx.evaluate(expr, a=a, b=b))
    _row(results, "numeric", "evaluate_2^20_ms", t, "ms",
         f"{chosen}: {ref / t:.2f}x the NumPy expression ({ref:.2f} ms)")

    x = rng.standard_normal((4, 2**16))
    chosen = ran(lambda: nx.move_mean(x, 20, axis=1))
    ref, t = pair(lambda: nx.move_mean(x, 20, axis=1, backend="numpy"), lambda: nx.move_mean(x, 20, axis=1),
                  min_iters=2)
    _row(results, "numeric", "move_mean_w20_4x2^16_ms", t, "ms",
         f"{chosen}: {ref / t:.1f}x the exact NumPy reference ({ref:.1f} ms)")

    x = rng.standard_normal((1024, 1024))
    chosen = ran(lambda: nx.fft(x))
    ref, t = pair(lambda: np.fft.fft(x), lambda: nx.fft(x))
    _row(results, "numeric", "fft_1024x1024_ms", t, "ms", f"{chosen}: {ref / t:.2f}x np.fft.fft ({ref:.2f} ms)")

    x = rng.standard_normal(2**22)
    chosen = ran(lambda: nx.nanstd(x))
    if "numba" in nx.backends(available=True):
        nx.nanstd(x, backend="numba")  # compile outside the timing
        ref, t = pair(lambda: nx.nanstd(x), lambda: nx.nanstd(x, backend="numba"))
        _row(results, "numeric", "nanstd_2^22_numba_ms", t, "ms",
             f"{ref / t:.2f}x the automatic choice ({chosen}, {ref:.2f} ms); Numba is opt-in: it compiles")
    else:
        _row(results, "numeric", "nanstd_2^22_numba_ms", None, "ms", "skipped: Numba is not installed")


def bench_dropout(results):
    """Dropout as one pre-scaled 16-bit random mask op vs a 0/1 float64-drawn mask and two multiplies.

    The reference is the formulation dropout used before (``bernoulli_like`` and a separate rescale),
    written with public ops. Both sides run forward and backward on an attention-sized activation and,
    for the end-to-end row, a 12-layer d=64 Transformer encoder with its default dropout of 0.1. Pairs are
    timed in alternation (three rounds, median of each side)."""
    import axyvora.nn.functional as F

    def pair(ref, fn):
        a, b = [], []
        for _ in range(3):
            a.append(_ms(ref, min_time=MIN_TIME / 3))
            b.append(_ms(fn, min_time=MIN_TIME / 3))
        return float(np.median(a)), float(np.median(b))

    rng = np.random.default_rng(0)
    x = ax.tensor(rng.standard_normal((16, 4, 32, 32)).astype(np.float32), requires_grad=True)

    def old(v, p=0.1):
        return v * ax.bernoulli_like(v, 1.0 - p) * (1.0 / (1.0 - p))

    def run(fn):
        x.grad = None
        fn(x).sum().backward()

    ref, t = pair(lambda: run(old), lambda: run(lambda v: F.dropout(v, 0.1)))
    _row(results, "dropout", "dropout_fwd_bwd_16x4x32x32_ms", t, "ms",
         f"{ref / t:.2f}x faster than mask + two multiplies ({ref:.2f} ms)")

    ax.manual_seed(0)
    model = nn.TransformerEncoder(nn.TransformerEncoderLayer(64, 4, 128, batch_first=True), 12)
    xs = ax.tensor(rng.standard_normal((16, 32, 64)).astype(np.float32))
    fused = F.dropout  # layers call F.dropout through the module, so swapping it swaps every dropout

    def step():
        model.zero_grad()
        (model(xs) ** 2).mean().backward()

    def step_old():
        F.dropout = lambda v, p=0.5, training=True, key=None: v if not training or p == 0 else old(v, p)
        try:
            step()
        finally:
            F.dropout = fused

    ref, t = pair(step_old, step)
    _row(results, "dropout", "transformer12_d64_train_step_ms", t, "ms",
         f"{ref / t:.2f}x faster ({ref:.1f} ms with the previous dropout); batch 16x32, dropout 0.1")


def bench_jit(results):
    """A Transformer training step, eager autograd vs ``ax.jit(ax.func.value_and_grad(loss))``.

    Both sides compute the loss and every parameter's gradient for a 12-layer d=64 encoder in training
    mode (dropout 0.1, drawn again on every call). The jitted step replays the traced graph, without the
    Python model code or the autograd bookkeeping. Pairs are timed in alternation (three rounds, median
    of each side)."""
    rng = np.random.default_rng(0)
    ax.manual_seed(0)
    model = nn.TransformerEncoder(nn.TransformerEncoderLayer(64, 4, 128, batch_first=True), 12)
    xs = ax.tensor(rng.standard_normal((16, 32, 64)).astype(np.float32))
    params = {k: v.detach() for k, v in model.named_parameters()}

    def eager():
        model.zero_grad()
        (model(xs) ** 2).mean().backward()

    def loss(p, x):
        return (ax.func.functional_call(model, p, (x,)) ** 2).mean()

    step = ax.jit(ax.func.value_and_grad(loss))
    t0 = time.perf_counter()
    step(params, xs)
    trace_ms = (time.perf_counter() - t0) * 1e3
    a, b = [], []
    for _ in range(3):
        a.append(_ms(eager))
        b.append(_ms(lambda: step(params, xs)))
    ref, t = float(np.median(a)), float(np.median(b))
    _row(results, "jit", "transformer12_d64_train_step_jit_ms", t, "ms",
         f"{ref / t:.2f}x faster than eager ({ref:.1f} ms); the first call traces in {trace_ms:.0f} ms")


def bench_audit(results):
    """``axyvora.audit`` on a 16.8M-parameter state dict (16 tensors of 1024x1024 float32), against the NumPy
    lines a reviewer would write: float64 mean, std, min, max and zero count per tensor, and each tensor's
    relative change. ``stats`` computes more (findings, histograms, int8 error, SHA-256) and streams each
    tensor in chunks; the memory figures are tracemalloc peaks above the weights. Then a decompile round trip
    of an exported 2-layer Transformer encoder: ``.axm`` to ``model.py``, checked to compute exactly what the
    file does, and compiled back."""
    from axyvora import audit

    rng = np.random.default_rng(0)
    a = {f"layers.{i}.weight": rng.standard_normal((1024, 1024)).astype(np.float32) for i in range(16)}
    b = {k: v + (1e-3 * rng.standard_normal(v.shape)).astype(np.float32) for k, v in a.items()}

    def numpy_stats():
        return {k: (v.mean(dtype=np.float64), v.std(dtype=np.float64), v.min(), v.max(), int((v == 0).sum()))
                for k, v in a.items()}

    def numpy_diff():
        return {k: float(np.linalg.norm(b[k] - v) / np.linalg.norm(v)) for k, v in a.items()}

    def peak_mib(fn):
        tracemalloc.start()
        fn()
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        return peak / 2**20

    ref = numpy_stats()
    rep = audit.stats(a)
    err = max(max(abs(t.mean - ref[t.name][0]) / abs(ref[t.name][0]), abs(t.std - ref[t.name][1]) / ref[t.name][1])
              for t in rep.tensors)
    t_np, t_ax = _ms(numpy_stats), _ms(lambda: audit.stats(a))
    m_np, m_ax = peak_mib(numpy_stats), peak_mib(lambda: audit.stats(a))
    _row(results, "audit", "stats_16.8M_params_ms", t_ax, "ms",
         f"NumPy per-tensor mean/std/min/max/zeros: {t_np:.0f} ms ({t_ax / t_np:.1f}x the time for findings, "
         f"histograms, int8 error and hashes too); peak memory {m_ax:.0f} MiB vs {m_np:.0f} MiB; mean and std "
         f"match NumPy float64 to {err:.0e} (relative)")
    d_np, d_ax = _ms(numpy_diff), _ms(lambda: audit.diff(a, b))
    _row(results, "audit", "diff_16.8M_params_ms", d_ax, "ms",
         f"NumPy relative change per tensor: {d_np:.0f} ms ({d_ax / d_np:.1f}x; also max change, changed share "
         f"and added/removed/reshaped tensors)")

    ax.manual_seed(0)
    model = nn.TransformerEncoder(nn.TransformerEncoderLayer(64, 4, 128, batch_first=True), 2).eval()
    x = ax.tensor(rng.standard_normal((2, 16, 64)).astype(np.float32))
    tmp = tempfile.mkdtemp(prefix="axyvora-bench-audit-")
    try:
        path = os.path.join(tmp, "enc.axm")
        prog = ax.export(model, x, path, dynamic_batch=True)
        t0 = time.perf_counter()
        src = audit.decompile(path, os.path.join(tmp, "src"))
        t_dec = (time.perf_counter() - t0) * 1e3
        check = src.check()
        t0 = time.perf_counter()
        again = audit.compile_model(os.path.join(tmp, "src", "model.py"), os.path.join(tmp, "enc2.axm"))
        t_comp = (time.perf_counter() - t0) * 1e3
        same = ax.InferenceSession(again).run(x.numpy())
        diff_rt = float(np.abs(same - ax.InferenceSession(prog).run(x.numpy())).max())
        _row(results, "audit", "decompile_transformer2_ms", t_dec, "ms",
             f"{len(prog.graph.nodes)} operations, checked: max |difference| {check['max_abs_diff']:.1e}; compiled "
             f"back in {t_comp:.0f} ms, output difference after the round trip {diff_rt:.1e}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def bench_quantum(results):
    """Value and gradient of all weights of a two-layer strongly entangling circuit with ``<Z>`` on every qubit.

    With PennyLane installed, the same circuit runs there too (``lightning.qubit``, compiled C++, adjoint
    method, and ``default.qubit`` with backpropagation), in alternation, after checking that the gradients
    agree. Batches are what training uses: one input encoding per sample, shared weights."""
    from axyvora.quantum import Circuit, Param, Z, angle_encoding, strongly_entangling

    try:
        import pennylane as qml
        from pennylane import numpy as pnp
    except ImportError:
        qml = None
    rng = np.random.default_rng(0)
    for n, batch in ((4, 1), (4, 32), (8, 1), (8, 32), (12, 1), (12, 8), (16, 1), (20, 1)):
        x, w = rng.normal(size=(batch, n)), rng.normal(size=(2, n, 3))
        qc = strongly_entangling(angle_encoding(Circuit(n), Param("x", n)), Param("w", (2, n, 3)))
        f = qc.expval([Z(q) for q in range(n)])
        weights = ax.tensor(w, requires_grad=True)

        def ours(f=f, x=x, weights=weights):
            weights.grad = None
            f(x=x, w=weights).sum().backward()
            return weights.grad.numpy()

        sides = {"axyvora": ours}
        if qml is not None:
            for device, method in (("lightning.qubit", "adjoint"), ("default.qubit", "backprop")):
                if device == "default.qubit" and n > 8:
                    continue  # PennyLane 0.4x raises "shape-mismatch for sum" for its batches there

                @qml.qnode(qml.device(device, wires=n), diff_method=method)
                def node(x, w, n=n):
                    qml.AngleEmbedding(x, wires=range(n), rotation="Y")
                    for layer in range(2):
                        for q in range(n):
                            qml.RZ(w[layer, q, 0], q)
                            qml.RY(w[layer, q, 1], q)
                            qml.RZ(w[layer, q, 2], q)
                        for q in range(n):
                            qml.CNOT([q, (q + layer % (n - 1) + 1) % n])
                    return qml.expval(qml.sum(*[qml.PauliZ(q) for q in range(n)]))

                grad = qml.grad(lambda w, x, node=node: pnp.sum(node(x, w)))
                pw, px = pnp.array(w, requires_grad=True), pnp.array(x if batch > 1 else x[0], requires_grad=False)
                sides[device] = lambda grad=grad, pw=pw, px=px: grad(pw, px)
        want = ours()
        for name, fn in sides.items():
            np.testing.assert_allclose(fn(), want, atol=1e-8, err_msg=name)
        times = {name: [] for name in sides}
        for _ in range(3):
            for name, fn in sides.items():
                times[name].append(_ms(fn, min_time=MIN_TIME / 3))
        ms = {name: float(np.median(t)) for name, t in times.items()}
        note = "; ".join(f"{name} {t:.2f} ms ({t / ms['axyvora']:.2f}x)" for name, t in ms.items() if name != "axyvora")
        _row(results, "quantum", f"gradient_{n}_qubits_batch_{batch}_ms", ms["axyvora"], "ms",
             note or "PennyLane is not installed: no comparison")


def bench_boosting(results):
    """100 trees on 40,000 rows and 20 features, against scikit-learn's compiled estimator where it is installed."""
    from axyvora import ml

    rng = np.random.default_rng(0)
    x = rng.normal(size=(50_000, 20))
    y = np.sin(2 * x[:, 0]) + x[:, 1] * x[:, 2] + 0.2 * rng.normal(size=len(x))
    sides = {"axyvora": ml.HistGradientBoostingRegressor(max_iter=100)}
    try:
        from sklearn.ensemble import HistGradientBoostingRegressor
        sides["scikit-learn"] = HistGradientBoostingRegressor(max_iter=100, early_stopping=False)
    except ImportError:
        pass
    seconds, error = {}, {}
    for name, m in sides.items():
        t0 = time.perf_counter()
        m.fit(x[:40_000], y[:40_000])
        seconds[name] = time.perf_counter() - t0
        error[name] = float(((m.predict(x[40_000:]) - y[40_000:]) ** 2).mean())
    _row(results, "boosting", "fit_40k_rows_s", seconds["axyvora"], "s", "; ".join(
        f"{n}: {seconds[n]:.2f} s, test MSE {error[n]:.4f}" for n in sides))


SECTIONS = {"boosting": bench_boosting, "tape": bench_tape, "ragged": bench_ragged, "pipeline": bench_pipeline,
            "text": bench_text, "schedule": bench_schedule, "checkpoint": bench_checkpoint, "js": bench_js,
            "cpp": bench_cpp, "cpp_export": bench_cpp_export, "module": bench_module_call,
            "dashboard": bench_dashboard, "pipeline_parallel": bench_pipeline_parallel,
            "js_client": bench_js_client, "numeric": bench_numeric, "dropout": bench_dropout, "jit": bench_jit,
            "audit": bench_audit, "quantum": bench_quantum}


def _fmt(v):
    if v is None:
        return "-"
    if isinstance(v, int):
        return f"{v:,}"
    return f"{v:,.3g}" if abs(v) < 1000 else f"{v:,.0f}"


def main(argv=None) -> int:
    global MIN_TIME
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--only", help=f"comma-separated sections: {', '.join(SECTIONS)}")
    ap.add_argument("--quick", action="store_true", help="shorter timings")
    ap.add_argument("--out", help="also write the results as JSON here")
    args = ap.parse_args(argv)
    if args.quick:
        MIN_TIME = 0.15
    names = args.only.split(",") if args.only else list(SECTIONS)
    unknown = [n for n in names if n not in SECTIONS]
    if unknown:
        ap.error(f"unknown sections {unknown}; choose from {list(SECTIONS)}")
    env = environment(os.path.join(HERE, ".."))
    results: list = []
    for name in names:
        t0 = time.perf_counter()
        try:
            SECTIONS[name](results)
        except Exception as e:  # noqa: BLE001 - one failing section must not hide the others
            _row(results, name, "error", None, "", f"{type(e).__name__}: {e}")
        print(f"[{name}] done in {time.perf_counter() - t0:.1f}s", file=sys.stderr, flush=True)
    print(f"# Feature benchmarks ({env['time']}, Python {env['python']}, NumPy {env['numpy']}, "
          f"{env['machine']}, {env['cpu_count']} CPUs)\n")
    for w in env["warnings"]:
        print(f"> warning: {w}\n")
    print("| section | metric | value | unit | note |\n|---|---|---:|---|---|")
    for r in results:
        print(f"| {r['section']} | {r['metric']} | {_fmt(r['value'])} | {r['unit']} | {r['note']} |")
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump({"environment": env, "results": results}, f, indent=2)
    return 1 if any(r["metric"] == "error" for r in results) else 0


if __name__ == "__main__":
    sys.exit(main())
