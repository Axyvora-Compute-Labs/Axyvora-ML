"""Micro-benchmarks for Axyvora ML (and PyTorch CPU, if installed, for reference).

Run: python benchmarks/run_benchmarks.py [--quick] [--json results.json]

Each benchmark reports the median wall time of repeated steps after warm-up.
Numbers depend heavily on the CPU, the BLAS library NumPy links against and
thread settings; treat them as relative, same-machine comparisons.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import sys
import time
from typing import Callable

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import axyvora as ax  # noqa: E402
import axyvora.nn as nn  # noqa: E402
import axyvora.nn.functional as F  # noqa: E402

try:
    import torch  # type: ignore
except Exception:  # noqa: BLE001
    torch = None


def bench(fn: Callable[[], object], warmup: int, iters: int) -> float:
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return statistics.median(times) * 1e3


def mlp_train(quick: bool) -> dict:
    rng = np.random.default_rng(0)
    x = rng.standard_normal((128, 784)).astype(np.float32)
    y = rng.integers(0, 10, 128)
    model = nn.Sequential(nn.Linear(784, 512), nn.ReLU(), nn.Linear(512, 256), nn.ReLU(), nn.Linear(256, 10))
    opt = ax.optim.Adam(model.parameters(), 1e-3)
    xt, yt = ax.tensor(x), ax.tensor(y)

    def step() -> None:
        loss = F.cross_entropy(model(xt), yt)
        opt.zero_grad()
        loss.backward()
        opt.step()

    res = {"axyvora": bench(step, 5, 20 if quick else 50)}
    params = {k: v.detach() for k, v in model.named_parameters()}
    import axyvora.optim.functional as axo

    tx = axo.adam(1e-3)
    state = tx.init(params)

    def loss_fn(p: dict, xb: ax.Tensor, yb: ax.Tensor) -> ax.Tensor:
        return F.cross_entropy(ax.func.functional_call(model, p, (xb,)), yb)

    def _step(p: dict, s: dict, xb: ax.Tensor, yb: ax.Tensor):
        loss, g = ax.value_and_grad(loss_fn)(p, xb, yb)
        u, s = tx.update(g, s, p)
        return axo.apply_updates(p, u), s, loss

    jstep = ax.jit(_step)

    def fstep(p: dict, s: dict, xb: ax.Tensor, yb: ax.Tensor):
        loss, g = ax.value_and_grad(loss_fn)(p, xb, yb)
        u, s = tx.update(g, s, p)
        return axo.apply_updates(p, u), s, loss

    holder = {"p": params, "s": state}

    def functional_step() -> None:
        holder["p"], holder["s"], _ = fstep(holder["p"], holder["s"], xt, yt)

    def jit_step() -> None:
        holder["p"], holder["s"], _ = jstep(holder["p"], holder["s"], xt, yt)

    res["axyvora_functional"] = bench(functional_step, 3, 20 if quick else 50)
    res["axyvora_functional_jit"] = bench(jit_step, 3, 20 if quick else 50)
    if torch is not None:
        tm = torch.nn.Sequential(torch.nn.Linear(784, 512), torch.nn.ReLU(), torch.nn.Linear(512, 256),
                                 torch.nn.ReLU(), torch.nn.Linear(256, 10))
        topt = torch.optim.Adam(tm.parameters(), 1e-3)
        tx_, ty_ = torch.tensor(x), torch.tensor(y)

        def tstep() -> None:
            loss = torch.nn.functional.cross_entropy(tm(tx_), ty_)
            topt.zero_grad()
            loss.backward()
            topt.step()

        res["pytorch"] = bench(tstep, 5, 20 if quick else 50)
    return res


def small_mlp_jit(quick: bool) -> dict:
    """Overhead-bound regime (tiny tensors): where compiling the step helps most."""
    import axyvora.optim.functional as axo

    rng = np.random.default_rng(0)
    xt = ax.tensor(rng.standard_normal((64, 8)).astype(np.float32))
    yt = ax.tensor(rng.integers(0, 3, 64))
    params = [{"w": ax.randn(8, 32) * 0.3, "b": ax.zeros(32)}, {"w": ax.randn(32, 32) * 0.2, "b": ax.zeros(32)},
              {"w": ax.randn(32, 3) * 0.2, "b": ax.zeros(3)}]
    tx = axo.adam(1e-3)

    def loss_fn(p, xb, yb):
        h = xb
        for layer in p[:-1]:
            h = ax.tanh(h @ layer["w"] + layer["b"])
        return F.cross_entropy(h @ p[-1]["w"] + p[-1]["b"], yb)

    def step(p, s, xb, yb):
        loss, g = ax.value_and_grad(loss_fn)(p, xb, yb)
        u, s = tx.update(g, s, p)
        return axo.apply_updates(p, u), s, loss

    jstep = ax.jit(step)
    holder = {"p": params, "s": tx.init(params)}

    def run(fn):
        def inner() -> None:
            holder["p"], holder["s"], _ = fn(holder["p"], holder["s"], xt, yt)
        return inner

    return {"eager": bench(run(step), 5, 50 if quick else 200), "jit": bench(run(jstep), 5, 50 if quick else 200)}


def cnn_train(quick: bool) -> dict:
    rng = np.random.default_rng(0)
    x = rng.standard_normal((32, 1, 28, 28)).astype(np.float32)
    y = rng.integers(0, 10, 32)

    def build(lib):
        if lib == "ax":
            return nn.Sequential(nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                                 nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Flatten(),
                                 nn.Linear(64 * 7 * 7, 10))
        t = torch.nn
        return t.Sequential(t.Conv2d(1, 32, 3, padding=1), t.ReLU(), t.MaxPool2d(2), t.Conv2d(32, 64, 3, padding=1),
                            t.ReLU(), t.MaxPool2d(2), t.Flatten(), t.Linear(64 * 7 * 7, 10))

    model = build("ax")
    opt = ax.optim.SGD(model.parameters(), 0.01, momentum=0.9)
    xt, yt = ax.tensor(x), ax.tensor(y)

    def step() -> None:
        loss = F.cross_entropy(model(xt), yt)
        opt.zero_grad()
        loss.backward()
        opt.step()

    res = {"axyvora": bench(step, 2, 5 if quick else 15)}
    if torch is not None:
        tm = build("torch")
        topt = torch.optim.SGD(tm.parameters(), 0.01, momentum=0.9)
        tx_, ty_ = torch.tensor(x), torch.tensor(y)

        def tstep() -> None:
            loss = torch.nn.functional.cross_entropy(tm(tx_), ty_)
            topt.zero_grad()
            loss.backward()
            topt.step()

        res["pytorch"] = bench(tstep, 2, 5 if quick else 15)
    return res


def transformer_train(quick: bool) -> dict:
    rng = np.random.default_rng(0)
    x = rng.standard_normal((16, 64, 128)).astype(np.float32)
    layer = nn.TransformerEncoderLayer(128, 4, 512, dropout=0.0, batch_first=True, activation="gelu")
    opt = ax.optim.AdamW(layer.parameters(), 1e-3)
    xt = ax.tensor(x)

    def step() -> None:
        loss = (layer(xt) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()

    res = {"axyvora": bench(step, 2, 5 if quick else 15)}
    if torch is not None:
        tl = torch.nn.TransformerEncoderLayer(128, 4, 512, dropout=0.0, batch_first=True, activation="gelu")
        topt = torch.optim.AdamW(tl.parameters(), 1e-3)
        tx_ = torch.tensor(x)

        def tstep() -> None:
            loss = (tl(tx_) ** 2).mean()
            topt.zero_grad()
            loss.backward()
            topt.step()

        res["pytorch"] = bench(tstep, 2, 5 if quick else 15)
    return res


def inference(quick: bool) -> dict:
    model = nn.Sequential(nn.Linear(784, 512), nn.ReLU(), nn.Linear(512, 256), nn.ReLU(), nn.Linear(256, 10)).eval()
    sess = ax.export(model, ax.randn(1, 784), dynamic_batch=True).session()
    out = {}
    for bs in (1, 64):
        x = np.random.default_rng(0).standard_normal((bs, 784)).astype(np.float32)
        xt = ax.tensor(x)

        def eager(xt: ax.Tensor = xt) -> None:
            with ax.no_grad():
                model(xt)

        out[f"batch{bs}_eager"] = bench(eager, 10, 50 if quick else 200)
        out[f"batch{bs}_session"] = bench(lambda x=x: sess.run(x), 10, 50 if quick else 200)
    return out


def onnx_interop(quick: bool) -> dict:
    """Export/import cost and inference latency of the same model through .axm, ONNX->Axyvora and ONNX Runtime."""
    try:
        import onnxruntime as ort  # type: ignore
    except Exception:  # noqa: BLE001
        ort = None
    rng = np.random.default_rng(0)
    out = {}
    models = {
        "mlp": (nn.Sequential(nn.Linear(784, 512), nn.ReLU(), nn.Linear(512, 256), nn.ReLU(),
                              nn.Linear(256, 10)).eval(), (64, 784)),
        "tfm": (nn.TransformerEncoderLayer(128, 4, 512, dropout=0.0, batch_first=True).eval(), (16, 64, 128)),
    }
    for name, (model, shape) in models.items():
        x = rng.standard_normal(shape).astype(np.float32)
        out[f"{name}_export_onnx"] = bench(lambda m=model, x=x: ax.onnx.export(m, x[:1], dynamic_batch=True), 1,
                                           3 if quick else 10)
        data = ax.onnx.export(model, x[:1], dynamic_batch=True)
        out[f"{name}_import_session"] = bench(lambda d=data: ax.onnx.load_session(d), 1, 3 if quick else 10)
        axm_sess = ax.export(model, x[:1], dynamic_batch=True).session()
        onnx_sess = ax.onnx.load_session(data)
        iters = 20 if quick else 100
        out[f"{name}_infer_axm"] = bench(lambda s=axm_sess, x=x: s.run(x), 5, iters)
        out[f"{name}_infer_onnx_in_axyvora"] = bench(lambda s=onnx_sess, x=x: s.run(x), 5, iters)
        if ort is not None:
            so = ort.SessionOptions()
            so.intra_op_num_threads = os.cpu_count() or 1
            rt = ort.InferenceSession(data, so, providers=["CPUExecutionProvider"])
            out[f"{name}_infer_onnxruntime"] = bench(lambda r=rt, x=x: r.run(None, {"input": x}), 5, iters)
    return out


def llm_and_finetuning(quick: bool) -> dict:
    """Decode throughput (tokens/s, reported as ms/token), fused attention, LoRA vs full fine-tuning step."""
    import tempfile

    from axyvora import finetune, llm

    rng = np.random.default_rng(0)
    out = {}
    cfg = llm.LLMConfig(arch="llama", vocab_size=1000, hidden_size=256, num_layers=4, num_heads=8, num_kv_heads=4,
                        intermediate_size=688, max_position_embeddings=512)
    ax.manual_seed(0)
    model = llm.CausalLM(cfg).eval()
    prompt = rng.integers(0, 1000, 32)
    n_new = 32 if quick else 64

    def decode_cached() -> None:
        llm.generate(model, prompt, max_new_tokens=n_new, eos_token_id=None)

    def decode_uncached() -> None:
        ids = list(prompt)
        with ax.no_grad():
            for _ in range(n_new):
                ids.append(int(model(np.array([ids]), last_only=True).numpy()[0, -1].argmax()))

    reps = 2 if quick else 5
    out["decode_ms_per_token_kv_cache"] = bench(decode_cached, 1, reps) / n_new
    out["decode_ms_per_token_no_cache"] = bench(decode_uncached, 1, reps) / n_new
    if torch is not None:
        try:
            import transformers  # type: ignore

            d = tempfile.mkdtemp()
            llm.save_pretrained(model, d)
            hf = transformers.AutoModelForCausalLM.from_pretrained(d).eval()
            tp = torch.tensor(prompt[None])

            def decode_hf() -> None:
                with torch.no_grad():
                    hf.generate(tp, max_new_tokens=n_new, min_new_tokens=n_new, do_sample=False, pad_token_id=0)

            out["decode_ms_per_token_transformers"] = bench(decode_hf, 1, reps) / n_new
        except ImportError:
            pass

    q, k, v = (ax.tensor(rng.standard_normal((8, 8, 256, 64)).astype(np.float32), requires_grad=True)
               for _ in range(3))

    def fused() -> None:
        F.scaled_dot_product_attention(q, k, v, is_causal=True).sum().backward()

    def composite() -> None:
        s = (q @ k.swapaxes(-1, -2)) * 0.125
        s = ax.where(ax.tril(ax.ones((256, 256), dtype=np.bool_)), s, -1e9)
        (F.softmax(s, -1) @ v).sum().backward()

    out["attention_fwd_bwd_fused_8x8x256x64"] = bench(fused, 2, 5 if quick else 20)
    out["attention_fwd_bwd_composite_8x8x256x64"] = bench(composite, 2, 5 if quick else 20)

    train_cfg = llm.LLMConfig(**{**cfg.to_dict(), "extra": {}})
    xb = rng.integers(0, 1000, (8, 65))
    full = llm.CausalLM(train_cfg)
    lora_model = llm.CausalLM(train_cfg)
    finetune.apply_lora(lora_model, ["q_proj", "k_proj", "v_proj", "o_proj"], r=8)
    for name, m in (("full_finetune", full), ("lora_r8_attention", lora_model)):
        opt = ax.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-4)

        def step(m: nn.Module = m, opt: ax.optim.Optimizer = opt) -> None:
            loss = F.cross_entropy(m(xb[:, :-1]).reshape(-1, 1000), ax.tensor(xb[:, 1:].reshape(-1)))
            opt.zero_grad()
            loss.backward()
            opt.step()

        out[f"train_step_{name}_8x64"] = bench(step, 1, 3 if quick else 10)
    return out


def serving(quick: bool) -> dict:
    """Throughput / latency of the model server: 8 concurrent clients, batch-1 requests, MLP 784-256-10."""
    import tempfile
    import threading

    from axyvora.serving import ModelClient, ModelServer

    model = nn.Sequential(nn.Linear(784, 256), nn.ReLU(), nn.Linear(256, 10)).eval()
    path = os.path.join(tempfile.mkdtemp(), "m.axm")
    ax.export(model, ax.randn(1, 784), path, dynamic_batch=True)
    x = np.random.default_rng(0).standard_normal((1, 784)).astype(np.float32)
    n_clients, per_client = 8, 25 if quick else 100
    out = {}

    def run(make_call) -> tuple:
        lat: list = []
        lock = threading.Lock()

        def worker() -> None:
            call = make_call()
            for _ in range(per_client):
                t0 = time.perf_counter()
                call()
                with lock:
                    lat.append(time.perf_counter() - t0)

        threads = [threading.Thread(target=worker) for _ in range(n_clients)]
        t0 = time.perf_counter()
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        wall = time.perf_counter() - t0
        arr = np.array(lat) * 1e3
        return len(lat) / wall, float(np.percentile(arr, 50)), float(np.percentile(arr, 99))

    grpc_ok = True
    try:
        import grpc  # type: ignore  # noqa: F401
    except ImportError:
        grpc_ok = False
    with ModelServer({"m": path}, port=0, grpc_port=0 if grpc_ok else None, access_log=False,
                     max_batch_size=32, batch_timeout_ms=1.0) as server:
        rps, p50, p99 = run(lambda: (lambda c=ModelClient(server.url): c.predict("m", x)))
        out.update({"rest_v1_json_req_per_s": rps, "rest_v1_json_p50_ms": p50, "rest_v1_json_p99_ms": p99})
        try:
            import tritonclient.http as thttp  # type: ignore

            def make_v2():
                c = thttp.InferenceServerClient(server.url[len("http://"):])
                inp = thttp.InferInput("input", [1, 784], "FP32")
                inp.set_data_from_numpy(x)
                outs = [thttp.InferRequestedOutput("output", binary_data=True)]
                return lambda: c.infer("m", [inp], outputs=outs)

            rps, p50, p99 = run(make_v2)
            out.update({"rest_v2_binary_req_per_s": rps, "rest_v2_binary_p50_ms": p50, "rest_v2_binary_p99_ms": p99})
        except ImportError:
            pass
        if grpc_ok:
            from axyvora.serving import GrpcClient

            rps, p50, p99 = run(lambda: (lambda c=GrpcClient(server.grpc.address): c.infer("m", {"input": x})))
            out.update({"grpc_v2_req_per_s": rps, "grpc_v2_p50_ms": p50, "grpc_v2_p99_ms": p99})
    return out


def compiler_passes(quick: bool) -> dict:
    """Inference latency: eager (no_grad) vs InferenceSession vs optimized (compiler passes)."""
    rng = np.random.default_rng(0)
    out = {}
    cnn = nn.Sequential(
        nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
        nn.Conv2d(32, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.Flatten(),
        nn.Linear(64 * 16 * 16, 10)).eval()
    for m in cnn.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.running_var.data[:] = rng.random(m.running_var.shape) + 0.5
    tfm = nn.TransformerEncoderLayer(256, 8, 1024, dropout=0.0, batch_first=True).eval()
    cases = {"cnn_bn_32x3x32x32": (cnn, rng.standard_normal((32, 3, 32, 32)).astype(np.float32)),
             "transformer_layer_16x64x256": (tfm, rng.standard_normal((16, 64, 256)).astype(np.float32))}
    iters = 5 if quick else 20
    for name, (model, x) in cases.items():
        xt = ax.tensor(x)

        def eager(m: nn.Module = model, xt: ax.Tensor = xt) -> None:
            with ax.no_grad():
                m(xt)

        prog = ax.export(model, x[:1], dynamic_batch=True)
        plain = ax.InferenceSession(prog)
        fast = ax.InferenceSession(prog, optimize=True)
        out[f"{name}_eager"] = bench(eager, 2, iters)
        out[f"{name}_session"] = bench(lambda s=plain, x=x: s.run(x), 2, iters)
        out[f"{name}_optimized"] = bench(lambda s=fast, x=x: s.run(x), 2, iters)
    small = {
        "small_transformer_1x8x64_us": (nn.TransformerEncoderLayer(64, 4, 128, batch_first=True).eval(),
                                        rng.standard_normal((1, 8, 64)).astype(np.float32)),
        "small_ln_mlp_1x64_us": (nn.Sequential(*[m for _ in range(4) for m in (nn.Linear(64, 64), nn.LayerNorm(64),
                                                                                nn.GELU())]).eval(),
                                 rng.standard_normal((1, 64)).astype(np.float32)),
    }
    for name, (model, x) in small.items():  # overhead-bound: many small ops (reported in microseconds)
        prog = ax.export(model, x, dynamic_batch=True)
        plain, fast = ax.InferenceSession(prog), ax.InferenceSession(prog, optimize=True)
        out[name.replace("_us", "_session_us")] = bench(lambda s=plain, x=x: s.run(x), 20, 300) * 1e3
        out[name.replace("_us", "_optimized_us")] = bench(lambda s=fast, x=x: s.run(x), 20, 300) * 1e3
    data = ax.onnx.export(tfm, cases["transformer_layer_16x64x256"][1][:1], dynamic_batch=True)
    x = cases["transformer_layer_16x64x256"][1]
    plain = ax.onnx.load_session(data)
    fast = ax.InferenceSession(ax.onnx.load_program(data), optimize=True)
    out["onnx_imported_transformer_session"] = bench(lambda: plain.run(x), 2, iters)
    out["onnx_imported_transformer_optimized"] = bench(lambda: fast.run(x), 2, iters)
    return out


def data_loading(quick: bool) -> dict:
    """Epoch time over a Python-heavy dataset: no workers vs. 4 threads vs. 4 processes (ms per epoch)."""
    from axyvora.data import DataLoader

    sys.path.insert(0, os.path.dirname(__file__))
    from _bench_datasets import PythonHeavyDataset

    ds = PythonHeavyDataset(512 if quick else 2048)
    out = {}
    for name, kw in (("no_workers", {}), ("threads_4", {"num_workers": 4}),
                     ("processes_4", {"num_workers": 4, "worker_type": "process"}),
                     ("persistent_processes_4", {"num_workers": 4, "worker_type": "process",
                                                 "persistent_workers": True})):
        loader = DataLoader(ds, batch_size=64, **kw)
        out[f"epoch_{name}"] = bench(lambda loader=loader: sum(1 for _ in loader), 1, 2 if quick else 3)
        loader.close()
    return out


def gpu_backend(quick: bool) -> dict:
    """GPU timings (CUDA events) for the MLP / CNN / transformer workloads; empty without a CUDA GPU."""
    from axyvora import gpu

    if not gpu.is_available():
        print("  (no CUDA GPU: GPU benchmarks skipped)")
        return {}
    rng = np.random.default_rng(0)
    out = {}
    model = nn.Sequential(nn.Linear(784, 512), nn.ReLU(), nn.Linear(512, 256), nn.ReLU(), nn.Linear(256, 10))
    model.to("cuda")
    opt = ax.optim.Adam(model.parameters(), 1e-3)
    x = ax.tensor(rng.standard_normal((128, 784)).astype(np.float32), device="cuda")
    y = ax.tensor(rng.integers(0, 10, 128), device="cuda")

    def step() -> None:
        loss = F.cross_entropy(model(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()

    out["mlp_train_step_gpu"] = gpu.time_kernel(step, 3, 10 if quick else 50)
    layer = nn.TransformerEncoderLayer(128, 4, 512, dropout=0.0, batch_first=True).to("cuda")
    xt = ax.tensor(rng.standard_normal((16, 64, 128)).astype(np.float32), device="cuda")
    out["transformer_layer_fwd_bwd_gpu"] = gpu.time_kernel(lambda: (layer(xt) ** 2).mean().backward(), 3,
                                                           10 if quick else 30)
    return out


def int8_inference(quick: bool) -> dict:
    """fp32 vs int8-arithmetic inference (MLP 1024-1024-1024-1024): Axyvora sessions and, if installed, ONNX Runtime.

    NumPy has no int8 GEMM, so Axyvora's int8 path is expected to be *slower* than fp32 (it pays for
    quantizing activations and an exact integer product through float BLAS); ONNX Runtime has int8 kernels.
    """
    from axyvora.quantization import quantize
    try:
        import onnxruntime as ort  # type: ignore
    except Exception:  # noqa: BLE001
        ort = None
    ax.manual_seed(0)
    model = nn.Sequential(nn.Linear(1024, 1024), nn.ReLU(), nn.Linear(1024, 1024), nn.ReLU(),
                          nn.Linear(1024, 1024)).eval()
    qmodel = quantize(model, dtype="int8")
    rng = np.random.default_rng(0)
    iters = 20 if quick else 100
    out = {}
    for batch in (1, 64):
        x = rng.standard_normal((batch, 1024)).astype(np.float32)
        for tag, m in (("fp32", model), ("int8", qmodel)):
            sess = ax.export(m, x[:1], dynamic_batch=True).session()
            out[f"b{batch}_{tag}_axyvora"] = bench(lambda s=sess, x=x: s.run(x), 5, iters)
            if ort is not None:
                so = ort.SessionOptions()
                so.intra_op_num_threads = os.cpu_count() or 1
                rt = ort.InferenceSession(ax.onnx.export(m, x[:1], dynamic_batch=True), so,
                                          providers=["CPUExecutionProvider"])
                out[f"b{batch}_{tag}_onnxruntime"] = bench(lambda r=rt, x=x: r.run(None, {"input": x}), 5, iters)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--json")
    args = parser.parse_args()
    try:
        import onnxruntime as _ort  # type: ignore

        ort_version = _ort.__version__
    except Exception:  # noqa: BLE001
        ort_version = None
    env = {"python": platform.python_version(), "numpy": np.__version__, "axyvora": ax.__version__,
           "torch": getattr(torch, "__version__", None), "onnxruntime": ort_version, "cpu_count": os.cpu_count(),
           "machine": platform.machine(), "platform": platform.platform()}
    print(json.dumps(env))
    results = {"env": env}
    for name, fn in [("mlp_train_step (128x784 -> 512 -> 256 -> 10, Adam)", mlp_train),
                     ("small_mlp_functional_step (64x8 -> 32 -> 32 -> 3)", small_mlp_jit),
                     ("cnn_train_step (32x1x28x28, 2 conv + fc, SGD)", cnn_train),
                     ("transformer_layer_train_step (16x64x128, 4 heads)", transformer_train),
                     ("mlp_inference (ms per call)", inference),
                     ("onnx_interop (mlp batch 64; transformer layer 16x64x128)", onnx_interop),
                     ("int8 inference (MLP 1024x3, fp32 vs int8 arithmetic)", int8_inference),
                     ("llm (llama-style 4x256, GQA 8/4 heads; prompt 32)", llm_and_finetuning),
                     ("serving (8 concurrent clients, batch-1, MLP 784-256-10)", serving),
                     ("compiler (inference: eager / session / optimized session)", compiler_passes),
                     ("data loading (Python-heavy dataset, 2048 samples, batch 64)", data_loading),
                     ("gpu (CUDA events, ms)", gpu_backend)]:
        r = fn(args.quick)
        results[name] = r
        print(f"{name}:  " + "  ".join(f"{k}={v:.2f}" + ("" if k.endswith(("per_s", "_ms", "_us")) else "ms")
                                         for k, v in r.items()))
    if args.json:
        with open(args.json, "w") as f:
            json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
