"""The benchmark workloads, registered by name (``group/name``).

Two kinds:

* ``@timed(...)`` functions build their inputs and return a zero-argument *step* callable; the
  runner times it call by call (:func:`harness.measure`) and reports the median and spread.
* ``@measured(...)`` functions run a whole scenario (a server under concurrent load, an epoch of a
  data loader, decoding a sequence) and return their own metrics, named with a unit suffix
  (``_ms``, ``_per_s``, ...) so reports and comparisons know which direction is better.

Workloads use only the public API, so the same file can time another checkout of the code
(``run_benchmarks.py --src``). Every workload takes ``quick`` (smaller sizes for CI smoke runs).
"""

from __future__ import annotations

import os
import sys
import tempfile
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

if os.path.dirname(os.path.abspath(__file__)) not in sys.path:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from harness import measure  # noqa: E402

import axyvora as ax
import axyvora.nn as nn
import axyvora.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))


@dataclass
class Workload:
    name: str
    description: str
    fn: Callable[[bool], Any]
    kind: str  # "timed" | "measured"
    items: int = 1
    item: str = "items"
    requires: tuple = ()
    tags: tuple = field(default_factory=tuple)

    @property
    def group(self) -> str:
        return self.name.split("/", 1)[0]

    def available(self) -> tuple[bool, str]:
        for mod in self.requires:
            try:
                __import__(mod)
            except Exception:  # noqa: BLE001 - optional dependency
                return False, f"needs {mod}"
        return True, ""


WORKLOADS: dict[str, Workload] = {}


def timed(name: str, description: str, items: int = 1, item: str = "items", requires: tuple = (),
          tags: tuple = ()) -> Callable:
    def deco(fn: Callable) -> Callable:
        WORKLOADS[name] = Workload(name, description, fn, "timed", items, item, tuple(requires), tuple(tags))
        return fn
    return deco


def measured(name: str, description: str, requires: tuple = (), tags: tuple = ()) -> Callable:
    def deco(fn: Callable) -> Callable:
        WORKLOADS[name] = Workload(name, description, fn, "measured", requires=tuple(requires), tags=tuple(tags))
        return fn
    return deco


def _rng(seed: int = 0) -> np.random.Generator:
    return np.random.default_rng(seed)


def _train_step(model: Any, opt: Any, loss_fn: Callable[[], Any]) -> Callable[[], None]:
    def step() -> None:
        loss = loss_fn()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return step


def _mlp(lib: Any = nn) -> Any:
    return lib.Sequential(lib.Linear(784, 512), lib.ReLU(), lib.Linear(512, 256), lib.ReLU(), lib.Linear(256, 10))


# --------------------------------------------------------------------------- #
# training steps
# --------------------------------------------------------------------------- #
@timed("train/mlp_adam", "MLP 128x784-512-256-10, cross-entropy, Adam (eager modules)", items=128, item="samples",
       tags=("core",))
def mlp_adam(quick: bool):
    rng = _rng()
    x, y = ax.tensor(rng.standard_normal((128, 784)).astype(np.float32)), ax.tensor(rng.integers(0, 10, 128))
    ax.manual_seed(0)
    model = _mlp()
    opt = ax.optim.Adam(model.parameters(), 1e-3)
    return _train_step(model, opt, lambda: F.cross_entropy(model(x), y))


def _functional_mlp_step(use_jit: bool) -> Callable[[], None]:
    import axyvora.optim.functional as axo

    rng = _rng()
    x, y = ax.tensor(rng.standard_normal((128, 784)).astype(np.float32)), ax.tensor(rng.integers(0, 10, 128))
    ax.manual_seed(0)
    model = _mlp()
    params = {k: v.detach() for k, v in model.named_parameters()}
    tx = axo.adam(1e-3)

    def loss_fn(p: dict, xb: Any, yb: Any) -> Any:
        return F.cross_entropy(ax.func.functional_call(model, p, (xb,)), yb)

    def step(p: dict, s: Any, xb: Any, yb: Any) -> tuple:
        loss, g = ax.value_and_grad(loss_fn)(p, xb, yb)
        u, s = tx.update(g, s, p)
        return axo.apply_updates(p, u), s, loss

    fn = ax.jit(step) if use_jit else step
    holder = {"p": params, "s": tx.init(params)}

    def run() -> None:
        holder["p"], holder["s"], _ = fn(holder["p"], holder["s"], x, y)
    return run


@timed("train/mlp_adam_functional", "same MLP as train/mlp_adam, functional API (value_and_grad + Optax-style adam)",
       items=128, item="samples")
def mlp_functional(quick: bool):
    return _functional_mlp_step(False)


@timed("train/mlp_adam_functional_jit", "same functional step compiled with ax.jit", items=128, item="samples")
def mlp_functional_jit(quick: bool):
    return _functional_mlp_step(True)


def _small_functional(use_jit: bool) -> Callable[[], None]:
    import axyvora.optim.functional as axo

    rng = _rng()
    xt = ax.tensor(rng.standard_normal((64, 8)).astype(np.float32))
    yt = ax.tensor(rng.integers(0, 3, 64))
    ax.manual_seed(0)
    params = [{"w": ax.randn(8, 32) * 0.3, "b": ax.zeros(32)}, {"w": ax.randn(32, 32) * 0.2, "b": ax.zeros(32)},
              {"w": ax.randn(32, 3) * 0.2, "b": ax.zeros(3)}]
    tx = axo.adam(1e-3)

    def loss_fn(p: list, xb: Any, yb: Any) -> Any:
        h = xb
        for layer in p[:-1]:
            h = ax.tanh(h @ layer["w"] + layer["b"])
        return F.cross_entropy(h @ p[-1]["w"] + p[-1]["b"], yb)

    def step(p: list, s: Any, xb: Any, yb: Any) -> tuple:
        loss, g = ax.value_and_grad(loss_fn)(p, xb, yb)
        u, s = tx.update(g, s, p)
        return axo.apply_updates(p, u), s, loss

    fn = ax.jit(step) if use_jit else step
    holder = {"p": params, "s": tx.init(params)}

    def run() -> None:
        holder["p"], holder["s"], _ = fn(holder["p"], holder["s"], xt, yt)
    return run


@timed("train/small_mlp_functional", "tiny MLP 64x8-32-32-3 functional step (per-op overhead bound), eager",
       items=64, item="samples", tags=("core", "overhead"))
def small_functional(quick: bool):
    return _small_functional(False)


@timed("train/small_mlp_functional_jit", "tiny MLP functional step compiled with ax.jit", items=64, item="samples",
       tags=("overhead",))
def small_functional_jit(quick: bool):
    return _small_functional(True)


@timed("train/small_mlp_adam", "tiny MLP 64x8-32-32-3 with modules + Adam (per-op overhead bound)", items=64,
       item="samples", tags=("core", "overhead"))
def small_mlp_modules(quick: bool):
    rng = _rng()
    x, y = ax.tensor(rng.standard_normal((64, 8)).astype(np.float32)), ax.tensor(rng.integers(0, 3, 64))
    ax.manual_seed(0)
    model = nn.Sequential(nn.Linear(8, 32), nn.Tanh(), nn.Linear(32, 32), nn.Tanh(), nn.Linear(32, 3))
    opt = ax.optim.Adam(model.parameters(), 1e-3)
    return _train_step(model, opt, lambda: F.cross_entropy(model(x), y))


def _cnn(lib: Any) -> Any:
    return lib.Sequential(lib.Conv2d(1, 32, 3, padding=1), lib.ReLU(), lib.MaxPool2d(2),
                          lib.Conv2d(32, 64, 3, padding=1), lib.ReLU(), lib.MaxPool2d(2), lib.Flatten(),
                          lib.Linear(64 * 7 * 7, 10))


@timed("train/cnn_sgd", "CNN 32x1x28x28: two 3x3 convs + max-pool + linear, SGD momentum", items=32, item="images",
       tags=("core",))
def cnn_sgd(quick: bool):
    rng = _rng()
    x, y = ax.tensor(rng.standard_normal((32, 1, 28, 28)).astype(np.float32)), ax.tensor(rng.integers(0, 10, 32))
    ax.manual_seed(0)
    model = _cnn(nn)
    opt = ax.optim.SGD(model.parameters(), 0.01, momentum=0.9)
    return _train_step(model, opt, lambda: F.cross_entropy(model(x), y))


@timed("train/transformer_adamw", "Transformer encoder layer 16x64x128, 4 heads, GELU FFN 512, AdamW", items=16,
       item="sequences", tags=("core",))
def transformer_adamw(quick: bool):
    x = ax.tensor(_rng().standard_normal((16, 64, 128)).astype(np.float32))
    ax.manual_seed(0)
    layer = nn.TransformerEncoderLayer(128, 4, 512, dropout=0.0, batch_first=True, activation="gelu")
    opt = ax.optim.AdamW(layer.parameters(), 1e-3)
    return _train_step(layer, opt, lambda: (layer(x) ** 2).mean())


@timed("train/llm_full_finetune", "LLaMA-style LM (4 layers, hidden 256, GQA 8/4) full fine-tuning step, 8x64 tokens",
       items=512, item="tokens", tags=("llm",))
def llm_full_finetune(quick: bool):
    return _llm_train_step(lora=False)


@timed("train/llm_lora", "same LM, LoRA r=8 on q/k/v/o (only adapters trained), 8x64 tokens", items=512,
       item="tokens", tags=("llm",))
def llm_lora(quick: bool):
    return _llm_train_step(lora=True)


def _llm_config(**kw: Any) -> Any:
    from axyvora import llm

    base = dict(arch="llama", vocab_size=1000, hidden_size=256, num_layers=4, num_heads=8, num_kv_heads=4,
                intermediate_size=688, max_position_embeddings=512)
    base.update(kw)
    return llm.LLMConfig(**base)


def _llm_train_step(lora: bool) -> Callable[[], None]:
    from axyvora import finetune, llm

    xb = _rng().integers(0, 1000, (8, 65))
    ax.manual_seed(0)
    model = llm.CausalLM(_llm_config())
    if lora:
        finetune.apply_lora(model, ["q_proj", "k_proj", "v_proj", "o_proj"], r=8)
    opt = ax.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)
    target = ax.tensor(xb[:, 1:].reshape(-1))
    return _train_step(model, opt, lambda: F.cross_entropy(model(xb[:, :-1]).reshape(-1, 1000), target))


# --------------------------------------------------------------------------- #
# kernels (forward + backward of one layer)
# --------------------------------------------------------------------------- #
def _fwd_bwd(fn: Callable[..., Any], *arrays: np.ndarray) -> Callable[[], None]:
    ts = [ax.tensor(a, requires_grad=True) for a in arrays]

    def step() -> None:
        for t in ts:
            t.grad = None
        out = fn(*ts)
        out.backward(ax.ones_like(out))
    return step


@timed("kernel/gelu", "exact GELU forward + backward, 16x64x512 float32", items=16 * 64 * 512, item="elements",
       tags=("core",))
def kernel_gelu(quick: bool):
    return _fwd_bwd(F.gelu, _rng().standard_normal((16, 64, 512)).astype(np.float32))


@timed("kernel/layer_norm", "LayerNorm(128) forward + backward, 16x64x128", items=16 * 64, item="rows",
       tags=("core",))
def kernel_layer_norm(quick: bool):
    rng = _rng()
    w, b = rng.standard_normal(128).astype(np.float32), rng.standard_normal(128).astype(np.float32)
    return _fwd_bwd(lambda x, w, b: F.layer_norm(x, 128, w, b), rng.standard_normal((16, 64, 128)).astype(np.float32),
                    w, b)


@timed("kernel/rms_norm", "RMSNorm(256) forward + backward, 8x64x256", items=8 * 64, item="rows")
def kernel_rms_norm(quick: bool):
    rng = _rng()
    return _fwd_bwd(lambda x, w: F.rms_norm(x, 256, w), rng.standard_normal((8, 64, 256)).astype(np.float32),
                    rng.standard_normal(256).astype(np.float32))


@timed("kernel/cross_entropy", "cross-entropy forward + backward, 4096 x 1000 logits", items=4096, item="rows",
       tags=("core",))
def kernel_cross_entropy(quick: bool):
    rng = _rng()
    logits = ax.tensor(rng.standard_normal((4096, 1000)).astype(np.float32), requires_grad=True)
    target = ax.tensor(rng.integers(0, 1000, 4096))

    def step() -> None:
        logits.grad = None
        F.cross_entropy(logits, target).backward()
    return step


@timed("kernel/conv2d", "Conv2d 32->64, 3x3, padding 1 on 32x32x28x28: forward + backward (input and weight)",
       items=32, item="images", tags=("core",))
def kernel_conv(quick: bool):
    rng = _rng()
    return _fwd_bwd(lambda x, w: F.conv2d(x, w, padding=1), rng.standard_normal((32, 32, 28, 28)).astype(np.float32),
                    (rng.standard_normal((64, 32, 3, 3)) * 0.1).astype(np.float32))


@timed("kernel/attention", "fused causal attention forward + backward, 8x8x256x64", items=8 * 8 * 256, item="queries",
       tags=("core",))
def kernel_attention(quick: bool):
    rng = _rng()
    q, k, v = (rng.standard_normal((8, 8, 256, 64)).astype(np.float32) for _ in range(3))
    return _fwd_bwd(lambda q, k, v: F.scaled_dot_product_attention(q, k, v, is_causal=True), q, k, v)


@timed("kernel/adam_step", "Adam step alone on 1.5M parameters (MLP 784-1024-512-256-10)", items=1, item="steps",
       tags=("core",))
def kernel_adam(quick: bool):
    ax.manual_seed(0)
    model = nn.Sequential(nn.Linear(784, 1024), nn.Linear(1024, 512), nn.Linear(512, 256), nn.Linear(256, 10))
    rng = _rng()
    for p in model.parameters():
        p.grad = ax.tensor(rng.standard_normal(p.shape).astype(np.float32))
    opt = ax.optim.Adam(model.parameters(), 1e-3)
    return opt.step


# --------------------------------------------------------------------------- #
# inference
# --------------------------------------------------------------------------- #
def _mlp_inference(batch: int, session: bool) -> Callable[[], Any]:
    ax.manual_seed(0)
    model = _mlp().eval()
    x = _rng().standard_normal((batch, 784)).astype(np.float32)
    if session:
        sess = ax.export(model, ax.randn(1, 784), dynamic_batch=True).session()
        return lambda: sess.run(x)
    xt = ax.tensor(x)

    def eager() -> None:
        with ax.no_grad():
            model(xt)
    return eager


@timed("infer/mlp_b1_eager", "MLP 784-512-256-10, batch 1, eager under no_grad", items=1, item="samples")
def infer_mlp_b1_eager(quick: bool):
    return _mlp_inference(1, False)


@timed("infer/mlp_b1_session", "same MLP, batch 1, exported InferenceSession", items=1, item="samples",
       tags=("core",))
def infer_mlp_b1_session(quick: bool):
    return _mlp_inference(1, True)


@timed("infer/mlp_b64_eager", "same MLP, batch 64, eager under no_grad", items=64, item="samples")
def infer_mlp_b64_eager(quick: bool):
    return _mlp_inference(64, False)


@timed("infer/mlp_b64_session", "same MLP, batch 64, exported InferenceSession", items=64, item="samples",
       tags=("core",))
def infer_mlp_b64_session(quick: bool):
    return _mlp_inference(64, True)


def _compiler_case(name: str) -> tuple:
    rng = _rng()
    ax.manual_seed(0)
    if name == "cnn":
        model = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.Flatten(),
            nn.Linear(64 * 16 * 16, 10)).eval()
        for m in model.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.running_var.data[:] = rng.random(m.running_var.shape) + 0.5
        return model, rng.standard_normal((32, 3, 32, 32)).astype(np.float32)
    if name == "transformer":
        return (nn.TransformerEncoderLayer(256, 8, 1024, dropout=0.0, batch_first=True).eval(),
                rng.standard_normal((16, 64, 256)).astype(np.float32))
    if name == "small_transformer":
        return (nn.TransformerEncoderLayer(64, 4, 128, batch_first=True).eval(),
                rng.standard_normal((1, 8, 64)).astype(np.float32))
    layers = [m for _ in range(4) for m in (nn.Linear(64, 64), nn.LayerNorm(64), nn.GELU())]
    return nn.Sequential(*layers).eval(), rng.standard_normal((1, 64)).astype(np.float32)


def _session_case(name: str, optimize: bool) -> Callable[[], Any]:
    model, x = _compiler_case(name)
    sess = ax.InferenceSession(ax.export(model, x[:1], dynamic_batch=True), optimize=optimize)
    return lambda: sess.run(x)


for _case, _desc, _items in (("cnn", "CNN 3x(Conv-BN-ReLU)+pool+linear, 32x3x32x32", 32),
                             ("transformer", "Transformer encoder layer 16x64x256", 16),
                             ("small_transformer", "small Transformer layer 1x8x64 (overhead bound)", 1),
                             ("small_ln_mlp", "4x(Linear-LayerNorm-GELU) 1x64 (overhead bound)", 1)):
    for _opt in (False, True):
        timed(f"infer/{_case}_{'optimized' if _opt else 'session'}",
              f"{_desc}, InferenceSession{'(optimize=True)' if _opt else ''}", items=_items, item="samples",
              tags=("compiler",))(lambda quick, c=_case, o=_opt: _session_case(c, o))


def _int8_case(batch: int, int8: bool) -> Callable[[], Any]:
    from axyvora.quantization import quantize

    ax.manual_seed(0)
    model = nn.Sequential(nn.Linear(1024, 1024), nn.ReLU(), nn.Linear(1024, 1024), nn.ReLU(),
                          nn.Linear(1024, 1024)).eval()
    if int8:
        model = quantize(model, dtype="int8")
    x = _rng().standard_normal((batch, 1024)).astype(np.float32)
    sess = ax.export(model, x[:1], dynamic_batch=True).session()
    return lambda: sess.run(x)


for _b in (1, 64):
    for _q in (False, True):
        timed(f"infer/mlp1024_b{_b}_{'int8' if _q else 'fp32'}",
              f"MLP 1024x3, batch {_b}, {'int8 arithmetic' if _q else 'float32'} session", items=_b, item="samples",
              tags=("int8",))(lambda quick, b=_b, q=_q: _int8_case(b, q))


@timed("infer/onnxruntime_mlp_b64", "MLP 784-512-256-10 batch 64 exported with ax.onnx.export, run by ONNX Runtime",
       items=64, item="samples", requires=("onnxruntime",), tags=("reference",))
def ort_mlp(quick: bool):
    import onnxruntime as ort

    ax.manual_seed(0)
    model = _mlp().eval()
    x = _rng().standard_normal((64, 784)).astype(np.float32)
    rt = ort.InferenceSession(ax.onnx.export(model, x[:1], dynamic_batch=True), providers=["CPUExecutionProvider"])
    return lambda: rt.run(None, {"input": x})


@timed("infer/onnx_import_mlp_b64", "the same ONNX file imported into Axyvora (ax.onnx.load_session)", items=64,
       item="samples")
def onnx_import_mlp(quick: bool):
    ax.manual_seed(0)
    model = _mlp().eval()
    x = _rng().standard_normal((64, 784)).astype(np.float32)
    sess = ax.onnx.load_session(ax.onnx.export(model, x[:1], dynamic_batch=True))
    return lambda: sess.run(x)


@timed("export/onnx_export_transformer", "ax.onnx.export of a Transformer encoder layer (16x64x128)", items=1,
       item="exports")
def onnx_export_tfm(quick: bool):
    ax.manual_seed(0)
    model = nn.TransformerEncoderLayer(128, 4, 512, dropout=0.0, batch_first=True).eval()
    x = _rng().standard_normal((1, 64, 128)).astype(np.float32)
    return lambda: ax.onnx.export(model, x, dynamic_batch=True)


# --------------------------------------------------------------------------- #
# LLM inference
# --------------------------------------------------------------------------- #
@measured("llm/decode", "LLaMA-style LM (4x256, GQA 8/4), prompt 32: greedy decoding with and without KV cache",
          tags=("llm", "core"))
def llm_decode(quick: bool) -> dict:
    from axyvora import llm

    ax.manual_seed(0)
    model = llm.CausalLM(_llm_config()).eval()
    prompt = _rng().integers(0, 1000, 32)
    n_new = 16 if quick else 64

    def cached() -> None:
        llm.generate(model, prompt, max_new_tokens=n_new, eos_token_id=None)

    def uncached() -> None:
        ids = list(prompt)
        with ax.no_grad():
            for _ in range(n_new):
                ids.append(int(model(np.array([ids]), last_only=True).numpy()[0, -1].argmax()))

    kv = measure(cached, warmup=1, min_time=0.5 if quick else 2.0, min_iters=2 if quick else 3)
    nc = measure(uncached, warmup=1, min_time=0.5 if quick else 2.0, min_iters=2 if quick else 3)
    prefill = _llm_prefill(model, prompt, quick)
    return {"kv_cache_ms_per_token": kv.median_ms / n_new, "no_cache_ms_per_token": nc.median_ms / n_new,
            "kv_cache_tokens_s": 1e3 * n_new / kv.median_ms, "prefill_32_tokens_ms": prefill}


def _llm_prefill(model: Any, prompt: np.ndarray, quick: bool) -> float:
    from axyvora.llm import KVCache

    def run() -> None:
        with ax.no_grad():
            model(prompt[None], cache=KVCache(model.config, 1, 64), last_only=True)
    return measure(run, warmup=2, min_time=0.3 if quick else 1.0).median_ms


@measured("llm/decode_transformers", "the same weights in Hugging Face transformers + PyTorch, generate(use_cache)",
          requires=("torch", "transformers"), tags=("reference", "llm"))
def llm_decode_hf(quick: bool) -> dict:
    import torch
    import transformers

    from axyvora import llm

    ax.manual_seed(0)
    model = llm.CausalLM(_llm_config()).eval()
    d = tempfile.mkdtemp()
    llm.save_pretrained(model, d)
    hf = transformers.AutoModelForCausalLM.from_pretrained(d).eval()
    prompt = torch.tensor(_rng().integers(0, 1000, 32)[None])
    n_new = 16 if quick else 64

    def run() -> None:
        with torch.no_grad():
            hf.generate(prompt, max_new_tokens=n_new, min_new_tokens=n_new, do_sample=False, pad_token_id=0)
    st = measure(run, warmup=1, min_time=0.5 if quick else 2.0, min_iters=2 if quick else 3)
    return {"kv_cache_ms_per_token": st.median_ms / n_new}


@measured("llm/engine", "LLMEngine continuous batching: 16 requests, prompts 16-64 tokens, 8-48 new tokens each",
          tags=("llm",))
def llm_engine(quick: bool) -> dict:
    from axyvora.llm import CausalLM, LLMEngine, SamplingParams

    ax.manual_seed(0)
    model = CausalLM(_llm_config(vocab_size=512))
    rng = _rng()
    n = 8 if quick else 16
    prompts = [list(rng.integers(0, 512, int(rng.integers(16, 64)))) for _ in range(n)]
    lens = [int(v) for v in rng.integers(8, 48, n)]
    eng = LLMEngine(model, max_num_seqs=8)
    t0 = time.perf_counter()
    eng.generate(prompts, [SamplingParams(max_new_tokens=L, eos_token_id=None) for L in lens])
    wall = time.perf_counter() - t0
    return {"wall_s": wall, "output_tokens_s": sum(lens) / wall}


# --------------------------------------------------------------------------- #
# serving
# --------------------------------------------------------------------------- #
def _load_test(make_call: Callable[[], Callable[[], Any]], clients: int, per_client: int) -> dict:
    lat: list = []
    errors = [0]
    lock = threading.Lock()

    def worker() -> None:
        call = make_call()
        for _ in range(per_client):
            t0 = time.perf_counter()
            try:
                call()
            except Exception:  # noqa: BLE001 - counted, reported
                with lock:
                    errors[0] += 1
                continue
            with lock:
                lat.append(time.perf_counter() - t0)

    threads = [threading.Thread(target=worker) for _ in range(clients)]
    t0 = time.perf_counter()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    wall = time.perf_counter() - t0
    arr = np.array(lat) * 1e3
    return {"req_per_s": len(lat) / wall, "p50_ms": float(np.percentile(arr, 50)) if len(arr) else float("nan"),
            "p99_ms": float(np.percentile(arr, 99)) if len(arr) else float("nan"), "errors": errors[0]}


def _serving_model() -> tuple[str, np.ndarray]:
    ax.manual_seed(0)
    model = nn.Sequential(nn.Linear(784, 256), nn.ReLU(), nn.Linear(256, 10)).eval()
    path = os.path.join(tempfile.mkdtemp(), "m.axm")
    ax.export(model, ax.randn(1, 784), path, dynamic_batch=True)
    return path, _rng().standard_normal((1, 784)).astype(np.float32)


@measured("serve/rest_v1_json", "model server, 8 concurrent clients, batch-1 JSON requests (ModelClient), "
          "MLP 784-256-10, micro-batching", tags=("serving", "core"))
def serve_rest_v1(quick: bool) -> dict:
    from axyvora.serving import ModelClient, ModelServer

    path, x = _serving_model()
    with ModelServer({"m": path}, port=0, access_log=False, max_batch_size=32, batch_timeout_ms=1.0) as server:
        return _load_test(lambda: (lambda c=ModelClient(server.url): c.predict("m", x)), 8, 25 if quick else 100)


@measured("serve/rest_v2_binary", "same server, KServe v2 REST with binary tensors (tritonclient.http)",
          requires=("tritonclient.http",), tags=("serving",))
def serve_rest_v2(quick: bool) -> dict:
    import tritonclient.http as thttp

    from axyvora.serving import ModelServer

    path, x = _serving_model()
    with ModelServer({"m": path}, port=0, access_log=False, max_batch_size=32, batch_timeout_ms=1.0) as server:
        def make() -> Callable[[], Any]:
            c = thttp.InferenceServerClient(server.url[len("http://"):])
            inp = thttp.InferInput("input", [1, 784], "FP32")
            inp.set_data_from_numpy(x)
            outs = [thttp.InferRequestedOutput("output", binary_data=True)]
            return lambda: c.infer("m", [inp], outputs=outs)
        return _load_test(make, 8, 25 if quick else 100)


@measured("serve/grpc_v2", "same server, KServe v2 gRPC (GrpcClient)", requires=("grpc",), tags=("serving",))
def serve_grpc(quick: bool) -> dict:
    from axyvora.serving import GrpcClient, ModelServer

    path, x = _serving_model()
    with ModelServer({"m": path}, port=0, grpc_port=0, access_log=False, max_batch_size=32,
                     batch_timeout_ms=1.0) as server:
        return _load_test(lambda: (lambda c=GrpcClient(server.grpc.address): c.infer("m", {"input": x})), 8,
                          25 if quick else 100)


# --------------------------------------------------------------------------- #
# data loading
# --------------------------------------------------------------------------- #
@measured("startup/import", "fresh interpreter: `import axyvora`, then `import axyvora.numeric` (median of 9)",
          tags=("core",))
def startup_import(quick: bool) -> dict:
    """Wall time of new processes, minus a bare interpreter's: what scripts, CLI commands and model
    servers pay before doing anything. The subprocesses import the same ``axyvora`` as this one."""
    import statistics
    import subprocess
    import sys

    env = dict(os.environ, PYTHONPATH=os.path.dirname(os.path.dirname(os.path.abspath(ax.__file__))))
    code = {"python": "pass", "axyvora": "import axyvora",
            "numeric": "import axyvora, time; t = time.perf_counter(); import axyvora.numeric; "
                       "print(time.perf_counter() - t)"}

    def wall(src: str) -> float:
        t0 = time.perf_counter()
        out = subprocess.run([sys.executable, "-c", src], env=env, check=True, capture_output=True, text=True)
        return float(out.stdout) if out.stdout.strip() else time.perf_counter() - t0

    runs = {k: [] for k in code}
    for _ in range(1 if quick else 2):  # warm the file cache
        for src in code.values():
            wall(src)
    for _ in range(3 if quick else 9):
        for k, src in code.items():
            runs[k].append(wall(src))
    med = {k: statistics.median(v) * 1e3 for k, v in runs.items()}
    return {"python_ms": med["python"], "import_axyvora_ms": med["axyvora"] - med["python"],
            "import_numeric_ms": med["numeric"]}


@measured("data/loader", "DataLoader epoch over a GIL-bound Python dataset (batch 64): workers and threads",
          tags=("data",))
def data_loader(quick: bool) -> dict:
    from axyvora.data import DataLoader

    if HERE not in sys.path:
        sys.path.insert(0, HERE)
    from _bench_datasets import PythonHeavyDataset

    ds = PythonHeavyDataset(512 if quick else 2048)
    out = {}
    for name, kw in (("no_workers", {}), ("threads_4", {"num_workers": 4}),
                     ("persistent_processes_4", {"num_workers": 4, "worker_type": "process",
                                                 "persistent_workers": True})):
        loader = DataLoader(ds, batch_size=64, **kw)
        sum(1 for _ in loader)  # warm-up (starts persistent workers)
        t0 = time.perf_counter()
        sum(1 for _ in loader)
        out[f"{name}_epoch_ms"] = (time.perf_counter() - t0) * 1e3
        loader.close()
    return out


# --------------------------------------------------------------------------- #
# PyTorch reference points (same shapes; only when torch is installed)
# --------------------------------------------------------------------------- #
def _torch_step(build: Callable[[Any], tuple]) -> Callable[[], None]:
    import torch

    torch.manual_seed(0)
    model, opt, loss_fn = build(torch)

    def step() -> None:
        loss = loss_fn()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return step


@timed("reference/torch_mlp_adam", "PyTorch CPU: same as train/mlp_adam", items=128, item="samples",
       requires=("torch",), tags=("reference",))
def torch_mlp(quick: bool):
    rng = _rng()
    x, y = rng.standard_normal((128, 784)).astype(np.float32), rng.integers(0, 10, 128)

    def build(torch: Any) -> tuple:
        m = _mlp(torch.nn)
        xt, yt = torch.tensor(x), torch.tensor(y)
        return m, torch.optim.Adam(m.parameters(), 1e-3), lambda: torch.nn.functional.cross_entropy(m(xt), yt)
    return _torch_step(build)


@timed("reference/torch_cnn_sgd", "PyTorch CPU: same as train/cnn_sgd", items=32, item="images", requires=("torch",),
       tags=("reference",))
def torch_cnn(quick: bool):
    rng = _rng()
    x, y = rng.standard_normal((32, 1, 28, 28)).astype(np.float32), rng.integers(0, 10, 32)

    def build(torch: Any) -> tuple:
        m = _cnn(torch.nn)
        xt, yt = torch.tensor(x), torch.tensor(y)
        return (m, torch.optim.SGD(m.parameters(), 0.01, momentum=0.9),
                lambda: torch.nn.functional.cross_entropy(m(xt), yt))
    return _torch_step(build)


@timed("reference/torch_transformer_adamw", "PyTorch CPU: same as train/transformer_adamw", items=16,
       item="sequences", requires=("torch",), tags=("reference",))
def torch_transformer(quick: bool):
    x = _rng().standard_normal((16, 64, 128)).astype(np.float32)

    def build(torch: Any) -> tuple:
        m = torch.nn.TransformerEncoderLayer(128, 4, 512, dropout=0.0, batch_first=True, activation="gelu")
        xt = torch.tensor(x)
        return m, torch.optim.AdamW(m.parameters(), 1e-3), lambda: (m(xt) ** 2).mean()
    return _torch_step(build)


# --------------------------------------------------------------------------- #
# GPU (CUDA events; listed only when a CUDA GPU is present)
# --------------------------------------------------------------------------- #
@measured("gpu/train_steps", "MLP and Transformer-layer training steps on the CuPy backend (CUDA event timing)",
          requires=("cupy",), tags=("gpu",))
def gpu_steps(quick: bool) -> dict:
    from axyvora import gpu

    if not gpu.is_available():
        raise RuntimeError("no CUDA GPU available")
    rng = _rng()
    model = _mlp().to("cuda")
    opt = ax.optim.Adam(model.parameters(), 1e-3)
    x = ax.tensor(rng.standard_normal((128, 784)).astype(np.float32), device="cuda")
    y = ax.tensor(rng.integers(0, 10, 128), device="cuda")
    out = {"mlp_adam_ms": gpu.time_kernel(_train_step(model, opt, lambda: F.cross_entropy(model(x), y)), 3,
                                          10 if quick else 50)}
    layer = nn.TransformerEncoderLayer(128, 4, 512, dropout=0.0, batch_first=True).to("cuda")
    xt = ax.tensor(rng.standard_normal((16, 64, 128)).astype(np.float32), device="cuda")
    out["transformer_fwd_bwd_ms"] = gpu.time_kernel(lambda: (layer(xt) ** 2).mean().backward(), 3,
                                                    10 if quick else 30)
    return out
