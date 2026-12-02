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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--json")
    args = parser.parse_args()
    env = {"python": platform.python_version(), "numpy": np.__version__, "axyvora": ax.__version__,
           "torch": getattr(torch, "__version__", None), "cpu_count": os.cpu_count(), "machine": platform.machine()}
    print(json.dumps(env))
    results = {"env": env}
    for name, fn in [("mlp_train_step (128x784 -> 512 -> 256 -> 10, Adam)", mlp_train),
                     ("small_mlp_functional_step (64x8 -> 32 -> 32 -> 3)", small_mlp_jit),
                     ("cnn_train_step (32x1x28x28, 2 conv + fc, SGD)", cnn_train),
                     ("transformer_layer_train_step (16x64x128, 4 heads)", transformer_train),
                     ("mlp_inference (ms per call)", inference)]:
        r = fn(args.quick)
        results[name] = r
        print(f"{name}:  " + "  ".join(f"{k}={v:.2f}ms" for k, v in r.items()))
    if args.json:
        with open(args.json, "w") as f:
            json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
