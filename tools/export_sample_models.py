"""Export a set of sample models (ONNX + .axm + viewer HTML) for graph viewers such as Netron.

    python tools/export_sample_models.py [--outdir exported_models]

Every model is trained briefly on synthetic data (so the weights are meaningful), exported
with dynamic batch where possible, and checked: when ``onnx`` / ``onnxruntime`` are installed
each ONNX file is validated with ``onnx.checker`` and run in ONNX Runtime, and the outputs are
compared with Axyvora's. A ``README.md`` with the results is written next to the files.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import axyvora as ax  # noqa: E402
import axyvora.nn as nn  # noqa: E402
from axyvora.data import datasets  # noqa: E402


def _fit(model, x, y, loss_fn, epochs=40, lr=3e-3, batch=128):
    opt = ax.optim.Adam(model.parameters(), lr=lr)
    model.train()
    rng = np.random.default_rng(0)
    for _ in range(epochs):
        idx = rng.permutation(len(x))
        for s in range(0, len(x), batch):
            b = idx[s:s + batch]
            opt.zero_grad()
            loss = loss_fn(model(ax.tensor(x[b])), ax.tensor(y[b]))
            loss.backward()
            opt.step()
    model.eval()
    return float(loss.item())


def build_models():
    """(name, description, model, example input, dynamic_batch) tuples."""
    ax.manual_seed(0)
    out = []

    # 1. MLP classifier (two moons)
    x, y = datasets.make_moons(1000, noise=0.15, seed=0)
    x = x.astype(np.float32)
    mlp = nn.Sequential(nn.Linear(2, 64), nn.ReLU(), nn.Dropout(0.1), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 2))
    _fit(mlp, x, y, nn.CrossEntropyLoss(), epochs=30)
    acc = float((mlp(ax.tensor(x)).numpy().argmax(1) == y).mean())
    out.append(("mlp_moons", f"MLP classifier, two-moons data (train accuracy {acc:.3f})", mlp, x[:4], True))

    # 2. CNN digit classifier
    xd, yd = datasets.make_digits(2000, size=16, noise=0.1, seed=0)
    cnn = nn.Sequential(
        nn.Conv2d(1, 8, 3, padding=1), nn.BatchNorm2d(8), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(8, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(), nn.Linear(16 * 4 * 4, 64), nn.GELU(), nn.Dropout(0.2), nn.Linear(64, 10),
    )
    _fit(cnn, xd, yd, nn.CrossEntropyLoss(), epochs=4, lr=2e-3, batch=64)
    acc = float((cnn(ax.tensor(xd)).numpy().argmax(1) == yd).mean())
    out.append(("cnn_digits", f"CNN digit classifier, 16x16 synthetic digits (train accuracy {acc:.3f})", cnn,
                xd[:2], True))

    # 3. the same CNN with int8 arithmetic in its Linear layers (MatMulInteger in ONNX)
    q = ax.quantization.quantize(cnn, dtype="int8")
    acc_q = float((q(ax.tensor(xd)).numpy().argmax(1) == yd).mean())
    out.append(("cnn_digits_int8", f"cnn_digits with int8 Linear layers (train accuracy {acc_q:.3f})", q, xd[:2], True))

    # 4. convolutional autoencoder (ConvTranspose2d, Sigmoid)
    ae = nn.Sequential(
        nn.Conv2d(1, 8, 3, stride=2, padding=1), nn.ReLU(), nn.Conv2d(8, 16, 3, stride=2, padding=1), nn.ReLU(),
        nn.ConvTranspose2d(16, 8, 2, stride=2), nn.ReLU(), nn.ConvTranspose2d(8, 1, 2, stride=2), nn.Sigmoid(),
    )
    target = (xd - xd.min()) / (xd.max() - xd.min())
    _fit(ae, xd, target.astype(np.float32), nn.MSELoss(), epochs=3, lr=3e-3, batch=64)
    out.append(("conv_autoencoder", "Convolutional autoencoder (Conv2d / ConvTranspose2d)", ae, xd[:2], True))

    # 5. Transformer encoder text classifier
    class TextClassifier(nn.Module):
        def __init__(self, vocab=64, d=32, n_classes=3):
            super().__init__()
            self.embed = nn.Embedding(vocab, d)
            self.pos = nn.PositionalEncoding(d)
            self.encoder = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 64, dropout=0.0, batch_first=True), 2)
            self.norm = nn.LayerNorm(d)
            self.head = nn.Linear(d, n_classes)

        def forward(self, ids):
            h = self.encoder(self.pos(self.embed(ids)))
            return self.head(self.norm(h.mean(axis=1)))

    rng = np.random.default_rng(0)
    ids = rng.integers(0, 64, size=(600, 12)).astype(np.int64)
    labels = (ids[:, 0] % 3).astype(np.int64)
    tc = TextClassifier()
    _fit(tc, ids, labels, nn.CrossEntropyLoss(), epochs=8, lr=3e-3, batch=64)
    out.append(("transformer_text_classifier", "Transformer encoder (2 layers, 4 heads) text classifier", tc,
                ids[:2], True))

    # 6. a small Llama-style causal language model (RMSNorm, RoPE, SwiGLU, grouped-query attention)
    from axyvora.llm import CausalLM, LLMConfig

    cfg = LLMConfig(arch="llama", vocab_size=256, hidden_size=64, num_layers=2, num_heads=4, num_kv_heads=2,
                    intermediate_size=128, max_position_embeddings=64)
    lm = CausalLM(cfg)
    lm.eval()
    out.append(("tiny_llama", "Llama-style causal LM, 2 layers, GQA (randomly initialised, static shape)", lm,
                rng.integers(0, 256, size=(1, 16)).astype(np.int64), False))

    # 7. GRU sequence regressor (static sequence length)
    class SeqRegressor(nn.Module):
        def __init__(self):
            super().__init__()
            self.gru = nn.GRU(1, 16, batch_first=True)
            self.head = nn.Linear(16, 1)

        def forward(self, x):
            out = self.gru(x)
            out = out[0] if isinstance(out, tuple) else out
            return self.head(out[:, -1])

    xs, ys = datasets.make_sine_waves(256, length=16, horizon=1, seed=0)[:2]
    xs = np.asarray(xs, np.float32).reshape(len(xs), 16, -1)[:, :, :1]
    ys = np.asarray(ys, np.float32).reshape(len(ys), -1)[:, :1]
    gru = SeqRegressor()
    _fit(gru, xs, ys, nn.MSELoss(), epochs=5, lr=5e-3, batch=32)
    out.append(("gru_forecaster", "GRU one-step forecaster on sine waves (sequence length 16)", gru, xs[:2], True))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="exported_models")
    args = ap.parse_args()
    os.makedirs(os.path.join(args.outdir, "views"), exist_ok=True)
    try:
        import onnx
    except ImportError:
        onnx = None
    try:
        import onnxruntime as ort
    except ImportError:
        ort = None

    rows = []
    failures = 0
    for name, desc, model, example, dyn in build_models():
        t0 = time.time()
        onnx_path = os.path.join(args.outdir, name + ".onnx")
        axm_path = os.path.join(args.outdir, name + ".axm")
        try:
            prog = ax.export(model, example, dynamic_batch=dyn, metadata={"description": desc})
        except Exception as e:  # noqa: BLE001
            print(f"FAIL  {name}: export to .axm failed: {e}")
            failures += 1
            continue
        prog.save(axm_path)
        ref = prog.session().run(example)
        ref = ref[0] if isinstance(ref, (list, tuple)) else ref
        status = []
        try:
            ax.onnx.export(prog, path=onnx_path)
        except Exception as e:  # noqa: BLE001
            print(f"FAIL  {name}: ONNX export failed: {e}")
            failures += 1
            continue
        if onnx is not None:
            onnx.checker.check_model(onnx.load(onnx_path), full_check=True)
            status.append("onnx.checker ok")
        if ort is not None:
            sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
            got = sess.run(None, {sess.get_inputs()[0].name: example})[0]
            err = float(np.abs(got - ref).max())
            tol = 2e-3 if "int8" in name else 1e-4
            ok = err <= tol
            status.append(f"ONNX Runtime max|diff| {err:.1e}" + ("" if ok else f" > {tol} FAIL"))
            failures += not ok
        ax.viewer.save_html(axm_path, os.path.join(args.outdir, "views", name + ".html"))
        g = ax.viewer.load_graph(onnx_path)
        rows.append((name, desc, len(g.nodes), g.num_parameters(), os.path.getsize(onnx_path),
                     os.path.getsize(axm_path), "; ".join(status)))
        print(f"OK    {name:<28} {len(g.nodes):4d} ONNX nodes  {'; '.join(status)}  ({time.time() - t0:.1f}s)")

    with open(os.path.join(args.outdir, "README.md"), "w", encoding="utf-8") as f:
        f.write("# Sample exported models\n\n"
                "Generated by `python tools/export_sample_models.py` with Axyvora "
                f"{ax.__version__}. Open the `.onnx` files in Netron (or any ONNX tool), and either format "
                "with `axyvora view <file>`. `views/` has standalone viewer pages made from the `.axm` files.\n\n"
                "| model | description | ONNX nodes | weight values | .onnx | .axm | checks |\n"
                "|---|---|---:|---:|---:|---:|---|\n")
        for name, desc, nodes, params, so, sa, st in rows:
            f.write(f"| `{name}` | {desc} | {nodes} | {params:,} | {so / 1e3:.1f} kB | {sa / 1e3:.1f} kB | {st} |\n")
    print(f"\n{len(rows)} models written to {os.path.abspath(args.outdir)}, {failures} failures")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
