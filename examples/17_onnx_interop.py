"""ONNX interoperability: export to ONNX, run anywhere, import back and fine-tune.

1. train a small CNN digit classifier;
2. export it (fp32 and int8) to ONNX with a dynamic batch dimension — no extra
   dependency needed, Axyvora writes the protobuf itself;
3. if ONNX Runtime is installed, run the file there and compare;
4. import the ONNX file back as an ``nn.Module`` and fine-tune it;
5. load the ONNX file as an ``InferenceSession`` (the same runtime the HTTP
   server and CLI use: ``axyvora serve digits.onnx``).
Run: python examples/17_onnx_interop.py
"""

import os
import tempfile

import numpy as np

import axyvora as ax
import axyvora.nn as nn
from axyvora.data import DataLoader, TensorDataset, datasets
from axyvora.quantization import quantize_dynamic
from axyvora.train import Trainer

ax.manual_seed(0)
x, y = datasets.make_digits(3000, size=16, noise=0.1, seed=0)  # (N, 1, 16, 16) images
x_tr, y_tr, x_te, y_te = x[:2500], y[:2500], x[2500:], y[2500:]

model = nn.Sequential(
    nn.Conv2d(1, 8, 3, padding=1), nn.BatchNorm2d(8), nn.ReLU(), nn.MaxPool2d(2),
    nn.Conv2d(8, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
    nn.Flatten(), nn.Linear(16 * 4 * 4, 64), nn.GELU(), nn.Linear(64, 10),
)
trainer = Trainer(model, ax.optim.Adam(model.parameters(), lr=2e-3), nn.CrossEntropyLoss(),
                  metrics=["accuracy"], verbose=0)
trainer.fit(DataLoader(TensorDataset(x_tr, y_tr), batch_size=64, shuffle=True), epochs=6)
model.eval()
with ax.no_grad():
    ref_logits = model(ax.tensor(x_te)).numpy()
acc = float((ref_logits.argmax(1) == y_te).mean())
print(f"trained CNN: test accuracy {acc:.4f}")

workdir = tempfile.mkdtemp()
fp32_path = os.path.join(workdir, "digits.onnx")
int8_path = os.path.join(workdir, "digits_int8.onnx")
ax.onnx.export(model, x_te[:1], fp32_path, dynamic_batch=True, metadata={"labels": list(range(10))})
qmodel = quantize_dynamic(model, layer_types=[nn.Linear, nn.Conv2d])
ax.onnx.export(qmodel, x_te[:1], int8_path, dynamic_batch=True)
print(f"wrote {fp32_path}: {os.path.getsize(fp32_path) / 1e3:.1f} kB")
print(f"wrote {int8_path}: {os.path.getsize(int8_path) / 1e3:.1f} kB (int8 weights + DequantizeLinear)")

try:
    os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")  # else its official builds send usage data to Microsoft
    import onnxruntime as ort
except ImportError:
    print("onnxruntime not installed: skipping the cross-runtime check (pip install onnxruntime)")
else:
    sess = ort.InferenceSession(fp32_path, providers=["CPUExecutionProvider"])
    ort_logits = sess.run(None, {"input": x_te})[0]
    err = float(np.abs(ort_logits - ref_logits).max())
    print(f"ONNX Runtime {ort.__version__}: max |difference| vs Axyvora = {err:.2e}")
    assert err < 1e-4

# import the ONNX file back: a regular Module whose weights are trainable Parameters
imported = ax.onnx.load(fp32_path)
print(f"imported: {imported.extra_repr()}")
with ax.no_grad():
    assert np.allclose(imported(x_te).numpy(), ref_logits, atol=1e-4)
opt = ax.optim.SGD(imported.parameters(), lr=1e-2)
loss_fn = nn.CrossEntropyLoss()
xb, yb = ax.tensor(x_tr[:256]), ax.tensor(y_tr[:256])
before = float(loss_fn(imported(xb), yb).item())
for _ in range(20):
    opt.zero_grad()
    loss = loss_fn(imported(xb), yb)
    loss.backward()
    opt.step()
print(f"fine-tuning the imported model: loss {before:.4f} -> {float(loss.item()):.4f}")
assert float(loss.item()) < before

# the ONNX file as a production InferenceSession (dynamic batch preserved)
session = ax.load_model(int8_path)
print(session)
q_acc = float((session.run(x_te).argmax(1) == y_te).mean())
print(f"int8 ONNX model through InferenceSession: accuracy {q_acc:.4f}")
assert session.dynamic_batch and q_acc > acc - 0.02 and acc > 0.9
print("Serve it with:  axyvora serve digits=" + int8_path + " --port 8080")
