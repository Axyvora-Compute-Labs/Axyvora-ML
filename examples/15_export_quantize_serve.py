"""From training to production: quantize, export, serve over HTTP, query.

1. train a digit classifier;
2. int8 weight quantization (~4x smaller) and accuracy check;
3. export to a portable ``.axm`` graph with a dynamic batch dimension;
4. run it with ``InferenceSession`` (no model code needed);
5. serve it with the built-in HTTP server (micro-batching, metrics) and query it.
Run: python examples/15_export_quantize_serve.py
"""

import os
import tempfile

import numpy as np

import axyvora as ax
import axyvora.nn as nn
from axyvora.data import DataLoader, TensorDataset, datasets
from axyvora.quantization import model_size_bytes, quantize_dynamic
from axyvora.serving import ModelClient, ModelServer
from axyvora.train import Trainer

ax.manual_seed(0)
x, y = datasets.make_digits(5000, size=16, noise=0.1, seed=0, flat=True)
x_tr, y_tr, x_te, y_te = x[:4000], y[:4000], x[4000:], y[4000:]

model = nn.Sequential(nn.Linear(256, 512), nn.ReLU(), nn.Dropout(0.2), nn.Linear(512, 256), nn.ReLU(),
                      nn.Linear(256, 10))
trainer = Trainer(model, ax.optim.Adam(model.parameters(), lr=1e-3), nn.CrossEntropyLoss(),
                  metrics=["accuracy"], verbose=0)
trainer.fit(DataLoader(TensorDataset(x_tr, y_tr), batch_size=64, shuffle=True), epochs=8)
acc_fp32 = trainer.evaluate((x_te, y_te))["accuracy"]

qmodel = quantize_dynamic(model)
with ax.no_grad():
    acc_int8 = float((qmodel.eval()(ax.tensor(x_te)).argmax(-1).numpy() == y_te).mean())
print(f"fp32: {model_size_bytes(model) / 1e3:.0f} kB, accuracy {acc_fp32:.4f}")
print(f"int8: {model_size_bytes(qmodel) / 1e3:.0f} kB, accuracy {acc_int8:.4f}")

workdir = tempfile.mkdtemp()
path = os.path.join(workdir, "digits.axm")
prog = ax.export(qmodel, ax.tensor(x_te[:1]), path, dynamic_batch=True,
                 metadata={"labels": [str(i) for i in range(10)], "accuracy": acc_int8})
print(prog.summary())
print(f"wrote {path}: {os.path.getsize(path) / 1e3:.0f} kB")

session = ax.InferenceSession(path)
logits = session.run(x_te[:256])
print(f"InferenceSession accuracy on 256 images: {(logits.argmax(1) == y_te[:256]).mean():.4f}")

with ModelServer({"digits": session}, port=0, max_batch_size=64) as server:
    client = ModelClient(server.url)
    print(f"serving at {server.url}; models: {[m['name'] for m in client.models()]}")
    out = client.predict("digits", x_te[:4])["output"]
    print("predicted:", out.argmax(1).tolist(), "true:", y_te[:4].tolist())
    requests_line = [ln for ln in client.metrics().splitlines() if ln.startswith("axyvora_requests_total")]
    print("metrics:", requests_line)
    assert np.array_equal(out.argmax(1), logits[:4].argmax(1))

print("Run the same server from the CLI with:  axyvora serve digits=" + path + " --port 8080")
assert acc_int8 > acc_fp32 - 0.02
