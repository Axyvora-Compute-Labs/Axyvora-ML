"""Reference models for the compatibility tests: ``tests/data/compat/<version>/``.

Models exported by a release must keep loading, and computing the same outputs, in every later
release. Run this script with a *released* Axyvora ML to add that release's models::

    uv venv /tmp/ax && uv pip install --python /tmp/ax --no-deps numpy \\
        "https://github.com/OWNER/REPO/releases/download/vX.Y.Z/axyvora_ml-X.Y.Z-py3-none-any.whl"
    /tmp/ax/bin/python tools/make_compat_fixtures.py

For each model it writes the ``.axm`` file that release exports (with a dynamic batch axis), and
``<name>.npz`` with an input of another batch size and the output that release computed for it;
``manifest.json`` records the versions. ``vectorstore_<index>/`` are vector stores saved by the
release, and ``vectorstore.npz`` has queries with the row numbers and scores it found.
``tests/test_compat_models.py`` loads everything with the current code and requires the same outputs.
Only APIs that exist since 0.2.0 are used here, so the script runs with every release since then.
Existing directories are left alone unless ``--force``.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys

import numpy as np

import axyvora as ax
from axyvora import nn

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(HERE), "tests", "data", "compat")


class _LastStep(nn.Module):
    """LSTM over a sequence, then a linear layer on the last time step."""

    def __init__(self) -> None:
        super().__init__()
        self.rnn = nn.LSTM(8, 16, batch_first=True)
        self.head = nn.Linear(16, 3)

    def forward(self, x):
        out, _ = self.rnn(x)
        return self.head(out[:, -1])


class _BagOfWords(nn.Module):
    """Token embeddings averaged over the sequence, then a linear layer (integer input)."""

    def __init__(self) -> None:
        super().__init__()
        self.emb = nn.Embedding(50, 16)
        self.head = nn.Linear(16, 2)

    def forward(self, tokens):
        return self.head(self.emb(tokens).mean(axis=1))


def _models() -> dict:
    """name -> (model, example input, input to compute the reference output with: another batch size)."""
    rng = np.random.default_rng(0)

    def floats(*shape: int) -> np.ndarray:
        return rng.standard_normal(shape).astype(np.float32)

    out = {}
    ax.manual_seed(0)
    out["mlp"] = (nn.Sequential(nn.Linear(12, 32), nn.LayerNorm(32), nn.GELU(), nn.Dropout(0.1), nn.Linear(32, 4)),
                  floats(2, 12), floats(5, 12))
    ax.manual_seed(1)
    cnn = nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), nn.BatchNorm2d(8), nn.ReLU(), nn.MaxPool2d(2),
                        nn.Conv2d(8, 16, 3, padding=1), nn.ReLU(), nn.AvgPool2d(2), nn.Flatten(), nn.Linear(256, 5))
    cnn.train()
    for _ in range(3):  # running statistics that are not the initial zeros and ones
        cnn(ax.tensor(floats(4, 3, 16, 16) * 2 + 0.5))
    out["cnn"] = (cnn, floats(2, 3, 16, 16), floats(3, 3, 16, 16))
    ax.manual_seed(2)
    out["transformer"] = (nn.TransformerEncoderLayer(32, 4, dim_feedforward=64, dropout=0.1, activation="gelu",
                                                     batch_first=True),
                          floats(2, 10, 32), floats(3, 10, 32))
    ax.manual_seed(3)
    out["lstm"] = (_LastStep(), floats(2, 6, 8), floats(4, 6, 8))
    ax.manual_seed(4)
    out["bag_of_words"] = (_BagOfWords(), rng.integers(0, 50, (2, 7)), rng.integers(0, 50, (3, 7)))
    return out


def _vector_stores(d: str) -> None:
    """One saved store per index type, with string ids, metadata and a deleted vector."""
    from axyvora import vectordb

    rng = np.random.default_rng(5)
    x, queries = rng.standard_normal((40, 6)).astype(np.float32), rng.standard_normal((4, 6)).astype(np.float32)
    found = {"queries": queries}
    for index, kwargs in {"flat": {}, "ivf": {"nlist": 4, "nprobe": 4}, "hnsw": {"M": 4}}.items():
        store = vectordb.VectorStore(6, metric="l2", index=index, **kwargs)
        store.add(x, ids=[f"doc-{i}" for i in range(40)], metadata=[{"part": i % 4} for i in range(40)])
        store.delete(["doc-7"])
        store.save(os.path.join(d, f"vectorstore_{index}"))
        hits = store.search(queries, k=5, where={"part": [1, 3]})
        found[f"{index}_rows"] = np.array([[int(h[0].split("-")[1]) for h in row] for row in hits])
        found[f"{index}_scores"] = np.array([[h[1] for h in row] for row in hits], np.float32)
    np.savez(os.path.join(d, "vectorstore.npz"), **found)


def main(argv: list | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", default=OUT, help="the compat directory (default: tests/data/compat)")
    parser.add_argument("--force", action="store_true", help="replace this release's directory")
    args = parser.parse_args(argv)
    version = ax.__version__
    d = os.path.join(args.out, version)
    if os.path.exists(d) and not args.force:
        print(f"{d} exists (use --force to replace it)")
        return 1
    os.makedirs(d, exist_ok=True)
    names = []
    for name, (model, example, run_input) in _models().items():
        model.eval()
        path = os.path.join(d, f"{name}.axm")
        ax.export(model, ax.tensor(example), path, dynamic_batch=True)
        session = ax.load_model(path)
        got = np.asarray(session.run(run_input))
        with ax.no_grad():
            eager = model(ax.tensor(run_input)).numpy()
        np.testing.assert_allclose(got, eager, rtol=1e-5, atol=1e-6)  # the release agrees with itself
        np.savez(os.path.join(d, f"{name}.npz"), input=run_input, output=got)
        names.append(name)
        print(f"{version}/{name}.axm: {os.path.getsize(path):,} bytes, output {got.shape} {got.dtype}")
    _vector_stores(d)
    manifest = {"axyvora": version, "numpy": np.__version__, "python": platform.python_version(),
                "machine": f"{sys.platform} {platform.machine()}", "models": names}
    with open(os.path.join(d, "manifest.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(manifest, f, indent=1)
        f.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
