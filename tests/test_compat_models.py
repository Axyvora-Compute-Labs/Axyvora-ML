"""Models exported by earlier releases load, and compute the same outputs, with this one.

``tests/data/compat/<version>/`` holds models exported by that release (made by
``tools/make_compat_fixtures.py`` with the release installed): the ``.axm`` file, an input whose
batch size differs from the export's example (the batch axis is dynamic), and the output that
release computed for it. Add the new release's directory when cutting a release.
"""

import json
import os

import numpy as np
import pytest

import axyvora as ax
from axyvora import vectordb
from axyvora.deploy import ExportedProgram

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "compat")


def _cases() -> list:
    cases = []
    for version in sorted(os.listdir(DATA)):
        with open(os.path.join(DATA, version, "manifest.json"), encoding="utf-8") as f:
            manifest = json.load(f)
        assert manifest["axyvora"] == version
        cases += [(version, name) for name in manifest["models"]]
    return cases


CASES = _cases()


def _reference(version: str, name: str) -> tuple:
    d = os.path.join(DATA, version)
    with np.load(os.path.join(d, f"{name}.npz")) as ref:
        return os.path.join(d, f"{name}.axm"), ref["input"], ref["output"]


def test_reference_models_of_every_release_since_0_2():
    versions = {v for v, _ in CASES}
    assert {"0.2.0", "0.3.0"} <= versions
    assert {n for v, n in CASES if v == "0.2.0"} == {"mlp", "cnn", "transformer", "lstm", "bag_of_words"}


@pytest.mark.parametrize("optimize", [False, True], ids=["plain", "optimized"])
@pytest.mark.parametrize("version,name", CASES)
def test_model_exported_by_an_earlier_release(version, name, optimize):
    path, x, expected = _reference(version, name)
    out = np.asarray(ax.load_model(path, optimize=optimize).run(x))
    assert (out.dtype, out.shape) == (expected.dtype, expected.shape)
    np.testing.assert_allclose(out, expected, rtol=1e-4, atol=1e-5)  # float32; BLAS sums vary by platform


@pytest.mark.parametrize("version,name", CASES)
def test_earlier_release_model_saved_again_by_this_one(version, name, tmp_path):
    """Read by this release, written again, read back: a model can be carried forward."""
    path, x, expected = _reference(version, name)
    again = ExportedProgram.load(path).save(str(tmp_path / f"{name}.axm"))
    np.testing.assert_allclose(np.asarray(ax.load_model(again).run(x)), expected, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("index", ["flat", "ivf", "hnsw"])
def test_vector_store_saved_by_an_earlier_release(index, tmp_path):
    d = os.path.join(DATA, "0.3.0")  # 0.2.0 has the same vectordb module
    with np.load(os.path.join(d, "vectorstore.npz")) as ref:
        queries, rows, scores = ref["queries"], ref[f"{index}_rows"], ref[f"{index}_scores"]
    store = vectordb.VectorStore.load(os.path.join(d, f"vectorstore_{index}"))
    store.save(str(tmp_path / "again"))
    for s in (store, vectordb.VectorStore.load(str(tmp_path / "again"))):
        assert len(s) == 39
        hits = s.search(queries, k=5, where={"part": [1, 3]})
        assert [[h[0] for h in row] for row in hits] == [[f"doc-{i}" for i in row] for row in rows]
        np.testing.assert_allclose([[h[1] for h in row] for row in hits], scores, rtol=1e-5, atol=1e-5)
        assert s.add(queries[:2]) == [40, 41]  # automatic ids go on where the release stopped
        assert s.search(queries[1], 1)[0][0] == 41
