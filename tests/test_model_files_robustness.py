"""Damaged and hostile model files: a clear ValueError, no code execution, no runaway time or memory."""

import io
import json
import struct
import zipfile

import numpy as np
import pytest

import axyvora as ax
from axyvora import nn
from axyvora.deploy import ExportedProgram, InferenceSession, export

X = np.arange(8, dtype=np.float32).reshape(2, 4)


@pytest.fixture(scope="module")
def axm():
    ax.manual_seed(0)
    return export(nn.Sequential(nn.Linear(4, 5), nn.ReLU(), nn.Linear(5, 3)), X, dynamic_batch=True).to_bytes()


def _rebuild(data, manifest=None, weights=None):
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        m, w = json.loads(zf.read("graph.json")), zf.read("weights.safetensors")
    if manifest:
        m = manifest(m) or m
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("graph.json", m if isinstance(m, str) else json.dumps(m))
        zf.writestr("weights.safetensors", w if weights is None else weights)
    return out.getvalue()


def test_truncated_and_bit_flipped_files_never_load_as_something_else(axm):
    want = InferenceSession(axm).run(X)
    rng = np.random.default_rng(0)
    damaged = [axm[:n] for n in rng.integers(0, len(axm), 60)]
    for pos in rng.integers(0, len(axm), 300):
        data = bytearray(axm)
        data[pos] ^= 1 << int(rng.integers(8))
        damaged.append(bytes(data))
    refused = 0
    for data in damaged:
        try:
            got = InferenceSession(data).run(X)
        except ValueError:
            refused += 1
        else:  # the flip hit a date or another field without effect
            np.testing.assert_array_equal(got, want)
    assert refused > 250


def _node(i, **changes):
    return lambda m: m["graph"]["nodes"][i].update(changes)


GRAPHS = {
    "not an object": lambda m: "[1]", "nested": lambda m: "[" * 100_000,
    "no graph": lambda m: {"format": m["format"]},
    "huge value id": lambda m: (_node(-1, out=10 ** 9)(m), m["graph"].update(outputs=[10 ** 9])) and None,
    "negative value id": _node(0, out=-3),
    "cycle": lambda m: _node(0, inputs=[m["graph"]["nodes"][-1]["out"]])(m),
    "undefined input": _node(0, inputs=[999]), "text input": _node(0, inputs=["a"]),
    "defined twice": lambda m: _node(1, out=m["graph"]["nodes"][0]["out"])(m),
    "undefined output": lambda m: m["graph"].update(outputs=[777]),
    "attributes": _node(0, attrs=[1]), "unknown attribute": _node(0, attrs={"a": {"zz": 1}}),
    "missing weight": lambda m: m["graph"].update(constants={k: "nope" for k in m["graph"]["constants"]}),
    "object dtype": lambda m: m["inputs"][0].update(dtype="object"),
    "negative shape": lambda m: m["inputs"][0].update(shape=[-1, 4]),
    "too few outputs": lambda m: m.update(outputs=[]), "output tree": lambda m: m.update(output_tree={"x": 1}),
}


@pytest.mark.parametrize("case", GRAPHS)
def test_malformed_graphs_are_refused(axm, case):
    data = _rebuild(axm, GRAPHS[case])
    for load in (InferenceSession, ExportedProgram.from_bytes):
        with pytest.raises(ValueError, match="model|valid .axm"):
            load(data)


@pytest.mark.parametrize("header", [
    b"[1]", b"{", b'{"a":{"dtype":"F32"}}', b'{"a":{"dtype":"F32","shape":[4],"data_offsets":[-16,0]}}',
    b'{"a":{"dtype":"F32","shape":[4611686018427387904,4],"data_offsets":[0,0]}}',
    b'{"a":{"dtype":"F32","shape":[-1,-4],"data_offsets":[0,16]}}',
    b'{"a":{"dtype":[],"shape":[4],"data_offsets":[0,16]}}',
    b'{"a":{"dtype":"F32","shape":[16],"data_offsets":[0,64]},"b":{"dtype":"F32","shape":[16],"data_offsets":[0,64]}}',
], ids=range(8))
def test_malformed_safetensors_are_refused(tmp_path, header):
    path = tmp_path / "w.safetensors"
    path.write_bytes(struct.pack("<Q", len(header)) + header + bytes(64))
    with pytest.raises(ValueError):
        ax.load_safetensors(str(path))


def test_zip_bomb_is_not_unpacked(axm):
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("graph.json", b" " * (80 << 20))
        zf.writestr("weights.safetensors", b"")
    with pytest.raises(ValueError, match="would unpack"):
        InferenceSession(out.getvalue())


def test_error_names_the_file(tmp_path):
    path = tmp_path / "broken.axm"
    path.write_bytes(b"nope")
    with pytest.raises(ValueError, match="broken.axm: not a valid .axm file"):
        InferenceSession(str(path))


def test_export_refuses_duplicate_names():
    with pytest.raises(ValueError, match="output_names must be different"):
        export(lambda x: (x + 2, x + 1), X, output_names=["a", "a"])
    with pytest.raises(ValueError, match="input_names must be different"):
        export(lambda a, b: a + b, (X, X), input_names=["x", "x"])


def test_missing_named_input():
    sess = InferenceSession(export(lambda a, b: a + b, (X, X), input_names=["a", "b"]))
    with pytest.raises(ValueError, match=r"missing inputs \['b'\]"):
        sess.run(a=X)
