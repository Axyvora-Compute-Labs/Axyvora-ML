"""Tests for ``axyvora.firmware``: C generation, memory accounting, host verification and bundles."""

import json
import os
import zipfile

import numpy as np
import pytest

import axyvora as ax
from axyvora import cli, firmware, nn

HAS_CC = firmware.find_compiler() is not None
needs_cc = pytest.mark.skipif(not HAS_CC, reason="no C compiler on this machine")


def mlp(*acts, sizes=(6, 16, 8, 3), bias=True):
    ax.manual_seed(0)
    layers = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1], bias=bias))
        if i < len(acts):
            layers.append(acts[i])
    return nn.Sequential(*layers)


def example(n=6):
    return ax.tensor(np.zeros((1, n), np.float32))


def test_targets_are_sorted_and_host_has_no_budget():
    names = [t.name for t in firmware.targets()]
    assert names[-1] == "host" and set(names) == set(firmware.TARGETS)
    flashes = [t.flash_bytes for t in firmware.targets()[:-1]]
    assert flashes == sorted(flashes)


def test_build_writes_files_and_accounts_memory(tmp_path):
    model = mlp(nn.ReLU(), nn.Tanh())
    fw = firmware.build(model, str(tmp_path), example_inputs=example(), name="net")
    assert {"net.h", "net.c", "net_test.c", "Makefile", "README.md", "manifest.json"} <= set(os.listdir(tmp_path))
    weights = 6 * 16 + 16 + 16 * 8 + 8 + 8 * 3 + 3
    assert fw.flash_bytes == 4 * weights
    assert fw.ram_bytes == 2 * 4 * 16  # two float buffers of the widest layer
    assert fw.fits and fw.input_size == 6 and fw.output_size == 3
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["flash_bytes"] == fw.flash_bytes and manifest["layers"] == fw.layers
    header = (tmp_path / "net.h").read_text()
    assert "#define NET_INPUT_SIZE 6" in header and "int net_predict(const float *input, float *output);" in header
    assert "malloc" not in (tmp_path / "net.c").read_text()


def test_int8_quarters_weight_storage(tmp_path):
    model = mlp(nn.ReLU(), nn.ReLU(), bias=False)
    f32 = firmware.build(model, str(tmp_path / "f"), example_inputs=example())
    q8 = firmware.build(model, str(tmp_path / "q"), example_inputs=example(), quantize="int8")
    n = 6 * 16 + 16 * 8 + 8 * 3
    assert f32.flash_bytes == 4 * n and q8.flash_bytes == n + 4 * (16 + 8 + 3)
    assert 0 < q8.quantization_error < 0.05


def test_simulate_matches_the_model():
    model = mlp(nn.GELU(), nn.SiLU())
    x = np.random.default_rng(0).standard_normal((5, 6)).astype(np.float32)
    with ax.no_grad():
        ref = model(ax.tensor(x)).numpy()
    np.testing.assert_allclose(firmware.simulate(model, x, example_inputs=example()), ref, rtol=1e-5, atol=1e-5)
    q = firmware.simulate(model, x, quantize="int8", example_inputs=example())
    assert np.abs(q - ref).max() < 0.05


def test_accepts_axm_files_and_bytes(tmp_path):
    model = mlp(nn.ReLU(), nn.ReLU())
    path = str(tmp_path / "m.axm")
    ax.export(model, example(), path)
    a = firmware.build(path, str(tmp_path / "a"))
    with open(path, "rb") as f:
        b = firmware.build(f.read(), str(tmp_path / "b"))
    assert a.flash_bytes == b.flash_bytes and a.layers == b.layers


def test_budget_is_enforced(tmp_path):
    big = mlp(nn.ReLU(), sizes=(256, 256, 10))
    with pytest.raises(firmware.FirmwareError, match="does not fit cortex-m0plus"):
        firmware.build(big, str(tmp_path / "x"), example_inputs=example(256), target="cortex-m0plus")
    fw = firmware.build(big, str(tmp_path / "y"), example_inputs=example(256), target="cortex-m0plus", strict=False)
    assert not fw.fits and "NO" in fw.summary()
    custom = firmware.Target("tiny", "a custom part", flash_bytes=10**6, ram_bytes=4096)
    assert firmware.build(big, str(tmp_path / "z"), example_inputs=example(256), target=custom).fits


@pytest.mark.parametrize("bad, match", [
    ({"name": "1abc"}, "C identifier"), ({"name": "int"}, "C identifier"), ({"name": "_x"}, "C identifier"),
    ({"quantize": "int4"}, "quantize"), ({"target": "pdp11"}, "unknown target"),
])
def test_rejects_bad_options(tmp_path, bad, match):
    with pytest.raises(firmware.FirmwareError, match=match):
        firmware.build(mlp(nn.ReLU()), str(tmp_path), example_inputs=example(), **bad)


class Residual(nn.Module):
    def __init__(self):
        super().__init__()
        self.a, self.b = nn.Linear(4, 4), nn.Linear(4, 4)

    def forward(self, x):
        return self.b(self.a(x)) + x


def test_rejects_models_that_are_not_chains(tmp_path):
    with pytest.raises(firmware.FirmwareError, match="straight chains|not supported|second runtime input"):
        firmware.build(Residual(), str(tmp_path), example_inputs=example(4))
    conv = nn.Sequential(nn.Conv2d(1, 2, 3), nn.Flatten(), nn.Linear(8, 2))
    with pytest.raises(firmware.FirmwareError, match="not supported"):
        firmware.build(conv, str(tmp_path), example_inputs=ax.tensor(np.zeros((1, 1, 4, 4), np.float32)))


@needs_cc
@pytest.mark.parametrize("quantize", [None, "int8"])
@pytest.mark.parametrize("acts", [
    (nn.ReLU(), nn.Tanh()), (nn.LeakyReLU(0.2), nn.Sigmoid()), (nn.GELU(), nn.SiLU()),
    (nn.GELU(approximate="tanh"), nn.ReLU(), nn.Softmax(-1)),
])
def test_c_output_matches_numpy(tmp_path, quantize, acts):
    model = nn.Sequential(nn.Flatten(), *mlp(*acts))
    fw = firmware.build(model, str(tmp_path), example_inputs=ax.tensor(np.zeros((1, 2, 3), np.float32)),
                        quantize=quantize, name="net")
    report = firmware.verify(fw)
    assert report["ok"] and report["cases"] == 8 and report["max_abs_error"] < 1e-4


@needs_cc
def test_verify_detects_wrong_code(tmp_path):
    fw = firmware.build(mlp(nn.ReLU(), nn.ReLU()), str(tmp_path), example_inputs=example(), name="net")
    src = (tmp_path / "net.c").read_text()
    (tmp_path / "net.c").write_text(src.replace("y[o] = acc;", "y[o] = acc + 0.5f;"))
    with pytest.raises(firmware.FirmwareError, match="disagree"):
        firmware.verify(fw)
    (tmp_path / "net.c").write_text(src.replace("return 0;\n}", "}"))  # -Werror: control reaches end
    with pytest.raises(firmware.FirmwareError, match="compiling"):
        firmware.verify(str(tmp_path))


def test_verify_without_compiler_or_manifest(tmp_path, monkeypatch):
    with pytest.raises(firmware.FirmwareError, match="manifest"):
        firmware.verify(str(tmp_path))
    firmware.build(mlp(nn.ReLU()), str(tmp_path), example_inputs=example())
    monkeypatch.setattr(firmware, "find_compiler", lambda: None)
    with pytest.raises(firmware.FirmwareError, match="no C compiler"):
        firmware.verify(str(tmp_path))


def test_bundles_detect_tampering_and_bad_keys(tmp_path):
    fw = firmware.build(mlp(nn.ReLU()), str(tmp_path / "fw"), example_inputs=example(), name="net")
    path = firmware.bundle(fw, str(tmp_path / "net.axfw"), key=b"secret", version="2.1.0")
    m = firmware.verify_bundle(path, key=b"secret")
    assert m["version"] == "2.1.0" and m["target"] == "cortex-m4f" and "net_test.c" not in m["files"]
    with pytest.raises(firmware.FirmwareError, match="signature"):
        firmware.verify_bundle(path, key=b"wrong")
    unsigned = firmware.bundle(fw, str(tmp_path / "u.axfw"))
    firmware.verify_bundle(unsigned)
    with pytest.raises(firmware.FirmwareError, match="signature"):
        firmware.verify_bundle(unsigned, key=b"secret")

    tampered = tmp_path / "t.axfw"
    with zipfile.ZipFile(path) as src, zipfile.ZipFile(tampered, "w") as dst:
        for item in src.namelist():
            data = src.read(item)
            dst.writestr(item, data.replace(b"return 0;", b"return 1;") if item == "net.c" else data)
    with pytest.raises(firmware.FirmwareError, match="SHA-256"):
        firmware.verify_bundle(str(tampered), key=b"secret")
    extra = tmp_path / "e.axfw"
    with zipfile.ZipFile(path) as src, zipfile.ZipFile(extra, "w") as dst:
        for item in src.namelist():
            dst.writestr(item, src.read(item))
        dst.writestr("payload.bin", b"x")
    with pytest.raises(firmware.FirmwareError, match="do not match"):
        firmware.verify_bundle(str(extra))



def test_bundle_with_source_date_epoch_is_byte_identical(tmp_path, monkeypatch):
    """Reproducible builds: with ``SOURCE_DATE_EPOCH`` a bundle's entries carry that time and fixed permissions,
    not the files' modification times, so bundling the same firmware again gives the same bytes."""
    import hashlib

    fw = firmware.build(mlp(nn.ReLU()), str(tmp_path / "fw"), example_inputs=example(), name="net")
    monkeypatch.setenv("SOURCE_DATE_EPOCH", "1765843200")  # 2025-12-16 00:00:00 UTC
    first = firmware.bundle(fw, str(tmp_path / "a.axfw"), key=b"k", version="1.0.0")
    for f in os.listdir(fw.directory):  # the build is touched, as a copy or a checkout would do
        os.utime(os.path.join(fw.directory, f), (1_600_000_000, 1_600_000_000))
    second = firmware.bundle(fw, str(tmp_path / "b.axfw"), key=b"k", version="1.0.0")
    digest = [hashlib.sha256(open(p, "rb").read()).hexdigest() for p in (first, second)]
    assert digest[0] == digest[1]
    with zipfile.ZipFile(first) as zf:
        assert {i.date_time for i in zf.infolist()} == {(2025, 12, 16, 0, 0, 0)}
        assert {i.external_attr >> 16 for i in zf.infolist()} == {0o644}
    assert firmware.verify_bundle(first, key=b"k")["version"] == "1.0.0"

def test_cli(tmp_path, capsys, monkeypatch):
    path = str(tmp_path / "m.axm")
    ax.export(mlp(nn.ReLU(), nn.ReLU()), example(), path)
    assert cli.main(["firmware", "targets"]) == 0
    assert "cortex-m4f" in capsys.readouterr().out
    out_dir = str(tmp_path / "fw")
    assert cli.main(["firmware", "build", path, "-o", out_dir, "--quantize", "int8", "--name", "net"]
                    + (["--verify"] if HAS_CC else [])) == 0
    assert "fits: yes" in capsys.readouterr().out
    monkeypatch.setenv("AXYVORA_FIRMWARE_KEY", "k")
    bundle = str(tmp_path / "net.axfw")
    assert cli.main(["firmware", "bundle", out_dir, "-o", bundle, "--release", "3.0.0"]) == 0
    assert cli.main(["firmware", "check", bundle]) == 0
    assert "3.0.0" in capsys.readouterr().out
    monkeypatch.setenv("AXYVORA_FIRMWARE_KEY", "other")
    assert cli.main(["firmware", "check", bundle]) == 1
    assert "signature" in capsys.readouterr().err
    assert cli.main(["firmware", "build", path, "-o", out_dir, "--target", "nope"]) == 1
