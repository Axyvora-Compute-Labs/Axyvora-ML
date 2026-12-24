"""Tests for ``axyvora.supplychain``: installers, offline bundles, checksums and SBOMs."""

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import zipfile

import pytest

import axyvora as ax
from axyvora import cli, supplychain

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASH = shutil.which("bash") if sys.platform != "win32" else None


# --------------------------------------------------------------------------- #
# helpers: small fake wheels with real METADATA
# --------------------------------------------------------------------------- #
def _fake_wheel(folder, name, version, requires=(), license_expr=None, classifiers=()):
    dist = name.replace("-", "_")
    path = os.path.join(folder, f"{dist}-{version}-py3-none-any.whl")
    lines = ["Metadata-Version: 2.1", f"Name: {name}", f"Version: {version}", f"Summary: {name} for tests",
             "Author: Test Author"]
    if license_expr:
        lines.append(f"License-Expression: {license_expr}")
    lines += [f"Classifier: {c}" for c in classifiers] + [f"Requires-Dist: {r}" for r in requires]
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr(f"{dist}/__init__.py", "")
        zf.writestr(f"{dist}-{version}.dist-info/METADATA", "\n".join(lines) + "\n")
    return path


def _fake_bundle(path):
    wheels = os.path.join(path, "wheels")
    os.makedirs(wheels)
    _fake_wheel(wheels, "axyvora-ml", "9.9.9", requires=["numpy>=1.23", "scipy>=1.8; extra == 'fast'"],
                license_expr="Apache-2.0")
    _fake_wheel(wheels, "numpy", "2.0.0", classifiers=["License :: OSI Approved :: BSD License"])
    _fake_wheel(wheels, "pip", "25.0")
    lock = ["# test bundle"]
    for w in sorted(os.listdir(wheels)):
        if not w.startswith("pip-"):
            name, ver = w.split("-")[:2]
            digest = supplychain.sha256_file(os.path.join(wheels, w))
            lock.append(f"{name.replace('_', '-')}=={ver} --hash=sha256:{digest}")
    with open(os.path.join(path, "requirements.lock"), "w", encoding="utf-8") as f:
        f.write("\n".join(lock) + "\n")
    with open(os.path.join(path, "bundle.json"), "w", encoding="utf-8") as f:
        json.dump({"format": supplychain.FORMAT, "package": "axyvora-ml", "version": "9.9.9", "python": "3.12",
                   "target": "linux-x86_64"}, f)
    supplychain.write_sha256sums(path, [f"wheels/{w}" for w in os.listdir(wheels)] +
                                 ["requirements.lock", "bundle.json"])
    return path


# --------------------------------------------------------------------------- #
# installers
# --------------------------------------------------------------------------- #
def test_installers_are_rendered_for_a_repository_and_version(tmp_path):
    paths = supplychain.installers(str(tmp_path), repo="example-org/example-repo", version="1.2.3")
    assert [os.path.basename(p) for p in paths] == ["install.sh", "install.ps1"]
    for p in paths:
        text = open(p, encoding="utf-8").read()
        assert "__AXYVORA_REPO__" not in text and "__AXYVORA_VERSION__" not in text
        assert "example-org/example-repo" in text and "1.2.3" in text
        assert "SHA256SUMS" in text and "--only-binary=:all:" in text and "--require-hashes" in text
    if os.name == "posix":
        assert os.access(paths[0], os.X_OK)
    open_sh = supplychain.render_installer("install.sh", None, "1.2.3")  # repository left open: asks git
    assert "__AXYVORA_REPO__" in open_sh and "__AXYVORA_VERSION__" not in open_sh
    with pytest.raises(ValueError, match="OWNER/NAME"):
        supplychain.render_installer("install.sh", "not a repo", "1.2.3")
    with pytest.raises(ValueError, match="1.2.3"):
        supplychain.render_installer("install.sh", "a/b", "latest; rm -rf /")
    with pytest.raises(ValueError, match="install.sh or install.ps1"):
        supplychain.render_installer("install.bat", "a/b", "1.2.3")


def test_installers_default_to_this_package(tmp_path, monkeypatch):
    monkeypatch.setattr(ax, "_releases_url", lambda: "https://github.com/owner/repo/releases")
    sh = open(supplychain.installers(str(tmp_path))[0], encoding="utf-8").read()
    assert 'REPO="${AXYVORA_REPO:-owner/repo}"' in sh and f'VERSION="${{AXYVORA_VERSION:-{ax.__version__}}}"' in sh
    monkeypatch.setattr(ax, "_releases_url", lambda: None)
    with pytest.raises(ValueError, match="unknown repository"):
        supplychain.installers(str(tmp_path / "x"))


@pytest.mark.skipif(shutil.which("shellcheck") is None, reason="shellcheck is not installed")
def test_install_sh_passes_shellcheck():
    run = subprocess.run(["shellcheck", "-s", "bash", os.path.join(supplychain.HERE, "install.sh.tmpl")],
                         capture_output=True, text=True)
    assert run.returncode == 0, run.stdout


@pytest.mark.skipif(BASH is None, reason="needs bash")
def test_install_sh_parses_and_explains_its_options():
    sh = os.path.join(supplychain.HERE, "install.sh.tmpl")
    assert subprocess.run([BASH, "-n", sh]).returncode == 0
    run = subprocess.run([BASH, sh, "--help"], capture_output=True, text=True)
    assert run.returncode == 0 and "--offline DIR" in run.stdout and "--runtime" in run.stdout
    run = subprocess.run([BASH, sh, "--no-such-option"], capture_output=True, text=True)
    assert run.returncode == 1 and "unknown option" in run.stderr


# --------------------------------------------------------------------------- #
# checksums, targets
# --------------------------------------------------------------------------- #
def test_sha256sums_round_trip(tmp_path):
    (tmp_path / "a.txt").write_text("hello")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "b.bin").write_bytes(b"\x00\x01")
    supplychain.write_sha256sums(str(tmp_path), ["a.txt", os.path.join("sub", "b.bin")])
    sums = supplychain.read_sha256sums(str(tmp_path / "SHA256SUMS"))
    assert sums == {"a.txt": "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824",
                    "sub/b.bin": supplychain.sha256_file(str(tmp_path / "sub" / "b.bin"))}


def test_targets_agree_with_the_wheel_checker():
    spec = importlib.util.spec_from_file_location("check_wheels", os.path.join(ROOT, "tools", "check_wheels.py"))
    check_wheels = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(check_wheels)
    assert {k: v[0] for k, v in supplychain.TARGETS.items()} == check_wheels.PLATFORMS
    try:
        assert supplychain.current_target() in supplychain.TARGETS
    except ValueError:  # an unusual machine (musl Linux, FreeBSD): say so, never guess
        pass
    assert all(t.startswith("manylinux") for t in supplychain.TARGETS["linux-x86_64"][1])
    assert "macosx_14_0_arm64" in supplychain.TARGETS["macos-arm64"][1]


# --------------------------------------------------------------------------- #
# bundle verification and SBOMs
# --------------------------------------------------------------------------- #
def test_verify_bundle_finds_every_kind_of_tampering(tmp_path):
    good = _fake_bundle(str(tmp_path / "b"))
    assert supplychain.verify_bundle(good) == []
    wheels = os.path.join(good, "wheels")
    numpy_wheel = os.path.join(wheels, "numpy-2.0.0-py3-none-any.whl")

    def fresh(name):
        dst = str(tmp_path / name)
        shutil.copytree(good, dst)
        return dst

    b = fresh("changed")
    with open(os.path.join(b, "wheels", os.path.basename(numpy_wheel)), "ab") as f:
        f.write(b"x")
    assert supplychain.verify_bundle(b) == ["changed wheels/numpy-2.0.0-py3-none-any.whl"]
    b = fresh("missing")
    os.remove(os.path.join(b, "requirements.lock"))
    assert "missing requirements.lock" in supplychain.verify_bundle(b)
    b = fresh("extra")
    _fake_wheel(os.path.join(b, "wheels"), "evil", "1.0")
    assert supplychain.verify_bundle(b) == ["not in SHA256SUMS: wheels/evil-1.0-py3-none-any.whl",
                                            "evil-1.0-py3-none-any.whl is not pinned in requirements.lock"]
    b = fresh("relocked")
    lock = os.path.join(b, "requirements.lock")
    text = open(lock).read().replace(supplychain.sha256_file(numpy_wheel), "0" * 64)
    with open(lock, "w") as f:
        f.write(text)
    supplychain.write_sha256sums(b, [f"wheels/{w}" for w in os.listdir(os.path.join(b, "wheels"))] +
                                 ["requirements.lock", "bundle.json"])  # a consistent SHA256SUMS does not hide it
    assert supplychain.verify_bundle(b) == ["numpy-2.0.0-py3-none-any.whl: requirements.lock pins another hash"]
    assert supplychain.verify_bundle(str(tmp_path / "nothing")) == [f"{tmp_path / 'nothing'} has no SHA256SUMS: "
                                                                    "not a bundle"]


def test_sbom_of_a_bundle(tmp_path):
    b = _fake_bundle(str(tmp_path / "b"))
    doc = supplychain.sbom(bundle=b)
    assert doc["bomFormat"] == "CycloneDX" and doc["specVersion"] == "1.5"
    assert doc["serialNumber"].startswith("urn:uuid:") and doc["metadata"]["timestamp"].endswith("+00:00")
    root = doc["metadata"]["component"]
    assert (root["name"], root["version"], root["type"]) == ("axyvora-ml", "9.9.9", "application")
    assert root["licenses"] == [{"expression": "Apache-2.0"}] and root["purl"] == "pkg:pypi/axyvora-ml@9.9.9"
    comps = {c["name"]: c for c in doc["components"]}
    assert set(comps) == {"numpy", "pip"}
    assert comps["numpy"]["licenses"] == [{"license": {"name": "BSD License"}}]
    assert comps["numpy"]["hashes"] == [{"alg": "SHA-256", "content": supplychain.sha256_file(
        os.path.join(b, "wheels", "numpy-2.0.0-py3-none-any.whl"))}]
    deps = {d["ref"]: d["dependsOn"] for d in doc["dependencies"]}
    assert deps["pkg:pypi/axyvora-ml@9.9.9"] == ["pkg:pypi/numpy@2.0.0"]  # scipy is only an extra: not a dependency
    refs = {c["bom-ref"] for c in doc["components"]} | {root["bom-ref"]}
    assert all(r in refs for d in doc["dependencies"] for r in d["dependsOn"])


def test_sbom_of_this_environment():
    doc = supplychain.sbom()
    names = {c["name"].lower() for c in doc["components"]} | {doc["metadata"].get("component", {}).get("name", "")}
    assert "numpy" in names and "axyvora-ml" in names
    assert all(c["purl"].startswith("pkg:pypi/") for c in doc["components"])
    json.dumps(doc)  # JSON-ready


def test_cli_installers_bundle_verify_and_sbom(tmp_path, capsys, monkeypatch):
    assert cli.main(["installers", "-o", str(tmp_path / "inst"), "--repo", "o/r", "--release", "1.0.0"]) == 0
    assert os.path.exists(tmp_path / "inst" / "install.ps1")
    # written on Windows, install.sh must still run under bash: "\n" line endings only
    assert all(b"\r\n" not in (tmp_path / "inst" / f).read_bytes() for f in ("install.sh", "install.ps1"))
    b = _fake_bundle(str(tmp_path / "b"))
    capsys.readouterr()
    assert cli.main(["bundle", "verify", b]) == 0
    assert "ok (" in capsys.readouterr().out
    with open(os.path.join(b, "bundle.json"), "a") as f:
        f.write(" ")
    assert cli.main(["bundle", "verify", b]) == 1
    assert "changed bundle.json" in capsys.readouterr().out
    assert cli.main(["sbom", "-o", str(tmp_path / "s.json"), "--bundle", b]) == 0
    assert json.load(open(tmp_path / "s.json"))["specVersion"] == "1.5"
    assert b"\r\n" not in (tmp_path / "s.json").read_bytes()
    assert cli.main(["bundle", "create", str(b)]) == 2  # not an empty folder
    assert "not empty" in capsys.readouterr().err


def test_create_bundle_checks_its_arguments(tmp_path):
    with pytest.raises(ValueError, match="runtime bundles"):
        supplychain.create_bundle(str(tmp_path / "a"), runtime=True, small=True)
    with pytest.raises(ValueError, match="3.12"):
        supplychain.create_bundle(str(tmp_path / "a"), python="twelve")
    with pytest.raises(ValueError, match="unknown target"):
        supplychain.create_bundle(str(tmp_path / "a"), target="amiga-68k")
    wheel = _fake_wheel(str(tmp_path), "numpy", "2.0.0")
    with pytest.raises(ValueError, match="is numpy, but the bundle is for axyvora-ml"):
        supplychain.create_bundle(str(tmp_path / "b"), wheel=wheel)


def test_create_bundle_can_be_repeated_after_a_failure_and_over_an_older_bundle(tmp_path, monkeypatch, capsys):
    wheel = _fake_wheel(str(tmp_path), "axyvora-runtime", "9.9.9", requires=["numpy>=1.23"])
    numpy = ["1.0.0"]

    def download(args, what, uv=None):
        dest = args[args.index("--dest") + 1]
        _fake_wheel(dest, "pip", "25.0")
        _fake_wheel(dest, "numpy", numpy[0])
        if numpy[0] == "broken":
            raise supplychain.BundleError(f"{what} failed: no network")

    monkeypatch.setattr(supplychain, "_pip_download", download)
    monkeypatch.setattr(supplychain, "_has_pip", lambda: True)
    monkeypatch.setattr(supplychain, "current_target_or_none", lambda: "linux-x86_64")
    out = str(tmp_path / "my bundle")
    create = ["bundle", "create", out, "--runtime", "--wheel", wheel, "--platform", "linux-x86_64"]
    numpy[0] = "broken"
    assert cli.main(create) == 2 and not os.path.exists(out)  # nothing in the way of the next try
    numpy[0] = "1.0.0"
    assert cli.main(create) == 0 and supplychain.verify_bundle(out) == []
    assert f"--offline '{out}'" in capsys.readouterr().out  # can be pasted, spaces and all
    numpy[0] = "2.0.0"
    assert cli.main(create) == 2 and "--force" in capsys.readouterr().err
    assert cli.main([*create, "--force"]) == 0 and supplychain.verify_bundle(out) == []
    lock = open(os.path.join(out, "requirements.lock")).read()
    assert "numpy==2.0.0" in lock and "numpy==1.0.0" not in lock  # pip refuses a lock file with both
    _fake_wheel(os.path.join(out, "wheels"), "numpy", "1.5.0")
    with pytest.raises(supplychain.BundleError, match=r"two versions of numpy \(1.5.0, 2.0.0\)"):
        supplychain.create_bundle(out, runtime=True, wheel=wheel, target="linux-x86_64", force=True)


def test_bundle_and_sbom_errors_say_what_to_do(tmp_path, capsys):
    assert cli.main(["sbom", "--bundle", str(tmp_path)]) == 2 and "not a bundle" in capsys.readouterr().err
    assert cli.main(["bundle", "create", str(tmp_path / "b"), "--runtime", "--base-url", str(tmp_path)]) == 2
    assert "SHA256SUMS: --base-url must name the folder" in capsys.readouterr().err
    assert not (tmp_path / "b").exists()
    (tmp_path / "file").write_text("")
    assert cli.main(["bundle", "create", str(tmp_path / "file"), "--runtime"]) == 2
    assert "is a file" in capsys.readouterr().err
    # an escaped file:// URL names the same folder
    (tmp_path / "my mirror").mkdir()
    wheel = _fake_wheel(str(tmp_path / "my mirror"), "axyvora-runtime", "9.9.9")
    supplychain.write_sha256sums(str(tmp_path / "my mirror"), [os.path.basename(wheel)])
    got = supplychain._release_wheel(str(tmp_path), "axyvora-runtime", "9.9.9", (tmp_path / "my mirror").as_uri(), None)
    assert supplychain.sha256_file(got) == supplychain.sha256_file(wheel)


# --------------------------------------------------------------------------- #
# end to end: the real installer and a real bundle (slow: pip downloads NumPy)
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def release(tmp_path_factory):
    """A folder laid out like a GitHub release: the runtime wheel, SHA256SUMS and the installers."""
    sys.path.insert(0, os.path.join(ROOT, "tools"))
    try:
        import build_runtime
    finally:
        sys.path.pop(0)
    folder = tmp_path_factory.mktemp("release")
    wheel = build_runtime.build(str(folder))
    supplychain.write_sha256sums(str(folder), [os.path.basename(wheel)])
    supplychain.installers(str(folder), repo="owner/repo", version=ax.__version__)
    return str(folder), wheel


def _venv_python(venv):
    return os.path.join(venv, "Scripts", "python.exe") if os.name == "nt" else os.path.join(venv, "bin", "python")


@pytest.mark.slow
@pytest.mark.skipif(BASH is None, reason="install.sh needs bash (Windows runs install.ps1 in CI)")
def test_install_sh_installs_a_verified_wheel_and_refuses_a_tampered_one(release, tmp_path):
    folder, wheel = release
    sh = os.path.join(folder, "install.sh")
    run = subprocess.run([BASH, sh, "--runtime", "--base-url", folder, "--venv", str(tmp_path / "v"),
                          "--python", sys.executable], capture_output=True, text=True, timeout=900)
    assert run.returncode == 0, run.stdout[-2000:] + run.stderr[-2000:]
    assert f"verified {os.path.basename(wheel)}" in run.stdout and f"Installed Axyvora ML {ax.__version__} runtime" \
        in run.stdout
    out = subprocess.run([_venv_python(str(tmp_path / "v")), "-I", "-c", "import axyvora as ax; print(ax.FLAVOR)"],
                         capture_output=True, text=True)
    assert out.stdout.strip() == "runtime"

    bad = tmp_path / "bad"
    shutil.copytree(folder, bad)
    with open(bad / os.path.basename(wheel), "ab") as f:
        f.write(b"tampered")
    run = subprocess.run([BASH, sh, "--runtime", "--base-url", str(bad), "--venv", str(tmp_path / "w"),
                          "--python", sys.executable], capture_output=True, text=True, timeout=900)
    assert run.returncode == 1 and "does not match SHA256SUMS" in run.stderr
    assert not os.path.exists(os.path.join(str(tmp_path / "w"), "lib")) or subprocess.run(
        [_venv_python(str(tmp_path / "w")), "-I", "-c", "import axyvora"], capture_output=True).returncode != 0


@pytest.mark.slow
@pytest.mark.skipif(BASH is None, reason="install.sh needs bash (Windows runs install.ps1 in CI)")
def test_offline_bundle_round_trip_without_network(release, tmp_path):
    folder, wheel = release
    if not supplychain._has_pip() and shutil.which("uv") is None:
        pytest.skip("making a bundle needs pip or uv")
    bundle = supplychain.create_bundle(str(tmp_path / "bundle"), runtime=True, wheel=wheel)
    assert bundle.info["package"] == "axyvora-runtime" and any(w.startswith("numpy-") for w in bundle.wheels)
    assert supplychain.verify_bundle(bundle.path) == []
    lock = open(os.path.join(bundle.path, "requirements.lock")).read()
    assert "axyvora-runtime==" in lock and "--hash=sha256:" in lock
    env = dict(os.environ, PIP_INDEX_URL="http://127.0.0.1:9/simple", PIP_DISABLE_PIP_VERSION_CHECK="1")
    run = subprocess.run([BASH, os.path.join(bundle.path, "install.sh"), "--offline", bundle.path,
                          "--venv", str(tmp_path / "v"), "--python", sys.executable],
                         capture_output=True, text=True, timeout=900, env=env)
    assert run.returncode == 0, run.stdout[-2000:] + run.stderr[-2000:]
    assert "files checked" in run.stdout
    out = subprocess.run([_venv_python(str(tmp_path / "v")), "-I", "-c", "import axyvora as ax; print(ax.FLAVOR)"],
                         capture_output=True, text=True)
    assert out.stdout.strip() == "runtime"
