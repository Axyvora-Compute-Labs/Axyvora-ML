"""Verified installs of Axyvora ML: installers, offline (air-gapped) bundles, checksums and SBOMs.

For organisations that must know exactly what they install, and machines without internet access::

    axyvora installers -o dist/                     # install.sh and install.ps1 for this release
    axyvora bundle create bundle/                   # this machine's Python and platform, every dependency
    axyvora bundle create bundle/ --python 3.12 --platform linux-x86_64     # for another machine (uses uv)
    axyvora bundle verify bundle/                   # every checksum and hash, before it is installed
    bash bundle/install.sh --offline bundle/        # on the air-gapped machine (Windows: install.ps1 -Offline)
    axyvora sbom -o sbom.cdx.json                   # CycloneDX SBOM of this environment (or --bundle DIR)

    from axyvora import supplychain
    b = supplychain.create_bundle("bundle", runtime=True)
    assert supplychain.verify_bundle("bundle") == []   # every file matches its SHA-256

A bundle holds the Axyvora wheel and every dependency as wheels (nothing is compiled on the target),
``requirements.lock`` pinning each file by its SHA-256 (installed with ``pip --require-hashes``),
``SHA256SUMS`` over every file, a CycloneDX ``sbom.cdx.json``, ``bundle.json`` (what it was made for) and
the installers. The Axyvora wheel is checked against the release's ``SHA256SUMS`` before it goes in.
Only the standard library and pip are used, so this facet is part of the runtime package as well.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.parse
import urllib.request
import uuid
import zipfile
from email.parser import HeaderParser
from typing import Iterable, Optional

from .._version import __version__

__all__ = ["TARGETS", "BundleError", "Bundle", "current_target", "render_installer", "installers",
           "create_bundle", "verify_bundle", "sbom", "sha256_file", "write_sha256sums", "read_sha256sums"]

HERE = os.path.dirname(os.path.abspath(__file__))
FORMAT = "axyvora-bundle/1"
_PLACEHOLDERS = ("__AXYVORA_REPO__", "__AXYVORA_VERSION__")


def _manylinux(arch: str) -> list:
    tags = [f"manylinux_2_{minor}_{arch}" for minor in range(28, 16, -1)] + [f"manylinux2014_{arch}"]
    return tags + ([f"manylinux2010_{arch}", f"manylinux1_{arch}"] if arch == "x86_64" else [])


def _macos(arch: str) -> list:
    versions = ["14_0", "13_0", "12_0", "11_0"] + ([f"10_{m}" for m in range(15, 8, -1)] if arch == "x86_64" else [])
    archs = (arch, "universal2") + (("intel", "universal") if arch == "x86_64" else ())
    return [f"macosx_{v}_{a}" for v in versions for a in archs]


#: Install targets: name -> (uv's --python-platform, pip's --platform tags). Linux means glibc 2.28 or newer
#: (RHEL 8, Debian 10, Ubuntu 20.04 and later); macOS means 14 or newer, as tools/check_wheels.py checks.
TARGETS = {
    "linux-x86_64": ("x86_64-unknown-linux-gnu", _manylinux("x86_64")),
    "linux-aarch64": ("aarch64-unknown-linux-gnu", _manylinux("aarch64")),
    "macos-arm64": ("aarch64-apple-darwin", _macos("arm64")),
    "macos-x86_64": ("x86_64-apple-darwin", _macos("x86_64")),
    "windows-amd64": ("x86_64-pc-windows-msvc", ["win_amd64"]),
    "windows-arm64": ("aarch64-pc-windows-msvc", ["win_arm64"]),
}


class BundleError(RuntimeError):
    """A bundle could not be made (a download, the resolution or a checksum failed)."""


def current_target() -> str:
    """This machine's entry in :data:`TARGETS` (``ValueError`` on another platform, such as Alpine)."""
    machine = platform.machine().lower()
    arch = {"amd64": "x86_64", "x86_64": "x86_64", "arm64": "arm64", "aarch64": "aarch64"}.get(machine, machine)
    if sys.platform.startswith("linux"):
        name = f"linux-{'aarch64' if arch == 'arm64' else arch}"
    elif sys.platform == "darwin":
        name = f"macos-{'arm64' if arch in ('arm64', 'aarch64') else arch}"
    elif sys.platform == "win32":
        name = f"windows-{'arm64' if arch in ('arm64', 'aarch64') else 'amd64'}"
    else:
        name = f"{sys.platform}-{arch}"
    if name not in TARGETS:
        raise ValueError(f"no bundle target for this machine ({name}); choose one of {', '.join(TARGETS)}")
    return name


# --------------------------------------------------------------------------- #
# checksums
# --------------------------------------------------------------------------- #
def sha256_file(path: str) -> str:
    """Hex SHA-256 of a file, read in 1 MiB blocks."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_sha256sums(root: str, files: Iterable[str], name: str = "SHA256SUMS") -> str:
    """Write ``<sha256>  <path>`` lines (paths relative to ``root``, with ``/``) in the ``sha256sum`` format."""
    lines = []
    for rel in sorted(set(files)):
        lines.append(f"{sha256_file(os.path.join(root, rel))}  {rel.replace(os.sep, '/')}")
    out = os.path.join(root, name)
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    return out


def read_sha256sums(path: str) -> dict:
    """``{relative path: sha256}`` from a ``SHA256SUMS`` file (``sha256sum`` and ``shasum`` formats)."""
    sums = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                digest, name = line.split(None, 1)
                sums[name.strip().lstrip("*")] = digest.lower()
    return sums


# --------------------------------------------------------------------------- #
# installers
# --------------------------------------------------------------------------- #
def _repo_from_metadata() -> Optional[str]:
    from .. import _releases_url

    url = _releases_url() or ""
    m = re.match(r"https://github\.com/([^/]+/[^/]+)/releases$", url)
    return m.group(1) if m else None


def render_installer(name: str, repo: Optional[str], version: str) -> str:
    """The text of ``install.sh`` or ``install.ps1`` for release ``version`` of GitHub repository ``repo``
    (``None`` leaves it open: the script then asks git, or needs ``--base-url``)."""
    if name not in ("install.sh", "install.ps1"):
        raise ValueError(f"no installer named {name!r}: install.sh or install.ps1")
    if repo is not None and not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repo):
        raise ValueError(f"repo must be OWNER/NAME, not {repo!r}")
    if not re.fullmatch(r"\d+\.\d+\.\d+([a-z0-9.+-]*)?", version):
        raise ValueError(f"version must look like 1.2.3, not {version!r}")
    with open(os.path.join(HERE, name + ".tmpl"), encoding="utf-8") as f:
        text = f.read()
    if repo is not None:
        text = text.replace("__AXYVORA_REPO__", repo)
    return text.replace("__AXYVORA_VERSION__", version)


def installers(outdir: str, repo: Optional[str] = None, version: Optional[str] = None, *,
               require_repo: bool = True) -> list:
    """Write ``install.sh`` and ``install.ps1`` for ``version`` (default: this one) of ``repo``
    (default: the GitHub repository in this package's metadata) into ``outdir``; returns the paths."""
    repo = repo or _repo_from_metadata()
    if not repo and require_repo:
        raise ValueError("unknown repository: pass repo='OWNER/NAME' (the package metadata has no GitHub link)")
    version = (version or __version__).lstrip("v")
    os.makedirs(outdir, exist_ok=True)
    paths = []
    for name in ("install.sh", "install.ps1"):
        path = os.path.join(outdir, name)
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.write(render_installer(name, repo, version))
        if name.endswith(".sh"):
            os.chmod(path, 0o755)
        paths.append(path)
    return paths


# --------------------------------------------------------------------------- #
# bundles
# --------------------------------------------------------------------------- #
def _canonical(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _wheel_name_version(filename: str) -> tuple:
    parts = os.path.basename(filename)[:-4].split("-")
    if len(parts) < 5:
        raise BundleError(f"not a wheel file name: {filename}")
    return _canonical(parts[0]), parts[1]


class Bundle:
    """A bundle on disk: ``path``, what it was made for (``info``, from ``bundle.json``) and its wheels."""

    def __init__(self, path: str) -> None:
        self.path = os.path.abspath(path)
        with open(os.path.join(self.path, "bundle.json"), encoding="utf-8") as f:
            self.info = json.load(f)
        self.wheels = sorted(os.listdir(os.path.join(self.path, "wheels")))

    @property
    def size(self) -> int:
        return sum(os.path.getsize(os.path.join(self.path, "wheels", w)) for w in self.wheels)

    def __repr__(self) -> str:
        i = self.info
        return (f"Bundle({self.path!r}: {i['package']} {i['version']} for Python {i['python']} on {i['target']}, "
                f"{len(self.wheels)} wheels, {self.size / 1e6:.0f} MB)")


def _run(cmd: list, what: str, env: Optional[dict] = None) -> str:
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env)
    if proc.returncode != 0:
        tail = "\n".join((proc.stderr or proc.stdout).strip().splitlines()[-12:])
        raise BundleError(f"{what} failed:\n{tail}")
    return proc.stdout


def _fetch(url: str, dest: str) -> None:
    if os.path.isdir(url) or url.startswith("file://") or not re.match(r"https?://", url):
        # url2pathname also turns file:///C:/files into C:\files on Windows
        src = urllib.request.url2pathname(urllib.parse.urlsplit(url).path) if url.startswith("file://") else url
        if not os.path.isfile(src):
            raise BundleError(f"there is no {src}: --base-url must name the folder of a release (the wheel and "
                              "SHA256SUMS)")
        shutil.copyfile(src, dest)
        return
    try:
        with urllib.request.urlopen(url, timeout=120) as r, open(dest, "wb") as f:  # noqa: S310 - https only
            shutil.copyfileobj(r, f)
    except OSError as e:
        raise BundleError(f"could not download {url}: {e}\nCheck the connection (behind a proxy, set HTTPS_PROXY) and "
                          "that this version is released (--release X.Y.Z), or use a mirror of the release's files "
                          "(--base-url URL or folder) or a local wheel (--wheel PATH)") from e


def _release_wheel(dest_dir: str, dist: str, version: str, base_url: Optional[str], repo: Optional[str]) -> str:
    """Download ``dist``'s wheel and the release's SHA256SUMS, and check the one against the other."""
    if not base_url:
        repo = repo or _repo_from_metadata()
        if not repo:
            raise BundleError("unknown repository: name it (--repo OWNER/NAME), a mirror (--base-url) or a local wheel "
                              "(--wheel PATH)")
        base_url = f"https://github.com/{repo}/releases/download/v{version}"
    name = f"{dist.replace('-', '_')}-{version}-py3-none-any.whl"
    with tempfile.TemporaryDirectory() as tmp:
        sums = os.path.join(tmp, "SHA256SUMS")
        _fetch(base_url.rstrip("/") + "/SHA256SUMS", sums)
        wheel = os.path.join(dest_dir, name)
        _fetch(base_url.rstrip("/") + "/" + name, wheel)
        want = read_sha256sums(sums).get(name)
        if want is None:
            os.remove(wheel)
            raise BundleError(f"{name} is not listed in the release's SHA256SUMS")
        if sha256_file(wheel) != want:
            os.remove(wheel)
            raise BundleError(f"{name} does not match the release's SHA256SUMS: not bundling it")
    return wheel


def _uv_pins(uv: str, requirements: list, python: str, target: str) -> list:
    """``name==version`` pins for ``target`` and ``python``, resolved by uv with wheels only."""
    with tempfile.TemporaryDirectory() as tmp:
        src = os.path.join(tmp, "requirements.in")
        with open(src, "w", encoding="utf-8") as f:
            f.write("\n".join(requirements) + "\n")
        out = os.path.join(tmp, "pins.txt")
        env = dict(os.environ, MACOSX_DEPLOYMENT_TARGET="14.0") if "apple" in TARGETS[target][0] else None
        _run([uv, "pip", "compile", src, "--python-version", python, "--python-platform", TARGETS[target][0],
              "--only-binary", ":all:", "--no-header", "--no-annotate", "--quiet", "-o", out],
             f"resolving the dependencies for Python {python} on {target} (uv)", env=env)
        with open(out, encoding="utf-8") as f:
            return [ln.strip() for ln in f if re.match(r"^[A-Za-z0-9._-]+(\[.*\])?==", ln.strip())]


def _has_pip() -> bool:
    return subprocess.run([sys.executable, "-m", "pip", "--version"], capture_output=True).returncode == 0


def _pip_download(args: list, what: str, uv: Optional[str] = None) -> None:
    """``pip download`` with this Python's pip, or, where it has none (environments made by uv), with pip
    run by uv in a throwaway environment."""
    if _has_pip():
        cmd = [sys.executable, "-m", "pip"]
    elif uv:
        cmd = [uv, "tool", "run", "--quiet", "--from", "pip", "pip"]
    else:
        raise BundleError("making a bundle needs pip or uv in this environment: python -m ensurepip, or pip install uv")
    _run(cmd + ["download", "--disable-pip-version-check", "--quiet", "--only-binary=:all:"] + args, what)


def create_bundle(outdir: str, *, python: Optional[str] = None, target: Optional[str] = None,
                  runtime: bool = False, small: bool = False, extras: Iterable[str] = (), jupyter: bool = False,
                  wheel: Optional[str] = None, version: Optional[str] = None, repo: Optional[str] = None,
                  base_url: Optional[str] = None, uv: Optional[str] = None, force: bool = False) -> Bundle:
    """Make an offline bundle in ``outdir`` for ``python`` (``"3.12"``; default: this one) on ``target``
    (a :data:`TARGETS` name; default: this machine).

    ``runtime`` bundles axyvora-runtime, ``small`` the full library without its optional dependencies,
    ``extras`` adds extras (``["gpu"]``) and ``jupyter`` adds ipykernel. The Axyvora wheel is ``wheel`` (a
    local file) or downloaded from the release of ``version`` (``base_url`` for a mirror) and checked against
    the release's SHA256SUMS. A bundle for another Python or platform needs uv (``pip install uv``), which
    resolves the dependencies for that machine; pip then downloads exactly those wheels.
    """
    if runtime and (small or extras):
        raise ValueError("runtime bundles have no extras and are already small")
    here_python = f"{sys.version_info[0]}.{sys.version_info[1]}"
    python = python or here_python
    if not re.fullmatch(r"3\.\d+", python):
        raise ValueError(f"python must look like '3.12', not {python!r}")
    target = target or current_target()
    if target not in TARGETS:
        raise ValueError(f"unknown target {target!r}; choose one of {', '.join(TARGETS)}")
    uv = uv or shutil.which("uv")
    # pip resolves for this Python and machine only; uv for any (and when this environment has no pip)
    native = python == here_python and target == current_target_or_none() and _has_pip()
    if os.path.exists(outdir) and not os.path.isdir(outdir):
        raise BundleError(f"{outdir} is a file: choose a new folder")
    existed, ours = os.path.isdir(outdir), not (os.path.isdir(outdir) and os.listdir(outdir))
    if not ours and not force:
        raise BundleError(f"{outdir} is not empty: choose a new folder, or write into it with --force (force=True)")
    if not ours and os.path.isfile(os.path.join(outdir, "bundle.json")):
        _remove_wheels_of_bundle(outdir)
    wheels_dir = os.path.join(outdir, "wheels")
    os.makedirs(wheels_dir, exist_ok=True)
    dist = "axyvora-runtime" if runtime else "axyvora-ml"
    try:
        with tempfile.TemporaryDirectory() as stage:
            return _create_bundle(outdir, wheels_dir, stage, dist, python, target, native, small, sorted(set(extras)),
                                  jupyter, wheel, version, repo, base_url, uv)
    except BaseException:  # Ctrl-C too: half a bundle would only be in the way of the next try
        if ours:
            shutil.rmtree(outdir, ignore_errors=True)
            if existed:
                os.makedirs(outdir, exist_ok=True)
        raise


def _remove_wheels_of_bundle(path: str) -> None:
    """Remove the wheels an earlier bundle in ``path`` listed, so a new one there does not pin both versions."""
    sums = os.path.join(path, "SHA256SUMS")
    for rel in read_sha256sums(sums) if os.path.isfile(sums) else ():
        folder, _, name = rel.partition("/")
        wheel = os.path.join(path, "wheels", name)
        if folder == "wheels" and name == os.path.basename(name) and name.endswith(".whl") and os.path.isfile(wheel):
            os.remove(wheel)


def _create_bundle(outdir, wheels_dir, stage, dist, python, target, native, small, extras, jupyter, wheel,
                   version, repo, base_url, uv) -> Bundle:
    if wheel:
        name, wver = _wheel_name_version(wheel)
        if name != dist:
            raise ValueError(f"{os.path.basename(wheel)} is {name}, but the bundle is for {dist}")
        version = wver
        own = os.path.join(stage, os.path.basename(wheel))
        shutil.copyfile(wheel, own)
    else:
        version = (version or __version__).lstrip("v")
        own = _release_wheel(stage, dist, version, base_url, repo)
    own_uri = "file://" + urllib.request.pathname2url(os.path.abspath(own))
    if small:
        requirements = ["numpy>=1.23"]
    else:
        requirements = [f"{dist}{'[' + ','.join(extras) + ']' if extras else ''} @ {own_uri}"]
    if jupyter:
        requirements.append("ipykernel")

    if native:
        _pip_download(["--dest", wheels_dir] + requirements, f"downloading the dependencies (pip, Python {python})")
        _pip_download(["--dest", wheels_dir, "pip"], "downloading pip")
    else:
        if uv is None:
            raise BundleError(f"a bundle for Python {python} on {target} needs uv to resolve its dependencies "
                              "(another Python or machine than this one, or an environment without pip): "
                              "pip install uv")
        pins = [p for p in _uv_pins(uv, requirements, python, target) if not p.startswith(f"{dist}==")]
        flags = ["--dest", wheels_dir, "--no-deps", "--python-version", python, "--implementation", "cp",
                 "--abi", f"cp{python.replace('.', '')}", "--abi", "abi3", "--abi", "none"]
        for tag in TARGETS[target][1]:
            flags += ["--platform", tag]
        _pip_download(flags + pins, f"downloading the wheels for Python {python} on {target} (pip)", uv)
        _pip_download(["--dest", wheels_dir, "--no-deps", "--python-version", python, "pip"], "downloading pip", uv)
    if not os.path.exists(os.path.join(wheels_dir, os.path.basename(own))):
        shutil.copyfile(own, os.path.join(wheels_dir, os.path.basename(own)))

    files = sorted(f for f in os.listdir(wheels_dir) if f.endswith(".whl"))
    for f in os.listdir(wheels_dir):
        if not f.endswith(".whl"):
            raise BundleError(f"{f} is not a wheel: every file of a bundle must install without building")
    lock_lines = [f"# Axyvora bundle: {dist} {version} for Python {python} on {target}. Every file is pinned by its",
                  "# SHA-256: pip install --no-index --find-links wheels --require-hashes -r requirements.lock"]
    if small:
        lock_lines.append("# no-deps: Axyvora's optional dependencies are not in this bundle (install with --no-deps)")
    by_name: dict = {}
    for f in files:
        name, ver = _wheel_name_version(f)
        if name != "pip":
            by_name.setdefault((name, ver), []).append(sha256_file(os.path.join(wheels_dir, f)))
    for (name, ver), digests in sorted(by_name.items()):
        lock_lines.append(f"{name}=={ver} " + " ".join(f"--hash=sha256:{d}" for d in digests))
    versions: dict = {}
    for name, ver in by_name:
        versions.setdefault(name, []).append(ver)
    twice = [f"{name} ({', '.join(sorted(v))})" for name, v in sorted(versions.items()) if len(v) > 1]
    if twice:  # pip would refuse the lock file on the machine that installs it
        raise BundleError(f"{wheels_dir} holds two versions of {'; '.join(twice)}: use a new folder")
    with open(os.path.join(outdir, "requirements.lock"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lock_lines) + "\n")

    with open(os.path.join(outdir, "bundle.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump({"format": FORMAT, "package": dist, "version": version, "python": python, "target": target,
                   "extras": extras, "small": small, "jupyter": jupyter, "wheels": len(files),
                   "created": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
                   "producer": f"axyvora {__version__} (axyvora.supplychain)"}, f, indent=2)
    with open(os.path.join(outdir, "sbom.cdx.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(sbom(bundle=outdir), f, indent=1)
    installers(outdir, repo, version, require_repo=False)  # the offline path needs neither repository nor version
    with open(os.path.join(outdir, "README.txt"), "w", encoding="utf-8", newline="\n") as f:
        f.write(_README.format(dist=dist, version=version, python=python, target=target, n=len(files)))
    listed = [os.path.join("wheels", w) for w in files] + ["requirements.lock", "bundle.json", "sbom.cdx.json",
                                                           "install.sh", "install.ps1", "README.txt"]
    write_sha256sums(outdir, listed)
    return Bundle(outdir)


def current_target_or_none() -> Optional[str]:
    try:
        return current_target()
    except ValueError:
        return None


_README = """Axyvora bundle: {dist} {version} for Python {python} on {target} ({n} wheels)

1. Check it on the machine that will install it (any change to any file shows up):
     macOS and Linux:  shasum -a 256 -c SHA256SUMS      (or: sha256sum -c SHA256SUMS)
     Windows:          the installer below checks every file before it installs anything
2. Install it, without network access:
     macOS and Linux:  bash install.sh --offline .
     Windows:          powershell -ExecutionPolicy Bypass -File install.ps1 -Offline .
   Options: --venv DIR (-Venv DIR) chooses the environment, --jupyter (-Jupyter) registers a kernel
   (if the bundle was made with --jupyter), --check (-Check) runs the use cases afterwards.

requirements.lock pins every wheel by its SHA-256 (pip --require-hashes), sbom.cdx.json lists every
component (CycloneDX 1.5), and bundle.json says what the bundle was made for.
"""


def verify_bundle(path: str) -> list:
    """Problems with the bundle at ``path`` (``[]`` when every file matches ``SHA256SUMS``, every wheel is
    listed there, and ``requirements.lock`` pins each wheel by the hash it has)."""
    problems = []
    sums_path = os.path.join(path, "SHA256SUMS")
    if not os.path.isfile(sums_path):
        return [f"{path} has no SHA256SUMS: not a bundle"]
    sums = read_sha256sums(sums_path)
    for rel, digest in sums.items():
        full = os.path.join(path, rel)
        if not os.path.isfile(full):
            problems.append(f"missing {rel}")
        elif sha256_file(full) != digest:
            problems.append(f"changed {rel}")
    wheels_dir = os.path.join(path, "wheels")
    wheels = sorted(os.listdir(wheels_dir)) if os.path.isdir(wheels_dir) else []
    for w in wheels:
        if f"wheels/{w}" not in sums:
            problems.append(f"not in SHA256SUMS: wheels/{w}")
    lock = os.path.join(path, "requirements.lock")
    if not os.path.isfile(lock):
        problems.append("missing requirements.lock")
        return problems
    pinned: dict = {}
    with open(lock, encoding="utf-8") as f:
        for line in f:
            m = re.match(r"^([A-Za-z0-9._-]+)==(\S+)\s+(.*)$", line.strip())
            if m:
                hashes = set(re.findall(r"--hash=sha256:([0-9a-f]{64})", m.group(3)))
                pinned[(_canonical(m.group(1)), m.group(2))] = hashes
    for w in wheels:
        name, ver = _wheel_name_version(w)
        if name == "pip":
            continue
        digest = sums.get(f"wheels/{w}")
        if (name, ver) not in pinned:
            problems.append(f"{w} is not pinned in requirements.lock")
        elif digest and digest not in pinned[(name, ver)]:
            problems.append(f"{w}: requirements.lock pins another hash")
    return problems


# --------------------------------------------------------------------------- #
# SBOM (CycloneDX 1.5)
# --------------------------------------------------------------------------- #
def _purl(name: str, version: str) -> str:
    return f"pkg:pypi/{_canonical(name)}@{version}"


def _licenses(meta) -> list:
    expr = (meta.get("License-Expression") or "").strip()
    if expr:
        return [{"expression": expr}]
    classified = [c.split("::")[-1].strip() for c in meta.get_all("Classifier") or [] if c.startswith("License ::")]
    classified = [c for c in classified if c not in ("OSI Approved",)]
    if classified:
        return [{"license": {"name": c}} for c in classified]
    text = (meta.get("License") or "").strip()
    if text and text.upper() != "UNKNOWN" and len(text) <= 100 and "\n" not in text:
        return [{"license": {"name": text}}]
    return []


def _component(meta, digest: Optional[str] = None) -> dict:
    name, version = meta["Name"], meta["Version"]
    comp = {"type": "library", "bom-ref": _purl(name, version), "name": name, "version": version,
            "purl": _purl(name, version)}
    if meta.get("Summary"):
        comp["description"] = meta["Summary"]
    author = meta.get("Author") or meta.get("Author-email") or meta.get("Maintainer") or meta.get("Maintainer-email")
    if author:
        comp["author"] = author
    lic = _licenses(meta)
    if lic:
        comp["licenses"] = lic
    if digest:
        comp["hashes"] = [{"alg": "SHA-256", "content": digest}]
    refs = []
    if meta.get("Home-page"):
        refs.append({"type": "website", "url": meta["Home-page"]})
    for entry in meta.get_all("Project-URL") or []:
        label, _, url = entry.partition(",")
        kind = "vcs" if label.strip().lower() in ("source", "repository", "source code", "code") else "website"
        if url.strip():
            refs.append({"type": kind, "url": url.strip()})
    if refs:
        comp["externalReferences"] = refs
    return comp


def _requires(meta) -> list:
    """Names a package requires outside of its extras."""
    names = []
    for req in meta.get_all("Requires-Dist") or []:
        if "extra" in req.partition(";")[2]:
            continue
        m = re.match(r"\s*([A-Za-z0-9._-]+)", req)
        if m:
            names.append(_canonical(m.group(1)))
    return names


def _wheel_metadata(path: str):
    with zipfile.ZipFile(path) as zf:
        name = next(n for n in zf.namelist() if n.endswith(".dist-info/METADATA") and n.count("/") == 1)
        return HeaderParser().parsestr(zf.read(name).decode("utf-8", "replace"))


def sbom(bundle: Optional[str] = None) -> dict:
    """A CycloneDX 1.5 SBOM (a JSON-ready dict) of the wheels in ``bundle``, or of the packages installed in
    this environment. It has every component's name, version, purl, licence and author, SHA-256 hashes for
    bundled wheels, and who depends on whom: the NTIA minimum elements."""
    metas = []
    if bundle:
        wheels_dir = os.path.join(bundle, "wheels")
        if not os.path.isdir(wheels_dir):
            raise BundleError(f"{bundle} is not a bundle: it has no wheels folder")
        for w in sorted(os.listdir(wheels_dir)):
            if w.endswith(".whl"):
                full = os.path.join(wheels_dir, w)
                metas.append((_wheel_metadata(full), sha256_file(full)))
    else:
        from importlib import metadata

        seen = set()
        for dist in metadata.distributions():
            meta = dist.metadata
            if meta.get("Name") and _canonical(meta["Name"]) not in seen:
                seen.add(_canonical(meta["Name"]))
                metas.append((meta, None))
    components = {_canonical(m["Name"]): _component(m, d) for m, d in metas}
    root_name = next((n for n in ("axyvora-ml", "axyvora-runtime") if n in components), None)
    dependencies = []
    for meta, _ in metas:
        name = _canonical(meta["Name"])
        deps = sorted({components[r]["bom-ref"] for r in _requires(meta) if r in components and r != name})
        dependencies.append({"ref": components[name]["bom-ref"], "dependsOn": deps})
    doc = {
        "bomFormat": "CycloneDX", "specVersion": "1.5", "serialNumber": f"urn:uuid:{uuid.uuid4()}", "version": 1,
        "metadata": {
            "timestamp": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
            "tools": {"components": [{"type": "application", "name": "axyvora-ml", "version": __version__,
                                      "description": "axyvora.supplychain.sbom"}]},
        },
        "components": [c for n, c in sorted(components.items()) if n != root_name],
        "dependencies": dependencies,
    }
    if root_name:
        doc["metadata"]["component"] = dict(components[root_name], type="application")
    return doc
