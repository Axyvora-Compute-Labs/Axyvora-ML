"""Write the Homebrew formula for an axyvora-ml release.

::

    python tools/homebrew_formula.py --sdist dist/axyvora_ml-0.2.0.tar.gz        # formula on stdout
    python tools/homebrew_formula.py --checksums dist/SHA256SUMS -o Formula/axyvora-ml.rb
    python tools/homebrew_formula.py --download                                # hash the published file

The formula installs the release's source archive (the sdist attached to the GitHub release
``v<version>``) into a virtualenv of its own under ``libexec`` and links the ``axyvora`` command.
Homebrew does not resolve Python dependencies from ``pyproject.toml``: every runtime dependency is
named in the formula. Axyvora's only one is NumPy, which comes from Homebrew's ``numpy`` formula
(seen through the virtualenv's system site-packages). The build backend (setuptools) is fetched by
pip's build isolation while the formula builds.

The repository comes from ``--repo``, else ``GITHUB_REPOSITORY`` (in GitHub Actions), else the
``origin`` remote of this git checkout. The SHA-256 comes from ``--sha256``, the local sdist, the
release's ``SHA256SUMS`` or the downloaded archive; when two of them are given they must agree.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import subprocess
import sys
import urllib.request
from typing import Optional

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))

from release import current_version  # noqa: E402

PACKAGE = "axyvora-ml"
DIST_NAME = "axyvora_ml"
# Homebrew's numpy is built for python@3.14 and python@3.15; 3.14 is the newest Python this project's
# test suite runs on.
DEFAULT_PYTHON = "python@3.14"
DESCRIPTION = "NumPy-native deep learning framework with a model server and CLI"

TEMPLATE = '''class AxyvoraMl < Formula
  include Language::Python::Virtualenv

  desc "{desc}"
  homepage "https://github.com/{repo}"
  url "{url}"
{version_line}  sha256 "{sha256}"
  license "Apache-2.0"

  livecheck do
    url :stable
    strategy :github_latest
  end

  depends_on "numpy"
  depends_on "{python}"

  def install
    # The only runtime dependency, NumPy, comes from Homebrew's numpy formula (system site-packages);
    # pip builds this package from the source archive with setuptools in an isolated environment.
    virtualenv_install_with_resources
  end

  test do
    assert_equal version.to_s, shell_output("#{{bin}}/axyvora --version").strip
    system bin/"axyvora", "info"
    system libexec/"bin/python", "-c", <<~PYTHON
      import axyvora as ax
      assert ax.grad(lambda x: x ** 3)(2.0).item() == 12.0
      import numpy as np
      print("numpy", np.__version__)
    PYTHON
  end
end
'''


def detect_repo(cwd: str = ROOT) -> str:
    """``owner/name`` of the GitHub repository: ``GITHUB_REPOSITORY``, else git's ``origin`` remote."""
    env = os.environ.get("GITHUB_REPOSITORY")
    if env:
        return env
    try:
        url = subprocess.run(["git", "remote", "get-url", "origin"], cwd=cwd, capture_output=True, text=True,
                             check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError) as e:
        raise SystemExit(f"cannot read the git remote 'origin' ({e}); pass --repo OWNER/NAME") from None
    m = re.search(r"github\.com[:/]+([^/\s]+)/([^/\s]+?)(?:\.git)?/?$", url)
    if not m:
        raise SystemExit(f"the origin remote {url!r} is not a GitHub repository; pass --repo OWNER/NAME")
    return f"{m.group(1)}/{m.group(2)}"


def release_url(repo: str, version: str) -> str:
    return f"https://github.com/{repo}/releases/download/v{version}/{DIST_NAME}-{version}.tar.gz"


def sha256_of(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def sha256_from_sums(path: str, filename: str) -> Optional[str]:
    """The digest that a ``sha256sum``-format file lists for ``filename`` (None if it does not)."""
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if len(parts) == 2 and parts[1].lstrip("*").split("/")[-1] == filename:
                return parts[0].lower()
    return None


def download_sha256(url: str) -> str:
    h = hashlib.sha256()
    with urllib.request.urlopen(url, timeout=120) as r:  # noqa: S310 - an https URL we built
        for block in iter(lambda: r.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def render(repo: str, url: str, sha256: str, python: str = DEFAULT_PYTHON, version: Optional[str] = None) -> str:
    if not re.fullmatch(r"[0-9a-f]{64}", sha256):
        raise ValueError(f"not a SHA-256 hex digest: {sha256!r}")
    # Homebrew reads a final version from the URL (and audit flags a redundant `version`); spell out
    # pre-release versions such as 0.2.0.dev7 or 0.3.0rc1, which it may not parse the same way
    pre = version is not None and re.search(r"(a|b|rc|\.dev)\d+$", version)
    version_line = f'  version "{version}"\n' if pre else ""
    return TEMPLATE.format(desc=DESCRIPTION, repo=repo, url=url, sha256=sha256, python=python,
                           version_line=version_line)


def main(argv: Optional[list] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--version", help="release version (default: the package's current version)")
    ap.add_argument("--repo", help="OWNER/NAME on GitHub (default: GITHUB_REPOSITORY or git's origin)")
    ap.add_argument("--url", help="source archive URL (default: the GitHub release asset)")
    ap.add_argument("--sdist", help="the local sdist: its SHA-256 goes into the formula")
    ap.add_argument("--checksums", help="a SHA256SUMS file that lists the sdist")
    ap.add_argument("--sha256", help="the archive's SHA-256, if already known")
    ap.add_argument("--download", action="store_true", help="download the archive from --url and hash it")
    ap.add_argument("--python", default=DEFAULT_PYTHON, help=f"Homebrew Python formula (default {DEFAULT_PYTHON})")
    ap.add_argument("-o", "--output", help="write the formula here instead of stdout")
    args = ap.parse_args(argv)

    version = args.version or current_version()
    repo = args.repo or detect_repo()
    url = args.url or release_url(repo, version)
    filename = f"{DIST_NAME}-{version}.tar.gz"

    digests = {}
    if args.sha256:
        digests["--sha256"] = args.sha256.lower()
    if args.sdist:
        if os.path.basename(args.sdist) != filename:
            raise SystemExit(f"{args.sdist} is not the sdist of version {version} ({filename})")
        digests[args.sdist] = sha256_of(args.sdist)
    if args.checksums:
        listed = sha256_from_sums(args.checksums, filename)
        if listed is None:
            raise SystemExit(f"{args.checksums} does not list {filename}")
        digests[args.checksums] = listed
    if args.download:
        digests[url] = download_sha256(url)
    if not digests:
        raise SystemExit("no SHA-256: pass --sdist, --checksums, --sha256 or --download")
    if len(set(digests.values())) != 1:
        raise SystemExit("the SHA-256 sources disagree:\n" + "\n".join(f"  {v}  {k}" for k, v in digests.items()))

    text = render(repo, url, next(iter(digests.values())), args.python, version)
    if args.output:
        os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(text)
        print(f"wrote {args.output}: {repo} {version}, sha256 {next(iter(digests.values()))}", file=sys.stderr)
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
