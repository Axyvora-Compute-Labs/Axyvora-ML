"""Release helper: bump the version, check a release is consistent, print its notes.

    python tools/release.py version                      # print the current version
    python tools/release.py bump 0.2.0                   # _version.py, CHANGELOG, CITATION.cff, SECURITY.md, docs
    python tools/release.py check                        # version, changelog and citation agree
    python tools/release.py check --tag v0.2.0           # ... and the git tag matches (CI does this)
    python tools/release.py notes 0.2.0                  # the CHANGELOG section, for the GitHub release
    python tools/release.py dev-version 42               # 0.2.0 -> 0.2.0.dev42 (TestPyPI dry runs, CI only)

The version lives in one place, ``src/axyvora/_version.py``; the packages read it from there.
RELEASING.md describes the whole release process. Standard library only.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import os
import re
import sys
from typing import Optional

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
VERSION_FILE = "src/axyvora/_version.py"  # "/"-separated on every OS: these paths are also reported to the user
#: public PEP 440 versions this project uses: 1.2.3, 1.2.3rc1, 1.2.3.post1, 1.2.3.dev4
VERSION_RE = re.compile(r"^(\d+)\.(\d+)\.(\d+)((a|b|rc)\d+)?(\.post\d+)?(\.dev\d+)?$")
PLACEHOLDERS = {"CODE_OF_CONDUCT.md": "[INSERT CONTACT EMAIL]"}
#: pages with install commands for the current release
INSTALL_PAGES = ("README.md", "INSTALL.md", "requirements/README.md", "docs/getting-started.md", "docs/index.md",
                 "docs/installation.md", "docs/project-templates.md")
#: a release named in one of their commands or links
_INSTALLS_RE = re.compile(r"Axyvora-ML(?:\.git@|/releases/download/|/releases/tag/|/archive/refs/tags/)v"
                          r"(\d+\.\d+\.\d+(?:(?:a|b|rc)\d+)?(?:\.post\d+)?)")


class ReleaseError(Exception):
    """The repository is not ready for this release."""


def _path(root: str, rel: str) -> str:
    return os.path.join(root, *rel.split("/"))


def _read(root: str, rel: str) -> str:
    with open(_path(root, rel), encoding="utf-8") as f:
        return f.read()


def _write(root: str, rel: str, text: str) -> None:
    with open(_path(root, rel), "w", encoding="utf-8", newline="\n") as f:
        f.write(text)


def current_version(root: str = ROOT) -> str:
    m = re.search(r'^__version__ = "([^"]+)"$', _read(root, VERSION_FILE), flags=re.M)
    if not m:
        raise ReleaseError(f"{VERSION_FILE}: no `__version__ = \"...\"` line")
    return m.group(1)


def _key(version: str) -> tuple:
    """Sort key following PEP 440 for the versions VERSION_RE accepts (1.0.dev1 < 1.0a1 < 1.0rc1 < 1.0 < 1.0.post1)."""
    m = VERSION_RE.match(version)
    if not m:
        raise ReleaseError(f"{version!r} is not a version of the form X.Y.Z[rcN][.postN][.devN]")
    release = tuple(int(m.group(i)) for i in (1, 2, 3))
    pre, post, dev = m.group(4), m.group(6), m.group(7)
    dev_n = int(dev[len(".dev"):]) if dev else None
    if pre:
        letters = pre.rstrip("0123456789")
        phase = (1, ("a", "b", "rc").index(letters), int(pre[len(letters):]))
    elif dev_n is not None and post is None:
        phase = (0,)  # X.Y.Z.devN comes before every pre-release of X.Y.Z
    else:
        phase = (2,)
    return release + (phase, int(post[len(".post"):]) if post else -1, dev_n if dev_n is not None else float("inf"))


def is_final(version: str) -> bool:
    """A release users should get by default: no ``rc`` / ``dev`` suffix."""
    m = VERSION_RE.match(version)
    return bool(m) and not m.group(4) and not m.group(7)


def changelog_section(version: str, root: str = ROOT) -> Optional[str]:
    """The body of ``## [version] - date`` in CHANGELOG.md, or ``None`` if there is no such section."""
    text = _read(root, "CHANGELOG.md")
    m = re.search(rf"^## \[{re.escape(version)}\][^\n]*\n(.*?)(?=^## \[|\Z)", text, flags=re.M | re.S)
    if not m:
        return None
    body = re.sub(r"^\[[^\]]+\]: \S+\s*$", "", m.group(1), flags=re.M)  # drop link reference definitions
    return body.strip()


def _install_pages(root: str) -> dict:
    """``{page: text}`` of the pages in ``INSTALL_PAGES`` that exist."""
    return {rel: _read(root, rel) for rel in INSTALL_PAGES if os.path.exists(_path(root, rel))}


def check(root: str = ROOT, tag: Optional[str] = None, strict: bool = False) -> list:
    """Problems that block a release (raises :class:`ReleaseError` listing them); returns warnings."""
    errors, warnings = [], []
    version = current_version(root)
    if not VERSION_RE.match(version):
        errors.append(f"{VERSION_FILE}: {version!r} is not X.Y.Z[rcN][.postN][.devN]")
    if tag is not None and tag != f"v{version}":
        errors.append(f"tag {tag!r} does not match the package version {version!r} (expected 'v{version}')")
    base = re.sub(r"\.dev\d+$", "", version)
    if ".dev" not in version:  # development builds (TestPyPI dry runs) need no changelog entry
        body = changelog_section(base, root)
        if body is None:
            errors.append(f"CHANGELOG.md has no '## [{base}] - YYYY-MM-DD' section (run: tools/release.py bump {base})")
        elif not body:
            errors.append(f"CHANGELOG.md: the [{base}] section is empty")
    cff = re.search(r"^version: *(\S+)", _read(root, "CITATION.cff"), flags=re.M)
    if not cff or cff.group(1).strip("\"'") != base:
        errors.append(f"CITATION.cff: version {cff.group(1) if cff else '(missing)'} != {base}")
    for rel, token in PLACEHOLDERS.items():
        if os.path.exists(_path(root, rel)) and token in _read(root, rel):
            (errors if strict else warnings).append(f"{rel}: replace the placeholder {token}")
    series = ".".join(base.split(".")[:2]) + ".x"
    if os.path.exists(_path(root, "SECURITY.md")) and series not in _read(root, "SECURITY.md"):
        (errors if strict else warnings).append(f"SECURITY.md: the supported-versions table does not list {series}")
    if is_final(version):  # the docs keep naming the last final release while a candidate is out
        for rel, text in _install_pages(root).items():
            others = sorted(set(_INSTALLS_RE.findall(text)) - {version})
            if others:
                errors.append(f"{rel}: installs {', '.join(others)} instead of {version}")
    if errors:
        raise ReleaseError("\n".join(errors))
    return warnings


def bump(new: str, root: str = ROOT, date: Optional[str] = None) -> list:
    """Set the version to ``new`` and cut the changelog's Unreleased section; returns the files changed."""
    old = current_version(root)
    if _key(new) <= _key(old):
        raise ReleaseError(f"{new} is not newer than the current version {old}")
    date = date or _dt.date.today().isoformat()
    changed = []

    text = _read(root, "CHANGELOG.md")
    m = re.search(r"^## \[Unreleased\][^\n]*\n(.*?)(?=^## \[|\Z)", text, flags=re.M | re.S)
    if not m or not m.group(1).strip():
        raise ReleaseError("CHANGELOG.md: nothing under '## [Unreleased]' to release")
    if re.search(rf"^## \[{re.escape(new)}\]", text, flags=re.M):
        raise ReleaseError(f"CHANGELOG.md already has a [{new}] section")
    text = text[:m.start()] + f"## [Unreleased]\n\n## [{new}] - {date}\n\n{m.group(1).strip()}\n\n" + text[m.end():]
    _write(root, "CHANGELOG.md", text)
    changed.append("CHANGELOG.md")

    _write(root, VERSION_FILE, re.sub(r'^__version__ = "[^"]+"$', f'__version__ = "{new}"',
                                      _read(root, VERSION_FILE), flags=re.M))
    changed.append(VERSION_FILE)

    cff = _read(root, "CITATION.cff")
    cff = re.sub(r"^version: *\S+", f"version: {new}", cff, flags=re.M)
    cff = re.sub(r"^date-released: *\S+", f"date-released: {date}", cff, flags=re.M)
    _write(root, "CITATION.cff", cff)
    changed.append("CITATION.cff")

    if os.path.exists(_path(root, "SECURITY.md")):
        series = ".".join(new.split(".")[:2])
        sec = _read(root, "SECURITY.md")
        table = re.search(r"^\| Version \| Supported \|\n\|[-| ]+\|\n(?:\|.*\|\n?)*", sec, flags=re.M)
        if table:
            rows = f"| Version | Supported |\n|---|---|\n| {series}.x | yes |\n"
            if series != "0.0":
                rows += f"| < {series} | no |\n"
            sec = sec[:table.start()] + rows + sec[table.end():]
            _write(root, "SECURITY.md", sec)
            changed.append("SECURITY.md")

    if is_final(new):
        # Commands, file names and output (v1.2.3, name-1.2.3, `1.2.3`, "Axyvora ML 1.2.3") move to the new release;
        # a version in a sentence ("since 1.2.3") is history and stays.
        for rel, text in _install_pages(root).items():
            for shown in set(_INSTALLS_RE.findall(text)) or {old}:
                text = re.sub(rf"(?:(?<=[v`=-])|(?<=Axyvora ML )){re.escape(shown)}(?![\w])", new, text)
            if text != _read(root, rel):
                _write(root, rel, text)
                changed.append(rel)
    return changed


def set_dev_version(number: int, root: str = ROOT) -> str:
    """``X.Y.Z`` (or ``X.Y.Z.devM``) -> ``X.Y.Z.devN``: unique versions for TestPyPI dry runs."""
    base = re.sub(r"\.dev\d+$", "", current_version(root))
    new = f"{base}.dev{int(number)}"
    _write(root, VERSION_FILE, re.sub(r'^__version__ = "[^"]+"$', f'__version__ = "{new}"',
                                      _read(root, VERSION_FILE), flags=re.M))
    return new


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--root", default=ROOT, help="repository root (default: this checkout)")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("version", help="print the current version")
    b = sub.add_parser("bump", help="set a new version and cut the changelog")
    b.add_argument("version")
    b.add_argument("--date", help="release date (default: today)")
    c = sub.add_parser("check", help="check the release metadata is consistent")
    c.add_argument("--tag", help="git tag being released, e.g. v0.2.0")
    c.add_argument("--strict", action="store_true", help="treat placeholders and SECURITY.md as errors")
    n = sub.add_parser("notes", help="print a version's CHANGELOG section")
    n.add_argument("version", nargs="?")
    d = sub.add_parser("dev-version", help="set the version to X.Y.Z.devN")
    d.add_argument("number", type=int)
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):  # the changelog is UTF-8; Windows pipes default to a legacy code page
        sys.stdout.reconfigure(encoding="utf-8")
    try:
        if args.cmd == "version":
            print(current_version(args.root))
        elif args.cmd == "bump":
            for rel in bump(args.version, args.root, args.date):
                print(f"updated {rel}")
            print(f"next: review the diff, commit, merge, then tag v{args.version} (see RELEASING.md)")
        elif args.cmd == "check":
            for w in check(args.root, args.tag, args.strict):
                print(f"warning: {w}")
            print(f"release metadata for {current_version(args.root)} is consistent")
        elif args.cmd == "notes":
            version = args.version or re.sub(r"\.dev\d+$", "", current_version(args.root))
            body = changelog_section(version, args.root)
            if body is None:
                raise ReleaseError(f"CHANGELOG.md has no [{version}] section")
            print(body)
        elif args.cmd == "dev-version":
            print(set_dev_version(args.number, args.root))
    except ReleaseError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
