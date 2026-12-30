"""Project templates: start a new project on Axyvora with tests and CI already in place.

From the command line::

    axyvora init my-classifier                   # the default template: classifier
    axyvora init my-assistant --template llm
    axyvora init my-ext --template extension --name acme-ops
    axyvora init --list

or from Python::

    ax.scaffold.create("rag", "my-search")

Each template is a complete, small project: a ``pyproject.toml`` that depends on
``axyvora-ml``, a package under ``src/``, tests that check the project actually works (they
train, export, retrieve or run ``opcheck``, not just import), a ``ruff`` configuration, a GitHub
Actions workflow and a README. The test suite of Axyvora itself generates every template and
runs its tests, so the templates cannot silently go stale.

Template files live in ``axyvora/_templates/<template>/``. Their names end in ``.tmpl`` (so the
files stay inert inside this package), a leading ``dot-`` stands for ``.`` (``dot-gitignore``
becomes ``.gitignore``), and these tokens are replaced in paths and contents:

=====================  ============================================  ==================
token                  meaning                                       example
=====================  ============================================  ==================
``__PROJECT__``        distribution name (as given, lower case)      ``my-search``
``__PACKAGE__``        import name                                   ``my_search``
``__TITLE__``          human-readable title                          ``My Search``
``__AXYVORA_VERSION__``  version of the installed Axyvora            ``0.1.0``
``__AXYVORA_INSTALL__``  ``pip install`` requirement for that version  ``axyvora-ml @ https://...whl``
=====================  ============================================  ==================

Axyvora ML is installed from its GitHub releases, not PyPI, so the README and the CI workflow of a
new project install it (``__AXYVORA_INSTALL__``) before ``pip install -e ".[dev]"``.
"""

from __future__ import annotations

import keyword
import os
import re
import sys
from importlib import resources
from typing import Optional

from ._version import __version__

__all__ = ["TEMPLATES", "DEFAULT_TEMPLATE", "ScaffoldError", "templates", "template_files", "project_names",
           "create"]

#: template name -> one-line description
TEMPLATES = {
    "classifier": "train, evaluate, export and serve a classifier (Trainer, .axm export, HTTP server)",
    "llm": "train a small language model, adapt it with LoRA and serve it with the batching LLMEngine",
    "rag": "question answering over your own documents: chunking, hybrid retrieval, cited answers",
    "extension": "a package that extends Axyvora: a custom op, an `axyvora` CLI command, entry-point plugins",
    "hft": "high-frequency trading: order-book features, walk-forward validation, backtest, live loop with risk gate",
    "edge": "a model for a microcontroller: train, quantize to int8, compile to C99 firmware and verify it",
}
DEFAULT_TEMPLATE = "classifier"

_SUFFIX = ".tmpl"
_NAME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9._-]*[A-Za-z0-9]$|^[A-Za-z]$")


class ScaffoldError(ValueError):
    """A project could not be created (unknown template, bad name, non-empty target directory)."""


def templates() -> dict:
    """``{name: description}`` of the available templates."""
    return dict(TEMPLATES)


def _root(template: str):
    if template not in TEMPLATES:
        raise ScaffoldError(f"unknown template {template!r}; choose one of: {', '.join(TEMPLATES)}")
    return resources.files("axyvora").joinpath("_templates").joinpath(template)  # one part per call: Python 3.9


def _walk(node, prefix: str = ""):
    """Yield ``(relative path, traversable)`` for every file below ``node``, sorted."""
    for child in sorted(node.iterdir(), key=lambda c: c.name):
        rel = f"{prefix}{child.name}"
        if child.is_dir():
            yield from _walk(child, rel + "/")
        elif child.name.endswith(_SUFFIX):
            yield rel, child


def _target_path(rel: str, names: dict) -> str:
    parts = []
    for part in rel[: -len(_SUFFIX)].split("/"):
        if part.startswith("dot-"):
            part = "." + part[len("dot-"):]
        parts.append(_substitute(part, names))
    return "/".join(parts)


def _substitute(text: str, names: dict) -> str:
    for token, value in (("__PROJECT__", names["project"]), ("__PACKAGE__", names["package"]),
                         ("__TITLE__", names["title"]), ("__AXYVORA_VERSION__", names["axyvora_version"]),
                         ("__AXYVORA_INSTALL__", names.get("axyvora_install", "__AXYVORA_INSTALL__"))):
        text = text.replace(token, value)
    return text


def _install_requirement(version: Optional[str] = None, extras: tuple = ()) -> str:
    """What ``pip install`` needs for Axyvora ML ``version`` (default: the installed one) with ``extras``:
    the wheel on its GitHub release, or the repository for a development version. The link comes from
    the installed package's metadata (``[project.urls] Releases``); without it, a version pin."""
    from . import _releases_url

    version = version or __version__
    name = f"axyvora-ml[{','.join(extras)}]" if extras else "axyvora-ml"
    releases = _releases_url()
    if not releases:
        return f"{name}=={version}"
    if re.search(r"(\.dev\d*|\+.*)$", version):  # not released: install the repository
        return f"{name} @ git+{releases.rsplit('/releases', 1)[0]}.git"
    return f"{name} @ {releases}/download/v{version}/axyvora_ml-{version}-py3-none-any.whl"


def template_files(template: str) -> list:
    """The paths a template writes, with tokens left in (``src/__PACKAGE__/train.py``, ...)."""
    names = {"project": "__PROJECT__", "package": "__PACKAGE__", "title": "__TITLE__",
             "axyvora_version": "__AXYVORA_VERSION__"}
    return [_target_path(rel, names) for rel, _ in _walk(_root(template))]


def _is_stdlib(module: str) -> bool:
    known = getattr(sys, "stdlib_module_names", None)
    if known is not None:
        return module in known
    # Python 3.9 has no such list: look where the standard library lives
    folder = os.path.dirname(os.__file__)
    return (module in sys.builtin_module_names or os.path.isfile(os.path.join(folder, module + ".py"))
            or os.path.isfile(os.path.join(folder, module, "__init__.py")))


def _required_projects() -> set:
    """Axyvora ML, its dependencies and the dev tools of the templates, as normalised distribution names."""
    from importlib import metadata

    try:
        required = metadata.requires("axyvora-ml") or []
    except metadata.PackageNotFoundError:
        required = []
    names = [re.split(r"[^A-Za-z0-9._-]", r, maxsplit=1)[0] for r in required]
    return {re.sub(r"[-_.]+", "-", n).lower() for n in [*names, "axyvora-ml", "numpy", "pytest", "ruff"]}


def project_names(name: str) -> dict:
    """``{"project", "package", "title"}`` derived from a project name such as ``My-Search``.

    Raises :class:`ScaffoldError` for names that cannot be a distribution and import name."""
    if not _NAME_RE.match(name or ""):
        raise ScaffoldError(f"invalid project name {name!r}: use letters, digits, '-', '_' or '.', starting with a "
                            "letter and ending with a letter or digit")
    project = re.sub(r"[-_.]+", "-", name).lower()
    package = project.replace("-", "_")
    if keyword.iskeyword(package) or _is_stdlib(package) or package in ("axyvora", "test", "tests"):
        raise ScaffoldError(f"project name {name!r} would shadow the module {package!r}; choose another name")
    if project in _required_projects():  # pip would take the new project for the dependency of the same name
        raise ScaffoldError(f"project name {name!r} is taken by a package that new projects depend on; "
                            "choose another name")
    title = " ".join(w.capitalize() for w in re.split(r"[-_.]+", name))
    return {"project": project, "package": package, "title": title}


def create(template: str, path: str, name: Optional[str] = None, force: bool = False) -> list:
    """Write ``template`` into the directory ``path``; returns the files written (relative, sorted).

    ``name`` defaults to the directory name. The directory may exist only if it is empty, unless
    ``force`` is set, in which case files the template writes are overwritten and others kept.
    """
    root = _root(template)
    path = os.path.abspath(path)
    try:
        names = project_names(name or os.path.basename(path.rstrip(os.sep)))
    except ScaffoldError as e:
        if name:
            raise
        raise ScaffoldError(f"{e} (the name comes from the folder; name=... or --name sets another)") from None
    names["axyvora_version"] = __version__
    names["axyvora_install"] = _install_requirement()
    if os.path.exists(path) and not os.path.isdir(path):
        raise ScaffoldError(f"{path} exists and is not a directory")
    if os.path.isdir(path) and os.listdir(path) and not force:
        raise ScaffoldError(f"{path} is not empty; choose a new directory or pass force=True (--force)")
    written = []
    for rel, src in _walk(root):
        out_rel = _target_path(rel, names)
        dest = os.path.join(path, *out_rel.split("/"))
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        text = _substitute(src.read_text(encoding="utf-8"), names)
        with open(dest, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
        written.append(out_rel)
    return sorted(written)
