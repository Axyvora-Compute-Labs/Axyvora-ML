"""Suites: Axyvora's facets grouped into curated toolkits, one per kind of team.

Like a distribution such as Anaconda, a *suite* is a named, tested selection: which facets
a team uses, which optional packages unlock more of them, which ``axyvora init`` templates
start a project, and which checks tell you the machine is ready. Everything ships in the one
``axyvora-ml`` package; a suite is a map and a checklist, not a separate install.

=============  ==========================================================================
research       experiments: training, function transforms, tuning, NAS, explainability
production     serving and deployment: export, ONNX, compiled graphs, HTTP/gRPC serving
enterprise     governance on top of production: tracking, registry, drift, privacy, lineage
hft            trading: order books, microstructure features, backtests, low-latency inference
edge           devices: quantization, pruning, distillation and C firmware for MCUs
genai          LLMs: decoder models, LoRA, serving engine, RAG and vector search
=============  ==========================================================================

    axyvora suite list                      # the suites
    axyvora suite show hft                  # facets, templates, extras, guides
    axyvora suite doctor hft                # is this machine ready? (imports, packages, tools)
    axyvora suite env research --format conda > environment.yml

The same functions are available from Python: :func:`suites`, :func:`get`, :func:`doctor`
and :func:`environment`.
"""

from __future__ import annotations

import importlib
import importlib.util
import platform
import shutil
import sys
from typing import Callable, NamedTuple, Optional

from . import _facets
from ._version import __version__

__all__ = ["Suite", "SUITES", "Check", "suites", "get", "doctor", "environment", "report"]


class Suite(NamedTuple):
    """One curated toolkit."""

    name: str
    title: str
    audience: str
    facets: tuple  #: facet names (see ``axyvora info --facets``)
    extras: tuple = ()  #: ``axyvora-ml[...]`` extras the suite recommends
    templates: tuple = ()  #: ``axyvora init --template`` names that start a project
    tools: tuple = ()  #: executables the suite uses, ``(name, why)``
    guide: str = ""  #: docs page, relative to docs/


_CORE = ("autograd", "ops", "func", "jit", "tree", "random", "linalg", "dtypes", "backend", "serialization")

SUITES = {s.name: s for s in (
    Suite("research", "Research", "researchers and students running experiments",
          _CORE + ("nn", "optim", "data", "train", "metrics", "utils", "amp", "distributions", "ode", "tune", "nas",
                   "explain", "privacy", "distill", "prune", "tracking"),
          extras=("fast",), templates=("classifier",), guide="suite.md#research"),
    Suite("production", "Production", "ML engineers shipping models behind an API",
          ("autograd", "ops", "jit", "serialization", "deploy", "onnx", "compiler", "serving", "viewer", "hardware",
           "memory", "quantization", "tracking"),
          extras=("grpc", "onnx"), templates=("classifier",), guide="suite.md#production"),
    Suite("enterprise", "Enterprise", "platform and governance teams running many models for many users",
          ("deploy", "serving", "tracking", "watermark", "privacy", "federated", "energy", "explain", "synthetic",
           "online", "plugins", "distributed"),
          extras=("grpc", "onnx"), templates=("classifier", "extension"), guide="suite.md#enterprise"),
    Suite("hft", "High-frequency trading", "quant researchers and trading-systems engineers",
          ("hft", "timeseries", "online", "nn", "optim", "train", "deploy", "firmware", "hardware", "tune",
           "tracking"),
          extras=("fast",), templates=("hft",), tools=(("cc", "compile models to C with axyvora.firmware"),),
          guide="hft.md"),
    Suite("edge", "Edge and firmware", "embedded engineers putting models on devices",
          ("nn", "train", "quantization", "prune", "distill", "nas", "deploy", "firmware", "onnx", "energy"),
          templates=("edge",), tools=(("cc", "verify generated firmware on the host"),), guide="firmware.md"),
    Suite("genai", "Generative AI", "teams building LLM and retrieval applications",
          ("llm", "finetune", "rag", "vectordb", "multimodal", "serving", "watermark", "data", "tracking"),
          extras=("fast",), templates=("llm", "rag"), guide="llm.md"),
)}

_EXTRAS = {"fast": ("scipy",), "grpc": ("grpc",), "onnx": ("onnx", "onnxruntime"), "cuda": ("cupy",)}
# Packages an extra leaves out on some Pythons and platforms, where they have no release (the environment
# markers in pyproject.toml; tests/test_suite.py checks that the two agree): there the report says why,
# instead of a pip command that would install nothing. Each rule gets (python, sys_platform, machine).
_LEFT_OUT = {
    "onnxruntime": (lambda py, plat, mach: py >= (3, 15) or (plat == "darwin" and mach == "x86_64" and py >= (3, 14)),
                    "no onnxruntime release for this Python and platform yet, so [onnx] leaves it out; "
                    "exporting ONNX files does not need it"),
}


def _python() -> tuple:
    return tuple(sys.version_info[:2])


def _machine() -> tuple:
    """``(sys.platform, platform.machine())``: what environment markers call sys_platform and platform_machine."""
    return sys.platform, platform.machine()


class Check(NamedTuple):
    """One line of a :func:`doctor` report. ``status`` is ``ok``, ``missing`` (optional) or ``error``."""

    kind: str  # "facet", "package" or "tool"
    name: str
    status: str
    detail: str = ""


def suites() -> list:
    """Every :class:`Suite`."""
    return list(SUITES.values())


def get(name: str) -> Suite:
    """The suite called ``name``."""
    if name not in SUITES:
        raise KeyError(f"no suite {name!r}; choose from {', '.join(SUITES)}")
    return SUITES[name]


def _facet_check(name: str) -> Check:
    try:
        facet = _facets.get(name)
    except KeyError:
        return Check("facet", name, "error", "not in the facet manifest")
    try:
        importlib.import_module(f"axyvora.{name}")
    except ImportError as e:
        runtime = "" if facet.runtime else " (not in the axyvora-runtime wheel: install axyvora-ml)"
        return Check("facet", name, "error", f"{e}{runtime}")
    return Check("facet", name, "ok", facet.summary)


def doctor(name: Optional[str] = None, find_module: Callable = importlib.util.find_spec,
           which: Callable = shutil.which) -> list:
    """Check that this environment can run suite ``name`` (every suite if ``None``).

    Facets that fail to import are errors; recommended packages and tools that are absent
    are ``missing`` (the suite works, with less). Returns :class:`Check` rows.
    """
    chosen = suites() if name is None else [get(name)]
    rows, seen = [], set()
    for s in chosen:
        for f in s.facets:
            if ("facet", f) not in seen:
                seen.add(("facet", f))
                rows.append(_facet_check(f))
        for extra in s.extras:
            for mod in _EXTRAS.get(extra, ()):
                if ("package", mod) in seen:
                    continue
                seen.add(("package", mod))
                found = find_module(mod) is not None
                hint = f'pip install "axyvora-ml[{extra}]"'
                if mod in _LEFT_OUT and _LEFT_OUT[mod][0](_python(), *_machine()):
                    hint = _LEFT_OUT[mod][1]
                rows.append(Check("package", mod, "ok" if found else "missing", "" if found else hint))
        for tool, why in s.tools:
            if ("tool", tool) in seen:
                continue
            seen.add(("tool", tool))
            alt = next((t for t in (tool, "gcc", "clang") if which(t)), None) if tool == "cc" else which(tool)
            rows.append(Check("tool", tool, "ok" if alt else "missing", why if alt else f"install it to {why}"))
    return rows


def report(name: Optional[str] = None, rows: Optional[list] = None) -> str:
    """:func:`doctor` as text (ASCII only, so it prints on any console)."""
    rows = doctor(name) if rows is None else rows
    mark = {"ok": "[ok]", "missing": "[--]", "error": "[!!]"}
    lines = [f"axyvora-ml {__version__}, Python {platform.python_version()} on {sys.platform}"
             + (f": suite {name}" if name else ": every suite")]
    for r in rows:
        lines.append(f"  {mark[r.status]} {r.kind:<7} {r.name:<14} {r.detail}")
    errors = sum(r.status == "error" for r in rows)
    missing = sum(r.status == "missing" for r in rows)
    lines.append(f"{len(rows)} checks: {errors} errors, {missing} optional items missing")
    return "\n".join(lines)


def environment(name: str, fmt: str = "conda", package: Optional[str] = None, python: str = "3.12") -> str:
    """An environment file for suite ``name``: Axyvora ML with the suite's extras.

    ``fmt`` is ``"conda"`` (an ``environment.yml``), ``"requirements"`` (a ``requirements.txt``)
    or ``"pip"`` (one ``pip install`` command). ``package`` is where Axyvora is installed from: by
    default this version's wheel on its GitHub release (Axyvora ML is not on PyPI), or a path or URL
    (``"."`` for a checkout). ``"axyvora-ml"`` gives a plain ``axyvora-ml>=version`` requirement, for
    an index that has it.
    """
    s = get(name)
    if package is None:
        from .scaffold import _install_requirement

        req = _install_requirement(extras=s.extras)
    elif "://" in package:  # a URL takes extras only after the project name (PEP 508)
        req = f"axyvora-ml[{','.join(s.extras)}] @ {package}" if s.extras else f"axyvora-ml @ {package}"
    else:
        req = f"{package}[{','.join(s.extras)}]" if s.extras else package
        if package == "axyvora-ml":
            req += f">={__version__.split('.dev')[0]}"
    if fmt == "requirements":
        return f"# axyvora suite: {s.name} ({s.audience})\n{req}\n"
    if fmt == "pip":  # double quotes work in bash, zsh, PowerShell and cmd.exe
        return f'python -m pip install "{req}"\n'
    if fmt == "conda":
        return (f"# axyvora suite: {s.name} ({s.audience})\n"
                f"# create it with: conda env create -f environment.yml && conda activate axyvora-{s.name}\n"
                f"name: axyvora-{s.name}\nchannels:\n  - conda-forge\ndependencies:\n  - python={python}\n"
                f"  - numpy\n  - pip\n  - pip:\n      - \"{req}\"\n")
    raise ValueError(f"fmt must be 'conda', 'requirements' or 'pip', not {fmt!r}")
