"""Plugins: extend Axyvora from your own package through Python entry points.

A plugin is an installed distribution that declares entry points in one of three groups:

``axyvora.ops``
    A module that defines custom operators with :mod:`axyvora.library`. Model loading imports
    these automatically when a graph names an op it does not know, so a model that uses
    ``mylib::fused_gelu`` loads wherever ``mylib`` is installed.

``axyvora.cli``
    A function ``configure(parser) -> handler`` that adds a subcommand to the ``axyvora``
    command. The entry-point name is the command name; ``parser`` is that command's
    ``argparse.ArgumentParser``, and ``handler(args)`` runs it and returns an exit code. The
    first line of the function's docstring is the command's help text.

``axyvora.plugins``
    Anything else: a module, or a callable that :func:`load` calls once with no arguments
    (register callbacks, metrics, environments, ...). Nothing is loaded until you call
    :func:`load`, so ``import axyvora`` stays fast and plugins can never break it.

Declare them in the plugin's ``pyproject.toml``::

    [project.entry-points."axyvora.ops"]
    mylib = "mylib.ops"

    [project.entry-points."axyvora.cli"]
    mylib = "mylib.cli:configure"

    [project.entry-points."axyvora.plugins"]
    mylib = "mylib:register"

``axyvora init my-ext --template extension`` writes a complete, tested plugin package, and
``axyvora info --facets`` lists the plugins it finds. A plugin that fails to load is reported
(as a warning, and in :func:`errors`) instead of breaking the program.
"""

from __future__ import annotations

import warnings
from typing import Any, Callable, Optional

__all__ = ["GROUPS", "PluginWarning", "entry_points", "discover", "load", "load_ops", "cli_commands", "errors"]

#: the entry-point groups Axyvora reads, with what each entry point must name
GROUPS = {
    "axyvora.ops": "a module that defines custom ops with axyvora.library",
    "axyvora.cli": "a function configure(parser) -> handler that adds an `axyvora` subcommand",
    "axyvora.plugins": "a module, or a callable run once by axyvora.plugins.load()",
}

_LOADED: dict = {}  # (group, name) -> loaded object
_REGISTERED: dict = {}  # (group, name) -> what an axyvora.plugins callable returned when it was called
_ERRORS: dict = {}  # (group, name) -> error message


class PluginWarning(UserWarning):
    """A plugin could not be loaded."""


def entry_points(group: str) -> list:
    """The ``importlib.metadata`` entry points installed in ``group`` (sorted by name).

    Unreadable package metadata yields no entry points rather than an error."""
    from importlib import metadata

    try:
        eps = metadata.entry_points()
        selected = eps.select(group=group) if hasattr(eps, "select") else eps.get(group, [])  # Python 3.9: a dict
    except Exception:  # noqa: BLE001 - broken metadata of some other package must not break Axyvora
        return []
    unique = {ep.name: ep for ep in selected}  # a distribution found twice on sys.path lists its entry points twice
    return [unique[name] for name in sorted(unique)]


def _owners(group: str) -> dict:
    """``{(name, value): distribution name}`` for ``group``: Python 3.9 entry points do not know their package."""
    from importlib import metadata

    owners: dict = {}
    try:
        for dist in metadata.distributions():
            for ep in dist.entry_points:
                if ep.group == group:
                    owners.setdefault((ep.name, ep.value), dist.metadata["Name"])
    except Exception:  # noqa: BLE001 - unreadable metadata: the package name stays unknown
        pass
    return owners


def discover() -> dict:
    """``{group: [{"name", "value", "package"}]}`` for every installed plugin (nothing is imported)."""
    out = {}
    for group in GROUPS:
        owners = None
        rows = []
        for ep in entry_points(group):
            package = getattr(getattr(ep, "dist", None), "name", None)  # Python 3.10+
            if package is None:
                owners = _owners(group) if owners is None else owners
                package = owners.get((ep.name, ep.value))
            rows.append({"name": ep.name, "value": ep.value, "package": package})
        out[group] = rows
    return out


def _load_one(group: str, ep: Any) -> Optional[Any]:
    key = (group, ep.name)
    if key in _LOADED:
        return _LOADED[key]
    if key in _ERRORS:  # failed earlier in this process: reported once, not retried
        return None
    try:
        obj = ep.load()
    except Exception as e:  # noqa: BLE001 - report the broken plugin, keep going
        _ERRORS[key] = f"{type(e).__name__}: {e}"
        warnings.warn(f"axyvora plugin {ep.name!r} ({group} = {ep.value!r}) failed to load: {_ERRORS[key]}",
                      PluginWarning, stacklevel=3)
        return None
    _ERRORS.pop(key, None)
    _LOADED[key] = obj
    return obj


def load(group: str = "axyvora.plugins") -> dict:
    """Load every plugin in ``group``; returns ``{name: loaded object}`` for the ones that loaded.

    For ``axyvora.plugins``, a loaded callable is called once (that is how a plugin registers
    itself); its return value is what the result maps the name to. Loading is idempotent.
    """
    if group not in GROUPS:
        raise ValueError(f"unknown plugin group {group!r}; expected one of {sorted(GROUPS)}")
    out = {}
    for ep in entry_points(group):
        key = (group, ep.name)
        if key in _REGISTERED:  # registered earlier in this process: not called again
            out[ep.name] = _REGISTERED[key]
            continue
        obj = _load_one(group, ep)
        if obj is None:
            continue
        if group == "axyvora.plugins" and callable(obj) and not isinstance(obj, type):
            try:
                result = obj()
            except Exception as e:  # noqa: BLE001 - report the broken plugin, keep going
                _LOADED.pop(key, None)  # with the error recorded, later calls skip it
                _ERRORS[key] = f"{type(e).__name__}: {e}"
                warnings.warn(f"axyvora plugin {ep.name!r} raised while registering: {_ERRORS[key]}", PluginWarning,
                              stacklevel=2)
                continue
            _REGISTERED[key] = result
            out[ep.name] = result
        else:
            out[ep.name] = obj
    return out


def load_ops() -> list:
    """Import every ``axyvora.ops`` plugin module; returns the names that loaded."""
    return sorted(load("axyvora.ops"))


def cli_commands() -> dict:
    """``{command: configure}`` for the ``axyvora.cli`` plugins whose function loaded."""
    return {name: fn for name, fn in load("axyvora.cli").items() if callable(fn)}


def errors() -> dict:
    """``{"group:name": error message}`` for plugins that failed to load in this process."""
    return {f"{g}:{n}": msg for (g, n), msg in sorted(_ERRORS.items())}


def _reset() -> None:  # tests: forget what was loaded
    _LOADED.clear()
    _REGISTERED.clear()
    _ERRORS.clear()


def _help_line(fn: Callable) -> str:
    doc = (getattr(fn, "__doc__", None) or "").strip()
    return doc.splitlines()[0] if doc else ""
