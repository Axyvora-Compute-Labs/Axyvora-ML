"""Compiler autotuning: measure candidate configurations on the real model and inputs, keep the fastest.

::

    tuned = ax.compiler.autotune(model, x)          # or ax.compile(model, autotune=x)
    tuned(x)                                         # runs with the winning configuration
    tuned.config, tuned.table                        # what won, and every candidate's time

The search space covers choices whose best value depends on the model, the input sizes and
the machine:

* **compiler passes** — the default pipeline and variants without each fusion pass (a fused
  kernel is not always faster on every BLAS / shape);
* **attention block size** — how many score elements the blocked attention materialises at
  once (cache-friendly small blocks vs fewer, larger matrix products);
* **BLAS threads** — when ``threadpoolctl`` is installed.

Every candidate's output is checked against the default configuration (``rtol``) before it
can win. Results are cached on disk (``~/.cache/axyvora/autotune.json``, or
``$AXYVORA_CACHE_DIR``) keyed by the graph, the input signature and the machine, so later runs
skip the search.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

from .._tensor import Tensor
from .passes import DEFAULT_PASSES

__all__ = ["autotune", "TunedModel", "cache_path"]

BLOCK_CHOICES = (1 << 16, 1 << 18, 1 << 20, 1 << 22, 1 << 24)


def cache_path() -> str:
    root = os.environ.get("AXYVORA_CACHE_DIR") or os.path.join(os.path.expanduser("~"), ".cache", "axyvora")
    return os.path.join(root, "autotune.json")


def _machine() -> str:
    from ..hardware import inventory

    inv = inventory()
    return f"{inv['cpu']}|{inv['logical_cores']}|{inv['blas'].get('name')}|numpy{np.__version__}"


def _graph_key(compiled: Any, arrays: list) -> str:
    g = compiled._entry(arrays)[0]
    sig = [(n.op, tuple(n.inputs), json.dumps(n.attrs, sort_keys=True, default=str)) for n in g.nodes]
    shapes = [(a.dtype.str, a.shape) for a in arrays]
    return hashlib.sha256(repr((sig, shapes, _machine())).encode()).hexdigest()[:24]


@dataclass
class TunedModel:
    """A compiled model bound to the configuration that measured fastest."""

    compiled: Any
    config: dict
    table: list = field(default_factory=list)  # [(config, median seconds or error)]
    from_cache: bool = False

    def __call__(self, *args: Any) -> Any:
        from ..ops import attention as _attn

        prev = _attn._BLOCK_ELEMS
        _attn._BLOCK_ELEMS = int(self.config["attention_block"])
        try:
            if self.config.get("threads"):
                from threadpoolctl import threadpool_limits  # type: ignore

                with threadpool_limits(self.config["threads"]):
                    return self.compiled(*args)
            return self.compiled(*args)
        finally:
            _attn._BLOCK_ELEMS = prev

    @property
    def speedup(self) -> Optional[float]:
        """Default configuration's time / best time (None when loaded from the cache)."""
        times = [t for c, t in self.table if isinstance(t, float)]
        default = next((t for c, t in self.table if c.get("default") and isinstance(t, float)), None)
        return default / min(times) if default and times else None

    def summary(self) -> str:
        lines = [f"best: {self.config}" + (" (from cache)" if self.from_cache else "")]
        for c, t in sorted(self.table, key=lambda r: r[1] if isinstance(r[1], float) else 1e9):
            label = {k: v for k, v in c.items() if k != "default"}
            lines.append(f"  {t * 1000:9.3f} ms  {label}" if isinstance(t, float) else f"  failed     {label}: {t}")
        return "\n".join(lines)


def _pass_candidates() -> list[dict]:
    from ..ops import attention as _attn

    pass_sets = [tuple(DEFAULT_PASSES)] + [tuple(p for p in DEFAULT_PASSES if p != drop)
                                           for drop in ("fuse_elementwise", "fuse_attention", "fuse_normalization")]
    pass_sets.append(("cse",))
    return [{"passes": list(ps), "attention_block": _attn._BLOCK_ELEMS, "default": i == 0}
            for i, ps in enumerate(pass_sets)]


def autotune(model: Any, *example_inputs: Any, dynamic_batch: bool = True, repeat: int = 5, rtol: float = 1e-4,
             atol: float = 1e-5, use_cache: bool = True, max_candidates: Optional[int] = None,
             passes_only: bool = False) -> TunedModel:
    """Compile ``model`` with every candidate configuration, time it on ``example_inputs``, return the fastest.

    ``passes_only`` skips the attention-block search (useful for models without attention).
    """
    from ..hardware import measure
    from .api import CompiledModel

    arrays = [a.data if isinstance(a, Tensor) else np.asarray(a) for a in example_inputs]
    base = CompiledModel(model, DEFAULT_PASSES, dynamic_batch, 16)
    key = _graph_key(base, arrays)
    path = cache_path()
    if use_cache and os.path.exists(path):
        try:
            with open(path, encoding="utf-8") as f:
                cached = json.load(f).get(key)
        except (OSError, ValueError):
            cached = None
        if cached:
            return TunedModel(CompiledModel(model, cached["passes"], dynamic_batch, 16), cached, [], True)
    try:
        import threadpoolctl  # type: ignore  # noqa: F401

        threads = True
    except ImportError:
        threads = False
    has_attention = any(n.op == "Attention" for n in base._entry(arrays)[0].nodes)
    cands = _pass_candidates()
    reference = [np.asarray(o.numpy() if isinstance(o, Tensor) else o)
                 for o in _flat(TunedModel(base, cands[0])(*arrays))]
    table: list = []
    compiled_by_passes: dict[tuple, Any] = {tuple(DEFAULT_PASSES): base}
    budget = [max_candidates if max_candidates else 10**9]

    def run_stage(stage: list) -> None:
        for cfg in stage:
            if budget[0] <= 0:
                return
            budget[0] -= 1
            ps = tuple(cfg["passes"])
            cm = compiled_by_passes.setdefault(ps, CompiledModel(model, ps, dynamic_batch, 16))
            tm = TunedModel(cm, cfg)
            try:
                outs = [np.asarray(o.numpy() if isinstance(o, Tensor) else o) for o in _flat(tm(*arrays))]
                if len(outs) != len(reference) or not all(np.allclose(a, b, rtol=rtol, atol=atol)
                                                           for a, b in zip(outs, reference)):
                    table.append((cfg, "output differs from the default configuration"))
                    continue
                table.append((cfg, measure(lambda tm=tm: tm(*arrays), repeat=repeat)))
            except Exception as e:  # noqa: BLE001 - a failing candidate is recorded, not fatal
                table.append((cfg, f"{type(e).__name__}: {e}"))

    def best_so_far() -> dict:
        timed = [(c, t) for c, t in table if isinstance(t, float)]
        if not timed:
            raise RuntimeError("no autotuning candidate ran successfully:\n" + "\n".join(str(t) for _, t in table))
        return min(timed, key=lambda r: r[1])[0]

    # staged search: 1) pass pipelines, 2) attention block size with the best passes, 3) BLAS threads
    run_stage(cands)
    if has_attention and not passes_only:
        b = best_so_far()
        run_stage([{**b, "attention_block": blk, "default": False} for blk in BLOCK_CHOICES
                   if blk != b["attention_block"]])
    if threads:
        b = best_so_far()
        cores = os.cpu_count() or 1
        run_stage([{**b, "threads": t, "default": False} for t in sorted({1, 2, 4, cores}) if t <= cores])
    best_cfg = best_so_far()
    best = {k: v for k, v in best_cfg.items() if k != "default"}
    if use_cache:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        data = {}
        if os.path.exists(path):
            try:
                with open(path, encoding="utf-8") as f:
                    data = json.load(f)
            except (OSError, ValueError):
                data = {}
        data[key] = best
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f)
        os.replace(tmp, path)
    return TunedModel(compiled_by_passes[tuple(best["passes"])], best, table, False)


def _flat(out: Any) -> list:
    from ..tree import tree_flatten

    return tree_flatten(out)[0]


def machine_id() -> str:
    return f"{platform.node()}|{_machine()}"
