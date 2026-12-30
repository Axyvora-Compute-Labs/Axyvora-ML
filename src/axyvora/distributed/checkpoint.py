"""Sharded checkpoints: every rank writes its own part, and any number of ranks can read them back.

::

    # every rank calls it (inside ax.distributed.launch, or with no process group at all)
    ax.distributed.save_sharded("ckpt/step-1000", model, optimizer, extra={"step": 1000})

    # later, possibly with a different number of ranks: each rank reads only its slices
    extra = ax.distributed.load_sharded("ckpt/step-1000", model, optimizer)

    # or, in one process: the full tensors (consolidates a tensor-parallel checkpoint)
    state = ax.distributed.load_sharded("ckpt/step-1000")

Layout: ``rank-00000-of-00004.safetensors`` per rank plus ``manifest.json``. The manifest is
written last, after every rank has finished, so a checkpoint without it is incomplete and is
never loaded (:func:`latest_checkpoint` skips it).

A tensor is either **sharded** or **replicated**. A sharded tensor is split along one axis in
rank order. For tensor-parallel layers this is detected automatically:
``ColumnParallelLinear`` weights and biases along axis 0, ``RowParallelLinear`` weights along
axis 1. ``shard_axes={"name": axis}`` declares others. A replicated tensor is identical on
every rank, so it is written once, by one rank (spread round-robin). Loading cuts the slice that
each tensor needs for the current rank and world size out of the saved pieces. That is how a
checkpoint saved by 4 ranks loads on 2, on 8, or in one process. Optimizer state (Adam moments
and the like) follows the sharding of its parameter.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import struct
import uuid
from typing import Any, Optional

import numpy as np

from .._tensor import Tensor, _make

__all__ = ["save_sharded", "load_sharded", "latest_checkpoint", "sharding_spec"]

_SHARD_FILE = re.compile(r"rank-\d{5}-of-\d{5}(-[0-9a-f]{8})?\.safetensors")
_MANIFEST = "manifest.json"
_FORMAT = 1


def _rank_world() -> tuple[int, int]:
    from . import get_rank, get_world_size, is_initialized

    return (get_rank(), get_world_size()) if is_initialized() else (0, 1)


def _barrier() -> None:
    from . import barrier, is_initialized

    if is_initialized():
        barrier()


def _gather_json(obj: Any) -> list:
    from . import all_gather, is_initialized

    if not is_initialized():
        return [obj]
    raw = np.frombuffer(json.dumps(obj).encode("utf-8"), dtype=np.uint8)
    return [json.loads(bytes(p.astype(np.uint8)).decode("utf-8")) for p in all_gather(raw)]


def sharding_spec(model: Any) -> dict:
    """``{state_dict key: axis}`` for the tensor-parallel layers in ``model``."""
    from .tensor_parallel import ColumnParallelLinear, RowParallelLinear

    spec: dict = {}
    for prefix, m in model.named_modules():
        pre = f"{prefix}." if prefix else ""
        if isinstance(m, ColumnParallelLinear):
            spec[pre + "weight"] = 0
            if m.bias is not None:
                spec[pre + "bias"] = 0
        elif isinstance(m, RowParallelLinear):
            spec[pre + "weight"] = 1
    return spec


def _arrays(state: dict) -> dict:
    out = {}
    for k, v in state.items():
        a = v.numpy() if isinstance(v, Tensor) else np.asarray(v)
        out[k] = np.asarray(a, order="C")  # not ascontiguousarray, which turns a 0-d array into (1,)
    return out


def _optimizer_tensors(model: Any, optimizer: Any, spec: dict) -> tuple[dict, dict, list]:
    """Flatten optimizer state to ``optim/<param name>/<slot>`` tensors (sharded like their parameter)."""
    names = {id(p): n for n, p in model.named_parameters()}
    tensors: dict = {}
    scalars: dict = {}
    for group in optimizer.param_groups:
        for p in group["params"]:
            name = names.get(id(p))
            if name is None:
                raise ValueError("the optimizer holds a parameter that is not in the model")
            for slot, value in optimizer.state.get(p, {}).items():
                key = f"optim/{name}/{slot}"
                if isinstance(value, np.ndarray) or isinstance(value, Tensor):
                    arr = value.numpy() if isinstance(value, Tensor) else value
                    tensors[key] = np.asarray(arr, order="C")
                    if name in spec and arr.shape == tuple(p.shape):
                        spec[key] = spec[name]
                else:
                    scalars[key] = value if isinstance(value, (int, float, bool, str)) or value is None \
                        else float(value)
    groups = [{k: v for k, v in g.items() if k != "params"} for g in optimizer.param_groups]
    for g in groups:
        for k, v in list(g.items()):
            if isinstance(v, tuple):
                g[k] = list(v)
            elif isinstance(v, (np.floating, np.integer)):
                g[k] = v.item()
    return tensors, scalars, groups


def save_sharded(path: str, model: Any = None, optimizer: Any = None, *, state: Optional[dict] = None,
                 shard_axes: Optional[dict] = None, extra: Optional[dict] = None) -> str:
    """Write this rank's part of a checkpoint to directory ``path``; every rank must call it.

    Save a ``model`` (``nn.Module``) and optionally its ``optimizer``, or any ``state`` dict of
    tensors. ``extra`` is a JSON-serialisable dict stored in the manifest (step, epoch, metrics).
    It returns ``path``. A checkpoint that is already there stays complete until the new one is, so a
    run that stops while saving can still resume from it.
    """
    rank, world = _rank_world()
    spec = dict(sharding_spec(model)) if model is not None else {}
    spec.update(shard_axes or {})
    tensors: dict = {}
    if model is not None:
        tensors.update(_arrays(model.state_dict()))
    if state is not None:
        overlap = set(state) & set(tensors)
        if overlap:
            raise ValueError(f"state repeats model keys: {sorted(overlap)[:3]}")
        tensors.update(_arrays(state))
    scalars: dict = {}
    groups: list = []
    if optimizer is not None:
        if model is None:
            raise ValueError("saving an optimizer needs the model (to name its parameters)")
        opt_tensors, scalars, groups = _optimizer_tensors(model, optimizer, spec)
        tensors.update(opt_tensors)
    if rank == 0:
        os.makedirs(path, exist_ok=True)
    _barrier()
    # files of their own when a checkpoint is replaced; rank 0 picks the suffix for all ranks
    suffix = _gather_json(f"-{uuid.uuid4().hex[:8]}" if os.path.exists(os.path.join(path, _MANIFEST)) else "")[0]
    os.makedirs(path, exist_ok=True)
    keys = sorted(tensors)
    local = {}
    pieces = {}
    for i, k in enumerate(keys):
        a = tensors[k]
        axis = spec.get(k)
        if axis is not None:
            axis = axis % max(a.ndim, 1)
            local[k] = a
            pieces[k] = {"axis": axis, "length": int(a.shape[axis]), "shape": list(a.shape), "dtype": a.dtype.str}
        elif i % world == rank:  # replicated: one writer, chosen round-robin
            local[k] = a
            pieces[k] = {"axis": None, "shape": list(a.shape), "dtype": a.dtype.str}
    fname = f"rank-{rank:05d}-of-{world:05d}{suffix}.safetensors"
    _write(os.path.join(path, fname), local)
    everyone = _gather_json({"file": fname, "pieces": pieces})
    if rank == 0:
        entries: dict = {}
        for r, part in enumerate(everyone):
            for k, p in part["pieces"].items():
                e = entries.setdefault(k, {"axis": p["axis"], "dtype": p["dtype"], "pieces": []})
                e["pieces"].append({"rank": r, "file": part["file"], "length": p.get("length"),
                                    "shape": p["shape"]})
        for e in entries.values():
            if e["axis"] is None:
                e["shape"] = e["pieces"][0]["shape"]
                e["pieces"] = e["pieces"][:1]
            else:
                ax_ = e["axis"]
                start = 0
                for p in e["pieces"]:
                    p["start"] = start
                    start += p["length"]
                shape = list(e["pieces"][0]["shape"])
                shape[ax_] = start
                e["shape"] = shape
        manifest = {"format": _FORMAT, "world_size": world, "tensors": entries, "optimizer_scalars": scalars,
                    "param_groups": groups, "extra": extra or {}}
        _write_text(os.path.join(path, _MANIFEST), json.dumps(manifest, indent=1, sort_keys=True, default=_jsonable))
        current = {part["file"] for part in everyone}
        for old in os.listdir(path):  # of the checkpoint just replaced, or of a save that stopped half-way
            if _SHARD_FILE.fullmatch(old) and old not in current:
                with contextlib.suppress(OSError):  # Windows: another process still has it open
                    os.remove(os.path.join(path, old))
    _barrier()
    return path


def _jsonable(v: Any) -> Any:
    if isinstance(v, (np.integer, np.floating, np.bool_)):
        return v.item()
    if isinstance(v, np.ndarray) and v.ndim == 0:
        return v.item()
    raise TypeError(f"cannot store {type(v).__name__} in the checkpoint manifest")


def _write(path: str, arrays: dict) -> None:
    from ..serialization import save_safetensors

    save_safetensors({k: _make(v) for k, v in arrays.items()}, path)


def _write_text(path: str, text: str) -> None:
    from ..serialization import _atomic_write

    _atomic_write(path, text.encode("utf-8"))


class _Reader:
    """Memory-mapped safetensors file: ``get(key)`` is a view, so slicing reads only what is used."""

    def __init__(self, path: str) -> None:
        with open(path, "rb") as f:
            (hlen,) = struct.unpack("<Q", f.read(8))
            self.header = json.loads(f.read(hlen).decode("utf-8"))
        self.header.pop("__metadata__", None)
        self.base = 8 + hlen
        size = os.path.getsize(path)
        self.mm = np.memmap(path, dtype=np.uint8, mode="r") if size > self.base else None

    def get(self, key: str) -> np.ndarray:
        from ..serialization import _ST_DTYPES

        info = self.header[key]
        start, end = info["data_offsets"]
        dt = np.dtype(_ST_DTYPES[info["dtype"]]).newbyteorder("<")
        raw = self.mm[self.base + start:self.base + end] if self.mm is not None else np.zeros(0, np.uint8)
        return raw.view(dt).reshape(tuple(info["shape"]))


def _read_manifest(path: str) -> dict:
    manifest = os.path.join(path, _MANIFEST)
    if not os.path.isfile(manifest):
        raise FileNotFoundError(f"{path} is not a complete sharded checkpoint (no {_MANIFEST}); "
                                "it may still be being written, or the run stopped while saving")
    with open(manifest, encoding="utf-8") as f:
        meta = json.load(f)
    if meta.get("format") != _FORMAT:
        raise ValueError(f"unsupported checkpoint format {meta.get('format')!r}")
    return meta


def _assemble(path: str, entry: dict, readers: dict, axis_slice: Optional[tuple] = None) -> np.ndarray:
    """The full tensor, or ``[a, b)`` of it along its shard axis, from the saved pieces."""
    def reader(f: str) -> _Reader:
        if f not in readers:
            readers[f] = _Reader(os.path.join(path, f))
        return readers[f]

    if entry["axis"] is None:
        p = entry["pieces"][0]
        return np.array(reader(p["file"]).get(entry["_name"]))
    ax_ = entry["axis"]
    total = entry["shape"][ax_]
    a, b = axis_slice if axis_slice is not None else (0, total)
    shape = list(entry["shape"])
    shape[ax_] = b - a
    out = np.empty(shape, dtype=np.dtype(entry["dtype"]))
    for p in entry["pieces"]:
        lo, hi = max(a, p["start"]), min(b, p["start"] + p["length"])
        if lo >= hi:
            continue
        src = reader(p["file"]).get(entry["_name"])
        take = [slice(None)] * src.ndim
        take[ax_] = slice(lo - p["start"], hi - p["start"])
        put = [slice(None)] * out.ndim
        put[ax_] = slice(lo - a, hi - a)
        out[tuple(put)] = src[tuple(take)]
    return out


def load_sharded(path: str, model: Any = None, optimizer: Any = None, *, shard_axes: Optional[dict] = None,
                 strict: bool = True) -> Any:
    """Load a checkpoint written by :func:`save_sharded`, resharding to this process group.

    With a ``model``, its parameters and buffers (and the ``optimizer``'s state, if given) are
    filled with this rank's slices, and the manifest's ``extra`` dict is returned. Without a
    model, it returns ``{name: Tensor}`` with every tensor assembled in full.
    """
    meta = _read_manifest(path)
    entries = meta["tensors"]
    for name, e in entries.items():
        e["_name"] = name
    readers: dict = {}
    if model is None:
        return {name: _make(_assemble(path, e, readers)) for name, e in entries.items()}
    rank, world = _rank_world()
    spec = dict(sharding_spec(model))
    spec.update(shard_axes or {})

    def axis_for(name: str) -> Optional[int]:
        if name in spec:
            return spec[name]
        if name.startswith("optim/"):  # optimizer slots are sharded like their parameter
            return spec.get(name[len("optim/"):name.rindex("/")])
        return None

    def local(name: str, shape: tuple) -> np.ndarray:
        e = entries.get(name)
        if e is None:
            raise KeyError(name)
        want = axis_for(name)
        if want is not None and len(shape) == len(e["shape"]):
            want %= len(shape)
            total = e["shape"][want]
            if total % world:
                raise ValueError(f"{name}: dimension {total} cannot be split evenly over {world} ranks")
            n = total // world
            if e["axis"] == want:  # read only the slices this rank needs
                part = _assemble(path, e, readers, (rank * n, (rank + 1) * n))
            else:  # saved whole (or split another way): cut this rank's slice out of the full tensor
                full = _assemble(path, e, readers)
                part = np.take(full, np.arange(rank * n, (rank + 1) * n), axis=want)
        else:
            part = _assemble(path, e, readers)
        if part.shape == (1,) and shape == ():  # releases before 0.4 saved 0-d buffers (BatchNorm's counter) so
            part = part.reshape(())
        if tuple(part.shape) != tuple(shape):
            raise ValueError(f"{name}: checkpoint gives shape {tuple(part.shape)}, the model needs {tuple(shape)}")
        return part

    own = model.state_dict()
    state = {}
    missing = []
    for name, t in own.items():
        try:
            state[name] = local(name, tuple(t.shape))
        except KeyError:
            missing.append(name)
    if missing and strict:
        raise KeyError(f"checkpoint has no entry for {missing[:5]}{' ...' if len(missing) > 5 else ''}")
    model.load_state_dict(state, strict=False)
    if optimizer is not None:
        _load_optimizer(model, optimizer, meta, entries, local, axis_for)
    return meta.get("extra", {})


def _load_optimizer(model: Any, optimizer: Any, meta: dict, entries: dict, local: Any, axis_for: Any) -> None:
    names = {id(p): n for n, p in model.named_parameters()}
    groups = meta.get("param_groups", [])
    if len(groups) != len(optimizer.param_groups):
        raise ValueError("the checkpoint's optimizer has a different number of parameter groups")
    for saved, own in zip(groups, optimizer.param_groups):
        for k, v in saved.items():
            own[k] = tuple(v) if isinstance(v, list) and isinstance(own.get(k), tuple) else v
    scalars = meta.get("optimizer_scalars", {})
    optimizer.state = {}
    for group in optimizer.param_groups:
        for p in group["params"]:
            name = names[id(p)]
            prefix = f"optim/{name}/"
            slots = {k[len(prefix):] for k in list(entries) + list(scalars) if k.startswith(prefix)}
            if not slots:
                continue
            st = {}
            for slot in slots:
                key = prefix + slot
                if key in scalars:
                    st[slot] = scalars[key]
                else:
                    saved = tuple(entries[key]["shape"])
                    shape = tuple(p.shape) if len(saved) == p.ndim and axis_for(key) is not None else saved
                    arr = local(key, shape)
                    st[slot] = arr.astype(p.dtype) if arr.shape == tuple(p.shape) and arr.dtype.kind == "f" else arr
            optimizer.state[p] = st


def latest_checkpoint(directory: str) -> Optional[str]:
    """The most recent complete checkpoint under ``directory`` (by the number in its name), or ``None``."""
    if not os.path.isdir(directory):
        return None
    best: Optional[tuple] = None
    for name in os.listdir(directory):
        full = os.path.join(directory, name)
        if not os.path.isfile(os.path.join(full, _MANIFEST)):
            continue
        nums = re.findall(r"\d+", name)
        key = (int(nums[-1]) if nums else -1, os.path.getmtime(os.path.join(full, _MANIFEST)))
        if best is None or key > best[0]:
            best = (key, full)
    return best[1] if best else None
