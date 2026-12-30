"""Safe serialisation (no pickle anywhere).

* :func:`save` / :func:`load` store any nested structure of tensors, arrays,
  numbers, strings, lists, tuples and dicts (state dicts, optimizer states,
  checkpoints) in a single ``.npz`` file whose layout is described by JSON.
  Loading never executes code (``allow_pickle=False``).
* :func:`save_safetensors` / :func:`load_safetensors` read and write the
  `safetensors <https://github.com/huggingface/safetensors>`_ format natively,
  for interoperability with the Hugging Face ecosystem.
* Writes are atomic (temp file + rename), so a crash never leaves a corrupt checkpoint.
* Exported files (``.axm`` models, firmware bundles) take the times they record from
  ``SOURCE_DATE_EPOCH`` when it is set (:func:`source_date_epoch`), so exporting the same model
  again gives a byte-identical file with the same SHA-256.
"""

from __future__ import annotations

import datetime as _dt
import io
import json
import math
import operator
import os
import struct
import tempfile
import time
import zipfile
from collections import OrderedDict
from typing import Any, Callable, Optional, Union

import numpy as np

from ._tensor import Parameter, Tensor, _make

__all__ = ["save", "load", "save_safetensors", "load_safetensors", "safetensors_bytes",
           "load_safetensors_bytes", "save_checkpoint", "load_checkpoint"]

_FORMAT = "axyvora.npz/1"


def finite_json(v: Any) -> Any:
    """``v`` ready for ``json.dumps(..., allow_nan=False)``: NaN and infinities, which JSON lacks, become null."""
    if isinstance(v, float):
        return v if math.isfinite(v) else None
    if isinstance(v, dict):
        return {k: finite_json(x) for k, x in v.items()}
    return [finite_json(x) for x in v] if isinstance(v, (list, tuple)) else v


def _new_file_mode() -> int:
    mask = os.umask(0)
    os.umask(mask)
    return 0o666 & ~mask


#: permissions of newly written files: what ``open(path, "w")`` would give (temp files start as 0600)
FILE_MODE = _new_file_mode()

#: 1980-01-01 00:00:00 and 2107-12-31 23:59:58 UTC: the earliest and latest times a ZIP entry can record
_ZIP_FIRST, _ZIP_LAST = 315532800, 4354819198
#: 9999-12-31 23:59:59 UTC: the latest time an ISO 8601 date can show
_LAST_SECOND = 253402300799


def source_date_epoch() -> Optional[int]:
    """The ``SOURCE_DATE_EPOCH`` environment variable (seconds since 1970-01-01 UTC), or ``None`` when it is
    unset or empty.

    Set, it replaces the current time in the files Axyvora exports (``.axm`` models, firmware bundles):
    exporting the same weights gives the same bytes, so a rebuild can be checked against a recorded
    SHA-256 (https://reproducible-builds.org/specs/source-date-epoch/). A value that is not a
    non-negative integer is an error, as the specification asks, rather than silently ignored.
    """
    value = os.environ.get("SOURCE_DATE_EPOCH", "").strip()
    if not value:
        return None
    if not (value.isascii() and value.isdigit()) or int(value) > _LAST_SECOND:
        raise ValueError("SOURCE_DATE_EPOCH must be a whole number of seconds since 1970-01-01 UTC, before the "
                         f"year 10000, got {value!r}")
    return int(value)


def export_time() -> str:
    """The time an export records (ISO 8601, UTC, whole seconds): ``SOURCE_DATE_EPOCH`` when set, else now."""
    t = source_date_epoch()
    now = _dt.datetime.now(_dt.timezone.utc) if t is None else _dt.datetime.fromtimestamp(t, _dt.timezone.utc)
    return now.isoformat(timespec="seconds")


def zip_entry(name: str, mode: int = 0o600) -> Union[str, zipfile.ZipInfo]:
    """What to pass ``ZipFile.writestr`` for an entry ``name``. With ``SOURCE_DATE_EPOCH`` set: a
    ``ZipInfo`` with that time (UTC, so the time zone does not matter; within 1980-2107, the times a
    ZIP entry can hold), Unix permissions ``mode`` and Unix as the creating system, so Windows and
    Unix give the same bytes. Unset: ``name`` itself, so the entry gets the current time as before."""
    t = source_date_epoch()
    if t is None:
        return name
    info = zipfile.ZipInfo(name, date_time=time.gmtime(min(max(t, _ZIP_FIRST), _ZIP_LAST))[:6])
    info.create_system = 3  # Unix: the default is the machine's system (0 on Windows)
    info.external_attr = mode << 16
    return info


def _atomic_write(path: str, data: Union[bytes, Callable[[Any], Any]]) -> None:
    """Write ``data`` (bytes, or a function that writes to an open file) so that ``path`` is replaced whole."""
    d = os.path.dirname(os.path.abspath(path))
    os.makedirs(d, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=d, prefix=".tmp-", suffix=os.path.basename(path))
    try:
        with os.fdopen(fd, "wb") as f:
            data(f) if callable(data) else f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.chmod(tmp, FILE_MODE)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


def _encode(obj: Any, arrays: list) -> Any:
    if isinstance(obj, Tensor):
        arrays.append(obj.numpy())
        return {"__t__": len(arrays) - 1, "rg": bool(obj.requires_grad), "p": isinstance(obj, Parameter)}
    if isinstance(obj, np.ndarray):
        if obj.dtype == object:
            raise TypeError("object arrays cannot be saved safely")
        arrays.append(obj)
        return {"__a__": len(arrays) - 1}
    if isinstance(obj, np.generic):
        return {"__s__": obj.item(), "dt": str(obj.dtype)}
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, dict):
        return {"__d__": [[_encode(k, arrays), _encode(v, arrays)] for k, v in obj.items()],
                "od": isinstance(obj, OrderedDict)}
    if isinstance(obj, tuple):
        return {"__tu__": [_encode(v, arrays) for v in obj]}
    if isinstance(obj, list):
        return [_encode(v, arrays) for v in obj]
    if isinstance(obj, np.dtype):
        return {"__dt__": str(obj)}
    if isinstance(obj, type) and issubclass(obj, np.generic):
        return {"__dt__": str(np.dtype(obj))}
    if hasattr(obj, "state_dict") and callable(obj.state_dict):
        return _encode(obj.state_dict(), arrays)
    raise TypeError(f"cannot safely serialise object of type {type(obj).__name__}")


def _decode(obj: Any, arrays: Any) -> Any:
    if isinstance(obj, list):
        return [_decode(v, arrays) for v in obj]
    if not isinstance(obj, dict):
        return obj
    if "__t__" in obj:
        arr = np.array(arrays[f"a{obj['__t__']}"])
        if obj.get("p"):
            return Parameter(arr, requires_grad=obj.get("rg", True))
        t = _make(arr)
        if obj.get("rg"):
            t.requires_grad_(True)
        return t
    if "__a__" in obj:
        return np.array(arrays[f"a{obj['__a__']}"])
    if "__s__" in obj:
        return np.dtype(obj["dt"]).type(obj["__s__"])
    if "__d__" in obj:
        items = [(_decode(k, arrays), _decode(v, arrays)) for k, v in obj["__d__"]]
        return OrderedDict(items) if obj.get("od") else dict(items)
    if "__tu__" in obj:
        return tuple(_decode(v, arrays) for v in obj["__tu__"])
    if "__dt__" in obj:
        return np.dtype(obj["__dt__"])
    raise ValueError("corrupt structure in file")


def save(obj: Any, path: str) -> None:
    """Save a nested structure of tensors/arrays/numbers/strings to ``path``.

    Modules and optimizers can be passed directly (their ``state_dict`` is saved).
    """
    arrays: list[np.ndarray] = []
    structure = _encode(obj, arrays)
    meta = json.dumps({"format": _FORMAT, "structure": structure}).encode("utf-8")
    buf = io.BytesIO()
    payload = {f"a{i}": a for i, a in enumerate(arrays)}
    payload["__meta__"] = np.frombuffer(meta, dtype=np.uint8)
    np.savez(buf, **payload)
    _atomic_write(path, buf.getvalue())


def load(path: str) -> Any:
    """Load an object saved with :func:`save` (never unpickles)."""
    with np.load(path, allow_pickle=False) as data:
        if "__meta__" not in data.files:
            raise ValueError(f"{path} is not an Axyvora file")
        meta = json.loads(bytes(data["__meta__"]).decode("utf-8"))
        if meta.get("format") != _FORMAT:
            raise ValueError(f"unsupported format {meta.get('format')!r}")
        return _decode(meta["structure"], data)


# --------------------------------------------------------------------------- #
# safetensors
# --------------------------------------------------------------------------- #
_ST_DTYPES = {
    "F64": np.float64, "F32": np.float32, "F16": np.float16, "I64": np.int64, "I32": np.int32,
    "I16": np.int16, "I8": np.int8, "U8": np.uint8, "U16": np.uint16, "U32": np.uint32, "U64": np.uint64,
    "BOOL": np.bool_,
}
_NP_TO_ST = {np.dtype(v): k for k, v in _ST_DTYPES.items()}


def _to_bf16_bits(arr: np.ndarray) -> np.ndarray:
    u = np.ascontiguousarray(arr, dtype=np.float32).view(np.uint32)
    rounding = ((u >> 16) & 1) + np.uint32(0x7FFF)
    return ((u + rounding) >> 16).astype(np.uint16)


def safetensors_bytes(tensors: dict[str, Any], metadata: Optional[dict[str, str]] = None,
                      bf16: bool = False) -> bytes:
    """Serialise a ``{name: tensor}`` mapping to safetensors bytes."""
    header: dict[str, Any] = {}
    blobs = []
    offset = 0
    for name in sorted(tensors):
        value = tensors[name]
        arr = value.numpy() if isinstance(value, Tensor) else np.asarray(value)
        if bf16 and arr.dtype.kind == "f":
            raw, code = _to_bf16_bits(arr), "BF16"
        else:
            if arr.dtype not in _NP_TO_ST:
                raise TypeError(f"dtype {arr.dtype} is not supported by safetensors")
            raw, code = arr, _NP_TO_ST[arr.dtype]
        data = np.ascontiguousarray(raw).astype(raw.dtype.newbyteorder("<"), copy=False).tobytes()
        header[name] = {"dtype": code, "shape": list(arr.shape), "data_offsets": [offset, offset + len(data)]}
        blobs.append(data)
        offset += len(data)
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}
    hbytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    hbytes += b" " * (-len(hbytes) % 8)
    return struct.pack("<Q", len(hbytes)) + hbytes + b"".join(blobs)


def save_safetensors(tensors: dict[str, Any], path: str, metadata: Optional[dict[str, str]] = None,
                     bf16: bool = False) -> None:
    """Write a ``{name: tensor}`` mapping in safetensors format.

    With ``bf16=True`` floating tensors are stored as bfloat16 (halves file size).
    """
    _atomic_write(path, safetensors_bytes(tensors, metadata, bf16))


def _parse_safetensors(buf: Any, size: int) -> tuple[dict[str, np.ndarray], dict]:
    if size < 8:
        raise ValueError("not a safetensors file: too short")
    (hlen,) = struct.unpack("<Q", bytes(buf[:8]))
    if hlen > min(size - 8, 100 * 1024 * 1024):
        raise ValueError("invalid safetensors header length")
    try:
        header = json.loads(bytes(buf[8:8 + hlen]).decode("utf-8"))
    except (ValueError, RecursionError) as e:
        raise ValueError(f"invalid safetensors header: {e}") from None
    if not isinstance(header, dict):
        raise ValueError("invalid safetensors header: not a JSON object")
    base = 8 + hlen
    metadata = header.pop("__metadata__", {})
    out: dict[str, np.ndarray] = {}
    total = 0
    for name, info in header.items():
        try:
            start, end = (operator.index(v) for v in info["data_offsets"])
            shape = tuple(operator.index(v) for v in info["shape"])
            dtype = info["dtype"]
        except (KeyError, TypeError, ValueError):
            raise ValueError(f"invalid safetensors header: bad entry for tensor {name!r}") from None
        if not 0 <= start <= end <= size - base:
            raise ValueError(f"invalid offsets for tensor {name!r}")
        total += end - start
        if total > size - base:  # the format does not allow overlaps, which could demand any amount of memory
            raise ValueError(f"tensor {name!r} overlaps other tensors")
        raw = bytes(buf[base + start: base + end])
        if dtype == "BF16":
            arr = (np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16).view(np.float32)
        else:
            if not isinstance(dtype, str) or dtype not in _ST_DTYPES:
                raise ValueError(f"unsupported safetensors dtype {dtype!r}")
            dt = np.dtype(_ST_DTYPES[dtype]).newbyteorder("<")
            arr = np.frombuffer(raw, dtype=dt).astype(dt.newbyteorder("="), copy=False)
        if min(shape, default=0) < 0 or arr.size != math.prod(shape):
            raise ValueError(f"size mismatch for tensor {name!r}")
        out[name] = np.array(arr.reshape(shape))
    return out, metadata


def load_safetensors_bytes(data: bytes) -> tuple[dict[str, np.ndarray], dict]:
    """Parse safetensors bytes into ``({name: ndarray}, metadata)``."""
    return _parse_safetensors(memoryview(data), len(data))


def load_safetensors(path: str, return_metadata: bool = False) -> Any:
    """Read a safetensors file into ``{name: Tensor}`` (bfloat16 is widened to float32)."""
    size = os.path.getsize(path)
    mm = np.memmap(path, dtype=np.uint8, mode="r") if size else b""
    try:
        arrays, metadata = _parse_safetensors(mm, size)
    finally:
        del mm
    out = {k: _make(v) for k, v in arrays.items()}
    return (out, metadata) if return_metadata else out


# --------------------------------------------------------------------------- #
# checkpoints
# --------------------------------------------------------------------------- #
def save_checkpoint(path: str, model: Any = None, optimizer: Any = None, scheduler: Any = None, **extra: Any) -> None:
    """Save model / optimizer / scheduler state plus arbitrary metadata atomically."""
    state: dict[str, Any] = {"extra": extra}
    if model is not None:
        state["model"] = model.state_dict()
    if optimizer is not None:
        state["optimizer"] = optimizer.state_dict()
    if scheduler is not None:
        state["scheduler"] = scheduler.state_dict()
    save(state, path)


def load_checkpoint(path: str, model: Any = None, optimizer: Any = None, scheduler: Any = None,
                    strict: bool = True) -> dict:
    """Restore states saved by :func:`save_checkpoint`; returns the ``extra`` dict."""
    state = load(path)
    if model is not None and "model" in state:
        model.load_state_dict(state["model"], strict=strict)
    if optimizer is not None and "optimizer" in state:
        optimizer.load_state_dict(state["optimizer"])
    if scheduler is not None and "scheduler" in state:
        scheduler.load_state_dict(state["scheduler"])
    return state.get("extra", {})
