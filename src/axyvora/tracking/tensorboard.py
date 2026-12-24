"""TensorBoard-compatible event files, written without TensorFlow / TensorBoard.

:class:`SummaryWriter` writes ``events.out.tfevents.*`` files (TFRecord framing
with masked CRC-32C checksums, ``Event`` / ``Summary`` protocol buffers encoded
with Axyvora's own protobuf codec) that ``tensorboard --logdir`` reads:
scalars, histograms, text and images (PNG, encoded with ``zlib``).
"""

from __future__ import annotations

import os
import socket
import struct
import threading
import time
import zlib
from typing import Any, Optional

import numpy as np

from ..onnx._proto import encode, register_schemas

__all__ = ["SummaryWriter", "crc32c", "encode_png"]

register_schemas({
    "tb.Event": {1: ("wall_time", "double", False), 2: ("step", "int", False), 3: ("file_version", "str", False),
                 5: ("summary", "msg", False, "tb.Summary")},
    "tb.Summary": {1: ("value", "msg", True, "tb.Value")},
    "tb.Value": {1: ("tag", "str", False), 2: ("simple_value", "float", False), 4: ("image", "msg", False, "tb.Image"),
                 5: ("histo", "msg", False, "tb.Histogram"), 8: ("tensor", "msg", False, "tb.Tensor"),
                 9: ("metadata", "msg", False, "tb.Metadata")},
    "tb.Image": {1: ("height", "int", False), 2: ("width", "int", False), 3: ("colorspace", "int", False),
                 4: ("encoded_image_string", "bytes", False)},
    "tb.Histogram": {1: ("min", "double", False), 2: ("max", "double", False), 3: ("num", "double", False),
                     4: ("sum", "double", False), 5: ("sum_squares", "double", False),
                     6: ("bucket_limit", "double", True), 7: ("bucket", "double", True)},
    "tb.Metadata": {1: ("plugin_data", "msg", False, "tb.PluginData")},
    "tb.PluginData": {1: ("plugin_name", "str", False), 2: ("content", "bytes", False)},
    "tb.Tensor": {1: ("dtype", "int", False), 2: ("tensor_shape", "msg", False, "tb.Shape"),
                  8: ("string_val", "bytes", True)},
    "tb.Shape": {},
})

_DT_STRING = 7


def _crc_table() -> list[int]:
    table = []
    for i in range(256):
        c = i
        for _ in range(8):
            c = (c >> 1) ^ 0x82F63B78 if c & 1 else c >> 1
        table.append(c)
    return table


_TABLE = _crc_table()


def crc32c(data: bytes) -> int:
    """CRC-32C (Castagnoli), as used by TFRecord files."""
    crc = 0xFFFFFFFF
    table = _TABLE
    for b in data:
        crc = table[(crc ^ b) & 0xFF] ^ (crc >> 8)
    return crc ^ 0xFFFFFFFF


def _masked(data: bytes) -> int:
    c = crc32c(data)
    return (((c >> 15) | (c << 17)) + 0xA282EAD8) & 0xFFFFFFFF


def encode_png(image: np.ndarray) -> bytes:
    """PNG bytes of a ``(H, W)``, ``(H, W, C)`` or ``(C, H, W)`` image (uint8, or floats in [0, 1])."""
    img = np.asarray(image)
    if img.ndim == 3 and img.shape[0] in (1, 3, 4) and img.shape[-1] not in (1, 3, 4):
        img = np.transpose(img, (1, 2, 0))
    if img.dtype.kind == "f":
        img = np.clip(np.nan_to_num(img) * 255.0 + 0.5, 0, 255)
    img = img.astype(np.uint8)
    if img.ndim == 2:
        img = img[:, :, None]
    h, w, c = img.shape
    if c not in (1, 3, 4):
        raise ValueError(f"images need 1, 3 or 4 channels, got {c}")
    color = {1: 0, 3: 2, 4: 6}[c]
    raw = b"".join(b"\x00" + img[y].tobytes() for y in range(h))

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, color, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def _histogram(values: np.ndarray, bins: int) -> dict:
    v = np.asarray(values, dtype=np.float64).reshape(-1)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return {"min": 0.0, "max": 0.0, "num": 0.0, "sum": 0.0, "sum_squares": 0.0, "bucket_limit": [0.0],
                "bucket": [0.0]}
    lo, hi = float(v.min()), float(v.max())
    if lo == hi:
        lo, hi = lo - 0.5, hi + 0.5
    counts, edges = np.histogram(v, bins=bins, range=(lo, hi))
    return {"min": float(v.min()), "max": float(v.max()), "num": float(v.size), "sum": float(v.sum()),
            "sum_squares": float((v * v).sum()), "bucket_limit": edges[1:].tolist(), "bucket": counts.tolist()}


class SummaryWriter:
    """Write TensorBoard summaries to ``log_dir`` (thread-safe; call :meth:`close` or use ``with``)."""

    def __init__(self, log_dir: str = "runs", filename_suffix: str = "", flush_secs: float = 10.0) -> None:
        self.log_dir = log_dir
        os.makedirs(log_dir, exist_ok=True)
        name = f"events.out.tfevents.{int(time.time())}.{socket.gethostname()}.{os.getpid()}{filename_suffix}"
        self.path = os.path.join(log_dir, name)
        self._f = open(self.path, "ab")
        self._lock = threading.Lock()
        self._last_flush = time.time()
        self.flush_secs = flush_secs
        self._write({"wall_time": time.time(), "file_version": "brain.Event:2"})
        self.flush()

    def _write(self, event: dict) -> None:
        data = encode("tb.Event", event)
        header = struct.pack("<Q", len(data))
        record = header + struct.pack("<I", _masked(header)) + data + struct.pack("<I", _masked(data))
        with self._lock:
            if self._f.closed:
                raise ValueError("SummaryWriter is closed")
            self._f.write(record)
            if time.time() - self._last_flush > self.flush_secs:
                self._f.flush()
                self._last_flush = time.time()

    def _value(self, value: dict, step: Optional[int], wall_time: Optional[float]) -> None:
        self._write({"wall_time": time.time() if wall_time is None else float(wall_time),
                     "step": int(step or 0), "summary": {"value": [value]}})

    def add_scalar(self, tag: str, value: Any, step: Optional[int] = None, wall_time: Optional[float] = None) -> None:
        with np.errstate(over="ignore"):  # the format stores float32, where a larger value is infinite
            value = float(np.float32(float(value)))
        self._value({"tag": tag, "simple_value": value}, step, wall_time)

    def add_scalars(self, values: dict, step: Optional[int] = None, prefix: str = "") -> None:
        for k, v in values.items():
            self.add_scalar(prefix + k, v, step)

    def add_histogram(self, tag: str, values: Any, step: Optional[int] = None, bins: int = 64) -> None:
        if hasattr(values, "numpy"):
            values = values.numpy()
        self._value({"tag": tag, "histo": _histogram(values, bins)}, step, None)

    def add_text(self, tag: str, text: str, step: Optional[int] = None) -> None:
        self._value({"tag": tag, "metadata": {"plugin_data": {"plugin_name": "text", "content": b""}},
                     "tensor": {"dtype": _DT_STRING, "tensor_shape": {}, "string_val": [text.encode("utf-8")]}},
                    step, None)

    def add_image(self, tag: str, image: Any, step: Optional[int] = None) -> None:
        """``image``: ``(C, H, W)`` / ``(H, W, C)`` / ``(H, W)``, uint8 or floats in [0, 1]."""
        if hasattr(image, "numpy"):
            image = image.numpy()
        png = encode_png(image)
        w, h = struct.unpack(">II", png[16:24])  # IHDR: width, then height
        channels = {0: 1, 2: 3, 6: 4}[png[25]]
        self._value({"tag": tag, "image": {"height": h, "width": w, "colorspace": channels,
                                           "encoded_image_string": png}}, step, None)

    def add_hparams_text(self, hparams: dict, step: int = 0) -> None:
        """Record hyper-parameters as a Markdown table under the ``hparams`` text tag."""
        rows = "\n".join(f"| {k} | {v} |" for k, v in sorted(hparams.items()))
        self.add_text("hparams", "| parameter | value |\n|---|---|\n" + rows, step)

    def flush(self) -> None:
        with self._lock:
            if not self._f.closed:
                self._f.flush()
                self._last_flush = time.time()

    def close(self) -> None:
        with self._lock:
            if not self._f.closed:
                self._f.flush()
                self._f.close()

    def __enter__(self) -> "SummaryWriter":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
