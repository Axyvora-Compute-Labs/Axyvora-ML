"""The KServe v2 / Open Inference Protocol (as spoken by NVIDIA Triton and KServe).

Implemented for both transports so standard clients (``tritonclient.http``,
``tritonclient.grpc``, KServe SDKs) can talk to an Axyvora server:

* REST: ``POST /v2/models/<name>[/versions/<v>]/infer`` with
  ``{"inputs": [{"name", "shape", "datatype", "data"}], "outputs": [...]}``,
  plus ``/v2/health/live``, ``/v2/health/ready``, ``/v2`` and model metadata/ready.
* gRPC: service ``inference.GRPCInferenceService`` (``ServerLive``,
  ``ServerReady``, ``ModelReady``, ``ServerMetadata``, ``ModelMetadata``,
  ``ModelInfer``) — messages encoded with Axyvora's own protobuf codec from the
  schemas below (field numbers from KServe's ``grpc_service.proto``), so no
  generated code or ``protobuf`` package is needed.

Tensor data may be sent typed (``contents``) or as little-endian
``raw_input_contents``; outputs are returned as ``raw_output_contents``, which
every v2 client accepts. ``BYTES`` (string) tensors are not supported.
"""

from __future__ import annotations

import json
import math
from typing import Any, Optional

import numpy as np

from ..onnx._proto import register_schemas

__all__ = ["DTYPE_TO_V2", "V2_TO_DTYPE", "parse_rest_request", "rest_response", "split_binary_body", "tensor_metadata",
           "SERVICE", "decode_infer_request", "encode_infer_response"]

SERVICE = "inference.GRPCInferenceService"

DTYPE_TO_V2 = {
    np.dtype(np.bool_): "BOOL", np.dtype(np.uint8): "UINT8", np.dtype(np.uint16): "UINT16",
    np.dtype(np.uint32): "UINT32", np.dtype(np.uint64): "UINT64", np.dtype(np.int8): "INT8",
    np.dtype(np.int16): "INT16", np.dtype(np.int32): "INT32", np.dtype(np.int64): "INT64",
    np.dtype(np.float16): "FP16", np.dtype(np.float32): "FP32", np.dtype(np.float64): "FP64",
}
V2_TO_DTYPE = {v: k for k, v in DTYPE_TO_V2.items()}


class ProtocolError(ValueError):
    """Malformed v2 request (HTTP 400 / gRPC INVALID_ARGUMENT)."""


def _dtype(name: str) -> np.dtype:
    dt = V2_TO_DTYPE.get(str(name).upper())
    if dt is None:
        raise ProtocolError(f"unsupported datatype {name!r} (BYTES tensors are not supported)")
    return dt


def tensor_metadata(spec: dict) -> dict:
    """``{"name", "datatype", "shape"}`` with -1 for dynamic dimensions (v2 convention)."""
    shape = [int(s) if isinstance(s, int) else -1 for s in spec.get("shape", [])]
    return {"name": spec["name"], "datatype": DTYPE_TO_V2.get(np.dtype(spec["dtype"]), "FP32"), "shape": shape}


def _tensor(name: Any, dt: np.dtype, shape: Any, values: Any) -> np.ndarray:
    """Build a request tensor from raw little-endian bytes or a (nested) list; ProtocolError if it is malformed."""
    if not isinstance(shape, (list, tuple)) or not all(type(s) is int and s >= 0 for s in shape):
        raise ProtocolError(f"input {name!r}: 'shape' must be a list of integers >= 0, got {shape!r}")
    if isinstance(values, (bytes, memoryview)):
        if len(values) % dt.itemsize:
            raise ProtocolError(f"input {name!r}: {len(values)} bytes are not a whole number of {dt.name} values")
        arr = np.frombuffer(values, dtype=dt.newbyteorder("<")).astype(dt)
    else:
        try:
            arr = np.asarray(values)
            if arr.dtype.kind == "O" and dt.kind == "f":
                arr = np.asarray(values, dtype=dt)  # null is NaN, which JSON cannot write
            if arr.dtype.kind not in "biuf" and arr.size:
                raise ValueError("not numbers of one type")
            if dt.kind in "iu" and arr.size:
                info = np.iinfo(dt)
                if arr.dtype.kind == "f" and not np.all(np.mod(arr, 1) == 0):
                    raise ValueError("fractional values")
                if arr.min().item() < info.min or arr.max().item() > info.max:
                    raise ValueError("values out of range")
            arr = arr.astype(dt)
        except (ValueError, TypeError, OverflowError, RecursionError) as e:
            raise ProtocolError(f"input {name!r}: 'data' is not a valid {DTYPE_TO_V2[dt]} array ({e})") from None
    if arr.size != math.prod(shape):
        raise ProtocolError(f"input {name!r}: {arr.size} values do not match shape {list(shape)}")
    return arr.reshape(shape)


# --------------------------------------------------------------------------- #
# REST (JSON)
# --------------------------------------------------------------------------- #
def split_binary_body(raw: bytes, header_length: Optional[str]) -> tuple[Any, bytes]:
    """Triton's binary tensor extension: ``Inference-Header-Content-Length`` bytes of JSON, then tensor bytes."""
    n = len(raw)
    if header_length is not None:
        text = header_length.strip()
        if not (text.isascii() and text.isdigit() and len(text) < 19 and int(text) <= n):
            raise ProtocolError("invalid Inference-Header-Content-Length")
        n = int(text)
    try:
        return json.loads(raw[:n] or b"{}"), raw[n:]
    except (ValueError, UnicodeDecodeError):
        raise ProtocolError("invalid JSON inference header") from None
    except RecursionError:
        raise ProtocolError("the JSON inference header is nested too deeply") from None


def _parameters(obj: dict) -> dict:
    params = obj.get("parameters") or {}
    if not isinstance(params, dict):
        raise ProtocolError("'parameters' must be an object")
    return params


def parse_rest_request(body: Any, binary: bytes = b"") -> tuple[dict[str, np.ndarray], Optional[dict], Optional[str]]:
    """-> (feed, requested outputs ``{name: wants_binary}`` or None, request id)."""
    if not isinstance(body, dict) or not isinstance(body.get("inputs"), list) or not body["inputs"]:
        raise ProtocolError("v2 request must contain a non-empty 'inputs' list")
    feed = {}
    offset = 0
    for t in body["inputs"]:
        if not isinstance(t, dict) or not isinstance(t.get("name"), str) or "shape" not in t:
            raise ProtocolError("each input needs 'name', 'shape', 'datatype' and 'data'")
        name = t["name"]
        if name in feed:
            raise ProtocolError(f"input {name!r} is given twice")
        dt = _dtype(t.get("datatype", "FP32"))
        size = _parameters(t).get("binary_data_size")
        if size is not None:
            if type(size) is not int or size < 0:
                raise ProtocolError(f"input {name!r}: binary_data_size must be an integer >= 0")
            values: Any = memoryview(binary)[offset:offset + size]
            if len(values) != size:
                raise ProtocolError(f"input {name!r}: binary data is shorter than binary_data_size")
            offset += size
        elif "data" in t:
            values = t["data"]
        else:
            raise ProtocolError(f"input {name!r} has neither 'data' nor binary data")
        feed[name] = _tensor(name, dt, t["shape"], values)
    default_binary = bool(_parameters(body).get("binary_data_output", False))
    outs = body.get("outputs")
    wanted = None
    if outs:
        if not isinstance(outs, list) or not all(isinstance(o, dict) and isinstance(o.get("name"), str) for o in outs):
            raise ProtocolError("'outputs' must be a list of objects with a 'name'")
        wanted = {o["name"]: bool(_parameters(o).get("binary_data", default_binary)) for o in outs}
    elif default_binary:
        wanted = {"*": True}
    return feed, wanted, body.get("id")


def _check_wanted(wanted: Any, outputs: dict) -> None:
    unknown = [n for n in wanted or () if n != "*" and n not in outputs]
    if unknown:
        raise ProtocolError(f"the model has no outputs {unknown}; it has {list(outputs)}")


def rest_response(model: str, version: str, outputs: dict[str, np.ndarray], wanted: Optional[dict],
                  request_id: Optional[str]) -> tuple[dict, bytes]:
    """-> (JSON header, binary payload). The payload is non-empty only for outputs requested as binary."""
    _check_wanted(wanted, outputs)
    out, blobs = [], []
    for name, arr in outputs.items():
        if wanted is not None and "*" not in wanted and name not in wanted:
            continue
        arr = np.asarray(arr)
        shape = list(arr.shape)  # before ascontiguousarray, which turns 0-d (scalar) outputs into shape [1]
        arr = np.ascontiguousarray(arr)
        entry = {"name": name, "datatype": DTYPE_TO_V2.get(arr.dtype, "FP32"), "shape": shape}
        if wanted is not None and wanted.get(name, wanted.get("*", False)):
            data = arr.astype(arr.dtype.newbyteorder("<"), copy=False).tobytes()
            entry["parameters"] = {"binary_data_size": len(data)}
            blobs.append(data)
        else:
            entry["data"] = arr.reshape(-1).tolist()
        out.append(entry)
    res = {"model_name": model, "model_version": version, "outputs": out}
    if request_id is not None:
        res["id"] = request_id
    return res, b"".join(blobs)


# --------------------------------------------------------------------------- #
# gRPC messages
# --------------------------------------------------------------------------- #
_CONTENTS = {
    1: ("bool_contents", "int", True), 2: ("int_contents", "int", True), 3: ("int64_contents", "int", True),
    4: ("uint_contents", "int", True), 5: ("uint64_contents", "int", True), 6: ("fp32_contents", "float", True),
    7: ("fp64_contents", "double", True), 8: ("bytes_contents", "bytes", True),
}
register_schemas({
    "kserve.Empty": {},
    "kserve.LiveResponse": {1: ("live", "int", False)},
    "kserve.ReadyResponse": {1: ("ready", "int", False)},
    "kserve.ModelRef": {1: ("name", "str", False), 2: ("version", "str", False)},
    "kserve.ServerMetadataResponse": {1: ("name", "str", False), 2: ("version", "str", False),
                                      3: ("extensions", "str", True)},
    "kserve.TensorMetadata": {1: ("name", "str", False), 2: ("datatype", "str", False), 3: ("shape", "int", True)},
    "kserve.ModelMetadataResponse": {1: ("name", "str", False), 2: ("versions", "str", True),
                                     3: ("platform", "str", False), 4: ("inputs", "msg", True, "kserve.TensorMetadata"),
                                     5: ("outputs", "msg", True, "kserve.TensorMetadata")},
    "kserve.InferTensorContents": _CONTENTS,
    "kserve.InferInputTensor": {1: ("name", "str", False), 2: ("datatype", "str", False), 3: ("shape", "int", True),
                                5: ("contents", "msg", False, "kserve.InferTensorContents")},
    "kserve.RequestedOutput": {1: ("name", "str", False)},
    "kserve.ModelInferRequest": {1: ("model_name", "str", False), 2: ("model_version", "str", False),
                                 3: ("id", "str", False), 5: ("inputs", "msg", True, "kserve.InferInputTensor"),
                                 6: ("outputs", "msg", True, "kserve.RequestedOutput"),
                                 7: ("raw_input_contents", "bytes", True)},
    "kserve.InferOutputTensor": {1: ("name", "str", False), 2: ("datatype", "str", False), 3: ("shape", "int", True)},
    "kserve.ModelInferResponse": {1: ("model_name", "str", False), 2: ("model_version", "str", False),
                                  3: ("id", "str", False), 5: ("outputs", "msg", True, "kserve.InferOutputTensor"),
                                  6: ("raw_output_contents", "bytes", True)},
})

_TYPED_FIELD = {"BOOL": "bool_contents", "INT8": "int_contents", "INT16": "int_contents", "INT32": "int_contents",
                "INT64": "int64_contents", "UINT8": "uint_contents", "UINT16": "uint_contents",
                "UINT32": "uint_contents", "UINT64": "uint64_contents", "FP32": "fp32_contents",
                "FP64": "fp64_contents"}


def decode_infer_request(msg: dict) -> tuple[dict[str, np.ndarray], Optional[list[str]]]:
    feed = {}
    raw = msg.get("raw_input_contents", [])
    if raw and len(raw) != len(msg.get("inputs", [])):
        raise ProtocolError("raw_input_contents must have one entry per input")
    for i, t in enumerate(msg.get("inputs", [])):
        dt = _dtype(t.get("datatype", ""))
        name = t.get("name", "")
        if name in feed:
            raise ProtocolError(f"input {name!r} is given twice")
        if raw:
            values: Any = raw[i]
        else:
            field = _TYPED_FIELD.get(DTYPE_TO_V2[dt])
            if field is None:
                raise ProtocolError(f"{DTYPE_TO_V2[dt]} tensors must be sent as raw_input_contents")
            values = t.get("contents", {}).get(field, [])
        feed[name] = _tensor(name, dt, [int(d) for d in t.get("shape", [])], values)
    if not feed:
        raise ProtocolError("ModelInferRequest has no inputs")
    wanted = [o.get("name", "") for o in msg.get("outputs", [])] or None
    return feed, wanted


def encode_infer_response(model: str, version: str, request_id: str, outputs: dict[str, np.ndarray],
                          wanted: Optional[list[str]]) -> dict:
    _check_wanted(wanted, outputs)
    tensors, raw = [], []
    for name, arr in outputs.items():
        if wanted is not None and name not in wanted:
            continue
        arr = np.asarray(arr)
        shape = list(arr.shape)  # kept for 0-d outputs, which ascontiguousarray makes 1-d
        arr = np.ascontiguousarray(arr)
        dt = DTYPE_TO_V2.get(arr.dtype)
        if dt is None:
            arr, dt = arr.astype(np.float32), "FP32"
        tensors.append({"name": name, "datatype": dt, "shape": shape})
        raw.append(arr.astype(arr.dtype.newbyteorder("<"), copy=False).tobytes())
    return {"model_name": model, "model_version": version, "id": request_id or None, "outputs": tensors,
            "raw_output_contents": raw}
