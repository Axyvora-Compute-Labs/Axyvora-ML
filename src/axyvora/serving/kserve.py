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


# --------------------------------------------------------------------------- #
# REST (JSON)
# --------------------------------------------------------------------------- #
def split_binary_body(raw: bytes, header_length: Optional[str]) -> tuple[Any, bytes]:
    """Triton's binary tensor extension: ``Inference-Header-Content-Length`` bytes of JSON, then tensor bytes."""
    import json

    n = len(raw) if header_length is None else int(header_length)
    if not 0 <= n <= len(raw):
        raise ProtocolError("invalid Inference-Header-Content-Length")
    try:
        return json.loads(raw[:n] or b"{}"), raw[n:]
    except (ValueError, UnicodeDecodeError):
        raise ProtocolError("invalid JSON inference header") from None


def parse_rest_request(body: Any, binary: bytes = b"") -> tuple[dict[str, np.ndarray], Optional[dict], Optional[str]]:
    """-> (feed, requested outputs ``{name: wants_binary}`` or None, request id)."""
    if not isinstance(body, dict) or not isinstance(body.get("inputs"), list) or not body["inputs"]:
        raise ProtocolError("v2 request must contain a non-empty 'inputs' list")
    feed = {}
    offset = 0
    for t in body["inputs"]:
        try:
            name, shape = t["name"], [int(s) for s in t["shape"]]
        except (KeyError, TypeError, ValueError):
            raise ProtocolError("each input needs 'name', 'shape', 'datatype' and 'data'") from None
        dt = _dtype(t.get("datatype", "FP32"))
        size = (t.get("parameters") or {}).get("binary_data_size")
        if size is not None:
            chunk = binary[offset:offset + int(size)]
            if len(chunk) != int(size):
                raise ProtocolError(f"input {name!r}: binary data is shorter than binary_data_size")
            offset += int(size)
            arr = np.frombuffer(chunk, dtype=dt.newbyteorder("<")).astype(dt)
        elif "data" in t:
            arr = np.asarray(t["data"], dtype=dt)
        else:
            raise ProtocolError(f"input {name!r} has neither 'data' nor binary data")
        if arr.size != int(np.prod(shape, dtype=np.int64)):
            raise ProtocolError(f"input {name!r}: {arr.size} values do not match shape {shape}")
        feed[name] = arr.reshape(shape)
    params = body.get("parameters") or {}
    default_binary = bool(params.get("binary_data_output", False))
    outs = body.get("outputs")
    wanted = None
    if isinstance(outs, list) and outs:
        wanted = {o["name"]: bool((o.get("parameters") or {}).get("binary_data", default_binary)) for o in outs}
    elif default_binary:
        wanted = {"*": True}
    return feed, wanted, body.get("id")


def rest_response(model: str, version: str, outputs: dict[str, np.ndarray], wanted: Optional[dict],
                  request_id: Optional[str]) -> tuple[dict, bytes]:
    """-> (JSON header, binary payload). The payload is non-empty only for outputs requested as binary."""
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
    if raw and len(raw) != len(msg["inputs"]):
        raise ProtocolError("raw_input_contents must have one entry per input")
    for i, t in enumerate(msg.get("inputs", [])):
        dt = _dtype(t.get("datatype", ""))
        shape = [int(s) for s in t.get("shape", [])]
        n = int(np.prod(shape, dtype=np.int64))
        if raw:
            arr = np.frombuffer(raw[i], dtype=dt.newbyteorder("<"))
        else:
            field = _TYPED_FIELD.get(DTYPE_TO_V2[dt])
            if field is None:
                raise ProtocolError(f"{DTYPE_TO_V2[dt]} tensors must be sent as raw_input_contents")
            arr = np.asarray(t.get("contents", {}).get(field, []), dtype=dt)
        if arr.size != n:
            raise ProtocolError(f"input {t.get('name')!r}: {arr.size} values do not match shape {shape}")
        feed[t["name"]] = arr.astype(dt).reshape(shape)
    if not feed:
        raise ProtocolError("ModelInferRequest has no inputs")
    wanted = [o["name"] for o in msg.get("outputs", [])] or None
    return feed, wanted


def encode_infer_response(model: str, version: str, request_id: str, outputs: dict[str, np.ndarray],
                          wanted: Optional[list[str]]) -> dict:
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
