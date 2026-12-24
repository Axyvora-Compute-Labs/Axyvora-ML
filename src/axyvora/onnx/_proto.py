"""Minimal protocol-buffers codec for the subset of ``onnx.proto`` used by Axyvora.

ONNX files are serialised ``ModelProto`` messages.  Rather than depend on the
``onnx`` / ``protobuf`` packages, this module implements the protobuf wire
format (varints, fixed32/64, length-delimited fields, packed repeated scalars)
and describes the ONNX messages as small schema tables.  Messages are plain
Python dicts keyed by field name; repeated fields are lists.

Only the fields Axyvora reads or writes are declared.  Unknown fields are
skipped when decoding, so files produced by newer ONNX versions still load.
"""

from __future__ import annotations

import struct
from typing import Any

import numpy as np

__all__ = ["encode", "decode", "register_schemas", "SCHEMAS", "DataType", "AttrType", "NP_TO_ONNX", "ONNX_TO_NP"]

# wire types
_VARINT, _I64, _LEN, _I32 = 0, 1, 2, 5
_WIRE = {"int": _VARINT, "float": _I32, "double": _I64, "str": _LEN, "bytes": _LEN, "msg": _LEN}


class DataType:
    """``TensorProto.DataType`` values."""

    UNDEFINED, FLOAT, UINT8, INT8, UINT16, INT16, INT32, INT64, STRING, BOOL = range(10)
    FLOAT16, DOUBLE, UINT32, UINT64, COMPLEX64, COMPLEX128, BFLOAT16 = range(10, 17)


class AttrType:
    """``AttributeProto.AttributeType`` values."""

    UNDEFINED, FLOAT, INT, STRING, TENSOR, GRAPH, FLOATS, INTS, STRINGS, TENSORS, GRAPHS = range(11)


NP_TO_ONNX = {
    np.dtype(np.float32): DataType.FLOAT, np.dtype(np.float64): DataType.DOUBLE,
    np.dtype(np.float16): DataType.FLOAT16, np.dtype(np.int8): DataType.INT8, np.dtype(np.uint8): DataType.UINT8,
    np.dtype(np.int16): DataType.INT16, np.dtype(np.uint16): DataType.UINT16, np.dtype(np.int32): DataType.INT32,
    np.dtype(np.uint32): DataType.UINT32, np.dtype(np.int64): DataType.INT64, np.dtype(np.uint64): DataType.UINT64,
    np.dtype(np.bool_): DataType.BOOL, np.dtype(np.complex64): DataType.COMPLEX64,
    np.dtype(np.complex128): DataType.COMPLEX128,
}
ONNX_TO_NP = {v: k for k, v in NP_TO_ONNX.items()}

# --------------------------------------------------------------------------- #
# schemas: field number -> (name, kind, repeated[, sub-schema name])
#   kinds: "int" (varint, signed 64-bit), "float" (fixed32), "double" (fixed64),
#          "bytes", "str", "msg"
# --------------------------------------------------------------------------- #
SCHEMAS: dict[str, dict[int, tuple]] = {
    "ModelProto": {
        1: ("ir_version", "int", False), 8: ("opset_import", "msg", True, "OperatorSetIdProto"),
        2: ("producer_name", "str", False), 3: ("producer_version", "str", False), 4: ("domain", "str", False),
        5: ("model_version", "int", False), 6: ("doc_string", "str", False), 7: ("graph", "msg", False, "GraphProto"),
        14: ("metadata_props", "msg", True, "StringStringEntryProto"),
    },
    "OperatorSetIdProto": {1: ("domain", "str", False), 2: ("version", "int", False)},
    "StringStringEntryProto": {1: ("key", "str", False), 2: ("value", "str", False)},
    "GraphProto": {
        1: ("node", "msg", True, "NodeProto"), 2: ("name", "str", False),
        5: ("initializer", "msg", True, "TensorProto"), 10: ("doc_string", "str", False),
        11: ("input", "msg", True, "ValueInfoProto"), 12: ("output", "msg", True, "ValueInfoProto"),
        13: ("value_info", "msg", True, "ValueInfoProto"),
    },
    "NodeProto": {
        1: ("input", "str", True), 2: ("output", "str", True), 3: ("name", "str", False), 4: ("op_type", "str", False),
        5: ("attribute", "msg", True, "AttributeProto"), 6: ("doc_string", "str", False), 7: ("domain", "str", False),
    },
    "AttributeProto": {
        1: ("name", "str", False), 2: ("f", "float", False), 3: ("i", "int", False), 4: ("s", "bytes", False),
        5: ("t", "msg", False, "TensorProto"), 6: ("g", "msg", False, "GraphProto"), 7: ("floats", "float", True),
        8: ("ints", "int", True), 9: ("strings", "bytes", True), 10: ("tensors", "msg", True, "TensorProto"),
        11: ("graphs", "msg", True, "GraphProto"), 13: ("doc_string", "str", False), 20: ("type", "int", False),
        21: ("ref_attr_name", "str", False),
    },
    "TensorProto": {
        1: ("dims", "int", True), 2: ("data_type", "int", False), 4: ("float_data", "float", True),
        5: ("int32_data", "int", True), 6: ("string_data", "bytes", True), 7: ("int64_data", "int", True),
        8: ("name", "str", False), 9: ("raw_data", "bytes", False), 10: ("double_data", "double", True),
        11: ("uint64_data", "int", True), 12: ("doc_string", "str", False),
        13: ("external_data", "msg", True, "StringStringEntryProto"), 14: ("data_location", "int", False),
    },
    "ValueInfoProto": {1: ("name", "str", False), 2: ("type", "msg", False, "TypeProto"),
                       3: ("doc_string", "str", False)},
    "TypeProto": {1: ("tensor_type", "msg", False, "TypeProto.Tensor"), 6: ("denotation", "str", False)},
    "TypeProto.Tensor": {1: ("elem_type", "int", False), 2: ("shape", "msg", False, "TensorShapeProto")},
    "TensorShapeProto": {1: ("dim", "msg", True, "TensorShapeProto.Dimension")},
    "TensorShapeProto.Dimension": {1: ("dim_value", "int", False), 2: ("dim_param", "str", False),
                                   3: ("denotation", "str", False)},
}

# name -> (number, kind, repeated, sub-schema) for encoding
_BY_NAME = {msg: {spec[0]: (num,) + spec[1:] for num, spec in fields.items()} for msg, fields in SCHEMAS.items()}


def register_schemas(schemas: dict[str, dict[int, tuple]]) -> None:
    """Add message schemas (same layout as :data:`SCHEMAS`) so other protocols can use the codec."""
    for msg, fields in schemas.items():
        SCHEMAS[msg] = dict(fields)
        _BY_NAME[msg] = {spec[0]: (num,) + spec[1:] for num, spec in fields.items()}


# --------------------------------------------------------------------------- #
# encoding
# --------------------------------------------------------------------------- #
def _varint(value: int) -> bytes:
    if value < 0:
        value += 1 << 64  # two's complement, always 10 bytes
    out = bytearray()
    while True:
        b = value & 0x7F
        value >>= 7
        if value:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def _key(num: int, wire: int) -> bytes:
    return _varint((num << 3) | wire)


def _encode_scalar(kind: str, v: Any) -> tuple[int, bytes]:
    if kind == "int":
        return _VARINT, _varint(int(v))
    if kind == "float":
        return _I32, struct.pack("<f", float(v))
    if kind == "double":
        return _I64, struct.pack("<d", float(v))
    if kind == "str":
        data = v.encode("utf-8")
        return _LEN, _varint(len(data)) + data
    if kind == "bytes":
        data = bytes(v)
        return _LEN, _varint(len(data)) + data
    raise ValueError(kind)


def encode(msg_type: str, msg: dict) -> bytes:
    """Serialise ``msg`` (a dict following ``SCHEMAS[msg_type]``) to protobuf bytes."""
    fields = _BY_NAME[msg_type]
    parts: list[bytes] = []
    for name, value in msg.items():
        if value is None:
            continue
        if name not in fields:
            raise KeyError(f"{msg_type} has no field {name!r}")
        num, kind, repeated, *sub = fields[name]
        values = value if repeated else [value]
        if repeated and kind in ("int", "float", "double"):
            # packed encoding for repeated scalars
            if len(values) == 0:
                continue
            if kind == "float":
                payload = np.asarray(values, dtype="<f4").tobytes()
            elif kind == "double":
                payload = np.asarray(values, dtype="<f8").tobytes()
            else:
                payload = b"".join(_varint(int(v)) for v in values)
            parts.append(_key(num, _LEN) + _varint(len(payload)) + payload)
            continue
        for v in values:
            if kind == "msg":
                data = encode(sub[0], v)
                parts.append(_key(num, _LEN) + _varint(len(data)) + data)
            else:
                wire, data = _encode_scalar(kind, v)
                parts.append(_key(num, wire) + data)
    return b"".join(parts)


# --------------------------------------------------------------------------- #
# decoding
# --------------------------------------------------------------------------- #
def _read_varint(buf: memoryview, pos: int) -> tuple[int, int]:
    result = shift = 0
    while True:
        if pos >= len(buf):
            raise ValueError("truncated protobuf varint")
        b = buf[pos]
        pos += 1
        result |= (b & 0x7F) << shift
        if not b & 0x80:
            return result, pos
        shift += 7
        if shift > 70:
            raise ValueError("malformed protobuf varint")


def _signed(v: int) -> int:
    return v - (1 << 64) if v >= 1 << 63 else v


def _unpack_varints(data: memoryview) -> list[int]:
    out, pos = [], 0
    while pos < len(data):
        v, pos = _read_varint(data, pos)
        out.append(_signed(v))
    return out


def decode(msg_type: str, data: Any) -> dict:
    """Parse protobuf bytes into a dict following ``SCHEMAS[msg_type]``.

    Repeated fields are always present (possibly empty lists); absent singular
    fields are omitted.
    """
    buf = memoryview(data)
    fields = SCHEMAS[msg_type]
    out: dict[str, Any] = {spec[0]: [] for spec in fields.values() if spec[2]}
    pos, end = 0, len(buf)
    while pos < end:
        key, pos = _read_varint(buf, pos)
        num, wire = key >> 3, key & 7
        if wire == _VARINT:
            raw, pos = _read_varint(buf, pos)
            payload: Any = raw
        elif wire == _I64:
            payload = buf[pos:pos + 8]
            pos += 8
        elif wire == _I32:
            payload = buf[pos:pos + 4]
            pos += 4
        elif wire == _LEN:
            n, pos = _read_varint(buf, pos)
            payload = buf[pos:pos + n]
            pos += n
        else:
            raise ValueError(f"unsupported protobuf wire type {wire} in {msg_type}")
        if pos > end:
            raise ValueError(f"truncated protobuf message ({msg_type})")
        spec = fields.get(num)
        if spec is None:
            continue  # unknown field: skip
        name, kind, repeated = spec[0], spec[1], spec[2]
        if wire != _WIRE[kind] and not (wire == _LEN and repeated):  # packed numbers come as one block
            raise ValueError(f"malformed protobuf: field {name!r} of {msg_type} has wire type {wire}")
        if kind == "msg":
            value: Any = decode(spec[3], payload)
        elif kind == "str":
            value = bytes(payload).decode("utf-8")
        elif kind == "bytes":
            value = bytes(payload)
        elif kind == "int":
            if wire == _LEN:  # packed
                out[name].extend(_unpack_varints(payload))
                continue
            value = _signed(payload)
        elif kind == "float":
            if wire == _LEN:
                out[name].extend(np.frombuffer(payload, dtype="<f4").tolist())
                continue
            value = struct.unpack("<f", payload)[0]
        elif kind == "double":
            if wire == _LEN:
                out[name].extend(np.frombuffer(payload, dtype="<f8").tolist())
                continue
            value = struct.unpack("<d", payload)[0]
        else:  # pragma: no cover - schema error
            raise ValueError(kind)
        if repeated:
            out[name].append(value)
        else:
            out[name] = value
    return out


# --------------------------------------------------------------------------- #
# tensors
# --------------------------------------------------------------------------- #
def tensor_proto(name: str, arr: np.ndarray) -> dict:
    """``TensorProto`` dict for a NumPy array (little-endian ``raw_data``)."""
    arr = np.asarray(arr)
    if arr.dtype not in NP_TO_ONNX:
        raise TypeError(f"dtype {arr.dtype} has no ONNX equivalent")
    data = np.ascontiguousarray(arr).astype(arr.dtype.newbyteorder("<"), copy=False).tobytes()
    return {"name": name, "dims": list(arr.shape), "data_type": NP_TO_ONNX[arr.dtype], "raw_data": data}


def _bf16_to_f32(bits: np.ndarray) -> np.ndarray:
    return (bits.astype(np.uint32) << 16).view(np.float32)


def tensor_to_numpy(t: dict, base_dir: str = "") -> np.ndarray:
    """Decode a ``TensorProto`` dict to a NumPy array (bfloat16 is widened to float32)."""
    dt = t.get("data_type", DataType.UNDEFINED)
    shape = tuple(int(d) for d in t.get("dims", []))
    if dt == DataType.STRING:
        raise TypeError("string tensors are not supported")
    bf16 = dt == DataType.BFLOAT16
    np_dt = np.dtype(np.uint16) if bf16 else ONNX_TO_NP.get(dt)
    if np_dt is None:
        raise TypeError(f"unsupported ONNX tensor data type {dt}")
    if t.get("data_location", 0) == 1:
        raw = _read_external(t, base_dir)
        arr = np.frombuffer(raw, dtype=np_dt.newbyteorder("<")).astype(np_dt)
    elif "raw_data" in t:
        arr = np.frombuffer(t["raw_data"], dtype=np_dt.newbyteorder("<")).astype(np_dt)
    elif dt in (DataType.FLOAT, DataType.COMPLEX64):
        arr = np.asarray(t.get("float_data", []), dtype=np.float32)
        if dt == DataType.COMPLEX64:
            arr = arr.view(np.complex64)
    elif dt in (DataType.DOUBLE, DataType.COMPLEX128):
        arr = np.asarray(t.get("double_data", []), dtype=np.float64)
        if dt == DataType.COMPLEX128:
            arr = arr.view(np.complex128)
    elif dt == DataType.INT64:
        arr = np.asarray(t.get("int64_data", []), dtype=np.int64)
    elif dt in (DataType.UINT32, DataType.UINT64):
        arr = np.asarray([v & ((1 << 64) - 1) for v in t.get("uint64_data", [])], dtype=np.uint64).astype(np_dt)
    elif dt in (DataType.FLOAT16,) or bf16:
        arr = np.asarray(t.get("int32_data", []), dtype=np.int64).astype(np.uint16)
        if not bf16:
            arr = arr.view(np.float16)
    else:  # int32, int16, int8, uint16, uint8, bool are stored in int32_data
        arr = np.asarray(t.get("int32_data", []), dtype=np.int64).astype(np_dt)
    if bf16:
        arr = _bf16_to_f32(arr.view(np.uint16))
    expected = int(np.prod(shape)) if shape else 1
    if arr.size != expected:
        raise ValueError(f"tensor {t.get('name', '')!r}: expected {expected} values for shape {shape}, "
                         f"found {arr.size}")
    return arr.reshape(shape)


def _read_external(t: dict, base_dir: str) -> bytes:
    import os

    info = {e["key"]: e["value"] for e in t.get("external_data", [])}
    location = info.get("location")
    if not location:
        raise ValueError(f"tensor {t.get('name', '')!r} has external data without a location")
    root = os.path.realpath(base_dir or ".")
    path = os.path.realpath(os.path.join(root, location))
    if os.path.commonpath([root, path]) != root:
        raise ValueError(f"external data path {location!r} escapes the model directory")
    with open(path, "rb") as f:
        size = os.fstat(f.fileno()).st_size
        offset = int(info.get("offset", 0))
        length = int(info["length"]) if "length" in info else size - offset
        if offset < 0 or length < 0 or offset + length > size:
            raise ValueError(f"tensor {t.get('name', '')!r}: bytes {offset} to {offset + length} are outside of "
                             f"{location!r} ({size} bytes)")
        f.seek(offset)
        return f.read(length)
