"""Firmware: compile models to dependency-free C99 for microcontrollers and other embedded targets.

:func:`build` turns a model (an MLP over a flat feature vector: ``Linear`` layers and
activations) into a small C library: no heap, no runtime, no dependencies beyond ``<math.h>``,
weights in ``const`` arrays that the linker places in flash, and a static arena of two
activation buffers in RAM. With ``quantize="int8"`` the weights are stored as int8 with one
float scale per output row (a quarter of the flash), and activations stay float.

Every build also writes a host test program with reference inputs and outputs computed in
NumPy from the same weights, so :func:`verify` can compile and run it with the machine's C
compiler and report the measured error and latency. :func:`bundle` packs a build into a
``.axfw`` file with SHA-256 hashes (and an HMAC signature when given a key) for over-the-air
updates; :func:`verify_bundle` checks one before it is flashed.

    >>> import axyvora as ax
    >>> fw = ax.firmware.build(model, "out/fw", example_inputs=x[:1], target="cortex-m4f",
    ...                        quantize="int8", name="gesture")        # doctest: +SKIP
    >>> fw.fits, fw.flash_bytes, fw.ram_bytes                         # doctest: +SKIP
    >>> ax.firmware.verify(fw)["max_abs_error"]                       # doctest: +SKIP

The flash and RAM budgets of :data:`TARGETS` are representative figures for each class of
device; pass ``Target(...)`` for your exact part. ``flash_bytes`` counts weight storage only:
the code itself adds a few kilobytes that depend on the compiler and its flags.
"""

from __future__ import annotations

import hashlib
import hmac
import io
import json
import os
import re
import shutil
import subprocess
import zipfile
import zlib
from dataclasses import dataclass, field
from typing import Any, Optional, Union

import numpy as np

from . import _chain
from ._version import __version__
from .serialization import _atomic_write, zip_entry

__all__ = ["Target", "TARGETS", "FirmwareBuild", "FirmwareError", "targets", "build", "simulate", "verify", "bundle",
           "verify_bundle", "find_compiler"]

BUNDLE_FORMAT = "axyvora.axfw/1"


class FirmwareError(RuntimeError):
    """A model cannot be compiled, does not fit its target, or a build or bundle failed a check."""


@dataclass(frozen=True)
class Target:
    """A class of device: the memory a model may use and whether it has a hardware FPU."""

    name: str
    description: str
    flash_bytes: Optional[int]  # None: no limit (host builds)
    ram_bytes: Optional[int]
    fpu: bool = True


_KB = 1024
#: representative budgets for the memory left to a model on each class of device
TARGETS = {t.name: t for t in (
    Target("cortex-m0plus", "Arm Cortex-M0+ class MCU, no FPU (float is emulated: prefer small models)",
           128 * _KB, 16 * _KB, fpu=False),
    Target("cortex-m4f", "Arm Cortex-M4F class MCU with single-precision FPU", 512 * _KB, 96 * _KB),
    Target("cortex-m7", "Arm Cortex-M7 class MCU with FPU", 1024 * _KB, 256 * _KB),
    Target("esp32-s3", "Xtensa LX7 dual-core MCU with FPU and external flash", 4096 * _KB, 256 * _KB),
    Target("riscv32-imc", "32-bit RISC-V MCU without FPU", 256 * _KB, 32 * _KB, fpu=False),
    Target("host", "the machine you build on (no budget; for tests and simulation)", None, None),
)}


def targets() -> list:
    """Every :class:`Target` in :data:`TARGETS`, smallest flash budget first (host last)."""
    return sorted(TARGETS.values(), key=lambda t: (t.flash_bytes is None, t.flash_bytes or 0))


@dataclass
class FirmwareBuild:
    """What :func:`build` wrote and the memory it needs."""

    directory: str
    name: str
    target: Target
    quantize: Optional[str]
    files: list
    flash_bytes: int  #: weight storage (const data)
    ram_bytes: int  #: static activation arena
    input_size: int
    output_size: int
    layers: list  #: one line per layer, e.g. "dense 16x8 int8", "relu"
    quantization_error: Optional[float] = None  #: max |float model - int8 model| on the test inputs
    manifest: dict = field(default_factory=dict)

    @property
    def fits(self) -> bool:
        t = self.target
        return ((t.flash_bytes is None or self.flash_bytes <= t.flash_bytes)
                and (t.ram_bytes is None or self.ram_bytes <= t.ram_bytes))

    def summary(self) -> str:
        def budget(used, limit):
            return f"{used:,} B" + ("" if limit is None else f" of {limit:,} B ({100 * used / limit:.1f}%)")

        rows = [f"firmware {self.name!r} for {self.target.name} ({self.quantize or 'float32'})",
                f"  input {self.input_size} -> output {self.output_size}: {', '.join(self.layers)}",
                f"  flash (weights): {budget(self.flash_bytes, self.target.flash_bytes)}",
                f"  ram (arena):     {budget(self.ram_bytes, self.target.ram_bytes)}",
                f"  fits: {'yes' if self.fits else 'NO'}"]
        if self.quantization_error is not None:
            rows.append(f"  int8 vs float32 max abs difference: {self.quantization_error:.3g}")
        return "\n".join(rows)


# -- C generation -------------------------------------------------------------------------------- #

def _c_float(v: float) -> str:
    if not np.isfinite(v):
        raise FirmwareError("the model has non-finite weights")
    s = f"{float(v):.9g}"
    if not any(c in s for c in ".en"):
        s += ".0"
    return s + "f"


def _c_array(ctype: str, name: str, values: np.ndarray, fmt) -> str:
    flat = values.reshape(-1)
    items = [fmt(v) for v in flat]
    lines = [", ".join(items[i:i + 8]) for i in range(0, len(items), 8)]
    body = ",\n    ".join(lines)
    return f"static const {ctype} {name}[{flat.size}] = {{\n    {body}\n}};\n"


_ACT_C = {
    "relu": "x[i] = x[i] > 0.0f ? x[i] : 0.0f;",
    "leaky_relu": "x[i] = x[i] >= 0.0f ? x[i] : {alpha} * x[i];",
    "tanh": "x[i] = tanhf(x[i]);",
    "sigmoid": "x[i] = 1.0f / (1.0f + expf(-x[i]));",
    "silu": "x[i] = x[i] / (1.0f + expf(-x[i]));",
    "gelu": "x[i] = 0.5f * x[i] * (1.0f + erff(x[i] * 0.70710678118654752f));",
    "gelu_tanh": "x[i] = 0.5f * x[i] * (1.0f + tanhf(0.79788456080286536f * (x[i] + 0.044715f * x[i] * x[i] * x[i])));",
}


def _header(name: str, chain: _chain.Chain, target: Target, quantize: Optional[str], flash: int, ram: int) -> str:
    up = name.upper()
    return f"""/* {name}.h: generated by axyvora-ml {__version__} (axyvora.firmware). Do not edit.
 *
 * Target: {target.name} ({target.description})
 * Weights: {quantize or 'float32'}, {flash} bytes of const data. Arena: {ram} bytes of static RAM.
 * Not re-entrant: the arena is shared, so call {name}_predict from one thread or task at a time.
 */
#ifndef {up}_H
#define {up}_H

#ifdef __cplusplus
extern "C" {{
#endif

#define {up}_INPUT_SIZE {chain.input_size}
#define {up}_OUTPUT_SIZE {chain.output_size}
#define {up}_WEIGHT_BYTES {flash}
#define {up}_ARENA_BYTES {ram}

/* Run the model on one sample: input[{up}_INPUT_SIZE] -> output[{up}_OUTPUT_SIZE]. Returns 0. */
int {name}_predict(const float *input, float *output);

#ifdef __cplusplus
}}
#endif

#endif /* {up}_H */
"""


def _source(name: str, chain: _chain.Chain, quantize: Optional[str]) -> str:
    out = [f"/* {name}.c: generated by axyvora-ml {__version__} (axyvora.firmware). Do not edit. */",
           f'#include "{name}.h"', "#include <math.h>", "#include <stdint.h>", "#include <string.h>", ""]
    width = chain.max_width
    out.append(f"static float {name}_a[{width}];")
    out.append(f"static float {name}_b[{width}];")
    out.append("")
    if any(lay.kind == "dense" for lay in chain.layers):
        if quantize == "int8":
            out.append("""static void dense_q8(const int8_t *q, const float *scale, const float *bias, const float *x,
                     float *y, int n_out, int n_in) {
    for (int o = 0; o < n_out; ++o) {
        const int8_t *row = q + (long)o * n_in;
        float acc = 0.0f;
        for (int i = 0; i < n_in; ++i) acc += (float)row[i] * x[i];
        y[o] = acc * scale[o] + (bias ? bias[o] : 0.0f);
    }
}
""")
        else:
            out.append("""static void dense_f32(const float *w, const float *bias, const float *x, float *y, int n_out,
                      int n_in) {
    for (int o = 0; o < n_out; ++o) {
        const float *row = w + (long)o * n_in;
        float acc = bias ? bias[o] : 0.0f;
        for (int i = 0; i < n_in; ++i) acc += row[i] * x[i];
        y[o] = acc;
    }
}
""")
    if any(lay.kind == "softmax" for lay in chain.layers):
        out.append("""static void softmax(float *x, int n) {
    float m = x[0], s = 0.0f;
    for (int i = 1; i < n; ++i) m = x[i] > m ? x[i] : m;
    for (int i = 0; i < n; ++i) { x[i] = expf(x[i] - m); s += x[i]; }
    for (int i = 0; i < n; ++i) x[i] /= s;
}
""")
    calls = []
    k = 0
    width = chain.input_size
    for lay in chain.layers:
        if lay.kind == "dense":
            n_out, n_in = lay.weight.shape
            bias = "NULL"
            if lay.bias is not None:
                out.append(_c_array("float", f"L{k}_bias", lay.bias, _c_float))
                bias = f"L{k}_bias"
            if quantize == "int8":
                q, s = _chain.quantize_rows(lay.weight)
                out.append(_c_array("int8_t", f"L{k}_q", q, lambda v: str(int(v))))
                out.append(_c_array("float", f"L{k}_scale", s, _c_float))
                calls.append(f"    dense_q8(L{k}_q, L{k}_scale, {bias}, cur, nxt, {n_out}, {n_in});")
            else:
                out.append(_c_array("float", f"L{k}_w", lay.weight, _c_float))
                calls.append(f"    dense_f32(L{k}_w, {bias}, cur, nxt, {n_out}, {n_in});")
            calls.append("    tmp = cur; cur = nxt; nxt = tmp;")
            width = n_out
            k += 1
        elif lay.kind == "softmax":
            calls.append(f"    softmax(cur, {width});")
        else:
            stmt = _ACT_C[lay.kind].replace("{alpha}", _c_float(lay.alpha))
            calls.append(f"    for (int i = 0; i < {width}; ++i) {{ float *x = cur; {stmt} }}")
    out.append(f"int {name}_predict(const float *input, float *output) {{")
    out.append(f"    float *cur = {name}_a, *nxt = {name}_b, *tmp;")
    out.append(f"    memcpy(cur, input, sizeof(float) * {chain.input_size});")
    out.extend(calls)
    out.append("    (void)tmp;")
    out.append(f"    memcpy(output, cur, sizeof(float) * {chain.output_size});")
    out.append("    return 0;")
    out.append("}")
    return "\n".join(out) + "\n"


def _test_source(name: str, inputs: np.ndarray, expected: np.ndarray, tol: float, iterations: int) -> str:
    up = name.upper()
    return f"""/* {name}_test.c: host test generated by axyvora-ml {__version__}. Compares {name}_predict with the
 * reference outputs NumPy computed from the same weights and prints one JSON line. */
#include "{name}.h"
#include <math.h>
#include <stdio.h>
#include <time.h>

#define N_CASES {inputs.shape[0]}
{_c_array("float", "inputs", inputs.astype(np.float32), _c_float)}
{_c_array("float", "expected", expected.astype(np.float32), _c_float)}
int main(void) {{
    float out[{up}_OUTPUT_SIZE];
    double max_err = 0.0;
    for (int c = 0; c < N_CASES; ++c) {{
        {name}_predict(inputs + c * {up}_INPUT_SIZE, out);
        for (int j = 0; j < {up}_OUTPUT_SIZE; ++j) {{
            double e = fabs((double)out[j] - (double)expected[c * {up}_OUTPUT_SIZE + j]);
            if (e > max_err) max_err = e;
        }}
    }}
    volatile float sink = 0.0f;
    clock_t t0 = clock();
    for (int it = 0; it < {iterations}; ++it) {{
        {name}_predict(inputs + (it % N_CASES) * {up}_INPUT_SIZE, out);
        sink += out[0];
    }}
    double us = 1e6 * (double)(clock() - t0) / CLOCKS_PER_SEC / {iterations};
    int ok = max_err <= {tol!r};
    printf("{{\\"ok\\": %s, \\"max_abs_error\\": %.9g, \\"cases\\": %d, \\"us_per_inference\\": %.4f}}\\n",
           ok ? "true" : "false", max_err, N_CASES, us);
    (void)sink;
    return ok ? 0 : 1;
}}
"""


def _makefile(name: str) -> str:
    return f"""# Host build of the generated test (cross-compile {name}.c with your MCU toolchain instead).
CC ?= cc
CFLAGS ?= -std=c99 -O2 -Wall -Wextra

{name}_test: {name}.c {name}_test.c {name}.h
\t$(CC) $(CFLAGS) -o $@ {name}.c {name}_test.c -lm

test: {name}_test
\t./{name}_test

clean:
\trm -f {name}_test

.PHONY: test clean
"""


def _readme(b: "FirmwareBuild") -> str:
    up = b.name.upper()
    return f"""# {b.name} firmware

Generated by `axyvora.firmware` (axyvora-ml {__version__}) for **{b.target.name}**: {b.target.description}.

```
{b.summary()}
```

## Use it

Add `{b.name}.c` and `{b.name}.h` to your firmware project (they need only `<math.h>`, `<stdint.h>`
and `<string.h>`; link with `-lm` where libm is separate):

```c
#include "{b.name}.h"

float features[{up}_INPUT_SIZE];   /* fill from your sensors */
float scores[{up}_OUTPUT_SIZE];
{b.name}_predict(features, scores);
```

`{b.name}_predict` uses a static arena of {b.ram_bytes} bytes and no heap. It is not re-entrant.

## Test it on the host

`make test` compiles `{b.name}_test.c`, which runs the model on {b.manifest.get("test_cases", 0)} reference inputs
and compares the outputs with what NumPy computed from the same weights. `manifest.json`
records the model, the target budget and a SHA-256 hash of every file.
"""


# -- build ------------------------------------------------------------------------------------------ #

_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_C_KEYWORDS = frozenset("auto break case char const continue default do double else enum extern float for goto if "
                        "inline int long register restrict return short signed sizeof static struct switch typedef "
                        "union unsigned void volatile while main".split())


def _resolve_target(target: Union[str, Target]) -> Target:
    if isinstance(target, Target):
        return target
    if target not in TARGETS:
        raise FirmwareError(f"unknown target {target!r}; choose from {', '.join(TARGETS)} or pass a Target")
    return TARGETS[target]


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 16), b""):
            h.update(block)
    return h.hexdigest()


def build(model: Any, directory: str, *, example_inputs: Any = None, target: Union[str, Target] = "cortex-m4f",
          quantize: Optional[str] = None, name: str = "model", test_inputs: Any = None, num_tests: int = 8,
          seed: int = 0, strict: bool = True) -> FirmwareBuild:
    """Compile ``model`` into C99 files in ``directory`` and return what was built.

    ``model`` is an ``.axm`` path or bytes, an ``ExportedProgram``, or a model plus
    ``example_inputs``. ``quantize`` is ``None`` (float32 weights) or ``"int8"``. The host test
    uses ``test_inputs`` (default: ``num_tests`` standard-normal samples). With ``strict`` a
    build that does not fit ``target`` raises :class:`FirmwareError` (the files are still written).
    """
    if not _IDENT.match(name) or name.startswith("_") or name in _C_KEYWORDS:
        raise FirmwareError(f"name {name!r} must be a C identifier that is not a keyword and does not start with _")
    if quantize not in (None, "int8"):
        raise FirmwareError(f"quantize must be None or 'int8', not {quantize!r}")
    tgt = _resolve_target(target)
    try:
        chain = _chain.lower(model, example_inputs)
    except _chain.ChainError as e:
        raise FirmwareError(str(e)) from None
    deployed = _chain.dequantized(chain) if quantize == "int8" else chain

    if test_inputs is None:
        test_inputs = np.random.default_rng(seed).standard_normal((num_tests, chain.input_size))
    x = np.asarray(test_inputs, dtype=np.float32).reshape(-1, chain.input_size)
    expected = _chain.run(deployed, x)
    q_err = float(np.abs(expected - _chain.run(chain, x)).max()) if quantize == "int8" else None

    flash = 0
    lines = []
    for lay in chain.layers:
        if lay.kind == "dense":
            n_out, n_in = lay.weight.shape
            flash += n_out * n_in * (1 if quantize == "int8" else 4) + (4 * n_out if quantize == "int8" else 0)
            flash += 0 if lay.bias is None else 4 * lay.bias.size
            lines.append(f"dense {n_in}x{n_out}" + (" int8" if quantize == "int8" else ""))
        else:
            lines.append(lay.kind)
    ram = 2 * 4 * chain.max_width

    os.makedirs(directory, exist_ok=True)
    scale = float(np.abs(expected).max()) if expected.size else 1.0
    tol = (2e-2 if not tgt.fpu else 1e-3) * max(1.0, scale) + 1e-5 * chain.max_width
    files = {
        f"{name}.h": _header(name, chain, tgt, quantize, flash, ram),
        f"{name}.c": _source(name, chain, quantize),
        f"{name}_test.c": _test_source(name, x, expected, tol, iterations=2000),
        "Makefile": _makefile(name),
    }
    for fname, text in files.items():
        with open(os.path.join(directory, fname), "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
    result = FirmwareBuild(directory=os.path.abspath(directory), name=name, target=tgt, quantize=quantize,
                           files=list(files), flash_bytes=flash, ram_bytes=ram, input_size=chain.input_size,
                           output_size=chain.output_size, layers=lines, quantization_error=q_err)
    result.manifest = {
        "format": "axyvora.firmware/1", "producer": f"axyvora-ml {__version__}", "name": name,
        "target": tgt.name, "quantize": quantize or "float32", "input_size": chain.input_size,
        "input_shape": list(chain.input_shape), "output_size": chain.output_size, "layers": lines,
        "flash_bytes": flash, "ram_bytes": ram, "fits": result.fits, "test_cases": int(x.shape[0]),
        "tolerance": tol, "quantization_error": q_err,
    }
    with open(os.path.join(directory, "README.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write(_readme(result))
    result.files.append("README.md")
    result.manifest["files"] = {f: _sha256(os.path.join(directory, f)) for f in result.files}
    with open(os.path.join(directory, "manifest.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(result.manifest, f, indent=2)
    result.files.append("manifest.json")
    if strict and not result.fits:
        raise FirmwareError(f"the model does not fit {tgt.name}:\n{result.summary()}\n(pass quantize='int8', a "
                            "smaller model, a larger target, or strict=False)")
    return result


def simulate(model: Any, inputs: Any, quantize: Optional[str] = None, example_inputs: Any = None) -> np.ndarray:
    """The outputs the firmware computes for ``inputs`` (``(batch, ...)``), in NumPy.

    With ``quantize="int8"`` the weights go through the same int8 round trip as the C code, so
    this measures what quantization costs (e.g. accuracy) before anything is flashed.
    """
    try:
        chain = _chain.lower(model, example_inputs)
    except _chain.ChainError as e:
        raise FirmwareError(str(e)) from None
    if quantize not in (None, "int8"):
        raise FirmwareError(f"quantize must be None or 'int8', not {quantize!r}")
    return _chain.run(_chain.dequantized(chain) if quantize else chain, inputs).astype(np.float32)


# -- verify on the host ------------------------------------------------------------------------------ #

def find_compiler() -> Optional[str]:
    """The C compiler :func:`verify` uses: ``$CC``, else the first of cc, gcc, clang on PATH."""
    env = os.environ.get("CC")
    if env and shutil.which(env.split()[0]):
        return env
    for cc in ("cc", "gcc", "clang"):
        if shutil.which(cc):
            return cc
    return None


def _load_manifest(directory: str) -> dict:
    path = os.path.join(directory, "manifest.json")
    if not os.path.exists(path):
        raise FirmwareError(f"{directory} has no manifest.json: is it a firmware build directory?")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def verify(build_or_dir: Union[FirmwareBuild, str], cc: Optional[str] = None, timeout: float = 120.0) -> dict:
    """Compile the build's host test with a C compiler, run it and return its report.

    The report has ``ok``, ``max_abs_error`` (C output vs the NumPy reference), ``cases``,
    ``us_per_inference`` (measured on this machine, not on the target) and ``compiler``.
    Raises :class:`FirmwareError` if there is no compiler, the code does not compile cleanly
    (``-Wall -Wextra -Werror``), or the outputs disagree.
    """
    directory = build_or_dir.directory if isinstance(build_or_dir, FirmwareBuild) else build_or_dir
    name = _load_manifest(directory)["name"]
    cc = cc or find_compiler()
    if cc is None:
        raise FirmwareError("no C compiler found: install one (cc, gcc or clang) or set $CC")
    exe = os.path.join(directory, f"{name}_test" + (".exe" if os.name == "nt" else ""))
    cmd = cc.split() + ["-std=c99", "-O2", "-Wall", "-Wextra", "-Werror", "-o", exe,
                        os.path.join(directory, f"{name}.c"), os.path.join(directory, f"{name}_test.c"), "-lm"]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0:
        raise FirmwareError(f"compiling the firmware failed:\n{' '.join(cmd)}\n{proc.stdout}{proc.stderr}")
    run = subprocess.run([exe], capture_output=True, text=True, timeout=timeout)
    try:
        report = json.loads(run.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        raise FirmwareError(f"the test program printed no report:\n{run.stdout}{run.stderr}") from None
    report["compiler"] = cc
    if run.returncode != 0 or not report.get("ok"):
        raise FirmwareError(f"firmware outputs disagree with the reference: {report}")
    return report


# -- bundles ----------------------------------------------------------------------------------------- #

def _signature(manifest: dict, key: bytes) -> str:
    payload = json.dumps({k: v for k, v in manifest.items() if k != "signature"}, sort_keys=True).encode()
    return hmac.new(key, payload, hashlib.sha256).hexdigest()


def bundle(build_or_dir: Union[FirmwareBuild, str], path: str, key: Optional[bytes] = None,
           version: str = "1.0.0") -> str:
    """Pack a build into a ``.axfw`` zip (for OTA updates); returns ``path``.

    The bundle manifest lists every file with its SHA-256 hash; with ``key`` it is signed with
    HMAC-SHA256 so devices or update servers holding the key can reject tampered bundles.
    """
    directory = build_or_dir.directory if isinstance(build_or_dir, FirmwareBuild) else build_or_dir
    fw = _load_manifest(directory)
    contents = {}
    for f in [f for f in fw["files"] if not f.endswith("_test.c")] + ["manifest.json"]:
        with open(os.path.join(directory, f), "rb") as src:
            contents[f] = src.read()
    manifest = {"format": BUNDLE_FORMAT, "name": fw["name"], "version": version, "target": fw["target"],
                "firmware": fw, "files": {f: hashlib.sha256(data).hexdigest() for f, data in contents.items()}}
    if key is not None:
        manifest["signature"] = _signature(manifest, key)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for f, data in contents.items():
            entry = zip_entry(f, 0o644)
            if isinstance(entry, str):  # no SOURCE_DATE_EPOCH: the file's own time and permissions
                entry = zipfile.ZipInfo.from_file(os.path.join(directory, f), f)
                entry.compress_type = zipfile.ZIP_DEFLATED
            zf.writestr(entry, data)
        zf.writestr(zip_entry("bundle.json", 0o644), json.dumps(manifest, indent=2, sort_keys=True))
    _atomic_write(path, buf.getvalue())  # an update server never sees half a bundle under this name
    return path


def _bundle_manifest(zf: zipfile.ZipFile, path: str) -> dict:
    from .deploy import _read_entry

    names = zf.namelist()
    if "bundle.json" not in names:
        raise FirmwareError(f"{path} is not a firmware bundle (no bundle.json)")
    manifest = json.loads(_read_entry(zf, "bundle.json"))
    if not isinstance(manifest, dict) or manifest.get("format") != BUNDLE_FORMAT:
        raise FirmwareError(f"{path}: unsupported bundle format "
                            f"{manifest.get('format') if isinstance(manifest, dict) else manifest!r}")
    files = manifest.get("files")
    if not isinstance(files, dict) or not all(isinstance(d, str) for d in files.values()):
        raise FirmwareError(f"{path}: the manifest has no table of file hashes")
    # A zip can hold several entries of one name: Python reads the last, other tools the first, so the hash could
    # vouch for other bytes than those that get flashed. Names with folders could be unpacked outside the target.
    twice = sorted({n for n in names if names.count(n) > 1})
    if twice:
        raise FirmwareError(f"{path}: {twice} occur more than once")
    odd = sorted(n for n in names if n in ("", ".", "..") or any(c in n for c in "/\\:\0"))
    if odd:
        raise FirmwareError(f"{path}: {odd} are not plain file names")
    if set(names) - {"bundle.json"} != set(files):
        raise FirmwareError(f"bundle files {sorted(set(names) - {'bundle.json'})} do not match its manifest "
                            f"{sorted(files)}")
    return manifest


def verify_bundle(path: str, key: Optional[bytes] = None) -> dict:
    """Check a ``.axfw`` bundle's file hashes (and its signature when ``key`` is given); returns its manifest.

    A damaged, modified or malformed bundle raises :class:`FirmwareError`.
    """
    from .deploy import _read_entry

    try:
        with zipfile.ZipFile(path) as zf:
            manifest = _bundle_manifest(zf, path)
            if key is not None:
                sig = str(manifest.get("signature")).encode()
                if not hmac.compare_digest(sig, _signature(manifest, key).encode()):
                    raise FirmwareError("bad or missing signature")
            for f, digest in manifest["files"].items():
                if hashlib.sha256(_read_entry(zf, f)).hexdigest() != digest:
                    raise FirmwareError(f"{f}: SHA-256 mismatch (the bundle was modified)")
    except FirmwareError:
        raise
    except (zipfile.BadZipFile, zlib.error, ValueError, RuntimeError, EOFError) as e:
        raise FirmwareError(f"{path} is not a readable firmware bundle: {e}") from None
    return manifest
