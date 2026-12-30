# ONNX interoperability

Axyvora ML reads and writes [ONNX](https://onnx.ai), so a model trained here can run in ONNX Runtime,
TensorRT, OpenVINO, CoreML converters, browsers (onnxruntime-web) and on edge devices — and ONNX models produced
by other frameworks can be run, served and fine-tuned with Axyvora.

Both directions work with **NumPy only**: Axyvora contains its own protobuf encoder/decoder, so neither the
`onnx` nor the `onnxruntime` package is required. From 0.3.0, `pip install axyvora-ml` installs both
anyway, to run the exported files with ONNX Runtime and validate them with the official checker. To add
them to an install made with `--no-deps`, or to 0.2.0:

```bash
pip install "axyvora-ml[onnx]"     # onnx + onnxruntime, added to an installed Axyvora ML
```

On Python 3.15 only `onnx` is installed: `onnxruntime` has no release for 3.15 yet, so the checks
that run exported files in ONNX Runtime are skipped there. Exporting and importing work.

```mermaid
flowchart LR
    subgraph exp["Export"]
        m["nn.Module"] --> prog["ExportedProgram<br/>(the graph inside .axm)"]
        prog --> lower["per-op translators,<br/>Cast insertion,<br/>symbolic Shape arithmetic"]
        lower --> file[("model.onnx<br/>opset 17")]
    end
    subgraph imp["Import"]
        file2[("any model.onnx")] --> om["OnnxModel<br/>trainable nn.Module"]
        om --> retrace["ax.export re-traces it,<br/>recovering dynamic dims"]
        retrace --> sess["InferenceSession"]
    end
    file -. "round trip" .-> file2
```

## Exporting

```python
import axyvora as ax
import axyvora.nn as nn

model = nn.Sequential(nn.Conv2d(1, 8, 3, padding=1), nn.ReLU(), nn.Flatten(), nn.Linear(8 * 28 * 28, 10))
x = ax.randn(1, 1, 28, 28)

ax.onnx.export(model, x, "model.onnx", dynamic_batch=True, metadata={"labels": list(range(10))})
```

`ax.onnx.export` takes the same arguments as [`ax.export`](deployment.md#export): `input_names`,
`output_names`, `dynamic_batch`, `dynamic_axes={input: {axis: "name"}}` and `metadata`. It returns the
serialised model as `bytes` and, if `path` is given, also writes the file atomically.

You can also convert an existing `.axm` file or `ExportedProgram`:

```python
ax.onnx.export("model.axm", path="model.onnx")
ax.onnx.export(ax.export(model, x, dynamic_batch=True), path="model.onnx")
```

```bash
axyvora convert model.axm model.onnx
```

Run it with ONNX Runtime:

```python
import onnxruntime as ort
sess = ort.InferenceSession("model.onnx", providers=["CPUExecutionProvider"])
logits = sess.run(None, {"input": batch})[0]
```

ONNX Runtime's official builds send usage events to Microsoft; set `ORT_DISABLE_TELEMETRY=1` in the environment
before importing it to switch that off ([Network connections](enterprise.md#network-connections)).

### What the exporter produces

* **Opset 17, IR version 8** (ONNX Runtime ≥ 1.13). Other opsets are rejected with a clear error.
* The graph is the optimised graph that `.axm` export produces (identities removed, constants folded, dead
  code eliminated), lowered op by op. Parameter names are kept as initializer names (`0.weight`, ...).
* **Dynamic dimensions** become ONNX `dim_param`s. Sizes that depend on them (e.g. `Reshape(batch*seq, d)` in
  attention) are recomputed at run time with `Shape` → `Mul`/`Add` → `Concat` sub-graphs, so a model exported
  with `dynamic_axes={0: {0: "batch", 1: "seq"}}` accepts any batch and sequence length.
* **Dtypes follow NumPy exactly.** ONNX operators never promote types, so the exporter inserts `Cast` nodes
  where NumPy would promote (e.g. `int32 + float32`, integer `/`, `sum` of `int32`).
* **Quantized models** (`quantize_dynamic`) keep their int8 weights; de-quantisation is expressed with the
  standard `DequantizeLinear` operator (per-channel scale), so files stay ~4× smaller.
* `nn.Linear` on 2-D inputs becomes `Gemm`; on N-D inputs `MatMul` with a pre-transposed weight.
* Graph outputs carry the declared names (`output`, or your `output_names`); model `metadata` is stored in
  `metadata_props` (non-string values as JSON).
* **Intermediate shapes** are written as `value_info` for every tensor that corresponds to an Axyvora value,
  with dynamic axes named (`batch`, `batch*seq`). Netron and `axyvora view` show them on the edges. Shapes
  that depend on input values (e.g. boolean-mask indexing) are left unknown. Pass `value_info=False` to omit
  them.
* **Node names carry module paths** (`/encoder/layers/0/self_attn/MatMul_12`), taken from the module that ran
  each op, so viewers can group the graph by module.

### Custom operators

User-defined `Function` subclasses can be exported by registering a lowering:

```python
import numpy as np
from axyvora.autograd import Function

class Swish(Function):
    @staticmethod
    def forward(ctx, x):
        return x / (1 + np.exp(-x))

@ax.onnx.register_op(Swish.op_name)
def _swish(b, n):                       # b: graph builder, n: node view
    x = n.inputs[0]
    return b.node("Mul", [x, b.node("Sigmoid", [x])])
```

`n` exposes `inputs` (ONNX value names), `attrs`, `in_dtypes`, `in_ranks`, `in_shapes`, `out_dtype`,
`out_rank` and `const_values`; `b` offers `node`, `const`, `scalar`, `cast`, `ints` (int64 vectors that may
contain symbolic sizes) and `shape_slice`.

## Importing

```python
net = ax.onnx.load("model.onnx")        # an nn.Module
with ax.no_grad():
    y = net(batch)                      # positional or keyword inputs (by ONNX input name)
```

The imported `OnnxModel` evaluates the ONNX graph with Axyvora primitives:

* floating-point initializers are **trainable `Parameter`s** — imported models can be differentiated and
  fine-tuned with any Axyvora optimizer (see `examples/17_onnx_interop.py`);
* int8 / uint8 initializers (quantized weights) are buffers and stay int8;
* other integer initializers and all shape computations (`Shape`, `Gather`, `Concat`, ... on shapes) are
  evaluated eagerly with NumPy.

For production inference, load the file as an `InferenceSession` — the runtime behind the HTTP server and CLI:

```python
sess = ax.load_model("model.onnx")                         # or ax.onnx.load_session(...)
sess = ax.load_model("model.onnx", dim_sizes={"seq": 16})  # tracing size for a dynamic dim
probs = sess.run(batch)
```

The model is traced once into an Axyvora graph. Named (`dim_param`) and unknown input dimensions stay dynamic:
the importer re-traces with several sizes and recovers every size-dependent attribute as a polynomial of the
dynamic dimensions, exactly as `ax.export` does for native models. `dim_sizes` only matters for models that need
particular sizes to trace (default: 2). To save the traced graph as `.axm`:

```python
ax.onnx.load_program("model.onnx").save("model.axm")      # or: axyvora convert model.onnx model.axm
```

Every CLI command that reads a model accepts `.onnx` files:

```bash
axyvora inspect model.onnx
axyvora predict model.onnx --input batch.npy
axyvora benchmark model.onnx --batch-size 64
axyvora serve classifier=model.onnx --port 8080
```

## Operator coverage

### Export (Axyvora op → ONNX)

Every inference op is supported (`ax.onnx.supported_ops()` lists them) — everything a model built from `axyvora.nn` produces in eval mode:

element-wise math and activations (`Abs` … `Tanh`, `Gelu` exact and tanh, `Silu`, `Softplus`, `LogSigmoid`,
`Elu`, `LeakyRelu`, `Expm1`, `Log1p`, `Round` with decimals, `Clip`, `NanToNum`, `IsNan`/`IsInf`/`IsFinite`),
arithmetic and comparisons with NumPy promotion (incl. integer `FloorDivide` / `Remainder` with Python
semantics), logical ops, `Where`, `Cast`; reductions (`Sum`, `Mean`, `Max`, `Min`, `Prod`, `Var` with `ddof`,
`LogSumExp`, `All`, `Any`, `ArgMax`, `ArgMin`, `ArgSort`, `Cumsum`); `Linear`, `MatMul`, `Einsum`, `Det`;
`Conv2d` (stride, padding, dilation, groups — `Conv1d` lowers through it), `ConvTranspose2d`, `MaxPool2d`,
`AvgPool2d`, `Softmax`, `LogSoftmax`; shape ops (`Reshape`, `Transpose`, `Flatten`, `Unflatten`, `ExpandDims`,
`Squeeze`, `Concatenate`, `BroadcastTo`, `Tile`, `Repeat`, `Pad`, `Flip`, `Tril`, `Triu`); indexing
(`GetItem`: slices with any step, integers, `None`, `...`, integer tensors — one or several, adjacent or not —
and 1-D boolean masks; `TakeAlongAxis`); `Dequantize`; and `Arange` / `Full` / `FullLike` / `Eye` with dynamic
sizes.

Not exportable (clear `OnnxExportError`): `Inv`, `Solve`, `Cholesky` (no standard ONNX operator), random ops
(dropout is a no-op in eval mode, so this only affects explicitly random models), functional index updates
(`x.at[...]`), activation checkpointing, and backward-only kernels (training graphs).

### Import (ONNX op → Axyvora)

107 default-domain operators: everything the exporter emits plus the operators typical of feed-forward,
convolutional and Transformer graphs written by other exporters. The test suite covers hand-built graphs in the
shapes `torch.onnx.export` emits (e.g. `Shape → Gather → Unsqueeze → Concat → Reshape` with a dynamic batch);
files from other converters have not been systematically tested yet.

`Abs Add And ArgMax ArgMin Atan AveragePool BatchNormalization Cast CastLike Ceil Clip Compress Concat Constant
ConstantOfShape Conv ConvTranspose Cos CumSum DequantizeLinear Det Div Dropout Einsum Elu Equal Erf Exp Expand
EyeLike Flatten Floor Gather GatherElements GatherND Gelu Gemm GlobalAveragePool GlobalMaxPool Greater
GreaterOrEqual HardSigmoid HardSwish Identity InstanceNormalization IsInf IsNaN LayerNormalization LeakyRelu
Less LessOrEqual Log LogSoftmax MatMul Max MaxPool Mean Min Mod Mul Neg Not Or PRelu Pad Pow QuantizeLinear
Range Reciprocal ReduceL1 ReduceL2 ReduceLogSum ReduceLogSumExp ReduceMax ReduceMean ReduceMin ReduceProd
ReduceSum ReduceSumSquare Relu Reshape Round Selu Shape Sigmoid Sign Sin Size Slice Softmax Softplus Softsign
Split Sqrt Squeeze Sub Sum Tan Tanh Tile TopK Transpose Trilu Unsqueeze Where Xor`

Opset differences are handled (axes as attributes before opset 13/18 and as inputs after, `Softmax`'s 2-D
coercion before opset 13, attribute forms of `Slice`, `Pad` and `Clip` in old opsets). The list is available at
run time as `ax.onnx.supported_onnx_ops()`; loading a model with anything else fails immediately with the
names of the missing operators.

## Limitations

* **Opset 17 only for export.** Import accepts any opset version, subject to the operator list above.
* **Static control flow only.** `If`, `Loop` and `Scan` (sub-graphs) cannot be imported; Axyvora's exporter
  never produces them because export is trace-based — Python control flow is unrolled for the example
  shapes, and a loop over a *dynamic* dimension raises an `ExportError` (see [Deployment](deployment.md)).
* **Attributes that ONNX requires to be static** (convolution/pooling kernel sizes, strides, padding) cannot
  depend on a dynamic dimension.
* **Not imported:** RNN/LSTM/GRU as single ONNX operators (models that export them unrolled into
  `MatMul`/`Sigmoid`/... work), `Resize`/`Upsample`, 3-D convolution and pooling, `MaxPool` with dilations,
  `ceil_mode=1` when it changes the output size, or the `Indices` output, non-constant `Pad` modes, string
  tensors, operators from non-default domains (e.g. `com.microsoft`), and training-mode `BatchNormalization`.
* **bfloat16** tensors are widened to float32 on import; the exporter cannot write bfloat16 (Axyvora has no
  bfloat16 compute dtype yet).
* **Ties.** `ArgSort(descending=True)` exports to `TopK`, which orders equal values by ascending index, while
  Axyvora's descending sort lists the later index first; results differ only for exactly equal values.
* **Numerics.** `Expm1` and `Log1p` are exported as `Exp(x) - 1` and `Log(1 + x)`, which lose relative
  precision for |x| < 1e-4; all other ops match Axyvora to float32 rounding (tests compare against ONNX
  Runtime with `rtol=1e-5`).
* **Size.** A single ONNX file is limited to 2 GB by protobuf; external-data files are read on import (paths
  may not leave the model's directory) but not written on export.

## Testing

`tests/test_onnx.py` checks every lowering three ways: Axyvora eager output vs. the file re-imported by
Axyvora's own importer (always runs), vs. ONNX Runtime, and the file passes `onnx.checker.check_model(...,
full_check=True)` (with `onnx`/`onnxruntime` installed, as in CI). Importer tests also run graphs written with
`onnx.helper` in the shapes other exporters produce, compared against ONNX Runtime.
