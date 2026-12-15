# Model audit: parameters, diffs, decompile and compile

`axyvora.audit` answers the questions a review asks before a model goes to production, and that a
regulated setting has to answer about a model already deployed: what is in it, what changed since
the last version, and exactly what it computes.

| Command | What you get |
|---|---|
| `axyvora audit model.axm` | statistics of every parameter tensor and findings (NaN, dead units, ...) |
| `axyvora audit model.axm --html report.html` | the same as an interactive page: histograms, weight heatmaps |
| `axyvora audit v1.axm --diff v2.axm` | what changed, tensor by tensor |
| `axyvora audit model.axm --fail-on critical` | exit status 1 on a critical finding: a release gate |
| `axyvora decompile model.axm -o src/` | `src/model.py`: the exported graph as readable, trainable Python |
| `axyvora compile src/model.py -o model.axm` | and back to an `.axm` (and `--onnx model.onnx`) |

The input is an `.axm` or `.onnx` file, a `.safetensors` or `.npz` checkpoint, an `nn.Module`, or a
dict of arrays.

## Statistics and findings

```python
from axyvora import audit

rep = audit.stats("model.axm")
print(rep.summary())        # totals, findings, the largest tensors
rep["fc1.weight"].std       # per tensor: mean, std, min, max, |max|, L2 norm, zeros, NaN/inf, ...
rep.findings                # [Finding('critical', 'fc2.weight', '1 NaN and 0 infinite values: ...')]
rep.groups()                # parameters per module: model.layers.3, model.embed_tokens, ...
```

| Finding | Severity | Meaning |
|---|---|---|
| NaN or infinite values | critical | the model cannot produce reliable outputs |
| all-zero weight matrix | warning | the layer passes nothing on |
| dead units | warning | output units (rows along axis 0) whose weights are all zero: dead, or pruned |
| very large values (\|w\| > 1000) | warning | divergent training or a scaling bug |
| high int8 error (> 5%) | note | int8 quantization would change this tensor noticeably: keep it in floating point |
| identical tensors | note | tied or copied weights (constant tensors, such as fresh norm weights, are not reported) |

The moments are exact: computed in float64 over the tensor in chunks of 4M values and combined
with Chan's parallel algorithm, so memory stays bounded and a large mean does not cost precision.
The int8 error is the relative L2 error of a symmetric round trip per output channel, exact and
streamed the same way. On the 124M parameters of a GPT-2-small-shaped model (148 tensors, 475 MiB),
`stats` takes 2.0-2.7 seconds with a peak of 135 MiB above the weights, and `diff` against a second
version 0.7-1.0 seconds (Apple M2 in Low Power Mode). Histograms use at most 1M values, taken at a
fixed stride (`sampled` says when).

## Diffs

```python
d = audit.diff("v1.axm", "v2.axm")      # or audit.diff(model_before, model_after)
print(d.summary())                       # 2 changed, 6 the same, 0 reshaped, 0 added, 0 removed
d["fc1.weight"].rel_l2                   # ||b - a|| / ||a||; also max_abs, cosine, changed_fraction
audit.diff(a, b, atol=1e-6).identical    # equal within a tolerance
```

Tensors are matched by name: `same`, `changed`, `reshaped`, `added` (only in the second) or
`removed` (only in the first).

## The HTML report

```python
audit.to_html(rep, "report.html", diff=d)    # or: axyvora audit v1.axm --diff v2.axm --html report.html
```

One self-contained file, with no external assets, so it works offline. It shows:

- **Summary and findings:** parameters, size, tensors, modules, and the findings, each with its icon
  and label.
- **Changes:** the relative change of each changed tensor (with `diff`).
- **Parameters per module:** the blocks of a numbered stack such as `layers.3`, or the 24 largest
  modules when there are more.
- **Every tensor:** a sortable, filterable table. For the selected tensor: its statistics, a
  histogram of its values, and a heatmap of the weights as a matrix (rows are output units), blue
  negative to red positive, gray at zero, at most 40 × 40 actual values taken at a stride.

Every chart has a table view, tooltips also come with keyboard focus, and it follows the light or
dark setting (the Theme button switches). Names from the model are only inserted as text.

## Decompile and compile

```bash
axyvora decompile model.axm -o src/
python src/model.py                          # it runs, and compiles again to the same computation
axyvora compile src/model.py -o model2.axm
axyvora audit model.axm --diff model2.axm    # 0 changed: the same parameters under the same names
```

`src/model.py` is an `nn.Module` whose `forward` lists every operation of the exported graph, in
order, with the module it came from and the shape it produced for example inputs:

```python
    def forward(self, input_):
        t = tensors(self)
        dims = {"batch": input_.shape[0], "seq": input_.shape[1]}
        # enc.self_attn (MultiheadAttention)
        transpose_3 = op('Transpose', getitem_2, axes=(1, 0, 2))  # float32[5, 2, 16]
        linear_6 = op('Linear', transpose_3, t['enc.self_attn.in_proj_weight'], t['enc.self_attn.in_proj_bias'])  # float32[5, 2, 48]
        reshape_10 = op('Reshape', getitem_7, shape=(dims["seq"], dims["batch"], 2, 8))  # float32[5, 2, 2, 8]
```

- **The operations:** each `op(...)` is the same function the `.axm` file runs, so the decompiled
  model computes exactly what the exported one does. `decompile` checks this on example inputs and
  raises if they differ, and dynamic sizes become expressions over `dims`, so other batch sizes and
  sequence lengths work too.
- **The parameters:** they keep their exported names (`enc.self_attn.in_proj_weight`) and live in
  `weights.safetensors`. Every floating-point weight is trainable, so a decompiled `.axm` or `.onnx`
  model can be fine-tuned like any other.
- **The graph:** it is the exported, inference graph. Dropout is gone, and normalisation layers use
  their stored statistics.

`axyvora compile` runs the file's `build()` (it returns the model and example inputs) and exports it
with the file's `EXPORT` settings (the original input and output names and dynamic axes). Compiling a
file runs its code, as `python` would. With `SOURCE_DATE_EPOCH` set, compiling the same file again
gives a byte-identical `.axm` ([reproducible model files](supplychain.md#reproducible-model-files)).

```python
src = audit.decompile("model.onnx", "src/")   # ONNX too; or a module with example_inputs=
src.check()                                    # {'max_abs_diff': 0.0, 'outputs': 1, 'exact': True}
model = src.load()                             # the Model(), ready to train
audit.compile_model("src/model.py", "model2.axm", onnx="model2.onnx")
```

## Limits

- The heatmap and histogram sample large tensors (say so on the page); the statistics do not.
- Decompiled ONNX files are those `axyvora.onnx` can import (its supported operators).
- A model with custom operators decompiles to `op("yourpkg.op_name", ...)` lines; the package that
  defines them must be importable to run or compile the file.
