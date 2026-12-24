# Model graph viewer

`axyvora view` opens an interactive diagram of a model in the browser. It works with `.axm` files, any
`.onnx` file, and live `nn.Module`s or functions. It covers what you would use
[Netron](https://netron.app) for, and adds three things that need Axyvora's runtime: module grouping,
compiler views and per-op timings.

```bash
axyvora view model.onnx                     # serves http://127.0.0.1:8090 and opens the browser
axyvora view model.axm --optimize           # the graph after the compiler's fusion passes
axyvora view model.axm --profile            # per-node timings (mean of 20 runs) on the boxes
axyvora view model.axm --profile 50 --dim batch=32
axyvora view model.onnx -o model.html       # one self-contained HTML file, no server
```

```python
import axyvora as ax

ax.viewer.serve(model, example_inputs=x[:1])                 # nn.Module or function: traced first
ax.viewer.save_html("model.onnx", "model.html")
g = ax.viewer.load_graph("model.axm", profile=True)          # format-neutral ModelGraph
print(g.summary(), g.op_counts())
```

The page needs no network access and no installed packages: the HTML file contains the whole viewer and
the model's graph. The weights themselves are not embedded; each weight tensor carries its statistics,
a histogram and its first 48 values. The viewer is part of the [runtime-only package](deployment.md#runtime-only-package).

## What it shows

* **The graph**, top to bottom. Weights are listed inside the node that uses them, for example
  `weight ⟨64×256⟩`; tiny constants show their value instead, for example `eps = 1e-05`. Every edge is
  labelled with its tensor shape, and dynamic dimensions appear by name (`batch`, `2*seq`). Boxes are
  coloured by category: layer, activation, normalization, pool, attention, shape, reduce, quantize and so
  on. The legend at the bottom left gives the counts; click a category to highlight its ops.
* **Modules view** (`Modules` / `Ops` button, or `G`). Each module call is drawn as one box, so a
  `BatchNorm2d` that exported as `Add`/`Sub`/`Mul` ops reads as *BatchNorm2d*, and a transformer reads as
  attention / MLP / norm blocks. It is the default for `.axm` files. ONNX files whose node names hold
  module paths (`/encoder/layers.0/self_attn/MatMul`, as written by Axyvora and PyTorch) can use it too;
  for ONNX the default is the plain op graph, which matches what Netron shows.
* **Node panel** (click a box): op type, module path and class, attributes, and the inputs and outputs
  with dtypes, shapes, and links to the producing and consuming nodes. Weights also show min, max, mean,
  std, the fraction of zeros and the byte size, plus a histogram and the first values.
* **Tensor panel** (click an edge): dtype, shape, producer and consumers.
* **Model panel** (`Model` or `M`): format, producer, opset, inputs and outputs, metadata, node and weight
  counts, an operator histogram, the compiler's optimization report and notes.
* **Find** (`/` or `Ctrl/⌘+F`): search nodes by op, name or module, and tensors by name. Use ↑/↓ and
  Enter to jump to a result.
* **Profile overlay** (`--profile`, then the `Profile` button or `P`): headers are coloured from yellow to
  red by time, with milliseconds above each box. The Model panel gives the total per run. Times are
  measured with Axyvora's NumPy runtime at the example sizes, or at the `--dim` sizes.
* **Export** the drawing as SVG or PNG, and switch between a **light and a dark theme** (`T`).
* **Open other files** when served by `axyvora view`: use the `Open…` button or drop a file on the page.
  A standalone HTML file cannot do this, because it has no server to parse the file.

Pan by dragging. Zoom with the wheel or a pinch. `F` fits the graph to the window, `S` toggles the edge
shapes, `Esc` clears the selection, and `?` lists the shortcuts.

## How shapes are found

* **`.axm`**: the graph is run on synthetic inputs at the example sizes, then again at several other
  sizes of each dynamic dimension. An axis whose size changes is fitted as a polynomial of the
  dimensions (`batch`, `batch*seq`, ...). An axis whose size depends on the input *values*, such as
  boolean-mask indexing, is shown as `?` rather than guessed.
* **`.onnx`**: the file's `value_info` is used. `ax.onnx.export` now writes it for every intermediate
  tensor, using the same probing, so Netron also shows the shapes. If a file has no shapes and the
  optional `onnx` package is installed, `onnx.shape_inference` fills them in.

## Module scopes in exported files

`ax.export` records the dotted path of the module that ran each op (`Node.scope`) and the class of each
module (`ExportedProgram.modules`). Both are stored in `.axm` files; older files without them still load.
ONNX export uses the scopes in node names, for example `/encoder/layers/0/self_attn/MatMul_12`.
Functions traced without modules have no scopes.

## Limits

* Control-flow subgraphs (ONNX `If` / `Loop` / `Scan` bodies) are listed as attributes, not drawn.
* `--optimize` and `--profile` need an `.axm` file. Convert ONNX files first with
  `axyvora convert model.onnx model.axm`.
* The layout is a layered (Sugiyama-style) algorithm written in pure Python. Measured on an M-series
  Mac (Apple M2): a 12-layer Llama-style model exported to ONNX (910 nodes) loads and lays out, in both views, in
  0.4 s, and a random 6,000-node graph lays out in 1.2 s. The page draws every box as SVG, so graphs with
  tens of thousands of nodes become slow to pan in the browser.
* By default the server binds to `127.0.0.1`. It only parses the files you open, and the `.axm` and ONNX
  readers never unpickle or execute code from a file. Other web pages in your browser cannot use it: on
  `127.0.0.1` it answers requests for `localhost` or an IP address only, and it opens files for its own page only.

## Sample models

`python tools/export_sample_models.py` trains seven small models and writes them as `.onnx` and `.axm`,
with a viewer page for each, to `exported_models/`. The models are an MLP, a CNN, an int8 CNN, a
convolutional autoencoder, a transformer text classifier, a Llama-style language model and a GRU.
Each ONNX file is checked with `onnx.checker` and ONNX Runtime when those are installed, and
`exported_models/README.md` lists the results.
