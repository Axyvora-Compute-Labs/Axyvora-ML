# Deployment

The production path is: **train → (optionally quantize) → export to `.axm` or ONNX → run with
`InferenceSession`, serve over HTTP, or hand the ONNX file to any ONNX runtime**.

```mermaid
flowchart LR
    model["trained model"] --> quant["quantize<br/>(optional, int8)"]
    quant --> export["ax.export"]
    model --> export
    export --> axm[".axm<br/>graph + weights"]
    export --> onnx[".onnx"]
    axm --> sess["InferenceSession<br/>NumPy only"]
    axm --> server["axyvora serve<br/>HTTP, gRPC, batching,<br/>versions, auth, metrics"]
    onnx --> ort["ONNX Runtime, TensorRT,<br/>OpenVINO, browsers"]
    onnx --> server
    runtime["axyvora-runtime<br/>362 kB wheel"] -. "runs" .-> sess & server
```

## Export

```python
prog = ax.export(
    model,                       # nn.Module (exported in eval mode) or any function of tensors
    example_inputs,              # a tensor/array or a tuple of them
    "model.axm",                 # optional: write the file
    input_names=["image"], output_names=["probs"],
    dynamic_batch=True,          # axis 0 of every input becomes the dynamic dimension "batch"
    metadata={"labels": ["cat", "dog", "bird"], "version": "2026-12-01"},
)
print(prog.summary())
```

`dynamic_axes` names further dynamic dimensions by input and axis: `dynamic_axes={"tokens": {1: "seq"}}`
for an input called `tokens`.

What happens:

1. The model is traced into a graph of primitive ops; parameters and buffers become named weights.
2. For dynamic dimensions, the model is re-traced with different sizes and every shape-dependent attribute
   (reshape targets, slice bounds, mask sizes …) is fitted as an integer polynomial of the named dimensions
   (e.g. `batch*seq`). Results are verified on extra traces.
3. Optimisation passes: identity elimination, constant folding (e.g. pre-transposed weights, causal masks,
   folded normalisation constants) and dead-code elimination.

Export fails with an explanatory `ExportError` instead of producing a wrong graph when:

* the op structure depends on a dynamic size (e.g. a Python `for` loop over the sequence length in an RNN:
  keep that axis static — dynamic batch still works);
* a constant is computed from a shape in Python (`x / x.shape[0]`; use `x.mean()` instead);
* the model has data-dependent Python control flow or in-place side effects (see the `jit` rules).

## ONNX

The same model can be written as ONNX (opset 17) for ONNX Runtime, TensorRT, OpenVINO, browsers or edge
devices, and ONNX files can be loaded wherever an `.axm` file is accepted (`ax.load_model`, `axyvora serve`,
`axyvora inspect|predict|benchmark`):

```python
ax.onnx.export(model, example_inputs, "model.onnx", dynamic_batch=True)
sess = ax.load_model("model.onnx")
```

```bash
axyvora convert model.axm model.onnx        # and back: axyvora convert model.onnx model.axm
axyvora view model.onnx                     # interactive graph viewer (also .axm), see the viewer guide
```

See [ONNX interoperability](onnx.md) for operator coverage and limitations.

## The `.axm` format

A zip archive containing:

* `graph.json` — format version (`axyvora.axm/1`), producer, creation time, metadata, input/output specs
  (`name`, `dtype`, `shape` with ints or dynamic dimension names), the output structure, and the graph
  (`nodes: [{op, inputs, attrs, out}]`, `inputs`, `outputs`, `constants: {value_id: weight_name}`);
* `weights.safetensors` — all weights (int8 for quantized layers).

Ops are referenced by name and resolved against Axyvora's op registry at load time, so a loaded model needs
the `axyvora-ml` package but not the Python code that defined the model.

## InferenceSession

```python
session = ax.load_model("model.axm")      # or ax.InferenceSession(path | bytes | ExportedProgram)
probs = session.run(images)                # positional, keyword (session.run(image=...)) or dict inputs
outputs = session.run_dict({"image": images})   # {"probs": ...}
session.inputs, session.outputs, session.metadata
```

* Inputs are validated (rank, static dimensions, consistent dynamic dimensions) and cast to the exported dtype.
* Execution frees intermediate buffers as soon as they are dead.
* Sessions are **thread-safe** (no shared mutable state): share one session across server threads.
* `precompute=True` (default) folds constant sub-graphs at load time (e.g. de-quantises int8 weights once:
  fastest). `precompute=False` keeps int8 weights in memory and de-quantises on the fly (smallest RSS).

## Quantization

```python
import axyvora as ax
from axyvora.quantization import quantize, model_size_bytes

q = ax.quantization.quantize(model, dtype="int8")                       # int8 arithmetic, dynamic act. scales
q = quantize(model, mode="static", calibration_data=[x_batch1, x_batch2])  # calibrated static act. scales
q = quantize(model, mode="weight_only")                                 # int8 storage, fp32 compute
print(model_size_bytes(model), "->", model_size_bytes(q))
```

All modes use symmetric per-output-channel int8 weights (~4× smaller files and memory).

| Mode | Layers | Compute | When |
|---|---|---|---|
| `dynamic` (default) | `Linear` | int8 × int8 → int32, per-row activation scales computed per call | deploying to ONNX Runtime / int8 hardware |
| `static` | `Linear` | int8 × int8 → int32, one activation scale per layer from calibration (percentile of \|x\|) | as above, no run-time scale computation |
| `weight_only` | `Linear`, `Conv2d`, `Embedding` | weights de-quantised to fp32 (once, at load, with `precompute=True`) | smallest files with fp32 speed in Axyvora |

The int8 modes compute `y = s_x · s_w · (q_x @ q_wᵀ) + b`. The integer product is exact (equal to an int32
matmul), so Axyvora, the `.axm` file and the ONNX export (`Round` / `Clip` / `Cast` to int8, then `MatMulInteger`)
agree. **Speed:** NumPy has no int8 GEMM, so in Axyvora's own runtime the int8 modes are slower than fp32. In
ONNX Runtime they are faster (BENCHMARKS.md, run 3). The int8 modes are inference-only (not differentiable).

## JavaScript (browsers, Node, Deno, Bun)

`ax.deploy.to_javascript(model, example_inputs, "model.mjs")` writes one dependency-free ES module (or CommonJS
with `module="cjs"`). The weights are embedded in it: float32, or int8 with per-row scales with
`quantize="int8"`, about 4× smaller. No WebAssembly, runtime library or fetch is needed:

```js
import { predict, INPUT_SHAPE, INPUT_SIZE, OUTPUT_SHAPE } from "./model.mjs";
const y = predict(new Float32Array(batch * INPUT_SIZE));   // Float32Array(batch * OUTPUT_SIZE)
```

The module holds a small interpreter (26 KB of source, 7 KB gzipped) and the program it runs: the
exported graph after common-subexpression elimination, BatchNorm folding and LayerNorm fusion. It
covers:

| Kind | Layers and ops |
|---|---|
| Dense | `Linear`, `MatMul` (with a constant or between two activations), embeddings (`Embedding`) |
| Convolution | `Conv2d` and `Conv1d` with any stride, padding, dilation and groups (depthwise too), `ConvTranspose2d` / `1d`, max and average pooling, adaptive and global average pooling |
| Normalization | BatchNorm (folded into the convolution, or per-channel arithmetic), `LayerNorm`, `RMSNorm`, `GroupNorm`, `InstanceNorm2d` |
| Sequence | attention (`MultiheadAttention`, `TransformerEncoderLayer` with `batch_first=True`, `F.scaled_dot_product_attention` with causal or constant masks and grouped key/value heads), `LSTM` / `GRU` (unrolled by the exporter) |
| Elementwise | every activation in `nn` (ReLU family, GELU, SiLU, ELU / CELU / SELU, softplus, PReLU, hardswish, ...), arithmetic with NumPy broadcasting, comparisons, `where`, `clip`, `exp` / `log` / `sqrt` / trigonometry, `round` (half to even), casts |
| Reductions | `sum`, `mean`, `max`, `min`, `prod`, `var` / `std`, `logsumexp`, `argmax` / `argmin`, `any` / `all`, softmax and log-softmax over any axis, `cumsum` |
| Data movement | reshape / flatten / squeeze (free: no copy), transpose, slicing, `concatenate`, padding, `flip`, `repeat` / `tile`, nearest and bilinear `Upsample`, `PixelShuffle` |

Residual connections and other branches are fine: the program is a graph over value slots. Each
buffer is released after its last read, and elementwise ops write into their input when nothing
else reads it (never into the caller's array). The batch size is free at run time, even for a
program exported with a fixed batch, because every sample is computed on its own. So an op that
would mix the samples of a batch is refused with `ChainError` instead of being compiled wrongly:
a reduction, softmax or concatenation over the batch axis, a reshape that merges the batch with
another axis (use `x.reshape(x.shape[0], -1)`), indexing the batch, or a model whose output does
not have the batch first. Ops outside the table (random sampling, `linalg`, two model inputs, an
attention mask computed at run time) are refused the same way, with the reason. The data
movement ops are compiled from what they do: each is run once on an input holding every element's
own index, and the result is stored as a strided view, a scatter or an explicit index map.

Values are float32 and sums run in double precision, so outputs match the float32 model to about
1e-7 relative (the tests allow 1e-4). The tests run every model family above in Node against the
model, and also check repeated calls, batch 1 against a larger batch, and that the input array is
left untouched. `quantize="int8"` stores dense and convolution weights as int8 with per-output-row
scales: about 4× less weight data, and outputs equal to the float32 model with those rounded
weights. Integer outputs (`argmax`) come back as whole numbers in the `Float32Array`; integer inputs
(token ids) are passed as numbers and must be row indices of the embedding table.

**Speed.** The kernels are plain JavaScript (register-blocked matrix product; convolutions as
im2col plus that product), with no SIMD. In Node 24 on the development machine (macOS, Low Power
Mode on, `python benchmarks/features.py --only js`, two runs):

| Model | Batch | JavaScript | NumPy `InferenceSession` |
|---|---|---|---|
| 64-256-256-10 MLP | 1 | 80-82 µs | 26 µs |
| 64-256-256-10 MLP | 64 | 3.7 ms | 0.09 ms (BLAS) |
| MNIST-size CNN (two 3×3 conv + ReLU + 2×2 max pool, dense) | 1 | 381-385 µs | 195-197 µs |
| MNIST-size CNN | 32 | 12.1-12.3 ms | 1.95 ms |

That is fine for interactive single predictions, not for bulk scoring. Compared with the earlier
MLP-only runtime on the same machine, the general interpreter is about 5% slower on the MLP at
batch 1 (81 µs against 77 µs) and about 5% faster at batch 64. For speed, and for models outside
the table, export to ONNX (`ax.onnx.export`) and run it with onnxruntime-web (WebAssembly SIMD,
WebGPU).

## C++ (one header)

`ax.deploy.to_cpp(model, example_inputs, "classifier.hpp", name="classifier")` writes a self-contained
C++17 header. It needs nothing beyond the standard library: no runtime library, no linking, no files to
load. The weights are embedded as `constexpr` arrays, either exact float32 literals or int8 with
per-row scales (`quantize="int8"`):

```cpp
#include "classifier.hpp"

std::vector<float> y = classifier::predict(x);   // x: batch * INPUT_SIZE floats, row-major; thread-safe

classifier::Session session;                     // keeps its buffers between calls: one per thread
session.run(x.data(), batch, y.data());          // no allocation once a batch that large has run
```

The header also defines `INPUT_SHAPE`, `INPUT_SIZE`, `OUTPUT_SHAPE`, `OUTPUT_SIZE` and `QUANTIZED`.
`name` is the namespace, and `"vision::classifier"` nests. Each model lives in its own namespace, so
several headers can be included in one program, and a header can be included from several files.
Errors are exceptions. A `std::vector` input whose size is not a multiple of `INPUT_SIZE` throws
`std::invalid_argument`, and an embedding index outside the table throws `std::out_of_range`.

The model goes through the same lowering as the JavaScript export, so the supported layers (the table
above) and the refused ops are the same. The program is then written as straight-line C++: one
function call or loop nest per op, with the sizes and strides as literals. Dense layers,
convolutions (im2col; a 1×1 convolution reads its input directly), matrix products and attention
share one register-tiled matrix product that sums in float32, as BLAS does. Normalization, softmax
and reductions sum in double. Buffers are assigned when the header is generated: an intermediate
reuses the memory of values that are already dead, elementwise ops overwrite an input that nothing
reads afterwards, and the last op writes straight into the caller's output.

Build with optimization (`-O2`) and without `-ffast-math`: NaN handling and the reductions rely on
IEEE arithmetic. A batch of 1 gives the first row of a larger batch up to float rounding. Not
bit for bit, because the compiler fuses multiply-adds (FMA) differently in tiles of different
shapes. Repeated calls give identical results. The tests compile every model of the JavaScript
tests into one program and compare each one with the Python model. They also check repeated
calls, `Session` against `predict`, batch 1, the errors, and warnings under
`-Wall -Wextra -Wpedantic`, and run the same program under AddressSanitizer and UBSan. They pass on
CI with GCC 13.3 and 15.2 on Ubuntu, Apple clang 21 on macOS and MinGW-w64 GCC 15.2 on Windows,
where the sanitizer run is skipped; locally with Apple clang 17 and GCC 16. MSVC has not been
tested.

**Speed and size.** On the development machine (macOS arm64, Apple clang 17 `-O2`, Low Power Mode
on, `python benchmarks/features.py --only cpp_export`, two runs):

| Model | Batch | C++ header | NumPy `InferenceSession` | JavaScript (Node) |
|---|---|---|---|---|
| 64-256-256-10 MLP | 1 | 11.7-12.1 µs | 25.6-25.7 µs | 81 µs |
| 64-256-256-10 MLP | 64 | 274-277 µs | 92 µs (BLAS) | 3.6 ms |
| same, int8 weights | 1 / 64 | 12.6-13.0 µs / 340-367 µs | | |
| MNIST-size CNN (two 3×3 conv + ReLU + 2×2 max pool, dense) | 1 | 68-96 µs | 195-227 µs | 389 µs |
| MNIST-size CNN | 32 | 2.08-2.12 ms | 1.94-2.02 ms | 12.1 ms |
| same, int8 weights | 1 / 32 | 70-81 µs / 2.08-2.88 ms | | |

The MLP header is 1,221 KB (435 KB with int8 weights) and the CNN header 151 KB (65 KB). Each builds in
0.8-1.7 s with a small `main`. The machine was busy during both runs (load average 7-12 on 8 CPUs),
which explains the spread.

At batch 1 there is no Python and no per-op dispatch, so the header is 2-3× faster than NumPy.
For large batches, NumPy's BLAS (Accelerate here) is faster than the portable kernels on
dense layers. int8 weights shrink the header 2-3× but do not speed it up: the product still
runs in float. The header grows with the model. A 1M-parameter MLP (1024-1024-10) makes a 15.7 MB
header, which takes 0.7 s to generate. It compiles in 4.3 s with clang (6 s with GCC 16), using about
0.5 GB of memory. Include it from one `.cpp` file: every file that includes it compiles the weights.

## Runtime-only package

To run or serve exported models on a machine that never trains, build the inference-only wheel:

```bash
python tools/build_runtime.py --outdir dist     # -> dist/axyvora_runtime-<version>-py3-none-any.whl (362 kB)
pip install dist/axyvora_runtime-*.whl           # depends on numpy only; extras: [grpc], [cuda]
axyvora serve m=model.axm                         # same CLI
```

It installs the same `axyvora` import package with: tensors and op kernels (including int8), `load_model` /
`InferenceSession` / the graph compiler, the HTTP and gRPC servers and client, the CLI, and ONNX *export* of
`.axm` files. It omits everything for training and model development (`nn`, `optim`, `data`, `train`, `ml`,
`quantization`, `llm`, `numeric`, `accel`, `firmware`, `audit` and the like) and the ONNX *importer*;
`axyvora info --facets` lists what is there. Importing one of them raises `ModuleNotFoundError` naming the full package. To serve an `.onnx`
file, convert it once with the full package: `axyvora convert model.onnx model.axm`.
`axyvora.FLAVOR` is `"runtime"` or `"full"`. Install one of the two packages per environment, not both.

## HTTP model server

```bash
axyvora serve digits=digits.axm sentiment=sentiment.axm \
    --host 0.0.0.0 --port 8080 --max-batch-size 64 --batch-timeout-ms 2
```

or from Python:

```python
from axyvora.serving import ModelServer
with ModelServer({"digits": "digits.axm"}, host="0.0.0.0", port=8080) as server:
    ...  # serving in a background thread
```

### API

| Method & path | Description |
|---|---|
| `GET /healthz` | liveness: `{"status": "ok"}` |
| `GET /readyz` | readiness: 200 when models are loaded, 503 while shutting down |
| `GET /metrics` | Prometheus metrics (requests by model and status, per-version requests and latency, batch sizes, loaded versions, reloads, auth failures, in-flight requests, uptime) |
| `GET /v1/models` | all models with signatures, metadata, versions and traffic split |
| `GET /v1/models/<name>[/versions/<v>]` | one model / one version |
| `POST /v1/models/<name>[/versions/<v>]:predict` | inference, routed by the traffic split or pinned to a version (also `/predict`) |
| `PUT /v1/models/<name>/traffic` | *admin* — `{"1": 0.9, "2": 0.1}`; `{}` returns to the default version |
| `PUT /v1/models/<name>/default` | *admin* — `{"version": "2"}` |
| `DELETE /v1/models/<name>/versions/<v>` | *admin* — unload a version (waits for its in-flight requests) |
| `POST /v1/repository:reload` | *admin* — re-scan the model repository now |
| `GET /v2`, `/v2/health/{live,ready}`, `/v2/models/<name>[/versions/<v>][/ready]` | KServe v2 server/model metadata and readiness |
| `POST /v2/models/<name>[/versions/<v>]/infer` | KServe v2 inference (JSON tensors or Triton's binary tensor extension) |
| `OPTIONS <any path>` | CORS preflight, answered only when `cors_origins` is set (see [Browsers and CORS](#browsers-and-cors)) |

Request bodies (JSON):

```json
{"inputs": [[0.1, 0.2, ...], ...]}                       // single-input models
{"inputs": {"image": [...], "mask": [...]}}               // named inputs
{"instances": [[...], [...]]}                             // TF-Serving style rows
```

Responses: `{"outputs": {"probs": [...]}, "model": "digits", "model_version": "2", "latency_ms": 0.42}` (or
`{"predictions": [...]}` for `instances`). NaN and infinities, which JSON cannot express, are `null`. Errors
use proper status codes — 400 invalid input (also a token id outside the vocabulary), 404 unknown model or
version, 408 body not received in time, 413 body too large, 500 internal, 503 overloaded, 504 no answer in
time — with `{"error": {"code", "message", "request_id"}}`; internal details are logged server-side, never
returned. Every response carries an `X-Request-ID` header (echoed if
the client sent one).

### Dynamic micro-batching

Concurrent requests with compatible shapes are merged into one batch (up to `--max-batch-size` rows, waiting
at most `--batch-timeout-ms`), executed once, and split back per request. This raises throughput under load
at the cost of at most the timeout in added latency. Models exported without a dynamic batch dimension are
executed request by request. So are models whose rows influence each other (in-batch similarities, statistics
over the batch, recurrent or Transformer layers with the sequence first): when it loads a model, the server
runs it on a few small random inputs and merges requests only if no row's result changed with the other rows.
The log says when a model with a dynamic batch is not batched. If a merged batch fails, its requests run again
one by one, so that one bad request does not fail the others.

A Python callable served as a model must return one row per input row for its requests to be merged; if it
returns anything else, batching is switched off for it.

### Limits

A client that is too fast, too slow or too large is refused instead of taking the server down:

| Limit | Default | When it is reached |
|---|---|---|
| `--max-queue` (`max_queue`) | 1024 requests waiting per model version | 503 with `Retry-After` |
| `--max-connections` (`max_connections`) | 2048, or what the file descriptor limit allows | idle connections are closed first, then clients that are slow to send; 503 if every connection is being answered |
| `--max-body-mb` (`max_body_bytes`) | 16 MB per request | 413 |
| all request bodies in memory | 256 MB, or four times the limit above | 503 |
| time to send a request | 30 s for the headers; 30 s plus 1 s per 10 kB for the body | the connection is closed; 408 |
| time to answer | 300 s | 504 |
| `drain_timeout_s` (Python) | 25 s after `SIGTERM` or `SIGINT` | requests still running are dropped; a second signal stops at once |

### Python client

```python
from axyvora.serving import ModelClient
client = ModelClient("http://localhost:8080")
client.health(); client.models(); client.predict("digits", images)["probs"]
```

### JavaScript client

```bash
axyvora js-client axyvora-client.mjs      # or axyvora.serving.javascript_client("axyvora-client.mjs")
```

This writes one dependency-free file of about 24 KB for browsers, Node 18+, Deno and Bun. It is an ES module;
pass `--module cjs`, or a name ending in `.cjs`, for CommonJS. It covers what the Python client does, plus the
KServe v2 protocol with binary tensors:

```js
import { ModelClient, tensor, toNested } from "./axyvora-client.mjs";

const client = new ModelClient("http://localhost:8080", { apiKey: "key-for-apps-1", timeout: 10000 });
const { outputs, modelVersion } = await client.predict("digits", rows);   // JSON: nested arrays in and out
const res = await client.infer("digits", tensor(pixels, [1, 784]));       // v2: typed arrays as raw bytes
res.outputs.output.data;           // Float32Array
toNested(res.outputs.output);      // nested arrays
```

| Call | Request |
|---|---|
| `health()`, `ready()`, `models()`, `metadata(model, {version})`, `metrics()` | probes, signatures, Prometheus text |
| `predict(model, inputs, {version, routingKey, requestId})` | `POST /v1/models/<model>:predict` (JSON) |
| `infer(model, inputs, {version, routingKey, outputs, binary, id})` | `POST /v2/models/<model>/infer`, binary tensors unless `binary: false` |
| `setTraffic(model, weights)`, `setDefaultVersion`, `unloadVersion`, `reload()` | the admin calls (an admin key) |
| `request(method, path, {body})` | any other endpoint |

* **Results:** `predict` resolves to `{outputs, modelVersion, latencyMs, requestId}`. `infer` resolves to
  `{outputs, modelName, modelVersion, id, requestId}`. Each result names the version that answered it, so the
  calls are safe to run concurrently with `Promise.all`. `client.lastModelVersion` mirrors the Python client's
  `last_model_version`.
* **Inputs:** nested arrays, typed arrays, or `tensor(data, shape, datatype)`, given as `{name: value}` or alone
  for a single-input model. `predict` sends them as JSON numbers. `infer` keeps a typed array's type:
  `Float32Array` is sent as FP32, `BigInt64Array` as INT64, and so on. It gives a plain array the datatype the
  model declares, looking the signature up once per model and caching it.
* **`infer` outputs:** typed arrays. FP16 is decoded to `Float32Array`; the client encodes FP16 with a single
  rounding to nearest even. INT64 and UINT64 are `BigInt64Array` and `BigUint64Array`, exact beyond 2^53. BOOL
  is a `Uint8Array`.
* **NaN and Infinity:** JSON cannot carry them. `predict` returns them as `null`, and `infer` with
  `binary: false` fails with an error that says so. Binary `infer`, the default, carries them exactly.
* **Errors:** an HTTP error rejects with `ServerError`, which has `status`, a `message` such as
  `HTTP 404: model 'x' not found`, and the `requestId`. A timeout rejects with a `TimeoutError`; `timeout` is in
  milliseconds, 30000 by default, and can be set per call. An `AbortSignal` passed as `signal` cancels a call
  with an `AbortError`. A network failure rejects with the runtime's `fetch` error.

The client uses only web-standard APIs: `fetch`, `AbortController`, typed arrays and `TextEncoder`.
`tests/test_js_client.py` runs it in Node against a live server: every datatype, FP16 rounding, traffic splits
with 48 concurrent calls, errors, timeouts, cancellation and the admin calls. It is not tested in a browser.

Measured from Node 24 against a local server (MLP 784-256-10, one request at a time, no micro-batching wait;
`python benchmarks/features.py --only js_client`):

| Request | batch 1 | batch 64 |
|---|---|---|
| `predict()`, JSON | 1.02 ms | 29.0-29.2 ms |
| `infer()`, binary tensors | 0.52-0.57 ms | 0.85-0.87 ms |
| Python `ModelClient.predict()`, JSON, for reference | 1.36 ms | 49.3-49.6 ms |

Binary `infer()` was about 2x faster than JSON at batch 1 and about 34x faster at batch 64. At that size most
of the JSON time goes to writing 50,000 numbers as text and parsing them back. The ranges come from two runs.
The machine was in Low Power Mode, and the client and server shared it.

### Browsers and CORS

A page on another origin, such as a web app at `https://app.example.com`, can call the server only if the
server allows that origin:

```bash
axyvora serve digits=digits.axm --cors-origin https://app.example.com    # repeatable; '*' allows any origin
```

```python
ModelServer({"digits": "digits.axm"}, cors_origins=["https://app.example.com"])
```

The server then:

* answers preflight `OPTIONS` requests, without credentials, because browsers send preflights without them;
* allows the request headers the API uses: `Authorization`, `Content-Type`, `X-API-Key`, `X-Request-ID`,
  `X-Routing-Key` and `Inference-Header-Content-Length`;
* lets pages read `X-Request-ID`, `X-Model-Version` and `Inference-Header-Content-Length`.

Without `cors_origins` (the default) nothing changes. CORS is not authentication: clients outside a browser can
still call the server, so keep API keys on. An API key in a public web page is visible to every visitor. Give
pages a key with only the `predict` role, or put your own backend or an API gateway in front.

### Versions, A/B tests and canaries

Serve several versions of a model and split traffic between them:

```mermaid
flowchart LR
    client(["POST /v1/models/digits:predict"]) --> auth["API key and role check"]
    auth --> router{"traffic split<br/>90 / 10"}
    router -- "90%" --> v1["version 1<br/>v1.axm"]
    router -- "10%" --> v2["version 2<br/>v2.onnx (canary)"]
    v1 & v2 --> batch["micro-batching queue<br/>per version"]
    batch --> resp(["response with<br/>X-Model-Version"])
    v1 & v2 -.-> metrics[("Prometheus metrics<br/>per version and code")]
```

```python
server = ModelServer({"digits": {"1": "v1.axm", "2": "v2.onnx"}}, port=8080)
server.set_traffic("digits", {"1": 0.9, "2": 0.1})     # 10% canary
```

```bash
axyvora serve digits:1=v1.axm digits:2=v2.onnx --port 8080
curl -X PUT localhost:8080/v1/models/digits/traffic -d '{"1": 0.9, "2": 0.1}'
```

Without a split, requests go to the default version (the highest, unless set explicitly). Requests that send
`X-Routing-Key: <user id>` are hashed to a version, so a user always sees the same one; a pinned path
(`/versions/<v>`) bypasses the split. The version that answered is returned in the `X-Model-Version` header and
the `model_version` field, and counted in `axyvora_version_requests_total{model, version, code}`.

### Model repository and hot reload

```
models/
  digits/1/model.axm
  digits/2/model.onnx
  digits/traffic.json          # optional, e.g. {"1": 0.9, "2": 0.1}
  ranker/7/model.axm
```

```bash
axyvora serve --repository models/ --poll-interval 10
```

Every poll (or `POST /v1/repository:reload`) loads new version directories, reloads versions whose file
changed and unloads versions whose directory disappeared. New versions are loaded off the request path and
swapped in only when ready; replaced and removed versions finish their in-flight requests before they are
closed; a file that fails to load is reported (logs, `reload` response) while the previous version keeps
serving. Publish a version atomically by writing it to a temporary directory and renaming it. `traffic.json`
is applied when it changes; splits set through the API are kept until the file changes again.

### Authentication

```bash
export AXYVORA_API_KEYS=key-for-apps-1,key-for-apps-2       # role: predict
export AXYVORA_ADMIN_KEYS=key-for-operators                  # roles: predict + admin
axyvora serve --repository models/ --host 0.0.0.0
```

`--api-keys-file` and `--admin-keys-file` read keys from files, one per line; a key file without any key is an
error, not a server without authentication.

Clients send `Authorization: Bearer <key>` or `X-API-Key: <key>` (gRPC: the same as metadata). Probes and
`/metrics` stay public by default (`public_paths`). Keys are compared in constant time, only their SHA-256
digests are held in memory, and access logs name the key (`key-1`), never the secret. Any callable can replace
`APIKeyAuth`:

```python
from axyvora.serving import AuthError, Principal

def jwt_auth(request):                        # request.headers, .path, .transport, .client
    claims = verify_jwt(request.credential())  # your verification
    if claims is None:
        raise AuthError("invalid token")
    return Principal(claims["sub"], roles=claims["roles"])

ModelServer(..., auth=jwt_auth)
```

### KServe v2 / Triton protocol (REST and gRPC)

The server speaks the Open Inference Protocol used by NVIDIA Triton and KServe, so their clients work
unchanged:

```bash
axyvora serve --repository models/ --port 8080 --grpc-port 8081     # gRPC needs: pip install "axyvora-ml[grpc]"
```

```python
import tritonclient.grpc as grpcclient
client = grpcclient.InferenceServerClient("localhost:8081")
inp = grpcclient.InferInput("input", list(x.shape), "FP32")
inp.set_data_from_numpy(x)
probs = client.infer("digits", [inp], model_version="2").as_numpy("output")
```

`axyvora.serving.GrpcClient` is a dependency-light alternative (uses only `grpcio`). gRPC requests share the
HTTP server's endpoints, routing, micro-batching, authentication and metrics. `BYTES` (string) tensors are
not supported.

### Access logs

With `access_log=True` (default) every request emits one JSON line on the `axyvora.serving.access` logger:
`{"rid", "method", "path", "status", "latency_ms", "client", "principal", "model", "version", "rows"}`.
`status` is 499 when the client closed the connection before the response arrived, after its timeout or a
cancel. Such requests are logged at INFO, not as errors.

### Throughput

Measured on an Apple M-series laptop (8 concurrent clients, batch-1 requests, MLP 784→256→10; see
[BENCHMARKS.md](https://github.com/Axyvora-Compute-Labs/Axyvora-ML/blob/main/BENCHMARKS.md#serving)):
v1 JSON REST 701 req/s (p50 10.7 ms), v2 REST with binary tensors 2,834 req/s (p50 2.6 ms), gRPC 2,630 req/s
(p50 3.0 ms). JSON encoding dominates for large inputs — prefer the binary protocols for high throughput.

## Docker

The repository ships a `Dockerfile` for a slim serving image:

```bash
docker build -t axyvora-serve .
docker run -p 8080:8080 -v "$PWD/models:/models:ro" axyvora-serve digits=/models/digits.axm
```

The container runs as a non-root user, binds `0.0.0.0:8080` and handles `SIGTERM` gracefully (stops
accepting requests, finishes in-flight batches). Docker kills a container 10 seconds after `docker stop`; use
`docker stop -t 30` if requests can take longer than that.

## Command line and environment variables

`axyvora` commands exit with 0 on success and with 2 for a wrong argument or an error, which is one line on
stderr (`error: ...`; with `AXYVORA_TRACEBACK=1`, the traceback). Commands that check something exit with 1 when
the check fails: `audit --fail-on`, `bundle verify`, `suite doctor` and `firmware`.

| Variable | Read by | Meaning |
|---|---|---|
| `AXYVORA_API_KEYS`, `AXYVORA_ADMIN_KEYS` | `axyvora serve` | comma-separated keys, see [Authentication](#authentication) |
| `AXYVORA_OP_MODULES` | everything that loads model files | your own modules with operators, see [Security notes](#security-notes) |
| `AXYVORA_CACHE_DIR` | compiled C++ and Cython kernels, `autotune` results | default `~/.cache/axyvora` |
| `AXYVORA_DATA` | `axyvora.data.datasets` | where downloaded data sets are kept, default `~/.cache/axyvora/datasets` |
| `AXYVORA_FIRMWARE_KEY` | `axyvora firmware` | key that signs and checks firmware bundles |
| `AXYVORA_RANK`, `AXYVORA_WORLD_SIZE` | `axyvora.distributed` | set for each worker by `launch` |
| `AXYVORA_TRACEBACK` | `axyvora` | show the traceback of an error |
| `ORT_DISABLE_TELEMETRY` | ONNX Runtime | set to `1` by Axyvora ML unless you set it |
| `SOURCE_DATE_EPOCH` | exports, bundles, wheels | fixed time stamp for byte-identical files |

## Security notes

* Model and checkpoint files never execute code when loaded: there is no pickle, and an operator name in a file
  never imports a module. If your model uses your own operators, ship them as an `axyvora.ops`
  [plugin](extending.md), import their module before loading, or allow it by name for the command-line tools:
  `AXYVORA_OP_MODULES=my_ops axyvora serve model.axm`. ONNX files are parsed by Axyvora's own protobuf decoder;
  external-data paths that point outside the model's directory are rejected. Still, only serve models you trust:
  a malicious graph can request large allocations.
* The server does not terminate TLS and has no rate limiting: run behind a reverse proxy / API gateway for
  those. Enable `APIKeyAuth` (or your own authenticator) whenever the server is reachable beyond localhost;
  the CLI warns when binding to a public address without keys.
* Request bodies are limited (`--max-body-mb`, default 16 MB) and slow clients time out.
* CORS is off by default. `--cors-origin` / `cors_origins` lets pages on those origins read responses; it is not
  access control. An API key shipped in a web page is public.
