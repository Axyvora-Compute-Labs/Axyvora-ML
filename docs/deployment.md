# Deployment

The production path is: **train → (optionally quantize) → export to `.axm` → run with `InferenceSession` or
serve over HTTP**.

## Export

```python
prog = ax.export(
    model,                       # nn.Module (exported in eval mode) or any function of tensors
    example_inputs,              # a tensor/array or a tuple of them
    "model.axm",                 # optional: write the file
    input_names=["image"], output_names=["probs"],
    dynamic_batch=True,          # axis 0 of every input becomes the dynamic dimension "batch"
    dynamic_axes={"tokens": {1: "seq"}},   # more dynamic dimensions
    metadata={"labels": [...], "version": "2026-12-01"},
)
print(prog.summary())
```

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
from axyvora.quantization import quantize_dynamic, model_size_bytes

q = quantize_dynamic(model)                                 # Linear layers (default)
q = quantize_dynamic(model, layer_types=(nn.Linear, nn.Conv2d, nn.Embedding))
print(model_size_bytes(model), "->", model_size_bytes(q))
```

Symmetric per-output-channel int8 *weight* quantization: ~4× smaller files and memory with a typically small
accuracy change. Arithmetic stays in float32, so latency is unchanged.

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
| `GET /metrics` | Prometheus metrics (requests by model and status, latency histograms, batch sizes, in-flight requests, uptime) |
| `GET /v1/models` | all models with input/output signatures and metadata |
| `GET /v1/models/<name>` | one model |
| `POST /v1/models/<name>:predict` | inference (also `/v1/models/<name>/predict`) |

Request bodies (JSON):

```json
{"inputs": [[0.1, 0.2, ...], ...]}                       // single-input models
{"inputs": {"image": [...], "mask": [...]}}               // named inputs
{"instances": [[...], [...]]}                             // TF-Serving style rows
```

Responses: `{"outputs": {"probs": [...]}, "model": "digits", "latency_ms": 0.42}` (or
`{"predictions": [...]}` for `instances`). Errors use proper status codes — 400 invalid input, 404 unknown
model, 413 body too large, 500 internal — with `{"error": {"code", "message", "request_id"}}`; internal
details are logged server-side, never returned. Every response carries an `X-Request-ID` header (echoed if
the client sent one).

### Dynamic micro-batching

Concurrent requests with compatible shapes are merged into one batch (up to `--max-batch-size` rows, waiting
at most `--batch-timeout-ms`), executed once, and split back per request. This raises throughput under load
at the cost of at most the timeout in added latency. Models exported without a dynamic batch dimension are
executed request by request.

### Python client

```python
from axyvora.serving import ModelClient
client = ModelClient("http://localhost:8080")
client.health(); client.models(); client.predict("digits", images)["probs"]
```

## Docker

The repository ships a `Dockerfile` for a slim serving image:

```bash
docker build -t axyvora-serve .
docker run -p 8080:8080 -v "$PWD/models:/models" axyvora-serve digits=/models/digits.axm
```

The container runs as a non-root user, binds `0.0.0.0:8080` and handles `SIGTERM` gracefully (stops
accepting requests, finishes in-flight batches).

## Security notes

* Model and checkpoint files never execute code when loaded (no pickle). Still, only serve models you trust:
  a malicious graph can request large allocations.
* The server has no authentication or TLS. Bind to `127.0.0.1` (the default) or run behind a reverse proxy /
  API gateway that provides TLS, authentication and rate limiting.
* Request bodies are limited (`--max-body-mb`, default 16 MB) and slow clients time out.
