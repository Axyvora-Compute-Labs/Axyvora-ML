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
    runtime["axyvora-runtime<br/>243 kB wheel"] -. "runs" .-> sess & server
```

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

## Runtime-only package

To run or serve exported models on a machine that never trains, build the inference-only wheel:

```bash
python tools/build_runtime.py --outdir dist     # -> dist/axyvora_runtime-<version>-py3-none-any.whl (243 kB)
pip install dist/axyvora_runtime-*.whl           # depends on numpy only; extras: [grpc], [cuda]
axyvora serve m=model.axm                         # same CLI
```

It installs the same `axyvora` import package with: tensors and op kernels (including int8), `load_model` /
`InferenceSession` / the graph compiler, the HTTP and gRPC servers and client, the CLI, and ONNX *export* of
`.axm` files. It omits `nn`, `optim`, `data`, `train`, `ml`, `metrics`, `quantization`, `llm`, `finetune`,
`tracking`, `distributions`, `ode`, `explain`, `privacy`, `distributed`, `recommender`, `amp` and the ONNX
*importer*. Importing one of them raises `ModuleNotFoundError` naming the full package. To serve an `.onnx`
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

Request bodies (JSON):

```json
{"inputs": [[0.1, 0.2, ...], ...]}                       // single-input models
{"inputs": {"image": [...], "mask": [...]}}               // named inputs
{"instances": [[...], [...]]}                             // TF-Serving style rows
```

Responses: `{"outputs": {"probs": [...]}, "model": "digits", "model_version": "2", "latency_ms": 0.42}` (or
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

### Throughput

Measured on an Apple M-series laptop (8 concurrent clients, batch-1 requests, MLP 784→256→10; see
[BENCHMARKS.md](https://github.com/vishwas1234567/Axyvora-ML/blob/main/BENCHMARKS.md#serving)):
v1 JSON REST 701 req/s (p50 10.7 ms), v2 REST with binary tensors 2,834 req/s (p50 2.6 ms), gRPC 2,630 req/s
(p50 3.0 ms). JSON encoding dominates for large inputs — prefer the binary protocols for high throughput.

## Docker

The repository ships a `Dockerfile` for a slim serving image:

```bash
docker build -t axyvora-serve .
docker run -p 8080:8080 -v "$PWD/models:/models" axyvora-serve digits=/models/digits.axm
```

The container runs as a non-root user, binds `0.0.0.0:8080` and handles `SIGTERM` gracefully (stops
accepting requests, finishes in-flight batches).

## Security notes

* Model and checkpoint files never execute code when loaded (no pickle). ONNX files are parsed by Axyvora's own
  protobuf decoder; external-data paths that point outside the model's directory are rejected. Still, only serve models you trust:
  a malicious graph can request large allocations.
* The server does not terminate TLS and has no rate limiting: run behind a reverse proxy / API gateway for
  those. Enable `APIKeyAuth` (or your own authenticator) whenever the server is reachable beyond localhost;
  the CLI warns when binding to a public address without keys.
* Request bodies are limited (`--max-body-mb`, default 16 MB) and slow clients time out.
