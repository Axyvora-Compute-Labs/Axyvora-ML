# Coming from TensorFlow and Keras

Axyvora has one execution engine: eager tensors with a recorded autograd graph, which `ax.jit` and
`ax.compile` turn into optimised static graphs. The TensorFlow-style APIs on this page are layers on
that engine, not a second runtime. You can mix them with the PyTorch-style APIs in one program: a
`GradientTape` gradient feeds any optimizer, and a functional `nn.Model` is an ordinary `Module`.

| TensorFlow / Keras | Axyvora | Notes |
|---|---|---|
| `tf.GradientTape` | `ax.GradientTape` | `watch`, `persistent`, nested tapes, `jacobian`, `batch_jacobian` |
| `optimizer.apply_gradients(zip(g, v))` | `opt.apply_gradients(zip(g, v))` | any `ax.optim` optimizer |
| `tf.function(jit_compile=True)` | `ax.jit`, `ax.compile` | graph capture, fusion, constant folding, DCE, CSE |
| `tf.RaggedTensor` | `ax.ragged.RaggedTensor` | differentiable row reductions |
| `tf.sparse` | `ax.sparse` | COO / CSR tensors, sparse matmul |
| `keras.Input`, `keras.Model` | `nn.Input`, `nn.Model` | functional graphs; the result is a `Module` |
| `keras.Sequential`, subclassing | `nn.Sequential`, subclass `nn.Module` | |
| `keras.layers.Normalization`, `TextVectorization`, ... | `nn.preprocessing.*` | 17 preprocessing layers |
| `tfa` / Keras `WeightNormalization`, `SpectralNormalization` | `nn.utils.weight_norm`, `spectral_norm` | |
| `keras.optimizers.schedules` | `ax.optim.lr_scheduler` | cosine, one-cycle, warmup-cosine, plateau, ... |
| `tf.data.Dataset` | `ax.data.Pipeline` | map (threads), shuffle, batch, padded/ragged batch, prefetch, cache |
| `keras.mixed_precision` | `ax.amp.autocast`, `GradScaler` | float16 / bfloat16 simulation; see the compiler guide |
| `tf.distribute` + `tf.train.Checkpoint` | `ax.distributed` + `save_sharded` / `load_sharded` | data, tensor and pipeline parallelism |
| TensorBoard | `tracking.SummaryWriter` or `axyvora dashboard` | event files without TensorFlow; a live dashboard |
| TensorFlow.js | `deploy.to_javascript` (MLPs, CNNs, Transformer encoders, LSTM / GRU) or ONNX + onnxruntime-web | |
| `tf.load_op_library` | `library.cpp_op` / `library.custom_op` | C++ kernels with gradients |

## Gradient tapes

```python
import axyvora as ax

x = ax.tensor(3.0)
with ax.GradientTape() as tape:
    tape.watch(x)                       # a constant: watch it to differentiate with respect to it
    y = x ** 3
tape.gradient(y, x)                     # 27.0
```

A training step written the TensorFlow way:

```python
with ax.GradientTape() as tape:
    loss = loss_fn(model(x), y)
params = list(model.parameters())
grads = tape.gradient(loss, params)
optimizer.apply_gradients(zip(grads, params))
```

* **Recording.** A tape records inside its `with` block, even when the surrounding code runs under
  `ax.no_grad()`. `tape.stop_recording()` pauses recording for a block, for example to compute a
  metric.
* **Repeated calls.** A tape allows one `gradient()` or `jacobian()` call. `GradientTape(persistent=True)`
  allows several.
* **Structures.** `gradient(target, sources)` accepts nested structures: lists, tuples and dicts of
  tensors. A non-scalar target is summed. `output_gradients` weights the targets, which gives a
  vector-Jacobian product.
* **Unconnected sources.** A source the target does not depend on gets `None`, or zeros with
  `unconnected_gradients="zero"`.
* **Higher derivatives.** Compute the inner gradient while an outer tape records, by nesting tapes:

  ```python
  with ax.GradientTape() as outer:
      outer.watch(x)
      with ax.GradientTape() as inner:
          inner.watch(x)
          y = x ** 3
      dy = inner.gradient(y, x)       # recorded by the outer tape
  outer.gradient(dy, x)               # 18.0
  ```

* **Jacobians.** `jacobian(target, source)` returns `target.shape + source.shape`. `batch_jacobian(target, source)`
  returns per-example Jacobians. It costs one backward pass per element of `target[0]`, not of all of
  `target`: in the benchmark below it takes 0.23 ms, against 5 ms for the full Jacobian from
  `func.jacrev`.
* **`watch_accessed_variables=False`.** Only tensors passed to `watch()` get gradients.

Two differences from TensorFlow:

* A `Parameter` is always recorded, so an operation on it that ran before the tape opened still
  contributes to the gradient.
* `stop_recording()` pauses recording for the whole thread, not only for its own tape.

`apply_gradients` updates only the parameters it is given. It leaves every parameter's `.grad`
as it found it, and it checks that each parameter belongs to the optimizer and that the shapes
match.

## Ragged tensors

`ax.ragged` stores rows of different lengths without padding. It keeps a flat `values` tensor and
`row_splits`, as `tf.RaggedTensor` does:

```python
rt = ax.ragged.constant([[1.0, 2.0], [3.0], [], [4.0, 5.0, 6.0]])
rt.row_lengths()                       # [2, 1, 0, 3]
rt.sum(axis=1)                         # [3, 3, 0, 15]   (differentiable)
rt.mean(axis=1)                        # [1.5, 3, nan, 5] (an empty row's mean is nan, as in TensorFlow)
rt.to_tensor(default_value=0)          # padded (4, 3), differentiable
ax.ragged.softmax(rt)                  # softmax within each row

# mean of word embeddings per sentence, without padding: gradients reach the table
ids = ax.ragged.constant([[4, 8, 15], [16], [23, 42]], dtype="int64")
pooled = ax.ragged.reduce_mean(ax.ragged.map_values(embedding, ids), axis=1)   # (3, dim)
```

**Building a ragged tensor.** Use `constant`, `from_rows` (Tensors keep their gradients),
`RaggedTensor.from_row_splits`, `from_row_lengths`, `from_value_rowids` or `from_tensor`
(with `lengths=` or a `padding=` value).

**Using one.**

* **Indexing:** `rt[i]` is a row; slices, index lists and boolean masks select rows.
* **Arithmetic:** works with scalars, with another ragged tensor that has the same rows, and with
  `(rows, 1)` tensors (one value per row).
* **Reductions and other operations:** `reduce_sum`, `reduce_mean`, `reduce_max` and `reduce_min`
  over rows (axis 1), across rows (axis 0) or over everything; also `concat`, `boolean_mask` and
  `map_values`.

Max and min split the gradient evenly between tied elements. `TextVectorization(ragged=True)` and
`Pipeline.ragged_batch` produce ragged tensors.

**When ragged pays off.** On the benchmark's embedding-bag task (forward and backward):

| Row lengths | Real tokens in the padded tensor | Ragged vs padding + mask |
|---|---|---|
| Skewed | 4% | 23.5× faster |
| Uniform | 76% | 1.27× faster |

## Functional models

```python
import axyvora.nn as nn

inputs = nn.Input(shape=(784,))
h = nn.ReLU()(nn.Linear(784, 128)(inputs))
outputs = nn.Linear(128, 10)(h)
model = nn.Model(inputs, outputs)       # a Module: train, state_dict, export, compile
model.summary()
```

Calling a layer on a symbolic tensor records a node instead of computing anything. The output shape
is inferred immediately, so a layer with the wrong input size fails at the line where it is
connected. The graph can have:

* several inputs and outputs, given as lists or dicts (call `model({"a": a, "b": b})` or `model(a=a, b=b)`);
* shared layers;
* nested models;
* the operators `+ - * / @`, unary minus and indexing on symbolic tensors;
* `nn.Lambda` for any other function, and `nn.Add` / `nn.Concatenate`.

Dimensions given as `None` stay dynamic. The layers are registered as `layers.0`, `layers.1`, ... in
the order they first appear, so `state_dict()` keys are stable.

A functional model's forward pass costs about 1.1× that of the equivalent `nn.Sequential` (31 vs
28.5 µs for a small MLP at batch 8). When nothing is being built, the hook in `Module.__call__` adds
0.03 to 0.17 µs to a 5.6 µs layer call (the range across runs).

**Layers.**

* **Convolution and recurrence:** `Conv1d`, `Conv2d`, `LSTM`, `GRU`, `RNN`.
* **Attention:** `MultiheadAttention`, `TransformerEncoder`.
* **Lookups:** `Embedding`.
* **Normalization:** `BatchNorm1d/2d`, `LayerNorm`, `GroupNorm`, `InstanceNorm2d`, `RMSNorm`. Weight and
  spectral normalization are applied with `nn.utils.weight_norm(layer)` and
  `nn.utils.spectral_norm(layer)`; for transposed convolutions, spectral normalization uses `dim=1`.

**Optimizers and schedules.**

* **Optimizers:** `SGD`, `Adam`, `AdamW`, `RMSprop`, `Adagrad`, `Lion` and others, in `ax.optim`.
* **Schedules:** in `ax.optim.lr_scheduler`.
* **Custom training loops:** use a tape as above, or `loss.backward()` and `opt.step()`.

## Preprocessing layers

`nn.preprocessing` has the Keras preprocessing layers. The numeric and image layers are ordinary
modules: they train, save and export with the model. The string layers turn text into ids. They
run in the input pipeline, because strings are not tensors.

```python
norm = nn.preprocessing.Normalization().adapt(train_x)       # streamed, exact mean/variance
vec = nn.preprocessing.TextVectorization(max_tokens=20_000, output_sequence_length=64).adapt(texts)
model = nn.Sequential(norm, nn.Linear(8, 1))
ids = vec(["the movie was great", "boring"])                  # (2, 64) int64
```

* **Numeric:** `Normalization` (also `invert=True`), `Rescaling`, `Discretization` (quantile `adapt`),
  `CategoryEncoding`.
* **Lookup and text:**
  * `Hashing`: stable across processes and salted, built on SplitMix64 for integers and keyed
    BLAKE2b for strings.
  * `StringLookup` and `IntegerLookup`: support mask and OOV buckets, `invert`, and multi-hot, count
    and tf-idf outputs.
  * `TextVectorization`: standardize, split, n-grams, then `int` / `multi_hot` / `count` / `tf_idf`
    output, with `output_sequence_length` or `ragged=True`.
  * The vocabularies of these layers round-trip through `get_config()` / `from_config()`.
* **Image** (`(N, C, H, W)` or `(C, H, W)`): `Resizing`, `CenterCrop`, `RandomFlip`, `RandomCrop`,
  `RandomTranslation`, `RandomRotation`, `RandomZoom`, `RandomContrast`, `RandomBrightness`.
  Random layers act only in training mode.

In the benchmark, `TextVectorization` learns its vocabulary at about 107k documents/s and
vectorizes about 70k documents/s (documents of about 22 words).

## Input pipelines

`ax.data.Pipeline` is a lazily evaluated, re-iterable input pipeline:

```python
from axyvora.data import AUTOTUNE, Pipeline

ds = (Pipeline.from_tensor_slices((x, y))
      .shuffle(10_000, seed=0)
      .map(augment, num_parallel_calls=AUTOTUNE)     # worker threads, order kept
      .batch(128)
      .prefetch(AUTOTUNE))                           # produced on a background thread
for xb, yb in ds:
    ...
```

**Sources.** `from_tensor_slices`, `from_tensors`, `from_generator`, `from_dataset` (an existing
`Dataset`), `range` and `zip`.

**Transformations.**

* **Element-wise:** `map` (threads, ordered or not), `filter`, `enumerate`, `apply`.
* **Order and length:** `shuffle` (seeded, reshuffled each pass), `repeat`, `take`, `skip`, `shard`,
  `concatenate`, `interleave`.
* **Batching:** `batch`, `padded_batch`, `ragged_batch`, `unbatch`.
* **Performance:** `prefetch`, and `cache` (in memory, or on disk as `.npz` chunks with no pickle).
  A `cache` pass that stops early is discarded, so it never replays half an epoch.

Errors raised in worker threads reach the consumer. `cardinality()` is known where it can be.

**Throughput** (measured in the feature benchmark):

* `from_tensor_slices(...).batch(...)` slices whole batches at once: 0.54 ms per epoch of
  20,000 × 32 rows, against 3.3 ms for `DataLoader`.
* With threads, `map` overlaps I/O: 8 threads gave 8.0× the throughput of the serial map for work
  that waits 2 ms per item.
* For CPU-bound NumPy work, threads help only where NumPy releases the GIL: 1.2× for 4 threads on
  128×128 SVDs. Use `DataLoader(num_workers=...)` (processes) for heavy Python transforms.

## Where to go next

* Graph optimisation, memory scheduling and profiling: [Compiler, profiling & GPU](compiler-and-gpu.md).
* Sharded checkpoints, tensor and pipeline parallelism: [Distributed training](distributed-and-recommenders.md).
* Live dashboard and experiment tracking: [Data pipelines & MLOps](data-and-mlops.md).
* JavaScript and ONNX deployment: [Deployment](deployment.md).
* Custom C++ operators: [Extending Axyvora](extending.md).
* What is done and what is not: the [feature tracker](feature-tracker.md).
