# Extending Axyvora

Axyvora grows in two directions. **From the outside**, any installed package can add operators,
`axyvora` subcommands and extensions through Python entry points, without changing Axyvora. **From
the inside**, a new subpackage (a *facet*) is added with one command and kept complete by contract
tests. This guide covers both.

```mermaid
flowchart LR
    subgraph outside["From the outside: your package"]
        op["custom operators<br/>axyvora.library"]
        cli["CLI commands"]
        ext["extensions"]
    end
    subgraph inside["From the inside: Axyvora itself"]
        facet["a new facet<br/>tools/new_facet.py"]
        template["a new project template<br/>axyvora init"]
    end
    op -- "entry point axyvora.ops" --> ax(("Axyvora"))
    cli -- "entry point axyvora.cli" --> ax
    ext -- "entry point axyvora.plugins" --> ax
    facet --> ax
    template --> ax
```

The fastest start for an external package is a template that already has all of this wired up and
tested:

```bash
axyvora init my-ops --template extension
cd my-ops && pip install -e ".[dev]" && pytest -q && axyvora my-ops
```

## Custom operators

`axyvora.library.custom_op` turns array code into a real primitive: autograd records it, `ax.jit`
and `ax.export` keep it as one graph node, the compiler and the model viewer see it by name, and
`InferenceSession` runs it.

```python
import numpy as np
import axyvora as ax

@ax.library.custom_op("mylib::bias_gelu")
def bias_gelu(x: np.ndarray, b: np.ndarray, *, scale: float = 1.0) -> np.ndarray:
    h = x + b
    return (scale * 0.5 * h * (1 + np.tanh(0.7978845608 * (h + 0.044715 * h ** 3)))).astype(x.dtype)

@bias_gelu.register_backward
def _(ctx, g):                                   # tensor ops, so the gradient is differentiable too
    x, b = ctx.inputs
    h = x + b
    t = ax.tanh(0.7978845608 * (h + 0.044715 * h ** 3))
    dh = ctx.attrs["scale"] * (0.5 * (1 + t) + 0.5 * h * (1 - t * t) * 0.7978845608 * (1 + 3 * 0.044715 * h * h))
    gh = g * dh
    return gh, gh.reshape((-1, gh.shape[-1])).sum(axis=0)

ax.library.opcheck(bias_gelu, np.random.randn(4, 8).astype(np.float32), np.zeros(8, np.float32), scale=1.5)
```

`opcheck` runs every check a primitive must pass:

| Check | What it verifies |
|---|---|
| `forward` | returns an array, deterministically |
| `attrs` | keyword attributes are JSON-serialisable (needed for export) |
| `gradients` | the backward matches central finite differences in float64 |
| `jit` | `ax.jit` reproduces the eager result |
| `export` | a saved and reloaded `.axm` reproduces it under `InferenceSession` |
| `onnx` | ONNX export succeeds; with a lowering and `onnxruntime` installed, ONNX Runtime reproduces it |

Without a lowering, an op exports to ONNX as a node in a custom domain named after the part before
`::` (`mylib`), for runtimes that register a kernel for it. `@op.register_onnx` lowers it to
standard operators instead, so any ONNX runtime can run it. The `extension` template has a complete
lowering.

### C++ operators

`ax.library.cpp_op(name, source)` compiles C++ kernels into such an op. It needs `c++`, `clang++` or `g++` (or
`$CXX`), and no Python headers or pybind11. The kernels see contiguous buffers of `scalar_t`, which is built once
as `float` and once as `double`:

```python
swish = ax.library.cpp_op("mylib::swish", """
    void forward(const scalar_t* x, scalar_t* y, int64_t n) {
        for (int64_t i = 0; i < n; ++i) y[i] = x[i] / (1 + std::exp(-x[i]));
    }
    void backward(const scalar_t* x, const scalar_t* y, const scalar_t* g, scalar_t* dx, int64_t n) {
        for (int64_t i = 0; i < n; ++i) {
            scalar_t s = 1 / (1 + std::exp(-x[i]));
            dx[i] = g[i] * (s + x[i] * s * (1 - s));
        }
    }""")
x = ax.randn(4, 8)
ax.library.opcheck(swish, x)     # float64 finite differences, ax.jit, .axm round trip, ONNX export
```

**Kinds of kernel.**

* `kind="elementwise"` (the default): the inputs are broadcast together, and gradients of broadcast
  inputs are summed back to their shapes.
* `kind="rows"`: the kernels get `rows, cols`, for softmax- or norm-like ops.
* `inputs=k`: the number of inputs.
* `attrs=("alpha",)` or `{"alpha": 1.0}`: named numeric attributes, passed as trailing `double`
  arguments.

**Build and cache.** The library is cached under `$AXYVORA_CACHE_DIR/cpp_ops` (default
`~/.cache/axyvora`), keyed by the source, compiler and flags. The first build took 1.4 s here; a
later import loads it from the cache in about 1 ms. `flags=("-march=native",)` passes compiler
flags. The tests run on CI with GCC on Linux, Apple clang on macOS and MinGW-w64 GCC on Windows.
With MinGW, the library links the C++ runtime statically, so Python can load it without MinGW's
DLLs on `PATH`. MSVC's `cl` is not supported, because the build passes GCC-style flags; clang
targeting MSVC has not been tested.

**Constraints.**

* Kernels run in-process on CPU arrays with the GIL released, so an out-of-bounds write crashes
  Python.
* Gradients are first order: they are treated as constants in higher-order derivatives, and a
  warning says so.
* Export works like any custom op: import the definition before `load_model`.

**Speed.** On 1M float32 swish values, the C++ kernel took 2.96 ms, against 3.35 ms for the same
NumPy expression and 2.6 ms for the built-in `nn.functional.silu`. C++ is for ops Axyvora does not
have, or for fusing several NumPy passes; a single elementwise built-in is not a speed win.

## Plugins

A plugin is any installed distribution that declares entry points in one of three groups. The
[`plugins`](https://github.com/Axyvora-Compute-Labs/Axyvora-ML/blob/main/src/axyvora/plugins.py) facet reads them.

| Group | The entry point names | Loaded |
|---|---|---|
| `axyvora.ops` | a module that defines custom ops | when a model uses an op that is not registered yet |
| `axyvora.cli` | `configure(parser) -> handler` | when the `axyvora` command starts |
| `axyvora.plugins` | a module, or a callable called once | when you call `axyvora.plugins.load()` |

```toml
# pyproject.toml of your package
[project.entry-points."axyvora.ops"]
my-ops = "my_ops.ops"

[project.entry-points."axyvora.cli"]
my-ops = "my_ops.cli:configure"          # adds `axyvora my-ops`

[project.entry-points."axyvora.plugins"]
my-ops = "my_ops:register"
```

A CLI plugin receives the parser of its own subcommand, adds arguments and returns the function
that runs it. The first line of the function's docstring becomes the command's help text:

```python
def configure(parser):
    """Check my-ops' operators: forward, gradients, jit, export and ONNX."""
    parser.add_argument("--seed", type=int, default=0)
    return run          # run(args) -> exit code
```

Models stay portable: a model that uses `my_ops::bias_gelu` loads on any machine where `my-ops` is
installed, because model loading imports the `axyvora.ops` entry points when it meets an op it does
not know.

A model file cannot make Axyvora import anything else, because importing a module runs its code. For operators
that are not in a plugin, import their module before loading the model. Command-line tools (`axyvora serve`,
`predict`, `view`) take the module's name from an environment variable: `AXYVORA_OP_MODULES=my_ops`.

```mermaid
sequenceDiagram
    participant U as user
    participant L as ax.load_model
    participant G as graph loader
    participant P as plugins
    participant M as my_ops.ops
    U->>L: load_model("model.axm")
    L->>G: resolve "my_ops::bias_gelu"
    G->>G: not in the op registry
    G->>P: load the axyvora.ops entry points
    P->>M: import my_ops.ops
    M-->>G: the op registers itself
    G-->>U: InferenceSession, ready to run
```

Plugins can never break Axyvora: `import axyvora` loads none of them, and one that fails to import
is reported as a `PluginWarning` (and in `axyvora.plugins.errors()`) and skipped. A CLI plugin may
not replace a built-in command. `axyvora info --facets` lists every plugin it finds.

Plugins are ordinary Python code that runs with your permissions, so install them only from sources
you trust, as with any package.

## Adding a facet to Axyvora

A facet is a subpackage with one area of responsibility. The manifest,
[`src/axyvora/_facets.py`](https://github.com/Axyvora-Compute-Labs/Axyvora-ML/blob/main/src/axyvora/_facets.py),
declares each one once, and everything else reads it: the lazy loader, the runtime wheel builder,
`axyvora info --facets` and the contract tests.

```bash
python tools/new_facet.py anomaly --area paradigms --summary "anomaly detection: isolation forests and scores"
```

```mermaid
flowchart LR
    tool["tools/new_facet.py"] --> mod["src/axyvora/anomaly.py<br/>docstring, __all__, first function"]
    tool --> test["tests/test_anomaly.py"]
    tool --> guide["docs/anomaly.md<br/>+ mkdocs.yml nav"]
    tool --> manifest["_facets.py entry"]
    tool --> init["TYPE_CHECKING import<br/>editor autocompletion"]
    tool --> api["gen_api_reference.py<br/>+ API_REFERENCE.md"]
    manifest --> contract{"tests/test_facets.py"}
    mod --> contract
    test --> contract
    guide --> contract
    api --> contract
    contract -- passes --> done(["replace the placeholders"])
```

Then add the facet to the Capabilities table in the README and run the contract tests:

```bash
pytest tests/test_facets.py tests/test_readme.py tests/test_anomaly.py
```

The contract tests name exactly what is missing when something is: a facet without a guide, a
public module that is not in the manifest, a name in `__all__` that does not exist, a facet no test
imports, or a runtime flag that disagrees with the wheel.

### Conventions

- **Areas.** `core`, `modeling`, `research`, `paradigms`, `llm`, `domains`, `deploy`, `systems`, `mlops`, `platform`.
- **Public API.** A module docstring with a short example, `__all__`, and docstrings on public names.
  `API_REFERENCE.md` is generated from `__all__` (`python tools/gen_api_reference.py`).
- **Dependencies.** NumPy only. Import optional packages inside the functions that need them, and
  list them in the facet's `optional=(("module", "what it enables"),)`.
- **Runtime wheel.** Pass `--runtime` only for code that inference needs; training-only facets stay
  out of `axyvora-runtime`.
- **Tests.** Numerical checks against a reference (finite differences, PyTorch, SciPy, a closed form),
  not only smoke tests. Long tests get `@pytest.mark.slow`.
- **Honest limits.** The guide says what the facet does not do, and measured results go in
  `BENCHMARKS.md`, including the ones that did not help.

## Adding a project template

Templates live in `src/axyvora/_templates/<name>/` and are registered in `TEMPLATES` in
[`scaffold.py`](https://github.com/Axyvora-Compute-Labs/Axyvora-ML/blob/main/src/axyvora/scaffold.py). Every
file ends in `.tmpl`, and `dot-` stands for a leading dot. See [Project templates](project-templates.md)
for the token rules. `tests/test_platform.py` generates every registered template and runs its test
suite and `ruff`, so a new template is tested as soon as it is registered.

## Adding a primitive to the core

Built-in primitives are `Function` subclasses in `src/axyvora/ops/`; the steps (forward, backward,
`gradcheck`, `gradgradcheck`, a PyTorch parity test, an ONNX translator) are in
[Architecture](architecture.md#adding-a-new-primitive).
