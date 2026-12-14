# Migrating to 0.2.0

0.2.0 adds `axyvora.numeric` and changes how Axyvora is installed. No existing API was removed or
changed: code written for 0.1.0 runs unchanged, and `import axyvora` loads no new dependency.

## Installing

Releases come from GitHub, not PyPI ([installation.md](installation.md)):

| before | from 0.2.0 |
|---|---|
| `pip install axyvora-ml` | `pip install "axyvora-ml @ git+https://github.com/Axyvora-Compute-Labs/Axyvora-ML.git@v0.2.0"` |
| `pip install "axyvora-ml[fast]"` | `pip install "axyvora-ml[fast] @ git+https://github.com/Axyvora-Compute-Labs/Axyvora-ML.git@v0.2.0"` |
| `axyvora-ml>=0.1` in `requirements.txt` | `axyvora-ml @ git+https://github.com/Axyvora-Compute-Labs/Axyvora-ML.git@v0.2.0` |
| | `brew tap vishwas1234567/tap`, `brew trust --formula vishwas1234567/tap/axyvora-ml`, `brew install axyvora-ml` for the CLI |

The existing extras (`[fast]`, `[onnx]`, `[grpc]`, `[cuda]`, `[dev]`, `[docs]`) are unchanged. The new
ones (`[cpu]`, `[compile]`, `[gpu]`, `[ml]`, `[distributed]`, `[symbolic]`, `[all]`) only add
backends for `axyvora.numeric`. `[cuda]` and `[gpu]` both install CuPy for CUDA 12: `[cuda]` for
the `axyvora` GPU device, `[gpu]` for `axyvora.numeric`, where it also carries a platform marker that
skips macOS.

## Moving NumPy code to `axyvora.numeric`

Nothing has to move: `axyvora.numeric` is opt-in. Where an operation is slow, the same call through
`nx` picks a faster backend when one is installed, and returns NumPy's result type:

```python
import numpy as np
import axyvora.numeric as nx

a, b = np.random.rand(2, 2**20)

# NumPy                                         axyvora.numeric
a * b + np.sin(a) ** 2                          # nx.evaluate("a * b + sin(a) ** 2", a=a, b=b)
np.nanstd(a)                                    # nx.nanstd(a)
np.fft.fft(a)                                   # nx.fft(a)
# a 20-value moving mean (bottleneck.move_mean)  nx.move_mean(a, 20)
```

Things that behave differently from calling the libraries directly:

- **No implicit conversion.** NumPy and CuPy (or JAX) arrays in one call raise `BackendMismatch`.
  Convert explicitly with `nx.to_backend(x, "cupy")`; `copy=False` raises where a copy would be
  needed. NumPy arrays next to Dask arrays are the one exception: they join the Dask graph, as in
  Dask itself.
- **Fallbacks are announced.** When a requested backend is missing or cannot run an operation, NumPy
  runs it and a `NumericFallbackWarning` says why, once per reason. `nx.set_backend(name, strict=True)`
  turns fallbacks into errors, and `nx.last_dispatch()` shows what ran.
- **Moving windows** follow Bottleneck's conventions (`window`, `min_count`, NaN for incomplete
  windows) on every backend, with float32 sums computed in float64 blocks.

## Release workflow (maintainers)

Tags `vX.Y.Z` now produce a GitHub release with the wheel, sdist, `SHA256SUMS` and the Homebrew
formula. PyPI publishing still exists but is off unless the repository variable `PUBLISH_TO_PYPI`
is `"true"`. [RELEASING.md](https://github.com/Axyvora-Compute-Labs/Axyvora-ML/blob/main/RELEASING.md) has
the steps, including connecting the Homebrew tap.
