# Upgrading

## From 0.3 to 0.4

Models exported by 0.2 and 0.3 load and give the same outputs, and no public name or parameter was removed
(`tests/test_compat_models.py`, `tests/test_api_compat.py`). Many fixes in 0.4 change results that were wrong:
the [changelog](https://github.com/Axyvora-Compute-Labs/Axyvora-ML/blob/main/CHANGELOG.md) lists them. These are the
changes that can stop a program or make its results differ:

| If you ... | in 0.4 | what to do |
|---|---|---|
| load `.axm` files that contain your own operators | a file can no longer import a module by naming it | import your module first, ship it as an `axyvora.ops` [plugin](extending.md), or set `AXYVORA_OP_MODULES=my_ops` |
| test the exit code of `axyvora` commands | errors exit with 2 instead of 1 | test for "not 0" |
| run `axyvora serve` with an empty key file or variable | it does not start | put a key in, or drop the option |
| serve under heavy load | at most 1,024 requests wait per model and 2,048 connections are open; more get 503 | raise `--max-queue` and `--max-connections`, or let clients retry after `Retry-After` |
| serve a model whose rows depend on each other | its requests run one by one, not in batches | nothing: in batches the answers were wrong |
| export with fewer `output_names` than outputs | no output is dropped; the others are named `output_<i>` | name them all, or select by position |
| compare metrics with earlier ones | `r2_score` and `explained_variance_score` average over outputs, and macro averages leave out classes that never occur, as in scikit-learn | recompute the earlier values |
| monitor drift | missing values count, and a high PSI alone is no longer drift in a small sample | review your thresholds |
| embed text that is not plain English with `HashingEmbedder` | it is split differently (before, nothing was found in most scripts) | compute the stored vectors again |
| add to a `VectorStore` | NaN, repeated ids and lengths that do not match are errors | clean the data first |
| use `dp_noise` in federated training | it needs `dp_clip`, and `fedavg` or `fedprox` | set both; without a clip it gave no privacy |
| train `rl.PPO` where episodes have a time limit | results differ: the last state is valued correctly | nothing |
| look up embeddings with negative ids | `IndexError` (400 from the server); they used to take rows from the end of the table | map missing ids to a real row, such as `padding_idx` |
| run collectives that differ between ranks | `DistributedError`; it used to mix up or misread the data | make the same calls, with the same shapes and types, on every rank |
| reuse a process group after a collective failed | `DistributedError` | restart the job, or destroy the group and create it again on every rank |
| train with `DistributedDataParallel` and unused parameters | their `grad` stays `None`, as without it | nothing |
| run `axyvora bundle create --force` | it replaces the bundle instead of adding to it | use one folder per bundle |

## From 0.1 to 0.2

0.2.0 adds `axyvora.numeric` and changes how Axyvora is installed. No existing API was removed or
changed: code written for 0.1.0 runs unchanged, and `import axyvora` loads no new dependency.

### Installing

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

### Moving NumPy code to `axyvora.numeric`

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

### Release workflow (maintainers)

Tags `vX.Y.Z` now produce a GitHub release with the wheel, sdist, `SHA256SUMS` and the Homebrew
formula. PyPI publishing still exists but is off unless the repository variable `PUBLISH_TO_PYPI`
is `"true"`. [RELEASING.md](https://github.com/Axyvora-Compute-Labs/Axyvora-ML/blob/main/RELEASING.md) has
the steps, including connecting the Homebrew tap.
