# Pinned requirements

Lockfiles of tested versions, generated from `pyproject.toml` with uv's universal resolution: one
file for every supported Python (3.9 and newer) and platform, with environment markers where the
versions differ.

| file | contents |
|---|---|
| `core.txt` | NumPy, the one package Axyvora's code needs (for `pip install --no-deps`) |
| `cpu.txt` | `[cpu]`: NumExpr, Bottleneck, Numba, SciPy, psutil |
| `all.txt` | `[all]`: every `axyvora.numeric` extra except the GPU |
| `gpu.txt` | `[gpu]`: CuPy for CUDA 12 (Linux and Windows) |
| `dev.txt` | `[dev]` and `[all]` together: what the `numeric` CI job installs |

Install a pinned environment, then Axyvora without letting pip change the pins:

```bash
pip install -r requirements/all.txt
pip install --no-deps "axyvora-ml @ git+https://github.com/Axyvora-Compute-Labs/Axyvora-ML.git@v0.2.0"
```

From 0.3.0 the default install also brings the CPU extras' packages; these files pin them for an
install made with `--no-deps`, as above. Regenerating with the commands below now pins the default
dependencies in every file; for `core.txt`, compile `numpy>=1.23` alone instead of `pyproject.toml`.

The pins are conservative: one Numba release has to cover every platform, and Numba's last
Intel-Mac release (0.62.1) holds it, with NumPy, below the newest versions. The `numeric` CI job
installs `dev.txt` and runs the tests on it. Regenerate after changing dependencies:

```bash
for f in core: cpu:cpu all:all gpu:gpu; do
  name=${f%%:*}; extra=${f#*:}
  uv pip compile pyproject.toml --universal --python-version 3.9 ${extra:+--extra $extra} \
    --no-header --annotation-style line -o requirements/$name.txt
done
uv pip compile pyproject.toml --universal --python-version 3.9 --extra dev --extra all \
  --no-header --annotation-style line -o requirements/dev.txt
```
