# Getting started

## Install

Axyvora ML is installed from its GitHub releases (it is not on PyPI); NumPy is the only dependency:

```bash
pip install "https://github.com/vishwas1234567/Axyvora-ML/releases/download/v0.3.0/axyvora_ml-0.3.0-py3-none-any.whl"
pip install "axyvora-ml[fast]"     # optional, once installed: SciPy accelerates the exact erf used by GELU
```

[INSTALL.md](https://github.com/vishwas1234567/Axyvora-ML/blob/main/INSTALL.md) goes through it step by
step, including Jupyter notebooks; [installation.md](installation.md) covers every method.

Check the installation:

```bash
axyvora info
```

## Tensors

```python
import axyvora as ax

a = ax.tensor([[1.0, 2.0], [3.0, 4.0]])     # float32 by default
b = ax.ones(2, 2)
c = a @ b + 1                                # operators broadcast like NumPy
print(c.shape, c.dtype)                      # (2, 2) float32
print(c.numpy())                             # zero-copy view of the data on CPU
```

Tensors interoperate with NumPy: `np.asarray(t)` works, `ax.tensor(np_array)` copies, `ax.from_numpy(arr)`
shares memory, and mixing a NumPy array into a tensor expression yields a tensor.

## Automatic differentiation

```python
x = ax.tensor([1.0, 2.0, 3.0], requires_grad=True)
y = (x ** 2).sum()
y.backward()
print(x.grad)          # tensor([2., 4., 6.])

with ax.no_grad():     # disable graph recording (inference)
    z = x * 2
```

Functional style: `ax.grad(f)(x)` returns the gradient of a scalar function without touching `.grad`.

## Your first model

```python
import axyvora as ax
import axyvora.nn as nn
import axyvora.nn.functional as F
from axyvora.data import DataLoader, TensorDataset, datasets

x, y = datasets.make_moons(1000, noise=0.1, seed=0)
loader = DataLoader(TensorDataset(x, y), batch_size=64, shuffle=True)

model = nn.Sequential(nn.Linear(2, 64), nn.ReLU(), nn.Linear(64, 2))
opt = ax.optim.Adam(model.parameters(), lr=1e-2)

for epoch in range(20):
    for xb, yb in loader:
        loss = F.cross_entropy(model(xb), yb)
        opt.zero_grad()
        loss.backward()
        opt.step()

model.eval()
with ax.no_grad():
    acc = (model(ax.tensor(x)).argmax(-1).numpy() == y).mean()
print(f"accuracy {acc:.3f}")
```

## Save and load

```python
ax.save(model.state_dict(), "model.axw")             # safe (no pickle), atomic write
model.load_state_dict(ax.load("model.axw"))

ax.save_safetensors(model.state_dict(), "model.safetensors")   # Hugging Face compatible
```

## Start a project

`axyvora init` writes a complete project, with a package, tests that check it works, a GitHub
Actions workflow and a README, from one of six templates:

```bash
axyvora init my-classifier                    # train, export and serve a classifier
cd my-classifier
python -m pip install --upgrade pip           # pip install -e needs pip 21.3 or newer
pip install -e ".[dev]"
python -m my_classifier.train --epochs 60     # writes artifacts/model.axm
axyvora serve my-classifier=artifacts/model.axm
pytest -q
```

`axyvora init --list` shows the other templates (`llm`, `rag`, `extension`, `hft`, `edge`); see
[Project templates](project-templates.md).

## Next steps

* [Function transforms](function-transforms.md) for JAX-style programming.
* [Training](training.md) for the `Trainer`, schedulers and data utilities.
* [Deployment](deployment.md) to export and serve models.
* [Extending Axyvora](extending.md) to add your own operators and plugins.
