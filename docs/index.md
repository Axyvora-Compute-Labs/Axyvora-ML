# Axyvora ML documentation

Axyvora ML is a NumPy-native deep learning framework: PyTorch-style tensors and modules, JAX-style
composable function transforms, a graph exporter with a production inference runtime and HTTP model
server, and classical machine learning — with NumPy as the only required dependency.

## Guides

| Guide | Contents |
|---|---|
| [Getting started](getting-started.md) | install, tensors, autograd, your first model |
| [Tensors & autograd](tensors-and-autograd.md) | dtype rules, broadcasting, indexing, in-place safety, hooks, custom ops, higher-order gradients |
| [Function transforms](function-transforms.md) | `grad`, `vmap`, `jit`, `jvp`, `hessian`, pytrees, PRNG keys, functional optimizers |
| [Neural networks](neural-networks.md) | `nn.Module`, layer catalogue, losses, initialisation, loading PyTorch weights |
| [Training](training.md) | optimizers, schedulers, `Trainer`, callbacks, data loading, datasets, tokenizers, metrics, checkpoints |
| [Deployment](deployment.md) | export, dynamic shapes, `.axm` format, `InferenceSession`, quantization, HTTP serving, Docker, monitoring |
| [Classical ML](classical-ml.md) | scikit-learn style estimators |
| [Performance](performance.md) | benchmarks, profiling, tuning |
| [Architecture](architecture.md) | how the engine, tracer and runtime work; adding a new op |
| [Coming from PyTorch / JAX](coming-from-pytorch.md) | API differences |
| [Roadmap](roadmap.md) | what is next |

## Where to start

* New to the project? Run the examples: `python examples/run_all.py --skip-slow`.
* Want to deploy a model? Read [Deployment](deployment.md).
* Want to contribute? See `CONTRIBUTING.md` and [Architecture](architecture.md).
