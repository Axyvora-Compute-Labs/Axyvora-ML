# Suites: a curated toolkit for every team

Axyvora ML is one package with 58 facets. A *suite* curates that package for one kind of team,
the way a scientific Python distribution does: which facets the team uses, which optional
packages unlock more of them, which `axyvora init` templates start a project, and which checks
show that a machine is ready. A suite is a map and a checklist. It installs nothing extra and
removes nothing.

```mermaid
flowchart LR
    team(["your team"]) --> pick["axyvora suite show NAME"]
    pick --> env["axyvora suite env NAME<br/>environment.yml / requirements.txt"]
    env --> install["conda env create<br/>or pip install"]
    install --> doctor["axyvora suite doctor NAME<br/>facets, packages, tools"]
    doctor --> init["axyvora init x --template ..."]
    init --> build["build, test, ship"]
```

## The suites

| Suite | For | Facets (highlights) | Extras | Templates |
|---|---|---|---|---|
| `research` | researchers and students | `nn` `optim` `train` `func` `tune` `nas` `explain` `privacy` `distill` `prune` `tracking` | `fast` | `classifier` |
| `production` | ML engineers shipping models behind an API | `deploy` `onnx` `compiler` `serving` `viewer` `hardware` `memory` `quantization` | `grpc` `onnx` | `classifier` |
| `enterprise` | platform and governance teams | `serving` `tracking` `watermark` `privacy` `federated` `energy` `explain` `synthetic` `online` `plugins` `distributed` | `grpc` `onnx` | `classifier` `extension` |
| `hft` | quant researchers, trading-systems engineers | `hft` `timeseries` `online` `deploy` `firmware` `hardware` `tune` | `fast` | `hft` |
| `edge` | embedded engineers | `quantization` `prune` `distill` `nas` `firmware` `onnx` `energy` | none | `edge` |
| `genai` | LLM and retrieval applications | `llm` `finetune` `rag` `vectordb` `multimodal` `serving` `watermark` | `fast` | `llm` `rag` |

`axyvora suite show NAME` prints the full list, with one line per facet.

## Quick start

```python
import axyvora as ax

hft = ax.suite.get("hft")
rows = ax.suite.doctor("hft")                  # Check(kind, name, status, detail) rows
print(ax.suite.report("hft", rows))            # [ok] / [--] optional and missing / [!!] error
environment_yml = ax.suite.environment("research", "conda")
requirements = ax.suite.environment("production", "requirements")
```

```bash
axyvora suite                                        # list the suites
axyvora suite show enterprise
axyvora suite doctor                                 # every suite; exit code 1 if a facet fails to import
axyvora suite env research --format conda -o environment.yml
axyvora suite env production --format requirements --package . -o requirements.txt   # from a checkout
```

`env` names this version's wheel on its GitHub release, with the suite's extras
(`axyvora-ml[grpc,onnx] @ https://github.com/.../axyvora_ml-X.Y.Z-py3-none-any.whl`), so
`pip install -r` on the file installs Axyvora ML and the extras together. `--package` takes a path, a
URL (a mirror or a downloaded wheel), or `axyvora-ml` for an index that has it.

## What each suite is for

### Research

Experiments you can trust and repeat: exact resume, seeded data order, TPE and ASHA search,
one-shot NAS, integrated gradients and PGD robustness, DP-SGD with accounting, and experiment
tracking with a model registry. Start with the [research tools guide](research.md).

### Production

One `.axm` file from training to serving: dynamic shapes, ONNX both ways, graph fusion, an
HTTP/gRPC server with micro-batching, versions, canary splits and API keys, and the 258 kB
`axyvora-runtime` wheel for inference-only hosts. See [Deployment](deployment.md).

### Enterprise

The production suite plus governance. Experiment tracking, a registry and drift detection;
signed lineage records and watermarks; privacy (DP-SGD, secure aggregation in federated
learning); energy and carbon accounting; synthetic data with privacy checks. Plugins let
internal packages add ops and `axyvora` commands without forking. Run `axyvora suite doctor
enterprise` in CI images to catch a missing package before deployment does.

### High-frequency trading

Order books, causal microstructure features, purged walk-forward validation, a backtest that
pays the spread and latency, allocation-free inference with tail-latency measurement, and a
pre-trade risk gate. Models compile to C with the firmware tools when microseconds matter. See the
[HFT toolkit](hft.md).

### Edge

Make a model small (int8, pruning, distillation, constrained NAS), then compile it to C99 for a
microcontroller with memory budgets, host verification and signed OTA bundles. See
[Firmware](firmware.md).

### Generative AI

Decoder LMs that load Hugging Face checkpoints, LoRA, a batching LLM engine with paged KV cache and
multi-LoRA, and RAG with hybrid retrieval and citations. See [LLMs](llm.md).

## Doctor checks

| Kind | `ok` | `missing` | `error` |
|---|---|---|---|
| facet | imports | | fails to import (in the runtime wheel: not shipped there) |
| package | an extra's module is importable | not installed: the suite works with less | |
| tool | the executable is on `PATH` (`cc` also accepts `gcc` or `clang`) | not found | |

`axyvora suite doctor` exits with 1 only for errors, so it can gate a CI job or a container build.

## Adding a suite

Suites live in `src/axyvora/suite.py` as `Suite(...)` entries. `tests/test_suite.py` checks that
every facet, template, extra and guide a suite names exists, and that every project template
belongs to at least one suite.
