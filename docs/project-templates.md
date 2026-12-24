# Project templates

`axyvora init` starts a new project on Axyvora with the parts every project needs from day one:
a package under `src/`, tests that check the project actually works, a `ruff` configuration, a
GitHub Actions workflow and a README with a diagram of the pipeline. The templates come from the
[`scaffold`](https://github.com/Axyvora-Compute-Labs/Axyvora-ML/blob/main/src/axyvora/scaffold.py) facet.

```bash
axyvora init --list                              # the templates
axyvora init my-classifier                       # the default template: classifier
axyvora init my-assistant --template llm
axyvora init my-search --template rag
axyvora init my-ops --template extension --name acme-ops
axyvora init my-desk --template hft
axyvora init my-sensor --template edge
```

Or from Python: `ax.scaffold.create("rag", "my-search")`.

| Template | You get | Its tests check |
|---|---|---|
| `classifier` | data loading, a model, training with early stopping, `.axm` export, a prediction command, `axyvora serve` | the model beats chance by a wide margin, exports, and the exported file predicts |
| `llm` | a byte-level LLaMA-style model, pretraining, a LoRA adapter, serving base and adapter in one `LLMEngine` batch | losses fall, the adapter changes the style, the engine matches `generate` token for token |
| `rag` | a knowledge base over a folder of Markdown or text, hybrid BM25 + dense retrieval, cited answers, a CLI | recall@3 = 1.0 on labelled questions, answers cite their sources |
| `extension` | a custom op with a backward and an ONNX lowering, an `axyvora` subcommand, all three entry points | `opcheck` passes every check, the op trains inside a model and exports, the plugin wiring resolves |
| `hft` | order-book features, labels, purged walk-forward validation of an MLP, a backtest with spread and latency, a live replay loop through `FastPredictor` and `RiskGate` | features are causal; the model beats the majority baseline out of sample with a signal and finds no edge without one; position limits hold |
| `edge` | synthetic accelerometer windows, a small MLP, int8 C99 firmware for a Cortex-M4F budget, a host test, a `.axfw` bundle | accuracy above 90%; int8 within 2 points of float; the firmware fits; the C output matches NumPy (when a C compiler is present) |

## What happens

```mermaid
flowchart LR
    init["axyvora init my-search<br/>--template rag"] --> files["my-search/<br/>pyproject.toml, src/, tests/,<br/>.github/workflows/ci.yml, README.md"]
    files --> install["pip install (Axyvora's release)<br/>pip install -e .[dev]"]
    install --> tests["pytest -q<br/>ruff check ."]
    tests --> push["git push"]
    push --> ci["the project's own CI<br/>Python 3.10 and 3.13"]
```

```text
my-search/
├── .github/workflows/ci.yml     ruff + pytest on every push and pull request
├── .gitignore
├── README.md                    quick start, layout, next steps, a Mermaid diagram
├── pyproject.toml               depends on axyvora-ml, console scripts, pytest and ruff config
├── knowledge/                   (rag only) placeholder documents to replace
├── src/my_search/               the package
└── tests/                       checks that the project works
```

The project name becomes the distribution name (`my-search`) and, with dashes turned into
underscores, the import name (`my_search`). `--name` sets it explicitly; names that would shadow
a standard-library module or Python keyword, or that belong to Axyvora or one of its dependencies
(`numpy`, `pytest`), are refused. The target directory must be new or
empty unless you pass `--force`.

Generated projects depend on `axyvora-ml`, which is not on PyPI: their README and CI workflow install
the matching GitHub release first, then the project (`pip install -e ".[dev]"`). An Axyvora that is
already installed, from a release or from a clone, is used as it is.

## Tested like the library

The templates cannot go stale: Axyvora's own test suite (`tests/test_platform.py`) generates every
template, runs the generated project's tests and `ruff check`, and CI repeats this against the built
wheel on Linux, macOS and Windows before anything is published.

## Writing a template

A template is a directory `src/axyvora/_templates/<name>/` plus an entry in `TEMPLATES` in
`src/axyvora/scaffold.py`.

- Every file ends in `.tmpl`, so the template stays inert inside the package (not imported, linted or
  collected as tests). The suffix is removed when the project is written.
- A path component starting with `dot-` becomes `.`: `dot-gitignore` is written as `.gitignore`,
  `dot-github/` as `.github/`.
- These tokens are replaced in paths and file contents:

| Token | Becomes | Example |
|---|---|---|
| `__PROJECT__` | the distribution name | `my-search` |
| `__PACKAGE__` | the import name | `my_search` |
| `__TITLE__` | a human-readable title | `My Search` |
| `__AXYVORA_VERSION__` | the installed Axyvora version | `0.3.0` |
| `__AXYVORA_INSTALL__` | what `pip install` needs for that version | `axyvora-ml @ https://...whl` |

Keep a template's tests fast (seconds, not minutes) and meaningful: they should fail if the project
stops doing its job, not only if it stops importing.
