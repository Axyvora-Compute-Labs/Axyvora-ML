# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org).

## [Unreleased]

## [0.4.0] - 2026-12-30

This release adds quantum machine learning, verified and offline installation and model audits, and is the result
of testing every part of 0.3.0 the way production uses it: hostile files and requests, concurrency, interrupted
runs, repeated installs. Several entries under Fixed are wrong results that came without an error, so please read
that list before upgrading.

### Security

- **Model files cannot run code any more.** Three ways are closed: an operation named after an importable module
  made `load_model` import that module (names now only reach Axyvora's own modules, installed `axyvora.ops`
  plugins and modules listed in `AXYVORA_OP_MODULES`); names in a model file could end a comment in the source that
  `axyvora decompile` writes and continue as code; and damaged or malicious `.axm` and safetensors files are
  refused with a clear `ValueError`, without using large amounts of time or memory.
- **`axyvora serve` refuses to start with a key file or variable that contains no key.** It used to serve without
  authentication.
- **`axyvora view` and `axyvora dashboard` answer only requests made for this machine.** Another web page open in the
  browser could read the model or the runs through a name of its own (DNS rebinding), or replace the model shown.
- **`firmware.verify_bundle` refuses bundles that other tools would unpack differently**: repeated entries, names
  with folders, damaged or oversized entries. Bundles are written completely or not at all.
- **ONNX Runtime's telemetry is off wherever Axyvora uses ONNX Runtime.** The default install includes it, and its
  official builds send usage events to Microsoft unless `ORT_DISABLE_TELEMETRY=1` is set before the import. For
  your own `import onnxruntime`, set it yourself (`docs/enterprise.md`).

### Added

- **Quantum machine learning (`axyvora.quantum`).** Parameterised circuits simulated exactly on the CPU, as one
  differentiable operation: adjoint gradients, higher derivatives by exact shift rules, `jit`, `vmap`, `.axm`
  export, ONNX (noiseless, up to 12 qubits) and the model server. `VariationalLayer` and `QuantumLayer` mix
  circuits with classical layers; `vqe`, `qaoa`, a quantum natural gradient and `QuantumKernelClassifier`;
  finite shots, noise models and zero-noise extrapolation; OpenQASM 2 and 3 export and OpenQASM 2 import;
  `axyvora quantum draw` and `run`. The simulator is checked against brute-force matrices and Qiskit, and
  gradients against PennyLane 0.45.1: a value with its gradient is 5 to 18 times faster than on the faster of its
  simulators for most sizes from 4 to 20 qubits, and 28 times for a batch of 32 at 4 qubits (one circuit, one laptop). No quantum hardware was tested, and simulation gives no quantum speed-up.
- **Classical ML for real tables** (`axyvora.ml`): `HistGradientBoostingClassifier` and `HistGradientBoostingRegressor`
  (missing values, sample weights, quantiles, early stopping; 16 times faster than `GradientBoostingRegressor` on 40,000
  rows, 3 times slower than scikit-learn's compiled one), `SimpleImputer`, `RobustScaler`, `ColumnTransformer` and
  `Pipeline.fit_transform`; `GaussianMixture`, `IsolationForest`, `GaussianProcessRegressor`, `IsotonicRegression`.
- **Predictions with guarantees**: `ConformalRegressor` and `ConformalClassifier` give intervals and sets of classes
  with a promised coverage around any model, `CalibratedClassifier` repairs probabilities, and
  `metrics.calibration_error` and `metrics.brier_score` measure them.
- **Quantum time evolution and analysis**: `library.trotter`, `entanglement_entropy`, `reduced_density_matrix`,
  `fidelity`, `purity`, `classical_shadow`, and `gradient_variance` to find barren plateaus before training.
- **Verified and offline installs (`axyvora.supplychain`).** Release installers `install.sh` (bash 3.2
  and later, macOS and Linux) and `install.ps1` (Windows PowerShell 5.1 and PowerShell 7) create a
  virtual environment, check the wheel against the release's `SHA256SUMS` (and, with
  `--verify-attestation`, GitHub's build provenance), install with wheels only, remove a conflicting
  `axyvora-runtime`/`axyvora-ml`, and check the result; `--base-url` takes a mirror or a file share.
  `axyvora bundle create` collects a release and every dependency as wheels for any supported Python
  and platform (another machine's through uv), pinned by SHA-256 in `requirements.lock`, with
  `SHA256SUMS`, a CycloneDX SBOM and the installers; `install.sh --offline` installs it with
  `pip --no-index --require-hashes`. `axyvora bundle verify` names any changed, missing or unlisted
  file. `axyvora sbom` writes a CycloneDX 1.5 SBOM (valid against the specification's schema) of an
  environment or a bundle. Releases now carry the installers, listed in `SHA256SUMS` and attested.
- **Model audit (`axyvora.audit`).** `axyvora audit MODEL` gives exact statistics of every parameter tensor
  (streamed in float64: 124M parameters with GPT-2-small shapes take 2-2.7 s and 135 MiB), per-module
  totals and findings: NaN/Inf, dead units, all-zero matrices, extreme values, high int8 quantization
  error and tied weights; `--diff OTHER` compares two versions tensor by tensor, `--html` writes a
  self-contained parameter explorer (histograms, weight heatmaps, a sortable table, light and dark),
  and `--fail-on critical` makes it a release gate. `axyvora decompile` turns an `.axm` or `.onnx`
  model into `model.py`, an `nn.Module` listing every operation of the exported graph with its shape,
  checked to compute exactly what the file computes (dynamic sizes included) and trainable;
  `axyvora compile` exports it back, with the same parameter names.
- **`docs/enterprise.md`**: procedures for managed and air-gapped machines and internal mirrors, the
  supported platforms, every network connection Axyvora can make, and where it writes.
- **Three use cases for public-sector and regulated work** (`python -m axyvora.usecases`, now six):
  `benefits_triage` routes benefit claims to review with a fairness-checked model (gaps in unneeded
  reviews and in caught issues between groups, no protected attribute or proxy among the inputs,
  reasons checked by a deletion test; the model can only fast-track or review, never deny);
  `network_intrusion` pairs a classifier for known attacks with an autoencoder that catches an attack
  family held out of training, at a false-alarm budget; `federated_agencies` trains one model across
  agencies that keep their records, with secure aggregation, a trimmed mean against a corrupted
  agency, a membership-inference test, and DP-FedAvg's privacy cost measured and reported.
- **Model cards and an audit trail for every use case.** Each run records the files it ships with
  their SHA-256, audits the parameters of each shipped model as a gate (`axyvora.audit`), keeps a
  manifest (versions, platform, seeds) and writes a model card: intended use, out-of-scope uses, data,
  every gate with its evidence, limitations, artifacts. `--card FILE` for one use case;
  `python -m axyvora.usecases --out DIR` writes `<name>.card.md` for each. New `Report` methods:
  `describe`, `seed`, `artifact`, `audit`, `manifest`, `model_card`.
- **Reproducible model files.** With `SOURCE_DATE_EPOCH` set, `.axm` exports and `.axfw` firmware
  bundles record that time instead of the clock, so the same weights give a byte-identical file that
  can be checked against a recorded SHA-256. Unset, nothing changes.

- **Upgrades are tested against earlier releases.** Models exported by 0.2.0 and 0.3.0
  (`tests/data/compat/`: an MLP, a CNN with batch norm, a Transformer encoder layer, an LSTM and
  token embeddings) must load and give the outputs those releases computed, plain, optimized and
  after being saved again; and every public name of 0.3.0 (1,084 in 74 modules) must stay public
  with compatible parameters (`tests/test_api_compat.py`). `tools/make_compat_fixtures.py` and
  `tools/api_snapshot.py` record each new release (`RELEASING.md`, step 5).
- **CI runs on more processors:** the test suite and the wheel installers on Linux on ARM (AWS
  Graviton, Ampere, and Docker on Apple-silicon Macs), Intel Macs and Windows on ARM, and every
  `axyvora.numeric` backend on Linux on ARM.
- `benchmarks/run_benchmarks.py --only startup/import` measures start-up time.

- **Installers that can be run again at any time.** `install.sh` and `install.ps1` check the download or the bundle
  before they change anything, remove a half-made environment, add a missing pip, repair an Axyvora ML that lost
  files, find a newer Python when the default one is too old, and never touch a folder that holds other files.
- **Limits against overload in the model server**, on by default: `--max-queue` and `--max-connections` (503 with
  `Retry-After`), time limits for slow clients (408), a memory budget for request bodies; `max_queue`,
  `max_connections` and `drain_timeout_s` in `ModelServer`. `SIGTERM` and Ctrl-C let the requests in flight finish.
- `axyvora predict` takes models with several inputs (a JSON object by input name).

### Changed

- **`import axyvora` is 2.8 times faster:** 303 to 109 ms with the default install (Apple M2 in Low
  Power Mode, Python itself 35 ms more; median of 8 interleaved rounds of `benchmarks/compare.py --ab`,
  every round faster). SciPy's `erf` is loaded the first time a float64 `erf` or exact GELU
  needs it instead of with the package: importing `scipy.special` took 0.2 s, more than the rest of
  `import axyvora`. Results are unchanged.
- **Subpackages load their optional libraries on first use.** `import axyvora.numeric` took 460 ms
  from a fresh interpreter, because the Numba backend's kernels imported Numba (with llvmlite and
  PyYAML) even when another backend runs: 123 ms now (3.7x, same measurement as above).
  `axyvora.sparse` and `axyvora.gnn` import SciPy when a sparse product
  first needs it. Tests fail when `import axyvora`, or importing any of the 64 subpackages, loads a
  package other than NumPy and the standard library, so optional dependencies stay off the start-up
  path of scripts, notebooks, the command line and model servers.
- **Max pooling is 1.2 times faster to train through** (2x2 pooling, forward and backward, of
  32x32x28x28 and 32x64x14x14 float32 activations after ReLU: 3.84 to 3.15 ms and 2.38 to 1.89 ms,
  median of 8 interleaved rounds that all agreed). A first-order backward now routes the gradient
  with the forward output it kept instead of pooling again, and builds its masks in place. Gradients
  are bitwise the same, ties and NaN included; double backward and traced graphs pool again as before.

- **The Docker image installs what serving needs** (Axyvora ML, NumPy and grpcio) instead of 0.8 to 0.9 GB of
  optional packages.
- **The server batches a model only if its rows do not influence each other**, which it tests when it loads the
  model. Models with in-batch similarities, batch statistics or a sequence-first layout are served one request at a
  time: slower, but before they returned wrong numbers under load.
- Command-line errors are one line on stderr with exit code 2 (`AXYVORA_TRACEBACK=1` shows the traceback).
- `axyvora bundle create --force` replaces the bundle in the folder; it used to add to it.
- `VectorStore` refuses NaN, repeated ids and lengths that do not match, and adds everything or nothing.
- `FederatedServer.fit` refuses `dp_noise` without `dp_clip` (it had no effect) and with `median` or `trimmed_mean`
  (the noise was not enough for them), and warns when `trimmed_mean` leaves out nobody, as it does by default with
  fewer than 5 clients. The documentation says that secure aggregation is simulated and what a deployment needs.
- Metrics follow scikit-learn: `r2_score` and `explained_variance_score` average over outputs, macro averages leave out
  classes that never occur, and lengths that do not match, NaN scores and labels that are not class numbers are errors.
- Drift reports count missing values, and a high PSI needs a chi-square test of the same bins to agree: with 200
  reference and 100 live rows, 64% of the reports used to flag data that had not changed, now 12%.
- `rag.tokenize` splits text that is not plain English differently, so `HashingEmbedder` vectors of such documents
  have to be computed again. `rag.load_documents` uses the path as the id when several files have the same name.
- `GaussianCopula.sample` returns the original objects for object columns (`None` stays `None`), not their text;
  `smote`, `OnlineLearner.learn_one`, `ADWIN` and `PageHinkley` refuse NaN.
- Project templates refuse the names of required packages and of standard-library modules.

### Fixed

- **Distributed training reports ranks that disagree.** Collectives that differed between ranks in call, shape or type
  mixed up the data without an error; they now raise `DistributedError`, and a group cannot be used after a failure.
  Means no longer overflow in small types, and parameters without a gradient keep `grad = None` under
  `DistributedDataParallel`. `launch` no longer stops healthy jobs that run longer than `timeout`, ends its workers when
  it is interrupted or killed, and names the rank that failed first.
- **Exported language models with rotary embeddings run in the ONNX Runtimes for Python 3.9, 3.10 and Intel
  Macs**, which have no float64 cosine.
- **Secure aggregation in `axyvora.federated` is exact**: updates travel as fixed-point integers under uniform 64-bit
  masks. The decimal masks used before left a rounding error that later rounds could magnify, and hid the updates less.
- **Sharded checkpoints**: models with batch normalisation load again (also from checkpoints of 0.3), and a save that is
  interrupted leaves the previous checkpoint in the same folder intact.
- **Negative ids in embeddings raise `IndexError`** in training, serving and the JavaScript and C++ exports, instead of
  returning rows from the end of the table.
- **Hyperparameter search**: values stay inside logarithmic ranges, a trial that reports NaN no longer disables
  `MedianStopping`, `ASHA` can be used for a second search, choices can be arrays, Pareto fronts leave out NaN and refuse
  unknown directions, and Ctrl-C stops parallel trials. `nas.search_subnets` never returns a NaN score,
  `measure_latency` keeps frozen layers frozen, and sub-networks larger than the supernet are refused.
- **Pruning**: `prune.magnitude(scope="global")` removes exactly the requested share when weights are equal, and
  `n_m_sparsity` warns about layers it has to leave dense.
- **The model server gives a request the same answer whether it arrives alone or together with others.** Batched
  requests could get wrong numbers, or rows of other clients' requests. A malformed request can no longer stop a
  model, fail the other requests of its batch or produce a traceback; invalid input, including token ids outside
  the vocabulary and outputs the model lacks, is answered 400. Chunked bodies, `HEAD` probes, IPv6 addresses and
  model names with spaces or accents work; ambiguous or truncated bodies are refused; replies are valid JSON.
- **Installing from a clone after `git pull` or `git checkout` installs exactly that version.** pip and uv also
  installed modules an earlier build had left in `./build`: 0.3.0 installed after a newer version had 12 extra
  files. Wheels are now built from a clean copy (`tools/axyvora_build.py`), which also makes read-only folders and
  two installs at once work. Before installing from a checkout of 0.3.0 or older, delete `build`. `uvx --from CLONE`,
  `uv tool install CLONE` and uv projects with a path dependency no longer keep the old version of a changed clone.
- **Exports keep every output.** `ax.export` and `ax.onnx.export` dropped outputs when `output_names` had fewer names
  than the model has outputs (the rest are called `output_<i>` now), and say which input, axis or name is wrong in
  `dynamic_axes`, `input_names` and `output_names`. Recommender, language, CLIP, LoRA and graph models export to
  `.axm` with dynamic batch and length, all but the graph models also to ONNX.
- Saved models with operations of a part of the library that loads on first use (`axyvora.gnn`, `axyvora.sparse`, ...)
  load in a fresh process.
- **`ax.compile` and optimised sessions compute what the model computes** for unusual masks, softmax axes, constants
  and integer inputs, where some rewrites returned other numbers, and keep every dtype and shape. `ax.compile` takes
  inputs with different first dimensions, unbatched inputs and models that depend on the batch size, and a compiled
  model can be called from several threads.
- **ONNX import follows the specification** in cases it got wrong: division of negative or very large integers, integer
  powers and reductions, `TopK`, `Flatten` and old `Softmax` with a negative axis. 1,058 of the `onnx` package's own
  operator tests now agree (34 did not). Training-mode `Dropout` and blocked quantisation are refused instead of
  misread, damaged files raise `ValueError`, and `x[:, seq - 1]` stays dynamic on export.
- **Firmware and `hft.FastPredictor` refuse models they computed wrongly**: a softmax or reshape that does not act on
  one whole sample. A bias of one value for several outputs was read out of bounds by the generated C.
- **float16**: normalisation layers, `std`, `norm`, `cosine_similarity`, `softmax` and `logsumexp` no longer overflow
  for ordinary values. Gradients of `norm`, `std` and `F.normalize` are 0 for constant rows, not NaN.
- `scaled_dot_product_attention` broadcasts leading axes like `matmul`, e.g. one set of learned queries for a batch.
- **Metrics**: predictions of shape `(n, 1)` were compared with every target, one-unit outputs counted as class 0,
  float labels as probabilities, and average precision depended on the order of equal scores.
- **Experiment tracking**: `best_run` and `best_version` never return a run whose metric is NaN, one damaged line does
  not make every run unreadable, two processes can register a model at once, and a registered model can be read by
  other accounts (a model server).
- **LLM checkpoints**: sliding-window attention (Mistral, Qwen2) and GPT-2's attention scaling options are applied;
  they were ignored and gave wrong logits. GPT-2 models with an untied head load. Tokenizers apply the normaliser
  and prefix space of `tokenizer.json`, and a saved Llama-3 style tokenizer gives the same ids after loading.
- **`LLMEngine` keeps running** after a request with an invalid token or adapter and after a failed step, and threads
  can share one engine.
- **Vector search finds what is there.** `l2` search is exact far from the origin (coordinates, time stamps), a filter
  or deletions no longer hide matches from IVF and HNSW, IVF finds the largest inner products with `metric="ip"`, and
  equal scores come in the order in which the vectors were added. A failed `VectorStore.save` no longer destroys the
  store that was there, NumPy and tuple ids can be loaded again, threads can search a store while others change it,
  and deleted vectors leave memory. Stores written by 0.2 and 0.3 load.
- **RAG works in any script.** BM25 and `HashingEmbedder` found nothing in Russian, Chinese, Japanese, Korean, Arabic,
  Hindi or Thai text. Large overlaps no longer give thousands of near-identical chunks, an empty query returns
  nothing instead of arbitrary sources, and `llm_generator` leaves out the token that ended the text.
- **Federated privacy**: the masks of secure aggregation now hide the updates (a masked message correlated 0.98 with
  the update), and the noise of `dp_noise` covers the largest client when clients differ in size. Clients without
  data take no part instead of turning the model into NaN.
- **`PPO.learn` can be called again**: it left a small learning rate behind. Episodes that end by a time limit are
  valued by the state they reached.
- **`OnlineLearner` learns regressions with a replay buffer** (it learned only the mean of the targets) and refuses an
  example with NaN instead of losing its weights; `OnlineStandardScaler` leaves missing values out.
- **Synthetic data**: `distance_to_closest_record` counts every copied row (it reported 630 of 1,000), tables with
  missing values work throughout, and `smote` no longer needs memory for all pairwise differences.
- `privacy.get_noise_multiplier` and `RDPAccountant` are far faster at large sample rates (45 s to 2.5 s at a sample
  rate of 0.25), with identical results.
- `axyvora audit --diff` reports weights that became NaN as changed.
- An empty caption no longer turns the gradients of a CLIP batch into NaN; graph layers refuse a list of edge pairs
  instead of reading another graph from it; forecasting metrics refuse different shapes.
- `axyvora bundle create`: a failure left a folder that stopped the next try, and `--force` over an older bundle made
  one that pip refused to install.
- `axyvora.accel`: with PyTorch 2.16, which no longer has `torch.jit.trace`, the `torchscript`
  backend reported itself available and `optimize(..., "torchscript")` failed with an
  `AttributeError`. It now reports itself unavailable, with the reason and the backends to use
  instead (`torch-compile`, `torch-onnxrt`, both working with PyTorch 2.16).
- `axyvora.numeric`: a Cython or Pythran build that failed (no compiler, a compile error) left its
  temporary `.build-*` directory, with the generated source, in `~/.cache/axyvora/numeric`; it is now
  removed. Directories left by earlier versions can be deleted:
  `rm -rf ~/.cache/axyvora/numeric/*/.build-*`.
- `tools/check_dist.py` checks that both wheels ship every data file of the package (templates,
  `py.typed`), so a file missing from `package-data` fails the build instead of the installed package.
- Use-case reports: a `|` in a gate's detail (`max |exported - eager|`) split its row of the Markdown
  tables in `REPORT.md`; table cells now escape it.
- Use-case reports written on Windows (the JSON reports and `REPORT.md`) had `\r\n` line endings.
  They, the model cards, `axyvora audit --json/--html` and `axyvora sbom -o` now write `\n` on every
  platform, so a report has the same bytes everywhere.

## [0.3.0] - 2026-12-14

### Added

- **The use cases are part of the package: `axyvora.usecases`.** After installing the wheel,
  `python -m axyvora.usecases --quick` runs all three (fraud detection, demand forecasting, predictive
  maintenance) and `python -m axyvora.usecases.<name>` runs one. In Python and notebooks,
  `axyvora.usecases.run(name, quick=True)` returns the report. Before, they were scripts in the
  repository's `usecases/` folder that import the `_common.py` next to them, so a use case pasted into
  a notebook failed with `No module named '_common'`. The scripts remain, as thin wrappers.
- **Use cases and examples run in Jupyter notebooks.** `main()` of a use case, and the examples that
  take options (03, 18, 22), ignore the kernel's own `-f kernel.json` argument, which made them exit
  with `unrecognized arguments`. In a notebook, `main()` returns the report instead of calling
  `sys.exit`. Example 32 finds the documentation it indexes without `__file__`, which a cell lacks.
- **Python 3.15** is supported and tested in CI. On 3.15 the `[onnx]` extra installs `onnx` alone,
  because `onnxruntime` has no release for 3.15 yet. Before, `pip install "axyvora-ml[onnx]"` failed
  on 3.15 with `No matching distribution found for onnxruntime`.
- **INSTALL.md**: installing from the GitHub release, step by step, with Jupyter notebooks, the use
  cases, the examples and the errors people run into.
- **`tools/check_wheels.py`**, run by CI on every change: resolves the default install's whole
  dependency tree for every supported Python on Linux, macOS 14+ and Windows (x86-64 and ARM) with
  wheels only, and fails when something would need a compiler, so a new Python or a package dropping
  a platform is caught before users install it.
- **Installing with more dependencies in one step.** INSTALL.md gives one command for everything that
  runs on a CPU (`"axyvora-ml[all,onnx,grpc] @ <release wheel>"`), and a per-suite route:
  `axyvora suite env NAME --format requirements -o FILE`, `pip install -r FILE`, then
  `axyvora suite doctor NAME`.

### Changed

- **`pip install axyvora-ml` installs everything Axyvora can use on a CPU.** The default dependencies
  are now NumPy plus what the `[fast]`, `[onnx]`, `[grpc]`, `[cpu]`, `[compile]`, `[ml]`,
  `[distributed]` and `[symbolic]` extras add: SciPy, ONNX and ONNX Runtime, gRPC, NumExpr, Bottleneck,
  psutil, Numba, Cython, Pythran, JAX, Dask, xarray, pandas and SymPy, 0.8 to 0.9 GB. Before, it
  installed NumPy alone and each feature's package had to be added by hand. The install never
  compiles: environment markers leave a package out where it has no wheel, for example ONNX Runtime
  and NumExpr on Python 3.15, JAX on Windows on ARM, and ONNX Runtime on Intel Macs from Python 3.14
  (INSTALL.md lists them all). CuPy stays the `[gpu]` extra, and on Windows Cython and Pythran stay
  `[compile]`. The code still needs only NumPy, so `pip install --no-deps <wheel> numpy` gives the
  small install, and the `axyvora-runtime` wheel and the Homebrew formula keep NumPy only. The extras
  keep their names, so commands that use them still work; naming one installs its packages even where
  they must be compiled.
- **The repository moved to `Axyvora-Compute-Labs/Axyvora-ML`.** Install commands, package metadata
  and project templates use the new address; links to `vishwas1234567/Axyvora-ML` redirect. The
  Homebrew tap stays `vishwas1234567/tap`.
- **Dropout is faster.** `F.dropout`, `F.dropout2d`, `nn.Dropout` and every layer built on them now draw
  one pre-scaled mask op (`RandomDropoutMask`, from 16-bit random integers) and multiply once. Before,
  they drew a 0/1 mask from float64 uniforms and multiplied twice. Forward and backward on a 16x4x32x32
  activation are 2.65x faster (0.69 to 0.26 ms). A 12-layer d=64 Transformer encoder with its default
  dropout of 0.1 trains 1.34x faster (55.4 to 41.4 ms per step, batch 16x32;
  `python benchmarks/features.py --only dropout`). Kept values are bit-identical to
  `x * mask * (1 / (1 - p))`. Because the masks are drawn differently, outputs for a given seed differ
  from 0.2.0. For 0.01 <= p <= 0.99 the drop rate is within 2**-17 of `p`; other rates use float32
  uniforms. `bernoulli_like` is unchanged.
- **Process workers no longer fork by default.** `DataLoader(worker_type="process")` and
  `distributed.launch` use `forkserver` where the platform default is `fork` (Linux before
  Python 3.14). Forking a process that runs threads, and NumPy's BLAS starts a pool at import, can
  deadlock the child, and Python 3.12 and later warn about it. Python 3.14 made the same change to its
  default. A method passed as `multiprocessing_context=` or `start_method=`, or set with
  `multiprocessing.set_start_method`, is still used as given: pass `"fork"` to keep fork.
  Starting the workers also leaves the process's start method unset. 0.2.0 fixed it to the platform
  default, so a later `multiprocessing.set_start_method` call raised `RuntimeError`. Python 3.12 and
  earlier fix it whenever a `spawn` or `forkserver` child starts, and on Linux every pool after the
  first would then have forked.

### Fixed

- **`axyvora-ml` and `axyvora-runtime` installed in one environment.** Both wheels install the
  `axyvora` folder, and the runtime adds a `_flavor` module, so with both installed `import axyvora.nn`
  failed with "not part of the axyvora-runtime package" although every file of the full library was
  there. That error said to run `pip install axyvora-ml`, which only answers "Requirement already
  satisfied" (or looks on PyPI, where the package is not). Now it works as the full library and warns
  once that uninstalling either wheel deletes files the other needs, with the command that cleans up.
  With the runtime alone, the error names the uninstall command and the releases page.
- **New projects install Axyvora ML.** The README and CI workflow of an `axyvora init` project ran
  `pip install -e ".[dev]"` in a new environment, which failed because `axyvora-ml` is not on PyPI.
  They now install the release wheel of the Axyvora version that created the project first. The
  README also updates pip before `pip install -e`: pip before 21.3, such as the 21.2 that comes with
  Python 3.9 on macOS, cannot install these projects in editable mode. The `extension` template's
  `[onnx]` extra leaves out `onnxruntime` on Python 3.15, like the library's own.
- **Install commands in the documentation.** `docs/getting-started.md` and the runtime wheel's
  description said `pip install axyvora-ml` / `pip install axyvora-runtime`, which look on PyPI. They
  give the release files now. The error messages that suggest an extra quote it, as zsh needs.
- **`axyvora.numeric.labeled` with some xarray and Dask versions.** With xarray 2025.6 (the last for
  Python 3.10) and Dask 2026.11, `anomalies()` split its result into one chunk per date, and a later
  `rolling()` failed with `Moving window (=12) must between 1 and 11`. `anomalies()` now keeps the
  input's chunks, and `rolling()` makes every chunk at least as long as the window.
- **`axyvora suite env` installs from the release.** It wrote `axyvora-ml[...]>=X`, which pip looks
  up on PyPI, where Axyvora ML is not. It now names this version's wheel on its GitHub release with
  the suite's extras. A URL given with `--package` gets the `axyvora-ml[...] @ URL` form that pip
  needs for extras, and `--format pip` quotes with double quotes, which `cmd.exe` also accepts.
- **Install hints that install nothing.** On Python 3.15, `axyvora suite doctor` said to install
  `[onnx]` for a missing `onnxruntime`, which that extra leaves out there; it now says why it is
  missing. On macOS, the `[gpu]` hint of `axyvora.numeric` adds that CuPy needs Linux or Windows with
  an NVIDIA GPU.
- **`library.cpp_op` on Windows with MinGW.** The op's DLL links MinGW's C++ runtime statically, so
  Python can load it without finding `libstdc++-6.dll` on `PATH`. Since 3.8, Python doesn't search
  `PATH` for a DLL's dependencies. The tests now run on Windows too.

## [0.2.0] - 2026-12-09

### Added

#### Numerical backends and ecosystem compatibility

See [docs/numeric.md](docs/numeric.md), [docs/numeric-benchmarks.md](docs/numeric-benchmarks.md),
[docs/compatibility.md](docs/compatibility.md) and [docs/migration.md](docs/migration.md).

- **`axyvora.numeric`**: one API (`evaluate`, `nan*` reductions, `move_*` windows, FFTs, `matmul`,
  random numbers, `grad`/`jit`/`vmap`) over NumPy, CuPy, JAX and Dask arrays and the optional CPU
  accelerators NumExpr, Bottleneck, SciPy, Numba, Cython and Pythran.
  - The array's library picks the backend; arrays of different libraries raise `BackendMismatch`
    instead of being converted. `to_backend` converts explicitly, sharing memory where the
    libraries allow it, and raises under `copy=False` where they would copy.
  - Automatic selection uses thresholds measured on the development machine; a backend that is
    missing or declines falls back to NumPy with a `NumericFallbackWarning` (`strict=True` raises).
    `last_dispatch()` says what ran and why. The compiling backends run only when asked for.
  - Memory-aware execution: `max_memory=` runs NumPy expressions blockwise; `host_memory`,
    `memory_info`, `devices` and `best_backend` report what is available.
- **CuPy** (`numeric.cupy_backend`): conversions, operations, random numbers, memory pools and
  device detection. Not yet run on an NVIDIA GPU.
- **JAX** (`numeric.jax_backend`, `numeric.optimize`): `grad`, `jit`, `vmap`, `pmap`, sharding, and
  Adam / L-BFGS minimisation on JAX arrays.
- **Dask and xarray** (`numeric.dask_backend`, `numeric.labeled`): lazy, chunked arrays; memory-mapped
  files read chunk by chunk; local clusters; Dask-backed labelled Datasets.
- **SymPy** (`numeric.symbolic`): expressions to `evaluate` text, functions for every backend,
  symbolic gradients as a cross-check of autodiff.
- New extras: `[cpu]`, `[compile]`, `[gpu]`, `[ml]`, `[distributed]`, `[symbolic]` and `[all]`
  (everything except the GPU). The core still needs only NumPy.
- `benchmarks/numeric.py` (matmul, element-wise, FFT, reductions, moving windows, large arrays,
  random numbers, autodiff, GPU, distributed, compile overhead, threads; time, memory, CPU and GPU
  utilisation) and `tools/compat_matrix.py` (installable versions per Python and platform from PyPI).

#### Distribution from GitHub (pip and Homebrew)

See [docs/installation.md](docs/installation.md) and [RELEASING.md](RELEASING.md).

- Releases are GitHub releases: a `v*` tag builds the wheel and sdist, verifies both on Linux, macOS
  and Windows, builds and tests the Homebrew formula on macOS, and publishes the release with the
  files, `SHA256SUMS` and the formula attached after downloading them back and comparing checksums.
- `tools/homebrew_formula.py` writes the formula from the release's checksum;
  `packaging/homebrew-tap/` holds the content of the `homebrew-tap` repository.
- `pip install "axyvora-ml @ git+https://github.com/vishwas1234567/Axyvora-ML.git@v0.2.0"` and
  `brew install vishwas1234567/tap/axyvora-ml` once the release and the tap exist.

#### TensorFlow-style capabilities

See [docs/tensorflow-style.md](docs/tensorflow-style.md) for the TensorFlow-to-Axyvora mapping, and
[docs/feature-tracker.md](docs/feature-tracker.md) for the status of all 84 tracked features in that round (done,
partial and pending) with the measured results. `benchmarks/features.py` benchmarks every new
feature against its baseline.

- **`ax.GradientTape`**: TensorFlow's tape workflow on the autograd engine. It has:
  - `watch`, `persistent`, `stop_recording` and `watch_accessed_variables`;
  - nested tapes for higher derivatives;
  - nested source and target structures, `output_gradients` and `unconnected_gradients`;
  - `jacobian` and `batch_jacobian`.

  **`Optimizer.apply_gradients(zip(grads, params))`** works for every optimizer.
- **`ax.ragged`** (`RaggedTensor`): variable-length rows without padding.
  - It has constructors, row indexing and masks, and arithmetic.
  - It has differentiable row reductions (max and min split ties), `to_tensor` and a row softmax.
  - It also provides `map_values` and `concat`.
- **Functional models**: `nn.Input` and `nn.Model`, with several inputs and outputs, shared layers,
  nested models, symbolic operators and `nn.Lambda` / `nn.Add` / `nn.Concatenate`. Shapes are
  inferred when a layer is connected. Like the other layers, they are also at the top level
  (`ax.Model`, `ax.Input`).
- **`nn.utils.weight_norm` / `spectral_norm`** and their `remove_*` functions.
- **`nn.preprocessing`**: 17 Keras-style preprocessing layers.
  - Numeric: `Normalization`, `Rescaling`, `Discretization`, `CategoryEncoding`.
  - Lookup: `Hashing`, `StringLookup`, `IntegerLookup`.
  - Text: `TextVectorization`, with int, multi-hot, count and TF-IDF outputs, n-grams and ragged output.
  - Image: resizing, cropping, and random flip, translation, rotation, zoom, contrast and brightness.
- **`ax.data.Pipeline`**: a `tf.data`-style input pipeline.
  - Elements: `map` on threads, `filter`.
  - Order and length: `shuffle`, `repeat`, `take`, `skip`, `shard`, `interleave`.
  - Batching: `batch`, `padded_batch`, `ragged_batch`.
  - Performance: `prefetch`, and `cache` in memory or in pickle-free files.
- **Memory-aware scheduling**: `ax.compile(model, schedule="memory")`, `CompiledModel.memory_plan()`,
  and `compiler.plan_memory` / `schedule_for_memory`. They give liveness, peak bytes and a static
  arena layout. On a 6-branch model the measured peak fell from 14.0 to 5.3 MiB with identical
  results.
- **Sharded distributed checkpoints**: `distributed.save_sharded`, `load_sharded`,
  `latest_checkpoint` and `sharding_spec`.
  - Each rank writes its own shards, and a manifest is written atomically.
  - A checkpoint loads on a different number of ranks, and the optimizer state is resharded.
- **Pipeline parallelism**: `distributed.pipeline_parallel` (`parallelize`, `PipelineParallel`, `partition`).
  - It has the GPipe and 1F1B schedules, and splits by parameters, by measured time or by layer counts.
  - The gradients equal those of one full-batch step on one process, also for uneven micro-batches.
  - It clips with the norm over all stages, and loads stages from whole-model state dicts.
  - Sends run on background threads without extra copies.
  - On one CPU it divides memory, not time: 4 ranks each held 8 MiB of a 32 MiB model, and their
    steps ran at 0.48 to 1.04x the speed of one process.
- **Live training dashboard**: `axyvora dashboard` / `tracking.serve_dashboard`.
  - The page shows metric charts for up to eight runs, weight and gradient histogram heat maps
    (`Run.log_histogram`, `TrackingCallback(histograms=True)`), machine and GPU tiles, and a run
    table.
  - It reads the run files incrementally and shows NaN and infinite values.
- **`gpu.platform()`** (CUDA, ROCm and Metal detection) and **`gpu.utilization()`** (NVML).
- **`deploy.to_javascript`**: models as dependency-free JavaScript modules, ES or CommonJS, with
  float32 or int8 weights.
  - A small interpreter inside the module runs the exported graph: MLPs, CNNs (1-D, 2-D and
    transposed convolutions, pooling, BatchNorm), residual and other branching graphs, LayerNorm,
    RMSNorm and GroupNorm, attention and Transformer encoders, embeddings, LSTM and GRU, every `nn`
    activation, and the broadcasting math, reductions and reshapes between them.
  - Any batch size runs, even for a program exported with a fixed batch. Ops that would mix the
    samples of a batch are refused with `ChainError`, like ops outside the list.
  - The tests run each model family in Node against the model.
- **`deploy.to_cpp`**: the same models as one self-contained C++17 header, with no dependencies beyond the
  standard library. It has float32 or int8 weights.
  - The exporter reuses the JavaScript exporter's lowering, so the coverage and refusals are the same. The
    program is written as straight-line C++: one call or loop nest per op, with literal sizes and strides.
  - Buffers are planned ahead of time from liveness: memory is reused, elementwise ops run in place, and the
    last op writes into the caller's output. Weights are `constexpr` arrays of exact float32 literals.
  - `predict(x)` is thread-safe. `Session` keeps its buffers between calls.
  - The tests compile every model of the JavaScript tests into one program and compare each one with the
    model. They also build the same program under AddressSanitizer and UBSan, and check for compiler
    warnings. They passed with Apple clang 17 and GCC 16.
- **JavaScript client for the model server**: `serving.javascript_client()` or `axyvora js-client` writes
  one dependency-free file, ES module or CommonJS, for browsers, Node 18+, Deno and Bun.
  - `predict()` uses the JSON API. `infer()` uses KServe v2 with binary tensors: typed arrays travel as raw
    bytes, including FP16, exact INT64 / UINT64 and BOOL.
  - It also covers the probes, metadata, the admin calls, timeouts, `AbortSignal` cancellation and
    `ServerError`. Each result names the version that answered it.
  - The tests run it in Node against a live server.
- **CORS for the model server**: `ModelServer(cors_origins=...)` and `axyvora serve --cors-origin` let pages on
  the listed origins call the API. The server answers preflights, and pages can read the version and request-id
  headers. It is off by default.
- **`library.cpp_op`**: C++ kernels compiled into custom operators.
  - The kernels are built for float32 and float64, with gradients, broadcasting and numeric
    attributes.
  - The build is cached on disk, and the GIL is released during calls.
  - It is tested on Linux and macOS. Windows builds are untested, and their tests skip.

#### Accelerated execution, benchmarks and production use cases

- **`axyvora.accel`** (`python -m axyvora.accel`, `axyvora accel`): one `optimize(model, backend,
  mode, memory_limit)` over every way of running a model. The backends are plugins with graceful
  degradation:
  - Axyvora models: `eager`, `jit`, `compile` (`default`, `reduce-overhead`, `max-autotune`),
    `export`, `onnxruntime`;
  - PyTorch models: `torch-eager`, `torch-compile` (all modes), `torchscript`, `torch-onnxrt` and
    `tensorrt`;
  - Keras models: `tf-eager` and `tf-xla`.

  Outputs are checked against eager, and `backend="auto"` keeps the fastest accurate backend. Also:
  - `explain()` reports graph breaks with the source line and a fix, through a recording tracer
    for Axyvora models and `torch._dynamo.explain` for PyTorch;
  - memory limits for inference: micro-batching, with the peak verified by measurement;
  - `plan_training_memory`: activation checkpointing and gradient accumulation, measured and chosen
    under a limit;
  - a benchmark harness (`benchmarks/bench.py`): warm-up, rounds, p50/p95/p99, throughput ± std,
    peak memory, accuracy, geometric-mean speed-ups against eager and fp32 eager, environment
    capture, and JSON/CSV/Markdown/plots.

  See [docs/accel.md](docs/accel.md) for the measured results, including the backends that gained
  nothing.
- **`compile(..., executor="codegen")`** (`CodegenExecutor`): generated straight-line Python instead
  of the graph interpreter. About 1% faster per call on small models; used by `accel`'s
  `reduce-overhead` mode.
- **`timeseries.seasonal_mean_forecast`** (same weekday averaged over the last weeks) and
  `HoltWinters(trend=..., damped=...)`.
- **Production use cases** (`usecases/`):
  - card-fraud scoring behind the model server;
  - demand forecasting driving a replenishment simulation;
  - vibration diagnosis compiled to int8 microcontroller firmware.

  Each one has quality gates; `usecases/run_all.py` runs them and `tests/test_usecases.py` runs them
  in quick mode. See [usecases/README.md](usecases/README.md).
- **Benchmarks**: `benchmarks/run_benchmarks.py` rewritten on a shared harness (per-call timing,
  rounds, environment capture), and `benchmarks/compare.py --ab` for interleaved A/B runs of two
  versions of the code.
- The PyPI guide ([RELEASING.md](RELEASING.md)) starts with where the project stands and a local
  dry run.

#### Suites, HFT toolkit and microcontroller firmware

- **Suites** (`axyvora.suite`, `axyvora suite`): curated toolkits for `research`, `production`,
  `enterprise`, `hft`, `edge` and `genai` teams, in the style of a scientific Python distribution.
  Each one lists its facets, recommended extras, project templates and tools. `axyvora suite doctor`
  checks that a machine is ready (exit code 1 when a facet fails to import), and `axyvora suite env`
  writes a conda `environment.yml`, a `requirements.txt` or a `pip install` line.
- **HFT toolkit** (`axyvora.hft`, `axyvora hft`):
  - a level-2 `OrderBook`, and `simulate()`, a synthetic market with a known, switchable signal;
  - causal microstructure features: microprice, imbalance, order-flow imbalance (Cont, Kukanov and
    Stoikov), rolling volatility and trade-sign flow;
  - `direction_labels` and `purged_splits` (walk-forward with purge and embargo);
  - an event-driven `backtest` that pays spread, fees and decision latency, with hysteresis;
  - `FastPredictor` (allocation-free MLP inference) and `measure_latency` (p50/p99/p99.9);
  - a pre-trade `RiskGate` with a drawdown kill switch.
  It ships in `axyvora-runtime`.
- **Firmware** (`axyvora.firmware`, `axyvora firmware`): compiles MLPs to dependency-free C99 for
  microcontrollers.
  - float32 or int8 weights (per-row scales), a static arena and no heap;
  - flash and RAM accounting against target budgets (Cortex-M0+/M4F/M7, ESP32-S3, RV32, host);
  - a generated host test that `firmware.verify` compiles with `-Wall -Wextra -Werror` and checks
    against NumPy;
  - `firmware.simulate` to measure the cost of int8 before flashing;
  - `.axfw` update bundles with SHA-256 hashes and an optional HMAC-SHA256 signature.
- **Templates**: `axyvora init --template hft` and `--template edge`. Both generate tested projects,
  and CI runs their tests against the built wheel.
- Guides: [Suites](docs/suite.md), [HFT toolkit](docs/hft.md) and [Firmware](docs/firmware.md), each with
  a Mermaid diagram and a quick start that the test suite runs.

#### Developer platform, release engineering and documentation

- **Developer platform**
  - **Facet manifest** (`src/axyvora/_facets.py`): one declaration per subpackage drives lazy imports,
    the contents of `axyvora-runtime`, `axyvora info --facets` and the facet contract tests
    (`tests/test_facets.py`). `tools/new_facet.py` adds a subpackage wired in everywhere.
  - **Plugins** (`axyvora.plugins`): installed packages extend Axyvora through the `axyvora.ops`,
    `axyvora.cli` (new `axyvora` subcommands) and `axyvora.plugins` entry-point groups; failures are
    reported (`PluginWarning`, `plugins.errors()`) instead of breaking anything.
  - **Project templates** (`axyvora init`, `ax.scaffold`): `classifier`, `llm`, `rag` and `extension`
    projects with tests, a ruff configuration, a GitHub Actions workflow and a README. Every template's
    tests run in this test suite and against the built wheel in CI.
  - `axyvora info --facets`: the capability map with optional dependencies and installed plugins;
    `python -m axyvora` runs the CLI.
- **Release engineering**
  - `tools/release.py` (`version`, `bump`, `check`, `notes`, `dev-version`) and `tools/check_dist.py`.
  - Release workflow: PyPI trusted publishing, TestPyPI dry runs with unique `.devN` versions,
    verification of the exact files on Linux, macOS and Windows, GitHub releases with notes from this
    changelog, and build provenance for public repositories.
  - CI tests Python 3.9 to 3.14 and NumPy 1.23 to 2.x on three OSes. It also lints the workflows
    (actionlint), builds the docs with `--strict`, builds and checks both distributions, and installs the
    built wheel to run every project template. A single `CI passed` check can be required for merging.
  - `axyvora-runtime` metadata matches the main package (classifiers, project URLs, NOTICE); `make dist`,
    `make check-dist`, `make release-check` and `make ci`.
- **Documentation**: a rewritten README; new guides for extending Axyvora, project templates and CI/CD;
  a step-by-step release guide (RELEASING.md); Mermaid diagrams across the guides and ARCHITECTURE.md;
  linear algebra (differentiable vs eager functions) in the tensors guide.

#### Advanced capabilities

- **Advanced capabilities (ROADMAP §15, 30 features, 7 milestones; guide: `docs/advanced.md`; measured
  results: BENCHMARKS.md Run 4).**
  - **Core**
    - `ax.jit` compiles data-dependent Python control flow: guarded specialisations, with an eager fallback.
    - `amp.autocast` gives op-level mixed precision.
    - `func.checkpoint_sequential` and `Module.gradient_checkpointing_enable()` (Sequential,
      TransformerEncoder, CausalLM; 3.9× lower peak memory measured).
    - `ax.sparse`: COO/CSR tensors with a differentiable sparse-dense product.
    - `ax.library`: a custom-operator SDK (`custom_op`, `opcheck`, ONNX custom domains, `axyvora.ops`
      entry-point plugins).
  - **LLM serving**
    - `llm.LLMEngine`: paged KV cache, prefix caching, continuous batching with preemption, and
      per-request LoRA adapters (`finetune.multi_adapter_batch`).
    - `llm.speculative_generate`: exact greedy output and exact rejection sampling. It is slower on the
      CPU backend (see BENCHMARKS).
  - **Systems**
    - Triton kernel source generation for fused element-wise programs (hardware-gated).
    - `distributed.tensor_parallel`: Megatron-style column/row-parallel layers and `parallelize_llm`.
    - `ax.memory.CachingAllocator`.
    - `ax.hardware`: inventory, batch-size planning, device and thread choice.
    - `ax.compile(model, autotune=x)`: measured, cached pass and kernel configuration.
  - **Model optimisation**
    - `ax.distill`: logit and feature distillation.
    - `ax.prune`: magnitude, global, N:M, gradual and structured channel pruning.
    - `ax.nas`: constrained multi-objective search and a one-shot elastic supernet.
    - `ax.tune` adds `EvolutionSampler`, `n_jobs` parallel trials, `trial.metrics` and `Study.pareto_front`.
  - **Learning paradigms**
    - `ax.federated`: FedAvg/FedProx, median and trimmed-mean aggregation, secure aggregation masks,
      DP-FedAvg and split learning.
    - `ax.gnn`: GCN, GraphSAGE, GAT and pooling.
    - `ax.timeseries`: baselines, DLinear, N-BEATS, metrics and backtesting.
    - `ax.online`: ADWIN, Page-Hinkley, a streaming learner and prequential evaluation.
    - `ax.rl`: CartPole, GridWorld, DQN and PPO.
  - **AI applications**
    - `ax.vectordb`: flat, IVF and HNSW indexes, metadata filters and persistence.
    - `ax.rag`: chunking, BM25, dense and hybrid retrieval, a pipeline with citations, and evaluation.
    - `ax.multimodal`: ViT, text encoder and CLIP.
    - `ax.synthetic`: Gaussian copula, SMOTE, and fidelity, utility and privacy metrics.
  - **Governance**
    - `ax.watermark`: Kirchenbauer text watermark, Uchida weight watermark, and signed lineage records.
    - `ax.energy`: RAPL and NVML measurement or labelled estimates, carbon, and a Trainer callback.
  - `GenerationConfig.logits_processors` hook.
  - Examples 29–33; `benchmarks/llm_serving.py`; 109 new tests.

#### Research tools

- **Mixture of Experts** — `nn.MoE(d_model, d_hidden, num_experts, top_k)`: a linear router with top-k routing
  (Switch / GShard / Mixtral), renormalised gates, optional SwiGLU experts, and a capacity factor that drops
  overflow tokens (counted in `moe.dropped`). It adds a Switch load-balancing loss and an ST-MoE router
  z-loss (`moe.aux_loss`, `nn.moe_aux_loss(model)`). Sparse dispatch is used for training; dense dispatch
  gives identical results and is used automatically for export, so MoE models export to `.axm` and ONNX.
- **Hyperparameter search** — `ax.tune.run(objective, space, sampler="tpe"|"random"|"grid",
  scheduler=tune.ASHA()|tune.MedianStopping())`. Search spaces use `uniform`, `loguniform`, `randint` and
  `choice`/`grid`. The TPE sampler uses Thompson sampling for categorical parameters. Early stopping works
  through `trial.report(value, step)`. Searches are seeded and reproducible, failed trials are recorded
  with their tracebacks, trials can be logged to an experiment tracker, and results export to CSV
  (`Study.to_csv`). Not part of the runtime-only package.
- **Weight averaging** — `ax.optim.swa_utils` (`AveragedModel`, `get_ema_multi_avg_fn`, `SWALR`, `update_bn`;
  same API as `torch.optim.swa_utils`) and the `WeightAveraging("ema"|"swa")` Trainer callback.
- **Trainer** — `fit(resume_from=path)` and the `TrainingCheckpoint` callback resume an interrupted run
  exactly. The saved state includes the epoch, the history and the RNG state, so the result equals that of an
  uninterrupted run. `Trainer.lr_find()` runs the learning-rate range test, restores all state afterwards
  and suggests a learning rate.
- **Editor autocompletion** — lazily imported names (`ax.nn`, `ax.tune`, `ax.Linear`, `ax.MoE`, `ax.Trainer`,
  ...) are visible to static analysers through a `TYPE_CHECKING` import block, and to REPLs and Jupyter
  through `__dir__`. Verified with Jedi.
- `docs/research.md`, `tests/test_research_features.py` (32 tests).

#### Model graph viewer and export metadata

- **Model graph viewer** — `axyvora view model.onnx|model.axm` (or `ax.viewer.serve(module, example_inputs=x)`)
  opens a Netron-style interactive graph in the browser. Weights are listed inside their nodes and shapes are
  labelled on the edges. Node, tensor and model panels show attributes, weight statistics, histograms and
  values. It also has search, category highlighting, a light/dark theme, SVG/PNG export, and opening or
  dropping other files. Beyond Netron it offers a **modules view** (one box per module call), `--optimize`
  (the graph after compiler fusion) and `--profile` (per-op timings overlaid). `-o page.html` writes one
  self-contained file. Pure Python/NumPy layered layout; part of the runtime-only package; tested in
  headless Chrome when available (`tests/test_viewer.py`).
- **Module scopes in exported graphs** — `ax.export` records which module ran each op (`Node.scope`,
  `ExportedProgram.modules`, stored in `.axm`; old files still load). ONNX node names carry the path
  (`/encoder/layers/0/self_attn/MatMul_12`).
- **ONNX `value_info`** — exported ONNX files record the dtype and shape of intermediate tensors (dynamic axes
  by name; value-dependent shapes left unknown), so Netron shows shapes. `ExportedProgram.value_shapes()`
  exposes the same inference. Disable with `ax.onnx.export(..., value_info=False)`.
- `tools/export_sample_models.py` — trains and exports seven sample models (MLP, CNN, int8 CNN, conv
  autoencoder, transformer classifier, Llama-style LM, GRU) to `.onnx` + `.axm` + viewer pages, checked with
  `onnx.checker` and ONNX Runtime.

#### Production features

- **Int8 arithmetic** — `ax.quantization.quantize(model, dtype="int8", mode="dynamic"|"static"|"weight_only")`.
  The dynamic and static modes replace `Linear` layers with `Int8QuantizedLinear` (op `Int8Linear`): int8
  activations (per-row dynamic, or calibrated static scale) × int8 weights with exact int32 accumulation, then
  rescaling. Exports to `.axm` and to ONNX `MatMulInteger`; 1.25–1.7× faster than fp32 in ONNX Runtime. In
  Axyvora's NumPy runtime it is *slower* than fp32 (no int8 GEMM in NumPy; see BENCHMARKS.md).
  `weight_only` is the previous `quantize_dynamic` behaviour.
- **Runtime-only package** — `tools/build_runtime.py` builds an `axyvora-runtime` wheel (258 kB with the newer runtime facets, NumPy only)
  with `load_model` / `InferenceSession`, the graph compiler, serving (HTTP / gRPC), the CLI and ONNX export of
  `.axm` files, without the training packages. Importing an omitted module raises a clear error.
- **API shortcuts** — `ax.Sequential`, `ax.Linear`, `ax.ReLU`, ... (every `nn` class at the top level),
  `ax.Trainer`, and callbacks. `Trainer(model=, optimizer=)` without a loss picks cross-entropy for integer
  targets and MSE otherwise. `Module.save(path)` writes `.axm` / `.onnx` (input shape inferred from the
  last call) or `.safetensors` / `.axs` weights. `Module.load(path)` reads the weight formats.
- **ONNX export** — `ax.onnx.export(model_or_program_or_axm, example_inputs, path)` writes ONNX opset 17 with
  no dependency on the `onnx` package (built-in protobuf codec). Over 100 Axyvora ops are lowered, dynamic
  dimensions become `dim_param`s with run-time `Shape` arithmetic, NumPy dtype promotion is reproduced with
  `Cast`s, int8-quantized weights are kept via `DequantizeLinear`. Custom ops: `ax.onnx.register_op`.
- **Distributed training** (`ax.distributed`) — TCP process groups, ring all-reduce, broadcast, all-gather,
  barrier, `DistributedDataParallel`, `DistributedSampler`, `save_on_rank0`, `launch` (failure propagation with
  root cause, restarts, collective timeouts); example 27.
- **Recommenders & tabular** (`ax.recommender`) — `SparseEmbedding`, `EmbeddingBag`, `SparseSGD` /
  `SparseAdagrad` / `SparseAdam`, feature columns + `FeatureSpace` / `DenseFeatures`, `MatrixFactorization`,
  `FactorizationMachine`, `TwoTower`, ranking metrics and evaluation helpers; example 28.
- **Explainability & robustness** (`ax.explain`) — saliency, input×gradient, integrated gradients with
  completeness gap, SmoothGrad, attribution heatmaps, FGSM, PGD (L∞/L2, targeted), robustness curves; example 25.
- **Differential privacy** (`ax.privacy`) — `DPOptimizer` (DP-SGD), `PoissonSampler`, `per_sample_gradients`,
  `clip_per_sample`, `RDPAccountant` / `compute_rdp` / `rdp_to_epsilon` / `get_noise_multiplier` (validated
  against Opacus); example 26.
- **Probabilistic & scientific** — `ax.distributions` (Normal, LogNormal, Uniform, Exponential, Laplace,
  Bernoulli, Categorical, MultivariateNormal, Independent; `kl_divergence` / `register_kl`), `ax.ode`
  (`odeint` with dopri5 / rk4 / midpoint / euler, `odeint_adjoint`), batched `vmap` (trace once, batching
  rules, per-op loop for the rest, `method="loop"`); examples 23 (VAE) and 24 (scientific ML).
- **Data pipelines** — `DataLoader(worker_type="process", persistent_workers=True, worker_init_fn=...,
  multiprocessing_context=..., timeout=...)` with ordered results, per-worker seeds, worker traceback
  propagation and crash detection; `get_worker_info`; `ShardedDataset` / `StreamingDataset` / `write_shards`
  (npz/npy/jsonl/csv/txt, rank × worker splitting, per-epoch shuffling); `datasets.CIFAR10` (binary format,
  no pickle) and `datasets.IMDB`; `ColorJitter`, `Tokenize`, `PadOrTruncate`.
- **MLOps** (`axyvora.tracking`) — `SummaryWriter` (TensorBoard event files, no TF dependency), `Tracker` /
  `Run` experiment tracking with `TrackingCallback` / `TensorBoardCallback`, `ModelRegistry` (stages,
  history, checksums, serving-repository layout), `DriftDetector` (KS, PSI, chi-square, JS),
  `InferenceMonitor` with server integration (`monitors=`, drift gauges on `/metrics`,
  `/v1/models/<name>/monitoring`), `evaluate_classification` / `evaluate_regression` reports; example 22.
- **Compiler** (`axyvora.compiler`, `ax.compile`) — CSE, affine/BatchNorm folding into `Conv2d`/`Linear`,
  LayerNorm/RMSNorm fusion (`FusedLayerNorm`, `FusedRMSNorm` with differentiable backward), attention-pattern
  fusion, element-wise fusion with buffer reuse (CPU) and generated CUDA kernels (GPU); `ExecutionProfile`
  per-op profiling; `InferenceSession(..., optimize=True)` / `load_model(..., optimize=True)`.
- **GPU** (`axyvora.gpu`) — device properties, synchronisation, memory statistics/limits/cache release,
  CUDA-event timing; CPU/GPU consistency test suite (hardware-gated) and a self-hosted `GPU` CI workflow;
  float16 forward/backward test suite on CPU; `dtypes.round_to_bfloat16`; example 21.
- **Serving** — model versions with weighted traffic splitting and sticky `X-Routing-Key` routing;
  `ModelRepository` hot reload (load / reload / drain-and-unload without downtime; broken files keep the old
  version serving; `traffic.json`); admin endpoints (`/traffic`, `/default`, version unload, repository
  reload); pluggable authentication with roles and `APIKeyAuth`; KServe v2 / Open Inference Protocol over REST
  (incl. Triton's binary tensor extension) and gRPC (`grpc_port=`, `GrpcClient`), validated with
  `tritonclient`; per-version Prometheus series; JSON access logs; CLI `serve --repository/--grpc-port`, keys
  from `AXYVORA_API_KEYS` / `AXYVORA_ADMIN_KEYS`; `axyvora-ml[grpc]` extra; example 20.
- **LLM inference** (`axyvora.llm`) — `CausalLM` for GPT-2 and LLaMA-family (LLaMA, Mistral, Qwen2)
  architectures with RoPE (incl. `linear` / `llama3` scaling), grouped-query attention and a pre-allocated
  KV-cache; `generate` / `stream_generate` / `stream_text` with temperature, top-k, top-p, repetition penalty,
  EOS handling and left-padded batches; Hugging Face `from_pretrained` / `save_pretrained` (safetensors,
  sharded, bf16/fp16) verified logit-exact against `transformers`; byte-level BPE `ByteLevelBPETokenizer`.
- **Fused attention** — `F.scaled_dot_product_attention` and `nn.MultiheadAttention(need_weights=False)` run
  as one memory-efficient primitive (blocked queries, native grouped-query attention, saved probabilities for
  backward, differentiable to any order, ONNX lowering).
- **Fine-tuning** (`axyvora.finetune`) — LoRA layers with multiple named adapters, merge/unmerge,
  `merge_and_unload`, adapter save/load; `freeze` / `unfreeze` by regex; `load_pretrained` with renaming.
- **Mixed precision** (`axyvora.amp`) — `GradScaler` (dynamic loss scaling) and `MixedPrecisionOptimizer`
  (float16 model, float32 master weights).
- Examples 18 (LLM generation) and 19 (LoRA fine-tuning); `docs/llm.md`.
- **ONNX import** — `ax.onnx.load(path)` returns a trainable `nn.Module` (`OnnxModel`) covering 107 ONNX
  operators; `ax.onnx.load_session` / `ax.onnx.load_program` trace it into an `InferenceSession` /
  `ExportedProgram` with dynamic dimensions preserved.
- `ax.load_model`, the HTTP server and the CLI (`serve`, `inspect`, `predict`, `benchmark`) accept `.onnx`
  files; new `axyvora convert` command (`.axm` ↔ `.onnx`).
- `ExportedProgram.load()` / `ExportedProgram.from_bytes()` read `.axm` files back; `.axm` manifests record
  the example sizes of dynamic dimensions (`example_dims`, optional — older files still load).
- `axyvora-ml[onnx]` extra (onnx + onnxruntime) for validating and running exported files.
- Example 17 (`examples/17_onnx_interop.py`), `docs/onnx.md`, ONNX benchmarks, `ROADMAP.md`,
  `ARCHITECTURE.md`, `API_REFERENCE.md`, `BENCHMARKS.md`.

### Changed

- The release workflow no longer publishes to PyPI or TestPyPI unless the repository variable
  `PUBLISH_TO_PYPI` is `"true"`, and the GitHub release no longer waits for PyPI.
- **Faster float16 on CPUs**: NumPy has no float16 matrix product, so matrix products, linear
  layers, convolutions, einsum and attention now multiply float16 operands on the float32 BLAS and
  round the result back to float16. Measured interleaved against the old path, fp16 eager inference
  is 8× (MLP, batch 1) to 62× (MLP, batch 32) faster, and 21–28× faster on a CNN and a transformer,
  with the same outputs. fp16 is still about 2× slower than fp32 on CPUs.
- **Faster GELU**: exact GELU uses a vectorised erf, and its backward reuses the derivative saved in
  the forward pass. The GELU benchmark is 5.98× faster and transformer training with AdamW 2.24×
  faster (interleaved A/B runs).
- Optimizers (SGD, Adam, AdamW, RMSprop, Adagrad, Lion) update parameters and state in place, with
  scratch buffers that are not pickled. Their speed did not change measurably (Adam step 1.04×,
  within noise).
- `HoltWinters` initialises from the first two seasons, the usual heuristic, instead of a one-step
  trend. Its initial seasonal indices exclude that trend. All smoothing constants are fitted at once
  as arrays, 4–15× faster per fit. On daily retail data the 14-day MASE went from 1.17 (worse than
  seasonal naive) to 0.92.
- `import axyvora` derives its lazy subpackages and the runtime package's exclusions from the facet
  manifest (same contents as before, plus `plugins` and `scaffold`).
- `library.load_plugins` reports a plugin that fails to import and skips it, instead of raising.
- `axyvora info` reports the package flavour (`full` or `runtime`).
- The test matrix runs Python 3.9 on Ubuntu 24.04, the newest runner image without it; GitHub Actions
  were updated to their current major versions; the Docs workflow skips deployment, with a notice,
  while GitHub Pages is not enabled.
- `import axyvora` no longer imports `nn`, `optim`, `data`, `train` and the other training / research
  subpackages eagerly; they load on first attribute access (`ax.nn`) or import, unchanged for users.

### Fixed

- **`deploy.to_cpp` headers compile without warnings on GCC 15**: the matmul row tail is sized as
  `M % 4`, so GCC no longer follows unreachable tail tiles past the end of the weights and row bias
  (`-Warray-bounds`, seen on Ubuntu 26.04 and Windows MinGW).
- **`deploy.to_cpp` and `deploy.to_javascript` write the same bytes on every OS**: the files were
  written with Windows line endings on Windows, so they differed from the returned source.
- **Dashboard page is pure ASCII**: non-ASCII characters in the page are `\u` escapes (script) or
  entities (HTML), so piping the page through a non-UTF-8 codec such as Windows cp1252 no longer
  fails. The page renders the same.
- **NumPy 1.23 on Intel Xeon 6 CPUs**: the wrong float64 products from that release's bundled
  OpenBLAS are now detected by a test and documented with a workaround
  ([compatibility](docs/compatibility.md#other-known-incompatibilities)).
- `docs/distributed-and-recommenders.md` said there was no tensor parallelism;
  `distributed.tensor_parallel` has had it since the advanced-capabilities release.
- **Attention with additive masks**: adding a mask that holds the dtype's minimum overflowed to `-inf`,
  which turned a fully masked row into NaN (and printed an overflow warning). Scores are now clamped,
  matching boolean masks.
- **Reliable examples**:
  - example 18 trains until the model has converged (up to 1200 steps) instead of a fixed 400, which
    failed on Linux OpenBLAS;
  - example 22 uses a one-cycle learning-rate schedule and a validation split held out from the
    training data, instead of a constant learning rate validated on the test set. Its test accuracy
    oscillated between 0.75 and 0.87 depending on the BLAS; it is now 0.987 on Accelerate, on
    OpenBLAS and on NumPy 1.23.
- **HFT simulator null case**: with `signal=0` the spread alternated between 1 and 2 ticks, so the mid
  shifted half a tick and reverted, which is a learnable directional edge. Spreads are now 1 or 3 ticks
  around a fixed mid. The `hft` template's null test now checks directional accuracy (chance 0.5)
  instead of beating the majority class, which a model can do from the spread alone. Its thresholds
  come from six seeds on two BLAS libraries.
- `tools/new_facet.py` wrote facet summaries longer than one line as a single line that failed ruff's
  line-length check; it now wraps them into adjacent string literals.

- **Drift detection**: the categorical test compared the current sample with the reference
  *proportions* as if they were exact. That raised false alarms in 13.7% of same-distribution
  comparisons at α = 0.05 (2,000 vs 800 rows). It is now a chi-square test of homogeneity, equal to
  `scipy.stats.chi2_contingency(correction=False)`, with a 5.3% false-alarm rate.
- `dtypes.round_to_bfloat16` failed on 0-d inputs with NumPy 1.x (`uint64 >> int` promoted to float64).
- The distributed launcher crashed on Windows when a worker exited (`PipeConnection.poll` raises
  `BrokenPipeError` there instead of reporting end of file).
- `tools/build_runtime.py` shipped `onnx/importer.py` in the runtime wheel when built on Windows
  (path separators).
- Tests that depended on test order or timing: the drift test now has its own random generator (it
  shared one with a SciPy-only test), the access-log test waits for the server thread, and the codegen
  test builds its inputs in the right dtype under NumPy 1.x.
- `func.checkpoint` left the parameters inside the checkpointed function without gradients when no
  input required a gradient.
- Files written by `ax.export(...).save`, `ax.onnx.export(path=...)`, `ax.save` and dataset downloads were
  created with mode `0600` (owner only) because of the temporary file used for atomic writes; they now get the
  usual permissions from the umask (e.g. `0644`).
- Shape probing during ONNX export ran random ops (e.g. training-mode dropout) on the global generator and
  advanced it; the generator state is now restored. `test_imported_model_is_trainable_and_matches_gradients`
  relied on that hidden state (it fitted random targets and passed or failed depending on test order); it now
  seeds explicitly and fits a learnable target.
- CIFAR-10 / IMDB MD5 checksums verified against the real archives; the opt-in network test passes.
- `Trainer.fit` crashed on loaders over iterable (streaming) datasets (called `len()` on them).
- `DataLoader` ignored `transform` for iterable datasets.
- Compiler development: the affine-folding pass never reached a fixpoint on `Conv2d` + bias (caught before
  release); fixpoint loops now raise instead of hanging.
- Serving: the repository poller no longer resets a traffic split set through the API when there is no
  `traffic.json` (found by example 20 before release).
- `llm.generate`: passing `eos_token_id=None` explicitly now disables early stopping instead of falling back
  to the model's EOS token.
- `ax.export` / `InferenceSession`: constant-folded 0-d values and 0-d inputs came back with shape `(1,)`
  instead of `()`.
- **Model server keep-alive connections**: some responses were sent before the request body was read. These
  were authentication failures, unknown models or routes, and `POST /v1/repository:reload`. The unread body
  then corrupted the next request on the same connection, which failed with an HTML `400 Bad request
  syntax`. This hit every keep-alive client: Node's `fetch`, browsers and `requests.Session`. Unread bodies are
  now drained, up to `max_body_bytes`, the way nginx discards request bodies. Larger bodies, and bodies with an
  invalid `Content-Length`, close the connection with `Connection: close`. A negative `Content-Length` used to
  block the handler until its timeout; it now gets a 400.
- **Clients that hang up**: when a client timed out or cancelled, the server logged an error with a traceback
  and tried to send a 500 to the closed socket. It now logs the request at INFO with status 499.
- KServe v2 responses, REST and gRPC, gave 0-d (scalar) outputs the shape `[1]` instead of `[]`.

## [0.1.0] - 2026-12-02

First version (not tagged or uploaded to PyPI).

### Added

- **Core**: `Tensor` over NumPy with broadcasting, advanced indexing, weakly-typed scalars, functional index
  updates (`x.at[i].set(v)`), version-counter protection for in-place ops, hooks, `retain_grad`, pickling.
- **Autograd**: reverse-mode engine with arbitrary-order derivatives, graph pruning, in-place gradient
  accumulation, custom `Function`s, `gradcheck` / `gradgradcheck`.
- **Function transforms**: `grad`, `value_and_grad`, `vjp`, `jvp`, `jacrev`, `jacfwd`, `hessian`, `vmap`,
  `checkpoint`, `functional_call`, pytrees, splittable PRNG keys.
- **JIT & export**: tracing `jit` with per-signature caching and purity checks; `export` to `.axm` with dynamic
  dimensions, constant folding and DCE; thread-safe `InferenceSession`.
- **nn**: linear, convolution (1d/2d, transposed, groups, dilation, padding modes), pooling, normalisation
  (Batch/Layer/Group/Instance/RMS), dropout, embedding, RNN/LSTM/GRU, multi-head attention, Transformer
  encoder/decoder, 25+ activations, 16 losses, PyTorch-compatible parameter names and initialisation.
- **optim**: SGD, Adam, AdamW, Adamax, NAdam, RAdam, RMSprop, Adagrad, Adadelta, Lion, L-BFGS; 10 LR
  schedulers; Optax-style functional optimizers and schedules.
- **Training**: `Trainer` with metrics, gradient accumulation/clipping and callbacks (early stopping,
  checkpointing, CSV logging, NaN termination).
- **Data**: `Dataset`/`DataLoader` with samplers and threaded prefetch, augmentations, synthetic datasets,
  MNIST / Fashion-MNIST downloaders with checksums, char/word/byte-level BPE tokenizers.
- **Production**: int8 weight quantization, HTTP model server with micro-batching, Prometheus metrics and
  health probes, Python client, `axyvora` CLI (`info`, `serve`, `inspect`, `predict`, `benchmark`), Dockerfile.
- **I/O**: pickle-free `save`/`load`, native safetensors reader/writer (incl. bfloat16), checkpoints.
- **Classical ML**: linear models, k-NN, naive Bayes, decision trees, random forests, gradient boosting,
  k-means, DBSCAN, PCA, preprocessing, pipelines, cross-validation, grid search.
- **Tooling**: op-level profiler, model summary, metrics library.
- 16 runnable examples, benchmarks, documentation, CI.

### Known limitations

- CPU execution via NumPy; the CuPy GPU backend is experimental and not covered by CI.
- `vmap` maps with a Python loop; `jacfwd` shares `jacrev`'s implementation.
- Exported graphs cannot have dynamic dimensions that change the op structure (e.g. Python loops over time).
