"""The Python blocks of the documentation run as a reader would run them.

The blocks of one page run in order, in one namespace and in an empty folder. ``SETUP`` holds the few names a page
leaves to the reader ("your model", "your data"), and ``SKIP`` lists every block that does not run here, with the
reason; both find a block by a piece of its text. Pages and blocks that are in neither table just have to run.
Where the comment after an expression starts with a value (``tape.gradient(y, x)  # 27.0``), the result must be that
value, and a ``print`` must print it.
"""

import ast
import contextlib
import glob
import io
import os
import re
import shlex
import socketserver
import tokenize

import numpy as np
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PAGES = ["README.md", "INSTALL.md", "CONTRIBUTING.md", "ARCHITECTURE.md", "usecases/README.md",
         *sorted("docs/" + os.path.basename(p) for p in glob.glob(os.path.join(ROOT, "docs", "*.md")))]

COMMON = """
import numpy as np
import axyvora as ax
import axyvora.nn as nn
import axyvora.nn.functional as F
"""

#: (page, text in the block) -> why it does not run here
SKIP = {
    ("README.md", "from axyvora.train import Trainer, EarlyStopping"): "the tour: tests/test_readme.py runs it",
    ("README.md", "import axyvora.optim.functional as axo"): "the tour: tests/test_readme.py runs it",
    ("README.md", "def objective(trial)"): "the tour: tests/test_readme.py runs it",
    ("README.md", "from axyvora.quantization import quantize_dynamic"): "the tour: tests/test_readme.py runs it",
    ("README.md", 'ax.onnx.export(qmodel'): "the tour: tests/test_readme.py runs it",
    ("INSTALL.md", "%pip install"): "installs from the network",
    ("INSTALL.md", "usecases.run("): "takes seconds; tests/test_usecases.py runs it",
    ("usecases/README.md", "usecases.run("): "takes seconds; tests/test_usecases.py runs it",
    ("docs/usecases.md", 'usecases.run("demand_forecasting"'): "takes seconds; tests/test_usecases.py runs it",
    ("docs/usecases.md", "report.model_card()"): "takes seconds; tests/test_usecases.py runs it",
    ("docs/installation.md", "%pip install"): "installs from the network",
    ("docs/audit.md", "def forward(self, input_)"): "the output of the block above it",
    ("docs/supplychain.md", "create_bundle"): "downloads a release",
    ("docs/compiler-and-gpu.md", 'model.to("cuda")'): "needs an NVIDIA GPU",
    ("docs/numeric.md", "nx.cupy_backend"): "needs an NVIDIA GPU",
    ("docs/deployment.md", 'ModelClient("http://localhost:8080")'): "needs a server on port 8080",
    ("docs/deployment.md", "import tritonclient"): "needs a gRPC server and NVIDIA's client",
    ("docs/data-and-mlops.md", 'write_shards((images, labels)'): "starts processes; tests/test_data_pipeline.py",
    ("docs/data-and-mlops.md", "persistent_workers=True"): "starts processes; tests/test_data_pipeline.py",
    ("docs/extending.md", "ax.library.cpp_op("): "needs a C++ compiler; tests/test_docs.py runs it",
    ("docs/numeric.md", '@nx.jit(backend="numba"'): "compiles for seconds; tests/test_numeric_backends.py",
    ("docs/numeric.md", "nx.dask_backend.local_cluster"): "starts processes; tests/test_numeric_dask.py",
}

#: page -> {text in a block: code to run before that block}; "" runs before the first block
SETUP = {
    "README.md": {
        "resume_from": "train = (np.random.default_rng(0).random((64, 784), dtype=np.float32), np.arange(64) % 10)",
        "ax.firmware.build(": """
import shutil, pytest
ax.Sequential(ax.Linear(10, 16), ax.ReLU(), ax.Linear(16, 3)).save("model.axm")
signal = np.random.default_rng(0).standard_normal(30_000)
if ax.firmware.find_compiler() is None:
    ax.firmware.verify = lambda fw: None
"""},
    "docs/accel.md": {"": """
import pytest
pytest.importorskip("onnxruntime")
model = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 3))
x, big_batch, loss_fn = ax.randn(4, 8), ax.randn(256, 8), F.cross_entropy
xb, yb = ax.randn(32, 8), ax.tensor(np.arange(32) % 3)
class MyRunner(ax.accel.Runner): pass
"""},
    "docs/advanced.md": {"LLMEngine(model": """
from axyvora import finetune
from axyvora.llm import CausalLM, LLMConfig, LLMEngine, SamplingParams
model = CausalLM(LLMConfig(vocab_size=64, hidden_size=16, num_layers=1, num_heads=2))
for name in "ab":
    finetune.apply_lora(model, targets=["q_proj"], r=2, adapter_name=name)
prompts = [[1, 2, 3], [4, 5], [6]]
"""},
    "docs/architecture.md": {"": "from axyvora.autograd import Function\n"
                                 "from axyvora.ops.elementwise import unbroadcast"},
    "docs/audit.md": {"": """
def save(path, seed):
    ax.manual_seed(seed)
    m = nn.Sequential()
    m.add_module("fc1", nn.Linear(4, 8)); m.add_module("fc2", nn.Linear(8, 2))
    return ax.export(m, ax.ones(1, 4), path, dynamic_batch=True)
save("model.axm", 0), save("v1.axm", 0), save("v2.axm", 1)
ax.onnx.export("model.axm", path="model.onnx")
a = b = "v1.axm"
"""},
    "docs/classical-ml.md": {"": "X, y = ax.data.datasets.make_classification(60, seed=0)"},
    "docs/compiler-and-gpu.md": {"": "model, x = nn.Sequential(nn.Linear(8, 8), nn.ReLU()), ax.randn(2, 8)"},
    "docs/data-and-mlops.md": {
        "TrackingCallback": """
from axyvora.data import DataLoader, TensorDataset
from axyvora.serving import ModelServer
x = np.random.default_rng(0).random((128, 8), dtype=np.float32)
y_test = (x.sum(1) > 4).astype(np.int64)
loader, acc, names = DataLoader(TensorDataset(x, y_test), batch_size=64), 0.9, ["low", "high"]
model = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 2))
opt = ax.optim.Adam(model.parameters())
""",
        "DriftDetector(": """
train_features = x_train = x
live_features = x[:50] + 0.5
model_outputs = logits_or_probs = model(ax.tensor(x)).detach().numpy()
model.save("model.axm", example_inputs=x[:1])
"""},
    "docs/deployment.md": {
        "": """
from axyvora.serving import ModelServer
model = nn.Sequential(nn.Linear(4, 16), nn.ReLU(), nn.Linear(16, 3), nn.Softmax(-1))
example_inputs, images = ax.randn(1, 4), np.ones((8, 4), np.float32)
x_batch1 = x_batch2 = images
""",
        "with ModelServer(": """
for path in ("digits.axm", "v1.axm"):
    model.save(path, example_inputs=example_inputs)
ax.onnx.export(model, example_inputs, "v2.onnx", dynamic_batch=True)
"""},
    "docs/distributed-and-recommenders.md": {"save_sharded(": """
model = nn.Linear(2, 3)
optimizer, step = ax.optim.Adam(model.parameters()), 7
"""},
    "docs/explainability-and-privacy.md": {
        "": """
model = nn.Sequential(nn.Conv2d(3, 2, 3, padding=1), nn.ReLU(), nn.Flatten(), nn.Linear(2 * 64, 5))
x, y = ax.rand(6, 3, 8, 8), ax.tensor(np.arange(6) % 5)
""",
        "privacy.PoissonSampler(": """
x_train, y_train = np.random.default_rng(0).random((2560, 3, 8, 8), dtype=np.float32), np.arange(2560) % 5
steps = 20
"""},
    "docs/function-transforms.md": {
        "": """
params = {"w": ax.randn(3, 2), "b": ax.zeros(2)}
x, y = ax.randn(5, 3), ax.randn(5, 2)
def f(params):
    pred = x @ params["w"] + params["b"]
    return ((pred - y) ** 2).mean(), pred
""",
        "ax.jacrev(f)": "f, scalar_f, u, v = ax.tanh, lambda t: (t ** 3).sum(), ax.ones(5, 3), ax.ones(5, 3)",
        "per_example_grads": "xs, ys = x, y",
        "register_pytree_node": """
w = w1 = w2 = ax.ones(2)
class MyClass: pass
flatten_fn, unflatten_fn = lambda o: ((), None), lambda aux, children: MyClass()
""",
        "categorical(key": "logits = ax.randn(4, 3)",
        "tx.init(params)": "grads = params",
        "functional_call(model": "model, y = nn.Linear(3, 2), ax.tensor([0, 1, 0, 1, 1])"},
    "docs/llm.md": {
        "": """
from axyvora import llm
from axyvora.llm.tokenizer import bytes_to_unicode
base_path = "path/to/checkpoint"
llm.save_pretrained(llm.CausalLM(llm.LLMConfig(vocab_size=256, hidden_size=16, num_layers=1, num_heads=2)), base_path)
llm.ByteLevelBPETokenizer({c: i for i, c in enumerate(bytes_to_unicode().values())}, []).save(base_path)
""",
        "MixedPrecisionOptimizer(": """
model, loss_fn = nn.Linear(4, 2), F.cross_entropy
loader = [(np.ones((8, 4), np.float32), np.zeros(8, np.int64))]
"""},
    "docs/neural-networks.md": {"safetensors.torch": """
import pytest
pytest.importorskip("safetensors.torch")
torch = pytest.importorskip("torch")
torch_model, model = torch.nn.Linear(4, 2), nn.Linear(4, 2)
"""},
    "docs/numeric.md": {
        "nx.grad(energy)": "import pytest; pytest.importorskip('jax')",
        "example_dataset": "import pytest; pytest.importorskip('xarray'); pytest.importorskip('dask')",
        "import sympy": "import pytest; pytest.importorskip('sympy'); pytest.importorskip('jax')"},
    "docs/onnx.md": {
        'path="model.onnx")\nax.onnx': "ax.export(model, x, 'model.axm', dynamic_batch=True)",
        "import onnxruntime": """
import pytest; pytest.importorskip("onnxruntime")
batch = np.ones((2, 1, 28, 28), np.float32)
"""},
    "docs/performance.md": {"": "model, x = nn.Linear(4, 2), ax.randn(3, 4)"},
    "docs/research.md": {
        "": """
x, model = ax.randn(16, 512), nn.MoE(512, 16, num_experts=2)
model(x)
task_loss = lambda y: (y ** 2).mean()
""",
        "def objective(trial)": """
def build(hidden, layers, dropout, lr):
    m = nn.Sequential(nn.Linear(2, 8), nn.Dropout(dropout), nn.Linear(8, 1))
    return m, ax.optim.Adam(m.parameters(), lr=lr)
def val_loss(m): return (m(ax.ones(4, 2)) ** 2).mean().item()
def train_one_epoch(m, opt): opt.zero_grad(); (m(ax.ones(4, 2)) ** 2).mean().backward(); opt.step()
""",
        "AveragedModel(": """
X, Y = ax.data.datasets.make_spirals(64, seed=0)
model = nn.Sequential(nn.Linear(2, 8), nn.BatchNorm1d(8), nn.ReLU(), nn.Linear(8, 3))
opt, loss = ax.optim.SGD(model.parameters(), lr=0.1), nn.CrossEntropyLoss()
train = train_loader = ax.data.DataLoader(ax.data.TensorDataset(X, Y), batch_size=32)
"""},
    "docs/scientific-and-probabilistic.md": {"": """
mu, logvar, decoder = ax.zeros(4, 2, requires_grad=True), ax.zeros(4, 2), nn.Linear(2, 6)
x, net = (ax.rand(4, 6) > 0.5).astype("float32"), nn.Linear(2, 2)
func, y0, t = lambda t, y: net(y), ax.tensor([1.0, 0.0]), ax.linspace(0.0, 1.0, 5)
"""},
    "docs/tensorflow-style.md": {
        "tape.gradient(loss, params)": """
x3, x, y = ax.tensor(3.0), ax.randn(4, 2), ax.randn(4, 1)
model, loss_fn = nn.Linear(2, 1), F.mse_loss
optimizer = ax.optim.SGD(model.parameters(), lr=0.1)
""",
        "as outer:": "x = x3",
        "ax.ragged.constant": "embedding = nn.Embedding(50, 8)",
        "Normalization()": "train_x, texts = np.random.default_rng(0).random((20, 8)), ['a great movie', 'bad']",
        "from_tensor_slices": "x, y, augment = np.ones((300, 4)), np.zeros(300), lambda a, b: (a * 2, b)"},
    "docs/training.md": {
        "": """
model = nn.Module()
model.body, model.head = nn.Linear(2, 8), nn.Linear(8, 3)
model.forward = lambda x: model.head(model.body(x))
X, y = ax.data.datasets.make_spirals(90, n_classes=3, seed=0)
""",
        "ModelCheckpoint(": """
optimizer = opt
scheduler = ax.optim.lr_scheduler.StepLR(opt, 10)
train_loader = val_loader = test_loader = ax.data.DataLoader(ax.data.TensorDataset(X, y), batch_size=32)
X_new = X[:5]
""",
        "BPETokenizer.train(": """
with open("corpus.txt", "w", encoding="utf-8") as f:
    f.write("hello world, the quick brown fox " * 20)
"""},
    "docs/viewer.md": {"": """
import functools
model, x = nn.Sequential(nn.Linear(4, 8), nn.ReLU()), np.ones((2, 4), np.float32)
ax.export(model, x, "model.axm", dynamic_batch=True), ax.onnx.export(model, x, "model.onnx", dynamic_batch=True)
monkeypatch.setattr(ax.viewer, "serve", functools.partial(ax.viewer.serve, browse=False, block=False))
"""},
}


def python_blocks(page):
    """``[(first line number, code)]`` of the page's Python blocks (those inside a list item too)."""
    with open(os.path.join(ROOT, page), encoding="utf-8") as f:
        text = f.read()
    out = []
    for m in re.finditer(r"^( *)```python\n(.*?)^ *```", text, flags=re.S | re.M):
        code = "".join(ln[len(m[1]):] if ln.strip() else ln for ln in m[2].splitlines(True))
        out.append((text[:m.start(2)].count("\n") + 1, code))
    return out


def stated_value(note):
    """The value a comment starts with (``[2, 1, 0, 3]   (rows)`` -> the list), or None."""
    note = note[7:] if note.startswith("tensor(") else note
    if not re.match(r"[\[({]|-?\d", note):
        return None
    for end in range(len(note), 0, -1):
        try:
            tree = ast.parse(re.sub(r"\bnan\b", "None", note[:end].strip().rstrip(":,")), mode="eval")
            value = ast.literal_eval(tree)
        except (SyntaxError, ValueError):
            continue
        rest = note[end:]
        return None if "Ellipsis" in repr(value) or not re.match(r"$|[\s:,)]", rest) else value
    return None


def check(statement, note, value, printed, where):
    if printed is not None:
        if stated_value(note) is not None and re.match(r"tensor\(|\[|-?\d+(\.\d+)?$", note):
            assert printed.strip().startswith(note), f"{where}: printed {printed.strip()!r}, the comment says {note!r}"
        return
    want = stated_value(note)
    if want is None or isinstance(want, (dict, set)):
        return
    if hasattr(value, "to_list"):
        value = value.to_list()
    got = value.numpy() if hasattr(value, "numpy") else np.asarray(value)
    assert np.allclose(got.astype(float), np.array(want, dtype=float), rtol=1e-4, equal_nan=True), (
        f"{where}: {ast.unparse(statement)} is {value!r}, the comment says {note!r}")


def run_block(code, line, page, ns):
    tree = ast.parse(code)
    notes = {t.start[0]: t.string.lstrip("# ") for t in tokenize.generate_tokens(io.StringIO(code).readline)
             if t.type == tokenize.COMMENT}
    ast.increment_lineno(tree, line - 1)
    for st in tree.body:
        if not isinstance(st, ast.Expr):
            exec(compile(ast.Module([st], []), page, "exec"), ns)
            continue
        out = io.StringIO()
        is_print = isinstance(st.value, ast.Call) and getattr(st.value.func, "id", "") == "print"
        with contextlib.redirect_stdout(out):
            value = eval(compile(ast.Expression(st.value), page, "eval"), ns)
        note = notes.get(st.end_lineno - line + 1)
        if note:
            check(st, note, value, out.getvalue() if is_print else None, f"{page}:{st.lineno}")


@pytest.mark.parametrize("page", [p for p in PAGES if python_blocks(p)])
def test_page_runs(page, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("AXYVORA_CACHE_DIR", str(tmp_path / "cache"))
    bind = socketserver.TCPServer.server_bind

    def any_free_port(server):
        server.server_address = ("127.0.0.1", 0)
        bind(server)

    monkeypatch.setattr(socketserver.TCPServer, "server_bind", any_free_port)
    ns = {"__name__": "docs", "monkeypatch": monkeypatch}
    setup = SETUP.get(page, {})
    exec(COMMON + setup.get("", ""), ns)
    for line, code in python_blocks(page):
        if any(p == page and text in code for p, text in SKIP):
            continue
        for text, before in setup.items():
            if text and text in code:
                exec(compile(before, f"SETUP of {page}", "exec"), ns)
        run_block(code, line, page, ns)


def test_tables_match_the_pages():
    """An entry whose block was removed or rewritten must go, or it hides the block that replaced it."""
    keys = [*SKIP, *((page, text) for page, blocks in SETUP.items() for text in blocks if text)]
    stale = [k for k in keys if sum(k[1] in code for _, code in python_blocks(k[0])) != 1]
    assert not stale


def test_a_wrong_comment_is_noticed():
    ns = {"np": np}
    run_block("np.arange(3)    # [0, 1, 2]  (whole numbers)\nprint(1 + 1)  # 2\n", 1, "page", ns)
    for wrong in ("np.arange(3)  # [0, 1, 3]", "print(1 + 1)  # 3"):
        with pytest.raises(AssertionError, match="the comment says"):
            run_block(wrong, 1, "page", ns)


MARKDOWN = [*PAGES, "ROADMAP.md", "SECURITY.md", "CHANGELOG.md", "API_REFERENCE.md", "BENCHMARKS.md", "RELEASING.md",
            "CODE_OF_CONDUCT.md", "requirements/README.md", "examples/README.md"]
REPO_URL = re.compile(r"https://github\.com/[\w-]+/[\w-]+/(?:blob|tree)/main/")


def read(page):
    with open(os.path.join(ROOT, page), encoding="utf-8") as f:
        return f.read()


def anchors(page):
    """The heading ids of a page, with the rules GitHub and MkDocs share."""
    out = set()
    for title in re.findall(r"^#{1,6} +(.+?) *$", re.sub(r"^ *```.*?^ *```", "", read(page), flags=re.S | re.M), re.M):
        explicit = re.search(r"\{ *#([\w-]+) *\}", title)
        title = re.sub(r"\[([^]]*)\]\([^)]*\)", r"\1", title)
        slug = re.sub(r"[^\w\- ]", "", title.lower()).strip()
        out |= {explicit[1] if explicit else "", slug.replace(" ", "-"), re.sub(r"[-\s]+", "-", slug)}
    return out | set(re.findall(r'(?:id|name)="([^"]+)"', read(page)))


@pytest.mark.parametrize("page", [p for p in MARKDOWN if os.path.exists(os.path.join(ROOT, p))])
def test_links_lead_somewhere(page):
    text = re.sub(r"^ *```.*?^ *```", "", read(page), flags=re.S | re.M)
    broken = []
    for link in re.findall(r"\]\(([^)\s]+)\)", text) + re.findall(r'(?:href|src)="([^"]+)"', text):
        in_repo = REPO_URL.match(link)
        if re.match(r"[a-z]+:", link) and not in_repo:
            continue
        path, _, anchor = (link[in_repo.end():] if in_repo else link).partition("#")
        base = "" if in_repo else os.path.dirname(page)
        target = os.path.normpath(os.path.join(base, path)) if path else page
        if not os.path.exists(os.path.join(ROOT, target)):
            broken.append(link)
        elif anchor and target.endswith(".md") and anchor not in anchors(target):
            broken.append(link)
    assert not broken


def shell_commands(page):
    """``[(line number, command)]`` of the page's shell blocks, with continued lines joined and comments cut."""
    out, text = [], read(page)
    for m in re.finditer(r"^ *```(?:bash|sh|shell|console|powershell)\n(.*?)^ *```", text, flags=re.S | re.M):
        line = text[:m.start(1)].count("\n") + 1
        for command in re.sub(r"[\\`]\n", "  ", m[1]).splitlines():
            out.append((line, re.sub(r"^\$ ", "", command.strip())))
    return out


@pytest.mark.parametrize("page", [p for p in MARKDOWN if os.path.exists(os.path.join(ROOT, p))])
def test_commands_exist(page):
    """Every ``axyvora ...`` line is accepted by the command line, and every script it names is there."""
    from axyvora.cli import build_parser
    wrong = []
    for line, command in shell_commands(page):
        try:
            words = shlex.split(command, comments=True)
        except ValueError:
            continue    # a quote that spans lines: a small script, not a command
        stop = next((i for i, w in enumerate(words) if w in ("&&", "||", "|", ";", "&", ">")), len(words))
        words = words[:stop]
        if words[:1] == ["axyvora"] and "..." not in words and not any(w.startswith("[") for w in words):
            err = io.StringIO()
            try:
                with contextlib.redirect_stderr(err), contextlib.redirect_stdout(err):
                    build_parser().parse_args(words[1:])
            except SystemExit as e:
                if e.code:
                    wrong.append(f"{page}:{line}: {command}: {err.getvalue().strip().splitlines()[-1]}")
        wrong += [f"{page}:{line}: no {w}" for w in words
                  if re.match(r"(examples|benchmarks|tools|scripts|usecases)/[\w/.-]+\.\w+$", w)
                  and not os.path.exists(os.path.join(ROOT, w))]
    assert not wrong


def test_index_and_navigation_name_every_guide():
    guides = {p[len("docs/"):] for p in PAGES if p.startswith("docs/")} - {"index.md"}
    index = {link.partition("#")[0] for link in re.findall(r"\]\(([\w-]+\.md[^)]*)\)", read("docs/index.md"))}
    assert guides - index == set()
    assert guides == set(re.findall(r"[\w-]+\.md", read("mkdocs.yml").partition("\nnav:")[2])) - {"index.md"}


def test_guides_state_the_right_number_of_facets():
    from axyvora._facets import FACETS
    stated = {(p, n) for p in PAGES if p.startswith("docs/") for n in re.findall(r"\b(\d+) facets", read(p))}
    assert stated and {n for _, n in stated} == {str(len(FACETS))}, stated
