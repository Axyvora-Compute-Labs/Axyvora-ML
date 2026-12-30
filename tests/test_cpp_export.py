"""deploy.to_cpp: self-contained C++17 headers, compiled with the system compiler and checked against the model.

Every model of the JavaScript exporter's tests is compiled into one executable (one object file
per model, built in parallel), which runs them all once; each test then checks one model's output.
"""

import copy
import os
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

import axyvora as ax
import axyvora.nn as nn
from axyvora import _chain, _cpp, library
from axyvora._chain import ChainError
from test_javascript import (
    ACTS,
    ALL_ACTIVATIONS,
    CNNS,
    SEQUENCE,
    X,
    _Math,
    _Mixed,
    _mlp,
    _TextClassifier,
)

CXX = library.find_cxx()
needs_cxx = pytest.mark.skipif(CXX is None, reason="needs a C++ compiler (c++, clang++ or g++; or $CXX)")
FLAGS = ["-std=c++17", "-O2", "-Wall", "-Wextra", "-Wpedantic"]


def _rng(seed, *shape, scale=1.0):
    return (scale * np.random.default_rng(seed).normal(size=shape)).astype(np.float32)


def _dequantized_copy(model):
    """The model with the weights int8 export computes with: each output row rounded to int8 and scaled back."""
    ref = copy.deepcopy(model)
    state = {}
    for key, value in ref.state_dict().items():
        w = np.asarray(value.numpy() if hasattr(value, "numpy") else value)
        if key.endswith("weight") and w.ndim >= 2:
            q, s = _chain.quantize_rows(w.reshape(w.shape[0], -1))
            w = (q.astype(np.float32) * s[:, None]).reshape(w.shape)
        state[key] = w
    ref.load_state_dict(state)
    return ref


class _Classify(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(6, 4)

    def forward(self, x):
        return self.fc(x).argmax(axis=-1)


class _Tile(nn.Module):
    def forward(self, x):
        return ax.tile(x, (1, 2, 3)) + ax.repeat(ax.repeat(x, 2, axis=1), 3, axis=2)


def _cases():
    """name -> (model, example input for the export, test input, reference output, to_cpp keywords, rtol, atol)."""
    out = {}

    def add(name, model, x, example=None, ref=None, rtol=1e-4, atol=1e-5, **kw):
        model.eval()
        if ref is None:
            ref = model(ax.tensor(x)).numpy()
        out[name] = (model, x[:2] if example is None else example, x, np.asarray(ref, np.float32), kw, rtol, atol)

    for act in ACTS:
        add("mlp-" + type(act).__name__ + getattr(act, "approximate", ""), _mlp(act), X, rtol=1e-5, atol=1e-6)
    ax.manual_seed(1)
    add("flatten-softmax", nn.Sequential(nn.Flatten(), nn.Linear(6, 5), nn.Tanh(), nn.Linear(5, 4),
                                         nn.Softmax(dim=-1)), X.reshape(7, 2, 3), rtol=1e-5, atol=1e-6)
    ax.manual_seed(2)
    deep = nn.Sequential(nn.Linear(6, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 3)).eval()
    add("mlp-int8", deep, X, ref=_chain.run(_chain.dequantized(_chain.lower(deep, X[:1])), X), quantize="int8")
    for name, make in CNNS.items():
        ax.manual_seed(3)
        add("cnn-" + name, make(), _rng(3, 5, 3, 12, 12))
    ax.manual_seed(4)
    x1d = _rng(4, 5, 4, 20)
    add("conv1d", nn.Sequential(nn.Conv1d(4, 6, 5, padding=2), nn.BatchNorm1d(6), nn.ELU(), nn.MaxPool1d(2),
                                nn.AvgPool1d(2), nn.Flatten(), nn.Linear(30, 3)), x1d)
    add("conv1d-strided", nn.Sequential(nn.Conv1d(4, 6, 3, stride=2), nn.AdaptiveAvgPool1d(2), nn.Flatten()), x1d)
    ax.manual_seed(5)
    qcnn = nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), nn.ReLU(), nn.Conv2d(8, 8, 3, groups=2), nn.ReLU(),
                         nn.ConvTranspose2d(8, 4, 2, stride=2), nn.Flatten(), nn.Linear(4 * 20 * 20, 5)).eval()
    xq = _rng(5, 4, 3, 12, 12)
    add("cnn-int8", qcnn, xq, ref=_dequantized_copy(qcnn)(ax.tensor(xq)).numpy(), quantize="int8")
    for name, make in SEQUENCE.items():
        ax.manual_seed(6)
        add("seq-" + name, make(), _rng(6, 5, 4, 3))
    ax.manual_seed(7)
    ids = np.random.default_rng(7).integers(0, 20, size=(5, 6))
    add("text-classifier", _TextClassifier(), ids)
    ax.manual_seed(8)
    x8 = _rng(8, 5, 4, 8)
    add("mixed", _Mixed(), x8)
    add("activations", nn.Sequential(nn.Linear(8, 8), nn.Hardtanh(), nn.PReLU(), nn.Softplus(), nn.CELU(), nn.GLU()),
        x8)
    for name in ALL_ACTIVATIONS + ["Threshold"]:
        act = nn.Threshold(0.1, 20.0) if name == "Threshold" else getattr(nn, name)()
        ax.manual_seed(13)
        add("act-" + name, nn.Sequential(nn.Linear(8, 8), act), _rng(13, 5, 3, 8, scale=3.0))
    ax.manual_seed(14)
    add("math", _Math(), _rng(14, 5, 6))
    add("conv-transpose-1d", nn.Sequential(nn.Conv1d(2, 3, 3), nn.ConvTranspose1d(3, 2, 3, stride=2, padding=1)),
        _rng(15, 5, 2, 9))
    add("tile-repeat", _Tile(), _rng(16, 5, 2, 3))
    ax.manual_seed(9)
    add("argmax", _Classify(), X)
    ax.manual_seed(11)
    fixed = nn.Sequential(nn.Conv2d(3, 4, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Flatten(),
                          nn.Linear(4 * 36, 3)).eval()
    x11 = _rng(11, 5, 3, 12, 12)
    add("static-batch-1", fixed, x11, example=ax.export(fixed, x11[:1]), rtol=1e-5, atol=1e-6)
    add("static-batch-4", fixed, x11, example=ax.export(fixed, x11[:4]), rtol=1e-5, atol=1e-6)
    return out


CASE = """\
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>
#include "{header}"

// Runs the model; checks a Session's repeated calls, a batch of 1 first, and the size check. "ok" or the problem.
std::string {fn}(const std::vector<float>& x, std::vector<float>& y, std::string& info) {{
  namespace m = {ns};
  info = std::to_string(m::INPUT_SIZE) + " " + std::to_string(m::OUTPUT_SIZE) + " " + (m::QUANTIZED ? "1" : "0") +
         " " + std::to_string(m::OUTPUT_SHAPE.size());
  try {{
    y = m::predict(x);
    const std::size_t batch = x.size() / m::INPUT_SIZE, bytes = m::OUTPUT_SIZE * sizeof(float);
    m::Session s;
    std::vector<float> one(m::OUTPUT_SIZE), all(batch * m::OUTPUT_SIZE), again(batch * m::OUTPUT_SIZE);
    s.run(x.data(), 1, one.data());
    s.run(x.data(), batch, all.data());
    s.run(x.data(), batch, again.data());
    if (std::memcmp(all.data(), y.data(), batch * bytes) != 0) return "a Session differs from predict";
    if (std::memcmp(again.data(), y.data(), batch * bytes) != 0) return "a repeated call differs";
    for (std::size_t i = 0; i < m::OUTPUT_SIZE; ++i) {{  // equal up to rounding: tiles of other shapes fuse
      const float d = one[i] - y[i];                       // multiply-adds (FMA) differently
      if (!(std::abs(d) <= 1e-6f + 1e-5f * std::abs(y[i])) && !(one[i] != one[i] && y[i] != y[i]))
        return "batch 1 differs from the first row of the batch";
    }}
    if (m::INPUT_SIZE > 1) {{
      try {{
        m::predict(std::vector<float>(m::INPUT_SIZE + 1));
        return "a bad input size was accepted";
      }} catch (const std::invalid_argument& e) {{
        if (std::string(e.what()).find("expected a multiple of " + std::to_string(m::INPUT_SIZE)) ==
            std::string::npos) {{
          return std::string("bad size message: ") + e.what();
        }}
      }}
    }}
    return "ok";
  }} catch (const std::exception& e) {{
    return std::string("error: ") + e.what();
  }}
}}
"""

MAIN = """\
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

{decls}
typedef std::string (*Case)(const std::vector<float>&, std::vector<float>&, std::string&);
static const Case CASES[] = {{{fns}}};

// argv[1]: a manifest of lines "case input.bin output.bin"; prints "status<TAB>info" per line.
int main(int argc, char** argv) {{
  if (argc != 2) return 2;
  std::ifstream manifest(argv[1]);
  int index;
  std::string in, out;
  while (manifest >> index >> in >> out) {{
    std::ifstream f(in, std::ios::binary | std::ios::ate);
    std::vector<float> x(static_cast<std::size_t>(f.tellg()) / sizeof(float)), y;
    f.seekg(0);
    f.read(reinterpret_cast<char*>(x.data()), static_cast<std::streamsize>(x.size() * sizeof(float)));
    std::string info, status = CASES[index](x, y, info);
    std::ofstream(out, std::ios::binary).write(reinterpret_cast<const char*>(y.data()),
                                               static_cast<std::streamsize>(y.size() * sizeof(float)));
    std::printf("%s\\t%s\\n", status.c_str(), info.c_str());
  }}
  return 0;
}}
"""


def _exe(d):
    return os.path.join(d, "zoo.exe" if os.name == "nt" else "zoo")


def _build(d, n, flags):
    """Compile case_0.cpp ... and main.cpp in parallel, then link. Returns the compilers' stderr."""
    def compile_one(src):
        obj = src[:-4] + ".o"
        proc = subprocess.run(CXX.split() + flags + ["-c", src, "-o", obj], capture_output=True, text=True,
                              timeout=900)
        assert proc.returncode == 0, f"{src}:\n{proc.stderr[-4000:]}"
        return obj, proc.stderr

    srcs = [os.path.join(d, f"case_{i}.cpp") for i in range(n)] + [os.path.join(d, "main.cpp")]
    with ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 2)) as pool:
        done = list(pool.map(compile_one, srcs))
    link = subprocess.run(CXX.split() + flags + [o for o, _ in done] + ["-o", _exe(d)], capture_output=True,
                          text=True, timeout=900)
    assert link.returncode == 0, link.stderr[-4000:]
    return "".join(err for _, err in done) + link.stderr


def _run(d, jobs):
    """jobs: [(case index, input array)] -> [(status, info, output)]"""
    lines = []
    for k, (i, x) in enumerate(jobs):
        np.ascontiguousarray(x, dtype="<f4").tofile(os.path.join(d, f"in_{k}.bin"))
        lines.append(f"{i} {os.path.join(d, f'in_{k}.bin')} {os.path.join(d, f'out_{k}.bin')}")
    with open(os.path.join(d, "manifest.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    proc = subprocess.run([_exe(d), os.path.join(d, "manifest.txt")], capture_output=True, text=True, timeout=600)
    assert proc.returncode == 0, proc.stderr[-4000:]
    rows = proc.stdout.splitlines()
    assert len(rows) == len(jobs), proc.stdout
    out = []
    for k, row in enumerate(rows):
        status, info = row.split("\t")
        out.append((status, info, np.fromfile(os.path.join(d, f"out_{k}.bin"), dtype="<f4")))
    return out, proc.stderr


@pytest.fixture(scope="module")
def zoo(tmp_path_factory):
    if CXX is None:
        pytest.skip("needs a C++ compiler")
    d = str(tmp_path_factory.mktemp("cpp_zoo"))
    cases = _cases()
    names = list(cases)
    for i, name in enumerate(names):
        model, example, _, _, kw, _, _ = cases[name]
        if isinstance(example, ax.deploy.ExportedProgram):  # exported with a fixed batch
            model, example = example, None
        _cpp.to_cpp(model, example, os.path.join(d, f"m{i}.hpp"), name=f"zoo::m{i}", **kw)
        with open(os.path.join(d, f"case_{i}.cpp"), "w") as f:
            f.write(CASE.format(header=f"m{i}.hpp", fn=f"case_{i}", ns=f"zoo::m{i}"))
    with open(os.path.join(d, "main.cpp"), "w") as f:
        f.write(MAIN.format(decls="".join(f"std::string case_{i}(const std::vector<float>&, std::vector<float>&, "
                                          f"std::string&);\n" for i in range(len(names))),
                            fns=", ".join(f"case_{i}" for i in range(len(names)))))
    warnings = _build(d, len(names), FLAGS)
    jobs = [(i, cases[name][2]) for i, name in enumerate(names)]
    bad_ids = [(names.index("text-classifier"), np.array([[i] * 6], np.float32)) for i in (25, -1)]
    results, _ = _run(d, jobs + bad_ids)
    return {"dir": d, "cases": cases, "names": names, "results": dict(zip(names, results)),
            "bad_ids": results[-2:], "warnings": warnings}


# --------------------------------------------------------------------------- #
# the model zoo
# --------------------------------------------------------------------------- #
@needs_cxx
@pytest.mark.parametrize("name", list(_cases()))
def test_every_model_matches_python(zoo, name):
    _, _, x, ref, kw, rtol, atol = zoo["cases"][name]
    status, info, y = zoo["results"][name]
    assert status == "ok", status
    np.testing.assert_allclose(y.reshape(ref.shape), ref, rtol=rtol, atol=atol)
    nin, nout, q, orank = (int(v) for v in info.split())
    assert nin == int(np.prod(x.shape[1:])) and nout == int(np.prod(ref.shape[1:]))
    assert q == (kw.get("quantize") == "int8") and orank == ref.ndim - 1


@needs_cxx
def test_the_headers_compile_without_warnings(zoo):
    assert "warning" not in zoo["warnings"], zoo["warnings"][:4000]


@needs_cxx
def test_an_embedding_index_outside_the_table_throws(zoo):
    assert [status for status, _, _ in zoo["bad_ids"]] == [
        f"error: index {i} is not a row of a 20-row table" for i in (25, -1)]


@needs_cxx
def test_int8_headers_are_smaller(zoo):
    d, names = zoo["dir"], zoo["names"]
    q = os.path.getsize(os.path.join(d, f"m{names.index('mlp-int8')}.hpp"))
    model, example = zoo["cases"]["mlp-int8"][:2]
    full = len(_cpp.to_cpp(model, example))
    assert q < 0.5 * full


@needs_cxx
@pytest.mark.skipif(os.name == "nt", reason="sanitizers: not with the Windows toolchains")
def test_the_zoo_is_clean_under_address_and_undefined_behaviour_sanitizers(zoo, tmp_path):
    """The generated code and the runtime under ASan + UBSan: out-of-bounds reads, overflow, misaligned access."""
    flags = ["-std=c++17", "-O1", "-g", "-fsanitize=address,undefined", "-fno-sanitize-recover=all",
             "-fno-omit-frame-pointer"]
    probe = tmp_path / "probe.cpp"
    probe.write_text("int main() { return 0; }\n")
    if subprocess.run(CXX.split() + flags + [str(probe), "-o", str(tmp_path / "probe")],
                      capture_output=True).returncode != 0:
        pytest.skip("this compiler has no AddressSanitizer / UBSan")
    d, names = zoo["dir"], zoo["names"]
    for f in os.listdir(d):
        if f.endswith((".hpp", ".cpp")):
            (tmp_path / f).write_bytes(open(os.path.join(d, f), "rb").read())
    _build(str(tmp_path), len(names), flags)
    results, stderr = _run(str(tmp_path), [(i, zoo["cases"][n][2]) for i, n in enumerate(names)])
    assert "runtime error" not in stderr and "AddressSanitizer" not in stderr, stderr[-4000:]
    for name, (status, _, y) in zip(names, results):
        assert status == "ok", (name, status)
        assert np.array_equal(y.view(np.uint32), zoo["results"][name][2].view(np.uint32)) or \
            np.allclose(y, zoo["results"][name][2], rtol=1e-5, atol=1e-6, equal_nan=True), name


# --------------------------------------------------------------------------- #
# the header
# --------------------------------------------------------------------------- #
@needs_cxx
def test_one_header_in_two_files_links_and_two_models_coexist(tmp_path):
    """Inline functions and variables: one definition across translation units; one namespace per model."""
    a = _mlp(nn.ReLU())
    _cpp.to_cpp(a, X[:1], str(tmp_path / "a.hpp"), name="first")
    _cpp.to_cpp(_mlp(nn.Tanh()), X[:1], str(tmp_path / "b.hpp"), name="vision::second")
    (tmp_path / "one.cpp").write_text('#include "a.hpp"\n#include "b.hpp"\n'
                                      "std::vector<float> run_one(const std::vector<float>& x) "
                                      "{ return first::predict(x); }\n")
    (tmp_path / "two.cpp").write_text(
        '#include <cstdio>\n#include "a.hpp"\n#include "b.hpp"\n'
        "std::vector<float> run_one(const std::vector<float>& x);\n"
        "int main() {\n  std::vector<float> x(first::INPUT_SIZE, 0.5f);\n"
        "  std::vector<float> p = run_one(x), q = first::predict(x), r = vision::second::predict(x);\n"
        "  std::printf(\"%d %zu\\n\", p == q && r != q, r.size());\n}\n")
    exe = str(tmp_path / ("two.exe" if os.name == "nt" else "two"))
    proc = subprocess.run(CXX.split() + FLAGS + [str(tmp_path / "one.cpp"), str(tmp_path / "two.cpp"), "-o", exe],
                          capture_output=True, text=True, timeout=300)
    assert proc.returncode == 0, proc.stderr
    assert subprocess.run([exe], capture_output=True, text=True, timeout=60).stdout.split() == ["1", "3"]


def test_float_literals_are_exact():
    special = np.array([0.1, 1 / 3, 1e-45, -0.0, 3.4028235e38, -3.4028235e38, 1.1754944e-38, 16777216.0, 5.0, 1e20,
                        np.inf, -np.inf], np.float32)
    values = np.concatenate([special, np.random.default_rng(0).normal(size=5000).astype(np.float32),
                             np.random.default_rng(1).integers(-2**31, 2**31, 5000).astype(np.int64)
                             .astype(np.uint32).view(np.float32)])
    values = values[np.isfinite(values) | np.isinf(values)]  # NaN payloads are not kept: NaN is written by name
    with np.printoptions(legacy="1.13"):  # a user's print options must not change the literals
        text = _cpp._values(values)
    toks = [t.strip() for t in text.replace("\n", "").split(",")]
    back = np.array([np.inf if t == "kInf" else -np.inf if t == "-kInf" else np.float32(t[:-1]) for t in toks],
                    np.float32)
    assert np.array_equal(back.view(np.uint32), values.view(np.uint32))
    assert _cpp._flit(np.nan) == "kNaN" and _cpp._flit(2) == "2.0f" and _cpp._flit(-0.5) == "-0.5f"


def test_names_and_arguments_are_checked():
    model = _mlp(nn.ReLU())
    for bad in ("2d", "my-model", "class", "std", "a::", "a__b", "_Upper", ""):
        with pytest.raises(ValueError, match="namespace"):
            _cpp.to_cpp(model, X[:1], name=bad)
    with pytest.raises(ValueError, match="quantize"):
        ax.deploy.to_cpp(model, X[:1], quantize="int4")
    with pytest.raises(ChainError, match="example_inputs"):
        ax.deploy.to_cpp(model)
    with pytest.raises(ChainError, match="not supported by the C\\+\\+ exporter"):
        ax.deploy.to_cpp(_Det(), np.ones((2, 3, 3), np.float32))


class _Det(nn.Module):
    def forward(self, x):
        return ax.linalg.det(x)


def test_the_header_is_self_contained_and_written_atomically(tmp_path):
    path = tmp_path / "scorer.hpp"
    source = ax.deploy.to_cpp(_mlp(nn.ReLU()), X[:1], str(path), name="scorer")
    assert source.startswith("// scorer: generated by Axyvora ML")
    assert path.read_text() == source and not (tmp_path / "scorer.hpp.tmp").exists()
    includes = set(re.findall(r"#include <([a-z]+)>", source))
    assert includes <= {"algorithm", "array", "cmath", "cstddef", "cstdint", "limits", "stdexcept", "string",
                        "vector"}
    assert not re.search(r'^#include "', source, re.M) and "AXYVORA_SCORER_HPP_" in source
    assert '//   #include "scorer.hpp"' in source
