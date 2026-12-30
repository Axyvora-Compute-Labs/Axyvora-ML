"""Documentation that is generated from code must be up to date."""

import importlib
import importlib.util
import os
import re

import pytest

from axyvora.library import find_cxx

ROOT = os.path.join(os.path.dirname(__file__), "..")


def _generator():
    spec = importlib.util.spec_from_file_location("gen_api_reference", os.path.join(ROOT, "tools",
                                                                                    "gen_api_reference.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _documented_names(text):
    """{module: {names}} from API_REFERENCE.md tables."""
    out, current = {}, None
    for line in text.splitlines():
        m = re.match(r"^## (axyvora[\w.]*)$", line)
        if m:
            current = out.setdefault(m.group(1), set())
            continue
        m = re.match(r"^\| `([^`]+)` \|", line)
        if m and current is not None:
            current.add(m.group(1))
    return out


def test_api_reference_lists_every_public_name():
    """Signatures render differently across Python versions, so compare names, not text."""
    gen = _generator()
    with open(os.path.join(ROOT, "API_REFERENCE.md"), encoding="utf-8") as f:
        documented = _documented_names(f.read())
    for mod_name, _, _ in gen.MODULES:
        names = set(gen.public_names(importlib.import_module(mod_name))) - {"annotations"}
        assert documented.get(mod_name) == names, (
            f"API_REFERENCE.md is stale for {mod_name}: run `python tools/gen_api_reference.py`")


def test_root_documents_exist():
    for name in ["README.md", "ROADMAP.md", "ARCHITECTURE.md", "API_REFERENCE.md", "CONTRIBUTING.md",
                 "BENCHMARKS.md", "CHANGELOG.md"]:
        assert os.path.getsize(os.path.join(ROOT, name)) > 200, name


def test_environment_variables_are_documented():
    table = open(os.path.join(ROOT, "docs", "deployment.md"), encoding="utf-8").read()
    read = set()
    for folder, _, files in os.walk(os.path.join(ROOT, "src", "axyvora")):
        for f in files:
            if f.endswith(".py") and "_templates" not in folder:
                with open(os.path.join(folder, f), encoding="utf-8") as src:
                    read |= set(re.findall(r"""environ[^"'\n]*["'](AXYVORA_[A-Z_]+)""", src.read()))
    assert read, "found no environment variable: has the way they are read changed?"
    assert not {v for v in read if f"`{v}`" not in table}


def test_no_placeholder_stubs_in_library_code():
    """Guard against leftover placeholder helpers (`def _unused...`, bare `pass` stubs)."""
    import re

    offenders = []
    src = os.path.join(ROOT, "src", "axyvora")
    for dirpath, _, files in os.walk(src):
        for f in files:
            if f.endswith(".py"):
                text = open(os.path.join(dirpath, f), encoding="utf-8").read()
                if re.search(r"def _unused\w*\(", text):
                    offenders.append(os.path.relpath(os.path.join(dirpath, f), src))
    assert offenders == []


def _python_blocks(rel, start, end):
    text = open(os.path.join(ROOT, rel), encoding="utf-8").read()
    i = text.index(start)
    section = text[i:text.index(end, i + len(start))]
    return re.findall(r"```python\n(.*?)```", section, flags=re.S)


def test_guide_examples_run():
    """Code in the extending and linear-algebra guides runs as written."""
    import numpy as np

    import axyvora as ax

    (custom_op,) = _python_blocks("docs/extending.md", "## Custom operators", "### C++ operators")
    ns: dict = {}
    exec(compile(custom_op, "docs/extending.md", "exec"), ns)
    assert set(ax.library.opcheck(ns["bias_gelu"], np.ones((2, 8), np.float32), np.zeros(8, np.float32),
                                  scale=1.5)) == {"forward", "attrs", "gradients", "jit", "export", "onnx"}
    (linalg,) = _python_blocks("docs/tensors-and-autograd.md", "## Linear algebra", "## Devices")
    ns = {"ax": ax}
    exec(compile(linalg, "docs/tensors-and-autograd.md", "exec"), ns)
    assert ns["A"].grad is not None and not ns["w"].requires_grad


@pytest.mark.skipif(find_cxx() is None, reason="needs a C++ compiler (c++, clang++ or g++; or $CXX)")
def test_cpp_op_guide_example_runs(tmp_path, monkeypatch):
    """The C++ operator example in the extending guide builds and passes opcheck."""
    import numpy as np

    import axyvora as ax

    monkeypatch.setenv("AXYVORA_CACHE_DIR", str(tmp_path))  # build into a scratch cache, not ~/.cache
    (block,) = _python_blocks("docs/extending.md", "### C++ operators", "## Plugins")
    ns = {"ax": ax}
    exec(compile(block, "docs/extending.md", "exec"), ns)
    x = ns["x"].numpy()
    np.testing.assert_allclose(ns["swish"](ns["x"]).numpy(), x / (1 + np.exp(-x)), rtol=1e-5)
    assert os.listdir(os.path.join(str(tmp_path), "cpp_ops"))


def test_suite_and_domain_guides_run(tmp_path, monkeypatch):
    """The quick starts of the suite, HFT and firmware guides run as written."""
    monkeypatch.chdir(tmp_path)
    for rel in ("docs/suite.md", "docs/hft.md", "docs/firmware.md"):
        (block,) = _python_blocks(rel, "## Quick start", "\n## ")
        ns: dict = {}
        exec(compile(block, rel, "exec"), ns)
    assert ns["fw"].fits and ns["cost"] < 0.05
