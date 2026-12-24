"""Developer platform: entry-point plugins, the `axyvora` CLI (init, info --facets, plugin commands)
and the project templates, each of which must pass its own test suite."""

import importlib.util
import os
import re
import subprocess
import sys
import textwrap
import warnings

import numpy as np
import pytest

import axyvora as ax
from axyvora import _facets, cli, plugins, scaffold

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


# --------------------------------------------------------------------------- #
# a fake installed distribution: modules + *.dist-info/entry_points.txt on sys.path
# --------------------------------------------------------------------------- #
FAKE_MODULES = {
    "fake_ext_ops": """
        import axyvora as ax

        double = ax.library.custom_op("fakeext::double", lambda x: x * 2, backward=lambda ctx, g: g * 2)
    """,
    "fake_ext_cli": '''
        def configure(parser):
            """Say hello from a plugin."""
            parser.add_argument("--who", default="world")
            return run


        def run(args):
            print(f"hello {args.who}")
            return 0


        def clashes(parser):
            return run


        def broken(parser):
            raise RuntimeError("cannot configure")
    ''',
    "fake_ext_plugin": """
        CALLS = []


        def register():
            CALLS.append(1)
            return {"ok": True, "calls": len(CALLS)}


        def explode():
            raise RuntimeError("cannot register")
    """,
}
FAKE_ENTRY_POINTS = {
    "axyvora.ops": {"fake": "fake_ext_ops"},
    "axyvora.cli": {"fake-hello": "fake_ext_cli:configure", "serve": "fake_ext_cli:clashes",
                    "fake-broken": "fake_ext_cli:broken"},
    "axyvora.plugins": {"fake": "fake_ext_plugin:register", "missing": "no_such_module_xyz:register",
                        "raises": "fake_ext_plugin:explode"},
}


@pytest.fixture
def fake_plugin(tmp_path, monkeypatch):
    for name, code in FAKE_MODULES.items():
        (tmp_path / f"{name}.py").write_text(textwrap.dedent(code), encoding="utf-8")
    info = tmp_path / "fake_ext-1.0.dist-info"
    info.mkdir()
    (info / "METADATA").write_text("Metadata-Version: 2.1\nName: fake-ext\nVersion: 1.0\n", encoding="utf-8")
    lines = []
    for group, eps in FAKE_ENTRY_POINTS.items():
        lines += [f"[{group}]"] + [f"{k} = {v}" for k, v in eps.items()] + [""]
    (info / "entry_points.txt").write_text("\n".join(lines), encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    plugins._reset()
    yield tmp_path
    plugins._reset()
    for name in FAKE_MODULES:
        sys.modules.pop(name, None)


def test_plugins_are_discovered_loaded_once_and_failures_reported(fake_plugin):
    found = plugins.discover()
    assert set(found) == set(plugins.GROUPS)
    assert [p["name"] for p in found["axyvora.plugins"]] == ["fake", "missing", "raises"]
    assert found["axyvora.ops"][0]["package"] == "fake-ext"
    with pytest.warns(plugins.PluginWarning) as caught:
        loaded = plugins.load()
    assert {str(w.message).split("'")[1] for w in caught} == {"missing", "raises"}
    assert loaded == {"fake": {"ok": True, "calls": 1}}
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # failures are reported once, not on every call
        assert plugins.load() == {"fake": {"ok": True, "calls": 1}}  # idempotent: register() ran once
    assert list(plugins.errors()) == ["axyvora.plugins:missing", "axyvora.plugins:raises"]
    with pytest.raises(ValueError, match="unknown plugin group"):
        plugins.load("axyvora.nothing")


def test_ops_plugins_load_through_the_library(fake_plugin):
    assert ax.library.load_plugins() == ["fake"]
    assert "fakeext::double" in ax.library.list_ops()


def test_a_model_using_a_plugin_op_loads_in_a_fresh_process(fake_plugin, tmp_path):
    import fake_ext_ops

    path = str(tmp_path / "doubler.axm")
    ax.export(lambda x: fake_ext_ops.double(x) + 1, (np.ones((2, 3), np.float32),), path)
    code = ("import numpy as np, axyvora as ax\n"
            f"print(ax.load_model({path!r}).run(np.full((2, 3), 3, np.float32)).tolist())")
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, [str(fake_plugin), os.path.join(ROOT, "src"),
                                                                    os.environ.get("PYTHONPATH")]))}
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=120)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == str([[7.0] * 3] * 2)  # the op was found via its entry point, not an import


def test_cli_runs_plugin_commands_and_isolates_broken_ones(fake_plugin, capsys):
    assert cli.main(["fake-hello", "--who", "tests"]) == 0
    captured = capsys.readouterr()
    assert "hello tests" in captured.out
    assert "'serve' ignored" in captured.err and "'fake-broken' could not be configured" in captured.err
    help_text = cli.build_parser().format_help()
    assert "fake-hello" in help_text and "Say hello from a plugin." in help_text
    assert cli.main(["info"]) == 0  # built-in commands are unaffected


# --------------------------------------------------------------------------- #
# CLI: init and info --facets
# --------------------------------------------------------------------------- #
def test_cli_init_lists_creates_and_refuses(tmp_path, capsys):
    assert cli.main(["init", "--list"]) == 0
    listing = capsys.readouterr().out
    assert all(name in listing for name in scaffold.TEMPLATES)
    target = tmp_path / "my-search"
    assert cli.main(["init", str(target), "--template", "rag"]) == 0
    assert (target / "src" / "my_search" / "search.py").is_file() and (target / ".github" / "workflows").is_dir()
    assert "Created my-search (rag template)" in capsys.readouterr().out
    assert cli.main(["init", str(target), "--template", "rag"]) == 2  # not empty
    assert "not empty" in capsys.readouterr().err
    assert cli.main(["init", str(target), "--template", "rag", "--force"]) == 0
    assert cli.main(["init", str(tmp_path / "x"), "--name", "class"]) == 2  # a keyword
    assert cli.main(["init"]) == 2  # no path: usage


def test_cli_info_facets_lists_every_facet_by_area(capsys):
    assert cli.main(["info", "--facets"]) == 0
    out = capsys.readouterr().out
    assert all(title in out for title in _facets.AREAS.values())
    assert all(f"  {f.name} " in out for f in _facets.FACETS)
    assert "Plugins:" in out and "optional: scipy" in out


def test_python_dash_m_axyvora_runs_the_cli():
    out = subprocess.run([sys.executable, "-m", "axyvora", "--version"], capture_output=True, text=True, timeout=60)
    assert out.returncode == 0 and out.stdout.strip() == ax.__version__


# --------------------------------------------------------------------------- #
# scaffold
# --------------------------------------------------------------------------- #
def test_project_names_and_validation(tmp_path):
    assert scaffold.project_names("My-Search") == {"project": "my-search", "package": "my_search",
                                                   "title": "My Search"}
    assert scaffold.project_names("acme.ops_v2")["package"] == "acme_ops_v2"
    for bad in ("", "9lives", "has space", "trailing-", "axyvora", "class", "tests", "json", "sys",
                "Axyvora_ML", "numpy", "pytest"):
        with pytest.raises(scaffold.ScaffoldError):
            scaffold.project_names(bad)
    with pytest.raises(scaffold.ScaffoldError, match="unknown template"):
        scaffold.create("nope", "somewhere")
    with pytest.raises(scaffold.ScaffoldError, match="--name"):  # a folder name with a space needs an explicit name
        scaffold.create("classifier", str(tmp_path / "my project"))
    assert "README.md" in scaffold.create("classifier", str(tmp_path / "my project"), name="my-project")
    assert "src/__PACKAGE__/train.py" in scaffold.template_files("classifier")
    assert ".github/workflows/ci.yml" in scaffold.template_files("rag")


def test_new_projects_install_axyvora_from_its_release(monkeypatch):
    url = "https://github.com/owner/repo/releases"
    monkeypatch.setattr(ax, "_releases_url", lambda: url)
    wheel = f"{url}/download/v1.2.3/axyvora_ml-1.2.3-py3-none-any.whl"
    assert scaffold._install_requirement("1.2.3") == f"axyvora-ml @ {wheel}"
    assert scaffold._install_requirement("1.3.0rc1").endswith("/v1.3.0rc1/axyvora_ml-1.3.0rc1-py3-none-any.whl")
    assert scaffold._install_requirement("1.3.0.dev2") == "axyvora-ml @ git+https://github.com/owner/repo.git"
    assert scaffold._install_requirement("1.2.3", ("fast", "onnx")) == f"axyvora-ml[fast,onnx] @ {wheel}"
    assert scaffold._install_requirement("1.3.0.dev2", ("fast",)) == "axyvora-ml[fast] @ git+https://github.com/owner/repo.git"
    monkeypatch.setattr(ax, "_releases_url", lambda: None)  # no package metadata: a plain pin
    assert scaffold._install_requirement("1.2.3") == "axyvora-ml==1.2.3"
    assert scaffold._install_requirement("1.2.3", ("fast",)) == "axyvora-ml[fast]==1.2.3"


@pytest.mark.slow
@pytest.mark.parametrize("template", sorted(scaffold.TEMPLATES))
def test_generated_project_passes_its_own_tests(template, tmp_path):
    project = tmp_path / f"demo-{template}"
    written = scaffold.create(template, str(project))
    assert written == sorted(written) and "pyproject.toml" in written and "README.md" in written
    for rel in written:
        text = (project / rel).read_text(encoding="utf-8")
        assert not re.search(r"__[A-Z_]+__", text.replace("__init__", "").replace("__main__", "")
                             .replace("__name__", "").replace("__version__", "").replace("__file__", "")), rel
        if rel.endswith(".py"):
            compile(text, rel, "exec")
    assert f"axyvora-ml>={ax.__version__}" in (project / "pyproject.toml").read_text(encoding="utf-8")
    install = f'pip install "{scaffold._install_requirement()}"'  # Axyvora ML is not on PyPI
    readme = (project / "README.md").read_text(encoding="utf-8")
    assert install in readme
    # pip before 21.3 (Python 3.9 on macOS has 21.2) cannot install this pyproject-only project with -e
    assert readme.index("python -m pip install --upgrade pip") < readme.index("pip install -e")
    assert install in (project / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    run = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"], cwd=project,
                         capture_output=True, text=True, timeout=600)
    assert run.returncode == 0, run.stdout[-3000:] + run.stderr[-2000:]
    if importlib.util.find_spec("ruff") is not None:
        lint = subprocess.run([sys.executable, "-m", "ruff", "check", "--no-cache", "."], cwd=project,
                              capture_output=True, text=True, timeout=120)
        assert lint.returncode == 0, lint.stdout


# --------------------------------------------------------------------------- #
# backend helpers (core facet)
# --------------------------------------------------------------------------- #
def test_backend_device_helpers():
    a = np.arange(3)
    assert ax.backend.array_module(a) is np and ax.backend.get_array_module("cpu") is np
    assert str(ax.backend.device("cpu")) == "cpu" and str(ax.backend.device_of(a)) == "cpu"
    cuda1 = ax.backend.device("cuda:1")
    assert isinstance(cuda1, ax.backend.Device) and cuda1.type == "cuda" and cuda1.index == 1
    assert ax.backend.to_device(a, "cpu") is a  # already there: no copy
    with pytest.raises(ValueError, match="Unknown device"):
        ax.backend.device("tpu")
    if not ax.backend.is_cuda_available():
        with pytest.raises((RuntimeError, ImportError)):
            ax.backend.to_device(a, "cuda")
