"""tools/release.py: version bumps, release checks, notes and dev versions (on copies of the real files)."""

import importlib.util
import os
import shutil

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def _tool():
    spec = importlib.util.spec_from_file_location("release_tool", os.path.join(ROOT, "tools", "release.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


release = _tool()
FILES = ["src/axyvora/_version.py", "CHANGELOG.md", "CITATION.cff", "SECURITY.md", "CODE_OF_CONDUCT.md",
         *release.INSTALL_PAGES]


@pytest.fixture
def repo(tmp_path):
    for rel in FILES:
        os.makedirs(tmp_path / os.path.dirname(rel), exist_ok=True)
        shutil.copy(os.path.join(ROOT, rel), tmp_path / rel)
    return str(tmp_path)


def _read(root, rel):
    with open(os.path.join(root, rel), encoding="utf-8") as f:
        return f.read()


def test_the_repository_itself_is_consistent():
    version = release.current_version()
    release.check(tag=f"v{version}")  # raises ReleaseError if not
    with pytest.raises(release.ReleaseError, match="does not match"):
        release.check(tag="v99.0.0")


def test_bump_cuts_the_changelog_and_updates_every_file(repo):
    old = release.current_version(repo)
    log = _read(repo, "CHANGELOG.md")
    unreleased = log.split("## [Unreleased]", 1)[1].split("\n## [", 1)[0].strip()
    if not unreleased:  # right after a release the real changelog has nothing pending: add an entry
        unreleased = "### Added\n\n- An entry written by the test."
        log = log.replace("## [Unreleased]\n", f"## [Unreleased]\n\n{unreleased}\n", 1)
        with open(os.path.join(repo, "CHANGELOG.md"), "w", encoding="utf-8") as f:
            f.write(log)
    changed = release.bump("9.1.0", repo, date="2031-05-06")
    assert set(changed) == set(FILES) - {"CODE_OF_CONDUCT.md"}
    assert release.current_version(repo) == "9.1.0"
    log = _read(repo, "CHANGELOG.md")
    assert "## [Unreleased]\n\n## [9.1.0] - 2031-05-06\n\n" in log
    assert release.changelog_section("9.1.0", repo) == unreleased and f"## [{old}]" in log
    cff = _read(repo, "CITATION.cff")
    assert "version: 9.1.0" in cff and "date-released: 2031-05-06" in cff
    assert "| 9.1.x | yes |" in _read(repo, "SECURITY.md") and "| < 9.1 | no |" in _read(repo, "SECURITY.md")
    assert release.check(repo, tag="v9.1.0") == [w for w in release.check(repo) if "SECURITY" not in w]
    with pytest.raises(release.ReleaseError, match="nothing under"):
        release.bump("9.2.0", repo)  # Unreleased is empty now
    with pytest.raises(release.ReleaseError, match="not newer"):
        release.bump("9.0.0", repo)


def test_install_commands_follow_the_release(repo):
    def write(rel, text):
        with open(os.path.join(repo, rel), "w", encoding="utf-8") as f:
            f.write(text)

    def add_entry():
        log = _read(repo, "CHANGELOG.md")
        write("CHANGELOG.md", log.replace("## [Unreleased]\n", "## [Unreleased]\n\n- An entry.\n", 1))

    old = release.current_version(repo)
    before = _read(repo, "INSTALL.md") + _read(repo, "docs/installation.md")
    add_entry()
    assert "README.md" not in release.bump("9.1.0rc1", repo)  # not what users should install by default
    release.check(repo)
    add_entry()
    release.bump("9.1.0", repo)
    after = _read(repo, "INSTALL.md") + _read(repo, "docs/installation.md")
    assert "axyvora_ml-9.1.0-py3-none-any.whl" in after and f"v{old}" not in after and f"-{old}" not in after
    assert "git@v9.1.0" in _read(repo, "README.md") and "git@v9.1.0" in _read(repo, "requirements/README.md")
    assert after.count("From 0.3.0") == before.count("From 0.3.0") > 0  # history stays
    release.check(repo)
    write("README.md", _read(repo, "README.md") + "Axyvora-Compute-Labs/Axyvora-ML.git@v0.1.0\n")
    with pytest.raises(release.ReleaseError, match="README.md: installs 0.1.0 instead of 9.1.0"):
        release.check(repo)


def test_check_reports_every_problem(repo):
    text = _read(repo, "src/axyvora/_version.py").replace(release.current_version(repo), "7.7.7")
    with open(os.path.join(repo, "src/axyvora/_version.py"), "w", encoding="utf-8") as f:
        f.write(text)
    with pytest.raises(release.ReleaseError) as e:
        release.check(repo, tag="v7.7.8")
    message = str(e.value)
    assert "tag 'v7.7.8'" in message and "no '## [7.7.7]" in message and "CITATION.cff" in message


def test_placeholders_warn_or_fail_in_strict_mode(repo):
    path = os.path.join(repo, "CODE_OF_CONDUCT.md")
    with open(path, "a", encoding="utf-8") as f:
        f.write("\ncontact: [INSERT CONTACT EMAIL]\n")
    assert any("placeholder" in w for w in release.check(repo))
    with pytest.raises(release.ReleaseError, match="placeholder"):
        release.check(repo, strict=True)


def test_dev_versions_for_dry_runs(repo):
    base = release.current_version(repo)
    assert release.set_dev_version(41, repo) == f"{base}.dev41"
    assert release.set_dev_version(42, repo) == f"{base}.dev42"  # replaces, does not stack
    release.check(repo, tag=f"v{base}.dev42")  # dev builds need no changelog section
    assert not release.is_final(f"{base}.dev42") and release.is_final(base) and not release.is_final("1.0.0rc1")


def test_versions_sort_like_pep_440():
    ordered = ["0.1.0", "0.1.0.post1", "0.1.1.dev3", "0.1.1a1", "0.1.1rc1.dev2", "0.1.1rc1", "0.1.1", "0.2.0.dev1",
               "0.2.0", "1.0.0"]
    assert sorted(reversed(ordered), key=release._key) == ordered
    with pytest.raises(release.ReleaseError):
        release._key("1.0")


def test_command_line(repo, capsys):
    assert release.main(["--root", repo, "version"]) == 0
    version = capsys.readouterr().out.strip()
    assert release.main(["--root", repo, "notes", version]) == 0
    assert capsys.readouterr().out.strip() == release.changelog_section(version, repo)
    assert release.main(["--root", repo, "check", "--tag", "v0.0.0"]) == 1
    assert "does not match" in capsys.readouterr().err


# --------------------------------------------------------------------------- #
# tools/new_facet.py: after it runs, the facet contract holds with no manual edits
# --------------------------------------------------------------------------- #
@pytest.mark.slow
def test_new_facet_tool_wires_a_facet_in_everywhere(tmp_path):
    import subprocess
    import sys

    copy = tmp_path / "repo"
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache")
    for rel in ("src", "tests", "tools", "docs"):
        shutil.copytree(os.path.join(ROOT, rel), copy / rel, ignore=ignore)
    for rel in ("pyproject.toml", "mkdocs.yml", "API_REFERENCE.md"):
        shutil.copy(os.path.join(ROOT, rel), copy / rel)
    env = {**os.environ, "PYTHONPATH": str(copy / "src")}

    def run(*cmd):
        return subprocess.run([sys.executable, *cmd], cwd=copy, env=env, capture_output=True, text=True, timeout=600)

    made = run("tools/new_facet.py", "anomaly", "--area", "paradigms", "--summary", "anomaly detection: it's scores")
    assert made.returncode == 0, made.stderr
    long_summary = "a facet whose summary is far longer than one line of code, " * 4 + "with \"quotes\" and it's fine"
    made = run("tools/new_facet.py", "longsum", "--area", "deploy", "--summary", long_summary, "--runtime")
    assert made.returncode == 0, made.stderr
    manifest = run("-c", "from axyvora import _facets; f = _facets.get('longsum'); print(f.summary == "
                   f"{long_summary!r} and f.runtime and f.area == 'deploy')")
    assert manifest.stdout.strip() == "True", manifest.stderr
    if shutil.which("ruff"):  # generated lines respect the repository's line length
        lint = subprocess.run(["ruff", "check", "--select", "E501", "--line-length", "120", "src/axyvora/_facets.py",
                               "tools/gen_api_reference.py"], cwd=copy, capture_output=True, text=True)
        assert lint.returncode == 0, lint.stdout
    for rel in ("src/axyvora/anomaly.py", "tests/test_anomaly.py", "docs/anomaly.md"):
        assert (copy / rel).is_file(), rel
    assert "      - Anomaly: anomaly.md" in (copy / "mkdocs.yml").read_text(encoding="utf-8")
    checks = run("-m", "pytest", "-q", "-p", "no:cacheprovider", "tests/test_facets.py", "tests/test_anomaly.py",
                 "tests/test_docs.py::test_api_reference_lists_every_public_name")
    assert checks.returncode == 0, checks.stdout[-3000:] + checks.stderr[-2000:]
    again = run("tools/new_facet.py", "anomaly", "--area", "paradigms", "--summary", "twice")
    assert again.returncode == 1 and "already exists" in again.stderr
    bad = run("tools/new_facet.py", "Bad-Name", "--area", "paradigms", "--summary", "x")
    assert bad.returncode == 1
