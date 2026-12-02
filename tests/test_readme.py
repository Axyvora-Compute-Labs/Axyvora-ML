"""The README's "tour" code blocks must run as written."""

import os
import re

import pytest

README = os.path.join(os.path.dirname(__file__), "..", "README.md")


def tour_blocks():
    text = open(README, encoding="utf-8").read()
    section = text[text.index("## A tour in three minutes"):text.index("## Examples")]
    return re.findall(r"```python\n(.*?)```", section, flags=re.S)


@pytest.mark.slow
def test_readme_tour_runs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    blocks = tour_blocks()
    assert len(blocks) == 3
    ns: dict = {}
    for code in blocks:
        exec(compile(code, README, "exec"), ns)
    assert ns["H"].shape == (64, 64)
    assert ns["per_example"]["w1"].shape == (8, 2, 64)
    assert ns["probs"].shape == (10, 3)
    assert float(ns["loss"].item()) < 0.5
