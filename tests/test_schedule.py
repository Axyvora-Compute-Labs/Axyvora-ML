"""compiler.schedule: memory planning and memory-aware op ordering; gpu.platform detection."""

import numpy as np
import pytest

import axyvora as ax
import axyvora.nn as nn
from axyvora.compiler import plan_memory, schedule_for_memory
from axyvora.jit.api import trace


class Branches(nn.Module):
    """All wide branch activations are made before any is reduced: the worst order for memory."""

    def __init__(self, d=32, width=256, n=4):
        super().__init__()
        self.up = nn.ModuleList([nn.Linear(d, width) for _ in range(n)])
        self.down = nn.ModuleList([nn.Linear(width, d) for _ in range(n)])

    def forward(self, x):
        hs = [ax.relu(u(x)) for u in self.up]
        out = x
        for h, d in zip(hs, self.down):
            out = out + d(h)
        return out


def test_compile_with_memory_schedule_lowers_the_peak_and_keeps_results():
    ax.manual_seed(0)
    model = Branches().eval()
    x = ax.randn(64, 32)
    plain = ax.compile(model)
    sched = ax.compile(model, schedule="memory")
    np.testing.assert_array_equal(sched(x).numpy(), plain(x).numpy())  # same ops, same results
    rep = sched.report["schedule"]
    assert rep["applied"] and rep["peak_after"] < rep["peak_before"]
    wide = 64 * 256 * 4  # one branch activation in bytes
    assert rep["peak_before"] >= 4 * wide  # all four wide activations alive at once
    assert rep["peak_after"] <= 0.5 * rep["peak_before"]  # branch by branch
    plan = sched.memory_plan(x)
    assert plan.peak_bytes == rep["peak_after"] and plan.arena_bytes >= plan.peak_bytes
    assert "peak" in plan.table().lower()
    with pytest.raises(ValueError, match="schedule"):
        ax.compile(model, schedule="speed")


def test_plan_memory_on_a_graph_and_arena_offsets_do_not_overlap():
    ax.manual_seed(1)
    model = Branches(n=3).eval()
    x = ax.randn(16, 32)
    cm = ax.compile(model)
    plan = cm.memory_plan(x)
    items = [(start, stop, plan.offsets[v], size) for v, (start, stop, size) in plan.intervals.items() if size]
    assert len(items) > 5 and plan.peak_bytes <= plan.arena_bytes <= plan.total_bytes
    for i, (s1, e1, o1, z1) in enumerate(items):  # tensors alive at the same time never share bytes
        for s2, e2, o2, z2 in items[i + 1:]:
            if s1 <= e2 and s2 <= e1:
                assert o1 + z1 <= o2 or o2 + z2 <= o1


def test_low_level_api_on_a_traced_graph():
    ax.manual_seed(3)
    model = Branches(n=3).eval()
    x = ax.randn(8, 32)
    graph = trace(model, x).graph
    before = plan_memory(graph, x.numpy())
    reordered, rep = schedule_for_memory(graph, x.numpy())
    after = plan_memory(reordered, x.numpy())
    assert rep["applied"] and before.peak_bytes == rep["peak_before"] and after.peak_bytes == rep["peak_after"]
    assert sorted(n.output for n in reordered.nodes) == sorted(n.output for n in graph.nodes)  # same ops
    again, rep2 = schedule_for_memory(reordered, x.numpy())
    assert not rep2["applied"] and again is reordered  # nothing left to gain: the graph is returned as is


def test_random_graphs_are_left_alone():
    ax.manual_seed(2)
    model = nn.Sequential(nn.Linear(8, 8), nn.Dropout(0.5), nn.Linear(8, 8)).train()
    cm = ax.compile(model, schedule="memory")
    cm(ax.randn(4, 8))
    rep = cm.report.get("schedule")
    assert rep is None or rep["applied"] is False


def test_gpu_platform_reports_what_it_detects():
    from axyvora import gpu

    info = gpu.platform()
    assert set(info) >= {"backend", "devices", "runtime_version", "detected"}
    assert info["backend"] in (None, "cuda", "rocm")
    assert isinstance(info["detected"], list)
    if info["backend"] is None:
        assert info["devices"] == 0
    assert isinstance(gpu.utilization(), list)
