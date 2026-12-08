"""Graph compiler: optimisation passes, fused kernels, ``ax.compile`` and execution profiling.

Example::

    fast = ax.compile(model.eval())
    y = fast(x)                         # traced + optimised on first call, cached per input signature
    print(fast.report)                  # what each pass changed
    print(fast.profile(x).table())      # per-op time

Optimised inference sessions: ``ax.load_model("model.axm", optimize=True)``.
"""

from .api import CompiledModel, ExecutionProfile, compile, optimize_program
from .autotune import TunedModel, autotune
from .codegen import triton_source
from .fused_ops import FusedElementwise, FusedLayerNorm, FusedRMSNorm
from .passes import (
    DEFAULT_PASSES,
    PASSES,
    eliminate_common_subexpressions,
    fold_affine_into_linear,
    fuse_attention,
    fuse_elementwise,
    fuse_normalization,
    optimize_graph,
)
from .pyexec import CodegenExecutor
from .schedule import MemoryPlan, measure_values, plan_memory, schedule_for_memory

__all__ = ["compile", "CompiledModel", "ExecutionProfile", "optimize_program", "optimize_graph", "PASSES",
           "DEFAULT_PASSES", "eliminate_common_subexpressions", "fold_affine_into_linear", "fuse_normalization",
           "fuse_attention", "fuse_elementwise", "FusedLayerNorm", "FusedRMSNorm", "FusedElementwise", "autotune",
           "TunedModel", "triton_source", "CodegenExecutor", "MemoryPlan", "measure_values", "plan_memory",
           "schedule_for_memory"]
