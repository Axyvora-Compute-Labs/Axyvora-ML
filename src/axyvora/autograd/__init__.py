"""Automatic differentiation: graph engine, grad-mode control, gradient tapes and custom ops.

Custom differentiable ops subclass :class:`Function`::

    class Swish(ax.autograd.Function):
        @staticmethod
        def forward(ctx, x):              # NumPy arrays in, array out
            return x / (1 + np.exp(-x))

        @staticmethod
        def backward(ctx, g):             # Tensors in, tuple of Tensors out
            (x,) = ctx.inputs
            s = x.sigmoid()
            return (g * (s + x * s * (1 - s)),)
"""

from .._state import enable_grad, inference_mode, is_grad_enabled, no_grad, set_grad_enabled
from .._tensor import Context, Function
from .engine import backward, grad
from .gradcheck import gradcheck, gradgradcheck
from .tape import GradientTape

__all__ = [
    "Function", "Context", "backward", "grad", "gradcheck", "gradgradcheck", "no_grad",
    "enable_grad", "set_grad_enabled", "is_grad_enabled", "inference_mode", "GradientTape",
]
