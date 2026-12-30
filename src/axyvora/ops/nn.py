"""Neural-network primitives: softmax family, convolutions and pooling.

Convolutions are implemented with three mutually-adjoint kernels::

    Conv2d(x, w)            y = conv(x, w)
    ConvTranspose2d(y, w)   x-shaped result (gradient of conv w.r.t. its input)
    Conv2dWeightGrad(x, y)  w-shaped result (gradient of conv w.r.t. its weight)

Each one's backward is expressed with the other two, so convolutions support
arbitrary-order differentiation and the JIT can trace their gradients.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .._tensor import Function, _make
from ._helpers import first_order_backward, matmul, wide, xp_of


# --------------------------------------------------------------------------- #
# softmax family
# --------------------------------------------------------------------------- #
class Softmax(Function):
    @staticmethod
    def forward(ctx, x, axis):
        if x.size == 0:  # an empty axis has no maximum
            return x.copy()
        xp, h = xp_of(x), wide(x)
        e = xp.exp(h - h.max(axis=axis, keepdims=True))
        return (e / e.sum(axis=axis, keepdims=True)).astype(x.dtype, copy=False)

    @staticmethod
    def backward(ctx, g):
        out = ctx.output
        axis = ctx.attrs["axis"]
        return (out * (g - (g * out).sum(axis=axis, keepdims=True)),)


class LogSoftmax(Function):
    @staticmethod
    def forward(ctx, x, axis):
        if x.size == 0:
            return x.copy()
        xp, h = xp_of(x), wide(x)
        shifted = h - h.max(axis=axis, keepdims=True)
        return (shifted - xp.log(xp.exp(shifted).sum(axis=axis, keepdims=True))).astype(x.dtype, copy=False)

    @staticmethod
    def backward(ctx, g):
        out = ctx.output
        axis = ctx.attrs["axis"]
        return (g - out.exp() * g.sum(axis=axis, keepdims=True),)


# --------------------------------------------------------------------------- #
# convolution kernels (pure array code)
# --------------------------------------------------------------------------- #
def _swv(xp: Any, arr: Any, window: tuple, axis: tuple) -> Any:
    return xp.lib.stride_tricks.sliding_window_view(arr, window, axis=axis)


def _pad4(xp: Any, x: Any, padding: tuple, value: float = 0.0) -> Any:
    pt, pb, pl, pr = padding
    if pt == pb == pl == pr == 0:
        return x
    return xp.pad(x, ((0, 0), (0, 0), (pt, pb), (pl, pr)), mode="constant", constant_values=value)


def _windows(xp: Any, xpad: Any, kernel: tuple, stride: tuple, dilation: tuple) -> Any:
    """(N, C, Hp, Wp) -> strided window view (N, C, Ho, Wo, KH, KW)."""
    kh, kw = kernel
    sh, sw = stride
    dh, dw = dilation
    ekh, ekw = (kh - 1) * dh + 1, (kw - 1) * dw + 1
    win = _swv(xp, xpad, (ekh, ekw), (2, 3))
    return win[:, :, ::sh, ::sw, ::dh, ::dw]


def _nhwc_padded(xp: Any, x: Any, padding: tuple) -> Any:
    """NCHW -> zero-padded NHWC view/copy."""
    pt, pb, pl, pr = padding
    xt = x.transpose(0, 2, 3, 1)
    if pt or pb or pl or pr:
        xt = xp.pad(xt, ((0, 0), (pt, pb), (pl, pr), (0, 0)))
    return xt


def _im2col_nhwc(xp: Any, xt: Any, kernel: tuple, out_hw: tuple, stride: tuple, dilation: tuple) -> Any:
    """Stack the KH*KW shifted NHWC views: (N, Ho, Wo, KH*KW, C).

    Each shift is a (mostly contiguous) slice, so building the column buffer is
    a sequence of fast copies; the convolution then becomes one large GEMM.
    """
    kh, kw = kernel
    ho, wo = out_hw
    sh, sw = stride
    dh, dw = dilation
    return xp.stack([xt[:, i * dh:i * dh + sh * (ho - 1) + 1:sh, j * dw:j * dw + sw * (wo - 1) + 1:sw, :]
                     for i in range(kh) for j in range(kw)], axis=3)


def _conv_out_hw(hp: int, wp: int, kernel: tuple, stride: tuple, dilation: tuple) -> tuple[int, int]:
    return ((hp - ((kernel[0] - 1) * dilation[0] + 1)) // stride[0] + 1,
            (wp - ((kernel[1] - 1) * dilation[1] + 1)) // stride[1] + 1)


def conv2d_forward(x, w, stride, padding, dilation, groups):
    xp = xp_of(x)
    n, c = x.shape[:2]
    o, cg, kh, kw = w.shape
    xt = _nhwc_padded(xp, x, padding)
    ho, wo = _conv_out_hw(xt.shape[1], xt.shape[2], (kh, kw), stride, dilation)
    k = kh * kw
    m = n * ho * wo
    cols = _im2col_nhwc(xp, xt, (kh, kw), (ho, wo), stride, dilation)  # (N, Ho, Wo, K, C)
    if groups == 1:
        out = matmul(cols.reshape(m, k * c), w.transpose(2, 3, 1, 0).reshape(k * c, o))
    else:
        og = o // groups
        cgrp = cols.reshape(m, k, groups, cg).transpose(2, 0, 1, 3).reshape(groups, m, k * cg)
        wg = w.reshape(groups, og, cg, kh, kw).transpose(0, 3, 4, 2, 1).reshape(groups, k * cg, og)
        out = matmul(cgrp, wg).transpose(1, 0, 2).reshape(m, o)
    return xp.ascontiguousarray(out.reshape(n, ho, wo, o).transpose(0, 3, 1, 2))


def conv2d_input_grad(gy, w, in_hw, stride, padding, dilation, groups):
    """Adjoint of conv2d w.r.t. its input (a.k.a. transposed convolution)."""
    xp = xp_of(gy)
    n, o, ho, wo = gy.shape
    _, cg, kh, kw = w.shape
    c = cg * groups
    k = kh * kw
    m = n * ho * wo
    h, wdt = in_hw
    pt, pb, pl, pr = padding
    sh, sw = stride
    dh, dw = dilation
    g2 = gy.transpose(0, 2, 3, 1).reshape(m, o)
    if groups == 1:
        cols = matmul(g2, w.transpose(0, 2, 3, 1).reshape(o, k * c))
    else:
        og = o // groups
        gg = g2.reshape(m, groups, og).transpose(1, 0, 2)
        wg = w.reshape(groups, og, cg, kh, kw).transpose(0, 1, 3, 4, 2).reshape(groups, og, k * cg)
        cols = matmul(gg, wg).reshape(groups, m, k, cg).transpose(1, 2, 0, 3).reshape(m, k * c)
    cols = cols.reshape(n, ho, wo, kh, kw, c)
    gx = xp.zeros((n, h + pt + pb, wdt + pl + pr, c), dtype=xp.result_type(gy, w))
    for i in range(kh):
        h0 = i * dh
        for j in range(kw):
            w0 = j * dw
            gx[:, h0:h0 + sh * (ho - 1) + 1:sh, w0:w0 + sw * (wo - 1) + 1:sw, :] += cols[:, :, :, i, j, :]
    return xp.ascontiguousarray(gx[:, pt:pt + h, pl:pl + wdt, :].transpose(0, 3, 1, 2))


def conv2d_weight_grad(x, gy, kernel, stride, padding, dilation, groups):
    xp = xp_of(x)
    n, c = x.shape[:2]
    o, ho, wo = gy.shape[1], gy.shape[2], gy.shape[3]
    kh, kw = kernel
    k = kh * kw
    m = n * ho * wo
    cols = _im2col_nhwc(xp, _nhwc_padded(xp, x, padding), kernel, (ho, wo), stride, dilation)
    g2 = gy.transpose(0, 2, 3, 1).reshape(m, o)
    if groups == 1:
        gw = matmul(g2.T, cols.reshape(m, k * c)).reshape(o, kh, kw, c).transpose(0, 3, 1, 2)
    else:
        cg, og = c // groups, o // groups
        cgrp = cols.reshape(m, k, groups, cg).transpose(2, 0, 1, 3).reshape(groups, m, k * cg)
        gg = g2.reshape(m, groups, og).transpose(1, 2, 0)
        gw = matmul(gg, cgrp).reshape(groups, og, kh, kw, cg).transpose(0, 1, 4, 2, 3).reshape(o, cg, kh, kw)
    return xp.ascontiguousarray(gw)


def _out_padding(in_size: int, out_size: int, k: int, s: int, p0: int, p1: int, d: int) -> int:
    """output_padding making a transposed conv produce exactly ``in_size``."""
    return in_size - ((out_size - 1) * s - p0 - p1 + (k - 1) * d + 1)


class Conv2d(Function):
    @staticmethod
    def forward(ctx, x, w, stride, padding, dilation, groups):
        return conv2d_forward(x, w, stride, padding, dilation, groups)

    @staticmethod
    def backward(ctx, g):
        x, w = ctx.inputs
        a = ctx.attrs
        kh, kw = w.shape[2:]
        st, pd, dl, gr = a["stride"], a["padding"], a["dilation"], a["groups"]
        gx = gw = None
        if x.requires_grad:
            oph = _out_padding(x.shape[2], g.shape[2], kh, st[0], pd[0], pd[1], dl[0])
            opw = _out_padding(x.shape[3], g.shape[3], kw, st[1], pd[2], pd[3], dl[1])
            gx = ConvTranspose2d.apply(g, w, stride=st, padding=pd, dilation=dl, groups=gr,
                                       output_padding=(oph, opw))
        if w.requires_grad:
            gw = Conv2dWeightGrad.apply(x, g, kernel_size=(kh, kw), stride=st, padding=pd,
                                        dilation=dl, groups=gr)
        return gx, gw


class ConvTranspose2d(Function):
    """Transposed convolution; ``w`` has PyTorch layout ``(C_in, C_out/groups, KH, KW)``."""

    @staticmethod
    def forward(ctx, x, w, stride, padding, dilation, groups, output_padding):
        kh, kw = w.shape[2:]
        h = (x.shape[2] - 1) * stride[0] - padding[0] - padding[1] + (kh - 1) * dilation[0] + 1 + output_padding[0]
        wd = (x.shape[3] - 1) * stride[1] - padding[2] - padding[3] + (kw - 1) * dilation[1] + 1 + output_padding[1]
        return conv2d_input_grad(x, w, (h, wd), stride, padding, dilation, groups)

    @staticmethod
    def backward(ctx, g):
        x, w = ctx.inputs
        a = ctx.attrs
        kh, kw = w.shape[2:]
        st, pd, dl, gr = a["stride"], a["padding"], a["dilation"], a["groups"]
        gx = gw = None
        if x.requires_grad:
            gx = Conv2d.apply(g, w, stride=st, padding=pd, dilation=dl, groups=gr)
        if w.requires_grad:
            gw = Conv2dWeightGrad.apply(g, x, kernel_size=(kh, kw), stride=st, padding=pd,
                                        dilation=dl, groups=gr)
        return gx, gw


class Conv2dWeightGrad(Function):
    @staticmethod
    def forward(ctx, x, gy, kernel_size, stride, padding, dilation, groups):
        return conv2d_weight_grad(x, gy, kernel_size, stride, padding, dilation, groups)

    @staticmethod
    def backward(ctx, gw):
        x, gy = ctx.inputs
        a = ctx.attrs
        kh, kw = a["kernel_size"]
        st, pd, dl, gr = a["stride"], a["padding"], a["dilation"], a["groups"]
        gx = ggy = None
        if x.requires_grad:
            oph = _out_padding(x.shape[2], gy.shape[2], kh, st[0], pd[0], pd[1], dl[0])
            opw = _out_padding(x.shape[3], gy.shape[3], kw, st[1], pd[2], pd[3], dl[1])
            gx = ConvTranspose2d.apply(gy, gw, stride=st, padding=pd, dilation=dl, groups=gr,
                                       output_padding=(oph, opw))
        if gy.requires_grad:
            ggy = Conv2d.apply(x, gw, stride=st, padding=pd, dilation=dl, groups=gr)
        return gx, ggy


# --------------------------------------------------------------------------- #
# pooling
# --------------------------------------------------------------------------- #
def _pool_geometry(x, kernel, stride, padding):
    kh, kw = kernel
    sh, sw = stride
    pt, pb, pl, pr = padding
    ho = (x.shape[2] + pt + pb - kh) // sh + 1
    wo = (x.shape[3] + pl + pr - kw) // sw + 1
    tiled = (kh, kw) == (sh, sw) and not (pt or pb or pl or pr)
    return ho, wo, tiled


def _tiles(x, kernel, ho, wo):
    """Non-overlapping windows as (N, C, Ho, kh, Wo, kw) (crops the floor-mode remainder)."""
    kh, kw = kernel
    n, c = x.shape[:2]
    return x[:, :, :ho * kh, :wo * kw].reshape(n, c, ho, kh, wo, kw)


def _shifted(xpad, i, j, stride, ho, wo):
    sh, sw = stride
    return xpad[:, :, i:i + sh * (ho - 1) + 1:sh, j:j + sw * (wo - 1) + 1:sw]


def _pool_windows(x, kernel, stride, padding, value):
    xp = xp_of(x)
    xpad = _pad4(xp, x, padding, value)
    return _windows(xp, xpad, kernel, stride, (1, 1))


def _window_views(x, kernel, stride, padding, value):
    """Yield ``(k, view)`` for each kernel offset; every view has shape (N, C, Ho, Wo)."""
    ho, wo, tiled = _pool_geometry(x, kernel, stride, padding)
    kh, kw = kernel
    if tiled:
        t = _tiles(x, kernel, ho, wo)
        for i in range(kh):
            for j in range(kw):
                yield i * kw + j, t[:, :, :, i, :, j]
        return
    xpad = _pad4(xp_of(x), x, padding, value)
    for i in range(kh):
        for j in range(kw):
            yield i * kw + j, _shifted(xpad, i, j, stride, ho, wo)


def _maxpool_forward(x, kernel, stride, padding):
    xp = xp_of(x)
    out = None
    for _, view in _window_views(x, kernel, stride, padding, -np.inf):
        out = view.copy() if out is None else xp.maximum(out, view, out=out)
    return out


def _maxpool_argmax(x, kernel, stride, padding):
    """Index ``i * kw + j`` of the first maximum inside every pooling window."""
    xp = xp_of(x)
    best = sel = None
    for k, view in _window_views(x, kernel, stride, padding, -np.inf):
        if best is None:
            best, sel = view.copy(), xp.zeros(view.shape, dtype=np.int64)
        else:
            better = view > best
            xp.copyto(best, view, where=better)
            sel[better] = k
    return sel


def _scatter_windows(xp, g, sel, x_shape, kernel, stride, padding):
    """Add ``g`` into the window positions selected by ``sel`` (or all if None)."""
    n, c, h, w = x_shape
    pt, pb, pl, pr = padding
    kh, kw = kernel
    sh, sw = stride
    ho, wo = g.shape[2], g.shape[3]
    if (kh, kw) == (sh, sw) and not (pt or pb or pl or pr):
        tiles = xp.empty((n, c, ho, kh, wo, kw), dtype=g.dtype)
        for i in range(kh):
            for j in range(kw):
                tiles[:, :, :, i, :, j] = g if sel is None else g * (sel == i * kw + j)
        tile = tiles.reshape(n, c, ho * kh, wo * kw)
        if (ho * kh, wo * kw) == (h, w):
            return tile
        gx = xp.zeros((n, c, h, w), dtype=g.dtype)
        gx[:, :, :ho * kh, :wo * kw] = tile
        return gx
    gx = xp.zeros((n, c, h + pt + pb, w + pl + pr), dtype=g.dtype)
    for i in range(kh):
        for j in range(kw):
            contrib = g if sel is None else g * (sel == i * kw + j)
            gx[:, :, i:i + sh * (ho - 1) + 1:sh, j:j + sw * (wo - 1) + 1:sw] += contrib
    return gx[:, :, pt:pt + h, pl:pl + w]


def _maxpool_scatter(g, x, kernel, stride, padding, out=None):
    """Route ``g`` to the first arg-max of every window (ties go to the earliest position).

    ``out`` is the forward output when the caller kept it; otherwise it is recomputed from ``x``.
    The masks live in two reused buffers, and the products are written straight into the gradient.
    """
    xp = xp_of(g)
    n, c, h, w = x.shape
    kh, kw = kernel
    sh, sw = stride
    pt, pb, pl, pr = padding
    ho, wo, tiled = _pool_geometry(x, kernel, stride, padding)
    if out is None:
        out = _maxpool_forward(x, kernel, stride, padding)
    hit = xp.empty(out.shape, dtype=bool)
    taken = xp.zeros(out.shape, dtype=bool)
    if tiled:
        tiles = xp.empty((n, c, ho, kh, wo, kw), dtype=g.dtype)
    else:
        gx = xp.zeros((n, c, h + pt + pb, w + pl + pr), dtype=g.dtype)
        contrib = xp.empty(out.shape, dtype=g.dtype)
    for k, view in _window_views(x, kernel, stride, padding, -np.inf):
        xp.equal(view, out, out=hit)
        xp.greater(hit, taken, out=hit)  # a maximum not taken by an earlier position of the window
        xp.logical_or(taken, hit, out=taken)
        i, j = divmod(k, kw)
        if tiled:
            xp.multiply(g, hit, out=tiles[:, :, :, i, :, j])
        else:
            xp.multiply(g, hit, out=contrib)
            gx[:, :, i:i + sh * (ho - 1) + 1:sh, j:j + sw * (wo - 1) + 1:sw] += contrib
    if tiled:
        tile = tiles.reshape(n, c, ho * kh, wo * kw)
        if (ho * kh, wo * kw) == (h, w):
            return tile
        gx = xp.zeros((n, c, h, w), dtype=g.dtype)
        gx[:, :, :ho * kh, :wo * kw] = tile
        return gx
    return gx[:, :, pt:pt + h, pl:pl + w]


class MaxPool2d(Function):
    """Max pooling. When a gradient can follow, the forward output is kept, and a first-order
    backward routes the gradient with it instead of computing the pooling again."""

    @staticmethod
    def forward(ctx, x, kernel_size, stride, padding):
        out = _maxpool_forward(x, kernel_size, stride, padding)
        if getattr(ctx, "requires_grad", False):
            ctx.save_for_backward(out)
        return out

    @staticmethod
    def backward(ctx, g):
        (x,) = ctx.parents
        saved = ctx.__dict__.get("saved")
        if saved and first_order_backward():
            ref = ctx.__dict__.get("_out")
            res = ref() if ref is not None else None
            # only while the output tensor still holds that array, unmodified (no in-place op since)
            if res is not None and res._version == 0 and res.data is saved[0]:
                a = ctx.attrs
                return (_make(_maxpool_scatter(g.data, x.data, a["kernel_size"], a["stride"], a["padding"],
                                               out=saved[0])),)
        return (MaxPool2dBackward.apply(g, x, **ctx.attrs),)


class MaxPool2dBackward(Function):
    @staticmethod
    def forward(ctx, g, x, kernel_size, stride, padding):
        return _maxpool_scatter(g, x, kernel_size, stride, padding)

    @staticmethod
    def backward(ctx, gg):
        _, x = ctx.parents
        return MaxPool2dGather.apply(gg, x, **ctx.attrs), None


class MaxPool2dGather(Function):
    """Pick values of ``v`` at the arg-max positions of ``x``'s pooling windows."""

    @staticmethod
    def forward(ctx, v, x, kernel_size, stride, padding):
        xp = xp_of(v)
        sel = _maxpool_argmax(x, kernel_size, stride, padding)
        win = _pool_windows(v, kernel_size, stride, padding, 0.0)
        n, c, ho, wo, kh, kw = win.shape
        flat = win.reshape(n, c, ho, wo, kh * kw)
        return xp.take_along_axis(flat, sel[..., None], axis=-1)[..., 0]

    @staticmethod
    def backward(ctx, g):
        _, x = ctx.parents
        return MaxPool2dBackward.apply(g, x, **ctx.attrs), None


class AvgPool2d(Function):
    """Average pooling (zero padding is counted, like PyTorch's default)."""

    @staticmethod
    def forward(ctx, x, kernel_size, stride, padding):
        total = None
        for _, view in _window_views(x, kernel_size, stride, padding, 0.0):
            if total is None:
                total = view.copy()
            else:
                total += view
        return total * (1.0 / (kernel_size[0] * kernel_size[1]))

    @staticmethod
    def backward(ctx, g):
        (x,) = ctx.parents
        return (AvgPool2dBackward.apply(g, x, **ctx.attrs),)


class AvgPool2dBackward(Function):
    @staticmethod
    def forward(ctx, g, x, kernel_size, stride, padding):
        scale = 1.0 / (kernel_size[0] * kernel_size[1])
        return _scatter_windows(xp_of(g), g * scale, None, x.shape, kernel_size, stride, padding)

    @staticmethod
    def backward(ctx, gg):
        return AvgPool2d.apply(gg, **ctx.attrs), None
