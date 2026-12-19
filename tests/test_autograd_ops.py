"""Finite-difference checks for every differentiable primitive (1st and 2nd order)."""

import numpy as np
import pytest

import axyvora as ax
import axyvora.nn.functional as F
from axyvora.autograd import gradcheck, gradgradcheck

rng = np.random.default_rng(0)


def T(*shape, low=-1.0, high=1.0, positive=False, grad=True):
    data = rng.uniform(0.5 if positive else low, 2.0 if positive else high, size=shape)
    return ax.tensor(data, dtype=ax.float64, requires_grad=grad)


UNARY = [
    ("neg", lambda x: -x, {}),
    ("exp", ax.exp, {}),
    ("log", ax.log, {"positive": True}),
    ("log1p", ax.log1p, {"positive": True}),
    ("expm1", ax.expm1, {}),
    ("sqrt", ax.sqrt, {"positive": True}),
    ("rsqrt", ax.rsqrt, {"positive": True}),
    ("sin", ax.sin, {}),
    ("cos", ax.cos, {}),
    ("tan", ax.tan, {}),
    ("arctan", ax.arctan, {}),
    ("tanh", ax.tanh, {}),
    ("sigmoid", ax.sigmoid, {}),
    ("relu", ax.relu, {}),
    ("abs", ax.abs, {}),
    ("erf", ax.erf, {}),
    ("reciprocal", ax.reciprocal, {"positive": True}),
    ("square", ax.square, {}),
    ("pow3", lambda x: x ** 3, {}),
    ("pow_frac", lambda x: x ** 1.5, {"positive": True}),
    ("clip", lambda x: ax.clip(x, -0.5, 0.5), {}),
    ("leaky_relu", lambda x: F.leaky_relu(x, 0.1), {}),
    ("elu", F.elu, {}),
    ("gelu", F.gelu, {}),
    ("gelu_tanh", lambda x: F.gelu(x, approximate="tanh"), {}),
    ("silu", F.silu, {}),
    ("softplus", F.softplus, {}),
    ("logsigmoid", F.logsigmoid, {}),
    ("softmax", lambda x: ax.softmax(x, axis=-1), {}),
    ("log_softmax", lambda x: ax.log_softmax(x, axis=0), {}),
    ("mish", F.mish, {}),
]


@pytest.mark.parametrize("name,fn,kw", UNARY, ids=[u[0] for u in UNARY])
def test_unary(name, fn, kw):
    x = T(3, 4, **kw)
    # keep away from kinks for piecewise ops
    if name in ("relu", "abs", "leaky_relu", "clip", "elu"):
        x.data[np.abs(x.data) < 0.05] = 0.3
        x.data[np.abs(np.abs(x.data) - 0.5) < 0.05] = 0.3
    atol = 1e-4 if name in ("erf", "gelu") else 1e-5
    gradcheck(fn, [x], atol=atol)
    if name not in ("relu", "abs", "clip", "leaky_relu"):
        gradgradcheck(fn, [x], atol=max(atol, 1e-4), rtol=1e-3)


BINARY = [
    ("add", lambda a, b: a + b),
    ("sub", lambda a, b: a - b),
    ("mul", lambda a, b: a * b),
    ("div", lambda a, b: a / b),
    ("pow", lambda a, b: a ** b),
    ("maximum", ax.maximum),
    ("minimum", ax.minimum),
    ("remainder", lambda a, b: ax.remainder(a, b)),
]


@pytest.mark.parametrize("name,fn", BINARY, ids=[b[0] for b in BINARY])
@pytest.mark.parametrize("shapes", [((3, 4), (3, 4)), ((3, 4), (4,)), ((2, 1, 4), (3, 1))])
def test_binary_broadcast(name, fn, shapes):
    positive = name in ("pow", "div", "remainder")
    a = T(*shapes[0], positive=positive)
    b = T(*shapes[1], positive=positive)
    if name == "remainder":
        b.data[...] = 0.7
    gradcheck(fn, [a, b])
    if name in ("add", "sub", "mul", "div", "pow"):
        gradgradcheck(fn, [a, b], atol=1e-4)


def test_scalar_ops_keep_dtype_and_grad():
    x = ax.tensor([1.0, 2.0], requires_grad=True)
    y = 2 * x + 1 - x / 4 + 3 ** x
    assert y.dtype == np.float32
    y.sum().backward()
    np.testing.assert_allclose(x.grad.numpy(), 2 - 0.25 + np.log(3) * 3 ** np.array([1.0, 2.0]), rtol=1e-5)


@pytest.mark.parametrize("axis", [None, 0, 1, (0, 2), -1])
@pytest.mark.parametrize("keepdims", [False, True])
def test_reductions(axis, keepdims):
    x = T(2, 3, 4)
    for fn in (
        lambda t: t.sum(axis=axis, keepdims=keepdims),
        lambda t: t.mean(axis=axis, keepdims=keepdims),
        lambda t: t.var(axis=axis, keepdims=keepdims),
        lambda t: t.std(axis=axis, keepdims=keepdims, ddof=1),
        lambda t: t.max(axis=axis, keepdims=keepdims),
        lambda t: t.min(axis=axis, keepdims=keepdims),
        lambda t: t.logsumexp(axis=axis, keepdims=keepdims),
        lambda t: t.prod(axis=axis, keepdims=keepdims),
        lambda t: t.norm(axis=axis, keepdims=keepdims),
    ):
        gradcheck(fn, [x])
    gradgradcheck(lambda t: t.var(axis=axis, keepdims=keepdims), [x], atol=1e-4)
    gradgradcheck(lambda t: t.logsumexp(axis=axis, keepdims=keepdims), [x], atol=1e-4)


def test_max_ties_split_gradient():
    x = ax.tensor([1.0, 3.0, 3.0], requires_grad=True)
    x.max().backward()
    np.testing.assert_allclose(x.grad.numpy(), [0, 0.5, 0.5])


def test_cumsum_and_sort():
    x = T(3, 5)
    gradcheck(lambda t: t.cumsum(axis=1), [x])
    gradcheck(lambda t: ax.sort(t, axis=1), [x])
    gradcheck(lambda t: ax.topk(t, 2, axis=1)[0], [x])


SHAPE_OPS = [
    ("reshape", lambda t: t.reshape(4, 6)),
    ("transpose", lambda t: t.transpose(2, 0, 1)),
    ("swap", lambda t: t.transpose(0, 2)),
    ("T", lambda t: t.T),
    ("expand_dims", lambda t: t.unsqueeze(1)),
    ("squeeze", lambda t: t.reshape(2, 1, 12).squeeze(1)),
    ("flatten", lambda t: t.flatten(1)),
    ("unflatten", lambda t: t.unflatten(2, (2, 2))),
    ("broadcast", lambda t: t[:, :1].broadcast_to((2, 5, 4))),
    ("expand", lambda t: t[:1].expand(3, -1, -1)),
    ("getitem_basic", lambda t: t[1, 1:3, ::2]),
    ("getitem_neg", lambda t: t[..., -1]),
    ("getitem_none", lambda t: t[:, None, 0]),
    ("getitem_adv", lambda t: t[ax.tensor([0, 1, 1])]),
    ("getitem_adv2", lambda t: t[:, [0, 2, 2], [1, 1, 3]]),
    ("getitem_bool", lambda t: t[t > 0]),
    ("concat", lambda t: ax.concatenate([t, t * 2], axis=1)),
    ("stack", lambda t: ax.stack([t, t * t], axis=-1)),
    ("split", lambda t: ax.split(t, 2, axis=2)[1]),
    ("chunk", lambda t: t.chunk(2, axis=1)[1]),
    ("pad", lambda t: ax.pad(t, ((0, 0), (1, 2), (0, 1)), value=0.5)),
    ("flip", lambda t: t.flip(axis=(0, 2))),
    ("tile", lambda t: t.tile(2, 1, 2)),
    ("repeat", lambda t: t.repeat(2, axis=1)),
    ("repeat_flat", lambda t: t.repeat(2)),
    ("tril", lambda t: ax.tril(t[0])),
    ("triu", lambda t: ax.triu(t[0], 1)),
    ("take_along", lambda t: ax.take_along_axis(t, ax.tensor(np.array([[[0], [2], [1]], [[3], [3], [0]]])), 2)),
    ("index_select", lambda t: t.index_select(2, ax.tensor([3, 0, 3]))),
    ("at_set", lambda t: t.at[0, 1].set(ax.ones(4, dtype=ax.float64) * 7)),
    ("at_add", lambda t: t.at[:, [0, 0]].add(t[:, :2] * 3)),
    ("moveaxis", lambda t: ax.moveaxis(t, 0, -1)),
    ("diag", lambda t: ax.diag(t[0])),
    ("trace", lambda t: ax.trace(t[0])),
    ("where", lambda t: ax.where(t > 0, t, t * t)),
    ("masked_fill", lambda t: t.masked_fill(t < 0, 0.0)),
    ("scatter_add", lambda t: ax.scatter_add(t, 2, ax.tensor(np.zeros((2, 3, 4), dtype=np.int64)), t * 2)),
]


@pytest.mark.parametrize("name,fn", SHAPE_OPS, ids=[s[0] for s in SHAPE_OPS])
def test_shape_and_indexing(name, fn):
    x = T(2, 3, 4)
    gradcheck(fn, [x])
    gradgradcheck(fn, [x], atol=1e-4)


@pytest.mark.parametrize("sa,sb", [((3, 4), (4, 5)), ((4,), (4, 5)), ((3, 4), (4,)), ((4,), (4,)),
                                   ((2, 3, 4), (4, 5)), ((2, 3, 4), (2, 4, 5)), ((1, 3, 4), (2, 4, 2))])
def test_matmul(sa, sb):
    a, b = T(*sa), T(*sb)
    gradcheck(lambda x, y: x @ y, [a, b])
    gradgradcheck(lambda x, y: x @ y, [a, b], atol=1e-4)


def test_linear_fused():
    x, w, b = T(2, 3, 4), T(5, 4), T(5)
    gradcheck(lambda x, w, b: F.linear(x, w, b), [x, w, b])
    gradgradcheck(lambda x, w, b: F.linear(x, w, b), [x, w, b], atol=1e-4)
    gradcheck(lambda x, w: F.linear(x, w), [T(4), w])


@pytest.mark.parametrize("subs,shapes", [
    ("ij,jk->ik", [(3, 4), (4, 2)]),
    ("bij,bjk->bik", [(2, 3, 4), (2, 4, 2)]),
    ("ij->j", [(3, 4)]),
    ("i,j->ij", [(3,), (4,)]),
    ("ij,ij->", [(3, 4), (3, 4)]),
    ("...ij,...jk->...ik", [(2, 3, 4), (2, 4, 5)]),
    ("ijk,k->ij", [(2, 3, 4), (4,)]),
])
def test_einsum(subs, shapes):
    ops = [T(*s) for s in shapes]
    gradcheck(lambda *xs: ax.einsum(subs, *xs), ops)
    gradgradcheck(lambda *xs: ax.einsum(subs, *xs), ops, atol=1e-4)


def test_linalg():
    a = T(3, 3)
    a.data += 3 * np.eye(3)
    b = T(3, 2)
    gradcheck(ax.linalg.inv, [a])
    gradcheck(ax.linalg.det, [a])
    gradcheck(ax.linalg.solve, [a, b])
    gradcheck(lambda m, v: ax.linalg.solve(m, v), [a, T(3)])
    gradgradcheck(ax.linalg.inv, [a], atol=1e-4)


@pytest.mark.parametrize("stride,padding,dilation,groups", [
    (1, 0, 1, 1), (2, 1, 1, 1), (1, 2, 2, 1), (2, 1, 1, 2), (1, "same", 1, 1), ((2, 1), (1, 0), 1, 1),
])
def test_conv2d(stride, padding, dilation, groups):
    x = T(2, 4, 7, 6)
    w = T(6, 4 // groups, 3, 3)
    b = T(6)

    def fn(x, w, b):
        return F.conv2d(x, w, b, stride=stride, padding=padding, dilation=dilation, groups=groups)

    gradcheck(fn, [x, w, b])
    gradgradcheck(fn, [x, w, b], atol=1e-4)


@pytest.mark.parametrize("stride,padding,output_padding,groups", [
    (1, 0, 0, 1), (2, 1, 1, 1), (2, 0, 0, 2), (3, 1, 2, 1)])
def test_conv_transpose2d(stride, padding, output_padding, groups):
    x = T(2, 4, 4, 5)
    w = T(4, 6 // groups, 3, 3)
    b = T(6)

    def fn(x, w, b):
        return F.conv_transpose2d(x, w, b, stride=stride, padding=padding,
                                  output_padding=output_padding, groups=groups)

    gradcheck(fn, [x, w, b])
    gradgradcheck(fn, [x, w, b], atol=1e-4)


def test_conv1d():
    x, w, b = T(2, 3, 9), T(5, 3, 3), T(5)
    gradcheck(lambda x, w, b: F.conv1d(x, w, b, stride=2, padding=1), [x, w, b])


def test_conv_transpose_matches_conv_adjoint():
    # <conv(x, w), y> == <x, conv_transpose(y, w)>
    x = rng.standard_normal((2, 3, 8, 8))
    w = rng.standard_normal((5, 3, 3, 3))
    y = F.conv2d(ax.tensor(x), ax.tensor(w), stride=2, padding=1)
    gy = rng.standard_normal(y.shape)
    lhs = float((y.numpy() * gy).sum())
    xt = F.conv_transpose2d(ax.tensor(gy), ax.tensor(w), stride=2, padding=1, output_padding=1)
    rhs = float((x * xt.numpy()).sum())
    assert np.isclose(lhs, rhs)


@pytest.mark.parametrize("kernel,stride,padding", [(2, 2, 0), (3, 1, 1), (3, 2, 1)])
def test_pooling(kernel, stride, padding):
    x = T(2, 3, 6, 6)
    x.data[...] = rng.permutation(x.data.size).reshape(x.shape) / x.data.size  # no ties
    gradcheck(lambda t: F.max_pool2d(t, kernel, stride, padding), [x])
    gradgradcheck(lambda t: F.max_pool2d(t, kernel, stride, padding), [x], atol=1e-4)
    gradcheck(lambda t: F.avg_pool2d(t, kernel, stride, padding), [x])
    gradgradcheck(lambda t: F.avg_pool2d(t, kernel, stride, padding), [x], atol=1e-4)
    gradcheck(lambda t: F.adaptive_avg_pool2d(t, (2, 3)), [x])
    gradcheck(lambda t: F.max_pool1d(t[:, :, 0], kernel, stride, padding), [x])


@pytest.mark.parametrize("kernel,stride,padding", [(2, 2, 0), (3, 1, 1), (3, 2, 1), (2, 2, 1)])
@pytest.mark.parametrize("data", ["ties", "nan"])
def test_max_pool_fast_backward_is_bitwise_the_general_one(kernel, stride, padding, data):
    """A first-order backward routes the gradient with the forward output it kept; ``create_graph``
    takes the general path (MaxPool2dBackward, which pools again). Both send every window's gradient
    to its first maximum, so ties (after ReLU) and NaNs give identical bits."""
    x = rng.standard_normal((2, 3, 9, 9)).astype(np.float32)
    x = np.maximum(x, 0) if data == "ties" else np.where(rng.random(x.shape) < 0.05, np.nan, x)
    g = rng.standard_normal(F.max_pool2d(ax.tensor(x), kernel, stride, padding).shape).astype(np.float32)
    grads = []
    for create_graph in (False, True):
        t = ax.tensor(x, requires_grad=True)
        y = F.max_pool2d(t, kernel, stride, padding)
        (y * ax.tensor(g)).sum().backward(create_graph=create_graph)
        grads.append(t.grad.numpy())
    assert grads[0].view(np.uint32).tobytes() == grads[1].view(np.uint32).tobytes()


def test_max_pool_backward_after_an_in_place_change_of_its_output():
    """The kept output is used only while the output tensor is unmodified. Under ``no_grad`` an
    in-place op may still change it: then the backward pools again, so the gradient goes to the
    maxima of the input, as before the change."""
    x = rng.standard_normal((2, 3, 8, 8))
    t = ax.tensor(x, requires_grad=True)
    F.max_pool2d(t, 2).sum().backward()
    expected = t.grad.numpy()
    t = ax.tensor(x, requires_grad=True)
    y = F.max_pool2d(t, 2)
    with ax.no_grad():
        y.mul_(0.0)  # every pooled value becomes 0: comparing the windows with it would pick wrong inputs
    assert y._version > 0
    y.sum().backward()
    np.testing.assert_array_equal(t.grad.numpy(), expected)


def test_conv_matches_reference_loop():
    x = rng.standard_normal((1, 2, 5, 5))
    w = rng.standard_normal((3, 2, 3, 3))
    out = F.conv2d(ax.tensor(x), ax.tensor(w), padding=1).numpy()
    xp = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)))
    ref = np.zeros((1, 3, 5, 5))
    for o in range(3):
        for i in range(5):
            for j in range(5):
                ref[0, o, i, j] = (xp[0, :, i:i + 3, j:j + 3] * w[o]).sum()
    np.testing.assert_allclose(out, ref, atol=1e-10)


def test_losses():
    logits = T(4, 5)
    target = ax.tensor([0, 3, 4, 1])
    gradcheck(lambda z: F.cross_entropy(z, target), [logits])
    gradcheck(lambda z: F.cross_entropy(z, target, label_smoothing=0.1), [logits])
    gradgradcheck(lambda z: F.cross_entropy(z, target), [logits], atol=1e-4)
    probs_t = ax.softmax(ax.tensor(rng.standard_normal((4, 5))), axis=-1)
    gradcheck(lambda z: F.cross_entropy(z, probs_t), [logits])
    y = ax.tensor(rng.integers(0, 2, size=(4, 5)).astype(np.float64))
    gradcheck(lambda z: F.binary_cross_entropy_with_logits(z, y), [logits])
    p = T(4, 5)
    p.data[...] = rng.uniform(0.1, 0.9, size=p.shape)
    gradcheck(lambda z: F.binary_cross_entropy(z, y), [p])
    t2 = T(4, 5, grad=False)
    gradcheck(lambda z: F.mse_loss(z, t2), [logits])
    gradcheck(lambda z: F.smooth_l1_loss(z, t2), [logits])
    gradcheck(lambda z: F.huber_loss(z, t2, delta=0.3), [logits])
    gradcheck(lambda z: F.kl_div(F.log_softmax(z, -1), probs_t, reduction="batchmean"), [logits])


def test_cross_entropy_matches_numpy():
    z = rng.standard_normal((6, 4))
    y = rng.integers(0, 4, size=6)
    loss = F.cross_entropy(ax.tensor(z), ax.tensor(y)).item()
    lse = np.log(np.exp(z).sum(1))
    ref = np.mean(lse - z[np.arange(6), y])
    assert np.isclose(loss, ref, rtol=1e-6)


def test_cross_entropy_ignore_index_and_weights():
    z = T(5, 3)
    y = ax.tensor([0, 2, -100, 1, 2])
    w = ax.tensor([1.0, 2.0, 0.5], dtype=ax.float64)
    gradcheck(lambda t: F.cross_entropy(t, y, weight=w, ignore_index=-100), [z])
    zz = z.numpy()
    lse = np.log(np.exp(zz).sum(1))
    keep = [0, 1, 3, 4]
    yy = np.array([0, 2, 0, 1, 2])
    wi = w.numpy()[yy[keep]]
    ref = np.sum(wi * (lse[keep] - zz[keep, yy[keep]])) / wi.sum()
    assert np.isclose(F.cross_entropy(z, y, weight=w, ignore_index=-100).item(), ref)


def test_norms():
    x = T(4, 6)
    w, b = T(6), T(6)
    gradcheck(lambda t, w, b: F.layer_norm(t, (6,), w, b), [x, w, b])
    gradgradcheck(lambda t, w, b: F.layer_norm(t, (6,), w, b), [x, w, b], atol=1e-4)
    gradcheck(lambda t, w: F.rms_norm(t, (6,), w), [x, w])
    x4 = T(3, 4, 2, 2)
    g4, b4 = T(4), T(4)
    gradcheck(lambda t, g, b: F.group_norm(t, 2, g, b), [x4, g4, b4])
    gradcheck(lambda t, g, b: F.batch_norm(t, None, None, g, b, training=True), [x4, g4, b4])


def test_attention():
    q, k, v = T(2, 3, 4), T(2, 5, 4), T(2, 5, 4)
    gradcheck(lambda a, b, c: F.scaled_dot_product_attention(a, b, c), [q, k, v])
    q2, k2, v2 = T(2, 4, 4), T(2, 4, 4), T(2, 4, 4)
    gradcheck(lambda a, b, c: F.scaled_dot_product_attention(a, b, c, is_causal=True), [q2, k2, v2])


def test_higher_order_scalar():
    x = ax.tensor(1.5, dtype=ax.float64, requires_grad=True)
    y = x ** 4
    (g,) = ax.autograd.grad(y, x, create_graph=True)
    (gg,) = ax.autograd.grad(g, x, create_graph=True)
    (ggg,) = ax.autograd.grad(gg, x)
    assert np.isclose(g.item(), 4 * 1.5 ** 3)
    assert np.isclose(gg.item(), 12 * 1.5 ** 2)
    assert np.isclose(ggg.item(), 24 * 1.5)


def test_custom_function():
    class Cube(ax.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            return x ** 3

        @staticmethod
        def backward(ctx, g):
            (x,) = ctx.inputs
            return (g * 3 * x * x,)

    x = T(3)
    gradcheck(Cube.apply, [x])
    gradgradcheck(Cube.apply, [x])
