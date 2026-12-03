"""High-frequency trading: order books, microstructure features, backtests and low-latency inference.

The pieces a trading team needs to take a model from tick data to a live decision loop:

* :class:`OrderBook`: an incremental level-2 book (price-level updates, best prices, depth
  snapshots) and :func:`simulate`, a synthetic limit-order-book generator whose order flow
  carries a weak, known signal, for tests, demos and pipeline checks.
* Microstructure features: :func:`mid`, :func:`microprice`, :func:`spread`, :func:`imbalance`,
  :func:`order_flow_imbalance` (Cont, Kukanov and Stoikov 2014) and :func:`feature_matrix`.
* Labels and validation: :func:`forward_return`, :func:`direction_labels` and
  :func:`purged_splits` (walk-forward folds with purging and an embargo, so labels that
  look into the future never leak into training).
* :func:`backtest`: an event-driven backtest that charges the spread, fees and a decision
  latency, with PnL, Sharpe, drawdown and turnover.
* :class:`FastPredictor`: runs an exported MLP with preallocated buffers and no per-call
  allocation, and :func:`measure_latency` reports p50/p99/p99.9 in microseconds.
* :class:`RiskGate`: pre-trade limits on position, order size and order rate, with a
  drawdown kill switch.

Everything is NumPy and the standard library, so the module ships in the inference-only
``axyvora-runtime`` wheel. Python adds microseconds of overhead per call: use
:mod:`axyvora.firmware` to compile the same model to C when that matters, and measure on
your own hardware. :func:`simulate` is synthetic data; nothing here is a trading
recommendation or a claim about real markets.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Sequence

import numpy as np

from . import _chain

__all__ = ["OrderBook", "MarketData", "simulate", "mid", "microprice", "spread", "imbalance",
           "order_flow_imbalance", "rolling_volatility", "feature_matrix", "forward_return", "direction_labels",
           "purged_splits", "BacktestResult", "backtest", "FastPredictor", "LatencyStats", "measure_latency",
           "RiskLimits", "RiskGate"]


# -- order book ------------------------------------------------------------------------------------- #

class OrderBook:
    """An incremental level-2 order book: the total size resting at each price on each side.

    ``update("bid", 100.01, 300)`` sets a level; size 0 removes it. Prices are snapped to
    ``tick`` so float noise never creates two levels for one price.
    """

    def __init__(self, tick: float = 0.01) -> None:
        if tick <= 0:
            raise ValueError("tick must be positive")
        self.tick = float(tick)
        self._sides: dict = {"bid": {}, "ask": {}}
        self.updates = 0

    def _key(self, price: float) -> int:
        return int(round(price / self.tick))

    def update(self, side: str, price: float, size: float) -> None:
        if side not in self._sides:
            raise ValueError(f"side must be 'bid' or 'ask', not {side!r}")
        if size < 0:
            raise ValueError("size must be >= 0")
        book = self._sides[side]
        k = self._key(price)
        if size == 0:
            book.pop(k, None)
        else:
            book[k] = float(size)
        self.updates += 1

    def clear(self) -> None:
        for book in self._sides.values():
            book.clear()

    def levels(self, side: str, depth: int = 5) -> list:
        """``[(price, size)]`` best first."""
        book = self._sides[side]
        keys = sorted(book, reverse=(side == "bid"))[:depth]
        return [(k * self.tick, book[k]) for k in keys]

    def best_bid(self) -> Optional[tuple]:
        lv = self.levels("bid", 1)
        return lv[0] if lv else None

    def best_ask(self) -> Optional[tuple]:
        lv = self.levels("ask", 1)
        return lv[0] if lv else None

    @property
    def crossed(self) -> bool:
        b, a = self.best_bid(), self.best_ask()
        return b is not None and a is not None and b[0] >= a[0]

    def mid(self) -> float:
        b, a = self.best_bid(), self.best_ask()
        return float("nan") if b is None or a is None else (b[0] + a[0]) / 2

    def snapshot(self, depth: int = 5) -> dict:
        """``bid_px, bid_sz, ask_px, ask_sz`` arrays of length ``depth`` (NaN price / 0 size where empty)."""
        out = {}
        for side in ("bid", "ask"):
            px = np.full(depth, np.nan)
            sz = np.zeros(depth)
            for i, (p, s) in enumerate(self.levels(side, depth)):
                px[i], sz[i] = p, s
            out[f"{side}_px"], out[f"{side}_sz"] = px, sz
        return out


@dataclass
class MarketData:
    """Level-2 snapshots: ``*_px`` / ``*_sz`` are ``(n, depth)`` with level 0 the best price."""

    ts_ns: np.ndarray
    bid_px: np.ndarray
    bid_sz: np.ndarray
    ask_px: np.ndarray
    ask_sz: np.ndarray
    trade_sign: np.ndarray  #: +1 buyer-initiated, -1 seller-initiated, 0 no trade
    trade_size: np.ndarray
    tick: float = 0.01

    def __len__(self) -> int:
        return len(self.ts_ns)

    def slice(self, start: int, stop: int) -> "MarketData":
        return MarketData(*(getattr(self, f)[start:stop] for f in ("ts_ns", "bid_px", "bid_sz", "ask_px", "ask_sz",
                                                                   "trade_sign", "trade_size")), tick=self.tick)


def simulate(n: int = 10_000, depth: int = 5, tick: float = 0.01, start_price: float = 100.0,
             signal: float = 0.6, persistence: float = 0.9, seed: int = 0, step_ns: int = 100_000) -> MarketData:
    """Synthetic level-2 data with a known, weak predictive signal.

    A latent order-flow pressure ``z`` follows an AR(1) with ``persistence``. It tilts the
    sizes at the best bid and ask (so the book imbalance reveals it) and the probability that
    the mid moves up or down a tick on the next event (``signal`` sets how strongly). With
    ``signal=0`` the mid is a driftless random walk that no model can predict: use it as the
    null case.
    """
    rng = np.random.default_rng(seed)
    z = np.zeros(n)
    eps = rng.standard_normal(n)
    for t in range(1, n):
        z[t] = persistence * z[t - 1] + math.sqrt(1 - persistence ** 2) * eps[t]
    p_move = 0.35
    p_up = 1.0 / (1.0 + np.exp(-signal * 2.0 * z))  # P(up | move)
    u_move, u_dir = rng.random(n), rng.random(n)
    steps = np.where(u_move < p_move, np.where(u_dir < np.roll(p_up, 1), 1, -1), 0)
    steps[0] = 0
    # Spreads of 1 or 3 ticks around the same half-tick mid: a wider book never moves the mid, so with
    # signal=0 the mid is an exact random walk (an even spread would shift the mid by half a tick and
    # then revert, a mechanical edge that a model would learn).
    half = np.where(rng.random(n) < 0.9, 0, 1)  # extra ticks on each side: mostly one-tick spreads
    ref = int(round(start_price / tick)) + np.cumsum(steps)  # the tick just below the mid
    bid0 = ref - half
    ask0 = ref + 1 + half
    levels = np.arange(depth)
    bid_px = (bid0[:, None] - levels[None, :]) * tick
    ask_px = (ask0[:, None] + levels[None, :]) * tick
    base = rng.gamma(2.0, 100.0, size=(n, 2, depth)) * (1 + 0.3 * levels)[None, None, :]
    tilt = np.exp(0.8 * z)
    base[:, 0, 0] *= tilt
    base[:, 1, 0] /= tilt
    bid_sz, ask_sz = np.round(base[:, 0]), np.round(base[:, 1])
    bid_sz, ask_sz = np.maximum(bid_sz, 1), np.maximum(ask_sz, 1)
    trade = rng.random(n) < 0.3
    trade_sign = np.where(trade, np.where(rng.random(n) < 1.0 / (1.0 + np.exp(-z)), 1, -1), 0)
    trade_size = np.where(trade, np.round(rng.gamma(1.5, 40.0, n)) + 1, 0)
    ts = np.arange(n, dtype=np.int64) * int(step_ns) + rng.integers(0, max(1, step_ns // 10), n)
    return MarketData(np.sort(ts), bid_px, bid_sz, ask_px, ask_sz, trade_sign.astype(np.int8), trade_size, tick)


# -- features -------------------------------------------------------------------------------------- #

def _l1(md: Any) -> tuple:
    if isinstance(md, MarketData):
        return md.bid_px[:, 0], md.bid_sz[:, 0], md.ask_px[:, 0], md.ask_sz[:, 0]
    raise TypeError("expected MarketData")


def mid(md: MarketData) -> np.ndarray:
    """``(best bid + best ask) / 2``."""
    bp, _, ap, _ = _l1(md)
    return (bp + ap) / 2


def spread(md: MarketData) -> np.ndarray:
    """``best ask - best bid``."""
    bp, _, ap, _ = _l1(md)
    return ap - bp


def microprice(md: MarketData) -> np.ndarray:
    """Size-weighted mid: leans towards the side with less resting size (where the price is likely to go)."""
    bp, bs, ap, as_ = _l1(md)
    return (bp * as_ + ap * bs) / (bs + as_)


def imbalance(md: MarketData, levels: int = 1) -> np.ndarray:
    """``(bid size - ask size) / (bid size + ask size)`` over the best ``levels``, in [-1, 1]."""
    b = md.bid_sz[:, :levels].sum(axis=1)
    a = md.ask_sz[:, :levels].sum(axis=1)
    return (b - a) / np.maximum(b + a, 1e-12)


def order_flow_imbalance(md: MarketData) -> np.ndarray:
    """Level-1 order-flow imbalance between consecutive snapshots (0 for the first).

    ``e_t = 1[Pb_t >= Pb_{t-1}] qb_t - 1[Pb_t <= Pb_{t-1}] qb_{t-1}
          - 1[Pa_t <= Pa_{t-1}] qa_t + 1[Pa_t >= Pa_{t-1}] qa_{t-1}`` (Cont, Kukanov and Stoikov).
    """
    bp, bs, ap, as_ = _l1(md)
    out = np.zeros(len(bp))
    out[1:] = ((bp[1:] >= bp[:-1]) * bs[1:] - (bp[1:] <= bp[:-1]) * bs[:-1]
               - (ap[1:] <= ap[:-1]) * as_[1:] + (ap[1:] >= ap[:-1]) * as_[:-1])
    return out


def _rolling_sum(x: np.ndarray, window: int) -> np.ndarray:
    c = np.concatenate([[0.0], np.cumsum(x)])
    out = np.empty(len(x))
    idx = np.arange(len(x))
    lo = np.maximum(idx + 1 - window, 0)
    out[:] = c[idx + 1] - c[lo]
    return out


def rolling_volatility(x: np.ndarray, window: int = 20) -> np.ndarray:
    """Standard deviation of the one-step changes of ``x`` over the trailing ``window`` (causal)."""
    r = np.diff(np.asarray(x, dtype=np.float64), prepend=x[0])
    n = np.minimum(np.arange(1, len(r) + 1), window)
    s1, s2 = _rolling_sum(r, window), _rolling_sum(r * r, window)
    return np.sqrt(np.maximum(s2 / n - (s1 / n) ** 2, 0.0))


def feature_matrix(md: MarketData, windows: Sequence[int] = (5, 20)) -> tuple:
    """``(X, names)``: causal features for every snapshot (row t uses data up to t only).

    Columns: L1 and L-depth imbalance, spread and microprice offset in ticks, OFI and trade
    sign summed over each window, and mid volatility over each window.
    """
    m = mid(md)
    tick = md.tick
    cols = {
        "imbalance_l1": imbalance(md, 1),
        f"imbalance_l{md.bid_sz.shape[1]}": imbalance(md, md.bid_sz.shape[1]),
        "spread_ticks": spread(md) / tick,
        "microprice_offset_ticks": (microprice(md) - m) / tick,
    }
    ofi = order_flow_imbalance(md)
    depth = md.bid_sz[:, 0] + md.ask_sz[:, 0]
    for w in windows:
        n = np.minimum(np.arange(1, len(depth) + 1), w)
        scale = np.maximum(_rolling_sum(depth, w) / n, 1e-12)  # trailing mean L1 depth: causal normalisation
        cols[f"ofi_{w}"] = _rolling_sum(ofi, w) / scale
        cols[f"trade_sign_{w}"] = _rolling_sum(md.trade_sign.astype(np.float64), w) / w
        cols[f"volatility_{w}"] = rolling_volatility(m, w) / tick
    names = list(cols)
    return np.stack([cols[k] for k in names], axis=1).astype(np.float32), names


# -- labels and validation ---------------------------------------------------------------------------- #

def forward_return(price: np.ndarray, horizon: int) -> np.ndarray:
    """``price[t + horizon] - price[t]``; NaN for the last ``horizon`` rows."""
    p = np.asarray(price, dtype=np.float64)
    out = np.full(len(p), np.nan)
    if horizon < len(p):
        out[:len(p) - horizon] = p[horizon:] - p[:-horizon]
    return out


def direction_labels(price: np.ndarray, horizon: int, threshold: float = 0.0) -> tuple:
    """``(labels, valid)``: 1 up, 0 flat, -1 down over ``horizon`` steps (moves within ``threshold`` are flat).

    ``valid`` is False for the tail where the future is unknown: drop those rows.
    """
    r = forward_return(price, horizon)
    valid = ~np.isnan(r)
    labels = np.zeros(len(r), dtype=np.int64)
    labels[valid & (r > threshold)] = 1
    labels[valid & (r < -threshold)] = -1
    return labels, valid


def purged_splits(n: int, n_splits: int = 5, horizon: int = 0, embargo: int = 0,
                  min_train: Optional[int] = None) -> list:
    """Walk-forward ``(train_idx, test_idx)`` folds that never leak the future.

    The data is cut into ``n_splits + 1`` contiguous blocks; fold k tests on block k+1 and
    trains on everything before it, minus the last ``horizon + embargo`` rows (whose labels
    overlap the test block). Training never uses rows after the test block.
    """
    if n_splits < 1:
        raise ValueError("n_splits must be >= 1")
    bounds = np.linspace(0, n, n_splits + 2).astype(int)
    gap = int(horizon) + int(embargo)
    folds = []
    for k in range(n_splits):
        t0, t1 = bounds[k + 1], bounds[k + 2]
        train_end = max(t0 - gap, 0)
        if min_train is not None and train_end < min_train:
            continue
        if train_end == 0 or t1 <= t0:
            continue
        folds.append((np.arange(train_end), np.arange(t0, t1)))
    return folds


# -- backtest ------------------------------------------------------------------------------------- #

@dataclass
class BacktestResult:
    pnl: np.ndarray  #: cumulative PnL (marked to mid) after each step, net of costs
    position: np.ndarray  #: position held after each step
    trades: int
    traded_volume: float
    fees: float
    spread_cost: float
    stats: dict = field(default_factory=dict)

    def summary(self) -> str:
        s = self.stats
        return (f"pnl {s['total_pnl']:.4f} | sharpe/step {s['sharpe_per_step']:.4f} | max drawdown "
                f"{s['max_drawdown']:.4f} | trades {self.trades} | volume {self.traded_volume:.0f} | fees "
                f"{self.fees:.4f} | spread paid {self.spread_cost:.4f} | hit rate {s['hit_rate']:.3f}")


def _targets(sig: np.ndarray, threshold: float, exit_threshold: Optional[float], size: float) -> np.ndarray:
    sig = np.nan_to_num(sig)
    if exit_threshold is None:
        return np.where(np.abs(sig) > threshold, np.sign(sig) * size, 0.0)
    out = np.zeros(len(sig))
    pos = 0.0
    for t, s in enumerate(sig):
        if abs(s) > threshold:
            pos = math.copysign(size, s)
        elif pos != 0 and s * math.copysign(1.0, pos) < exit_threshold:
            pos = 0.0
        out[t] = pos
    return out


def backtest(signal: np.ndarray, md: MarketData, *, latency: int = 1, threshold: float = 0.0,
             exit_threshold: Optional[float] = None, size: float = 1.0, max_position: float = 1.0,
             fee_per_unit: float = 0.0, fee_bps: float = 0.0,
             periods_per_year: Optional[float] = None) -> BacktestResult:
    """Trade ``signal`` against ``md`` with marketable orders and return the result.

    At step t the target position is ``sign(signal[t]) * size`` where ``|signal[t]| >
    threshold``. Otherwise it is flat, or, with ``exit_threshold``, the position is held until
    the signal in its direction falls below ``exit_threshold`` (hysteresis: fewer round trips
    through the spread). Positions are capped at ``max_position``. The order reaches the market
    ``latency`` steps later and fills at that step's best ask (buys) or best bid (sells), so
    the spread, ``fee_per_unit`` and ``fee_bps`` are paid on every trade. Positions are marked
    to the mid. Fills are assumed at the touch for any size: there is no queue position or
    market impact, so treat results as an upper bound and keep sizes small.
    """
    sig = np.asarray(signal, dtype=np.float64)
    n = len(md)
    if len(sig) != n:
        raise ValueError(f"signal has {len(sig)} rows, market data {n}")
    if latency < 0:
        raise ValueError("latency must be >= 0")
    target = np.clip(_targets(sig, threshold, exit_threshold, size), -max_position, max_position)
    bid, ask = md.bid_px[:, 0], md.ask_px[:, 0]
    m = (bid + ask) / 2
    pos = np.zeros(n)
    cash = np.zeros(n)
    p, c = 0.0, 0.0
    trades, volume, fees, spread_cost = 0, 0.0, 0.0, 0.0
    for t in range(n):
        d = t - latency
        if d >= 0:
            delta = target[d] - p
            if delta != 0:
                px = ask[t] if delta > 0 else bid[t]
                fee = abs(delta) * (fee_per_unit + px * fee_bps * 1e-4)
                c -= delta * px + fee
                spread_cost += abs(delta) * abs(px - m[t])
                fees += fee
                volume += abs(delta)
                trades += 1
                p = target[d]
        pos[t], cash[t] = p, c
    pnl = cash + pos * m
    step = np.diff(pnl, prepend=0.0)
    sd = step.std()
    sharpe = float(step.mean() / sd) if sd > 0 else 0.0
    peak = np.maximum.accumulate(pnl)
    held = np.concatenate([[0.0], pos[:-1]]) != 0
    stats = {
        "total_pnl": float(pnl[-1]) if n else 0.0,
        "sharpe_per_step": sharpe,
        "sharpe_annualised": sharpe * math.sqrt(periods_per_year) if periods_per_year else None,
        "max_drawdown": float((peak - pnl).max()) if n else 0.0,
        "hit_rate": float((step[held] > 0).mean()) if held.any() else 0.0,
        "time_in_market": float((pos != 0).mean()) if n else 0.0,
    }
    return BacktestResult(pnl, pos, trades, volume, fees, spread_cost, stats)


# -- low-latency inference ------------------------------------------------------------------------------ #

class FastPredictor:
    """Run an exported MLP on one feature vector at a time with no per-call allocation.

    ``model`` is an ``.axm`` path or bytes, an ``ExportedProgram``, or a model plus
    ``example_inputs``. Weights are float32 and contiguous; every intermediate result goes
    into a buffer allocated once. :meth:`predict_into` writes into your array; calling the
    object returns a copy. Not thread-safe: use one predictor per thread.
    """

    def __init__(self, model: Any, example_inputs: Any = None) -> None:
        self.chain = _chain.lower(model, example_inputs)
        self.input_size, self.output_size = self.chain.input_size, self.chain.output_size
        self._steps: list = []
        self._x = np.zeros(self.input_size, dtype=np.float32)
        cur = self._x
        for lay in self.chain.layers:
            if lay.kind == "dense":
                buf = np.zeros(lay.weight.shape[0], dtype=np.float32)
                self._steps.append(("dense", np.ascontiguousarray(lay.weight, dtype=np.float32),
                                    None if lay.bias is None else lay.bias.astype(np.float32), cur, buf))
                cur = buf
            else:
                if cur is self._x:  # never overwrite the caller's input copy in place before a dense layer
                    buf = np.zeros_like(cur)
                    self._steps.append(("copy", cur, buf))
                    cur = buf
                scratch = np.zeros_like(cur)
                self._steps.append((lay.kind, cur, scratch, np.float32(lay.alpha)))
        self._out = cur

    def _run(self, x: np.ndarray) -> np.ndarray:
        np.copyto(self._x, x.reshape(-1), casting="same_kind")
        for step in self._steps:
            kind = step[0]
            if kind == "dense":
                _, w, b, src, dst = step
                np.dot(w, src, out=dst)
                if b is not None:
                    np.add(dst, b, out=dst)
            elif kind == "copy":
                np.copyto(step[2], step[1])
            else:
                _, buf, tmp, alpha = step
                if kind == "relu":
                    np.maximum(buf, 0, out=buf)
                elif kind == "leaky_relu":
                    np.multiply(buf, alpha, out=tmp)
                    np.maximum(buf, tmp, out=buf) if alpha <= 1 else np.minimum(buf, tmp, out=buf)
                elif kind == "tanh":
                    np.tanh(buf, out=buf)
                elif kind in ("sigmoid", "silu"):
                    np.negative(buf, out=tmp)
                    np.exp(tmp, out=tmp)
                    np.add(tmp, 1, out=tmp)
                    if kind == "sigmoid":
                        np.reciprocal(tmp, out=buf)
                    else:
                        np.divide(buf, tmp, out=buf)
                elif kind == "softmax":
                    np.subtract(buf, buf.max(), out=buf)
                    np.exp(buf, out=buf)
                    np.divide(buf, buf.sum(), out=buf)
                else:  # gelu variants: rare in latency-critical models, so this path allocates
                    buf[...] = _chain.apply_activation(kind, buf.astype(np.float64)).astype(np.float32)
        return self._out

    def predict_into(self, x: np.ndarray, out: np.ndarray) -> np.ndarray:
        """Write the model's output for one sample ``x`` into ``out`` (float32, ``output_size``)."""
        np.copyto(out, self._run(np.asarray(x)))
        return out

    def __call__(self, x: Any) -> np.ndarray:
        """Output for one sample (a 1-D copy)."""
        return self._run(np.asarray(x, dtype=np.float32)).copy()

    def predict_batch(self, x: Any) -> np.ndarray:
        """Vectorised output for ``(batch, input_size)`` rows (allocates; for backtests, not the hot path)."""
        return _chain.run(self.chain, x).astype(np.float32)


@dataclass
class LatencyStats:
    """Per-call latency in microseconds, measured with ``time.perf_counter_ns``."""

    n: int
    mean_us: float
    p50_us: float
    p90_us: float
    p99_us: float
    p999_us: float
    max_us: float

    def __str__(self) -> str:
        return (f"n={self.n} mean={self.mean_us:.2f}us p50={self.p50_us:.2f}us p90={self.p90_us:.2f}us "
                f"p99={self.p99_us:.2f}us p99.9={self.p999_us:.2f}us max={self.max_us:.2f}us")


def measure_latency(fn: Callable[[Any], Any], inputs: Sequence[Any], n: int = 2000, warmup: int = 200) -> LatencyStats:
    """Call ``fn(inputs[i % len(inputs)])`` ``warmup + n`` times and summarise the last ``n`` call times."""
    if not len(inputs):
        raise ValueError("inputs is empty")
    for i in range(warmup):
        fn(inputs[i % len(inputs)])
    clock = time.perf_counter_ns
    times = np.empty(n, dtype=np.int64)
    k = len(inputs)
    for i in range(n):
        x = inputs[i % k]
        t0 = clock()
        fn(x)
        times[i] = clock() - t0
    us = times / 1000.0
    q = np.percentile(us, [50, 90, 99, 99.9])
    return LatencyStats(n, float(us.mean()), *(float(v) for v in q), float(us.max()))


# -- risk ------------------------------------------------------------------------------------------- #

@dataclass
class RiskLimits:
    max_position: float = 100.0
    max_order_size: float = 10.0
    max_orders_per_second: float = 50.0
    max_drawdown: float = float("inf")  #: kill switch: stop trading once PnL falls this far below its peak


class RiskGate:
    """Pre-trade checks for every order: call :meth:`check` before sending and :meth:`on_fill` after.

    Once the drawdown limit is hit the gate is *killed*: every order is rejected until
    :meth:`reset` is called by a person.
    """

    def __init__(self, limits: RiskLimits) -> None:
        self.limits = limits
        self.position = 0.0
        self.peak_pnl = 0.0
        self.pnl = 0.0
        self.killed = False
        self.rejections: dict = {}
        self._sent: list = []

    def _reject(self, reason: str) -> tuple:
        self.rejections[reason] = self.rejections.get(reason, 0) + 1
        return False, reason

    def check(self, quantity: float, now_ns: Optional[int] = None) -> tuple:
        """``(ok, reason)`` for an order of signed ``quantity`` (+ buy, - sell)."""
        lim = self.limits
        if self.killed:
            return self._reject("killed")
        if quantity == 0:
            return self._reject("zero quantity")
        if abs(quantity) > lim.max_order_size:
            return self._reject("order size")
        if abs(self.position + quantity) > lim.max_position:
            return self._reject("position")
        now = time.monotonic_ns() if now_ns is None else int(now_ns)
        window = 1_000_000_000
        self._sent = [t for t in self._sent if now - t < window]
        if len(self._sent) + 1 > lim.max_orders_per_second:
            return self._reject("order rate")
        self._sent.append(now)
        return True, "ok"

    def on_fill(self, quantity: float) -> None:
        self.position += quantity

    def on_pnl(self, pnl: float) -> None:
        """Report the current PnL; trips the kill switch on a drawdown beyond the limit."""
        self.pnl = float(pnl)
        self.peak_pnl = max(self.peak_pnl, self.pnl)
        if self.peak_pnl - self.pnl > self.limits.max_drawdown:
            self.killed = True

    def reset(self) -> None:
        self.killed = False
        self.peak_pnl = self.pnl
