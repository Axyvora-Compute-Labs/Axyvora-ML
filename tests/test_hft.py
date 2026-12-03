"""Tests for ``axyvora.hft``: order book, features, labels, splits, backtest, fast inference and risk."""

import numpy as np
import pytest

import axyvora as ax
from axyvora import cli, hft, nn


def test_order_book_levels_and_snapshot():
    book = hft.OrderBook(tick=0.01)
    for px, sz in [(100.00, 5), (99.99, 7), (99.98, 1)]:
        book.update("bid", px, sz)
    for px, sz in [(100.01, 3), (100.03, 4)]:
        book.update("ask", px, sz)
    book.update("bid", 99.98 + 1e-9, 2)  # float noise snaps to the same level
    assert book.best_bid() == pytest.approx((100.00, 5)) and book.best_ask() == pytest.approx((100.01, 3))
    assert book.mid() == pytest.approx(100.005)
    assert [round(p, 2) for p, _ in book.levels("bid")] == [100.00, 99.99, 99.98]
    assert book.levels("bid")[-1][1] == 2
    book.update("bid", 100.00, 0)
    assert book.best_bid()[0] == pytest.approx(99.99)
    snap = book.snapshot(depth=4)
    assert np.isnan(snap["ask_px"][2]) and snap["ask_sz"][2] == 0 and snap["bid_sz"][0] == 7
    assert not book.crossed
    book.update("bid", 100.05, 1)
    assert book.crossed
    with pytest.raises(ValueError):
        book.update("mid", 1, 1)
    with pytest.raises(ValueError):
        book.update("bid", 1, -1)
    book.clear()
    assert np.isnan(book.mid())


def test_simulate_is_a_valid_deterministic_book():
    md = hft.simulate(3_000, depth=4, seed=3)
    assert len(md) == 3_000 and md.bid_px.shape == (3_000, 4)
    assert (md.ask_px[:, 0] > md.bid_px[:, 0]).all()
    assert (np.diff(md.bid_px, axis=1) < 0).all() and (np.diff(md.ask_px, axis=1) > 0).all()
    assert (md.bid_sz > 0).all() and (np.diff(md.ts_ns) >= 0).all()
    again = hft.simulate(3_000, depth=4, seed=3)
    np.testing.assert_array_equal(md.bid_px, again.bid_px)
    assert len(md.slice(10, 20)) == 10


def test_features_are_bounded_and_causal():
    md = hft.simulate(2_000, seed=1)
    full, names = hft.feature_matrix(md)
    head, _ = hft.feature_matrix(md.slice(0, 700))
    np.testing.assert_allclose(full[:700], head, rtol=1e-6, atol=1e-6)
    assert full.shape == (2_000, len(names)) and np.isfinite(full).all()
    imb = hft.imbalance(md, 3)
    assert (np.abs(imb) <= 1).all()
    mp = hft.microprice(md)
    assert ((mp >= md.bid_px[:, 0]) & (mp <= md.ask_px[:, 0])).all()
    assert (hft.spread(md) > 0).all()


def _md(bid_px, ask_px, bid_sz=None, ask_sz=None):
    n = len(bid_px)
    col = lambda v: np.asarray(v, dtype=float)[:, None]  # noqa: E731
    return hft.MarketData(np.arange(n, dtype=np.int64), col(bid_px), col(bid_sz or [1] * n), col(ask_px),
                          col(ask_sz or [1] * n), np.zeros(n, np.int8), np.zeros(n))


def test_order_flow_imbalance_by_hand():
    md = _md([10, 10, 11, 11], [12, 12, 12, 11.5], bid_sz=[5, 8, 2, 2], ask_sz=[4, 4, 6, 3])
    # t1: bid same (+8 -5), ask same (-4 +4) -> 3; t2: bid up (+2), ask same (-6 +4) -> 0
    # t3: bid same (+2 -2), ask down (-3) -> -3
    np.testing.assert_allclose(hft.order_flow_imbalance(md), [0, 3, 0, -3])


def test_labels_and_forward_returns():
    price = np.array([1.0, 2.0, 2.0, 1.0, 1.5])
    np.testing.assert_allclose(hft.forward_return(price, 2)[:3], [1.0, -1.0, -0.5])
    labels, valid = hft.direction_labels(price, 2, threshold=0.75)
    assert valid.tolist() == [True, True, True, False, False]
    assert labels.tolist()[:3] == [1, -1, 0]


def test_purged_splits_never_leak():
    folds = hft.purged_splits(1_000, n_splits=4, horizon=10, embargo=5)
    assert len(folds) == 4
    for train, test in folds:
        assert train.max() + 15 < test.min() and len(np.intersect1d(train, test)) == 0
        assert (np.diff(test) == 1).all()
    assert hft.purged_splits(1_000, 4, horizon=10, min_train=500)[0][0].size >= 500
    with pytest.raises(ValueError):
        hft.purged_splits(10, 0)


def test_backtest_by_hand():
    md = _md([10, 10, 11, 11, 12], [11, 11, 12, 12, 13])
    r = hft.backtest(np.array([1.0, 0, 0, 0, 0]), md, latency=1, threshold=0.5, fee_per_unit=0.1)
    # buy 1 at t1 (ask 11), sell at t2 (bid 11) after the signal goes flat: two trades, two fees
    assert r.trades == 2 and r.position.tolist() == [0, 1, 0, 0, 0]
    assert r.stats["total_pnl"] == pytest.approx(-0.2)
    assert r.fees == pytest.approx(0.2) and r.spread_cost == pytest.approx(1.0)
    held = hft.backtest(np.array([1.0, 0.3, 0.3, -0.1, 0]), md, latency=1, threshold=0.5, exit_threshold=0.0)
    assert held.position.tolist() == [0, 1, 1, 1, 0]  # held while the edge stays >= 0, closed when it turns
    assert held.stats["total_pnl"] == pytest.approx(12 - 11)  # bought at 11 (t1 ask), sold at 12 (t4 bid)
    zero = hft.backtest(np.zeros(5), md)
    assert zero.trades == 0 and zero.stats["total_pnl"] == 0
    with pytest.raises(ValueError):
        hft.backtest(np.zeros(3), md)


def test_spread_changes_never_move_the_mid():
    # an even spread would shift the mid by half a tick and revert: a mechanical edge in the "null" market
    md = hft.simulate(20_000, seed=4, signal=0.0)
    m = hft.mid(md) / md.tick
    np.testing.assert_allclose(m % 1, 0.5, atol=1e-6)  # always on the half tick
    assert set(np.unique(np.round(hft.spread(md) / md.tick))) == {1, 3}
    fwd = hft.forward_return(hft.mid(md), 10)
    v = ~np.isnan(fwd)
    assert abs(np.corrcoef(hft.spread(md)[v], fwd[v])[0, 1]) < 0.03


def test_simulated_signal_is_found_and_absent_without_it():
    fwd = {}
    for s in (0.6, 0.0):
        md = hft.simulate(20_000, seed=2, signal=s)
        r = hft.forward_return(hft.mid(md), 10)
        v = ~np.isnan(r)
        fwd[s] = np.corrcoef(hft.imbalance(md)[v], r[v])[0, 1]
    assert fwd[0.6] > 0.2 and abs(fwd[0.0]) < 0.05


@pytest.mark.parametrize("acts", [
    (nn.ReLU(), nn.Tanh()), (nn.LeakyReLU(0.1), nn.Sigmoid()), (nn.SiLU(), nn.Softmax(-1)), (nn.GELU(), nn.ReLU()),
])
def test_fast_predictor_matches_the_model(acts):
    ax.manual_seed(0)
    model = nn.Sequential(nn.Linear(5, 12), acts[0], nn.Linear(12, 4), acts[1])
    model.eval()
    fp = hft.FastPredictor(model, ax.tensor(np.zeros((1, 5), np.float32)))
    x = np.random.default_rng(0).standard_normal((6, 5)).astype(np.float32)
    with ax.no_grad():
        ref = model(ax.tensor(x)).numpy()
    for i in range(6):
        np.testing.assert_allclose(fp(x[i]), ref[i], rtol=1e-5, atol=1e-5)
    out = np.zeros(4, np.float32)
    assert fp.predict_into(x[0], out) is out
    np.testing.assert_allclose(fp.predict_batch(x), ref, rtol=1e-5, atol=1e-5)


def test_fast_predictor_never_modifies_the_input():
    model = nn.Sequential(nn.ReLU(), nn.Linear(3, 2))
    fp = hft.FastPredictor(model, ax.tensor(np.zeros((1, 3), np.float32)))
    x = np.array([-1.0, 2.0, -3.0], np.float32)
    first = fp(x)
    np.testing.assert_array_equal(x, [-1.0, 2.0, -3.0])
    np.testing.assert_allclose(fp(x), first)


def test_measure_latency_orders_percentiles():
    stats = hft.measure_latency(lambda v: v * 2, [np.ones(4)], n=300, warmup=10)
    assert stats.n == 300 and 0 < stats.p50_us <= stats.p99_us <= stats.p999_us <= stats.max_us
    assert "p99.9=" in str(stats)
    with pytest.raises(ValueError):
        hft.measure_latency(lambda v: v, [])


def test_risk_gate_limits_and_kill_switch():
    gate = hft.RiskGate(hft.RiskLimits(max_position=3, max_order_size=2, max_orders_per_second=3, max_drawdown=5))
    assert gate.check(3, now_ns=0) == (False, "order size")
    for t in range(3):
        ok, _ = gate.check(1, now_ns=t)
        assert ok
        gate.on_fill(1)
    assert gate.check(1, now_ns=10) == (False, "position")
    assert gate.check(-1, now_ns=20) == (False, "order rate")  # three orders inside one second already
    assert gate.check(-1, now_ns=2_000_000_000)[0]
    gate.on_pnl(10)
    gate.on_pnl(4)  # 6 below the peak
    assert gate.killed and gate.check(-1, now_ns=3_000_000_000) == (False, "killed")
    gate.reset()
    assert gate.check(-1, now_ns=4_000_000_000)[0]
    assert gate.rejections == {"order size": 1, "position": 1, "order rate": 1, "killed": 1}


def test_cli(tmp_path, capsys):
    assert cli.main(["hft", "demo", "--steps", "3000"]) == 0
    out = capsys.readouterr().out
    assert "imbalance_l1" in out and "pnl" in out
    path = str(tmp_path / "m.axm")
    ax.export(nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 2)), ax.tensor(np.zeros((1, 4), np.float32)), path)
    assert cli.main(["hft", "latency", path, "--iters", "200", "--warmup", "20"]) == 0
    assert "FastPredictor" in capsys.readouterr().out
