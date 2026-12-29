"""Milestone 5: graph neural networks, time-series forecasting, online learning, reinforcement learning,
federated and split learning."""

import copy
import warnings

import numpy as np
import pytest

import axyvora as ax
import axyvora.nn as nn
from axyvora import federated as fed
from axyvora import gnn, online, rl
from axyvora import timeseries as ts
from axyvora.data import datasets


# --------------------------------------------------------------------------- #
# GNN
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def sbm():
    return gnn.stochastic_block_model([50, 50, 50], 0.15, 0.01, n_features=16, feature_noise=1.5, seed=0)


def _dense_adj(g):
    a = np.zeros((g.num_nodes, g.num_nodes))
    a[g.edge_index[1], g.edge_index[0]] = 1
    return a


def test_gcn_matches_dense_formula_and_gradients(sbm):
    ax.manual_seed(0)
    conv = gnn.GCNConv(16, 8)
    a = _dense_adj(sbm) + np.eye(sbm.num_nodes)
    d = a.sum(1)
    an = a / np.sqrt(d[:, None] * d[None, :])
    x = ax.tensor(sbm.x.numpy(), requires_grad=True)
    out = conv(x, sbm)
    np.testing.assert_allclose(out.numpy(), an @ (sbm.x.numpy() @ conv.lin.weight.numpy().T), atol=1e-5)
    out.sum().backward()
    np.testing.assert_allclose(x.grad.numpy(), an.T @ np.ones((sbm.num_nodes, 8)) @ conv.lin.weight.numpy(), atol=1e-4)


def test_gat_matches_dense_masked_attention(sbm):
    ax.manual_seed(0)
    gat = gnn.GATConv(16, 4, heads=2)
    h = (sbm.x.numpy() @ gat.lin.weight.numpy().T).reshape(-1, 2, 4)
    s_src, s_dst = (h * gat.att_src.numpy()).sum(-1), (h * gat.att_dst.numpy()).sum(-1)
    sc = s_dst[:, None, :] + s_src[None, :, :]
    sc = np.where(sc > 0, sc, 0.2 * sc)
    adj = (_dense_adj(sbm) + np.eye(sbm.num_nodes)) > 0
    sc = np.where(adj[:, :, None], sc, -np.inf)
    al = np.exp(sc - sc.max(1, keepdims=True))
    al /= al.sum(1, keepdims=True)
    ref = np.einsum("dsh,shc->dhc", al, h).reshape(-1, 8) + gat.bias.numpy()
    np.testing.assert_allclose(gat(sbm.x, sbm).numpy(), ref, atol=1e-5)


def test_sage_aggregations(sbm):
    ax.manual_seed(0)
    a = _dense_adj(sbm)
    x = sbm.x.numpy()
    for aggr in ("mean", "sum", "max"):
        conv = gnn.SAGEConv(16, 4, aggr=aggr)
        if aggr == "mean":
            agg = (a @ x) / np.maximum(a.sum(1, keepdims=True), 1)
        elif aggr == "sum":
            agg = a @ x
        else:
            agg = np.stack([np.where(a[i][:, None] > 0, x, -np.inf).max(0) if a[i].any() else np.zeros(16)
                            for i in range(len(a))])
        ref = agg @ conv.lin_neigh.weight.numpy().T + conv.lin_neigh.bias.numpy() + x @ conv.lin_root.weight.numpy().T
        np.testing.assert_allclose(conv(sbm.x, sbm).numpy(), ref, atol=1e-4, err_msg=aggr)


def test_gcn_beats_mlp_on_node_classification(sbm):
    idx = np.random.default_rng(0).permutation(sbm.num_nodes)
    tr, te = idx[:30], idx[30:]
    y = ax.tensor(sbm.y)

    class GCN(nn.Module):
        def __init__(self):
            super().__init__()
            self.c1, self.c2 = gnn.GCNConv(16, 16), gnn.GCNConv(16, 3)

        def forward(self, x, g):
            return self.c2(nn.functional.relu(self.c1(x, g)), g)

    def fit(model, graph):
        opt = ax.optim.Adam(model.parameters(), lr=0.01)
        for _ in range(120):
            out = model(sbm.x, sbm) if graph else model(sbm.x)
            loss = nn.functional.cross_entropy(out[ax.tensor(tr)], y[ax.tensor(tr)])
            opt.zero_grad()
            loss.backward()
            opt.step()
        out = model(sbm.x, sbm) if graph else model(sbm.x)
        return (out.numpy().argmax(1)[te] == sbm.y[te]).mean()

    ax.manual_seed(1)
    acc_gcn = fit(GCN(), True)
    ax.manual_seed(1)
    acc_mlp = fit(nn.Sequential(nn.Linear(16, 16), nn.ReLU(), nn.Linear(16, 3)), False)
    assert acc_gcn > 0.9 and acc_gcn > acc_mlp + 0.2


def test_graph_batching_and_pooling():
    g1 = gnn.Graph([[0, 1], [1, 0]], 2, x=np.ones((2, 3)))
    g2 = gnn.Graph([[0, 1, 2], [1, 2, 0]], 3, x=2 * np.ones((3, 3)))
    b = gnn.batch_graphs([g1, g2])
    assert b.num_nodes == 5 and b.num_graphs == 2 and b.edge_index.max() == 4
    np.testing.assert_array_equal(b.batch, [0, 0, 1, 1, 1])
    x = ax.tensor(np.arange(15, dtype=np.float32).reshape(5, 3), requires_grad=True)
    np.testing.assert_allclose(gnn.global_mean_pool(x, b.batch, 2).numpy(), [[1.5, 2.5, 3.5], [9, 10, 11]])
    np.testing.assert_allclose(gnn.global_add_pool(x, b.batch, 2).numpy()[1], [27, 30, 33])
    mx = gnn.global_max_pool(x, b.batch, 2)
    np.testing.assert_allclose(mx.numpy(), [[3, 4, 5], [12, 13, 14]])
    mx.sum().backward()
    assert x.grad.numpy().sum() == 6
    with pytest.raises(ValueError):
        gnn.Graph([[0], [5]], 3)


# --------------------------------------------------------------------------- #
# time series
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def seasonal_series():
    rng = np.random.default_rng(0)
    t = np.arange(2000)
    return 10 + 0.003 * t + 2 * np.sin(2 * np.pi * t / 24) + 0.3 * rng.standard_normal(2000)


def test_windows_metrics_and_baselines(seasonal_series):
    X, Y = ts.make_windows(np.arange(10), input_len=3, horizon=2, stride=2)
    np.testing.assert_array_equal(X[1], [2, 3, 4])
    np.testing.assert_array_equal(Y[1], [5, 6])
    np.testing.assert_array_equal(ts.seasonal_naive_forecast(np.arange(10), 5, 3), [7, 8, 9, 7, 8])
    np.testing.assert_array_equal(ts.naive_forecast(np.arange(4), 2), [3, 3])
    y, p = np.array([1.0, 2, 4]), np.array([1.0, 3, 2])
    assert ts.mae(y, p) == pytest.approx(1.0) and ts.rmse(y, p) == pytest.approx(np.sqrt(5 / 3))
    assert ts.mase(y, p, np.arange(10.0), season=1) == pytest.approx(1.0)
    assert ts.smape(y, y) == 0
    hw = ts.HoltWinters(season=24, grid=4).fit(seasonal_series[:600])
    f = hw.forecast(24)
    naive = ts.naive_forecast(seasonal_series[:600], 24)
    assert ts.mae(seasonal_series[600:624], f) < ts.mae(seasonal_series[600:624], naive)
    np.testing.assert_array_equal(ts.seasonal_mean_forecast(np.arange(10.0), 4, season=2, cycles=2), [7, 8, 7, 8])


def test_holt_winters_trend_options():
    t = np.arange(140.0)
    clean = 20 + 0.5 * t + 3 * np.tile([1.0, -1, 0, 2, -2, 0.5, -0.5], 20)
    hw = ts.HoltWinters(season=7).fit(clean[:126])  # exact level, trend and season: the fit is exact
    np.testing.assert_allclose(hw.forecast(14), clean[126:], atol=1e-6)
    noisy = clean + np.random.default_rng(1).normal(0, 2, 140)
    damped = ts.HoltWinters(season=7, damped=True).fit(noisy[:126])
    assert damped.phi in ts.HoltWinters.PHIS
    steps = np.diff(damped.forecast(70)[::7])  # same weekday, week over week: the trend fades
    assert np.all(np.abs(steps[1:]) <= np.abs(steps[:-1]) + 1e-9)
    flat = ts.HoltWinters(season=7, trend=False).fit(noisy[:126]).forecast(14)
    np.testing.assert_allclose(flat[:7], flat[7:])  # no trend: the forecast repeats each season
    with pytest.raises(ValueError):
        ts.HoltWinters(trend=False, damped=True)
    with pytest.raises(ValueError):
        ts.HoltWinters(season=7).fit(noisy[:7])
    with pytest.raises(ValueError):
        ts.seasonal_mean_forecast(np.ones(3), 2, season=7)


def test_dlinear_and_nbeats_beat_seasonal_naive(seasonal_series):
    L, H = 96, 24
    X, Y = ts.make_windows(seasonal_series[:1600], L, H)
    results = {}
    for name, model in (("dlinear", ts.DLinear(L, H)), ("nbeats", ts.NBeats(L, H, n_blocks=2, width=64, layers=2))):
        ax.manual_seed(0)
        ax.Trainer(model, ax.optim.Adam(model.parameters(), lr=1e-3), nn.MSELoss(), verbose=0).fit((X, Y), epochs=8,
                                                                                                    batch_size=64)
        model.eval()

        def f(hist, m=model):
            with ax.no_grad():
                return m(ax.tensor(hist[-L:][None].astype(np.float32))).numpy()[0]

        results[name] = ts.backtest(f, seasonal_series, L, H, n_windows=10, season=24).metrics["mase"]
    snaive = ts.backtest(lambda h: ts.seasonal_naive_forecast(h, H, 24), seasonal_series, L, H, 10, 24)
    assert results["dlinear"] < snaive.metrics["mase"] and results["nbeats"] < snaive.metrics["mase"]


def test_dlinear_decomposition_and_channels():
    m = ts.DLinear(30, 5, kernel_size=5)
    x = ax.tensor(np.random.default_rng(0).standard_normal((4, 30)).astype(np.float32))
    trend, rem = m.decompose(x)
    np.testing.assert_allclose((trend + rem).numpy(), x.numpy(), atol=1e-6)
    np.testing.assert_allclose(trend.numpy()[:, 10], x.numpy()[:, 8:13].mean(1), atol=1e-6)
    assert m(ax.tensor(np.zeros((2, 30, 3), np.float32))).shape == (2, 5, 3)
    with pytest.raises(ValueError):
        ts.DLinear(30, 5, kernel_size=4)


# --------------------------------------------------------------------------- #
# online learning
# --------------------------------------------------------------------------- #
def test_adwin_detects_change_without_false_alarms():
    rng = np.random.default_rng(0)
    a = online.ADWIN()
    s = np.r_[rng.random(2000) < 0.2, rng.random(2000) < 0.6].astype(float)
    det = [i for i, v in enumerate(s) if a.update(v)]
    assert det and all(d >= 2000 for d in det) and det[0] < 2200
    assert a.width < 2200  # the old regime was dropped
    inc = online.ADWIN(direction="increase")
    falling = np.r_[rng.random(1500) < 0.6, rng.random(1500) < 0.1].astype(float)
    assert not any(inc.update(v) for v in falling)  # improvements are not drift for an error stream
    ph = online.PageHinkley(threshold=20)
    assert any(ph.update(v) for v in s)  # the full stream contains the change


def test_online_learner_recovers_from_drift_by_clearing_stale_replay():
    rng = np.random.default_rng(0)
    n = 5000
    X = rng.standard_normal((n, 4)).astype(np.float32)
    w1, w2 = np.array([1, -1, 0.5, 0]), np.array([-1, 1, 0, 0.5])
    y = np.where(np.arange(n) < 2500, X @ w1 > 0, X @ w2 > 0).astype(np.int64)

    def run(detector):
        ax.manual_seed(0)
        m = nn.Sequential(nn.Linear(4, 16), nn.ReLU(), nn.Linear(16, 2))
        learner = online.OnlineLearner(m, ax.optim.Adam(m.parameters(), lr=0.01), nn.functional.cross_entropy,
                                       replay_size=1000, detector=detector)
        return online.prequential(learner, zip(X, y))

    plain, adaptive = run(None), run(online.ADWIN(delta=0.01, direction="increase"))
    assert plain["history"][:2500].mean() > 0.9
    assert adaptive["drifts"] and adaptive["drifts"][0] > 2500
    assert adaptive["history"][2500:3000].mean() > plain["history"][2500:3000].mean() + 0.3


def test_running_stats():
    rs = online.RunningStats()
    data = np.random.default_rng(0).standard_normal((500, 3)) * [1, 2, 3] + [5, 0, -1]
    for row in data:
        rs.update(row)
    np.testing.assert_allclose(rs.mean, data.mean(0), atol=1e-10)
    np.testing.assert_allclose(rs.var, data.var(0, ddof=1), atol=1e-10)
    sc = online.OnlineStandardScaler().learn(data)
    assert np.abs(sc.transform(data).mean(0)).max() < 1e-5


# --------------------------------------------------------------------------- #
# reinforcement learning
# --------------------------------------------------------------------------- #
def test_cartpole_dynamics_and_api():
    env = rl.CartPole(seed=0)
    o1, info = env.reset(seed=3)
    assert o1.shape == (4,) and info == {}
    traj1 = [env.step(1)[0] for _ in range(5)]
    env.reset(seed=3)
    np.testing.assert_array_equal(traj1, [env.step(1)[0] for _ in range(5)])  # seeded and deterministic
    assert traj1[-1][1] > 0  # pushing right accelerates the cart right
    env.reset(seed=0)
    steps, done = 0, False
    while not done:
        _, r, term, trunc, _ = env.step(1)
        steps += 1
        done = term or trunc
    assert term and steps < 50  # always pushing right topples the pole
    g = rl.GridWorld(3)
    g.reset()
    for a in (1, 1, 2, 2):
        o, r, term, _, _ = g.step(a)
    assert term and r == 1.0 and o.argmax() == 8


def test_replay_buffer_ring():
    b = rl.ReplayBuffer(3, 2, seed=0)
    for i in range(5):
        b.add([i, i], i % 2, float(i), [i + 1, i + 1], i == 4)
    assert len(b) == 3 and set(b.rewards.tolist()) == {2.0, 3.0, 4.0}
    o, a, r, o2, d = b.sample(10)
    assert o.shape == (10, 2) and set(r.tolist()) <= {2.0, 3.0, 4.0}


def test_ppo_learns_cartpole():
    ppo = rl.PPO(4, 2, seed=0).learn(lambda i: rl.CartPole(seed=i), total_steps=40_000, n_envs=8)
    random_return = rl.evaluate(rl.CartPole(), lambda o: np.random.default_rng(0).integers(2), 10)
    trained = rl.evaluate(rl.CartPole(), ppo.act, 10)
    assert trained > 150 and trained > 5 * random_return
    assert ppo.history[-1]["mean_return"] > ppo.history[0]["mean_return"]


def test_dqn_improves_over_random():
    dqn = rl.DQN(4, 2, learning_starts=500, target_update=250, seed=0).learn(rl.CartPole(seed=0), total_steps=8000)
    assert np.mean(dqn.episode_returns[-10:]) > 2 * np.mean(dqn.episode_returns[:10])


# --------------------------------------------------------------------------- #
# federated and split learning
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def fed_data():
    x, y = datasets.make_digits(2500, seed=0)
    x = x.reshape(len(x), -1).astype(np.float32)
    y = y.astype(np.int64)
    parts = np.array_split(np.random.default_rng(0).permutation(2000), 8)
    clients = [fed.Client(i, (x[p], y[p])) for i, p in enumerate(parts)]
    return clients, (x[2000:], y[2000:])


def _model_fn():
    ax.manual_seed(0)
    return nn.Sequential(nn.Linear(256, 32), nn.ReLU(), nn.Linear(32, 10))


def test_fedavg_learns_and_secure_aggregation_is_exact(fed_data):
    clients, test = fed_data
    plain = fed.FederatedServer(_model_fn, seed=0)
    h = plain.fit(clients, rounds=12, local_epochs=2, lr=0.1, fraction=0.5, eval_data=test)
    assert h[-1]["accuracy"] > 0.6 and h[-1]["accuracy"] > h[0]["accuracy"]
    assert all(r["bytes_up"] > 0 and len(r["clients"]) == 4 for r in h)
    secure = fed.FederatedServer(_model_fn, seed=0)
    secure.fit(clients, rounds=12, local_epochs=2, lr=0.1, fraction=0.5, secure_aggregation=True)
    for k, v in plain.global_state.items():
        np.testing.assert_allclose(secure.global_state[k], v, rtol=1e-5, atol=1e-6)


def test_pairwise_masks_cancel_and_hide_updates():
    masks = fed.pairwise_masks([3, 7, 9], {"w": (4, 5)}, round_seed=1)
    np.testing.assert_allclose(sum(m["w"] for m in masks.values()), 0, atol=1e-12)
    assert all(np.abs(m["w"]).mean() > 0.3 for m in masks.values())


def test_robust_aggregation_resists_malicious_clients(fed_data):
    clients, test = fed_data
    bad = [fed.Client(c.client_id, c.data, byzantine=c.client_id < 2) for c in clients]
    accs = {}
    for agg in ("fedavg", "median", "trimmed_mean"):
        srv = fed.FederatedServer(_model_fn, aggregator=agg, trim_fraction=0.25, seed=0)
        accs[agg] = srv.fit(bad, rounds=8, local_epochs=1, lr=0.1, eval_data=test)[-1]["accuracy"]
    assert accs["median"] > accs["fedavg"] + 0.2 and accs["trimmed_mean"] > accs["fedavg"] + 0.2
    with pytest.raises(ValueError, match="secure aggregation"):
        fed.FederatedServer(_model_fn, aggregator="median").fit(clients, rounds=1, secure_aggregation=True)


def test_a_trimmed_mean_that_trims_nobody_says_so(fed_data):
    clients, _ = fed_data
    with pytest.warns(UserWarning, match="of 4 clients leaves out none"):
        fed.FederatedServer(_model_fn, aggregator="trimmed_mean", seed=0).fit(clients[:4], rounds=1, lr=0.1)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fed.FederatedServer(_model_fn, aggregator="trimmed_mean", trim_fraction=0.25).fit(clients[:4], rounds=1, lr=0.1)
    with pytest.raises(ValueError, match="trim_fraction"):
        fed.FederatedServer(_model_fn, aggregator="trimmed_mean", trim_fraction=-0.1)


def test_fedprox_and_dp_run(fed_data):
    clients, test = fed_data
    for kw in ({"aggregator": "fedprox", "mu": 0.1}, {}):
        srv = fed.FederatedServer(_model_fn, seed=0, **kw)
        extra = {} if kw else {"dp_clip": 1.0, "dp_noise": 0.2}
        h = srv.fit(clients, rounds=6, local_epochs=1, lr=0.1, eval_data=test, **extra)
        assert h[-1]["accuracy"] > 0.3


def test_split_learning_equals_centralized_training(fed_data):
    clients, _ = fed_data
    x, y = clients[0].data
    ax.manual_seed(0)
    bottom, top = nn.Sequential(nn.Linear(256, 32), nn.ReLU()), nn.Sequential(nn.Linear(32, 10))
    full = nn.Sequential(copy.deepcopy(bottom), copy.deepcopy(top))
    client = fed.SplitClient(bottom, ax.optim.SGD(bottom.parameters(), lr=0.1))
    server = fed.SplitServer(top, ax.optim.SGD(top.parameters(), lr=0.1), nn.functional.cross_entropy)
    opt = ax.optim.SGD(full.parameters(), lr=0.1)
    for i in range(0, 200, 50):
        grad, loss = server.step(client.forward(x[i:i + 50]), y[i:i + 50])
        client.backward(grad)
        opt.zero_grad()
        ref = nn.functional.cross_entropy(full(ax.tensor(x[i:i + 50])), ax.tensor(y[i:i + 50]))
        ref.backward()
        opt.step()
        assert loss == pytest.approx(ref.item(), rel=1e-6)
    for a, b in zip(list(bottom.parameters()) + list(top.parameters()), full.parameters()):
        np.testing.assert_allclose(a.numpy(), b.numpy(), rtol=1e-6, atol=1e-7)
    assert client.bytes_sent > 0 and client.bytes_received > 0
    assert fed.unpack(fed.pack({"a": np.arange(3)}))["a"].tolist() == [0, 1, 2]


# --------------------------------------------------------------------------- #
# what production data does to them
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("replay", [0, 64])
def test_online_regression_with_plain_numbers_as_targets(replay):
    """Targets of shape (n,) against outputs of shape (n, 1) broadcast to (n, n): only the mean was learned."""
    ax.manual_seed(0)
    model = nn.Linear(2, 1)
    learner = online.OnlineLearner(model, ax.optim.SGD(model.parameters(), lr=0.05), nn.functional.mse_loss,
                                   replay_size=replay)
    rng = np.random.default_rng(1)
    for _ in range(400):
        x = rng.normal(size=2)
        learner.learn_one(x, float(2 * x[0] - x[1]))
    np.testing.assert_allclose(model.weight.numpy(), [[2, -1]], atol=0.02)


def test_a_broken_example_does_not_reach_the_online_model():
    ax.manual_seed(0)
    model = nn.Sequential(nn.Linear(2, 4), nn.BatchNorm1d(4), nn.Linear(4, 1))
    learner = online.OnlineLearner(model, ax.optim.SGD(model.parameters(), lr=0.01), nn.functional.mse_loss,
                                   replay_size=8, detector=online.ADWIN())
    rng = np.random.default_rng(0)
    for _ in range(10):
        learner.learn_one(rng.normal(size=2), 1.0)
    before = {k: v.numpy().copy() for k, v in model.state_dict().items() if not k.startswith("1.")}
    for x, y, match in (([np.nan, 1.0], 1.0, "x contains NaN"), ([1.0, np.inf], 1.0, "x contains NaN"),
                        ([1.0, 1.0], np.nan, "the loss is nan")):
        with pytest.raises(ValueError, match=match):
            learner.learn_one(x, y)
    for k, v in before.items():
        np.testing.assert_array_equal(model.state_dict()[k].numpy(), v)
    for _ in range(20):  # nor is it kept for the replay
        learner.learn_one(rng.normal(size=2), 1.0)
    assert all(np.isfinite(v.numpy()).all() for v in model.state_dict().values())


def test_running_statistics_leave_missing_values_out():
    rng = np.random.default_rng(0)
    x = rng.normal(3, 2, (200, 3))
    x[rng.random(x.shape) < 0.2] = np.nan
    x[:, 2] = np.nan
    x[5, 2] = 7
    x[9, 0] = np.inf
    stats = online.RunningStats()
    stats.update(x[:50])
    for row in x[50:]:
        stats.update(row)
    known = np.where(np.isfinite(x), x, np.nan)
    np.testing.assert_allclose(stats.mean, np.nanmean(known, axis=0), rtol=1e-12)
    np.testing.assert_allclose(stats.var[:2], np.nanvar(known[:, :2], axis=0, ddof=1), rtol=1e-12)
    assert stats.n == 200 and stats.var[2] == 0
    scaler = online.OnlineStandardScaler()
    for v in ([0.1, 1.0], [0.1, 2.0], [0.1, 3.0]) * 10:
        scaler.learn(v)
    a, b = scaler.transform([0.101, 2.0])  # a feature that was constant so far
    assert abs(a - 0.001) < 1e-6 and abs(b) < 1e-6


def test_drift_detectors_refuse_values_that_would_disable_them():
    for detector in (online.ADWIN(), online.PageHinkley(threshold=5)):
        for v in (np.nan, np.inf):
            with pytest.raises(ValueError, match="finite"):
                detector.update(v)
        assert any([detector.update(v) for v in [0.0] * 200 + [1.0] * 200])


def test_ppo_goes_on_learning_at_the_full_rate():
    agent = rl.PPO(4, 2, n_steps=16, epochs=1, lr=1e-3)
    agent.learn(lambda i: rl.CartPole(seed=i), 160, n_envs=2)
    assert agent.opt.param_groups[0]["lr"] == 1e-3

    class Interrupted(rl.CartPole):
        def step(self, action):
            if agent.opt.param_groups[0]["lr"] < 1e-3:
                raise KeyboardInterrupt
            return super().step(action)

    with pytest.raises(KeyboardInterrupt):
        agent.learn(lambda i: Interrupted(seed=i), 160, n_envs=2)
    assert agent.opt.param_groups[0]["lr"] == 1e-3


class _Counter:
    """The observation is the number of steps so far; the time limit ends the episode after three."""

    def __init__(self, dtype=np.float64):
        self.dtype = dtype

    def reset(self, seed=None):
        self.t = 0
        return np.array([self.t], self.dtype), {}

    def step(self, action):
        self.t += 1
        return np.array([self.t], self.dtype), 0.0, False, self.t >= 3, {}


def test_ppo_values_a_truncated_episode_by_the_state_it_reached():
    agent = rl.PPO(1, 2, lr=0.0, gamma=1.0, gae_lambda=1.0, n_steps=3, epochs=1, minibatch_size=3)
    agent.critic = nn.Linear(1, 1)  # value = observation
    agent.critic.load_state_dict({"weight": ax.ones(1, 1), "bias": ax.zeros(1)})
    agent.learn(lambda i: _Counter(), 3, n_envs=1)
    # Every return is the value of the last state, 3; the values are 0, 1 and 2.
    assert agent.history[0]["value_loss"] == pytest.approx((9 + 4 + 1) / 3)
    venv = rl.SyncVectorEnv([_Counter])
    venv.reset()
    seen = [(float(venv.step([0])[0][0, 0]), float(venv.final_obs[0, 0])) for _ in range(4)]
    assert seen == [(1, 1), (2, 2), (0, 3), (1, 1)]


def test_agents_refuse_observations_of_another_shape():
    class Discrete(_Counter):
        def reset(self, seed=None):
            super().reset()
            return 0, {}

    for env, dim in ((Discrete, 1), (_Counter, 3)):
        with pytest.raises(ValueError, match="obs_dim"):
            rl.PPO(dim, 2, n_steps=4).learn(lambda i, env=env: env(), 8, n_envs=1)
        with pytest.raises(ValueError, match="obs_dim"):
            rl.DQN(dim, 2).learn(env(), 8)


def _linear_clients(sizes, seed=0):
    rng = np.random.default_rng(seed)
    w = rng.normal(size=(4, 3))
    x = [rng.normal(size=(n, 4)).astype(np.float32) for n in sizes]
    return [fed.Client(i, (a, (a @ w).argmax(1))) for i, a in enumerate(x)]


def _linear_server(aggregator="fedavg"):
    def model():
        ax.manual_seed(0)
        return nn.Linear(4, 3)

    return fed.FederatedServer(model, aggregator)


def test_clients_without_data_do_not_take_part():
    for aggregator in ("fedavg", "median"):
        alone, joined = _linear_server(aggregator), _linear_server(aggregator)
        alone.fit(_linear_clients([40, 40, 40]), rounds=2)
        joined.fit(_linear_clients([40, 40, 40, 0, 0, 0, 0]), rounds=2)
        np.testing.assert_array_equal(alone.global_state["weight"], joined.global_state["weight"])
    for clients in ([], _linear_clients([0, 0])):  # the average of nothing made every weight NaN
        with pytest.raises(ValueError, match="no clients with data"):
            _linear_server().fit(clients)


def test_integer_masks_cancel_exactly_and_look_uniform():
    masks = fed.pairwise_masks([3, 7, 9], {"w": (50, 40), "n": ()}, round_seed=1, scale=None)
    for name in ("w", "n"):
        assert not np.add.reduce([m[name] for m in masks.values()], axis=0).any()
    top = np.bincount((masks[3]["w"].reshape(-1) >> np.uint64(61)).astype(int), minlength=8)
    assert top.min() > 180 and top.max() < 330  # 2,000 numbers in 8 equal ranges


def test_secure_aggregation_refuses_updates_it_cannot_encode():
    client = fed.Client(5, (np.ones((4, 4), np.float32) * 1e18, np.zeros(4, np.int64)))
    with np.errstate(all="ignore"), pytest.raises(ValueError, match="client 5"):
        _linear_server().fit([client], rounds=3, secure_aggregation=True)


def test_a_masked_update_says_nothing_about_its_client(monkeypatch):
    sent = []
    pack = fed.pack
    monkeypatch.setattr(fed, "pack", lambda arrays: (sent.append(arrays), pack(arrays))[1])
    plain, secure = _linear_server(), _linear_server()
    clients = _linear_clients([500, 2000, 3000])
    plain.fit(clients, rounds=2, lr=0.2)
    updates = sent[1:4]
    del sent[:]
    secure.fit(clients, rounds=2, lr=0.2, secure_aggregation=True)
    for c, true, masked in zip(clients, updates, sent[1:4]):
        weighted = true["weight"] * c.num_samples
        assert np.abs(masked["weight"]).mean() > 1e5 * np.abs(weighted).mean()
    np.testing.assert_allclose(secure.global_state["weight"], plain.global_state["weight"], atol=1e-6)
    masks = [m["weight"] - u["weight"] * c.num_samples for c, u, m in zip(clients, updates, sent[1:4])]
    del sent[:]
    secure.fit(clients, rounds=1, secure_aggregation=True)  # another call does not use the same masks again
    assert not np.allclose(sent[1]["weight"], masks[0], rtol=1e-3)
    clients[1].client_id = 0
    with pytest.raises(ValueError, match="same client_id"):
        secure.fit(clients, secure_aggregation=True)


@pytest.mark.parametrize("sizes", [[50] * 4, [970, 10, 10, 10]])
def test_noise_of_private_averaging_covers_the_largest_client(sizes):
    server = _linear_server()
    before = server.global_state["weight"]
    steps = []
    for _ in range(200):
        server.fit(_linear_clients(sizes), rounds=1, lr=0.0, dp_clip=1.0, dp_noise=1.0)
        after = server.global_state["weight"]
        steps.append(after - before)
        before = after
    assert np.std(steps) == pytest.approx(max(sizes) / sum(sizes), rel=0.06)


def test_settings_that_would_only_look_private_are_refused():
    clients = _linear_clients([20, 20, 20])
    with pytest.raises(ValueError, match="needs dp_clip"):
        _linear_server().fit(clients, dp_noise=1.0)
    for aggregator in ("median", "trimmed_mean"):
        with pytest.raises(ValueError, match="calibrated for an average"):
            _linear_server(aggregator).fit(clients, dp_clip=1.0, dp_noise=1.0)


def test_integer_buffers_and_snapshots_of_the_global_model():
    def model():
        ax.manual_seed(0)
        return nn.Sequential(nn.BatchNorm1d(4), nn.Linear(4, 3))

    for secure in (False, True):
        server = fed.FederatedServer(model)
        start = server.global_state
        clients = [fed.Client(c.client_id, (c.data[0].tolist(), c.data[1].tolist())) for c in _linear_clients([70] * 7)]
        server.fit(clients, rounds=3, batch_size=10, secure_aggregation=secure)
        assert int(server.global_state["0.num_batches_tracked"]) == 21  # 7 batches in each of 3 rounds
        assert int(start["0.num_batches_tracked"]) == 0 and not np.array_equal(start["1.weight"],
                                                                               server.global_state["1.weight"])
