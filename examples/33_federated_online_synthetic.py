"""Privacy-aware and adaptive learning: federated averaging, split learning, online drift adaptation,
synthetic tabular data — with energy accounting around the whole run.

1. FedAvg over 10 clients (IID) with secure aggregation vs centralised training;
2. split learning: the client sends only cut-layer activations; identical to central training;
3. a stream whose labelling rule flips half-way: ADWIN detects the drift and the learner drops stale replay data;
4. a Gaussian-copula synthesiser: column fidelity, train-on-synthetic accuracy, no copied records.
Run: python examples/33_federated_online_synthetic.py

Expected output (Apple M2, ~8 s):
    FedAvg (secure aggregation) 0.88 vs centralised 0.91
    split learning matches central training: True
    accuracy in the 500 samples after the drift: 0.90 with ADWIN, 0.30 without
    synthetic table: mean KS 0.02, TSTR accuracy 0.95x of real-data training, 0 copied rows
    energy: 1.95e-05 kWh, 0.009 g CO2e (method: estimate, an estimate)   [macOS: estimated; Linux: RAPL]
"""

import copy

import numpy as np

import axyvora as ax
import axyvora.nn as nn
from axyvora import energy, online
from axyvora import federated as fed
from axyvora import synthetic as syn
from axyvora.data import datasets
from axyvora.ml import DecisionTreeClassifier

with energy.track() as meter:
    # 1. federated averaging ---------------------------------------------------------- #
    x, y = datasets.make_digits(4000, seed=0)
    x, y = x.reshape(len(x), -1).astype(np.float32), y.astype(np.int64)
    parts = np.array_split(np.random.default_rng(0).permutation(3000), 10)
    clients = [fed.Client(i, (x[p], y[p])) for i, p in enumerate(parts)]

    def model_fn():
        ax.manual_seed(0)
        return nn.Sequential(nn.Linear(256, 64), nn.ReLU(), nn.Linear(64, 10))

    server = fed.FederatedServer(model_fn)
    hist = server.fit(clients, rounds=40, local_epochs=3, lr=0.1, fraction=0.5, secure_aggregation=True,
                      eval_data=(x[3000:], y[3000:]))
    central = model_fn()
    ax.Trainer(central, ax.optim.SGD(central.parameters(), lr=0.1), nn.CrossEntropyLoss(),
               verbose=0).fit((x[:3000], y[:3000]), epochs=30)
    central.eval()
    acc_c = float((central(ax.tensor(x[3000:])).numpy().argmax(1) == y[3000:]).mean())
    print(f"FedAvg (secure aggregation) {hist[-1]['accuracy']:.2f} vs centralised {acc_c:.2f}")
    assert hist[-1]["accuracy"] > acc_c - 0.1

    # 2. split learning ---------------------------------------------------------------- #
    ax.manual_seed(0)
    bottom, top = nn.Sequential(nn.Linear(256, 32), nn.ReLU()), nn.Sequential(nn.Linear(32, 10))
    full = nn.Sequential(copy.deepcopy(bottom), copy.deepcopy(top))
    client = fed.SplitClient(bottom, ax.optim.SGD(bottom.parameters(), lr=0.1))
    srv = fed.SplitServer(top, ax.optim.SGD(top.parameters(), lr=0.1), nn.functional.cross_entropy)
    opt = ax.optim.SGD(full.parameters(), lr=0.1)
    for i in range(0, 640, 64):
        grad, _ = srv.step(client.forward(x[i:i + 64]), y[i:i + 64])
        client.backward(grad)
        opt.zero_grad()
        nn.functional.cross_entropy(full(ax.tensor(x[i:i + 64])), ax.tensor(y[i:i + 64])).backward()
        opt.step()
    same = all(np.allclose(a.numpy(), b.numpy(), atol=1e-6)
               for a, b in zip(list(bottom.parameters()) + list(top.parameters()), full.parameters()))
    print("split learning matches central training:", same)
    assert same

    # 3. online learning with drift ------------------------------------------------------- #
    rng = np.random.default_rng(0)
    xs = rng.standard_normal((5000, 4)).astype(np.float32)
    ys = np.where(np.arange(5000) < 2500, xs @ [1, -1, 0.5, 0] > 0, xs @ [-1, 1, 0, 0.5] > 0).astype(np.int64)
    after = {}
    for name, det in (("ADWIN", online.ADWIN(delta=0.01, direction="increase")), ("none", None)):
        ax.manual_seed(0)
        m = nn.Sequential(nn.Linear(4, 16), nn.ReLU(), nn.Linear(16, 2))
        learner = online.OnlineLearner(m, ax.optim.Adam(m.parameters(), lr=0.01), nn.functional.cross_entropy,
                                       replay_size=1000, detector=det)
        after[name] = online.prequential(learner, zip(xs, ys))["history"][2500:3000].mean()
    print(f"accuracy in the 500 samples after the drift: {after['ADWIN']:.2f} with ADWIN, {after['none']:.2f} without")
    assert after["ADWIN"] > after["none"] + 0.3

    # 4. synthetic data -------------------------------------------------------------------- #
    n = 3000
    age = rng.normal(40, 12, n).clip(18, 90).round().astype(int)
    income = np.exp(9 + 0.02 * age + 0.4 * rng.standard_normal(n))
    table = {"age": age, "income": income, "city": rng.choice(["NYC", "SF", "LA"], n),
             "label": (income > np.median(income)).astype(int)}
    train = {k: v[:2000] for k, v in table.items()}
    test = {k: v[2000:] for k, v in table.items()}
    fake = syn.GaussianCopula(categorical=["label"]).fit(train).sample(2000, seed=1)
    fid = syn.fidelity_report(train, fake)
    util = syn.tstr(train, fake, test, "label", lambda: DecisionTreeClassifier(max_depth=5))
    dcr = syn.distance_to_closest_record(train, fake)
    print(f"synthetic table: mean KS {fid['mean_ks']:.2f}, TSTR accuracy {util['utility_ratio']:.2f}x of real-data "
          f"training, {dcr['exact_copies']} copied rows")
    assert fid["mean_ks"] < 0.05 and util["utility_ratio"] > 0.85 and dcr["exact_copies"] == 0

r = meter.report()
print(f"energy: {r['energy_kwh']:.2e} kWh, {r['co2e_kg'] * 1000:.3f} g CO2e (method: {r['method']}"
      f"{', an estimate' if not r['measured'] else ''})")
