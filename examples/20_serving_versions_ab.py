"""Production serving: model versions, canary traffic split, hot reload, API keys, REST + gRPC.

1. train two versions of a digit classifier and lay them out as a model repository
   (``repo/digits/1/model.axm``, ``repo/digits/2/model.onnx``);
2. serve the repository with API-key authentication, HTTP and gRPC (KServe v2);
3. send 10% of traffic to version 2 (canary), then promote it;
4. drop a new version 3 into the repository: it is picked up without downtime.
Run: python examples/20_serving_versions_ab.py

Expected output (measured on an Apple M-series laptop):
    v1 accuracy 0.20, v2 accuracy 0.83
    unauthenticated request rejected: HTTP 401
    canary: 10% split -> v2 served 8% of 300 users (deterministic: users are hashed to versions)
    promoted v2: 100% of requests, accuracy via the server 0.83
    hot reload: version 3 loaded while 4 clients kept sending requests (0 errors)
    gRPC (KServe v2): predictions match REST: True
"""

import os
import shutil
import tempfile
import threading

import numpy as np

import axyvora as ax
import axyvora.nn as nn
from axyvora.data import DataLoader, TensorDataset, datasets
from axyvora.serving import APIKeyAuth, ModelClient, ModelServer, ServerError
from axyvora.train import Trainer

x, y = datasets.make_digits(3000, size=16, noise=0.1, seed=0, flat=True)
x_tr, y_tr, x_te, y_te = x[:2500], y[:2500], x[2500:], y[2500:]


def train(hidden, epochs, seed):
    ax.manual_seed(seed)
    model = nn.Sequential(nn.Linear(256, hidden), nn.ReLU(), nn.Linear(hidden, 10))
    Trainer(model, ax.optim.Adam(model.parameters(), lr=3e-3), nn.CrossEntropyLoss(), verbose=0).fit(
        DataLoader(TensorDataset(x_tr, y_tr), batch_size=64, shuffle=True), epochs=epochs)
    model.eval()
    with ax.no_grad():
        acc = float((model(ax.tensor(x_te)).argmax(-1).numpy() == y_te).mean())
    return model, acc


v1, acc1 = train(4, 1, seed=0)
v2, acc2 = train(128, 6, seed=1)
print(f"v1 accuracy {acc1:.2f}, v2 accuracy {acc2:.2f}")

repo = tempfile.mkdtemp()
os.makedirs(os.path.join(repo, "digits", "1"))
os.makedirs(os.path.join(repo, "digits", "2"))
ax.export(v1, x_te[:1], os.path.join(repo, "digits", "1", "model.axm"), dynamic_batch=True)
ax.onnx.export(v2, x_te[:1], os.path.join(repo, "digits", "2", "model.onnx"), dynamic_batch=True)

auth = APIKeyAuth({"demo-predict-key": ["predict"], "demo-admin-key": ["predict", "admin"]})
try:
    import grpc  # noqa: F401

    grpc_port = 0
except ImportError:
    grpc_port = None

with ModelServer(repository=repo, port=0, grpc_port=grpc_port, auth=auth, poll_interval=0.2,
                 access_log=False) as server:
    user = ModelClient(server.url, api_key="demo-predict-key")
    admin = ModelClient(server.url, api_key="demo-admin-key")

    try:
        ModelClient(server.url).predict("digits", x_te[:1])
    except ServerError as e:
        print(f"unauthenticated request rejected: HTTP {e.status}")
        assert e.status == 401

    admin.set_traffic("digits", {"1": 0.9, "2": 0.1})
    served_by = [None] * 300
    for i in range(300):  # one request per simulated user; the routing key keeps each user on one version
        user.predict("digits", x_te[i:i + 1], routing_key=f"user-{i}")
        served_by[i] = user.last_model_version
    share = served_by.count("2") / len(served_by)
    print(f"canary: 10% split -> v2 served {share:.0%} of {len(served_by)} users")
    assert 0.05 < share < 0.15

    admin.set_traffic("digits", {"2": 1.0})
    preds = user.predict("digits", x_te)["output"].argmax(1)
    print(f"promoted v2: {100 if user.last_model_version == '2' else 0}% of requests, "
          f"accuracy via the server {float((preds == y_te).mean()):.2f}")

    errors, stop = [], threading.Event()

    def hammer():
        c = ModelClient(server.url, api_key="demo-predict-key")
        while not stop.is_set():
            try:
                c.predict("digits", x_te[:2])
            except Exception as e:  # noqa: BLE001
                errors.append(e)

    workers = [threading.Thread(target=hammer) for _ in range(4)]
    for w in workers:
        w.start()
    os.makedirs(os.path.join(repo, "digits", "3.part"))
    shutil.copy(os.path.join(repo, "digits", "2", "model.onnx"), os.path.join(repo, "digits", "3.part", "model.onnx"))
    os.rename(os.path.join(repo, "digits", "3.part"), os.path.join(repo, "digits", "3"))  # atomic publish
    while "3" not in server.models["digits"].versions:
        threading.Event().wait(0.05)
    stop.set()
    for w in workers:
        w.join()
    print(f"hot reload: version 3 loaded while 4 clients kept sending requests ({len(errors)} errors)")
    assert not errors
    print("versions now:", [v["version"] for v in admin.metadata("digits")["versions"]])

    if server.grpc is not None:
        from axyvora.serving import GrpcClient

        g = GrpcClient(server.grpc.address, api_key="demo-predict-key")
        rest = user.predict("digits", x_te[:5], version="3")["output"]
        out = g.infer("digits", {"input": x_te[:5].astype(np.float32)}, version="3")["output"]
        print(f"gRPC (KServe v2): predictions match REST: {np.allclose(out, rest, atol=1e-5)}")
        assert np.allclose(out, rest, atol=1e-5)
        g.close()
    else:
        print("grpcio not installed: skipping the gRPC call (pip install 'axyvora-ml[grpc]')")

    metrics = [ln for ln in admin._request("GET", "/metrics").splitlines()
               if ln.startswith("axyvora_version_requests_total")]
    print("metrics:", *metrics[:4], sep="\n  ")
    print("Serve the same repository from the CLI:")
    print(f"  AXYVORA_API_KEYS=... axyvora serve --repository {repo} --grpc-port 8081 --port 8080")

assert acc2 > acc1
