"""Model compression: knowledge distillation, structured pruning and architecture search on digit images.

1. a 256-512-512-10 teacher; a 32-unit student trained on 600 labels, then with distillation
   (soft targets from the teacher, also on 1,400 unlabelled images);
2. structured channel pruning of a CNN: half the channels removed, fine-tuned for 2 epochs;
3. one-shot NAS: a weight-sharing supernet trained once, sub-networks under 12k parameters searched.
Run: python examples/30_model_compression.py

Expected output (Apple M2, ~11 s):
    teacher 0.91 | student 0.79 | student + distillation (incl. unlabelled) 0.86
    CNN 0.99 acc, 151k params, 19 ms -> pruned 0.99 acc, 38k params, 10 ms
    best sub-network <= 12000 params: {'depth': 1, 'widths': [32]} (8554 params, 0.73 acc with inherited weights,
        no training)
"""

import numpy as np

import axyvora as ax
import axyvora.nn as nn
from axyvora import distill, nas, prune
from axyvora.data import datasets

x, y = datasets.make_digits(3000, seed=0)
flat, y = x.reshape(len(x), -1).astype(np.float32), y.astype(np.int64)


def acc(m, xs, ys):
    m.eval()
    with ax.no_grad():
        return float((m(ax.tensor(xs)).numpy().argmax(1) == ys).mean())


# 1. distillation ---------------------------------------------------------------- #
ax.manual_seed(0)
teacher = nn.Sequential(nn.Linear(256, 512), nn.ReLU(), nn.Linear(512, 512), nn.ReLU(), nn.Linear(512, 10))
ax.Trainer(teacher, ax.optim.AdamW(teacher.parameters(), lr=1e-3), nn.CrossEntropyLoss(),
           verbose=0).fit((flat[:2000], y[:2000]), epochs=15)


def student():
    ax.manual_seed(1)
    return nn.Sequential(nn.Linear(256, 32), nn.ReLU(), nn.Linear(32, 10))


s0 = student()
ax.Trainer(s0, ax.optim.AdamW(s0.parameters(), lr=2e-3), nn.CrossEntropyLoss(), verbose=0).fit((flat[:600], y[:600]),
                                                                                              epochs=40)
s1 = student()
kd = distill.Distiller(s1, teacher, temperature=4.0, alpha=0.0)
distill.DistillationTrainer(kd, ax.optim.AdamW(s1.parameters(), lr=2e-3), verbose=0).fit(
    (flat[:2000], np.zeros(2000, np.int64)), epochs=40)
a_t, a_s, a_kd = acc(teacher, flat[2000:], y[2000:]), acc(s0, flat[2000:], y[2000:]), acc(s1, flat[2000:], y[2000:])
print(f"teacher {a_t:.2f} | student {a_s:.2f} | student + distillation (incl. unlabelled) {a_kd:.2f}")
assert a_kd > a_s

# 2. structured pruning ------------------------------------------------------------ #
img = x.reshape(-1, 1, 16, 16).astype(np.float32)
ax.manual_seed(0)
cnn = nn.Sequential(nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
                    nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
                    nn.Flatten(), nn.Linear(64 * 16, 128), nn.ReLU(), nn.Linear(128, 10))
ax.Trainer(cnn, ax.optim.AdamW(cnn.parameters(), lr=2e-3), nn.CrossEntropyLoss(), verbose=0).fit((img[:2400], y[:2400]),
                                                                                                epochs=6)
small = prune.prune_channels(cnn.eval(), 0.5, example_input=img[:1])
ax.Trainer(small.train(), ax.optim.AdamW(small.parameters(), lr=1e-3), nn.CrossEntropyLoss(),
           verbose=0).fit((img[:2400], y[:2400]), epochs=2)
stats = [(acc(m, img[2400:], y[2400:]), nas.count_parameters(m), nas.measure_latency(m, img[:256], repeat=5))
         for m in (cnn, small)]
print(f"CNN {stats[0][0]:.2f} acc, {stats[0][1] // 1000}k params, {stats[0][2]:.0f} ms -> "
      f"pruned {stats[1][0]:.2f} acc, "
      f"{stats[1][1] // 1000}k params, {stats[1][2]:.0f} ms")
assert stats[1][1] < stats[0][1] / 3 and stats[1][2] < stats[0][2] and stats[1][0] > stats[0][0] - 0.03

# 3. one-shot NAS -------------------------------------------------------------------- #
ax.manual_seed(0)
sup = nas.ElasticMLP(256, 10, max_width=128, max_depth=3)
nas.train_supernet(sup, (flat[:2000], y[:2000]), epochs=8)
res = nas.search_subnets(sup, lambda f: float((f(flat[2000:2500]).numpy().argmax(1) == y[2000:2500]).mean()),
                         num_samples=60, max_params=12_000)
sub = sup.extract(res.config)
print(f"best sub-network <= 12000 params: {res.config} ({res.params} params, {acc(sub, flat[2500:], y[2500:]):.2f} acc "
      "with inherited weights, no training)")
assert res.params <= 12_000
