"""Non-linear classification with the high-level Trainer.

Three interleaved spirals, an MLP, AdamW + cosine schedule, early stopping,
checkpointing and a classification report.
Run: python examples/02_classification_trainer.py
"""

import os
import tempfile

import axyvora as ax
import axyvora.nn as nn
from axyvora import metrics
from axyvora.data import DataLoader, TensorDataset, datasets
from axyvora.train import EarlyStopping, ModelCheckpoint, Trainer

ax.manual_seed(42)
x, y = datasets.make_spirals(1500, n_classes=3, noise=0.15, seed=0)
n_train = 1200
train = DataLoader(TensorDataset(x[:n_train], y[:n_train]), batch_size=64, shuffle=True)
val = DataLoader(TensorDataset(x[n_train:], y[n_train:]), batch_size=256)

model = nn.Sequential(
    nn.Linear(2, 128), nn.GELU(),
    nn.Linear(128, 128), nn.GELU(),
    nn.Linear(128, 3),
)
epochs = 60
optimizer = ax.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
scheduler = ax.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
ckpt_path = os.path.join(tempfile.gettempdir(), "spirals_best.axw")

trainer = Trainer(
    model, optimizer, loss_fn=nn.CrossEntropyLoss(label_smoothing=0.05), metrics=["accuracy"],
    scheduler=scheduler,
    callbacks=[EarlyStopping(monitor="val_accuracy", patience=15),
               ModelCheckpoint(ckpt_path, monitor="val_accuracy")],
    verbose=0,
)
history = trainer.fit(train, val, epochs=epochs)
for e in range(0, len(history["loss"]), 10):
    print(f"epoch {e + 1:3d}  loss {history['loss'][e]:.3f}  val_acc {history['val_accuracy'][e]:.3f}")

model.load_state_dict(ax.load(ckpt_path))
pred = trainer.predict(x[n_train:]).argmax(1)
print(metrics.classification_report(y[n_train:], pred, target_names=["arm-0", "arm-1", "arm-2"]))
acc = metrics.accuracy(y[n_train:], pred)
print(f"validation accuracy: {acc:.3f}")
assert acc > 0.9
