"""Multi-step time-series forecasting with a GRU encoder.

Each series is a random mixture of sinusoids; the model reads 48 steps and
predicts the next 8.  Compared against the "repeat last value" baseline.
Run: python examples/08_time_series_forecasting.py
"""

import numpy as np

import axyvora as ax
import axyvora.nn as nn
from axyvora import metrics
from axyvora.data import DataLoader, TensorDataset, datasets
from axyvora.train import Trainer

ax.manual_seed(0)
HORIZON = 8
x, y = datasets.make_sine_waves(3000, length=48, horizon=HORIZON, noise=0.05, seed=0)
x_tr, y_tr, x_te, y_te = x[:2500], y[:2500], x[2500:], y[2500:]


class Forecaster(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.gru = nn.GRU(1, 64, num_layers=2, batch_first=True)
        self.head = nn.Linear(64, HORIZON)

    def forward(self, seq):
        out, _ = self.gru(seq)
        return self.head(out[:, -1])


model = Forecaster()
opt = ax.optim.Adam(model.parameters(), lr=3e-3)
trainer = Trainer(model, opt, nn.MSELoss(), metrics=["mae"], grad_clip_norm=1.0, verbose=0,
                  scheduler=ax.optim.lr_scheduler.StepLR(opt, 6, 0.5))
hist = trainer.fit(DataLoader(TensorDataset(x_tr, y_tr), batch_size=64, shuffle=True),
                   DataLoader(TensorDataset(x_te, y_te), batch_size=256), epochs=15)
for e in range(0, 15, 3):
    print(f"epoch {e + 1:2d}  train mse {hist['loss'][e]:.4f}  val mae {hist['val_mae'][e]:.4f}")

pred = trainer.predict(x_te)
baseline = np.repeat(x_te[:, -1, :], HORIZON, axis=1)
mae_model = metrics.mean_absolute_error(y_te, pred)
mae_naive = metrics.mean_absolute_error(y_te, baseline)
print(f"test MAE  model: {mae_model:.4f}   naive last-value baseline: {mae_naive:.4f}")
assert mae_model < 0.5 * mae_naive
