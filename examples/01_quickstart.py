"""Quickstart: tensors, autograd, modules and optimizers in 40 lines.

Fits a noisy linear function with a one-layer model.
Run: python examples/01_quickstart.py
"""

import axyvora as ax
import axyvora.nn as nn

ax.manual_seed(0)

# --- tensors & autograd -----------------------------------------------------
x = ax.tensor([1.0, 2.0, 3.0], requires_grad=True)
y = (x ** 2).sum()  # y = x1^2 + x2^2 + x3^2
y.backward()
print("dy/dx =", x.grad)  # -> [2, 4, 6]

# --- a tiny regression problem ----------------------------------------------
true_w, true_b = ax.tensor([[2.0, -3.4]]), 4.2
features = ax.randn(500, 2)
targets = features @ true_w.T + true_b + 0.01 * ax.randn(500, 1)

model = nn.Linear(2, 1)
loss_fn = nn.MSELoss()
optimizer = ax.optim.SGD(model.parameters(), lr=0.1)

for epoch in range(50):
    loss = loss_fn(model(features), targets)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    if epoch % 10 == 0:
        print(f"epoch {epoch:3d}  loss {loss.item():.5f}")

print("learned w:", model.weight.numpy().round(3), "b:", model.bias.numpy().round(3))
print("true    w:", true_w.numpy(), "b:", true_b)
assert abs(model.bias.item() - true_b) < 0.05
