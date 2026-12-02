"""Character-level language model with a 2-layer LSTM, plus temperature sampling.

Run: python examples/05_char_lstm_textgen.py
"""

import time

import numpy as np

import axyvora as ax
import axyvora.nn as nn
import axyvora.nn.functional as F
from axyvora.data import CharTokenizer

TEXT = """\
The river does not hurry, yet it reaches the sea. Every morning the fishermen push their boats into the
grey water and every evening they pull them back onto the sand. The children watch the boats and count them,
one, two, three, four, and they count them again when the sun goes down. The old woman who sells bread
by the harbour knows every boat by its colour: the red boat, the blue boat, the green boat with the white
stripe. When a boat is late she stands at the end of the pier and waits, and when it comes home she laughs
and goes back to her bread. The river does not hurry, and the old woman does not hurry, and the boats
come home one by one, the red boat, the blue boat, the green boat with the white stripe.
""" * 3

ax.manual_seed(0)
rng = np.random.default_rng(0)
tok = CharTokenizer.from_text(TEXT)
data = np.array(tok.encode(TEXT))
V, SEQ, BATCH = tok.vocab_size, 48, 32


class CharLM(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.emb = nn.Embedding(V, 64)
        self.lstm = nn.LSTM(64, 192, num_layers=2, batch_first=True, dropout=0.1)
        self.out = nn.Linear(192, V)

    def forward(self, ids, state=None):
        h, state = self.lstm(self.emb(ids), state)
        return self.out(h), state


model = CharLM()
opt = ax.optim.Adam(model.parameters(), lr=4e-3)
print(f"corpus {len(data)} chars, vocab {V}, params {model.num_parameters():,}")

t0, first = time.time(), None
for step in range(350):
    starts = rng.integers(0, len(data) - SEQ - 1, BATCH)
    chunk = ax.tensor(np.stack([data[s:s + SEQ + 1] for s in starts]))
    logits, _ = model(chunk[:, :-1])
    loss = F.cross_entropy(logits.reshape(-1, V), chunk[:, 1:].reshape(-1))
    opt.zero_grad()
    loss.backward()
    ax.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    first = first or loss.item()
    if step % 50 == 0:
        print(f"step {step:4d}  loss {loss.item():.3f}  ({time.time() - t0:.0f}s)")


def generate(prompt: str, n: int = 200, temperature: float = 0.7) -> str:
    model.eval()
    ids = ax.tensor([tok.encode(prompt)])
    out = list(prompt)
    with ax.no_grad():
        logits, state = model(ids)
        for _ in range(n):
            probs = ax.softmax(logits[0, -1] / temperature, -1).numpy().astype(np.float64)
            nxt = int(rng.choice(V, p=probs / probs.sum()))
            out.append(tok.itos[nxt])
            logits, state = model(ax.tensor([[nxt]]), state)
    return "".join(out)


print("\n--- sample ---\n" + generate("The old woman ") + "\n--------------")
print(f"loss {first:.3f} -> {loss.item():.3f}")
assert loss.item() < 0.6 * first
