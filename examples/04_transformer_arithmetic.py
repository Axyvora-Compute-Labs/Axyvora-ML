"""A small GPT-style decoder-only transformer that learns 2-digit addition.

Sequences look like ``"07+35=24"`` where the answer (42) is written in reverse
digit order (least-significant first) — a standard trick that makes the carry
learnable left-to-right.  Loss is applied to the answer tokens only; held-out
problems are solved with greedy autoregressive decoding.
Run: python examples/04_transformer_arithmetic.py
"""

import time

import numpy as np

import axyvora as ax
import axyvora.nn as nn
import axyvora.nn.functional as F

ax.manual_seed(0)
rng = np.random.default_rng(0)
VOCAB = list("0123456789+=")
STOI = {c: i for i, c in enumerate(VOCAB)}
PROMPT, ANSWER = 6, 3  # "ab+cd=" then 3 answer digits
SEQ = PROMPT + ANSWER


def encode(a: int, b: int) -> list[int]:
    s = f"{a:02d}+{b:02d}=" + f"{a + b:03d}"[::-1]
    return [STOI[c] for c in s]


pairs = [(a, b) for a in range(100) for b in range(100)]
rng.shuffle(pairs)
test_pairs, train_pairs = pairs[:500], pairs[500:]
train = np.array([encode(a, b) for a, b in train_pairs])


class TinyGPT(nn.Module):
    def __init__(self, vocab: int, d: int = 64, heads: int = 4, layers: int = 2) -> None:
        super().__init__()
        self.tok = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(SEQ, d)
        block = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, activation="gelu", batch_first=True,
                                           norm_first=True)
        self.blocks = nn.TransformerEncoder(block, layers)
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab)

    def forward(self, ids):
        t = ids.shape[1]
        h = self.tok(ids) + self.pos(ax.arange(t))
        return self.head(self.norm(self.blocks(h, is_causal=True)))


model = TinyGPT(len(VOCAB))
steps, batch = 1000, 128
opt = ax.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
sched = ax.optim.lr_scheduler.WarmupCosineLR(opt, warmup_steps=100, total_steps=steps)
print(f"{model.num_parameters():,} parameters, {len(train)} training problems")

t0 = time.time()
for step in range(steps):
    idx = rng.integers(0, len(train), batch)
    seq = ax.tensor(train[idx])
    logits = model(seq[:, :-1])                       # predict token t+1 from tokens <= t
    target = seq[:, 1:]
    ans = logits[:, PROMPT - 1:]                       # positions that predict answer digits
    loss = F.cross_entropy(ans.reshape(-1, len(VOCAB)), target[:, PROMPT - 1:].reshape(-1))
    opt.zero_grad()
    loss.backward()
    ax.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    sched.step()
    if step % 250 == 0 or step == steps - 1:
        print(f"step {step:5d}  loss {loss.item():.4f}  ({time.time() - t0:.0f}s)")


def solve(problems: list[tuple[int, int]]) -> np.ndarray:
    model.eval()
    ids = ax.tensor(np.array([encode(a, b)[:PROMPT] for a, b in problems]))
    with ax.no_grad():
        for _ in range(ANSWER):
            nxt = model(ids)[:, -1].argmax(-1)
            ids = ax.concatenate([ids, nxt.unsqueeze(1)], axis=1)
    digits = ids.numpy()[:, PROMPT:]
    return np.array([int("".join(VOCAB[d] for d in row[::-1])) for row in digits])


pred = solve(test_pairs)
truth = np.array([a + b for a, b in test_pairs])
acc = (pred == truth).mean()
for (a, b), p in list(zip(test_pairs, pred))[:5]:
    print(f"  {a:2d} + {b:2d} = {p:3d}   {'ok' if p == a + b else 'WRONG'}")
print(f"held-out exact-match accuracy: {acc:.3f}")
assert acc > 0.9
