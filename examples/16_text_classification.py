"""Text classification: BPE tokenizer + Transformer encoder vs. bag-of-words.

Synthetic review sentences where negation flips sentiment ("not good" is
negative, "not bad" is positive).  A bag-of-words model cannot represent
word order, so it cannot solve negation; a small Transformer can.
Run: python examples/16_text_classification.py
"""

import numpy as np

import axyvora as ax
import axyvora.nn as nn
import axyvora.nn.functional as F
from axyvora.data import BPETokenizer, pad_sequences

rng = np.random.default_rng(0)
ax.manual_seed(0)
SUBJECTS = ["the movie", "this film", "the plot", "the acting", "the soundtrack", "the ending", "the cast",
            "the story", "this show", "the direction"]
POS = ["good", "great", "brilliant", "wonderful", "excellent", "delightful", "superb", "charming"]
NEG = ["bad", "terrible", "boring", "awful", "dreadful", "dull", "weak", "clumsy"]
INTENS = ["", "really ", "truly ", "quite ", "very "]


def sentence() -> tuple[str, int]:
    positive = rng.random() < 0.5
    negated = rng.random() < 0.5
    adj = rng.choice(POS if positive else NEG)
    text = f"{rng.choice(SUBJECTS)} was {'not ' if negated else ''}{rng.choice(INTENS)}{adj}"
    if rng.random() < 0.5:
        text += rng.choice([" overall", ", honestly", " in my opinion", " to be fair"])
    return text, int(positive != negated)


train = [sentence() for _ in range(4000)]
test = [sentence() for _ in range(1000)]
tok = BPETokenizer.train(" ".join(t for t, _ in train), vocab_size=320, special_tokens=["<pad>", "<cls>"])
PAD, CLS = tok.token_to_id("<pad>"), tok.token_to_id("<cls>")


def encode(batch: list[tuple[str, int]]) -> tuple[np.ndarray, np.ndarray]:
    ids = pad_sequences([[CLS] + tok.encode(t) for t, _ in batch], max_len=24, value=PAD)
    return ids, np.array([lbl for _, lbl in batch])


x_tr, y_tr = encode(train)
x_te, y_te = encode(test)
print(f"BPE vocab {tok.vocab_size}; example: {train[0][0]!r} -> {tok.encode(train[0][0])}")


class BagOfWords(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.emb = nn.Embedding(tok.vocab_size, 32, padding_idx=PAD)
        self.out = nn.Linear(32, 2)

    def forward(self, ids):
        mask = (ids != PAD).astype(ax.float32).unsqueeze(-1)
        return self.out((self.emb(ids) * mask).sum(1) / mask.sum(1))


class TransformerClassifier(nn.Module):
    def __init__(self, d: int = 48) -> None:
        super().__init__()
        self.emb = nn.Embedding(tok.vocab_size, d, padding_idx=PAD)
        self.pos = nn.PositionalEncoding(d, max_len=32)
        self.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 96, dropout=0.1, batch_first=True,
                                                                    norm_first=True), 2)
        self.out = nn.Linear(d, 2)

    def forward(self, ids):
        h = self.enc(self.pos(self.emb(ids)), src_key_padding_mask=ids == PAD)
        return self.out(h[:, 0])  # the <cls> position


def fit(model: nn.Module, epochs: int) -> float:
    opt = ax.optim.AdamW(model.parameters(), lr=2e-3)
    for _ in range(epochs):
        model.train()
        perm = rng.permutation(len(x_tr))
        for s in range(0, len(perm), 64):
            idx = perm[s:s + 64]
            loss = F.cross_entropy(model(ax.tensor(x_tr[idx])), ax.tensor(y_tr[idx]))
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()
    with ax.no_grad():
        return float((model(ax.tensor(x_te)).argmax(-1).numpy() == y_te).mean())


bow_acc = fit(BagOfWords(), epochs=6)
tf_model = TransformerClassifier()
tf_acc = fit(tf_model, epochs=6)
print(f"test accuracy  bag-of-words {bow_acc:.3f}   transformer {tf_acc:.3f}")
for text in ["the movie was not good", "the plot was not bad at all", "the cast was truly brilliant"]:
    ids, _ = encode([(text, 0)])
    with ax.no_grad():
        p = ax.softmax(tf_model(ax.tensor(ids)), -1).numpy()[0, 1]
    print(f"  {text!r}: P(positive) = {p:.2f}")
assert tf_acc > 0.95 and tf_acc > bow_acc + 0.2
