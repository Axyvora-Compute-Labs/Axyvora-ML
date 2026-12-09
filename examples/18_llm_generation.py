"""LLM text generation: a LLaMA-style model with KV-cache, sampling and streaming.

1. train a tiny LLaMA-architecture model (RoPE, RMSNorm, SwiGLU, grouped-query
   attention) on a short text, byte by byte;
2. stream a sampled continuation (temperature, top-k, top-p, repetition penalty);
3. measure decoding speed with the KV-cache vs. recomputing the whole prefix;
4. save it as a Hugging Face checkpoint and load it back.

Pass ``--hf DIR`` to generate with a real Hugging Face checkpoint instead
(gpt2 / llama / mistral / qwen2 with safetensors weights and a byte-level BPE
``tokenizer.json``, e.g. a local copy of ``openai-community/gpt2``).
Run: python examples/18_llm_generation.py [--hf DIR] [--prompt TEXT]

Expected output (measured on an Apple M-series laptop; ~17 s):
    step   0  loss 5.533 ... step 399  loss 0.05
    streamed:  fox jumps over the lazy dog. A journey of a thousand miles
    greedy:   'A journey of a thousand miles begins with a s'
    greedy continuation reproduces the training text: True
    KV-cache: 2.3x faster than recomputing the prefix (1069 tok/s vs 464 tok/s)
"""

import argparse
import os
import sys
import tempfile
import time

import numpy as np

import axyvora as ax
import axyvora.nn.functional as F
from axyvora import llm
from axyvora.llm.tokenizer import bytes_to_unicode

parser = argparse.ArgumentParser()
parser.add_argument("--hf", help="directory of a Hugging Face checkpoint to generate with")
parser.add_argument("--prompt", default="The quick brown")
parser.add_argument("--max-new-tokens", type=int, default=60)
# in a notebook cell the kernel has its own arguments (-f kernel.json): keep only ours
args = parser.parse_known_args()[0] if "ipykernel" in sys.modules else parser.parse_args()

if args.hf:
    model = llm.from_pretrained(args.hf)
    tok = llm.ByteLevelBPETokenizer.from_pretrained(args.hf)
    print(f"loaded {model.config.model_type}: {model.num_parameters() / 1e6:.1f}M parameters")
    for piece in llm.stream_text(model, tok, args.prompt, max_new_tokens=args.max_new_tokens, temperature=0.8,
                                 top_p=0.95, repetition_penalty=1.1, seed=0):
        print(piece, end="", flush=True)
    print()
    raise SystemExit(0)

# a byte-level tokenizer: 256 tokens, no merges (any text round-trips)
tok = llm.ByteLevelBPETokenizer({ch: b for b, ch in bytes_to_unicode().items()}, merges=[])
text = ("The quick brown fox jumps over the lazy dog. A journey of a thousand miles begins with a single step. "
        "To be, or not to be, that is the question. All that glitters is not gold. ") * 4
data = np.array(tok.encode(text), dtype=np.int64)

ax.manual_seed(0)
cfg = llm.LLMConfig(arch="llama", vocab_size=256, hidden_size=96, num_layers=3, num_heads=6, num_kv_heads=2,
                    intermediate_size=192, max_position_embeddings=256)
model = llm.CausalLM(cfg)
opt = ax.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
rng = np.random.default_rng(0)
seq_len, batch = 64, 16
recent: list = []


def train_steps(n, first):
    """``n`` optimizer steps on random windows; the loss is averaged over the last 20 steps."""
    for step in range(first, first + n):
        starts = rng.integers(0, len(data) - seq_len - 1, batch)
        xb = np.stack([data[s:s + seq_len + 1] for s in starts])
        loss = F.cross_entropy(model(xb[:, :-1]).reshape(-1, 256), ax.tensor(xb[:, 1:].reshape(-1)))
        opt.zero_grad()
        loss.backward()
        opt.step()
        recent.append(float(loss.item()))
        del recent[:-20]
        if step % 100 == 0:
            print(f"step {step:3d}  loss {recent[-1]:.3f}")
    return first + n


prompt = "A journey of a "


def greedy_text():
    model.eval()
    out = tok.decode(llm.generate(model, tok.encode(prompt), max_new_tokens=30, eos_token_id=None))
    model.train()
    return out


# Memorising 400 bytes takes about 400 steps; how sharply it converges depends on the BLAS, so keep going
# (up to 1200 steps) until the loss is low and the greedy continuation is right.
steps = train_steps(400, 0)
while steps < 1200 and not (np.mean(recent) < 0.1 and greedy_text().startswith("A journey of a thousand miles")):
    steps = train_steps(100, steps)
final_loss = float(np.mean(recent))
print(f"step {steps - 1:3d}  loss {final_loss:.3f}  (mean of the last {len(recent)} steps)")
model.eval()

print("streamed: ", end="")
pieces = []
for piece in llm.stream_text(model, tok, args.prompt, max_new_tokens=args.max_new_tokens, temperature=0.7,
                             top_k=20, top_p=0.9, repetition_penalty=1.05, seed=1, eos_token_id=None):
    pieces.append(piece)
    print(piece, end="", flush=True)
print()

greedy = tok.decode(llm.generate(model, tok.encode(prompt), max_new_tokens=30, eos_token_id=None))
print(f"greedy:   {greedy!r}")
reproduces = greedy.startswith("A journey of a thousand miles")
print(f"greedy continuation reproduces the training text: {reproduces}")


def no_cache_decode(ids, n):
    ids = list(ids)
    with ax.no_grad():
        for _ in range(n):
            ids.append(int(model(np.array([ids]), last_only=True).numpy()[0, -1].argmax()))
    return ids


prompt_ids = tok.encode("To be, or not to be")
n = 120
t0 = time.perf_counter()
fast = llm.generate(model, prompt_ids, max_new_tokens=n, eos_token_id=None)
t_cache = time.perf_counter() - t0
t0 = time.perf_counter()
slow = no_cache_decode(prompt_ids, n)
t_full = time.perf_counter() - t0
assert list(fast) == slow, "cached and uncached decoding must agree"
print(f"KV-cache: {t_full / t_cache:.1f}x faster than recomputing the prefix "
      f"({n / t_cache:.0f} tok/s vs {n / t_full:.0f} tok/s)")

out = os.path.join(tempfile.mkdtemp(), "tiny-llama")
llm.save_pretrained(model, out)
reloaded = llm.from_pretrained(out)
again = llm.generate(reloaded, prompt_ids, max_new_tokens=20, eos_token_id=None)
assert np.array_equal(again, fast[:len(prompt_ids) + 20])
print(f"saved Hugging Face checkpoint to {out} and reloaded it")

assert final_loss < 0.5 and reproduces and "".join(pieces)
