"""LoRA fine-tuning: adapt a pretrained language model with ~10% trainable parameters.

1. "pretrain" a small LLaMA-style model on text A (all parameters);
2. attach LoRA adapters to the attention and MLP projections and fine-tune on
   text B (base weights frozen);
3. save the adapter alone, reload it onto a fresh copy of the base model;
4. switch adapters off to recover the base model, then merge for export.
Run: python examples/19_lora_finetuning.py

Expected output (measured on an Apple M-series laptop; ~12 s):
    pretrain: loss 5.6 -> 0.04
    LoRA: 24,576 trainable of 168,384 parameters (14.6%)
    fine-tune on text B: loss 5.98 -> 0.57
    base model:       'Roses are pretty flowers that grow in'
    fine-tuned model: 'Roses are red, violets are blue, suga'
    adapter file: 102 kB (base checkpoint: 578 kB)
"""

import copy
import os
import tempfile

import numpy as np

import axyvora as ax
import axyvora.nn.functional as F
from axyvora import finetune, llm
from axyvora.llm.tokenizer import bytes_to_unicode

tok = llm.ByteLevelBPETokenizer({ch: b for b, ch in bytes_to_unicode().items()}, merges=[])
text_a = "Roses are pretty flowers that grow in gardens. Many people grow roses. " * 6
text_b = "Roses are red, violets are blue, sugar is sweet, and so are you. " * 6


def batches(text, rng, seq_len=48, batch=16):
    data = np.array(tok.encode(text), dtype=np.int64)
    starts = rng.integers(0, len(data) - seq_len - 1, batch)
    return np.stack([data[s:s + seq_len + 1] for s in starts])


def train(model, params, text, steps, lr, seed):
    rng = np.random.default_rng(seed)
    opt = ax.optim.AdamW(params, lr=lr)
    losses = []
    for _ in range(steps):
        xb = batches(text, rng)
        loss = F.cross_entropy(model(xb[:, :-1]).reshape(-1, 256), ax.tensor(xb[:, 1:].reshape(-1)))
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))
    return losses


def complete(model, prompt, n=28):
    return tok.decode(llm.generate(model.eval(), tok.encode(prompt), max_new_tokens=n, eos_token_id=None))


ax.manual_seed(0)
cfg = llm.LLMConfig(arch="llama", vocab_size=256, hidden_size=64, num_layers=3, num_heads=4, num_kv_heads=2,
                    intermediate_size=128, max_position_embeddings=128)
model = llm.CausalLM(cfg)
losses = train(model, model.parameters(), text_a, 250, 3e-3, seed=0)
print(f"pretrain: loss {losses[0]:.1f} -> {losses[-1]:.2f}")
base = copy.deepcopy(model)
base_completion = complete(base, "Roses are")

finetune.apply_lora(model, targets=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                    r=8, alpha=16)
n_train, n_total = finetune.count_parameters(model, True), finetune.count_parameters(model)
print(f"LoRA: {n_train:,} trainable of {n_total:,} parameters ({100 * n_train / n_total:.1f}%)")
model.train()
ft = train(model, finetune.trainable_parameters(model), text_b, 250, 5e-3, seed=1)
print(f"fine-tune on text B: loss {ft[0]:.2f} -> {ft[-1]:.2f}")
tuned_completion = complete(model, "Roses are")
print(f"base model:       {base_completion!r}")
print(f"fine-tuned model: {tuned_completion!r}")

workdir = tempfile.mkdtemp()
finetune.save_adapter(model, os.path.join(workdir, "roses-adapter"))
llm.save_pretrained(base, os.path.join(workdir, "base"))
adapter_kb = os.path.getsize(os.path.join(workdir, "roses-adapter", "adapter_model.safetensors")) / 1e3
base_kb = os.path.getsize(os.path.join(workdir, "base", "model.safetensors")) / 1e3
print(f"adapter file: {adapter_kb:.0f} kB (base checkpoint: {base_kb:.0f} kB)")

reloaded = finetune.load_adapter(llm.from_pretrained(os.path.join(workdir, "base")),
                                 os.path.join(workdir, "roses-adapter"))
assert complete(reloaded, "Roses are") == tuned_completion
with finetune.disable_adapters(reloaded):
    assert complete(reloaded, "Roses are") == base_completion
merged = finetune.merge_and_unload(reloaded)
assert complete(merged, "Roses are") == tuned_completion
print("adapter reloaded onto the base model; disabling it restores the base model; merged model matches")

assert tuned_completion.startswith("Roses are red, violets are blue")
assert not base_completion.startswith("Roses are red")
assert ft[-1] < 0.3 * ft[0]
