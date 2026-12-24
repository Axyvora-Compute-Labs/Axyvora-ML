# LLM inference and fine-tuning

`axyvora.llm` runs decoder-only language models — GPT-2 and LLaMA-family architectures (LLaMA, Mistral,
Qwen2) — with a KV-cache, streaming generation and Hugging Face checkpoint loading. `axyvora.finetune`
adds LoRA adapters, and `axyvora.amp` mixed-precision training. Everything runs on NumPy; no PyTorch or
`transformers` installation is needed.

## Loading a Hugging Face checkpoint

```python
from axyvora import llm

model = llm.from_pretrained("path/to/checkpoint")              # config.json + *.safetensors
tok = llm.ByteLevelBPETokenizer.from_pretrained("path/to/checkpoint")

ids = llm.generate(model, tok.encode("Once upon a time"), max_new_tokens=50,
                   temperature=0.8, top_p=0.95, repetition_penalty=1.1, seed=0)
print(tok.decode(ids))

for piece in llm.stream_text(model, tok, "Hello", max_new_tokens=40, temperature=0.7):
    print(piece, end="", flush=True)                           # text appears token by token
```

* **Architectures:** `model_type` `gpt2`, `llama`, `mistral`, `qwen2` — learned or rotary positions
  (including `linear` and `llama3` RoPE scaling), LayerNorm or RMSNorm, GELU or SwiGLU MLPs, grouped-query
  attention, tied or separate output embeddings, Qwen2's q/k/v biases.
* **Weights:** `model.safetensors` or sharded `model.safetensors.index.json`; float32, float16 and bfloat16
  tensors (converted to `dtype`, float32 by default). Pickle-based `.bin` files are never loaded — convert
  them to safetensors first.
* **Tokenizers:** byte-level BPE (`tokenizer.json`, or `vocab.json` + `merges.txt`), tested against
  `transformers` for GPT-2-style tokenizers. Files with a custom split regex (Qwen2, LLaMA-3) are loaded
  using that regex (needs the `regex` package) but have not been verified against real tokenizer files, and
  Unicode normalizers are not applied. SentencePiece tokenizers (LLaMA-1/2, Mistral) are not implemented;
  tokenize with another library and pass ids.
* `llm.save_pretrained(model, path)` writes a checkpoint that `transformers` loads.

Parity: the test suite builds random tiny models with `transformers`, saves them, loads them into Axyvora and
checks that logits match (≤ 1e-5) and greedy generation is token-for-token identical, for every architecture
and RoPE variant above.

## Generation

`llm.generate(model, input_ids, **options)` returns prompt + generated tokens; `llm.stream_generate` yields
each new token (`(batch,)` array) as soon as it is chosen; `llm.stream_text` yields decoded text increments
(multi-byte characters split across tokens are held back until complete).

| Option | Meaning |
|---|---|
| `max_new_tokens` | number of tokens to generate (default 32) |
| `do_sample` | sample instead of greedy decoding (turned on automatically by `temperature`/`top_k`/`top_p`) |
| `temperature`, `top_k`, `top_p` | sampling distribution — same semantics as `transformers`' warpers |
| `repetition_penalty` | divides positive / multiplies negative logits of tokens already present |
| `eos_token_id` | stop token(s); defaults to the model config's; `None` disables stopping |
| `seed` | NumPy RNG seed for reproducible sampling |
| `cache_dtype` | e.g. `np.float16` to halve KV-cache memory |

Batches of prompts with different lengths are **left-padded** and passed with `attention_mask`; position ids
are derived from the mask, so each row generates exactly what it would generate alone (tested against
single-prompt generation and against `transformers`).

### KV-cache

```mermaid
sequenceDiagram
    participant G as generate()
    participant M as CausalLM
    participant C as KVCache
    G->>M: prefill: the whole prompt
    M->>C: write keys and values for every prompt position
    M-->>G: logits of the last position
    loop each new token
        G->>G: sample (temperature, top-k, top-p, repetition penalty)
        G->>M: decode: only the new token
        M->>C: append one position (in place)
        C-->>M: all cached keys and values for attention
        M-->>G: logits
    end
```

`model.new_cache(batch, capacity)` allocates one key and one value buffer per layer
(`(batch, kv_heads, capacity, head_dim)`). Each step writes the new position in place — no concatenation, no
per-token reallocation; the buffer doubles if the capacity is exceeded. With grouped-query attention the cache
holds only the key/value heads (e.g. 4× smaller for 32 query / 8 key-value heads).

For many requests at once, `llm.LLMEngine` adds a paged cache, prefix caching, continuous batching and a LoRA
adapter per request; `llm.speculative_generate` decodes with a draft model. Both are in
[Advanced capabilities](advanced.md#2-llm-serving-axyvorallm).

### Fused attention

`F.scaled_dot_product_attention` (and `nn.MultiheadAttention` when attention weights are not requested) runs as
one primitive: queries are processed in blocks so at most ~4M score elements exist at a time, grouped-query
attention is computed by broadcasting (no repeated keys/values), and the backward pass reuses the forward's
probabilities. It is exported to ONNX as `MatMul`/`Softmax`/`MatMul` with a run-time causal mask.

## LoRA fine-tuning

```python
from axyvora import finetune

finetune.apply_lora(model, targets=["q_proj", "k_proj", "v_proj", "o_proj"], r=8, alpha=16, dropout=0.05)
opt = ax.optim.AdamW(finetune.trainable_parameters(model), lr=2e-4)   # adapters only
...                                                                   # ordinary training loop

finetune.save_adapter(model, "adapters/support-bot")                  # adapter_config.json + safetensors
model = finetune.load_adapter(llm.from_pretrained(base_path), "adapters/support-bot")
finetune.merge_and_unload(model)                                      # plain Linear layers for export/serving
```

* `targets` match module names exactly or as a suffix; `"re:<regex>"` for a full regular expression.
  Works on any model built from `nn.Linear`, not only `axyvora.llm` models.
* `B` is initialised to zero, so a freshly wrapped model computes exactly what the base model computes.
* Several named adapters can live in one model: `add_adapter(model, "b", ...)`, `set_adapter(model, "b")`,
  `delete_adapter`, and `with disable_adapters(model): ...` to run the base model.
* `merge_lora` / `unmerge_lora` fold the active adapter into the base weights and back.

`finetune.freeze(model, patterns)` / `unfreeze` select parameters by regex; `finetune.load_pretrained(model,
"weights.safetensors", rename=...)` loads any checkpoint with name remapping and shape checks.

## Mixed precision

```python
from axyvora import amp

mp = amp.MixedPrecisionOptimizer(model, ax.optim.AdamW, lr=1e-3)   # float16 model, float32 master weights
for x, y in loader:
    loss = loss_fn(model(mp.cast(x)).astype("float32"), y)
    mp.zero_grad()
    mp.backward(loss)          # scaled loss
    mp.step()                  # unscale, skip on overflow, update fp32 masters, copy back to fp16
```

`amp.GradScaler` implements dynamic loss scaling with the semantics of `torch.cuda.amp.GradScaler` (halve the
scale and skip the step on inf/NaN, double it after `growth_interval` clean steps). A test shows a gradient of
1e-8 — below float16's smallest subnormal — survives with loss scaling and vanishes without it.

On the NumPy (CPU) backend float16 matrix products run on the float32 BLAS and elementwise float16 math is
emulated by NumPy: it halves the memory of weights and caches but runs *slower* than float32. bfloat16 compute is not available on the NumPy backend.

## Limitations

* The KV-cache is an inference structure: it stores plain arrays, so gradients do not flow through cached
  keys/values. Train without a cache (full sequences).
* GPT-2 models are limited to `n_positions`; rotary models extend beyond `max_position_embeddings`, with the
  usual quality loss unless RoPE scaling is configured.
* No beam search.
* Sliding-window attention (Mistral's `sliding_window`) is not applied: generation is exact up to the window
  length and differs beyond it.
* SentencePiece tokenizers are not supported (see above).

## Benchmarks

See [BENCHMARKS.md](https://github.com/Axyvora-Compute-Labs/Axyvora-ML/blob/main/BENCHMARKS.md#llm-inference-and-fine-tuning):
on an Apple M-series CPU, a 4-layer 256-wide LLaMA-style model decodes at 1.47 ms/token with the KV-cache
(2.6× faster than recomputing the prefix), on par with `transformers` + PyTorch on the same weights
(1.42 ms/token).
