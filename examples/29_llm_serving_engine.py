"""LLM serving: continuous batching, paged KV cache with prefix caching, multi-LoRA, speculative decoding.

1. 24 requests with very different output lengths: static batches vs the continuous-batching engine;
2. a shared 256-token system prompt: time to first token with and without prefix caching;
3. two LoRA adapters and the base model answering in one batch (checked against single-adapter runs);
4. speculative decoding with a 1-layer draft: output identical to the target model (greedy).
Run: python examples/29_llm_serving_engine.py

Expected output (Apple M2, ~2 s; timings depend on the machine):
    static batches of 8: 0.4 s, LLMEngine: 0.2 s (2.0x)
    time to first token: 42 ms without prefix caching, 7 ms with (256 cached tokens)
    multi-LoRA batch matches per-adapter generation: True
    speculative decoding: output identical, 1.0 tokens per target call (untrained draft)

The untrained draft is rejected almost always; with a trained draft and target see
benchmarks/llm_serving.py (on NumPy/CPU verification is not cheaper than decoding, so no speed-up).
"""

import time

import numpy as np

import axyvora as ax
from axyvora.finetune import add_adapter, apply_lora, disable_adapters, set_adapter
from axyvora.llm import CausalLM, LLMConfig, LLMEngine, SamplingParams, generate, speculative_generate


def model(layers=4, hidden=192, seed=0):
    ax.manual_seed(seed)
    return CausalLM(LLMConfig(arch="llama", vocab_size=512, hidden_size=hidden, intermediate_size=2 * hidden,
                              num_layers=layers, num_heads=6, num_kv_heads=2, max_position_embeddings=1024))


m = model()
rng = np.random.default_rng(0)

# 1. continuous batching ------------------------------------------------------- #
prompts = [list(rng.integers(0, 512, int(rng.integers(8, 64)))) for _ in range(24)]
lens = [int(n) for n in rng.integers(4, 64, 24)]
t = time.perf_counter()
for i in range(0, 24, 8):
    ps, ls = prompts[i:i + 8], lens[i:i + 8]
    w = max(map(len, ps))
    ids, mask = np.zeros((len(ps), w), np.int64), np.zeros((len(ps), w), np.int64)
    for r, p in enumerate(ps):
        ids[r, w - len(p):], mask[r, w - len(p):] = p, 1
    generate(m, ids, attention_mask=mask, max_new_tokens=max(ls), eos_token_id=None)
static = time.perf_counter() - t
engine = LLMEngine(m, max_num_seqs=24)
t = time.perf_counter()
outs = engine.generate(prompts, [SamplingParams(max_new_tokens=n, eos_token_id=None) for n in lens])
cont = time.perf_counter() - t
assert [len(o.output_ids) for o in outs] == lens
assert outs[3].output_ids == list(generate(m, np.asarray(prompts[3]), max_new_tokens=lens[3],
                                           eos_token_id=None)[len(prompts[3]):])
print(f"static batches of 8: {static:.1f} s, LLMEngine: {cont:.1f} s ({static / cont:.1f}x)")

# 2. prefix caching ------------------------------------------------------------ #
system = list(rng.integers(0, 512, 256))
questions = [system + list(rng.integers(0, 512, 12)) for _ in range(6)]
ttft = {}
for cache in (False, True):
    eng = LLMEngine(m, enable_prefix_caching=cache, max_num_seqs=1)
    eng.generate(questions[:1], SamplingParams(max_new_tokens=1, eos_token_id=None))
    res = eng.generate(questions[1:], SamplingParams(max_new_tokens=1, eos_token_id=None))
    ttft[cache] = (np.mean([r.time_to_first_token for r in res]) * 1000, res[0].num_cached_tokens)
print(f"time to first token: {ttft[False][0]:.0f} ms without prefix caching, {ttft[True][0]:.0f} ms with "
      f"({ttft[True][1]} cached tokens)")
assert ttft[True][0] < ttft[False][0] and ttft[True][1] == 256

# 3. multi-LoRA ----------------------------------------------------------------- #
lm = model(layers=2, hidden=96, seed=1)
targets = ("q_proj", "v_proj", "up_proj")
apply_lora(lm, targets=targets, r=4, adapter_name="support")
add_adapter(lm, "legal", targets=targets, r=4)
for n, p in lm.named_parameters():
    if "lora_B" in n:
        p.data[...] = np.random.default_rng(len(n) + ("legal" in n)).standard_normal(p.shape) * 0.2
asks = [list(rng.integers(0, 512, 10)) for _ in range(3)]
adapters = ["support", "legal", None]
outs = LLMEngine(lm).generate(asks, SamplingParams(max_new_tokens=8, eos_token_id=None), adapters=adapters)
refs = []
for a, ad in zip(asks, adapters):
    if ad is None:
        with disable_adapters(lm):
            refs.append(list(generate(lm, np.asarray(a), max_new_tokens=8, eos_token_id=None)[10:]))
    else:
        set_adapter(lm, ad)
        refs.append(list(generate(lm, np.asarray(a), max_new_tokens=8, eos_token_id=None)[10:]))
ok = [o.output_ids for o in outs] == refs
print("multi-LoRA batch matches per-adapter generation:", ok)
assert ok

# 4. speculative decoding --------------------------------------------------------- #
draft = model(layers=1, hidden=48, seed=2)  # same vocabulary, much smaller model
prompt = np.asarray(prompts[0])
ref = generate(m, prompt, max_new_tokens=40, eos_token_id=None)
out, stats = speculative_generate(m, draft, prompt, max_new_tokens=40, num_speculative_tokens=3, eos_token_id=None)
assert np.array_equal(out, ref)
print(f"speculative decoding: output identical, {stats['tokens_per_target_call']:.1f} tokens per target call "
      "(untrained draft)")
