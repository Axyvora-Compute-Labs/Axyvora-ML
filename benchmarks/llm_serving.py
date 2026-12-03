"""LLM serving benchmarks: continuous batching, prefix caching, speculative decoding (NumPy backend).

    python benchmarks/llm_serving.py

Reports measured wall-clock numbers on this machine; nothing is estimated.
"""

from __future__ import annotations

import platform
import time

import numpy as np

import axyvora as ax
from axyvora.llm import CausalLM, LLMConfig, LLMEngine, SamplingParams, generate, speculative_generate


def model(layers=4, hidden=256, vocab=512, seed=0):
    ax.manual_seed(seed)
    return CausalLM(LLMConfig(arch="llama", vocab_size=vocab, hidden_size=hidden, intermediate_size=hidden * 8 // 3,
                              num_layers=layers, num_heads=8, num_kv_heads=4, max_position_embeddings=2048))


def bench_continuous_batching():
    m = model()
    rng = np.random.default_rng(0)
    n = 32
    prompts = [list(rng.integers(0, 512, int(rng.integers(16, 128)))) for _ in range(n)]
    lens = [int(x) for x in rng.integers(8, 96, n)]  # very different output lengths
    total = sum(lens)

    t = time.perf_counter()
    for p, L in zip(prompts, lens):
        generate(m, np.asarray(p), max_new_tokens=L, eos_token_id=None)
    seq = time.perf_counter() - t

    # static batching: batches of 8, left-padded, every sequence runs until the longest finishes
    t = time.perf_counter()
    for i in range(0, n, 8):
        ps, ls = prompts[i:i + 8], lens[i:i + 8]
        width = max(map(len, ps))
        ids = np.zeros((len(ps), width), np.int64)
        mask = np.zeros_like(ids)
        for r, p in enumerate(ps):
            ids[r, width - len(p):], mask[r, width - len(p):] = p, 1
        generate(m, ids, attention_mask=mask, max_new_tokens=max(ls), eos_token_id=None)
    static = time.perf_counter() - t

    eng = LLMEngine(m, max_num_seqs=8)
    t = time.perf_counter()
    eng.generate(prompts, [SamplingParams(max_new_tokens=L, eos_token_id=None) for L in lens])
    cont8 = time.perf_counter() - t
    eng = LLMEngine(m, max_num_seqs=32)
    t = time.perf_counter()
    eng.generate(prompts, [SamplingParams(max_new_tokens=L, eos_token_id=None) for L in lens])
    cont32 = time.perf_counter() - t
    print(f"continuous batching, {n} requests, {total} output tokens (lengths 8-95):")
    for name, s in (("sequential generate()", seq), ("static batches of 8", static), ("LLMEngine, 8 seqs", cont8),
                    ("LLMEngine, 32 seqs", cont32)):
        print(f"  {name:<24} {s:6.2f} s   {total / s:7.1f} tok/s")


def bench_prefix_cache():
    m = model()
    rng = np.random.default_rng(1)
    system = list(rng.integers(0, 512, 512))
    prompts = [system + list(rng.integers(0, 512, 16)) for _ in range(8)]
    for cache in (False, True):
        eng = LLMEngine(m, enable_prefix_caching=cache, max_num_seqs=1)
        eng.generate(prompts[:1], SamplingParams(max_new_tokens=1, eos_token_id=None))  # warm the cache
        outs = eng.generate(prompts[1:], SamplingParams(max_new_tokens=1, eos_token_id=None))
        ttft = np.mean([o.time_to_first_token for o in outs]) * 1000
        print(f"  prefix caching {'on ' if cache else 'off'}: time to first token {ttft:6.1f} ms "
              f"(cached tokens/request: {outs[0].num_cached_tokens})")


def _train(m, steps, data_fn, lr=3e-3):
    opt = ax.optim.AdamW(m.parameters(), lr=lr)
    for _ in range(steps):
        ids = data_fn()
        logits = m(ids[:, :-1])
        loss = ax.nn.functional.cross_entropy(logits.reshape((-1, m.config.vocab_size)),
                                              ax.tensor(ids[:, 1:].reshape(-1)))
        opt.zero_grad()
        loss.backward()
        opt.step()
    return float(loss.item())


def bench_speculative():
    rng = np.random.default_rng(2)
    V = 64

    def data():  # x[t+1] = x[t] + stride (mod V), with 3% noise tokens
        start, stride = rng.integers(0, V, (16, 1)), rng.integers(1, 6, (16, 1))
        seq = (start + stride * np.arange(48)) % V
        noise = rng.random(seq.shape) < 0.03
        return np.where(noise, rng.integers(0, V, seq.shape), seq)

    ax.manual_seed(0)
    tgt = CausalLM(LLMConfig(arch="llama", vocab_size=V, hidden_size=768, intermediate_size=2048, num_layers=12,
                             num_heads=12, num_kv_heads=4, max_position_embeddings=1024))
    drf = CausalLM(LLMConfig(arch="llama", vocab_size=V, hidden_size=64, intermediate_size=160, num_layers=1,
                             num_heads=4, num_kv_heads=2, max_position_embeddings=1024))
    lt, ld = _train(tgt, 150, data, lr=5e-4), _train(drf, 300, data)
    prompt = (5 + 3 * np.arange(8)) % V
    t = time.perf_counter()
    ref = generate(tgt, prompt, max_new_tokens=200, eos_token_id=None)
    base = time.perf_counter() - t
    n_t, n_d = tgt.num_parameters() / 1e6, drf.num_parameters() / 1e6
    print(f"  target {n_t:.1f}M params (12 layers, train loss {lt:.2f}), draft {n_d:.2f}M (1 layer, loss {ld:.2f}); "
          "200 greedy tokens")
    print(f"  target alone            {base:6.2f} s")
    for k in (2, 4, 6):
        t = time.perf_counter()
        out, st = speculative_generate(tgt, drf, prompt, max_new_tokens=200, num_speculative_tokens=k,
                                       eos_token_id=None)
        dt = time.perf_counter() - t
        assert np.array_equal(out, ref)
        print(f"  speculative k={k}         {dt:6.2f} s  ({base / dt:.2f}x)  acceptance {st['acceptance_rate']:.2f}, "
              f"{st['tokens_per_target_call']:.2f} tokens/target call, output identical")


if __name__ == "__main__":
    print(f"{platform.processor() or platform.machine()}, Python {platform.python_version()}, NumPy {np.__version__}")
    bench_continuous_batching()
    print("prefix caching, 512-token shared system prompt + 16-token question:")
    bench_prefix_cache()
    print("speculative decoding:")
    bench_speculative()
