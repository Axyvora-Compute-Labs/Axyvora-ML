"""Milestone 2: paged KV cache, prefix caching, continuous batching, multi-LoRA serving and speculative
decoding. Every engine output is compared with the reference single-sequence ``generate``."""

import collections

import numpy as np
import pytest

import axyvora as ax
from axyvora.finetune import add_adapter, apply_lora, disable_adapters, multi_adapter_batch, set_adapter
from axyvora.llm import (
    BlockAllocator,
    CausalLM,
    LLMConfig,
    LLMEngine,
    SamplingParams,
    generate,
    speculative_generate,
)


def _model(arch="llama", vocab=97, hidden=64, layers=2, seed=0):
    ax.manual_seed(seed)
    return CausalLM(LLMConfig(arch=arch, vocab_size=vocab, hidden_size=hidden, intermediate_size=2 * hidden,
                              num_layers=layers, num_heads=4, num_kv_heads=2 if arch == "llama" else 4,
                              max_position_embeddings=256))


def _ref(m, prompt, n):
    return list(generate(m, np.asarray(prompt), max_new_tokens=n, eos_token_id=None)[len(prompt):])


GREEDY = SamplingParams(max_new_tokens=10, eos_token_id=None)


@pytest.mark.parametrize("arch", ["llama", "gpt2"])
@pytest.mark.parametrize("kw", [{}, {"num_blocks": 9, "block_size": 8}, {"max_num_seqs": 2},
                                {"max_num_batched_tokens": 40}])
def test_engine_matches_generate(arch, kw):
    m = _model(arch)
    rng = np.random.default_rng(0)
    prompts = [list(rng.integers(0, 97, n)) for n in (5, 17, 33, 1, 40)]
    eng = LLMEngine(m, **kw)
    outs = eng.generate(prompts, GREEDY)
    for o, p in zip(outs, prompts):
        assert o.output_ids == _ref(m, p, 10) and o.finish_reason == "length"
    if "num_blocks" in kw:
        assert eng.stats["preemptions"] >= 1  # the small pool forced recomputation
    assert eng.cache_usage()["blocks_used"] == 0  # every block returned


def test_requests_join_while_others_run_and_eos_stops():
    m = _model()
    rng = np.random.default_rng(1)
    p1, p2 = list(rng.integers(0, 97, 12)), list(rng.integers(0, 97, 7))
    ref1 = _ref(m, p1, 12)
    eng = LLMEngine(m)
    a = eng.add_request(p1, SamplingParams(max_new_tokens=12, eos_token_id=None))
    for _ in range(4):
        eng.step()
    b = eng.add_request(p2, SamplingParams(max_new_tokens=12, eos_token_id=ref1[6]))  # joins mid-flight
    while eng.has_unfinished():
        eng.step()
    assert eng.completed[a].output_ids == ref1
    out_b = eng.completed[b]
    ref2 = _ref(m, p2, 12)
    if ref1[6] in ref2:
        assert out_b.finish_reason == "stop" and out_b.output_ids[-1] == ref1[6]
    assert eng.stats["max_batch"] == 2


def test_prefix_caching_reuses_blocks_and_keeps_outputs():
    m = _model()
    rng = np.random.default_rng(2)
    system = list(rng.integers(0, 97, 48))
    prompts = [system + list(rng.integers(0, 97, 5)) for _ in range(4)]
    eng = LLMEngine(m, block_size=16)
    first = eng.generate(prompts[:1], GREEDY)
    rest = eng.generate(prompts[1:], GREEDY)
    for o, p in zip(first + rest, prompts):
        assert o.output_ids == _ref(m, p, 10)
    assert first[0].num_cached_tokens == 0 and all(o.num_cached_tokens == 48 for o in rest)
    assert eng.cache_usage()["prefix_hit_rate"] > 0.5
    off = LLMEngine(m, block_size=16, enable_prefix_caching=False)
    assert all(o.num_cached_tokens == 0 for o in off.generate(prompts, GREEDY))
    # a prompt that is entirely cached still computes its last token
    again = eng.generate([system], SamplingParams(max_new_tokens=3, eos_token_id=None))[0]
    assert again.output_ids == _ref(m, system, 3) and again.num_cached_tokens == 32


def test_block_allocator_refcounts_and_lru_eviction():
    a = BlockAllocator(3)
    b0, b1 = a.allocate(), a.allocate()
    a.register(b0, 111)
    a.release(b0)
    assert a.num_free == 2 and 111 in a.cached  # cached but evictable
    assert a.lookup(111) == b0 and a.refcount[b0] == 1
    a.release(b0)
    b2 = a.allocate()  # free list first
    b3 = a.allocate()  # then evict the cached block
    assert b3 == b0 and 111 not in a.cached
    with pytest.raises(MemoryError):
        a.allocate()
    assert {b1, b2, b3} == {0, 1, 2}


def test_engine_rejects_bad_requests():
    m = _model()
    eng = LLMEngine(m, num_blocks=2, block_size=4)
    with pytest.raises(ValueError, match="KV blocks"):
        eng.add_request(list(range(10)), SamplingParams(max_new_tokens=5))
    with pytest.raises(ValueError, match="max_model_len"):
        LLMEngine(m).add_request([1] * 250, SamplingParams(max_new_tokens=10))
    with pytest.raises(ValueError, match="LoRA"):
        eng.add_request([1, 2], SamplingParams(max_new_tokens=1), adapter="x")


def test_engine_sampling_is_seeded():
    m = _model()
    params = SamplingParams(max_new_tokens=8, temperature=0.8, top_p=0.9, seed=7, eos_token_id=None)
    a = LLMEngine(m).generate([[1, 2, 3]], params)[0].output_ids
    b = LLMEngine(m).generate([[1, 2, 3]], params)[0].output_ids
    assert a == b


def _lora_model():
    m = _model()
    targets = ("q_proj", "v_proj", "o_proj", "up_proj")
    apply_lora(m, targets=targets, r=4, adapter_name="a")
    add_adapter(m, "b", targets=targets, r=4)
    for n, p in m.named_parameters():
        if "lora_B" in n:
            p.data[...] = np.random.default_rng(len(n) + ("b." in n)).standard_normal(p.shape) * 0.3
    return m


def test_multi_lora_engine_matches_single_adapter_generation():
    m = _lora_model()
    rng = np.random.default_rng(1)
    prompts = [list(rng.integers(0, 97, n)) for n in (6, 20, 9, 13)]
    adapters = ["a", "b", None, "a"]
    refs = []
    for p, ad in zip(prompts, adapters):
        if ad is None:
            with disable_adapters(m):
                refs.append(_ref(m, p, 8))
        else:
            set_adapter(m, ad)
            refs.append(_ref(m, p, 8))
    outs = LLMEngine(m).generate(prompts, SamplingParams(max_new_tokens=8, eos_token_id=None), adapters=adapters)
    assert [o.output_ids for o in outs] == refs
    set_adapter(m, "a")
    variants = {tuple(_ref(m, prompts[0], 8))}
    set_adapter(m, "b")
    variants.add(tuple(_ref(m, prompts[0], 8)))
    assert len(variants) == 2  # the adapters really change the output


def test_multi_adapter_batch_rows():
    m = _lora_model()
    ids = np.random.default_rng(3).integers(0, 97, (3, 6))
    with ax.no_grad():
        with multi_adapter_batch(m, ["a"] * 6 + ["b"] * 6 + [None] * 6):
            mixed = m(ids).numpy()
        set_adapter(m, "a")
        ra = m(ids[:1]).numpy()
        set_adapter(m, "b")
        rb = m(ids[1:2]).numpy()
        with disable_adapters(m):
            rn = m(ids[2:]).numpy()
    np.testing.assert_allclose(mixed, np.concatenate([ra, rb, rn]), rtol=1e-5, atol=1e-5)


# --------------------------------------------------------------------------- #
# speculative decoding
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("k", [1, 3, 5])
def test_speculative_greedy_is_identical_to_target(k):
    tgt, drf = _model(layers=3, seed=1), _model(layers=1, hidden=32, seed=2)
    p = np.random.default_rng(0).integers(0, 97, 7)
    ref = generate(tgt, p, max_new_tokens=25, eos_token_id=None)
    out, st = speculative_generate(tgt, drf, p, max_new_tokens=25, num_speculative_tokens=k, eos_token_id=None)
    np.testing.assert_array_equal(out, ref)
    assert st["target_calls"] <= 25
    out2, st2 = speculative_generate(tgt, tgt, p, max_new_tokens=25, num_speculative_tokens=k, eos_token_id=None)
    np.testing.assert_array_equal(out2, ref)
    assert st2["acceptance_rate"] == 1.0 and st2["tokens_per_target_call"] >= k  # perfect draft


def test_speculative_sampling_matches_target_distribution():
    def mk(layers, h, seed, scale):
        ax.manual_seed(seed)
        m = CausalLM(LLMConfig(arch="llama", vocab_size=4, hidden_size=h, intermediate_size=2 * h, num_layers=layers,
                               num_heads=2, num_kv_heads=1, max_position_embeddings=64))
        for q in m.parameters():
            q.data *= scale
        return m

    tgt, drf = mk(2, 16, 3, 4.0), mk(1, 8, 4, 6.8)
    p, n = np.array([1, 2]), 2500
    a = collections.Counter(tuple(generate(tgt, p, max_new_tokens=2, do_sample=True, eos_token_id=None,
                                           seed=i)[2:]) for i in range(n))
    b = collections.Counter(tuple(speculative_generate(tgt, drf, p, max_new_tokens=2, num_speculative_tokens=2,
                                                       do_sample=True, eos_token_id=None, seed=10**5 + i)[0][2:])
                            for i in range(n))
    c = collections.Counter(tuple(generate(drf, p, max_new_tokens=2, do_sample=True, eos_token_id=None,
                                           seed=i)[2:]) for i in range(n))
    keys = sorted(set(a) | set(b) | set(c))

    def tv(x, y):
        return 0.5 * sum(abs(x[k] - y[k]) for k in keys) / n

    assert len(keys) > 4
    assert tv(a, c) > 0.3  # the draft's own distribution is very different...
    assert tv(a, b) < 0.06  # ...yet speculative sampling reproduces the target's


def test_speculative_validation_and_eos():
    tgt, drf = _model(layers=2, seed=1), _model(layers=1, hidden=32, seed=2)
    with pytest.raises(ValueError, match="repetition_penalty"):
        speculative_generate(tgt, drf, [1, 2], repetition_penalty=1.2)
    with pytest.raises(ValueError, match="vocabulary"):
        speculative_generate(tgt, _model(vocab=50), [1, 2])
    p = np.array([3, 4, 5])
    ref = generate(tgt, p, max_new_tokens=15, eos_token_id=None)
    stop = int(ref[3 + 5])
    out, _ = speculative_generate(tgt, drf, p, max_new_tokens=15, num_speculative_tokens=3, eos_token_id=stop)
    first = list(ref[3:]).index(stop)
    np.testing.assert_array_equal(out, ref[:3 + first + 1])
