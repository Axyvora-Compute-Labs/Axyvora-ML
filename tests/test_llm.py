"""LLM engine: parity with Hugging Face transformers, KV-cache, sampling, streaming, tokenizer."""

import json
import os

import numpy as np
import pytest

import axyvora as ax
import axyvora.nn.functional as F
from axyvora import llm
from axyvora.llm.tokenizer import ByteLevelBPETokenizer, bytes_to_unicode

try:
    import torch
    import transformers as T

    torch.manual_seed(0)
except ImportError:  # pragma: no cover - minimal environments
    torch = T = None
needs_hf = pytest.mark.skipif(T is None, reason="needs torch + transformers (reference implementation)")

V = 97


def _hf(kind, **kw):
    base = dict(vocab_size=V, max_position_embeddings=64)
    if kind == "gpt2":
        cfg = T.GPT2Config(vocab_size=V, n_embd=32, n_layer=2, n_head=4, n_positions=64, bos_token_id=0,
                           eos_token_id=1, **kw)
    elif kind == "llama":
        cfg = T.LlamaConfig(hidden_size=32, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                            intermediate_size=64, **base, **kw)
    elif kind == "mistral":
        cfg = T.MistralConfig(hidden_size=32, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=1,
                              intermediate_size=48, sliding_window=None, **base, **kw)
    elif kind == "qwen2":
        cfg = T.Qwen2Config(hidden_size=32, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                            intermediate_size=64, tie_word_embeddings=True, **base, **kw)
    return T.AutoModelForCausalLM.from_config(cfg).eval()


@pytest.fixture(scope="module")
def checkpoints(tmp_path_factory):
    if T is None:
        pytest.skip("needs torch + transformers")
    out = {}
    specs = {
        "gpt2": ("gpt2", {}), "llama": ("llama", {}), "mistral": ("mistral", {}), "qwen2": ("qwen2", {}),
        "llama_rope3": ("llama", {"rope_scaling": {"rope_type": "llama3", "factor": 8.0, "low_freq_factor": 1.0,
                                                   "high_freq_factor": 4.0,
                                                   "original_max_position_embeddings": 16}}),
        "llama_linear": ("llama", {"rope_scaling": {"rope_type": "linear", "factor": 2.0}}),
    }
    for name, (kind, kw) in specs.items():
        m = _hf(kind, **kw)
        d = str(tmp_path_factory.mktemp(name))
        m.save_pretrained(d)
        out[name] = (m, d)
    return out


IDS = np.random.default_rng(0).integers(2, V, (2, 11))


@needs_hf
@pytest.mark.parametrize("name", ["gpt2", "llama", "mistral", "qwen2", "llama_rope3", "llama_linear"])
def test_logits_and_greedy_generation_match_transformers(checkpoints, name):
    hf, path = checkpoints[name]
    ours = llm.from_pretrained(path)
    with torch.no_grad():
        ref = hf(torch.tensor(IDS)).logits.numpy()
    np.testing.assert_allclose(ours(IDS).numpy(), ref, rtol=1e-4, atol=1e-5)
    ref_gen = hf.generate(torch.tensor(IDS[:1]), max_new_tokens=12, do_sample=False, pad_token_id=0,
                          eos_token_id=None).numpy()
    np.testing.assert_array_equal(llm.generate(ours, IDS[:1], max_new_tokens=12, eos_token_id=None), ref_gen)


@needs_hf
def test_bfloat16_checkpoint(tmp_path):
    hf = _hf("llama").to(torch.bfloat16)
    hf.save_pretrained(str(tmp_path))
    ours = llm.from_pretrained(str(tmp_path))
    assert ours.embed_tokens.weight.dtype == np.float32
    np.testing.assert_array_equal(ours.embed_tokens.weight.numpy(),
                                  hf.model.embed_tokens.weight.float().detach().numpy())


@needs_hf
def test_sharded_checkpoint(checkpoints, tmp_path):
    hf, _ = checkpoints["llama"]
    hf.save_pretrained(str(tmp_path), max_shard_size="20KB")
    assert os.path.exists(tmp_path / "model.safetensors.index.json")
    ours = llm.from_pretrained(str(tmp_path))
    with torch.no_grad():
        np.testing.assert_allclose(ours(IDS).numpy(), hf(torch.tensor(IDS)).logits.numpy(), rtol=1e-4, atol=1e-5)


@needs_hf
@pytest.mark.parametrize("name", ["gpt2", "llama"])
def test_save_pretrained_loads_in_transformers(checkpoints, name, tmp_path):
    _, path = checkpoints[name]
    ours = llm.from_pretrained(path)
    llm.save_pretrained(ours, str(tmp_path))
    back = T.AutoModelForCausalLM.from_pretrained(str(tmp_path)).eval()
    with torch.no_grad():
        np.testing.assert_allclose(back(torch.tensor(IDS)).logits.numpy(), ours(IDS).numpy(), rtol=1e-4, atol=1e-5)


# --------------------------------------------------------------------------- #
# KV-cache
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("arch", ["gpt2", "llama"])
def test_incremental_decoding_equals_full_forward(arch):
    cfg = llm.LLMConfig(arch=arch, vocab_size=V, hidden_size=32, num_layers=2, num_heads=4,
                        num_kv_heads=2 if arch == "llama" else None, max_position_embeddings=64)
    model = llm.CausalLM(cfg).eval()
    ids = IDS
    with ax.no_grad():
        full = model(ids).numpy()
        cache = model.new_cache(2, capacity=4)  # forces the cache to grow
        parts = [model(ids[:, :5], cache=cache).numpy()]
        for t in range(5, ids.shape[1]):
            parts.append(model(ids[:, t:t + 1], cache=cache).numpy())
    np.testing.assert_allclose(np.concatenate(parts, axis=1), full, rtol=1e-5, atol=1e-5)
    assert cache.length == ids.shape[1] and cache.capacity >= ids.shape[1]


def test_float16_cache_and_memory_accounting():
    cfg = llm.LLMConfig(vocab_size=V, hidden_size=32, num_layers=3, num_heads=4, num_kv_heads=1)
    model = llm.CausalLM(cfg).eval()
    cache = model.new_cache(2, capacity=10, dtype=np.float16)
    assert cache.nbytes() == 3 * 2 * (2 * 1 * 10 * 8) * 2  # layers * (k, v) * elements * 2 bytes
    out = llm.generate(model, IDS[:, :4], max_new_tokens=5, cache_dtype=np.float16)
    ref = llm.generate(model, IDS[:, :4], max_new_tokens=5)
    assert out.shape == (2, 9) and (out == ref).mean() > 0.8  # fp16 cache may flip near-ties


@needs_hf
def test_left_padded_batch_matches_individual_generation(checkpoints):
    _, path = checkpoints["llama"]
    model = llm.from_pretrained(path)
    a, b = IDS[0, :8], IDS[1, :5]
    batch = np.zeros((2, 8), dtype=np.int64)
    mask = np.zeros((2, 8), dtype=np.int64)
    batch[0], mask[0] = a, 1
    batch[1, 3:], mask[1, 3:] = b, 1
    out = llm.generate(model, batch, attention_mask=mask, max_new_tokens=6, eos_token_id=None)
    np.testing.assert_array_equal(out[0, 8:], llm.generate(model, a, max_new_tokens=6, eos_token_id=None)[8:])
    np.testing.assert_array_equal(out[1, 8:], llm.generate(model, b, max_new_tokens=6, eos_token_id=None)[5:])
    hf, _ = checkpoints["llama"]
    ref = hf.generate(torch.tensor(batch), attention_mask=torch.tensor(mask), max_new_tokens=6, do_sample=False,
                      pad_token_id=0, eos_token_id=None).numpy()
    np.testing.assert_array_equal(out, ref)


@needs_hf
def test_right_padding_is_rejected(checkpoints):
    model = llm.from_pretrained(checkpoints["llama"][1])
    with pytest.raises(ValueError, match="left-padded"):
        llm.generate(model, IDS[:, :4], attention_mask=np.array([[1, 1, 1, 1], [1, 1, 0, 0]]))


@needs_hf
def test_gpt2_position_limit(checkpoints):
    model = llm.from_pretrained(checkpoints["gpt2"][1])
    with pytest.raises(ValueError, match="max_position_embeddings"):
        model(np.zeros((1, 65), dtype=np.int64))


# --------------------------------------------------------------------------- #
# sampling
# --------------------------------------------------------------------------- #
@needs_hf
def test_logits_processors_match_transformers():
    rng = np.random.default_rng(1)
    logits = rng.standard_normal((3, 50)).astype(np.float32) * 3
    seqs = rng.integers(0, 50, (3, 7))
    tl, ts = torch.tensor(logits), torch.tensor(seqs)
    ref = T.RepetitionPenaltyLogitsProcessor(1.3)(ts, tl.clone()).numpy()
    np.testing.assert_allclose(llm.apply_repetition_penalty(logits, seqs, 1.3), ref, rtol=1e-6)
    ref = T.TopKLogitsWarper(5)(ts, tl.clone()).numpy()
    np.testing.assert_array_equal(np.isinf(llm.apply_top_k(logits, 5)), np.isinf(ref))
    for p in (0.1, 0.5, 0.9, 0.999):
        ref = T.TopPLogitsWarper(p)(ts, tl.clone()).numpy()
        np.testing.assert_array_equal(np.isinf(llm.apply_top_p(logits, p)), np.isinf(ref))


def test_sampling_distribution_and_reproducibility():
    logits = np.log(np.array([[0.5, 0.3, 0.15, 0.05]]))
    cfg = llm.GenerationConfig(do_sample=True)
    rng = np.random.default_rng(0)
    draws = np.array([llm.sample_next(logits, np.zeros((1, 1), int), cfg, rng)[0] for _ in range(20000)])
    freq = np.bincount(draws, minlength=4) / len(draws)
    np.testing.assert_allclose(freq, [0.5, 0.3, 0.15, 0.05], atol=0.015)
    cfg_p = llm.GenerationConfig(do_sample=True, top_p=0.7)  # keeps {0.5, 0.3}
    rng = np.random.default_rng(0)
    draws = {int(llm.sample_next(logits, np.zeros((1, 1), int), cfg_p, rng)[0]) for _ in range(2000)}
    assert draws == {0, 1}
    model = llm.CausalLM(llm.LLMConfig(vocab_size=V, hidden_size=16, num_layers=1, num_heads=2))
    a = llm.generate(model, IDS[:1, :3], max_new_tokens=10, temperature=1.5, top_k=20, seed=7)
    b = llm.generate(model, IDS[:1, :3], max_new_tokens=10, temperature=1.5, top_k=20, seed=7)
    c = llm.generate(model, IDS[:1, :3], max_new_tokens=10, temperature=1.5, top_k=20, seed=8)
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)
    greedy = llm.generate(model, IDS[:1, :3], max_new_tokens=10)
    np.testing.assert_array_equal(llm.generate(model, IDS[:1, :3], max_new_tokens=10, do_sample=True, top_k=1,
                                               seed=3), greedy)


def test_eos_stops_and_pads():
    model = llm.CausalLM(llm.LLMConfig(vocab_size=V, hidden_size=16, num_layers=1, num_heads=2))
    greedy = llm.generate(model, IDS[:, :3], max_new_tokens=6, eos_token_id=None)
    eos = int(greedy[0, 4])  # second generated token of row 0
    out = llm.generate(model, IDS[:, :3], max_new_tokens=6, eos_token_id=eos, pad_token_id=-1)
    assert out[0, 4] == eos and np.all(out[0, 5:] == -1)
    steps = list(llm.stream_generate(model, IDS[:, :3], max_new_tokens=6, eos_token_id=None))
    np.testing.assert_array_equal(np.stack(steps, 1), greedy[:, 3:])


def test_invalid_generation_settings():
    model = llm.CausalLM(llm.LLMConfig(vocab_size=V, hidden_size=16, num_layers=1, num_heads=2))
    for kw in ({"top_p": 1.5}, {"top_k": 0}, {"temperature": 0.0, "do_sample": True}, {"repetition_penalty": 0},
               {"max_new_tokens": -1}):
        with pytest.raises(ValueError):
            llm.generate(model, [1, 2], **kw)


# --------------------------------------------------------------------------- #
# tokenizer
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def tokenizer_dir(tmp_path_factory):
    tokenizers = pytest.importorskip("tokenizers")
    corpus = ["Hello world! The quick brown fox jumps over the lazy dog.", "naïve café — résumé 123 4567",
              "def foo(x):\n    return x ** 2  # comment", "emoji 🙂🚀 and 中文字符 mixed", "it's we're they've"] * 20
    tok = tokenizers.ByteLevelBPETokenizer()
    tok.train_from_iterator(corpus, vocab_size=400, min_frequency=1, special_tokens=["<|endoftext|>"])
    d = str(tmp_path_factory.mktemp("tok"))
    tok.save(os.path.join(d, "tokenizer.json"))
    tok.save_model(d)  # vocab.json + merges.txt
    return d


TEXTS = ["Hello world!", "  leading spaces and   gaps\n\nnew lines\t", "naïve café 🙂 中文", "it's x_y__z 3.14",
         "<|endoftext|>after special", "unseen: Ωmega Ⅻ ¾", ""]


@needs_hf
def test_tokenizer_matches_transformers(tokenizer_dir):
    ref = T.PreTrainedTokenizerFast(tokenizer_file=os.path.join(tokenizer_dir, "tokenizer.json"))
    ours = llm.ByteLevelBPETokenizer.from_pretrained(tokenizer_dir)
    slow = T.GPT2Tokenizer(os.path.join(tokenizer_dir, "vocab.json"), os.path.join(tokenizer_dir, "merges.txt"))
    for text in TEXTS:
        ids = ours.encode(text)
        assert ids == ref.encode(text), text
        assert ours.decode(ids) == text
        if "<|" not in text:
            assert ids == slow.encode(text), text


@needs_hf
def test_tokenizer_vocab_merges_files_and_save_roundtrip(tokenizer_dir, tmp_path):
    os.rename(os.path.join(tokenizer_dir, "tokenizer.json"), os.path.join(tokenizer_dir, "tokenizer.json.bak"))
    try:
        legacy = llm.ByteLevelBPETokenizer.from_pretrained(tokenizer_dir)
    finally:
        os.rename(os.path.join(tokenizer_dir, "tokenizer.json.bak"), os.path.join(tokenizer_dir, "tokenizer.json"))
    ours = llm.ByteLevelBPETokenizer.from_pretrained(tokenizer_dir)
    ours.save(str(tmp_path))
    again = llm.ByteLevelBPETokenizer.from_pretrained(str(tmp_path))
    for text in TEXTS:
        assert legacy.encode(text) == ours.encode(text) == again.encode(text)
    ref = T.PreTrainedTokenizerFast(tokenizer_file=str(tmp_path / "tokenizer.json"))
    assert ref.encode("Hello world!") == ours.encode("Hello world!")


@needs_hf
def test_tokenizer_without_regex_package(tokenizer_dir, monkeypatch):
    import builtins

    real_import = builtins.__import__

    def fake(name, *a, **k):
        if name == "regex":
            raise ImportError
        return real_import(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", fake)
    ours = llm.ByteLevelBPETokenizer.from_pretrained(tokenizer_dir)
    ref = T.PreTrainedTokenizerFast(tokenizer_file=os.path.join(tokenizer_dir, "tokenizer.json"))
    for text in TEXTS[:-2]:
        assert ours.encode(text) == ref.encode(text), text


@needs_hf
def test_stream_text_handles_multibyte_characters(tokenizer_dir):
    tok = llm.ByteLevelBPETokenizer.from_pretrained(tokenizer_dir)
    cfg = llm.LLMConfig(vocab_size=tok.vocab_size, hidden_size=16, num_layers=1, num_heads=2)
    model = llm.CausalLM(cfg)
    pieces = list(llm.stream_text(model, tok, "Hello", max_new_tokens=15, do_sample=True, seed=0, eos_token_id=None))
    full = llm.generate(model, tok.encode("Hello"), max_new_tokens=15, do_sample=True, seed=0, eos_token_id=None)
    text = tok.decode(full[len(tok.encode("Hello")):])
    assert "".join(pieces) == text.rstrip("�")


# --------------------------------------------------------------------------- #
# errors, training, export
# --------------------------------------------------------------------------- #
def test_config_and_checkpoint_errors(tmp_path):
    with pytest.raises(ValueError, match="model_type"):
        llm.LLMConfig.from_hf({"model_type": "bert"})
    with pytest.raises(ValueError, match="rope_scaling"):
        llm.LLMConfig.from_hf({"model_type": "llama", "vocab_size": 8, "hidden_size": 8, "num_hidden_layers": 1,
                               "num_attention_heads": 2, "intermediate_size": 8,
                               "rope_scaling": {"type": "yarn", "factor": 2}})
    with pytest.raises(ValueError, match="multiple"):
        llm.LLMConfig(num_heads=4, num_kv_heads=3, hidden_size=32)
    (tmp_path / "config.json").write_text(json.dumps(llm.LLMConfig(vocab_size=8, hidden_size=8, num_layers=1,
                                                                   num_heads=2).to_hf()))
    (tmp_path / "pytorch_model.bin").write_bytes(b"x")
    with pytest.raises(FileNotFoundError, match="safetensors"):
        llm.from_pretrained(str(tmp_path))


@needs_hf
def test_shape_mismatch_is_reported(checkpoints, tmp_path):
    _, path = checkpoints["llama"]
    cfg = llm.LLMConfig.from_hf(path)
    cfg.intermediate_size = 32
    with pytest.raises((ValueError, KeyError)):
        llm.from_pretrained(path, config=cfg)


def test_model_trains_without_cache():
    ax.manual_seed(0)
    model = llm.CausalLM(llm.LLMConfig(vocab_size=20, hidden_size=32, num_layers=2, num_heads=4, num_kv_heads=2))
    opt = ax.optim.AdamW(model.parameters(), lr=3e-3)
    seq = np.array([[1, 5, 7, 3, 9, 2, 4, 6, 8, 10, 12, 14]])
    first = None
    for _ in range(80):
        logits = model(seq[:, :-1])
        loss = F.cross_entropy(logits.reshape(-1, 20), ax.tensor(seq[:, 1:].reshape(-1)))
        opt.zero_grad()
        loss.backward()
        opt.step()
        first = first if first is not None else float(loss.item())
    assert float(loss.item()) < 0.1 * first
    np.testing.assert_array_equal(llm.generate(model, seq[0, :3], max_new_tokens=9), seq[0])


@needs_hf
def test_score_returns_log_likelihoods(checkpoints):
    hf, path = checkpoints["gpt2"]
    model = llm.from_pretrained(path)
    with torch.no_grad():
        logp = torch.log_softmax(hf(torch.tensor(IDS)).logits, -1).numpy()
    ref = np.take_along_axis(logp[:, :-1], IDS[:, 1:, None], -1)[..., 0]
    np.testing.assert_allclose(model.score(IDS), ref, rtol=1e-4, atol=1e-5)


@needs_hf
def test_static_onnx_export_of_llm(checkpoints):
    ort = pytest.importorskip("onnxruntime")
    model = llm.from_pretrained(checkpoints["llama"][1])
    data = ax.onnx.export(model, IDS)
    sess = ort.InferenceSession(data, providers=["CPUExecutionProvider"])
    np.testing.assert_allclose(sess.run(None, {"input": IDS})[0], model(IDS).numpy(), rtol=1e-4, atol=1e-5)


# --------------------------------------------------------------------------- #
# checkpoint options and tokenizer settings that change the result
# --------------------------------------------------------------------------- #
_LLAMA_KW = {"vocab_size": 64, "hidden_size": 32, "num_hidden_layers": 2, "num_attention_heads": 4,
             "num_key_value_heads": 2, "intermediate_size": 48, "max_position_embeddings": 128}
_GPT2_KW = {"vocab_size": 64, "n_embd": 32, "n_layer": 2, "n_head": 4, "n_positions": 128}


@pytest.mark.parametrize("kind, kw", [
    ("MistralConfig", {**_LLAMA_KW, "sliding_window": 8}), ("MistralConfig", {**_LLAMA_KW, "sliding_window": None}),
    ("Qwen2Config", {**_LLAMA_KW, "use_sliding_window": True, "sliding_window": 8, "max_window_layers": 1}),
    ("GPT2Config", {**_GPT2_KW, "tie_word_embeddings": False}),
    ("GPT2Config", {**_GPT2_KW, "scale_attn_weights": False}),
    ("GPT2Config", {**_GPT2_KW, "scale_attn_by_inverse_layer_idx": True})])
def test_checkpoint_options_match_transformers_and_survive_saving(tmp_path, kind, kw):
    torch = pytest.importorskip("torch")
    tf = pytest.importorskip("transformers")
    from axyvora.llm import LLMEngine, SamplingParams

    cfg = getattr(tf, kind)(**kw)
    cfg.bos_token_id = cfg.eos_token_id = None
    torch.manual_seed(0)
    hf = tf.AutoModelForCausalLM.from_config(cfg, attn_implementation="eager").eval()
    with torch.no_grad():
        for p in hf.parameters():
            if p.ndim > 1:
                p.mul_(8)
    ids = np.random.default_rng(0).integers(0, 64, (2, 30))
    hf.save_pretrained(tmp_path / "a")
    model = llm.from_pretrained(tmp_path / "a")
    llm.save_pretrained(model, tmp_path / "b")
    back = tf.AutoModelForCausalLM.from_pretrained(tmp_path / "b", attn_implementation="eager").eval()
    with torch.no_grad():
        want = hf(torch.tensor(ids)).logits.numpy()
        np.testing.assert_allclose(back(torch.tensor(ids)).logits.numpy(), want, atol=1e-6)
    np.testing.assert_allclose(model(ids).numpy(), want, atol=2e-5)
    new = hf.generate(torch.tensor(ids), max_new_tokens=15, do_sample=False).numpy()
    np.testing.assert_array_equal(llm.generate(model, ids, max_new_tokens=15), new)
    done = LLMEngine(model, block_size=4).generate(list(ids), SamplingParams(max_new_tokens=15))
    assert [c.output_ids for c in done] == new[:, 30:].tolist()


_SPLIT = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}"
          r"| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+")


@pytest.mark.parametrize("prefix, split, normalizer", [(False, False, None), (True, False, None), (False, True, "NFC"),
                                                       (False, True, None), (False, False, "NFKC+Lowercase")])
def test_tokenizer_settings_match_the_tokenizers_library(tmp_path, prefix, split, normalizer):
    tk = pytest.importorskip("tokenizers")
    pytest.importorskip("regex")
    level = tk.pre_tokenizers.ByteLevel
    tok = tk.Tokenizer(tk.models.BPE())
    tok.decoder = tk.decoders.ByteLevel()
    tok.pre_tokenizer = level(add_prefix_space=prefix) if not split else tk.pre_tokenizers.Sequence(
        [tk.pre_tokenizers.Split(tk.Regex(_SPLIT), "isolated"), level(add_prefix_space=False, use_regex=False)])
    if normalizer:
        tok.normalizer = tk.normalizers.Sequence([getattr(tk.normalizers, n)() for n in normalizer.split("+")])
    corpus = ["The café's naïve größe, isn't it? 12345 numbers and 你好 世界 again and again 😀"] * 20
    tok.train_from_iterator(corpus, tk.trainers.BpeTrainer(
        vocab_size=400, initial_alphabet=level.alphabet(), special_tokens=["<|endoftext|>"], show_progress=False))
    tok.add_tokens([tk.AddedToken("<tool>", special=False, normalized=False)])
    tok.save(str(tmp_path / "tokenizer.json"))
    ours = ByteLevelBPETokenizer.from_pretrained(tmp_path)
    ours.save(tmp_path / "again")
    again = ByteLevelBPETokenizer.from_pretrained(tmp_path / "again")
    hf_again = tk.Tokenizer.from_file(str(tmp_path / "again" / "tokenizer.json"))
    r = np.random.default_rng(0)
    pool = list("abc THE's 12½²Ⅷ é\u0301 \t\n\r\x00 _-.你好😀ﬁ\u00a0İ\u200d") + ["<tool>", "<|endoftext|>", "again"]
    for text in ["", "a" * 700 + "gain" * 200, *("".join(r.choice(pool, r.integers(1, 30))) for _ in range(300))]:
        want = tok.encode(text).ids
        assert ours.encode(text) == want == again.encode(text) == hf_again.encode(text).ids, ascii(text)
        assert ours.decode(want) == tok.decode(want, skip_special_tokens=False)
        assert ours.decode(want, skip_special_tokens=True) == tok.decode(want)  # "<tool>" is not special: it stays


def test_unsupported_tokenizer_settings_are_refused(tmp_path):
    import json

    tok = ByteLevelBPETokenizer({c: i for i, c in enumerate(bytes_to_unicode().values())}, [], {"<x>": 256})
    tok.save(tmp_path)
    data = json.loads((tmp_path / "tokenizer.json").read_text(encoding="utf-8"))
    for change in ({"normalizer": {"type": "Precompiled"}},
                   {"pre_tokenizer": {"type": "ByteLevel", "use_regex": False}}):
        (tmp_path / "tokenizer.json").write_text(json.dumps({**data, **change}), encoding="utf-8")
        with pytest.raises(ValueError, match="support"):
            ByteLevelBPETokenizer.from_pretrained(tmp_path)
    data["added_tokens"][0]["lstrip"] = True
    (tmp_path / "tokenizer.json").write_text(json.dumps(data), encoding="utf-8")
    loaded = ByteLevelBPETokenizer.from_pretrained(tmp_path)
    assert loaded.encode("ab") == tok.encode("ab")
    with pytest.raises(ValueError, match="lstrip"):
        loaded.encode("a <x>")
