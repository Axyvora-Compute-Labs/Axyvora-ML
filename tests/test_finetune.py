"""LoRA adapters, freezing, pretrained loading and mixed precision."""

import copy

import numpy as np
import pytest

import axyvora as ax
import axyvora.nn as nn
import axyvora.nn.functional as F
from axyvora import amp, finetune, llm

RNG = np.random.default_rng(0)


def mlp():
    ax.manual_seed(0)
    return nn.Sequential(nn.Linear(6, 16), nn.ReLU(), nn.Linear(16, 16), nn.ReLU(), nn.Linear(16, 3))


def _x(n=8):
    return ax.tensor(RNG.standard_normal((n, 6)).astype(np.float32))


# --------------------------------------------------------------------------- #
# LoRA
# --------------------------------------------------------------------------- #
def test_lora_starts_identical_and_only_adapters_train():
    model = mlp()
    x = _x()
    ref = model(x).numpy()
    finetune.apply_lora(model, targets=["0", "2"], r=4, alpha=8)
    assert isinstance(model[0], finetune.LoRALinear) and isinstance(model[4], nn.Linear)
    np.testing.assert_allclose(model(x).numpy(), ref, rtol=1e-6)
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    assert trainable == ["0.adapters.default.lora_A", "0.adapters.default.lora_B", "2.adapters.default.lora_A",
                         "2.adapters.default.lora_B"]
    assert finetune.count_parameters(model, trainable_only=True) == (4 * 6 + 16 * 4) + (4 * 16 + 16 * 4)
    loss = model(x).sum()
    loss.backward()
    assert model[0].base.weight.grad is None and model[4].weight.grad is None
    assert model[0].adapters["default"].lora_B.grad is not None


def test_lora_math_matches_explicit_formula():
    lin = nn.Linear(5, 7)
    lora = finetune.LoRALinear(lin, finetune.LoRAConfig(r=3, alpha=6))
    a = lora.adapters["default"]
    a.lora_B.data = RNG.standard_normal((7, 3)).astype(np.float32)
    x = RNG.standard_normal((4, 5)).astype(np.float32)
    w, b = lin.weight.numpy(), lin.bias.numpy()
    expected = x @ w.T + b + 2.0 * (x @ a.lora_A.numpy().T @ a.lora_B.numpy().T)
    np.testing.assert_allclose(lora(ax.tensor(x)).numpy(), expected, rtol=1e-5, atol=1e-6)
    lora.merge()
    np.testing.assert_allclose(lora(ax.tensor(x)).numpy(), expected, rtol=1e-5, atol=1e-5)
    lora.unmerge()
    np.testing.assert_allclose(lin.weight.numpy(), w, rtol=1e-6, atol=1e-6)


def test_finetuning_reduces_loss_and_keeps_base_weights():
    model = mlp()
    base = {n: p.numpy().copy() for n, p in model.named_parameters()}
    finetune.apply_lora(model, targets=["re:[024]"], r=4, alpha=8)
    opt = ax.optim.Adam(finetune.trainable_parameters(model), lr=1e-2)
    x, y = _x(64), ax.tensor(RNG.integers(0, 3, 64))
    first = None
    for _ in range(100):
        loss = F.cross_entropy(model(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        first = first or float(loss.item())
    assert float(loss.item()) < 0.7 * first
    for name, arr in base.items():
        idx, kind = name.split(".")
        np.testing.assert_array_equal(model[int(idx)].base.__getattr__(kind).numpy(), arr)


def test_multiple_adapters_switching_disable_and_delete():
    model = mlp()
    x = _x()
    base_out = model(x).numpy()
    finetune.apply_lora(model, ["0"], r=2, adapter_name="a")
    finetune.add_adapter(model, "b", targets=["0"], r=2)
    for name, val in (("a", 0.5), ("b", -0.5)):
        model[0].adapters[name].lora_B.data[:] = val
    finetune.set_adapter(model, "a")
    out_a = model(x).numpy()
    finetune.set_adapter(model, "b")
    out_b = model(x).numpy()
    assert not np.allclose(out_a, out_b)
    with finetune.disable_adapters(model):
        np.testing.assert_allclose(model(x).numpy(), base_out, rtol=1e-6)
    np.testing.assert_allclose(model(x).numpy(), out_b, rtol=1e-6)
    with pytest.raises(KeyError):
        finetune.set_adapter(model, "missing")
    finetune.delete_adapter(model, "b")
    assert list(model[0].adapters._modules) == ["a"] and model[0].active == "a"
    np.testing.assert_allclose(model(x).numpy(), out_a, rtol=1e-6)
    with pytest.raises(ValueError, match="already exists"):
        finetune.add_adapter(model, "a", targets=["0"])


def test_save_load_adapter_and_merge_and_unload(tmp_path):
    model = mlp()
    pristine = copy.deepcopy(model)
    finetune.apply_lora(model, ["0", "2"], r=4, alpha=4)
    for _, m in finetune.lora_modules(model):
        m.adapters["default"].lora_B.data = RNG.standard_normal(m.adapters["default"].lora_B.shape).astype(np.float32)
    x = _x()
    tuned = model(x).numpy()
    finetune.save_adapter(model, tmp_path / "ad")
    assert (tmp_path / "ad" / "adapter_model.safetensors").stat().st_size < 4096
    fresh = finetune.load_adapter(copy.deepcopy(pristine), tmp_path / "ad")
    np.testing.assert_allclose(fresh(x).numpy(), tuned, rtol=1e-6)
    merged = finetune.merge_and_unload(fresh)
    assert all(isinstance(m, nn.Linear) for m in (merged[0], merged[2]))
    np.testing.assert_allclose(merged(x).numpy(), tuned, rtol=1e-5, atol=1e-6)
    # merged model exports to ONNX like any plain model
    data = ax.onnx.export(merged, x.numpy()[:1], dynamic_batch=True)
    with ax.no_grad():
        np.testing.assert_allclose(ax.onnx.load(data)(x.numpy()).numpy(), tuned, rtol=1e-5, atol=1e-5)
    other = nn.Sequential(nn.Linear(6, 16), nn.ReLU(), nn.Linear(16, 9))
    with pytest.raises((KeyError, ValueError)):
        finetune.load_adapter(other, tmp_path / "ad")


def test_lora_errors():
    with pytest.raises(ValueError, match="no nn.Linear"):
        finetune.apply_lora(mlp(), targets=["nope"])
    with pytest.raises(ValueError):
        finetune.LoRAConfig(r=0)
    with pytest.raises(TypeError):
        finetune.LoRALinear(nn.Conv2d(1, 1, 1), finetune.LoRAConfig())


def _lm_steps(model, params, seq, steps, lr):
    opt = ax.optim.AdamW(params, lr=lr)
    losses = []
    for _ in range(steps):
        loss = F.cross_entropy(model(seq[:, :-1]).reshape(-1, 30), ax.tensor(seq[:, 1:].reshape(-1)))
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))
    return losses


def test_lora_on_llm_fine_tunes_with_few_parameters():
    ax.manual_seed(0)
    cfg = llm.LLMConfig(vocab_size=30, hidden_size=32, num_layers=2, num_heads=4, num_kv_heads=2)
    model = llm.CausalLM(cfg)
    # "pretraining" (all parameters) on one sequence, LoRA fine-tuning on another
    # (LoRA adapts projections, not embeddings: pretraining must have seen the fine-tuning tokens)
    _lm_steps(model, model.parameters(), np.arange(1, 25)[None], 60, 3e-3)
    base = {n: p.numpy().copy() for n, p in model.named_parameters()}
    finetune.apply_lora(model, targets=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj",
                                        "down_proj"], r=4, alpha=8)
    total, trainable = finetune.count_parameters(model), finetune.count_parameters(model, True)
    assert trainable < 0.2 * total
    seq = np.array([[3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8]])
    losses = _lm_steps(model, finetune.trainable_parameters(model), seq, 80, 1e-2)
    assert losses[-1] < 0.15 * losses[0]  # measured: 5.43 -> 0.44
    for name, p in model.named_parameters():  # base weights untouched
        if "lora_" not in name:
            np.testing.assert_array_equal(p.numpy(), base[name.replace(".base.", ".")])
    with ax.no_grad():
        cached = llm.generate(model, seq[0, :4], max_new_tokens=6)  # KV-cache works through LoRA layers
    finetune.merge_lora(model)
    np.testing.assert_array_equal(llm.generate(model, seq[0, :4], max_new_tokens=6), cached)


# --------------------------------------------------------------------------- #
# freezing / pretrained loading
# --------------------------------------------------------------------------- #
def test_freeze_unfreeze_patterns():
    model = mlp()
    assert finetune.freeze(model) == 6
    assert finetune.trainable_parameters(model) == []
    assert finetune.unfreeze(model, r"^4\.") == 2
    assert [n for n, p in model.named_parameters() if p.requires_grad] == ["4.weight", "4.bias"]


def test_load_pretrained_with_rename_and_checks(tmp_path):
    src = mlp()
    state = {f"backbone.{k}": v.numpy() for k, v in src.state_dict().items()}
    ax.save_safetensors(state, str(tmp_path / "w.safetensors"))
    dst = nn.Sequential(nn.Linear(6, 16), nn.ReLU(), nn.Linear(16, 16), nn.ReLU(), nn.Linear(16, 3))
    report = finetune.load_pretrained(dst, str(tmp_path / "w.safetensors"), rename=lambda k: k[len("backbone."):])
    assert report == {"missing": [], "unexpected": []}
    np.testing.assert_array_equal(dst[0].weight.numpy(), src[0].weight.numpy())
    with pytest.raises(KeyError):
        finetune.load_pretrained(dst, str(tmp_path / "w.safetensors"))
    partial = finetune.load_pretrained(dst, {"0.weight": src[0].weight.numpy()}, strict=False)
    assert "4.bias" in partial["missing"]
    with pytest.raises(ValueError, match="shape"):
        finetune.load_pretrained(dst, {"0.weight": np.zeros((2, 2))}, strict=False)


# --------------------------------------------------------------------------- #
# mixed precision
# --------------------------------------------------------------------------- #
def test_grad_scaler_dynamics():
    s = amp.GradScaler(init_scale=8.0, growth_interval=2)
    p = ax.Parameter(np.ones(2, np.float32))
    p.grad = ax.tensor(np.array([np.inf, 1.0], np.float32))
    opt = ax.optim.SGD([p], lr=1.0)
    assert s.step(opt, [p]) is False
    s.update()
    assert s.get_scale() == 4.0 and np.all(p.numpy() == 1.0)
    for _ in range(2):
        p.grad = ax.tensor(np.array([4.0, 4.0], np.float32))
        assert s.step(opt, [p]) is True
        s.update()
    assert s.get_scale() == 8.0
    np.testing.assert_allclose(p.numpy(), [1 - 1 - 1, 1 - 1 - 1])  # each step: grad 4 / scale 4 = 1


def test_mixed_precision_training_matches_fp32():
    x, y = _x(128), ax.tensor(RNG.integers(0, 3, 128))
    ref = mlp()
    opt = ax.optim.Adam(ref.parameters(), lr=1e-2)
    for _ in range(60):
        loss = F.cross_entropy(ref(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    model = mlp()
    mp = amp.MixedPrecisionOptimizer(model, ax.optim.Adam, lr=1e-2)
    assert model[0].weight.dtype == np.float16 and mp.master[0].dtype == np.float32
    for _ in range(60):
        loss16 = F.cross_entropy(model(mp.cast(x)).astype(np.float32), y)
        mp.zero_grad()
        mp.backward(loss16)
        mp.step()
    assert abs(float(loss16.item()) - float(loss.item())) < 0.05
    np.testing.assert_allclose(model[0].weight.numpy().astype(np.float32), mp.master[0].numpy(), atol=1e-3)


def test_loss_scaling_rescues_underflowing_gradients():
    model = nn.Linear(4, 1, bias=False)
    model.weight.data[:] = 1.0
    x = np.full((1, 4), 1e-4, np.float32)
    # d(loss)/dw = 1e-4 * 1e-4 = 1e-8: below float16's smallest subnormal (6e-8) -> flushes to 0 without scaling
    for scale, expect_nonzero in ((1.0, False), (2.0 ** 16, True)):
        m = copy.deepcopy(model)
        mp = amp.MixedPrecisionOptimizer(m, ax.optim.SGD, lr=1e4, scaler=amp.GradScaler(init_scale=scale))
        mp.zero_grad()
        mp.backward(m(mp.cast(x)).astype(np.float32) * 1e-4)
        g = m.weight.grad.numpy()
        assert bool(np.any(g != 0)) is expect_nonzero
        mp.step()
        if expect_nonzero:
            np.testing.assert_allclose(mp.master[0].numpy(), 1.0 - 1e4 * 1e-8, rtol=0, atol=2e-7)


@pytest.mark.filterwarnings("ignore:overflow:RuntimeWarning", "ignore:invalid value:RuntimeWarning")  # on purpose
def test_mixed_precision_overflow_skips_step_and_state_roundtrip():
    model = mlp()
    mp = amp.MixedPrecisionOptimizer(model, ax.optim.SGD, lr=0.1, scaler=amp.GradScaler(init_scale=2.0 ** 24))
    before = [m.numpy().copy() for m in mp.master]
    mp.zero_grad()
    mp.backward(F.cross_entropy(model(mp.cast(_x())).astype(np.float32), ax.tensor(RNG.integers(0, 3, 8))) * 1e4)
    assert mp.step() is False and mp.skipped_steps == 1
    for b, m in zip(before, mp.master):
        np.testing.assert_array_equal(b, m.numpy())
    assert mp.scaler.get_scale() == 2.0 ** 23
    state = mp.state_dict()
    mp2 = amp.MixedPrecisionOptimizer(mlp(), ax.optim.SGD, lr=0.1)
    mp2.load_state_dict(state)
    assert mp2.scaler.get_scale() == 2.0 ** 23
    with pytest.raises(ValueError):
        amp.MixedPrecisionOptimizer(mlp(), ax.optim.SGD, dtype=np.float32, lr=0.1)
