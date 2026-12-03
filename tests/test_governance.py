"""Milestone 7: text / weight watermarks, lineage records, energy and carbon accounting."""

import numpy as np
import pytest

import axyvora as ax
import axyvora.nn as nn
from axyvora import energy
from axyvora import watermark as W
from axyvora.data import datasets
from axyvora.llm import CausalLM, LLMConfig, generate


@pytest.fixture(scope="module")
def lm():
    ax.manual_seed(0)
    m = CausalLM(LLMConfig(arch="llama", vocab_size=500, hidden_size=64, intermediate_size=128, num_layers=2,
                           num_heads=4, num_kv_heads=2, max_position_embeddings=512))
    for p in m.parameters():
        p.data *= 3
    return m


def test_text_watermark_detects_only_with_the_key(lm):
    wm = W.TextWatermark(500, key="k1", gamma=0.25, delta=2.0)
    prompt = np.array([1, 2, 3])
    marked = generate(lm, prompt, max_new_tokens=150, do_sample=True, seed=0, eos_token_id=None,
                      logits_processors=[wm])
    plain = generate(lm, prompt, max_new_tokens=150, do_sample=True, seed=0, eos_token_id=None)
    d = wm.detect(marked[3:], prefix_token=3)
    assert d["watermarked"] and d["z_score"] > 8 and d["p_value"] < 1e-12
    assert not wm.detect(plain[3:], prefix_token=3)["watermarked"]
    assert not W.TextWatermark(500, key="other").detect(marked[3:], prefix_token=3)["watermarked"]
    assert wm.green_list(7).sum() == 125 and np.array_equal(wm.green_list(7), W.TextWatermark(500, "k1").green_list(7))


def test_text_watermark_statistics_are_calibrated():
    wm = W.TextWatermark(1000, key="x", gamma=0.5)
    rng = np.random.default_rng(0)
    zs = [wm.detect(rng.integers(0, 1000, 200))["z_score"] for _ in range(300)]
    assert abs(np.mean(zs)) < 0.2 and 0.8 < np.std(zs) < 1.2  # ~N(0, 1) for unwatermarked text
    assert wm.detect([])["tokens"] == 0


def test_weight_watermark_embeds_bits_without_hurting_accuracy():
    x, y = datasets.make_digits(1500, seed=0)
    x, y = x.reshape(len(x), -1).astype(np.float32), y.astype(np.int64)

    def train(with_wm):
        ax.manual_seed(0)
        model = nn.Sequential(nn.Linear(256, 64), nn.ReLU(), nn.Linear(64, 10))
        bits = np.random.default_rng(1).integers(0, 2, 32)
        ww = W.WeightWatermark(model[0].weight, bits, key=7, strength=0.1)
        opt = ax.optim.Adam(model.parameters(), lr=1e-3)
        for _ in range(12):
            for s in range(0, 1200, 64):
                loss = nn.functional.cross_entropy(model(ax.tensor(x[s:s + 64])), ax.tensor(y[s:s + 64]))
                if with_wm:
                    loss = loss + ww.loss()
                opt.zero_grad()
                loss.backward()
                opt.step()
        acc = float((model(ax.tensor(x[1200:])).numpy().argmax(1) == y[1200:]).mean())
        return ww, acc

    ww, acc = train(True)
    ww_plain, acc_plain = train(False)
    assert ww.bit_error_rate() == 0.0 and ww_plain.bit_error_rate() > 0.25
    assert acc > acc_plain - 0.05
    other = W.WeightWatermark(ww.weight, ww.bits, key=8)  # wrong key: random bits
    assert other.bit_error_rate() > 0.2


def test_lineage_records_sign_verify_and_chain(tmp_path):
    ax.manual_seed(0)
    base = nn.Linear(4, 2)
    x = np.arange(12.0).reshape(3, 4)
    r0 = W.LineageRecord.create(base, datasets={"train": x}, params={"lr": 0.1}, metrics={"acc": 0.9}).sign("s3cret")
    tuned = nn.Linear(4, 2)
    tuned.load_state_dict(base.state_dict())
    with ax.no_grad():
        tuned.weight.data += 0.01
    r1 = W.LineageRecord.create(tuned, params={"lr": 0.01}, parent=r0).sign("s3cret")
    path = str(tmp_path / "r1.json")
    r1.save(path)
    loaded = W.LineageRecord.load(path)
    assert loaded.verify("s3cret", tuned) and not loaded.verify("wrong") and not loaded.verify("s3cret", base)
    assert W.lineage_chain([r0, loaded], key="s3cret")
    assert r0.datasets["train"] == W.fingerprint_array(x) != W.fingerprint_array(x + 1)
    loaded.metrics["acc"] = 1.0  # tampering breaks the signature
    assert not loaded.verify("s3cret")
    assert not W.lineage_chain([r1, r0])
    assert W.fingerprint_model(base) != W.fingerprint_model(tuned)


def test_energy_tracker_reports_method_and_carbon():
    with energy.track(carbon_intensity=200.0, watts_per_core=10.0) as t:
        a = np.random.default_rng(0).random((400, 400))
        for _ in range(20):
            a = np.tanh(a @ a / 400)
    rep = t.report()
    assert rep["duration_s"] > 0 and rep["method"] in ("estimate", "rapl", "rapl+nvml", "nvml+estimate", "nvml")
    assert rep["energy_j"] > 0 and rep["co2e_kg"] == pytest.approx(rep["energy_kwh"] * 0.2)
    if rep["method"] == "estimate":
        assert not rep["measured"] and rep["energy_j"] == pytest.approx(rep["cpu_seconds"] * 10.0)
    assert set(energy.available_sources()) == {"rapl", "nvml"}
    none = energy.EnergyTracker(sources=[]).start().stop()
    assert none.method == "none" and none.energy_j == 0


def test_energy_callback_logs_per_epoch():
    cb = energy.EnergyCallback()
    m = nn.Linear(4, 1)
    rng = np.random.default_rng(0)
    trainer = ax.Trainer(m, ax.optim.SGD(m.parameters(), lr=0.1), nn.MSELoss(), callbacks=[cb], verbose=0)
    trainer.fit((rng.random((64, 4)).astype(np.float32), rng.random((64, 1)).astype(np.float32)), epochs=3)
    hist = trainer.history.history
    assert len(hist["energy_kwh"]) == 3 and all(e >= 0 for e in hist["energy_kwh"])
    assert cb.total["energy_kwh"] == pytest.approx(sum(hist["energy_kwh"]))
