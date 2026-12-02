"""Developer-experience API: top-level aliases, Trainer defaults, Module.save / load."""

import numpy as np
import pytest

import axyvora as ax
from axyvora.data import DataLoader, TensorDataset

R = np.random.default_rng(0)


def test_master_prompt_snippet_runs(tmp_path):
    x = R.standard_normal((256, 784)).astype(np.float32)
    y = (x[:, 0] > 0).astype(np.int64) + 2 * (x[:, 1] > 0)
    train_loader = DataLoader(TensorDataset(x, y), batch_size=64, shuffle=True)

    model = ax.Sequential(
        ax.Linear(784, 256),
        ax.ReLU(),
        ax.Linear(256, 10)
    )
    optimizer = ax.optim.Adam(model.parameters())
    trainer = ax.Trainer(
        model=model,
        optimizer=optimizer
    )
    hist = trainer.fit(train_loader, epochs=10)
    path = str(tmp_path / "model.axm")
    model.save(path)

    assert isinstance(trainer.loss_fn, ax.CrossEntropyLoss)
    assert hist.history["loss"][-1] < 0.5 * hist.history["loss"][0]
    sess = ax.load_model(path)
    assert sess.dynamic_batch and sess.inputs[0].shape == ("batch", 784)
    with ax.no_grad():
        np.testing.assert_allclose(sess.run(x[:5]), model(ax.tensor(x[:5])).numpy(), rtol=1e-5, atol=1e-5)


def test_aliases_are_the_nn_classes_and_trainer_callbacks():
    assert ax.Linear is ax.nn.Linear and ax.Conv2d is ax.nn.Conv2d and ax.MSELoss is ax.nn.MSELoss
    assert ax.Trainer is ax.train.Trainer and ax.EarlyStopping is ax.train.EarlyStopping
    with pytest.raises(AttributeError):
        ax.NotAThing  # noqa: B018


def test_default_loss_for_regression():
    x = R.standard_normal((64, 3)).astype(np.float32)
    y = (x @ np.array([1.0, -2.0, 0.5], np.float32))[:, None]
    model = ax.Sequential(ax.Linear(3, 1))
    trainer = ax.Trainer(model=model, optimizer=ax.optim.Adam(model.parameters(), lr=0.05), verbose=0)
    trainer.fit((x, y), epochs=30, batch_size=16)
    assert isinstance(trainer.loss_fn, ax.MSELoss)
    np.testing.assert_allclose(model[0].weight.numpy().ravel(), [1.0, -2.0, 0.5], atol=0.05)


def test_save_load_formats_and_input_inference(tmp_path):
    model = ax.Sequential(ax.Conv2d(1, 4, 3), ax.ReLU(), ax.Flatten(), ax.Linear(4 * 4 * 4, 2))
    with pytest.raises(ValueError, match="call the model once"):
        model.save(str(tmp_path / "m.axm"))
    x = R.standard_normal((3, 1, 6, 6)).astype(np.float32)
    with ax.no_grad():
        ref = model(ax.tensor(x)).numpy()  # records the input signature
    model.save(str(tmp_path / "m.axm"))
    model.save(str(tmp_path / "m.onnx"))
    np.testing.assert_allclose(ax.load_model(str(tmp_path / "m.axm")).run(x), ref, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(ax.load_model(str(tmp_path / "m.onnx")).run(x), ref, rtol=1e-5, atol=1e-5)
    for name in ("w.safetensors", "w.axs"):
        model.save(str(tmp_path / name))
        fresh = ax.Sequential(ax.Conv2d(1, 4, 3), ax.ReLU(), ax.Flatten(), ax.Linear(4 * 4 * 4, 2))
        fresh.load(str(tmp_path / name))
        with ax.no_grad():
            np.testing.assert_allclose(fresh(ax.tensor(x)).numpy(), ref, rtol=1e-6, atol=1e-6)
    with pytest.raises(ValueError, match="inference graph"):
        model.load(str(tmp_path / "m.axm"))
    linear_first = ax.Sequential(ax.Linear(5, 2))
    linear_first.save(str(tmp_path / "lin.axm"))  # shape from the first Linear
    assert ax.load_model(str(tmp_path / "lin.axm")).inputs[0].shape == ("batch", 5)
