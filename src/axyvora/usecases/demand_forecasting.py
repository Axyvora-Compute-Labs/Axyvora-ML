"""Retail demand forecasting for replenishment: a global forecaster that has to earn its place.

The situation: a retailer forecasts daily unit sales for its SKUs 14 days ahead and orders stock
from those forecasts (lead time 2 days, daily review). Better forecasts are only worth something if
they let the stores hold less stock for the same service level. The pipeline:

1. **Data.** Daily sales for 40 SKUs: weekly profile (weekend peaks), yearly seasonality, trend,
   promotions (multi-day runs with 1.5-2.5x uplift), a year-end ramp, and over-dispersed
   (negative binomial) counts, from slow movers to fast sellers. Time-ordered splits: train on the
   first part of the history, calibrate intervals on the next weeks, test on the last ones.
2. **Baselines.** Seasonal naive (same weekday last week), the same weekday averaged over the last
   four weeks (a standard retail baseline, and the strongest one here), and damped-trend
   Holt-Winters per SKU.
3. **Model.** One global N-BEATS for all SKUs (per-window normalisation), trained on sliding windows
   with early stopping on the validation weeks.
4. **Evaluation.** Rolling-origin backtests per SKU (``ax.timeseries.backtest``): MASE and sMAPE.
5. **Uncertainty.** 80% prediction intervals from validation residuals; coverage checked on test.
6. **Decision.** A replenishment simulation (order-up-to policy, lead time 2, daily review, safety
   stock for a 90% cycle service level from each method's own validation errors over the
   protection period): fill rate and average stock, model vs the baselines.
7. **Ship.** Export with a dynamic batch, parity check, and ``ax.accel.optimize(..., "auto")`` to pick
   the fastest backend for the nightly batch forecast of every SKU.

Run: ``python -m axyvora.usecases.demand_forecasting [--quick]``, or in Python
``axyvora.usecases.run("demand_forecasting", quick=True)``. Every number it prints is measured.
"""

from __future__ import annotations

import os
from typing import Any, Optional

import numpy as np

import axyvora as ax
from axyvora import timeseries as ts
from axyvora.usecases import Report, batch_latency, main, parity, workdir_for

INPUT, HORIZON, SEASON = 56, 14, 7
LEAD_TIME = 2
PROTECTION = LEAD_TIME + 1  # days an order must cover: lead time + one review period
SERVICE = 0.90  # target cycle service level of the replenishment policy


def generate(n_skus: int, n_days: int, seed: int) -> dict:
    """Daily unit sales ``(n_skus, n_days)`` and the promotion calendar."""
    rng = np.random.default_rng(seed)
    t = np.arange(n_days)
    weekly_shape = np.array([0.88, 0.84, 0.9, 0.96, 1.08, 1.32, 1.22])
    base = rng.lognormal(2.6, 0.9, n_skus)  # mean units/day: slow movers to fast sellers
    amp = rng.uniform(0.4, 1.4, n_skus)[:, None]
    weekly = 1 + amp * (weekly_shape[t % 7][None, :] - 1)
    yearly = 1 + rng.uniform(0.05, 0.3, n_skus)[:, None] * np.sin(2 * np.pi * t[None, :] / 365.25
                                                                   + rng.uniform(0, 2 * np.pi, n_skus)[:, None])
    trend = 1 + rng.uniform(-0.15, 0.35, n_skus)[:, None] * t[None, :] / 365.25
    ramp = 1 + 0.35 * np.clip(((t % 365) - 320) / 40, 0, 1)[None, :]  # year-end season
    promo = np.zeros((n_skus, n_days))
    for s in range(n_skus):
        start = 0
        while True:
            start += int(rng.integers(20, 60))
            if start >= n_days:
                break
            promo[s, start:start + int(rng.integers(3, 8))] = rng.uniform(0.5, 1.5)
    lam = base[:, None] * weekly * yearly * np.maximum(trend, 0.3) * ramp * (1 + promo)
    r = 8.0  # negative binomial dispersion: var = lam + lam^2 / r
    sales = rng.negative_binomial(r, r / (r + lam)).astype(np.float64)
    return {"sales": sales, "promo": promo > 0}


def _windows(series: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    xs, ys = zip(*(ts.make_windows(s, INPUT, HORIZON, stride=1) for s in series))
    return np.concatenate(xs).astype(np.float32), np.concatenate(ys).astype(np.float32)


def train_global(train: np.ndarray, val: np.ndarray, quick: bool, seed: int = 0) -> tuple[Any, int]:
    """One N-BEATS for every SKU, trained on sliding windows of ``train``, with early stopping on the
    loss over the windows of ``val`` (it starts to overfit after a few hundred steps on this data).
    Returns the model with the best validation weights and the step they come from."""
    x, y = _windows(train)
    xv, yv = _windows(val)
    ax.manual_seed(seed)
    model = ts.NBeats(INPUT, HORIZON, n_blocks=3, width=128, layers=3, normalize=True)
    opt = ax.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    rng = np.random.default_rng(seed)
    scale = y.mean(axis=1, keepdims=True) + 1.0  # scale-free loss: every SKU counts, whatever its volume
    scale_v = ax.tensor(yv.mean(axis=1, keepdims=True) + 1.0)

    def val_loss() -> float:
        model.eval()
        with ax.no_grad():
            out = float((((model(ax.tensor(xv)) - ax.tensor(yv)) / scale_v).abs()).mean().item())
        model.train()
        return out

    every, patience, max_steps = 100, 5, 1500 if quick else 4000
    best, best_step, bad = val_loss(), 0, 0
    best_state = {k: np.array(v.numpy()) for k, v in model.state_dict().items()}
    model.train()
    for step in range(1, max_steps + 1):
        idx = rng.integers(0, len(x), 256)
        loss = (((model(ax.tensor(x[idx])) - ax.tensor(y[idx])) / ax.tensor(scale[idx])).abs()).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % every == 0:
            v = val_loss()
            if v < best:
                best, best_step, bad = v, step, 0
                best_state = {k: np.array(t.numpy()) for k, t in model.state_dict().items()}
            else:
                bad += 1
                if bad >= patience:
                    break
    model.load_state_dict(best_state)
    return model.eval(), best_step


def forecast_fn(model: Any):
    def f(history: np.ndarray) -> np.ndarray:
        with ax.no_grad():
            return np.maximum(model(ax.tensor(history[-INPUT:][None].astype(np.float32))).numpy()[0], 0.0)

    return f


def holt_winters_fn(history: np.ndarray) -> np.ndarray:
    hw = ts.HoltWinters(season=SEASON, grid=5, damped=True).fit(history[-4 * INPUT:])
    return np.maximum(hw.forecast(HORIZON), 0.0)


def naive_fn(history: np.ndarray) -> np.ndarray:
    return ts.seasonal_naive_forecast(history, HORIZON, SEASON)


def weekday_mean_fn(history: np.ndarray) -> np.ndarray:
    return ts.seasonal_mean_forecast(history, HORIZON, SEASON, cycles=4)


def residual_quantiles(fn: Any, series: np.ndarray, cut_from: int, cut_to: int, q: tuple) -> np.ndarray:
    """Per-step quantiles of (actual - forecast) / level over forecast origins in [cut_from, cut_to)."""
    errs = []
    for s in series:
        for cut in range(cut_from, cut_to - HORIZON + 1, 3):
            hist = s[:cut]
            level = hist[-INPUT:].mean() + 1.0
            errs.append((s[cut:cut + HORIZON] - fn(hist)) / level)
    return np.quantile(np.array(errs), q, axis=0)


def safety_factor(fn: Any, series: np.ndarray, cut_from: int, cut_to: int) -> float:
    """The ``SERVICE`` quantile of (demand - forecast) summed over the protection period, per unit of
    level, from forecast origins in [cut_from, cut_to): each method's own safety stock."""
    errs = []
    for s in series:
        for cut in range(cut_from, cut_to - PROTECTION + 1, 2):
            hist = s[:cut]
            errs.append((s[cut:cut + PROTECTION].sum() - fn(hist)[:PROTECTION].sum()) / (hist[-INPUT:].mean() + 1.0))
    return float(np.quantile(errs, SERVICE))


def simulate(fn: Any, series: np.ndarray, start: int, end: int, safety: float) -> dict:
    """Order-up-to replenishment over days [start, end): fill rate and average stock on hand."""
    sold = demand = stock_days = 0.0
    for s in series:
        on_hand = float(s[start - 7:start].mean() * (LEAD_TIME + 2))
        pipeline = [0.0] * LEAD_TIME
        for d in range(start, end):
            on_hand += pipeline.pop(0)
            want = s[d]
            sales = min(on_hand, want)
            on_hand -= sales
            sold, demand, stock_days = sold + sales, demand + want, stock_days + on_hand
            hist = s[:d + 1]
            f = fn(hist)
            level = hist[-INPUT:].mean() + 1.0
            cover = f[:PROTECTION].sum() + level * safety  # forecast over the protection period + safety stock
            order = max(0.0, cover - on_hand - sum(pipeline))
            pipeline.append(order)
    n = series.shape[0] * (end - start)
    return {"fill_rate": sold / max(demand, 1.0), "avg_stock": stock_days / n}


def run(quick: bool = False, workdir: Optional[str] = None) -> Report:
    rep = Report("demand_forecasting", "Retail demand forecasting for replenishment", quick)
    rep.describe(
        intended_use="Daily demand forecasts 14 days ahead per product, with 80% intervals, that drive "
                     "replenishment orders.",
        users="Supply-chain and inventory planners.",
        out_of_scope="Products with less history than the model's input window, new launches and promotions "
                     "unlike those in training; financial reporting.",
        data="Synthetic daily sales from axyvora.usecases.demand_forecasting.generate (weekly and yearly "
             "seasonality, trends, promotions, noise), split by time.",
        limitations="The data are synthetic. The intervals are calibrated on validation residuals and widen only "
                    "as much as those did; re-check coverage on your own data.")
    work = workdir_for("demand", workdir)
    n_skus, n_days = (24, 600) if quick else (40, 900)
    with rep.timed("generate"):
        data = generate(n_skus, n_days, seed=rep.seed("sales", 3))
    sales = data["sales"]
    test_days = 70 if quick else 112
    val_days = 56
    test_start = n_days - test_days
    val_start = test_start - val_days
    rep.metric("skus", n_skus)
    rep.metric("days", n_days)
    rep.metric("mean_units_per_day", sales.mean())

    with rep.timed("train"):  # early stopping on the validation weeks (also used for intervals below)
        model, best_step = train_global(sales[:, :val_start], sales[:, val_start - INPUT:test_start], quick,
                                        seed=rep.seed("training", 0))
    rep.metric("train_steps_kept", best_step)
    model_fn = forecast_fn(model)

    # -- rolling-origin backtests on the test period (each forecast sees only its past)
    n_windows = test_days // HORIZON
    results = {}
    with rep.timed("backtest"):
        for name, fn in (("model", model_fn), ("seasonal_naive", naive_fn), ("weekday_mean", weekday_mean_fn),
                         ("holt_winters", holt_winters_fn)):
            reports = [ts.backtest(fn, s, INPUT, HORIZON, n_windows=n_windows, season=SEASON) for s in sales]
            results[name] = {k: float(np.mean([r.metrics[k] for r in reports])) for k in ("mase", "smape")}
    for name, m in results.items():
        rep.metric(f"{name}_mase", m["mase"])
        rep.metric(f"{name}_smape", m["smape"])

    # -- 80% intervals from validation residuals, coverage on test
    q = residual_quantiles(model_fn, sales, val_start, test_start, (0.1, 0.9))
    inside = total = 0
    for s in sales:
        for cut in range(test_start, n_days - HORIZON + 1, HORIZON):
            hist = s[:cut]
            level = hist[-INPUT:].mean() + 1.0
            f = model_fn(hist)
            lo, hi = f + level * q[0], f + level * q[1]
            truth = s[cut:cut + HORIZON]
            inside += int(np.sum((truth >= lo) & (truth <= hi)))
            total += truth.size
    rep.metric("interval80_coverage", inside / total)

    # -- replenishment: same policy and service target, each method's own safety stock
    sims = {}
    with rep.timed("simulate"):
        for name, fn in (("model", model_fn), ("seasonal_naive", naive_fn), ("weekday_mean", weekday_mean_fn)):
            sims[name] = simulate(fn, sales, test_start, n_days, safety_factor(fn, sales, val_start, test_start))
    for name, sim in sims.items():
        rep.metric(f"fill_rate_{name}", sim["fill_rate"])
        rep.metric(f"avg_stock_{name}", sim["avg_stock"])
    for name in ("seasonal_naive", "weekday_mean"):
        rep.metric(f"stock_reduction_vs_{name}", 1 - sims["model"]["avg_stock"] / sims[name]["avg_stock"])

    # -- ship: export, parity, and the fastest backend for the nightly batch forecast
    batch = sales[:, -INPUT:].astype(np.float32)
    path = os.path.join(work, "demand.axm")
    with rep.timed("export"):
        ax.export(model, (batch[:1],), path, dynamic_batch=True, input_names=["history"],
                  output_names=["forecast"], metadata={"input_len": INPUT, "horizon": HORIZON,
                                                       "interval80_residual_quantiles": q.tolist()})
    session = ax.load_model(path)
    max_diff = parity(session, model, (batch,))
    rep.metric("export_parity_max_abs", max_diff)
    rep.artifact(path, "model (.axm)")
    rep.audit(path)
    lat = batch_latency(session, (batch,), repeats=50 if quick else 200)
    rep.metric("session_batch_p50_ms", lat["p50_ms"])
    with rep.timed("accel_auto"):
        best = ax.accel.optimize(model, "auto", example_inputs=batch)
    rep.metric("fastest_backend", best.backend)
    times = {c["backend"]: c.get("p50_ms") for c in best.candidates}
    rep.metric("fastest_backend_p50_ms", times[best.backend])
    if times.get("eager"):
        rep.metric("fastest_vs_eager_speedup", times["eager"] / times[best.backend])
    rep.note("backends measured by accel auto (p50 ms): " + ", ".join(
        f"{k} {v:.3f}" if v is not None else f"{k} failed" for k, v in times.items()))

    # -- gates
    m = rep.metrics
    baselines = {k: m[f"{k}_mase"] for k in ("seasonal_naive", "weekday_mean", "holt_winters")}
    strongest = min(baselines, key=baselines.get)
    rep.gate("beats every baseline", m["model_mase"] < baselines[strongest],
             f"MASE {m['model_mase']:.3f} vs best baseline ({strongest}) {baselines[strongest]:.3f}: "
             f"{100 * (1 - m['model_mase'] / baselines[strongest]):.1f}% lower")
    rep.gate("calibrated intervals", 0.70 <= m["interval80_coverage"] <= 0.90,
             f"80% interval covers {100 * m['interval80_coverage']:.1f}% of test days (need 70-90%)")
    for name in ("seasonal_naive", "weekday_mean"):
        rep.gate(f"less stock than {name.replace('_', ' ')} at the same service",
                 m["fill_rate_model"] >= m[f"fill_rate_{name}"] - 0.005 and m[f"stock_reduction_vs_{name}"] > 0,
                 f"fill rate {m['fill_rate_model']:.4f} vs {m[f'fill_rate_{name}']:.4f} (need >= -0.5 pt); "
                 f"average stock {100 * m[f'stock_reduction_vs_{name}']:.1f}% lower")
    rep.gate("export parity", max_diff <= 1e-4, f"max |exported - eager| = {max_diff:.2e}")
    rep.gate("accel picked an accurate backend", best.accuracy is not None and best.accuracy["ok"],
             f"{best.backend}: max relative error {best.accuracy['max_rel']:.1e}" if best.accuracy else "no check")
    return rep


if __name__ == "__main__":
    main(run)
