# HFT toolkit: from order-book data to a risk-checked decision loop

`axyvora.hft` collects the pieces a trading team needs to take a model from tick data to a live
loop, and to keep the research honest on the way:

| Step | API | What it guards against |
|---|---|---|
| Book | `OrderBook`, `MarketData`, `simulate` | float price keys, crossed books; a synthetic market with a known signal for tests |
| Features | `mid`, `microprice`, `spread`, `imbalance`, `order_flow_imbalance`, `feature_matrix` | look-ahead: every feature at row t uses rows up to t only |
| Labels | `forward_return`, `direction_labels` | rows whose future is unknown are marked invalid, not filled |
| Validation | `purged_splits` | leakage through overlapping labels: purge plus embargo, walk-forward |
| Backtest | `backtest` | free trading: pays the spread, fees and a decision latency on every trade |
| Inference | `FastPredictor`, `measure_latency` | allocation per call; reports p50, p99 and p99.9, not just the mean |
| Risk | `RiskLimits`, `RiskGate` | oversized orders, position limits, order-rate limits, drawdown kill switch |

```mermaid
flowchart LR
    subgraph research["Research (offline)"]
        md["MarketData<br/>L2 snapshots"] --> feat["feature_matrix<br/>causal"]
        md --> lab["direction_labels<br/>horizon h"]
        feat --> cv["purged_splits<br/>walk-forward"]
        lab --> cv
        cv --> model["model<br/>small MLP"]
        model --> bt["backtest<br/>spread, fees, latency"]
    end
    subgraph live["Live (online)"]
        tick["market update"] --> f2["features"]
        f2 --> fast["FastPredictor<br/>preallocated"]
        fast --> gate{"RiskGate"}
        gate -- "ok" --> gw["order gateway"]
        gate -- "reject" --> log["rejections"]
    end
    model -- ".axm" --> fast
    model -- "axyvora firmware build" --> c["C99<br/>for the tightest loops"]
```

## Quick start

```python
import numpy as np
import axyvora as ax

md = ax.hft.simulate(20_000, seed=0)                  # synthetic L2 data; use your own MarketData
x, names = ax.hft.feature_matrix(md)
labels, valid = ax.hft.direction_labels(ax.hft.mid(md), horizon=10)

for train_idx, test_idx in ax.hft.purged_splits(len(x), n_splits=4, horizon=10):
    assert train_idx.max() + 10 < test_idx.min()      # no training row's label overlaps the test block

signal = x[:, names.index("imbalance_l1")]            # the simplest signal: book imbalance
result = ax.hft.backtest(signal, md, latency=1, threshold=0.5, exit_threshold=0.0)
print(result.summary())

gate = ax.hft.RiskGate(ax.hft.RiskLimits(max_position=5, max_order_size=1, max_orders_per_second=100))
ok, reason = gate.check(+1)
```

`axyvora init my-desk --template hft` writes a full project: walk-forward research with a neural
model, an export, a live replay loop through `FastPredictor` and `RiskGate`, and tests that check
the features are causal, that the model beats the baseline on data with a signal and finds nothing on
data without one.

```bash
axyvora hft demo                       # simulate, correlate every feature with the future, backtest
axyvora hft latency model.axm          # FastPredictor vs InferenceSession, p50/p99/p99.9 per call
axyvora suite doctor hft               # check this machine has what the suite uses
```

## The synthetic market

`simulate` draws a latent order-flow pressure `z` (an AR(1) process). It tilts the sizes at the best
bid and ask, so the book imbalance reveals it, and the probability that the mid moves up or down
on the next event. `signal` sets how strongly. With `signal=0` the mid is an exact random walk that no
model can predict: spreads of 1 or 3 ticks are placed symmetrically around the mid, so a change in the
spread never moves it. Use that null case. A pipeline that finds a directional edge there is leaking
information.

Measure direction, not plain accuracy. The spread and volatility predict *whether* the mid moves, so a
model can beat the majority class without knowing which way the price will go. The template therefore
reports `direction_accuracy`: on rows where the mid moved, how often the model called the direction
right (chance is 0.5).

Measured over six seeds, 20,000 snapshots each:

| | `signal=0.6` | `signal=0` |
|---|---|---|
| correlation of level-1 imbalance with the 10-step forward move | +0.35 to +0.39 | within ±0.03 |
| template model, directional accuracy out of sample | 0.64 to 0.66 | 0.49 to 0.52 |

Even so, the template's backtest is about breakeven after paying the spread (PnL +0.05, maximum
drawdown 0.57 on the held-out 30%). Trading the raw imbalance at every crossing loses clearly.
Hysteresis (`exit_threshold`) and a higher entry threshold cut the trading but do not create profit.
Predicting direction and making money after costs are different problems. These are properties of the
simulator, not of any real market.

## Backtest model

- At step t the target position is `sign(signal[t]) * size` when `|signal[t]| > threshold`.
  Otherwise the position goes flat, or, with `exit_threshold`, it is held while the signal in the
  position's direction stays at or above `exit_threshold`.
- The order reaches the market `latency` steps later and fills at that step's best ask (buy) or best
  bid (sell), paying `fee_per_unit` and `fee_bps`.
- Positions are marked to the mid. `stats` has `total_pnl`, `sharpe_per_step` (pass
  `periods_per_year` for an annualised figure), `max_drawdown`, `hit_rate` and `time_in_market`.
- Fills are assumed at the touch for any size, with no queue position and no market impact. Treat
  the PnL as an upper bound and keep sizes small relative to the displayed depth.

## Latency

`FastPredictor` lowers an exported MLP (`Linear` layers and activations) to float32 matrices and
preallocated buffers. Each call runs `np.dot(..., out=...)` and in-place activations, with no
allocation except for GELU. Measured on an Apple-silicon laptop for a 10 → 32 → 3 MLP, it ran at a
4.4 µs p50 against 9.8 µs for `InferenceSession` (`axyvora hft latency`). Python overhead dominates
at that size. When microseconds matter, `axyvora firmware build model.axm --target host` emits the
same model as C99. The generated test reported 0.2 to 0.6 µs per call on the same machine. Measure
on your production host: these figures depend on the CPU, the BLAS and the load.

## Limits

- `OrderBook` is a pure-Python price-level book: fine for research and replay, not for a
  feed handler at millions of messages per second.
- `backtest` is event-driven over snapshots. It does not simulate queue position, partial fills,
  hidden liquidity or latency jitter.
- Nothing here is investment advice, and synthetic results say nothing about real markets.
