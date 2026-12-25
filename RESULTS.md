# MIDAS v0.3 · Measured results

**Decision** — Keep MIDAS in paper research. The ensemble opened only two BTC positions and five gold positions over the four test quarters. That is too little evidence for a trading claim. The GPU budget remains untouched. A later GPU run is useful for compatibility and timing, with no demonstrated expectation of greater profitability.

[Interactive 2025 comparison](results/walk/comparison.html) · [August 2024 trial](results/trial/comparison.html) · [Full metrics CSV](results/walk/comparison.csv) · [Trade history](results/walk/trades.csv)

## Forward results from January through December 2025

Each quarter used weights fitted without that quarter's observations. Each result pools four disjoint test windows for one instrument. Totals are returns on separate hypothetical accounts. No account traded both instruments.

| Market | Model | Accuracy | Balanced | Coverage | Trades | Net return | Intratrade max drawdown |
|---|---|---:|---:|---:|---:|---:|---:|
| BTCUSDT | SCOUT | 56.11% | 38.49% | 45.40% | 3 | +2.24% | −1.83% |
| BTCUSDT | ORACLE | 55.37% | 38.19% | 44.63% | 1 | −0.05% | −0.61% |
| BTCUSDT | PROPHET | 56.14% | 39.17% | 46.48% | 4 | −0.57% | −1.59% |
| BTCUSDT | MIDAS | 55.96% | 39.19% | 47.57% | 2 | +1.01% | −1.65% |
| XAUUSD | SCOUT | 40.50% | 36.20% | 2.82% | 130 | −9.42% | −10.64% |
| XAUUSD | ORACLE | 40.33% | 35.06% | 0.21% | 10 | −3.78% | −4.10% |
| XAUUSD | PROPHET | 39.82% | 35.85% | 0.26% | 18 | −1.38% | −2.46% |
| XAUUSD | MIDAS | 40.29% | 34.50% | 0.07% | 5 | −0.02% | −1.48% |

**Classification.** The majority class chosen on each fit period scored 54.62% for BTC and 40.80% for gold. MIDAS beat the former by 1.34 percentage points and trailed the latter by 0.50 points. Accuracy uses every eligible prediction including those later rejected by the confidence filter. Balanced accuracy averages recall over present classes.

**Abstention.** Of 35,020 BTC decisions, MIDAS rejected 18,361 and called 16,657 WAIT at or above 55% confidence. Only two passed as directional signals. Of 14,499 gold decisions, it rejected 14,489. Ten were directional, of which five could open nonoverlapping positions. All five occurred in the last quarter. Low activity dominates the outcome. No minimum number of signals was forced.

**Costs.** BTC MIDAS returned +1.46% gross, +1.01% at 22 basis points per completed position and +0.57% at double cost. Gold MIDAS returned +0.23% gross, −0.02% at 5 basis points and −0.27% at double cost. The gross and double-cost scenarios keep the trades unchanged. The fixed diagnostic that removes only the confidence cutoff produced 1,197 BTC trades and a −92.40% return and 2,991 gold trades and a −65.61% return. This illustrates how turnover can consume capital.

**Baselines.** Cash returned 0% on both. BTC buy-and-hold returned −6.60% over the common fill window. The high-turnover EMA 9/50 rule lost 99.97% on BTC and 73.41% on gold. It reopens a new one-hour position after each eligible holding period and pays costs each time. This is a demanding turnover comparison, not a buy-and-hold EMA crossover portfolio. Gold lacks a modeled long-term financing series, so no long-term gold holding result is claimed.

**Calibration.** Temperature scaling on the prior month reduced pooled ten-bin top-score expected calibration error for BTC MIDAS from 1.25% to 0.76%. For gold it increased from 2.10% to 2.36%. Temperature scaling can hurt in changing markets. The report includes raw and scaled Brier scores, reliability points and accuracy among accepted predictions. All reported probabilities remain estimates.

### MIDAS by decision-time regime

| Instrument | Regime | Decisions | Accuracy | Closed trades |
|---|---|---:|---:|---:|
| BTCUSDT | Bullish | 3,714 | 57.73% | 0 |
| BTCUSDT | Bearish | 3,021 | 52.63% | 0 |
| BTCUSDT | Sideways | 19,283 | 61.54% | 0 |
| BTCUSDT | High volatility | 9,002 | 44.38% | 2 |
| XAUUSD | Bullish | 2,701 | 40.28% | 0 |
| XAUUSD | Bearish | 1,136 | 40.66% | 2 |
| XAUUSD | Sideways | 6,977 | 39.87% | 1 |
| XAUUSD | High volatility | 3,685 | 40.98% | 2 |

For the default 15-minute base, realized volatility is the square root of the sum of the last 48 squared log returns. Above the lagged 75th percentile of the previous 1,920 readings, the bar is high volatility. Otherwise, trailing log movement divided by that volatility above +1 is bullish, below −1 bearish and the remainder sideways. These are causal labels for market conditions. They do not identify entire bull or bear cycles. Windows count observed complete bars and may span normal closures.

## Trial and size comparison

Before the quarterly run, one small real-data trial fitted through April 2024, validated in May, trained the stack in June, calibrated in July and tested in August. The two sets of observed test decisions were 2,971 BTC and 1,232 gold. BTC SCOUT lost 2.41% in ten trades with a 13.56% intratrade drawdown. The other BTC models and all gold models were flat with no trades. The trial dashboard separates the test observations from validation-only size checks.

| Component | Sizes tested | BTC validation loss | Gold validation loss |
|---|---|---:|---:|
| SCOUT | 30 / 60 boosting rounds | 1.0178 / 1.0106 | 1.0913 / 1.1033 |
| ORACLE | 16 / 32 hidden units | 1.0735 / 1.0282 | 1.1118 / 1.0916 |
| PROPHET | 16 / 32 hidden units | 1.0344 / 1.0181 | 1.1400 / 1.0985 |

The larger neural variants had lower one-epoch validation losses. A single short comparison gives limited evidence of a durable improvement. The prespecified main configuration remained at width 16, boosting depth 3 and 60 rounds. The main neural fits ran for up to three epochs with best-validation checkpoints. No quarter's holdout scores were used to change the configuration or select a threshold.

## Data integrity

| Series | 2024 observed minutes | 2025 observed minutes | Two-year total |
|---|---:|---:|---:|
| Binance BTCUSDT spot | 527,040 | 525,600 | 1,052,640 |
| Dukascopy XAUUSD BID | 355,892 | 354,415 | 710,307 |

The data span the UTC interval from January 1, 2024 inclusive to January 1, 2026 exclusive. Binance archives matched provider checksums. Stored partitions have local SHA-256 manifests. The validation checks UTC order, duplicate minutes, valid OHLC ranges, volume, monthly bounds and coverage. Gold has 11,433 absent minutes against a Sunday through Friday 18:00–17:00 New York template. This includes holiday closures, early closes and potential sparse quotes. The template is a diagnostic approximation. The Dukascopy client filters zero-volume flats. No absent prices were invented.

- All 17,544 complete BTC hourly aggregations matched Binance hourly OHLC.
- Of 11,851 provider gold hours, 11,758 had 60 valid one-minute bars. Among those 11,758 hours, 44 showed a different open or close in the provider's hourly feed. The largest difference was $7.27.
- For the 44 disputed hours, 473,524 bid ticks reproduced all 2,640 minute candles exactly. The minute source was retained unchanged. This checks consistency among representations from the same provider. It does not verify executable prices at an independent broker.
- The full archive contains [hourly BTC comparisons](data/hourly/BTCUSDT/comparison.csv), [hourly gold comparisons](data/hourly/XAUUSD/comparison.csv) and [gold tick checks](data/hourly/XAUUSD/tick_audit.csv).

## Evaluation protocol and limits

The v0.2 experiment remains in legacy. Its BTC test dates never reappear as v0.3 test dates. The 2025 folds expand chronologically. For example, Q1 uses fit history through September 2024, validation in October, logistic stacking in November and scalar temperature fitting in December. The split advances by three months per fold. Past test data may enter later training when it is historically available. Each test observation is scored once in the pooled account. Scalers are fitted on training features only. All labels ending at or beyond the next boundary are excluded.

Indicators use completed 15-minute, hourly and four-hour candles. SCOUT takes the latest row, ORACLE and PROPHET use eight consecutive rows, and MIDAS stacks their nine class scores. The feature count is 122 for BTC and 116 for gold. Relative volume and approximate VWAP are enabled only for crypto. Labels are SELL, WAIT or BUY according to the fixed cost band around the future return. Observations require an available entry, exit and continuous labels. This filters around gaps and session changes, so a live system may encounter missing fills that the experiment cannot score. Overlapping prediction horizons make accuracy observations correlated.

The simulation waits 15 minutes after each decision, holds for 60 minutes, and permits one unlevered position per model and instrument. BTC is long or cash. Gold permits hypothetical shorts. BTC assumes 20 basis points of fees, 1 of spread and 1 of slippage. Gold assumes 3 of spread and 2 of slippage. These are fixed research assumptions. No live quotes, real execution, leverage, variable funding, borrow charges, broker rollover, market impact or partial fills were modeled.

Drawdown uses one-minute extremes inside each trade, with half the cost at entry and the balance at exit. The favorable extreme is assumed to occur first within a minute, giving a conservative drawdown estimate. The exit minute contributes only its open. Realized daily returns are compounded at exits. The chart attributes each trade's worst drawdown to its exit date. Sharpe uses calendar daily returns and zero risk-free rate. Undefined ratios are null. Low trade counts make ratios unstable. All 2025 periods are now observed. Use later unseen data before claiming an improvement.

## Verification and hardware

- CPU Linux Python 3.12, PyTorch 2.7.1+cpu and XGBoost 3.0.4. Recorded training times were about 24 seconds for the trial and 358 seconds for the eight forward fits on the shared Cloud CPU. They exclude data collection, preparation, report generation and installation. These times do not predict RTX 3090 or Celeron performance.
- A clean CPU install passed 15 v0.3 tests. The preserved v0.2 suite passed all 23 tests separately. Epoch restart tests compared resumed and uninterrupted neural runs. Reopening all completed folds and regenerating the two reports reproduced the original HTML, summary CSVs and trade CSVs byte for byte.
- A clean trial rerun differed by at most 0.00000014 in class probability. Portable exports were checked on 24 windows per market and fold, with a maximum absolute error below 0.00000013. An independent replay confirmed all 183 recorded model trades across the trial and forward windows. Both final feature examples rebuilt exactly from their original minute data.
- The two final-quarter four-model weight sets with schemas were 144,555 bytes for BTC and 144,159 bytes for gold. Cloud CPU median inference times on prepared windows were 3.35 and 2.31 milliseconds respectively over 300 repeats. Local timing will vary. Both interactive reports were tested in headless Chromium, including filtering, export and a 390-pixel layout.
- Unverified items include actual RTX 3090 CUDA and AMP execution, GPU monitoring, Windows batch execution and N4020 performance. No Vast.ai rental was made and no credits were spent.
