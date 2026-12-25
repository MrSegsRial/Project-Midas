# MIDAS 0.2 verification

The source was the fresh MIDAS_v0.1.zip. See AUDIT.md. All work ran on Linux CPU with Python 3.12.14. No Vast.ai rental, credentials, account changes or real orders were used.

## Historical experiment

Binance spot BTCUSDT, January through March 2024. All three monthly archives matched their published SHA-256 values. There were 131,040 observed one-minute candles with no gaps. The 15-minute base and 30-minute, hourly and four-hour features yielded 5,531 eligible rows with 161 predictors. The purged fit, validation, reserved stack and test groups held 3,282, 659, 714 and 830 rows respectively. SCOUT was a fixed 64-round depth-three XGBoost model. Walk-forward validation log losses were 1.0012, 1.0648 and 1.0564.

The final decision window was March 23 at 07:15 through March 31 at 22:30 UTC. See [the report](examples/BTCUSDT/dashboard.html), [metrics](examples/BTCUSDT/metrics.json), [the six trades](examples/BTCUSDT/trades.csv) and [data provenance](examples/downloads.json).

| Test measure | Result |
|---|---:|
| SCOUT accuracy | 48.31% |
| Fitting-set majority class WAIT accuracy | 47.11% |
| SCOUT balanced accuracy | 38.05% |
| Multiclass log loss | 1.0111 |
| Ten-bin expected calibration error | 6.70 percentage points |
| Simulated net return at 22 bps round trip | +1.54% |
| Buy and hold at the same one-time cost | +10.19% |
| No trading | 0.00% |
| EMA 9 vs 50 rule using the same holding and cost assumptions | −18.55% |
| Realized maximum drawdown | −0.016% |

SCOUT missed most SELL outcomes and made only six long trades. Five gains and one tiny realized loss make the reported profit factor and annualized Sharpe especially unstable. The overlapping forecast labels are correlated. The realized curve hides intratrade price movement. No inference of profitability is warranted. Keep this period for reproduction only. Use fresh later observations to judge future changes.

## Checks completed

- All four original tests passed before editing. The new suite passes 23 tests, including duplicate conflicts, archive rejection, cache repair, missing values, DST, time alignment, prefix invariance, split purging, settlement timing and compact inference.
- Real provider checks covered all four markets. Checked both first Binance archives in August 2017 and ETHUSDT microsecond timestamps in January 2025. Downloaded 485 XAUUSD minutes on May 5, 2003 and 180 EURUSD minutes on May 4, 2003. Checked January 2024 EURUSD and winter and summer 2024 XAUUSD. Gold showed the expected one-hour maintenance gap at different UTC times. July 10 yielded one complete 1,380-minute session. Early direct Dukascopy requests were rate-limited. The packaged Node client succeeded with environment proxy support.
- A clean Linux CPU installation, dependency check, synthetic SCOUT smoke test and cached interactive downloader ran successfully. The historical demo used about 234 MiB peak resident memory here with verified cached downloads. Other systems and larger windows will vary.
- The compact JSON SCOUT model is about 67 KiB. Thirty-two held-out scores were checked against XGBoost within 0.000002 absolute tolerance. The included historical example scored in roughly 0.13 ms per precomputed row here. This is a Cloud CPU measurement.
- Full CPU smoke with PyTorch 2.7.1+cpu trained both neural models for one epoch on synthetic data and fitted the stack. Reloading both complete checkpoints reproduced the same evaluation in the same environment. These synthetic scores have no market interpretation.
- Rendered the embedded reports in headless Chromium, exercised zoom, pan, reset and overlays, and checked 380-pixel width. The reports require no web service.

## Remaining verification and later work

- No Windows batch execution, physical N4020 measurement, CUDA, mixed precision, GPU memory test, live instance billing or mid-epoch power-failure test. GPU memory and utilization logging require the corresponding device tools.
- No exhaustive multi-decade backfill, full exchange holiday calendar, independent price reconciliation or real four-model benchmark. Availability depends on each provider. Empty partitions are reported, and a missing interval is never assumed to be a holiday. Sparse periods can have no usable labels. Results describe eligible, observed intervals only.
- Each run has a configurable shared horizon. Independent model horizons, calibrated abstention, cross-market and point-in-time macro inputs, measured bid/ask and financing costs, live streaming, MT5 and MQL5 remain future work. The current dashboard is a single historical run with fixed asset and base interval. Training progress goes to the console and log.
