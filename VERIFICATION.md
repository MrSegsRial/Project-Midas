# Ascension v0.5 • Phase 1 evidence

All work ran on cloud CPU with PyTorch 2.7.1+cpu. No GPU, trading account, automated billing control or market data for 2026 were used. No new physical laptop timings were measured. The user reported approximately 18.3 MB idle Python memory and 6.7 MiB data for v0.4.

## Coverage through December 2025

| Market | First partition | Minute rows | Absent clock minutes including closures |
|---|---|---:|---:|
| BTCUSDT | 2017-08-17 | 4,374,557 | 30,403 |
| ETHUSDT | 2017-08-17 | 4,374,556 | 30,404 |
| XAUUSD | 2022-09-01 | 1,181,289 | 572,631 |
| EURUSD | 2024-01-01 | 744,769 | 307,871 |

All 266 monthly files passed local SHA-256 verification. Both crypto archives had 1,201 off-grid records in February 2018. They were excluded and reported without rounding. January 2025 hourly cross-checks matched all 744 overlapping hours for each crypto asset. Maximum absolute OHLC differences were 5.523 for gold across 499 shared hours and 0.00236 for EURUSD across 500. These discrepancies remain unresolved. Only the common pre-existing BTC and gold snapshots are in the GPU ZIP. The new ETH 2024–25 expanded builder produced 70,175 decision rows. The earlier FX and gold backfills remain incomplete. Budget roughly 0.5 GiB extracted for the workspace Complete edition plus Python, dependencies and extra downloads.

## CPU smoke and verification

python -m unittest discover passed 35 tests including the original 28. Chromium displayed the new Training Lab, model comparison and no obsolete current Fed target. The official calendar and archive indexes succeeded here, and five independent keyless BLS API series succeeded. A mocked refusal tested diagnostics. The user's 403 could not be reproduced locally. Windows batches, GPU software and the optional live MT5 integration were not run.

One BTCUSDT combined run used a 15-minute decision grid, one-hour hold and 22 bp round trip. Fit, stop, stack, temperature and evaluation used 1,536, 384, 768, 384 and 512 eligible samples respectively. One epoch per neural model, 18 SCOUT trees, 14,259 ORACLE parameters and 7,363 PROPHET parameters. Tiny random-seed-42 test only. No threshold tuning.

| Classifier | Accuracy | Log loss | Trades |
|---|---:|---:|---:|
| SCOUT | 47.66% | 1.0664 | 0 |
| ORACLE | 42.77% | 1.0991 | 0 |
| PROPHET | 42.38% | 1.1227 | 0 |
| Simple average | 45.90% | 1.0682 | 0 |
| Weighted average | 45.90% | 1.0682 | 0 |
| MIDAS | 50.59% | 1.0952 | 0 |

Majority accuracy was 50.59%. MIDAS abstained 85 times and selected confident WAIT 427 times. No evidence of trading value. The separate return regression lost to zero (47.90 vs 28.44 bp MAE). Across the old v0.3 BTC walk, 18,361 predictions fell below 55%, 16,657 were confident WAIT and only two cleared the BUY threshold. This explains two trades without changing the rule.

The completed job resumed and the portable example reloaded. Maximum absolute probability error over 24 comparisons was 8.85e-8. The 136,109-byte portable bundle used NumPy with no torch dependency. Linux peak RSS was 27,656 KiB. Forty calls on a prepared example measured median 0.0576 ms SCOUT, 1.4402 ms ORACLE, 0.2603 ms PROPHET, 0.0454 ms vectorization and 2.4553 ms overall including ensemble. Overall P95 was 5.8155 ms. This excludes indicator calculation, file I/O and live data preparation.

No CUDA, AMP, GPU checkpoint recovery, long-window or scaling claims follow. The stage controller uses a soft time limit. It cannot cap actual charges. Separate diagnostic regressors, manual drift and rollback interfaces and configurable architectures are preparation for later testing. No neural multi-task loss, quantization, autonomous learning or final evaluation was performed.

# SENTINEL 0.4 verification

Built from v0.3 b4a7751 on feature/sentinel-v0.4. The research window ends at 2026-01-01 UTC, exclusive. Economic collection continues beyond it. No 2026 market outcomes were used. No rental, purchase, account connection, trading operation or new neural training study took place.

## Snapshot

The cloud retrieval clock read 2026-12-26 UTC. Provider files can lag the retrieval date. The saved calendar includes future schedules. The 2,655 event identifiers include separate indicators at shared times, date-only entries and schedules whose occurrence was never verified. There are 2,450 notice versions, 1,565 timed release rows, 1,089 parsed numeric first values, 126 separately tracked payroll revision values, 846 notices with a previous reading and **zero consensus forecasts**. Of the event identifiers, 1,086 have at least one pre-scheduled notice. None of the timing proxies is a verified feed arrival timestamp.

| Official source | Observed coverage | Limitations |
|---|---|---|
| FRED | 24,598 nonempty rows across 15 series. Most start in January 2003. Monthly series extend to November 2026, GDP to 2026 Q3, claims to December 19, yields to December 22, Fed upper to December 25. | PPIFIS begins November 2009. DFEDTAR ends in December 2008 and DFEDTARU starts then. Snapshots cannot certify historical intraday values. |
| BLS | 860 archive bulletins from January 2003 to December 2026 plus the calendar. Timed rows include 284 each for CPI, core CPI, payrolls and unemployment, plus 286 for PPI. | Numeric extractions respectively 189, 172, 206, 231 and 153. CPI archive ended November 10, 2026. Changes in wording, unit ambiguity and archive gaps limit coverage. |
| Fed | 203 meeting or statement entries from 2003 including future dates, 191 minutes dates and 489 topical speech entries from 2006. | 92 timed statement notices, 89 upper rates. Minutes and speeches are date only. |
| BEA | 82 indicator entries including future dates through December 2027. Matched 22 PCE, 22 core PCE and seven GDP releases during 2025–26. | 21, 21 and seven first values respectively. No detailed pre-2025 BEA release history. |
| ECB | 241 monetary decision dates from January 2003 through December 2026. | No verified intraday timing or extracted rates. |

No keyed ALFRED, commercial calendar, MT5 terminal or credentials were available for live integration tests. Economic data have parser checks and sampled inspections. They are not a complete certified release database. Errors in archived text and partial coverage remain possible. The official source URLs and retrieval times are in the seed database.

## Results on real observations

The market study paired 97 timed announcement families per asset with 2024–25 minute data. BTCUSDT had 97 windows for each of seven horizons, 679 in total. XAUUSD had 97 each for 1, 5, 15, 30 and 60 minutes, 80 at four hours and **zero** continuous 24-hour windows, 565 total. For example, 23 CPI observations yielded 15-minute median changes of +26.25 bp for BTCUSDT and +23.18 bp for gold. The respective 95% bootstrap intervals were [−43.60, +50.52] and [−2.91, +39.39] bp. Both include zero. No trading conclusion follows.

One fixed CPU Ridge smoke test used 4,096 evenly spaced eligible observations from the initial fit block and the first 256 observations of the October 2024 development block. The early contiguous 4,096-row BTC trial stopped after technical MAE of 42.3642 bp because the last two CPI readings were identical. Sampling across the training block exercises varying macro values. The change was made before running the three views together. Standardization used fit rows only, alpha was 100 and the target was an hourly return after a 15-minute delay. Overlapping checks ended October 3 for BTC and October 7 for gold. These are integration diagnostics, with no execution costs or strategy returns.

| Mean absolute error in basis points, lower is better | Predict zero | Technical | SENTINEL | Combined |
|---|---:|---:|---:|---:|
| BTCUSDT | 41.7824 | 41.1793 | 41.8265 | 41.1127 |
| XAUUSD | 14.0938 | 14.2795 | 14.0135 | 14.2152 |

SENTINEL alone lost to zero on BTC. Combined inputs lost to zero on gold. No conclusion about profitability or model sizing is supported. Neither a GPU comparison nor a fresh test evaluation has been performed.

## Reproducibility and resource checks

- python -m unittest test_sentinel test_awakening passed 28 tests. The original 15 include tiny checkpoint and restart fixtures. python verify_results.py independently checked 53,722 saved forecast rows, exports and trade paths. Ruff passed for SENTINEL and its tests.
- A clean seed restore passed SQLite integrity and foreign-key checks. January 5, 2024 payrolls retained the initial 216,000 alongside later 333,000 and 290,000 figures. The December 2025 teenage unemployment figure was rejected from aggregate unemployment. A two-month CPI change stayed missing.
- Dataset manifests regenerated identically from the distributed seed. BTCUSDT has 70,175 decisions and 170 combined columns. XAUUSD has 47,269 decisions and 164 columns. Each includes 24 macro features and 24 masks. CPI was present on 69,842 and 46,994 rows. Pre-release countdowns were present on 66,809 and 44,967 rows. Forecast surprise and historical yield changes are entirely missing in these years. The one-day gold horizon is marked unsupported. Finite input and time-boundary checks passed across all supported horizons in the last development fold.
- Chromium on Linux exercised both tabs, calendar, time zone change, archive search, replay, market selection, chart changes and narrow-screen rendering. Windows batches and MQL5 compilation were not executed here. Laptop thermals, RAM and speed remain unmeasured.

Cloud Linux, Python 3.12, two CPU quota, no GPU. Times and process peak RSS are single-run measurements. CPU seconds can exceed wall time with multiple threads.

| Task | Wall seconds | CPU seconds | Peak MiB |
|---|---:|---:|---:|
| Reparse 1,151 cached partitions, no network | 14.86 | 12.82 | 35.3 |
| Two-asset reaction study | 20.91 | 21.13 | 167.4 |
| Prepare both training datasets | 13.87 | 14.17 | 476.6 |
| Six small Ridge fits | 4.02 | 4.43 | 484.5 |

A separate standard-library process restored the seed in 0.80 seconds and peaked at 46.25 MiB including 20 dashboard payload builds. Median payload time was 10.15 ms and total CPU time for those reads was 0.207 seconds, excluding browser rendering and HTTP. Restored data used 6.03 MiB, optional training files 45.1 MiB and the full raw HTTP cache 73.5 MiB. Allow about 125 MiB for all three combined, beyond source, market files, interpreter, packages and download archives. Cache size varies with updates. The cloud measurements are not N4020 benchmarks.

Economic snapshot SHA-256 from sentinel.db.signature

~~~text
ab04ba9652fc6edf31f7ebc9db9b129af83bb06d45dac252f34952cfb5848198
~~~
