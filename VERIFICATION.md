# v0.7 · Verification record

**Status** CPU research release. The GPU path is prepared and unverified on physical GPU hardware in this phase. No instance operations, credit purchases or live trading took place.

## Automated and integration checks

* Linux Python 3.12.14, NumPy 2.3.5, PyTorch 2.7.1+cpu and XGBoost 3.0.4. `python -m unittest discover` passed 70 tests, 0 failures with migrated data. This includes 52 preserved tests and 18 additional cases. The data-dependent matching test skips when no snapshot is installed. The suite includes synthetic invariants and simulated provider errors, separate from the real market experiments.
* In a clean extracted training package `bash setup_evolution.sh /workspace/Project-Midas` reused the research environment, verified and copied six frozen snapshot files and the prepared BTC and gold inputs, passed the suite and ran the CPU dataset check. This exercises the local migration using the audited reference files. The stopped remote instance was never accessed.
* Both TEST-RESULTS split archives passed their SHA-256 manifests, full archive digests and ZIP CRC. The eleven unique experiments agreed with the reported accuracy, trades and net returns. Prediction hashes matched across the duplicated subset. No supplied trainer checkpoint was executed. To repeat, clone TEST-RESULTS as a sibling project, use commit `750dab873ba1e2074b1cae13f6c4b84882c5d0af`, run `sha256sum -c SHA256SUMS` in each results folder and `python evolution.py diagnose` in this project with the audited BTC inputs. Generated evidence goes to runs/diagnosis.
* The real CPU campaign finished, restored both specialist checkpoints and verified its completed receipt on resume. The legacy CPU control matched the same 512 Q1 timestamps and labels. Nine Evolution jobs passed all four class-distribution comparisons and auxiliary forecast checks on 24 windows each. Maximum primary absolute discrepancy was 1.385e−7 or less with unchanged 2e−5 absolute tolerance and zero relative tolerance. `python validate7.py` separately checked all nine receipts, split boundaries and final-window inference against recorded forecasts in a fresh model load. In Lite use `.venv-sentinel\Scripts\python.exe validate7.py`.
* Browser checks exercised Intelligence Center, Advanced ATLAS, Training Lab 2.0, CHRONOS, performance filters and CSV, zoom controls, overlay toggle, playback and fullscreen in headless Chromium. The narrow layout had 380 px document width in a 380 px viewport. A clean Lite extraction ran the server with `python -S`. Legacy screens remain available. No physical Windows or Celeron testing was done.
* The chronological trial and matched annual window experiment are detailed in [EXPERIMENTS.md](EXPERIMENTS.md). All nine CPU jobs were excluded from promotion. Promotion and rollback paths were exercised with test fixtures only.

## Resources

On this Linux host the reference CPU configuration used 123 selected inputs, 18 fitted trees, 14,403 trainable ORACLE parameters and 13,045 PROPHET parameters. The calibrated logistic stack has 27 coefficients and three intercepts. The first job reached complete status in 14.0 seconds excluding process startup. The quick command peaked at 670,800 KiB RSS. Other specialist smoke jobs completed in 7.2 to 13.0 seconds under varying host load.

The 155,481-byte Q1 portable directory includes a prepared example. A one-thread NumPy process measured 27.55 ms to load the model and example and score once after imports, followed by 100 predictions with median 2.50 ms and P95 4.67 ms. Peak RSS was 29,004 KiB. A separate Lite backend process measured 29,628 KiB RSS after browser navigation. These measurements exclude browser memory, full reconstruction from raw market data and physical N4020 performance.

Archived RTX 3070 times for v0.6 were 3.9–6.1 seconds for the small checks and about 10–20 seconds per ordinary sequence experiment. At the illustrative $0.12/hour, v0.7 planning heuristics give quick 11 seconds ($0.00037), standard 576 seconds ($0.0192) and full 2,038 seconds ($0.06794) before elimination. They are rough active-time projections. The CPU check alone exceeded the quick estimate. GPU wall time, setup, data preparation, idle time, storage, minimum charges and bandwidth are unmeasured. Calibrate from a measured quick run and one full-size standard variant before allocating additional budget. A script deadline cannot stop billing.

## Outstanding verification

No v0.7 CUDA, mixed-precision, live provider refresh, physical Windows, sustained laptop thermal, large-tier, full specialist quarter, real cloud OOM or external deployment tests. There is no guarantee every configuration will converge or have sufficient labels. The additional economic features reuse point-in-time history. Historical forecasts, yields and release times are incomplete. Optional external series depend on authorized input. Historical replay is bounded to the last 512 chart bars per supported resolution. Checkpoint recovery is epoch-level. The training host is needed for rebuilding features and approved research lifecycle actions. There is no evidence of an actionable edge.

Previous verification records follow.

---

# Insight v0.6 • Verification

## Scope

Linux cloud CPU only, PyTorch 2.7.1+cpu, XGBoost 3.0.4. No GPU rental, trader credentials, orders or 2026 market prices. The RTX results are independent remeasurements from user-supplied historical files. No GPU training was performed here. See [archived experiment diagnosis](RESEARCH_FINDINGS.md) and audit-results.txt.

- 52 tests passed with python -m unittest discover, including 35 inherited tests and 17 new tests. They cover feature prefix invariance, confirmation time, incomplete weeks, missing intervals, label boundaries, target path consistency, optional market expiry, embargo timezone checks, fit-only class weights, budgets, absence of CUDA, class order, portable GRU and sinusoidal Transformer parity and epoch recovery.
- Verified 538 allowlisted migration files locally. In a clean GPU package, migration imported six files from the v0.5 GPU ZIP, verified and skipped the second copy, and regenerated the same BTC training manifest SHA-256 (8d8ae1d655329d05ed71c40199d8c0045d8f7033aa21a9fdee1517f6e818c511). BTC had 70,175 decision rows and gold 47,269 before final eligibility filters. Gold cannot supply continuous 24-hour labels on this snapshot. Prior market coverage is listed below.
- The optional BEA dataset used 22 out of 24 candidate releases from 2023–24. October 2023 and May 2024 reference months gave changes smaller than 0.1 percent, so the entire pairs were omitted. No consensus values were imputed. The 23,092 BTC first-fold fit rows moved from zero PCE coverage to all rows with a non-stale latest value. Only three distinct last values were observed. This measures availability, not predictive value.
- A tiny ETH feed trial exported 2,975 eligible December 2025 UTC closes from verified partitions. The midnight boundary was excluded. Other optional external feeds were not acquired.
- Tested ATLAS navigation, rendering, zoom buttons, replay, timeframe changes, indicator toggles and navigation back to Training Lab in headless Chromium, including a 380 px viewport. No browser errors were observed. No physical Windows, N4020, Kaggle or CUDA testing here.

## Small real-data experiments

CPU smoke only. Six boosting rounds, two neural layers of width 16, one epoch, seed 42. The five blocks contained 1,536 fit, 384 early stopping, 768 stacking, 384 calibration and 512 evaluation observations. All runs used combined BTC features, one-hour labels and the same 512 decisions from March 26 at 14:45 through March 31 at 22:30 UTC in 2025. Always WAIT scored 50.59%. These figures cannot be compared as a performance ranking against full GPU folds.

| MIDAS | Accuracy | Balanced | Log loss | Trades | Net | Wall seconds | Peak RSS |
|---|---:|---:|---:|---:|---:|---:|---:|
| Reference, 8 bars | 50.59% | 33.33% | 1.0952 | 0 | 0% | 15.93 | 777 MiB |
| Add structure only, 8 bars | 49.02% | 33.35% | 1.0435 | 2 | −0.24% | 21.04 | 863 MiB |
| Integration, 32 bars | 50.59% | 33.33% | 1.0568 | 0 | 0% | 29.54 | 1,135 MiB |

The reference reproduced the existing v0.5 CPU predictions exactly across raw and calibrated SCOUT, ORACLE, PROPHET and MIDAS. The structure trial lowered log loss and reduced accuracy. Both trades closed on the same UTC date. The integration run also changed cell, positions, loss and tasks. It cannot isolate an ATLAS effect. Its MIDAS argmax was always WAIT. Do not infer profitability.

All three jobs completed portable verification. Largest probability differences were 8.85e−8, 1.04e−7 and 2.00e−7 respectively (rounded upward). The unchanged tolerance is 2e−5 absolute. Re-running completed jobs verified their receipts and skipped training. The integration fixture predates a later CLI-only free-compute change, so a new source hash can generate a new ID. The one-command results ZIP passed a CRC test.

The integration model bundle used 412,281 bytes including a redundant historical example. bench5.py observed 28.5 MiB peak Linux RSS. Forty local repetitions on the cloud CPU gave these timings on prepared inputs. The Lite copy omits the redundant example.

| Operation | Median ms | P95 ms |
|---|---:|---:|
| Vectorize | 0.75 | 1.85 |
| SCOUT | 0.15 | 1.40 |
| ORACLE | 7.48 | 19.65 |
| PROPHET | 1.02 | 4.46 |
| All including MIDAS | 11.72 | 38.04 |

A separate cached reconstruction from verified market and input files took 1.22 s including loading, 1.42 s through 24 parity checks. These are cloud measurements. The optional FP16 storage candidate failed at 0.00021673 and was rejected. Full-precision weights remain the distributable model.

## Limits

GPU support relies on runtime probes. Hardware throughput, AMP stability, VRAM estimates and recovery from a physical CUDA OOM need device tests. The earlier NVIDIA_TF32_OVERRIDE=0 success is user-reported. This release disables TF32 before initialization and via backend flags. GPU vs CPU kernel arithmetic is a plausible mechanism, without an isolated hardware reproduction. Reported spending is an estimate, never a provider cutoff.

The protocols are implemented, but the complete ablation sweep, multiple seeds, longer contexts on rented hardware and prospective evaluation remain outstanding. Weekly and daily ATLAS require complete constituents. The cache is keyed by whole snapshots. Streaming indicator state, write-once external records, automatic provider integrations for optional third-party feeds and physical laptop tuning remain open. No automatic retraining, deployment or live trading.

---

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
