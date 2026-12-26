# MIDAS v0.6 • Operation Insight

All results are historical simulations. 2025 is development data. Never import 2026 market observations or tune against them. The training runner has no trading integration, rental API or credential requirement.

## Windows Lite

1. Extract MIDAS_v0.6_Lite.zip into a fresh folder. Keep your older installation and all weights. Use 64-bit Python 3.12 with Python on PATH.
2. Run INSTALL_SENTINEL.bat once, then RUN_INSIGHT.bat. Open ATLAS or Training Lab. Dashboard serving uses Python and tzdata, without PyTorch. RUN_SENTINEL.bat still provides opt-in collection. RUN_WINDOWS.bat opens the earlier comparison.
3. For NumPy inference, use these commands in PowerShell from the Lite directory.

```powershell
.\.venv-sentinel\Scripts\python.exe -m pip install -r requirements-lite.txt
.\.venv-sentinel\Scripts\python.exe bench5.py runs/lab/0-BTCUSDT-combined-eaaae6fe41d6d7/bundle
.\.venv-sentinel\Scripts\python.exe infer.py runs/lab/0-BTCUSDT-combined-eaaae6fe41d6d7/bundle
```

The replay uses measured probabilities from the included CPU job. All four model exports take a contiguous table of precomputed features. Use Bundle.named with the exact schema, ordered names and Unix seconds. Neither a ticker nor a chart image can substitute for that table. The optional auxiliary heads are research outputs. Portable inference exposes the four three-class classifiers. The original v0.3 NumPy inference interface remains available.

## Portable data and matched experiments

The training and Source ZIPs omit unchanged market files. From a new training directory use **one** of these methods before preparing data. The first downloads only the v0.5 GPU archive on demand. The other commands use local copies.

```bash
python migrate.py
python migrate.py ../MIDAS_v0.5_GPU.zip
python migrate.py ../MIDAS05
python migrate.py ../MIDAS_v0.5_Complete.zip --raw
```

Migration checks each allowlisted file against migration.json, copies only missing files, and refuses to overwrite differing local data. The raw option also works on the extracted root of the GitHub complete-v0.5 archive. It checks all 538 allowlisted files. Migration never copies checkpoints or code. Never extract a new release over an existing research directory.

```bash
python -m sentinel prepare
python insight.py 0 check --cpu
python insight.py 0 integration --cpu
python -m sentinel stats
python pce_archive.py prepare
python insight.py 5 combined --cpu --data runs/with-pce/training
```

The first two smoke runs use the original seed. The last command isolates the optional PCE vintage. Compare it against the original using the **same stage, mode, seed, horizon and fold**. Availability JSON includes monthly counts, first and last knowledge rows, mask status and missing percentages by split. The values are carried forward conservatively (65 days for CPI or PCE, 100 for FOMC, seven for yields and surprises). Revisions are stored separately. A snapshot taken later stays unavailable at earlier decisions. The verified supplement retains only headline and core pairs with exact percentages and matching Eastern daylight/standard time. To inspect public source updates separately, run python pce_archive.py collect. It saves to runs/bea-archive.json without replacing the bundled vintage.

## History and external feeds

```bash
python history.py ETHUSDT --start 2024-01-01 --end 2026-01-01
python feeds.py ETHUSDT --start 2024-01-01
python insight.py 5 cross --cpu
python expand.py BTCUSDT --start 2017-08-01 --frames 15 60 240
python insight.py 8 walk --cpu --data runs/expanded/training --years 5
python expand.py BTCUSDT --start 2024-01-01 --base 30 --frames 30 60 240
python insight.py 0 check --cpu --data runs/expanded-30/training --base 30 --horizon 2
```

Run history.py or migrate --raw before expand. Substitute XAUUSD, EURUSD, ETHUSDT or BTCUSDT as available. history.py verifies monthly partitions and resumes at missing months. The end is exclusive. Check the manifest for coverage. Multi-decade minute-level expansion is memory intensive. Use cloud or workstation RAM and small date ranges first. Decision bases are 1, 5, 15, 30, 60 or 240 minutes, subject to eligible rows. Horizon is a count of decision candles whose product with the base must be 15, 60, 240 or 1,440 minutes. Missing market hours can eliminate long horizons. Insufficient history fails explicitly.

For optional external data run python feeds.py VIX --csv myfeed.csv. The exact header is available_utc,value. Use verified first availability such as ISO UTC timestamps ending in Z at whole-second precision. Never put an observation date in place of publication time. Preserve vintages and units. Inputs require separate files per source. Supported names include the four core assets, XAGUSD, DXY, WTI, SPY and QQQ (ETF proxies), VIX, DGS2, DGS10, BTC_FUNDING and BTC_OI. Only the four core symbols have built-in market download adapters. Other feeds require an authorized CSV. The importer refuses conflicting vintages. Configure options.cross using the Stage 5 ETH example and an explicit maximum age in minutes. There is no lookahead or backward filling. The cross features use past returns, correlation, relative return and volatility, direction disagreement, lagged correlation and trend. Interpret percentage changes cautiously for signed or near-zero series. An absent opt-in file fails that variant alone.

## Research controls

See insight.json for named variants. A single command runs one trial. Copy the configuration before changing options. Stage-specific settings supersede options, then explicit CLI flags apply. architecture widths are defined by the sizes table in ascension.json. Medium reference uses 200 boosting rounds, depth 3, two LSTM layers of width 168, Transformer width 244, four heads, sequence 8 and seed 42. No size is promoted automatically.

- The original 15-minute sample uses 2024 before the first quarterly test and expands for later folds. The final three pre-test months are validation for early stopping, stacking, and temperature calibration respectively. Each label must end strictly before its boundary. Every sequence requires consecutive eligible technical observations. Earlier history can supply context at a split boundary. Scaling is fit only on fit rows. Check the recorded block counts and prediction indices when comparing.
- Use --seq 8, 16, 32, 64, 96, 192 or 384. Stage 2 uses a 96-row validity mask across the four prioritized trials. Set match to the longest requested context for wider comparisons. Inputs are sliced per batch, without a materialized sequence cube. Wider contexts can reduce coverage, particularly on gold.
- The default loss is cross entropy. Weighted and balanced use inverse fit frequencies. The neural sampler draws with replacement for balanced. SCOUT uses corresponding sample weights. Focal uses gamma (default 2) on neural classification. Optional penalties use SELL, WAIT, BUY order. vol_threshold sets the multiplier for trailing 32-close volatility scaled by square root of horizon, floored by cost. Binary diagnostics fit independent one-vs-rest logistic sides and a movement-then-direction model on fit rows only.
- tasks maps auxiliary head names to positive weights. Classification weight defaults to one. Binary heads use logit loss. Continuous heads use smooth L1 in percentage points and quantiles use pinball losses. MAE and MFE are signed extrema for a long exposure from entry through the exit open using base-candle highs and lows. Realized volatility is root sum of squared open returns. Targets are separate from feature columns. Check for quantile crossings before interpreting intervals.
- SCOUT supports depth, tree_lr, min_child_weight, subsample, colsample, l1, l2 and tree_patience. ORACLE supports cell (lstm or gru) and oracle_norm. PROPHET supports learned, sinusoidal or none under position, with attention_dropout. Width must be divisible by heads. Use layers, dropout, decay, clip, optimizer, lr, weight_decay, batch, patience and epochs as in ascension.json. Validation monitors ordinary classification loss. Weighted training and plain validation losses have different scales.
- MIDAS uses an out-of-sample logistic stack and disjoint temperature fit. Average and Weighted use raw probabilities and validation losses. Stage 7 adds unscaled and stronger regularized stacks, disagreement shrinkage toward uniform, regime-weighted mixing and a regime selector. Regime weights use stack-block losses shrunk toward 100 observations at the pooled loss. No test returns choose the model. Stage 7 competitors are diagnostics, not automatic replacements.
- Reports include both-side sign accuracy, executable-only accuracy, selective coverage, argmax and accepted counts, confusion, calibration, net and cost stress, exit-day concentration and regimes. Accuracy intervals resample roughly 96-row blocks with 500 draws. Calendar days may be correlated. The optional archive audit resamples seven-day return blocks. Intervals do not account for repeated model selection.

## Manual lifecycle

Training Lab reads status and saved results. Runs have dataset and implementation digests, configuration-derived IDs, output hashes and completed receipts. These detect accidental changes on reuse. They are local files, without independent write-once storage or signatures. Keep read-only copies externally. Only resume jobs you created yourself. Never put third-party checkpoints under runs/lab.

Use python lab.py compare, python lab.py select JOB_ID and python lab.py rollback to review and manually record a preferred bundle. This changes a local pointer only. lab.observe appends historical paper scores and feature drift. lab.outcome requires a resolved horizon. python monitor.py runs/lab/JOB_ID --window 96 compares consecutive resolved windows of accuracy, log loss and standardized feature excursions. Investigate deterioration manually. Monthly retraining remains disabled. There is no automatic model replacement.
