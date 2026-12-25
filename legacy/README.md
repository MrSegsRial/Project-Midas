# MIDAS v0.2

Historical research and paper simulation only. The project has no order submission code, brokerage login or automated GPU rental. The original v0.1 review is in [AUDIT.md](AUDIT.md). See [VERIFICATION.md](VERIFICATION.md) for the measured results and limitations.

## Start on your 4 GB Windows laptop

1. Extract the ZIP to a new folder, for example `C:\MIDAS`. Keep v0.1 and any earlier data separately. The new loader requires integrity manifests.
2. Open [the BTCUSDT report](examples/BTCUSDT/dashboard.html) in a browser. It works offline with no installation. Zoom with the wheel, drag the candles, or turn on prior support and resistance. [The synthetic report](examples/synthetic_dashboard.html) uses generated data.
3. Install 64-bit Python 3.12 from [python.org](https://www.python.org/downloads/windows/) with **Add Python to PATH** checked. Python 3.11 is also supported. Double-click **BENCHMARK_WINDOWS.bat** to time the compact SCOUT model on one stored feature row. No packages, live feed or GPU are needed for this step.
4. For data and training, double-click **START_WINDOWS.bat** once. It creates an isolated environment, installs CPU dependencies, runs the tests and opens a synthetic report. If a compiled package reports a missing DLL, install the [Microsoft x64 Visual C++ runtime](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist) and retry.
5. Double-click **REAL_DATA_WINDOWS.bat** to rerun the fixed BTCUSDT historical experiment. It downloads three months, prepares features and trains the CPU baseline. **DOWNLOAD_WINDOWS.bat** lets you choose an instrument and dates without typing commands. Install [Node.js 24 LTS and npm](https://nodejs.org/) for Dukascopy downloads only.

Close memory-heavy apps during preparation. The reported Qwen 2.5 3B speed of about one token per second is useful context, but tree scoring is a different workload. The benchmark times SCOUT scoring alone. It excludes indicator computation and does not install or run a language model.

## Commands

Run from the extracted MIDAS folder. On Windows type `cmd` in the Explorer address bar, then run `.venv\Scripts\activate.bat` after setup. On Linux with Python 3.11 or 3.12 and venv installed, run the following.

```bash
bash setup_linux.sh cpu
source .venv/bin/activate
python midas.py smoke
python midas.py demo
python score.py examples/BTCUSDT --repeat 500
```

The CPU installation uses requirements-cpu.txt. The optional full CPU smoke test requires a compatible PyTorch build. On Linux x86-64 the tested build can be added with the following command.

```bash
python -m pip install "torch==2.7.1+cpu" --index-url https://download.pytorch.org/whl/cpu
python midas.py smoke --full
```

### Collect a small sample

Dates start at UTC midnight. The end date is excluded. Only completed days are allowed. The first Dukascopy run uses npm to fetch the pinned community client dukascopy-node 1.52.0. It requests BID candles with volume, filters flats and disables browser challenge recovery. Respect provider limits and usage terms.

```bash
python midas.py download XAUUSD --start 2003-05-05 --end 2003-05-06
python midas.py download EURUSD --start 2024-01-03 --end 2024-01-04
python midas.py download ETHUSDT --start 2025-01-01 --end 2025-01-03
python midas.py download BTCUSDT --start 2024-01-01 --end 2024-04-01
python midas.py candles BTCUSDT
```

Use `--start earliest` for a full backfill to your chosen end. The first dates checked were 2003-05-04 for EURUSD, 2003-05-05 for XAUUSD and 2017-08-17 for both Binance pairs. Full coverage between those dates and the present has not been verified. Large downloads can take hours. Start with one weekday. If interrupted, run the identical command again. Completed partitions are reused after local SHA-256 verification. An interrupted month restarts. The open Binance month uses completed daily archives. Allow time for the provider to publish recent files.

- `data/raw/ASSET` contains UTC minute-open Zstandard Parquet, JSON manifests and a progress.jsonl log. Check the absent-minute counts. They include closures and outages. Empty downloads stop with an error. An estimate of 40 bytes per calendar minute covers raw storage only.
- Binance archives are checked against provider SHA-256 files. For Dukascopy, hashes cover the downloaded CSV and generated Parquet locally. No provider checksum is claimed. See [Binance public data](https://github.com/binance/binance-public-data), [Dukascopy historical data](https://www.dukascopy.com/swiss/english/marketwatch/historical/) and [the client](https://www.dukascopy-node.app/).
- If a feed is unavailable, use `python midas.py import XAUUSD "download/*.csv"`. Required columns are timestamp, open, high, low, close. Volume is optional for FX and gold. Use ISO UTC or epoch milliseconds/microseconds, only one timestamp convention per file. Use actual observed one-minute opens from the same instrument, provider and price side. Distinct imports are stored separately. Loading merges identical overlaps and stops on contradictory prices or volume.
- `candles` writes 5, 15, 30, 60, 240 and 1440 minute partitions under `data/candles`. Intraday bins and crypto days follow UTC. FX days run from 17:00 to 17:00 New York time, gold from 18:00 to 17:00, stamped at the close. These are explicit session assumptions. Days with missing expected minutes are excluded, including early closes and sparse 2003 history. No missing prices are invented.

### Prepare and train

```bash
python midas.py prepare BTCUSDT --start 2024-01-01 --end 2024-04-01 --base 15 --frames 15 30 60 240 --horizon 4 --delay 1
python midas.py train BTCUSDT --baseline-only --cost-bps 22
```

The demo executes the equivalent steps. Preparation replaces the current prepared file for that asset. Preserve its JSON and Parquet together before changing horizons. Each training run has its own directory. `config/v0.2.json` holds the seed, sizes, costs, cutoff and demo dates.

Features use completed bars. They include returns, EMA/SMA distances, RSI, Stochastic RSI, MACD, ATR, ADX, ROC, Bollinger width and z-score, rolling volatility, prior levels, confirmed pivots, false breakouts, trend, consolidation, wick and body sizes and local session flags. Crypto adds relative volume and a 20-bar typical-price VWAP proxy. Bid-feed volumes are not treated as exchange volume. No higher-timeframe value survives the next scheduled close if that bar is missing. Indicators use the last observed complete bars across normal closures. The daily frame is optional and requires 200 complete daily bars to warm up.

Collection, CSV import and candle export operate in chunks. Preparation holds the selected aggregated frames in memory and stops above 120,000 estimated base rows by default. Use explicit dates on 4 GB. Raise `--max-rows` only on a larger host. Gaps over a week stop preparation. At least 2,000 usable rows plus sufficient contiguous windows are needed. For small samples use more history or fewer long frames. Avoid selecting a configuration from test results.

### Interpret a run

Open the printed `runs/ASSET/RUN/dashboard.html`. The experiment JSON records preprocessing, settings and the prepared data hash. The metrics JSON includes three expanding SCOUT folds, per-class precision/recall, balanced accuracy, log loss, Brier score, ten-bin confidence calibration error, regime breakdowns and paper baselines. `predictions.csv` records decisions. Its executed column marks decisions accepted for a later fill. `trades.csv` gives actual simulated entry and exit timestamps. `equity.csv` includes settlement events after the last decision.

The first 60% is for fitting, the following 12% for neural validation, 13% for logistic stacking and the last 15% for testing. Earlier labels ending on or beyond the next block are removed. Sequence windows require 32 consecutive base bars and may use earlier observations across a split. Scalers only see the fit subset. SCOUT uses raw features. The baseline reserves the stacking interval even when no ensemble is fitted. All models in a run share the configured horizon.

Labels use the cost band around zero. Below 55% top score the simulated policy waits. A 15-minute base, delay 1 and horizon 4 give a 15-minute wait before entry and 60 minutes of exposure. No overlapping positions. Spot trades are long or cash. FX and gold shorts are hypothetical. Assumed flat round-trip costs combine fees, spread and slippage. The 22 bps demo assumes 20 bps in fees and 2 bps for spread and slippage combined. The FX and gold defaults are placeholders. No historical bid/ask reconstruction, rollover, latency distribution, financing, partial fills or intratrade mark-to-market is modeled. Realized drawdown understates risk. The Sharpe estimate uses calendar daily realized returns and a zero risk-free rate. Null metrics have an undefined denominator.

### Future GPU run

No command rents a GPU or stops billing. Only use an already approved CUDA PyTorch environment. Transfer the code and both prepared files. Keep separate CPU and GPU environments. The GPU setup checks the existing PyTorch installation and installs GPU-capable XGBoost. On a compatible NVIDIA host run the following.

```bash
bash setup_linux.sh gpu
source .venv-gpu/bin/activate
python midas.py smoke --cuda
python midas.py train BTCUSDT --epochs 2 --max-hours 0.5 --cost-bps 22
```

Use a **fresh unseen test period** when judging a new model. Start with the synthetic smoke test. The full path trains SCOUT, ORACLE, PROPHET and the MIDAS logistic stack. It logs neural loss and available CUDA statistics in training.jsonl, uses CUDA mixed precision and saves complete-epoch checkpoints. Resume an interrupted real-data training command by adding `--resume runs/ASSET/RUN` with the same data and arguments. Use the directory printed by that run. SCOUT folds rerun. The neural phase reloads the last complete epoch. Only load trusted local checkpoints.

The deadline is a soft training limit checked before each tree fit and during neural batches. It cannot stop a rental. At your quoted $0.17–0.20 per hour, $10 covers about 50–59 single-3090 compute hours before storage or network charges. A 30-minute trial would cost about $0.085–0.10 in compute. A second GPU is unnecessary for the current single-device code. Verify the actual price, save outputs, and destroy the instance yourself when finished. No credits were used to develop this package.
