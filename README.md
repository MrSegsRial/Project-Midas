# MIDAS v0.7 · Operation Evolution

**Historical research and simulated execution only.** The 2025 quarters are development samples. All 2026 prices remain sealed. No reliable after-cost edge was demonstrated.

[Windows Lite](https://raw.githubusercontent.com/MrSegsRial/Project-Midas/downloads-v0.7/MIDAS_v0.7_Lite.zip) · [GPU training](https://raw.githubusercontent.com/MrSegsRial/Project-Midas/downloads-v0.7/MIDAS_v0.7_GPU.zip) · [Source](https://raw.githubusercontent.com/MrSegsRial/Project-Midas/downloads-v0.7/MIDAS_v0.7_Source.zip) · [SHA-256](https://raw.githubusercontent.com/MrSegsRial/Project-Midas/downloads-v0.7/MIDAS_v0.7_SHA256.txt)

On Windows extract Lite into a fresh directory, install Python 3.12 x64 on PATH, run **INSTALL_EVOLUTION.bat** and then **RUN_EVOLUTION.bat**. Select **Evolution**. The nine CPU examples are intentionally tiny. Open [the measured results](EXPERIMENTS.md) before interpreting any simulated returns.

For the existing Linux environment use [GPU setup](GPU.md) and [migration](MIGRATION.md). The first campaign is `python evolution.py campaign quick`. CPU smoke mode is the default. No instance management is included.

[Release guide](EVOLUTION.md) · [GPU diagnosis](EVOLUTION_DIAGNOSIS.md) · [Architecture](ARCHITECTURE.md) · [Features](FEATURES.md) · [Training](TRAINING.md) · [Validation](VALIDATION.md) · [CHRONOS](CHRONOS.md) · [Verification](VERIFICATION.md)

The following sections document earlier releases.

---

# MIDAS v0.6 • Operation Insight

**Historical trading research only.** The 2025 results are development data. The 2026 market holdout stays sealed. Nothing here provisions a GPU, sends a trade or promotes a model.

[Windows Lite](https://raw.githubusercontent.com/MrSegsRial/Project-Midas/downloads-v0.6/MIDAS_v0.6_Lite.zip) · [GPU package](https://raw.githubusercontent.com/MrSegsRial/Project-Midas/downloads-v0.6/MIDAS_v0.6_GPU.zip) · [Complete source](https://raw.githubusercontent.com/MrSegsRial/Project-Midas/downloads-v0.6/MIDAS_v0.6_Source.zip) · [SHA-256](https://raw.githubusercontent.com/MrSegsRial/Project-Midas/downloads-v0.6/MIDAS_v0.6_SHA256.txt)

Start with **Lite** on the N4020. Extract into a fresh directory, install 64-bit Python 3.12 on PATH and run INSTALL_SENTINEL.bat followed by RUN_INSIGHT.bat. Open ATLAS for a bounded historical replay. Training Lab includes CPU smoke results. Use [GPU.md](GPU.md) for a separate training workstation. Source and GPU reuse existing snapshots with [verified migration](INSIGHT.md) instead of shipping another copy of the price archive.

Read the [GPU diagnosis](RESEARCH_FINDINGS.md), [verification record](VERIFICATION.md), [research controls](INSIGHT.md) and [ATLAS definitions](ATLAS.md). For the original expanded data use [v0.5 Complete](https://github.com/MrSegsRial/Project-Midas/archive/refs/heads/complete-v0.5.zip). Earlier instructions below apply to their named releases.

---

# MIDAS v0.5 • Operation Ascension

[Download Lite for Windows](https://github.com/MrSegsRial/Project-Midas/raw/refs/heads/feature/ascension-v0.5/MIDAS_v0.5_Lite.zip) · [Complete source ZIP](https://github.com/MrSegsRial/Project-Midas/archive/refs/heads/feature/ascension-v0.5.zip) · [Verification](VERIFICATION.md)

Start with Lite. Extract everything, install Python 3.12 x64 on PATH and run INSTALL_SENTINEL.bat followed by RUN_SENTINEL.bat option 1. Open Training Lab for the saved CPU test. Choose option 2 to collect data while viewing. Keep previous versions in separate folders.

See [ASCENSION.md](ASCENSION.md) for data, features and experiments. Run python package_gpu.py from Complete to create the GPU transfer ZIP locally. [GPU.md](GPU.md) covers setup and safe shutdown. No hardware purchase or training service is required for viewing. The smoke ensemble matched majority accuracy with no trades. No profitability evidence was found.

GitHub includes the original BTC and gold snapshots. New market history is reproducible with history.py and excluded from Git. The following sections document older releases.

# MIDAS v0.4 · Operation SENTINEL

SENTINEL adds a local economic calendar, historical macro data, event reactions and point-in-time training inputs. The dashboard and collector work without PyTorch or a GPU. All trading research remains simulated.

**Windows downloads** · [Lite](https://github.com/MrSegsRial/Project-Midas/raw/refs/heads/feature/sentinel-v0.4/MIDAS_v0.4_Lite.zip) · [Standalone collector](https://github.com/MrSegsRial/Project-Midas/raw/refs/heads/feature/sentinel-v0.4/SENTINEL_v0.4_Standalone.zip) · [Complete source and market history](https://github.com/MrSegsRial/Project-Midas/archive/refs/heads/feature/sentinel-v0.4.zip)

1. Extract everything. Install Python 3.12 x64 with **Add Python to PATH**.
2. Run **INSTALL_SENTINEL.bat** once. Run **RUN_SENTINEL.bat** and choose **1** for the included historical snapshot or **2** for updates.
3. Open **Comparison** to review v0.3, then **SENTINEL** to return. The calendar alone is available in Standalone. The static comparison page uses the default local port 8765.

Read the [Windows and CLI guide](SENTINEL.md), [source notes](DATA_SOURCES.md), [verification and limitations](VERIFICATION.md) and [GPU preparation](GPU.md). Complete includes the data and code to reproduce unified training files locally. The snapshot includes no original consensus forecasts. The small development trial does not establish profitability.

## Preserved MIDAS v0.3 · Operation Awakening

Offline financial research with historical paper trades. No live orders, brokerage login, Vast.ai API, rental script or credit spending. Start with the included results. The evaluation uses two years of historical minute prices and four forward tests in 2025.

## Downloads

[Download Windows Lite](https://github.com/MrSegsRial/Project-Midas/raw/refs/heads/main/MIDAS_v0.3_Lite.zip) or [download the full project](https://github.com/MrSegsRial/Project-Midas/archive/refs/heads/main.zip). The full download includes the raw data and prepared snapshots. Run commands inside the extracted Project-Midas-main folder. For GPU setup you can use this same folder in place of MIDAS03 and skip the input ZIP extraction step.

## On your Windows laptop

1. Extract the entire ZIP into a new folder. Open `RUN_WINDOWS.bat` and choose **1** for the 2025 comparison or **2** for the small August 2024 trial. You can also open [the comparison](results/walk/comparison.html) and [the trial](results/trial/comparison.html) directly in a browser. These reports work offline.
2. Click a model row. Change the asset or quarter. Toggle equity, drawdown or calibration and click legend entries to hide a series. The trade table filters wins and losses and exports the selection. Flat returns can mean zero trades.
3. To test your N4020, install 64-bit Python 3.12 with **Add Python to PATH** checked. Choose **3** to install only NumPy in a private folder and time both markets. Each benchmark runs the four exported models from a stored input. Loading, downloading and feature preparation are excluded.
4. Read [the findings and limitations](RESULTS.md) before interpreting the scores. For GPU commands, see [RTX 3090 instructions](GPU.md). No GPU is needed to inspect or replay the included outputs.

The smaller Windows download includes the two reports, CSV results and the final quarter's portable models. The complete release adds all folds, actual minute data, training snapshots, checkpoints, source, tests and the original v0.2 project in `legacy/`. Each release uses the same model outputs.

## Reproduce on Linux CPU

Use Python 3.11 or 3.12 x86-64 with venv. Run commands from the extracted MIDAS03 folder. The complete release includes the data and prepared snapshots. Python setup needs internet access. Results open locally.

```bash
bash setup_linux.sh cpu
.venv-cpu/bin/python verify_results.py
bash run_study.sh cpu trial 10
bash run_study.sh cpu walk 60
```

The first training command uses one epoch per neural size on a real trial. The walk requires a successful trial for this device and configuration and performs four sequential fits per market. Numbers at the end are minutes per launcher invocation. They are soft training deadlines. Previous completed epochs and folds resume automatically. Re-running in the same directory checks completed files and skips completed folds. The launcher writes your own experiments under `runs/awakening/cpu/`. The shipped `results/` directory stays separate.

```bash
.venv-cpu/bin/python launch.py status --trial
.venv-cpu/bin/python launch.py status
.venv-cpu/bin/python launch.py report --trial
.venv-cpu/bin/python launch.py report
```

Logs include batch counts, current model ETA in seconds, validation loss, checkpoint paths and available GPU statistics. A rough remaining run ETA appears after the first newly timed fold. It weights elapsed time by history length and approximate market coverage. For running experiments see `status.json` and `progress.jsonl`. The model checkpoints contain optimizer, AMP scaler, RNG state, best weights, losses and completed epoch. Interrupting an epoch loses only that epoch's progress. The tree phase restarts an unfinished fit. Keep the whole job directory. Load only trusted checkpoints.

## Local inference

The final quarter bundles include an XGBoost tree export, exact training scaler, two sequence model weights, a logistic stacking head, temperature parameters, feature order and example window. The NumPy implementation evaluates all four without PyTorch, scikit-learn or XGBoost. The sample represents a historical close, with SELL, WAIT and BUY probabilities. A rejected forecast prints ABSTAIN.

```bash
python -m pip install -r requirements-lite.txt
python benchmark_local.py
python infer.py results/walk/BTCUSDT/2025-10-01/bundle --repeat 300
python infer.py results/walk/XAUUSD/2025-10-01/bundle --repeat 300
```

To score a custom window, add `--input window.json`. Supply eight consecutive feature vectors, oldest to newest, in the order listed in model.json. The complete release can rebuild features from raw data with pandas. For example, use the following commands after Linux setup.

```bash
.venv-cpu/bin/python replay.py results/walk/BTCUSDT/2025-10-01/bundle --save window.json
.venv-cpu/bin/python replay.py results/walk/XAUUSD/2025-10-01/bundle --at 2025-12-31T20:15:00Z
```

Add `--csv minutes.csv` to use a local file with timestamp, open, high, low, close and volume. Use matching UTC minute-open candles for the same feed. Include exchange volume for BTC. Use Dukascopy BID candles for gold. Use epoch milliseconds, microseconds or ISO UTC timestamps consistently. Include enough history for 200 completed four-hour bars and eight adjacent decisions. Use the original history from January 2024 to reproduce the same indicator state. CSV input is read into RAM, so use bounded samples on the N4020. The replay refuses missing or incomplete decision windows. It has no live-data connection.

## Validate data or create another study

```bash
source .venv-cpu/bin/activate
python launch.py download
python launch.py prepare --trial
python launch.py prepare
python crosscheck.py
python audit_ticks.py
python -m unittest discover -v
```

Download verifies local SHA-256 manifests and reuses completed months. For a network rebuild use a separate copy with empty data and snapshots folders. Node.js 24 LTS with npm is required for missing Dukascopy files. The pinned client uses public BID data and stops on access errors. Respect the providers' terms and request limits. Price checks use provider hourly candles and bid ticks for disputed hours. Fresh provider revisions can change a snapshot. Keep original downloads to reproduce this release. The sources are [Binance spot archives](https://data.binance.vision/), [Dukascopy](https://www.dukascopy.com/swiss/english/marketwatch/historical/) and [dukascopy-node](https://www.dukascopy-node.app/).

Copy `experiment.json` for a custom configuration. Set a new name. Adjust the frames, delay, horizon, thresholds, cost assumptions, random seed, sequence length, tree depth and rounds, neural width, learning rate, patience, epoch count or batch size. Keep frames unique, widths divisible by four and dates at UTC month starts. Retain separate trial and walk dates. Use a fresh period after 2025 for any new performance claim. The following example assumes the data dates are unchanged and the new file has a new name.

```bash
python launch.py prepare --config my-study.json --snapshots my-snapshots --trial
python launch.py prepare --config my-study.json --snapshots my-snapshots
python launch.py trial --config my-study.json --snapshots my-snapshots
python launch.py walk --config my-study.json --snapshots my-snapshots
python launch.py report --config my-study.json --snapshots my-snapshots
```

Use the same custom arguments on resume. Run `download --config my-study.json` first when extending history. A new snapshot hash or changed configuration blocks accidental reuse of old results. Avoid training multiple jobs into the same directory.

## Inspect the files

| Location | Contents |
|---|---|
| results/walk/comparison.csv | Per-market, per-fold and pooled model metrics |
| results/walk/trades.csv | Model decisions, fills, realized profit, adverse excursions and intratrade drawdown |
| results/walk/comparison.json | Full precision, recall, Brier scores, reliability bins, confidence controls and baselines |
| results/walk/ASSET/DATE | Predictions in Parquet, split boundaries, runtime, checkpoint and local export |
| results/trial | Real pilot and validation-only model size comparison |
| snapshots/walk/ASSET/manifest.json | Per-month counts, hashes, missing sessions and exact feature schema |
| data/raw | Minute prices, provider information and progress logs |
| data/hourly and data/tick_checks | Hourly comparisons and tick evidence |
| legacy | Preserved v0.2 project and frozen January–March BTCUSDT experiment |

To reproduce the earlier baseline separately, use the instructions inside `legacy/README.md`. Its data folder is independent. Only the initial historical price data were reused. Its model outputs were excluded from v0.3 fitting.
