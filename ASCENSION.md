# Operation Ascension • Phase 1

Extract Lite in a new folder. Keep v0.4 for rollback. Install Python 3.12 x64 on PATH, run INSTALL_SENTINEL.bat once, then RUN_SENTINEL.bat option 1. Open Training Lab from SENTINEL. Option 2 starts a collector and dashboard. Option 4 starts the collector alone. If another collector owns this cache use option 1. To migrate an existing private cache stop v0.4 and copy the entire runs/sentinel folder before launching.

## Windows diagnostics

~~~bat
.venv-sentinel\Scripts\python.exe -m sentinel stats
.venv-sentinel\Scripts\python.exe -m sentinel collect --only BLS
.venv-sentinel\Scripts\python.exe -m sentinel collect --only BLS_API
type runs\sentinel\collector.log
~~~

A 403 means access was refused. Look for the filename in the log. An ICS failure suppresses further requests to the same provider for that cycle. The separate official API supplies observations only. Earlier releases stay readable. Cached means no fresh download was necessary. Check observation dates even after successful retrieval. Age warnings use 14 days for weekly and daily series, 85 for monthly and 180 for quarterly. Forecasts stay missing without a verified source.

## Complete edition

Use a clean Linux checkout with Python 3.11 or 3.12.

~~~sh
bash setup_linux.sh cpu
source .venv-cpu/bin/activate
python -m sentinel prepare
python ascension.py 0 --cpu
python -m sentinel serve --open
~~~

ascension.py extends the v0.3 engine. launch.py retains the original studies. The default snapshots cover BTC and gold in 2024–25. For expanded history use HISTORY.bat on Windows or the following commands. Install Node.js 22 LTS with npm for Dukascopy.

~~~sh
python history.py BTCUSDT
python history.py ETHUSDT
python history.py EURUSD
python history.py XAUUSD
python expand.py BTCUSDT --start 2018-01-01 --frames 1 5 15 30 60 240 1440
~~~

Select month boundaries with --start and --end exclusive. Repeat to resume at the missing month. Downloaded months are hashed. Review missing minutes under runs/history including approximate expected sessions in New York time. Holidays are not modeled. Never round irregular timestamps or fill gaps. GitHub omits newly generated partitions. The workspace Complete ZIP includes them. The expanded builder writes runs/expanded/training and runs/expanded/snapshots. Use a larger machine for long histories. Monthly resampling bounds intermediate work but the final data and minute tables still grow with history. Required base is 15 minutes. Daily sessions must be complete and may leave too few samples. Check constant_fit_features in report.json. No advantage from more indicators is assumed.

## Interpretation

All views use the same eligibility gate, including the original eight-bar history requirement. Normalization uses fit samples only. The next block sets early stopping and loss-based weights. Another fits the logistic stack on previously unseen labels. A fourth sets temperatures. Only the fifth measures performance. Crossing labels are purged. Use --fold 0 through 3 individually. 2025 is development data. The final market holdout begins January 2026.

The three classes use the same round-trip cost band as simulation. BTC and ETH are long-only spot. ETH and EUR inherit BTC and gold assumptions respectively unless costs_bps is overridden in the config. Proportional financing defaults to zero. Gross and double-cost stress keep actions fixed. Directional accuracy uses eligible sides before resolving overlaps. Trade wins use simulated net returns. Approximate accuracy intervals resample roughly 96-decision blocks 500 times. Auxiliary Ridge fits measure return, absolute movement and forward RMS 15-minute returns in bp. Joint neural multi-task fitting and quantization remain future work.

Use Bundle.named with exact ordered feature names, chronological Unix-second decisions, finite vectors from sentinel.dataset.load and the exported schema. Missing macro inputs use zero plus masks. A raw quote is insufficient. Lite can install NumPy with RUN_WINDOWS.bat option 3. Use python lab.py compare, python lab.py select JOB_ID and python lab.py rollback for manual registry references. lab.observe logs probabilities and the proportion of inputs beyond three training standard deviations. lab.outcome accepts a return only once its horizon has passed. No automatic promotion or continuous retraining is present.
