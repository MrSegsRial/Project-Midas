# Evolution · release guide

Start with the [investigation](EVOLUTION_DIAGNOSIS.md). The archived model's Q1 profit disappears when its best trade is removed. In Q2–Q4 there were no eligible directional calls even before calibration. A useful next experiment separates movement detection, direction conditional on a move, and how much the move could be worth after costs.

## Windows Lite

1. Keep the v0.6 folder intact. Verify the archive with `Get-FileHash .\MIDAS_v0.7_Lite.zip -Algorithm SHA256` in PowerShell and compare against the release checksum. Extract into a new directory.
2. Install Python 3.12 64-bit with **Add python.exe to PATH**. In `MIDAS07-Lite` run `INSTALL_EVOLUTION.bat` once with Internet access for NumPy and timezone data. Run `RUN_EVOLUTION.bat`. It binds only to 127.0.0.1, without a background collector. The old `RUN_SENTINEL.bat` still offers provider collection.
3. Open http://127.0.0.1:8765/evolution and choose the **0-smoke** job. Change model, use play/pause and the replay slider, zoom, drag, inspect a candle and toggle overlays. The Intelligence Center and Advanced ATLAS share the chart and clock. Forecast bands illustrate return quantiles anchored to the decision close. Execution starts later. Trade markers refer to the selected simulation. The value explanation refers to the Value policy. Realizations appear on hover only once the replay clock reaches exit.
4. Training Lab 2.0 shows all model scores and checkpoint telemetry. Refresh to update. CHRONOS lists source inventory and the actual job split separately. Performance filters experiments and exports CSV/JSON. Fixed cutoff sensitivity covers the four primary models. For regime slices select Recorded policy. A missing metric means unavailable. Aggregate results describe the whole development sample even during replay.
5. Drag a trusted `EVOLUTION_RESULTS.zip` onto `IMPORT_EVOLUTION.bat`, or place it next to the script and double-click. Refresh. Completed specialist jobs are checked and staged individually. Existing model IDs cannot be overwritten. Queue state, controls, review decisions and approvals stay separate. Hashes detect corruption, they cannot authenticate a sender. Import only your exports.
6. For a local inference benchmark in PowerShell from Lite use

~~~powershell
$Job = Get-ChildItem .\runs\evolution\jobs\0-smoke-* -Directory | Select-Object -First 1
$env:OPENBLAS_NUM_THREADS = '1'
.\.venv-sentinel\Scripts\python.exe -m evo.portable "$($Job.FullName)\bundle"
~~~

Models score **prepared historical windows**. The main dashboard reads precomputed data and never requires PyTorch. Recomputing raw features, training and drift review require the research dependencies. Stop the server with Ctrl+C.

## Research workflow

Use [GPU.md](GPU.md) and [TRAINING.md](TRAINING.md). Keep one workspace per data vintage. Read [EXPERIMENTS.md](EXPERIMENTS.md) and [VALIDATION.md](VALIDATION.md) for what constitutes evidence. Compare only matched timestamps, objectives and costs. Record failures as well as strong runs. All outputs are local research artifacts. There is no trading account or cloud management interface.

Known gaps include unmeasured GPU runtime and Windows resource use, incomplete macro vintages, exploratory decision policies, unvalidated large tiers, and absence of external forward validation. The optional learned gate reached its iteration limit during small runs. No stage promotes a model automatically.
