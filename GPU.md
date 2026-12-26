# v0.4 preparation before GPU rental

Keep the GPU off. The following CPU commands use the Complete repository, a clean Python 3.12 environment and the bundled data. Run from the extracted root. Use a fresh copy for exact replay and leave the collector stopped until the manifest is frozen.

~~~sh
python -m pip install -r requirements-base.txt
python -m sentinel stats
python -m sentinel reactions --assets BTCUSDT XAUUSD
python -m sentinel prepare --horizons 1 4 16 96
python -m sentinel smoke
~~~

Inputs and labels are written to runs/sentinel/training/ASSET. Read the manifest before training. The version sentinel/1 records column order, source and dataset hashes, missing counts, horizon availability and four expanding chronological folds. Training data stop before 2026-01-01 UTC. Existing 2025 outcomes were investigated during v0.3. They are development data. Do not select hyperparameters on a final holdout. Keep 2026 market prices and later market observations sealed.

~~~python
from sentinel.dataset import load
x, y, (fit, stop, stack, calibrate, validate) = load(
    "runs/sentinel/training/BTCUSDT", "combined", 4, 0
)
~~~

Use technical, sentinel or combined for matched comparisons. The returned matrix is float32 with missing macro values zeroed alongside explicit masks. Index with the returned arrays. Never substitute a contiguous range for valid rows. Use fit rows only to estimate normalization, retain binary masks, and never feed labels or evaluation metadata into predictors. Targets use the same whole-bar delay and strict time-continuity checks as v0.3. Horizons count 15-minute bars. Unavailable horizons appear in the manifest. For sequence models construct trailing sequences from contiguous inputs and recheck the history length if it differs from v0.3. Freeze an immutable copy of each manifest, input and label file for any later experiment.

The adapter is independent of parameter count. Labeled datasets are ready for future 25,000–20 million parameter experiments. Count trainable parameters, benchmark small configurations first and log memory and checkpoints. The v0.3 launcher below still trains technical inputs only. A future experiment must explicitly consume this loader, handle the new input widths and masks, and verify exports before any large run. No full neural comparison, CUDA test or continual training was requested for v0.4.

## v0.3 single RTX 3090 runbook

**Current status** — CPU trials and all eight CPU folds finished. This workspace has PyTorch 2.7.1+cpu, no NVIDIA device and no nvidia-smi. The GPU preflight failed as expected. CUDA acceleration, AMP, GPU utilization logging, wall time and export agreement on an RTX 3090 remain unverified. No rental was created and no credits were spent.

The CPU results give no financial reason to rent hardware. If you later approve a GPU run, the purpose of the first run is compatibility testing. The 2025 period has already been evaluated on CPU, so GPU repetition tests the implementation only.

## Prepare before starting a paid clock

Use the complete release. With the archive extracted, the following paths are ready to transfer. No market download is needed on the GPU.

- The top-level Python files, configuration, comparison.template, requirements files and shell scripts.
- Both `snapshots/trial` and `snapshots/walk` with their manifests and Parquet files.
- The prebuilt GPU input ZIP contains exactly this subset. Its root directory is MIDAS03. Copy that ZIP to the already authorized Linux machine as `/workspace/MIDAS_v0.3_GPU_input.zip`. No credentials belong inside the ZIP.

Use a single RTX 3090 with a CUDA-enabled PyTorch 2.7 or newer environment, Python 3.11 or 3.12, venv, working NVIDIA driver and a few GB of writable disk. Start in an empty project location. If an incomplete run already exists, keep its directory and skip extraction.

## First run on already approved hardware

```bash
cd /workspace
python3 -m zipfile -e MIDAS_v0.3_GPU_input.zip .
cd /workspace/MIDAS03
export CUDA_VISIBLE_DEVICES=0
bash setup_linux.sh cuda
.venv-cuda/bin/python launch.py check --device cuda
bash run_study.sh cuda trial 10
```

The setup script creates an isolated environment that can see the template's PyTorch installation. It checks the NVIDIA device, XGBoost build and unit tests. The trial requires exactly one visible RTX 3090. It trains GPU SCOUT and a single mixed-precision epoch of each sequence model at both widths on the small real training splits. The logistic stack and scalar calibration run on CPU. Autocast must produce FP16 logits, the loss must stay finite and at least one optimizer step must succeed per network. The export check compares NumPy and training outputs. The launcher refuses a silent CPU fallback.

Review `runs/awakening/cuda/trial/comparison.html`, `spec.json`, `progress.jsonl`, and the two dated `done.json` files. Confirm positive amp_steps, the expected GPU, validation losses and export errors below 0.00002. The trial should finish with success.json. If it fails, preserve the log and stop the instance before debugging offline. Do not leave it running during a long review.

## Four-quarter replay

Only proceed within the approved time and cost. From the same directory, the exact commands are below.

```bash
cd /workspace/MIDAS03
export CUDA_VISIBLE_DEVICES=0
bash run_study.sh cuda walk 30
```

To read status in a second shell, use the following commands.

```bash
cd /workspace/MIDAS03
.venv-cuda/bin/python launch.py status --device cuda
tail -n 12 runs/awakening/cuda/walk/progress.jsonl
nvidia-smi
```

To resume, rerun the same command. If moving machines, restore the entire runs directory and matching inputs and software first. On a new invocation the deadline restarts. The program checks time between model fits and batches. It cannot interrupt a driver stall, a tree fit in progress, package setup or reporting. The limit never stops provider billing.

## Save outputs and end the rental

```bash
cd /workspace/MIDAS03
python3 -m zipfile -c ../MIDAS_GPU_results.zip runs experiment.json
python3 -m zipfile -t ../MIDAS_GPU_results.zip
```

Download the archive, verify it locally and destroy the rental in the provider console. Check for continuing storage charges. There is no programmatic shutdown or payment integration.

A ten-minute trial and a thirty-minute replay together would cost roughly $0.11–$0.13 in **compute alone** at the quoted $0.17–$0.20 per hour if they took the full forty minutes. Real rates, provisioning time, downloads, storage, transfer and idle time can add charges. The $10 ceiling is a planning limit. It is neither permission to spend nor a software-enforced cap.
