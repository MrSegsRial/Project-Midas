# v0.5 GPU guide

**No rental is authorized.** Proceed only after separate approval. Billing can continue after Ctrl+C, SSH disconnect, timeout or stopping the instance. Never rely on the script to stop billing.

## Prepare and transfer

From a clean Complete checkout on Windows build the GPU ZIP using Python alone. Skip the build if you already have MIDAS_v0.5_GPU.zip. It includes frozen BTC and gold snapshots, code and the economic seed.

~~~powershell
python package_gpu.py
$Server = Read-Host "SSH host from the authorized instance"
$Port = Read-Host "SSH port"
scp -P $Port .\MIDAS_v0.5_GPU.zip "root@$($Server):/workspace/"
ssh -p $Port "root@$Server"
~~~

Choose one RTX 3090, 32–64 GB RAM, a CUDA PyTorch 2.7+ image with Python 3.11/3.12 and venv, and room for checkpoints. Confirm the SSH fingerprint. In Linux run once.

~~~sh
cd /workspace
python3 -m zipfile -e MIDAS_v0.5_GPU.zip .
cd MIDAS05
bash setup_ascension.sh
source .venv-cuda/bin/activate
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
nvidia-smi
~~~

## Run one stage and review

Enter the total hourly USD rate and cumulative spend including setup before every job. The $10 limit is an estimate. Startup, downloads, XGBoost fits, evaluation, storage, network charges and idle time can overrun soft limits. Keep a reserve. Monitor billing independently.

~~~sh
run_midas() {
  read -rp 'Hourly USD rate: ' rate
  read -rp 'Total USD already spent: ' spent
  python ascension.py "$@" --rate "$rate" --spent "$spent" --budget 10 --minutes 15
}
run_midas 0
~~~

Review GPU identity, CUDA, FP16 and export checks before proceeding.

~~~sh
run_midas 1 --size small
~~~

Stage 2 alternatives. Run one line at a time. Keep seed, horizon, asset and fold matched.

~~~sh
run_midas 2 --mode technical --fold 0 --seed 42
run_midas 2 --mode sentinel --fold 0 --seed 42
run_midas 2 --mode combined --fold 0 --seed 42
~~~

Stage 3 needs expanded inputs. Build them locally before rental per ASCENSION.md. From PowerShell transfer the folder after extracting the GPU package.

~~~powershell
scp -P $Port -r .\runs\expanded "root@$($Server):/workspace/MIDAS05/runs/"
~~~

In Linux choose 2, 5, 10 or 20 years when available. Omit --years for expanding history. Optional half-life uses days.

~~~sh
run_midas 3 --data runs/expanded/training --years 2
run_midas 3 --data runs/expanded/training --half_life 365
~~~

Stage 4 and optional stage 5 are independent. Check actual parameter counts in done.json and review learning curves before scaling. Do not run large experiments without approval.

~~~sh
run_midas 4 --size medium
~~~

~~~sh
run_midas 5 --size large
~~~

In a second SSH terminal monitor progress.

~~~sh
cd /workspace/MIDAS05
nvidia-smi
tail -f runs/lab/*/progress.jsonl
~~~

After interruption reconnect, return to /workspace/MIDAS05, activate the environment, redefine run_midas and repeat the same command with updated spending. Do not extract again. A completed fold is reused. Neural recovery starts after the last complete epoch. XGBoost restarts incomplete fits. If out of memory reduce batch in a new config and pass --config FILE. Successful folds auto-export. Stage 6 verifies a selected export. Archive results afterward.

~~~sh
ls runs/lab
read -rp 'Job directory name: ' job
python ascension.py 6 --job "runs/lab/$job"
python bench5.py "runs/lab/$job/bundle"
python -m zipfile -c /workspace/midas-results.zip runs/lab
~~~

Download from PowerShell in the Lite folder. Use only trusted archives.

~~~powershell
scp -P $Port "root@$($Server):/workspace/midas-results.zip" .
python -m zipfile -t midas-results.zip
Expand-Archive .\midas-results.zip -DestinationPath .\incoming -Force
.\IMPORT_LAB.bat
.\RUN_SENTINEL.bat
~~~

Choose option 1 and open Training Lab. Verify your backup. **End the rental in Vast.ai under Instances.** Identify the correct ID and destroy that instance once all files are safe. Confirm it is gone and check remaining volumes and billing. Destruction deletes local data. No shell command here controls the provider.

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
