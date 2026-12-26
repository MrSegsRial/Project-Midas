# v0.7 · Linux upgrade and first campaign

The preserved instance was left untouched. These instructions are for a future user-authorized session. A stopped machine can still incur storage charges. Check the actual total rate and remaining balance independently. This software cannot start or stop provider billing.

## Reuse an existing installation

In an existing Linux terminal, use the location of the **original extracted v0.6 GPU folder** as OLD. The example assumes the earlier default layout. Keep this shell active. Choose a new clean directory if Evolution already exists.

~~~bash
set -e
cd /workspace
OLD=/workspace/MIDAS06-GPU
test -f "$OLD/runs/sentinel/training/BTCUSDT/manifest.json"
test ! -e MIDAS07-GPU
URL=https://raw.githubusercontent.com/MrSegsRial/Project-Midas/downloads-v0.7
curl -fSL --retry 3 "$URL/MIDAS_v0.7_GPU.zip" -o MIDAS_v0.7_GPU.zip
curl -fSL --retry 3 "$URL/MIDAS_v0.7_SHA256.txt" -o MIDAS_v0.7_SHA256.txt
grep 'MIDAS_v0.7_GPU.zip$' MIDAS_v0.7_SHA256.txt | sha256sum -c -
unzip -tq MIDAS_v0.7_GPU.zip
unzip -q MIDAS_v0.7_GPU.zip
cd MIDAS07-GPU
if [ -f "$OLD/.venv-cuda/bin/activate" ]; then source "$OLD/.venv-cuda/bin/activate"; fi
export NVIDIA_TF32_OVERRIDE=0 CUDA_VISIBLE_DEVICES=0
bash setup_evolution.sh "$OLD"
~~~

The setup script verifies both dependencies and existing inputs, copies the frozen snapshots and prepared tables into the new folder, runs tests and checks a CPU data slice. It leaves prior results and checkpoints in place. If the instance had a different active Python environment, activate it before setup. Follow [MIGRATION.md](MIGRATION.md) for missing inputs or incompatible dependencies.

## Configure once

The following creates a local configuration and keeps the shipped default CPU-only. Enter actual hourly cost, already spent USD across previous sessions outside this new ledger, and a soft per-command time limit in minutes. The default cumulative research cap is $10. Keep headroom. If you carry over `runs/compute.json` manually, exclude amounts already in that ledger from prior spending.

~~~bash
python -c 'import json,pathlib; p=pathlib.Path("evolution.local.json"); c=json.loads(pathlib.Path("evolution.json").read_text()); c["cpu"]=False; c.update(hourly_usd=float(input("Actual hourly USD ")),prior_usd=float(input("Prior USD outside this ledger ")), minutes=float(input("Minutes per command "))); p.write_text(json.dumps(c,indent=2))'
~~~

## First GPU run

~~~bash
python evolution.py check --config evolution.local.json
python evolution.py campaign quick --config evolution.local.json --plan
python evolution.py campaign quick --config evolution.local.json
python evolution.py status --config evolution.local.json
python evolution.py export
~~~

The check must report CUDA and the expected GPU. Stage 0 runs a small fit, restores the neural checkpoints and verifies portable forecasts with absolute tolerance 0.00002 and zero relative tolerance. Keep TF32 off. A failure is a failed experiment. Preserve its logs. No automatic relaxation is supported. If interrupted, return to the directory, reactivate the same environment and use `python evolution.py resume --config evolution.local.json`.

## Review and continue

Read `runs/evolution/summary/report.md` and the individual `report.json`. For a longer trial first run Stage 1 and a single Stage 2 variant. The full list is in [TRAINING.md](TRAINING.md).

~~~bash
python evolution.py stage 1 --config evolution.local.json
python evolution.py stage 2 standard --config evolution.local.json
python evolution.py report
python evolution.py export
sha256sum EVOLUTION_RESULTS.zip
~~~

From a second shell in the same folder use `python evolution.py status --config evolution.local.json`, `tail -f runs/evolution/jobs/*/progress.jsonl` or `nvidia-smi -l 5`. A terminal may disconnect. Use tmux if installed. Never expose the local dashboard to the public Internet.

## Retrieve results

On Windows PowerShell in the download directory, using the host, username and port shown by your existing SSH instructions, run

~~~powershell
$RemoteHost = Read-Host "SSH hostname"
$Port = Read-Host "SSH port"
scp -P $Port "root@${RemoteHost}:/workspace/MIDAS07-GPU/EVOLUTION_RESULTS.zip" .
Get-FileHash .\EVOLUTION_RESULTS.zip -Algorithm SHA256
~~~

Compare the hash to Linux. Drag the ZIP onto `IMPORT_EVOLUTION.bat` in Lite. For transfer without curl the reverse command is `scp -P $Port .\MIDAS_v0.7_GPU.zip .\MIDAS_v0.7_SHA256.txt "root@${RemoteHost}:/workspace/"`. Skip the curl lines in that case.

After saving results, stop any running training cleanly, confirm files are backed up and use the provider console to verify the intended instance state and charges. Stopping Python or disconnecting SSH does **not** stop instance billing. Preserve the existing workspace and check storage billing separately.

The sections below are prior-version instructions.

---

# Insight v0.6 • GPU and CPU guide

This software does not rent or stop instances, handle provider credentials or place orders. Use an already authorized environment. **Stopping Python does not end Vast.ai billing.** Check actual charges and terminate unused resources in the provider console. A paid run is optional.

## 1. Prepare

In an existing Linux terminal with Python 3.11 or 3.12, a compatible CUDA PyTorch 2.7+ image, venv and unzip, download the small package directly. A CPU host can use the same ZIP. Work in a new directory.

```bash
mkdir -p ~/midas06 && cd ~/midas06
URL=https://raw.githubusercontent.com/MrSegsRial/Project-Midas/downloads-v0.6
curl -fL --retry 3 "$URL/MIDAS_v0.6_GPU.zip" -o MIDAS_v0.6_GPU.zip
curl -fL --retry 3 "$URL/MIDAS_v0.6_SHA256.txt" -o sums.txt
grep 'MIDAS_v0.6_GPU.zip$' sums.txt | sha256sum -c -
unzip -q MIDAS_v0.6_GPU.zip
cd MIDAS06-GPU
```

If using Windows to upload instead, open PowerShell in Downloads. Enter the host and port shown in your existing SSH connection details. Keep this shell for the return transfer. This example assumes root and a writable /workspace on that Linux instance.

```powershell
$RemoteHost = Read-Host "SSH host"
$Port = Read-Host "SSH port"
scp -P $Port .\MIDAS_v0.6_GPU.zip "root@${RemoteHost}:/workspace/"
ssh -p $Port "root@$RemoteHost"
```

```bash
cd /workspace
unzip -q MIDAS_v0.6_GPU.zip
cd MIDAS06-GPU
```

**For CUDA**, run the following. setup_insight.sh checks the device, installs Python dependencies, runs offline tests, restores the checksum-verified original market files and prepares SENTINEL.

```bash
export CUDA_VISIBLE_DEVICES=0 NVIDIA_TF32_OVERRIDE=0 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
bash setup_insight.sh cuda
source .venv-cuda/bin/activate
python insight.py list
```

If you uploaded the original GPU ZIP too, replace the setup line with `bash setup_insight.sh cuda ../MIDAS_v0.5_GPU.zip`. With no local ZIP, migrate.py downloads the approximately 61 MiB original archive once. Already verified snapshots are reused. Allow several GB for dependencies, data, cache and experiments. Keep at least 10 GB free beyond the image for an initial GPU session.

**CPU alternative** for workstation smoke tests only

```bash
bash setup_insight.sh cpu
source .venv-cpu/bin/activate
python insight.py 0 integration --cpu
```

**Kaggle** on a compatible Python and PyTorch image can use an extracted writable copy in /kaggle/working. Install requirements with `python -m pip install -r requirements-base.txt xgboost==3.0.4`. Then run `python migrate.py /kaggle/input/midas/MIDAS_v0.5_GPU.zip` with the actual attached path, `python -m sentinel prepare` and `python -m unittest discover`. Set CUDA_VISIBLE_DEVICES=0 and NVIDIA_TF32_OVERRIDE=0 before starting Python. The notebook must have the required files or internet access. Use an explicit zero rate only for free compute as described below.

## 2. Configure one budget

In the activated environment, enter the actual hourly total including expected charges, the amount already spent outside this ledger, and a per-command time limit. The cumulative cap defaults to USD 10. This is a local estimate with cooperative time checks. Allow margin for setup, transfers, idle time and non-interruptible operations. A process killed mid-run can leave a conservative reservation. Reconcile runs/compute.json against your bill before starting another session. Carry the ledger forward across machines or account for past spend in prior_usd once. Never count it twice.

```bash
python - <<'PY'
import json
from pathlib import Path
p=Path('insight.json')
c=json.loads(p.read_text())
c['hourly_usd']=float(input('Actual all-in USD per hour, 0 only for free compute > '))
c['free_compute']=c['hourly_usd']==0
c['prior_usd']=float(input('Prior USD outside runs/compute.json > '))
c['minutes']=float(input('Maximum minutes per job > '))
p.write_text(json.dumps(c,indent=2))
PY
```

## 3. Choose one command at a time

Start with the compatibility test. Verify the detected GPU, TF32 off, whether FP16 was actually used, successful AMP updates, measured rows/s, peak memory and export errors. The name of the device does not determine eligibility. FP32 is used if the FP16 probe fails. The training job fails if XGBoost falls back unexpectedly. The 2e−5 absolute export tolerance is unchanged. Preserve the log if the run fails. Never bypass the check.

```bash
python insight.py 0 check
python insight.py 0 integration
```

The second command exercises all ATLAS groups, GRU, sinusoidal positions, auxiliary tasks and competitors at smoke size. Review before more work. For a first paid comparison prioritize the medium reference on the same fold and seed. Every line below is an independent choice. Avoid running the entire list unattended.

| Stage | Example command | Purpose |
|---|---|---|
| 1 | `python insight.py 1 medium-technical --fold 0 --seed 42` | Stage 4 reference |
| 1 | `python insight.py 1 medium-combined --fold 0 --seed 42` | Add original SENTINEL |
| 1 | `python insight.py 1 combined --fold 0 --seed 42` | Stage 2 reference |
| 2 | `python insight.py 2 8` | Matched context control |
| 2 | `python insight.py 2 32` | Eight hours of context |
| 2 | `python insight.py 2 64` | Sixteen hours |
| 2 | `python insight.py 2 96` | One day |
| 3 | `python insight.py 3 weighted` | Compare with standard, balanced, focal, binary, volatility and multitask separately |
| 4 | `python insight.py 4 structure` | Compare with control and then other groups individually |
| 5 | `python insight.py 5 combined --data runs/with-pce/training` | Run python pce_archive.py prepare first |
| 5 | `python insight.py 5 cross` | Prepare ETHUSDT.csv as in INSIGHT.md first |
| 6 | `python insight.py 6 sine` | Compare with reference, gru and regularized |
| 7 | `python insight.py 7 compare` | Independent and ensemble scores |
| 8 | `python insight.py 8 walk --fold 1 --seed 43` | Repeat one fixed design across folds 0–3 and seeds 42, 43, 44 as budget allows |
| 9 | `python insight.py 9 verify --job "$JOB"` | Rebuild 24 windows and compare exports against saved probabilities |

Stages 2–8 default to **small** architecture. To hold size constant, set options.size to medium for those experiments. Use a separate config with --config to freeze the design before broader validation. Stage 8 does not inherit earlier winners. Check spec.json before combining jobs. Pass the same --data path to Stage 9 as during fitting. The stage number in the job folder belongs to the underlying v0.5 engine. See config.experiment for the v0.6 stage and variant.

For a short benchmark, time Stage 0 once. It prints observed throughput. Do not extrapolate that result to full epochs without measuring them. CUDA memory recommendations are estimates. On a neural allocation failure the manager can retry a smaller batch under a new configuration ID. For Stage 0, CPU exhaustion or an XGBoost allocation error, stop and inspect memory. Try a smaller architecture or dataset. Jobs with changed settings never share checkpoints.

## 4. Monitor, resume and return results

A second shell can watch the current job. Change into the same project directory first. Inspect the printed ID, especially if several runs exist.

```bash
JOB=$(ls -td runs/lab/*/ | head -1)
echo "$JOB"
cat "$JOB/status.json"
tail -f "$JOB/progress.jsonl"
```

Ctrl+C on tail ends monitoring only. To resume, repeat the exact training command with the same config, dataset and runs directory. Completed epochs and completed SCOUT models are reused. Incomplete tree fits restart. Completed receipts are checked and skipped. Copy the private runs directory securely before moving machines if resumption is required. Never resume untrusted checkpoints.

After completion run the following from the activated training environment. Use the correct JOB path, and append --data to the verification and --root to replay for non-default datasets.

```bash
JOB=$(ls -td runs/lab/*/ | head -1)
python insight.py 9 verify --job "$JOB"
python replay_atlas.py "$JOB"
python insight.py zip
unzip -tq INSIGHT_RESULTS.zip
sha256sum INSIGHT_RESULTS.zip
cp INSIGHT_RESULTS.zip ~/MIDAS_RETURN.zip
```

The results ZIP includes portable weights, reports, predictions, comparison.json, optional replay and ledger. It excludes PyTorch checkpoints. Use the original PowerShell window for download and compare the SHA-256 against the server.

```powershell
scp -P $Port "root@${RemoteHost}:/root/MIDAS_RETURN.zip" .\INSIGHT_RESULTS.zip
Get-FileHash .\INSIGHT_RESULTS.zip -Algorithm SHA256
Expand-Archive .\INSIGHT_RESULTS.zip -DestinationPath .\MIDAS06-Lite\incoming\lab
cd .\MIDAS06-Lite
.\IMPORT_LAB.bat
.\RUN_INSIGHT.bat
```

Verify the reports and model hashes locally. Close SSH with `exit`. In Vast.ai open Instances, identify the correct rental, destroy it only after saving required data, then confirm removal and inspect billing and any separate storage charges. The scripts cannot do this. On Kaggle save the output and stop the session.

---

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
