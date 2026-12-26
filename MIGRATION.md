# Preserving research history

Use a new directory and [GPU.md](GPU.md) for the normal upgrade. The v0.6 folder remains the authority for its own weights and runs. `upgrade7.py` copies six verified snapshot files plus audited BTC and, where present, gold training files. It checks the old manifest hashes, verifies every referenced file and refuses to overwrite differing data. It never imports serialized trainer state from another release. The original BTC manifest starts with 8d8ae1d6. A different vintage cannot be called an equivalent reproduction.

## Fallbacks

If dependencies are unavailable, use a CUDA-enabled PyTorch 2.7+ environment with Python 3.11 or 3.12. In a fresh MIDAS07-GPU folder use `bash setup_linux.sh cuda` then `source .venv-cuda/bin/activate`. The CPU alternative is `bash setup_linux.sh cpu` followed by `source .venv-cpu/bin/activate`. These install dependencies. On Kaggle use the existing environment with compatible packages in a writable working directory and attach verified inputs. Only set `free_compute=true` and hourly rate zero for genuinely free compute.

If only snapshots exist, start in a clean extraction. Use the first command with a local folder or the old GPU ZIP. With no argument the existing migration tool downloads a checksum-pinned v0.5 GPU ZIP once.

~~~bash
python migrate.py /workspace/MIDAS06-GPU
python -m sentinel prepare
python evolution.py check
~~~

Compare the new manifest hash with the original using `sha256sum runs/sentinel/training/BTCUSDT/manifest.json`. A changed economic vintage or different Parquet encoding may change the bytes. Retain both versions. Do not edit hashes to force equivalence.

## Longer histories

The standard upgrade uses approximately 110 MiB of data and retains the frozen 2024–25 decision sample. For Stage 6, choose **one** of the first two commands. The first requires a v0.5 Complete extraction containing all raw partitions or its ZIP. The second contacts public archives and resumes month by month. Skip both if the local raw partition tree is already complete.

~~~bash
python migrate.py /workspace/MIDAS05-Complete --raw
python chronos.py update BTCUSDT --start 2017-08-17
python chronos.py inventory
python expand.py BTCUSDT --start 2017-08-17 --frames 15 60 240
python evolution.py stage 6 3m --config evolution.local.json --plan
~~~

The measured BTC raw, expanded snapshot and training directories used about 156, 154 and 117 MiB respectively. Keep several GB available for caches, checkpoints and environments. Expansion concatenates arrays in RAM. Use a research workstation. The Lite source inventory records the development machine's coverage. It does not imply that those minutes are installed on the laptop. Review `dataset.json` for actual eligibility.

For cross-market research, `python feeds.py ETHUSDT` uses verified local ETH history. `python feeds.py VIX --csv /path/to/vix.csv` requires a legitimate CSV with `available_utc,value`, second-resolution UTC Z timestamps and pre-2026 data only. Set `defaults.cross` to e.g. `{"ETHUSDT":{"path":"runs/feeds/ETHUSDT.csv","ttl":14}}`. TTL is minutes. Existing supported labels include XAGUSD, DXY, WTI, SPY and QQQ ETF proxies, VIX, DGS2, DGS10, BTC_FUNDING and BTC_OI. No external source has been silently substituted. Missing optional datasets require omitting that comparison. Returns near zero or for signed rates can be unstable.

Rebuild distributions from Git with `python release7.py .. --previous ../MIDAS_v0.6_Lite.zip` after reproducing the CPU fixtures, CHRONOS reviews and report. The previous Lite hash is pinned. Only allowlisted outputs are included. Timestamps and telemetry make regenerated package hashes run-specific.
