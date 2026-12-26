# Campaign reference

Run from the research package root. For CPU tests omit `--config evolution.local.json`. CPU jobs always use smoke limits. With GPU enabled, start by following [GPU.md](GPU.md). Every stage accepts `--plan` before execution. Use one active queue per directory. A new campaign archives the previous queue under `runs/evolution/queues`.

~~~bash
python evolution.py stage 0 --config evolution.local.json
python evolution.py stage 1 --config evolution.local.json
python evolution.py stage 2 --config evolution.local.json
python evolution.py stage 3 --config evolution.local.json
python evolution.py stage 4 --config evolution.local.json
python evolution.py stage 5 --config evolution.local.json
python evolution.py stage 6 --config evolution.local.json
python evolution.py stage 7 --config evolution.local.json
python evolution.py stage 8 --config evolution.local.json
python evolution.py stage 9 --config evolution.local.json
python evolution.py stage 10 --config evolution.local.json
~~~

Each line is a separate choice. Use `python evolution.py stage 3 tcn --config evolution.local.json` for one named variant. The exact names are in `evolution.json`. Recommended order is compatibility, original controls, standard loss, a single weighted or alternative label comparison, specialist architecture, horizon, ablations, history, aggregation, robustness. Defer capacity until useful validation evidence exists. Review between stages. Freeze the chosen settings explicitly in a copied configuration before stage 9. No test score selects the next configuration.

| Stage | Purpose |
|---|---|
| 0 | One epoch, 1,536 fit and 512 test rows, export and recovery |
| 1 | Preserved v0.6 8 and 64 context controls with 96 matched warmup, stored under runs/lab. GPU runs use original small settings. CPU runs are smoke controls. |
| 2 | Standard, weighted, balanced sampling, focal, smoothing, costs and movement labels |
| 3 | GRU, LSTM, causal TCN, linear, Transformer, shared tasks and regression losses |
| 4 | 15, 30, 60, 120, 240, 480 and 1,440 minute forecasts |
| 5 | Base and individual advanced groups |
| 6 | 3, 6, 12, 24, 36, 60 months, expanding or 365-day half-life, expanded root required |
| 7 | Micro to medium in one queue, only advance when the preceding tier beats fit-prior log loss on the policy validation block. Larger tiers must be added explicitly. |
| 8 | Compare stacks, specialists and policies within the same run |
| 9 | Four quarterly folds on seed 42 and four additional Q1 seeds, no hidden grid |
| 10 | Summary CSV, JSON, Markdown, importance dispersion, seed summaries and current failure states |

`campaign quick` runs 0 and 10. `standard` runs 0, 1, 2, 3, 8, 10. `full` includes all stages and requires expanded data. Use `python evolution.py campaign standard --config evolution.local.json --plan`. Similar reference settings occur in several stages to isolate comparisons. Job names are part of the identity. Only identical completed IDs skip fitting. Controls appear in the legacy Training Lab and export controls directory. Inspect their performance separately.

## Configuration

* Set `seq` to 8, 16, 32, 64, 96, 128, 192, 256, 384 or 512. Set `match` to the longest sequence under comparison for every trial. Confirm identical test indices. For a different decision base first build it with `expand.py`. For example `python expand.py BTCUSDT --start 2024-01-01 --base 5 --frames 5 15 30 60 240` requires raw history. Set data to runs/expanded-5/training, base to 5 and use divisible horizons and frame lengths. Strict missing-bar checks may leave too few rows.
* `tier` chooses widths 24, 68, 132, 232, 360, 560 for micro, tiny, small, medium, large and experimental. Width must divide evenly across attention heads. Actual counts depend on the network, input schema and frozen weights. Review the reported parameters. Tier names are approximate. Start small.
* Configure `optimizer` as Adam or AdamW. Schedules are cosine, plateau or constant after warmup. Configure weight decay, layers, dropout, batch, gradient accumulation, clipping and patience. Set `weights` by head name, for example `{"return":1.5,"upper_time":0.5}`. Class penalties use SELL/WAIT/BUY order. Trees use round and patience controls. Binary losses apply to neural binary heads. Equalized sampling or class weights derive from fit counts only.
* Use `months=0` for expanding history, positive months for rolling and `half_life` in days for optional recency weighting. The data source limits expansion. Seeds 42, 123, 456, 789 and 1337 are defined in the defaults and Stage 9.
* A CUDA probe checks Torch, XGBoost, float32 and FP16 capability. Training falls back to FP32 if FP16 fails the probe. VRAM estimates constrain batches. On a specialist Torch OOM, the runner halves the batch and retries under a changed job ID. Other allocation failures can require manual reduction. Preserve the previous job. Export matching never relaxes on retry.
* `python evolution.py resume --config evolution.local.json` reuses the persisted queue. Configuration, data and code must stay fixed for checkpoint reuse. A neural checkpoint restores the last complete epoch including optimizer, scaler, scheduler and RNG. The best validation epoch supplies the export. Only resume locally created trusted checkpoints. The queue saves failures. Controls and trainer weights remain on the training host.
* `python evolution.py export` writes EVOLUTION_RESULTS.zip. Keep a dated copy before exporting again. Individual receipts and task logs remain in runs. The compute ledger uses a local exclusive lock and reserves estimated remaining time. Checkpoints, temporary files and generated datasets stay out of development Git.
