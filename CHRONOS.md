# CHRONOS · local lifecycle

Run review operations in the training environment. Lite reads saved research state. There is no scheduler daemon or automatic training. The model pointer only identifies a local research champion. Nothing here deploys externally.

~~~bash
python chronos.py inventory
python chronos.py status
JOB=$(basename "$(ls -d runs/evolution/jobs/0-smoke-* | head -1)")
python chronos.py review "$JOB"
python chronos.py status
~~~

`inventory` verifies raw partition hashes, timestamp order, boundaries and overlaps, records coverage and computes dataset IDs. See [migration](MIGRATION.md) for resumable downloads. Updating raw files never alters a frozen training snapshot. Build a separate dataset after review. Retain model directories, dataset manifests, receipt hashes and registry together.

`review` verifies the job and compares first and second halves of historical predictions. Measures include out-of-range feature fraction, high-volatility share, confidence, calibration, abstention, conditional sign accuracy, true class frequencies and prediction frequencies. Missing direction scores remain undefined. Absolute changes above `drift_delta` flag review. These are descriptive alarms without statistical significance guarantees. Model age is measured from creation. Set `chronos.schedule` to manual, weekly, monthly or drift. Weekly means seven days, monthly uses review_days. These settings mark due reviews when invoked. They never start a job.

Run `python replay7.py JOB_ID` using the actual CPU Q1 Stage 0 ID to compare full fit, warm transfer and frozen-backbone retraining. For custom trials set `transfer` to full, warm or fine, specify `parent` for transfer and choose a later fold of the same frozen market and compatible architecture. Neural transfer uses the parent's selected features, normalizer and non-head weights. Heads initialize anew. SCOUT, stack and calibration refit. A positive `months` rolls the fit window, zero expands. `replay` samples older eligible rows without replacement before the rolling edge. Inspect actual fit dates. Cross-vintage transfer is deliberately limited.

Eligibility requires a non-smoke job, finite policy-validation metrics, log loss at or below 1.1, ECE at or below 0.12 and improvement over the fitted class-prior log loss. A challenger must have comparable asset, label, horizon, source, policy block and settings, and meet the configured log-loss gain against the champion. Criteria are configurable research checks. For a later vintage, compare candidates on a newly established common cohort in a separate workspace. Review drift and economic evidence manually before any decision.

An eligible job requires `python chronos.py promote JOB_ID --approve` with its actual ID. Use `python chronos.py rollback` to restore a verified predecessor. Optional `auto_rollback` defaults off and only runs on explicit review of an alerting champion with an approved predecessor. No external deployment is supported. Keep independent backups. Digests detect changed files, but this directory is not a tamper-proof database.
