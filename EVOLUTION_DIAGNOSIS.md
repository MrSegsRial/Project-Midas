# Evolution • investigation before redesign

**The apparent 64-bar win does not establish directional skill.** On 35,019 decisions, 6,594 directional argmaxes got the sign right exactly 50% of the time. Conditional outcomes are noisy and overlapping. The positive filtered return comes from one quarter and turns negative without the best trade.

## Evidence and reproduction

Source [TEST-RESULTS at 750dab8](https://github.com/MrSegsRial/TEST-RESULTS/tree/750dab873ba1e2074b1cae13f6c4b84882c5d0af/MIDAS-v0.6). Verified both part manifests and restored archives by ordered concatenation, matching the full SHA-256 digests in evo/diagnose.py and passing ZIP CRC checks. The previous eight runs all matched the corresponding prediction hashes in the new eleven. These are eleven unique runs, not nineteen. No checkpoint code ran. The diagnostic recomputes signed returns from actual entry and exit, checks labels against strict ±22 bp and checks report accuracy, trade count and net return. The archives do not include a counterfactual horizon series.

See [experiments.json](evidence/experiments.json) for every run and model, including raw probabilities where present, distributions, entropy in nats, MCC, confusion, precision, recall, macro F1, exact temporal cuts and convergence. [breakdowns.csv](evidence/breakdowns.csv) groups by confidence, regime, realized trailing volatility, trend ADX, UTC hour, trading session, minutes since known release, sign, agreement and holding time. Session bit values are NY 1, London 2, Tokyo 4. Gross bp is signed movement across all directional argmaxes including theoretical SELL, net bp deducts 22 bp per hypothetical signal. These overlapping observations are descriptive. The trades and net columns instead use single-position long-or-cash accounting. All holds were 60 minutes after a 15-minute execution delay. No conclusions about other horizons follow from these runs.

## Forecast funnel

| Run | Accuracy | Always WAIT | Accepted BUY | Rejected directions | Trades | Net |
|---|---:|---:|---:|---:|---:|---:|
| 8 Q1 |50.46%|47.23%|86|2,952|30|−6.07%|
| 32 Q1 |50.31%|47.23%|86|2,834|29|−2.68%|
| 64 Q1 |49.84%|47.23%|70|3,200|31|+2.86%|
| 96 Q1 |50.28%|47.23%|113|3,008|39|−5.32%|
| 64 Q2 |56.12%|55.45%|0|1,137|0|0%|
| 64 Q3 |64.46%|64.63%|0|392|0|0%|
| 64 Q4 |52.56%|51.02%|0|1,795|0|0%|

64-bar pooled accuracy 55.78% vs 54.62% WAIT. Balanced accuracy 39.66%, macro F1 0.370, MCC 0.163, log loss 0.940, ECE 1.52%. Actual SELL/WAIT/BUY counts were 7,818 / 19,127 / 8,074. Predictions were 1,527 / 28,425 / 5,067. SELL recall was only 6.43% against BUY 22.60% and WAIT 89.95%. There were 15,447 confident waits and 19,502 low-confidence abstentions including 6,524 rejected directions. All 70 qualifying directions were BUY, 39 blocked by occupancy. This asymmetry precedes spot execution. Of 31 trades, 29 were classified high volatility, one bearish, one sideways. No bullish trades.

The 70 accepted BUYs all fell in [0.55, 0.60). 44 had a positive sign, averaging 23.05 bp gross before overlap removal, barely above 22 bp. The 341 directional calls immediately below the cutoff averaged −0.06 bp gross. The 31 executable trades compounded to +10.10% gross, +2.86% net, −3.93% at double costs and −0.67% excluding the best. Removing the cutoff produced −95.51% net. These are retrospective sensitivity tests, never a threshold search. Choosing 64 after looking at four Q1 runs introduces selection bias.

## Why confidence changes

Positive temperature scaling preserves the ordering of logits. The median maximum probability was 52.46% with 5th and 95th percentiles 36.24% and 82.42%. The upper tail comes from WAIT. Entropy averaged 0.956 versus log(3) of 1.099 for uniform probabilities. Q1 temperature 0.95 increased accepted directions from 38 to 70 and trades from 19 to 31. Q2–Q4 had zero accepted directions **before and after** temperature scaling. Q2 log loss worsened from 0.94489 to 0.94635. Q4 improved from 0.97226 to 0.97192. Calibration is neither a universal improvement nor the main cause of inactivity. Both average ensembles had zero accepted directions over the year.

WAIT prevalence shifted from 47.23% to 64.63% to 51.02% across Q1, Q3 and Q4. Fit loss fell as ORACLE validation loss deteriorated after epoch one in all four 64-bar runs. For example Q2 training fell from 1.0134 to 0.9370 while validation rose from 1.0118 to 1.0628. This supports early overfitting. The first combined fold had 33 constant features including 24 masks. Overregularization, insufficient history, label noise near the cost boundary and insufficient sequence memory remain competing hypotheses. Neither a softmax defect nor a particular causal driver was established.

Medium Q1 combined ORACLE traded 14 times for +3.70% vs MIDAS 73 times for −2.89%. Technical ORACLE made +0.55% on 17 trades vs −17.46% on 80 for MIDAS. The stack learns class likelihood on one preceding month and changes which decisions cross the cutoff. It never optimizes net return. The 64-bar ORACLE made just one trade all year for −0.36%. Earlier favorable ORACLE results do not transfer reliably to other configurations.

## Actual history

[Verified monthly partition inventory](evidence/coverage.json) records exact start, end, count, absence and hash. Gaps include scheduled closures. No prices from 2026 were used.

| Instrument | First UTC minute | Last UTC minute in 2025 | Rows |
|---|---|---|---:|
| BTCUSDT | 2017-08-17 04:00 | Dec 31 23:59 |4,374,557|
| ETHUSDT | 2017-08-17 04:00 | Dec 31 23:59 |4,374,556|
| XAUUSD | 2022-09-01 00:00 | Dec 31 21:58 |1,181,289|
| EURUSD | 2024-01-01 22:00 | Dec 31 21:58 |744,769|

All eleven jobs used BTC manifest 8d8ae1d6… with 70,175 decisions on the 2024–25 snapshot. Earlier files on disk were never selected. Technical warmup, missing-interval filtering and the matched 96-bar context put the first sequence fit at 2024-02-04 07:45 UTC. Q1–Q4 had 23,004 / 31,836 / 40,476 / 49,212 fit rows, ending in Sep 2024, Dec 2024, Mar 2025 and Jun 2025 respectively. The next three calendar months were early stopping, stacking and calibration. Overlapping labels were purged at each edge. Each quarterly evaluation had 8,635 / 8,731 / 8,827 / 8,826 rows. Medium references used 23,092 fit rows with 8-bar context. Both smoke jobs used truncated 1,536-row fits and 512-row evaluations. Downloading data alone never changes a frozen dataset.
