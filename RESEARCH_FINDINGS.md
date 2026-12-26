# MIDAS v0.6 • Diagnosis of the v0.5 experiments

**ORACLE is worth retesting. The evidence is too concentrated for deployment.** A four-quarter BTC spot simulation saw technical ORACLE win 15 of 23 trades, with activity on only 13 UTC exit dates. Combined ORACLE won 16 of 25 across 11 dates. Neither traded in Q2 or Q3. All 2025 results are development evidence. No 2026 price data entered this review.

## Independent reconstruction

Run in a training environment with the original files outside Git. For RAR5 on Debian or Ubuntu install the system libarchive runtime if missing. The optional Python wrapper is needed only for RAR.

```bash
python -m pip install libarchive-c
python audit_folds.py /path/to/MIDAS_STAGE2_RESULTS.zip
python audit_folds.py /path/to/4-BTCUSDT-*.rar
```

The scripts stream selected data members. No uploaded PyTorch checkpoints, executables or XGBoost models are loaded. NumPy reads only numeric stack parameters with pickle disabled. The audit checks SHA-256 receipts for predictions, recomputes simple returns from entry and exit prices, checks symmetric label boundaries, and compares calculated metrics against each report. An archive's own hashes check consistency, not provenance. The original files remain private. The aggregate log in audit-results.txt includes prediction digests.

The class order is SELL, WAIT, BUY. Values strictly below −22 bp and above +22 bp become directional. Exact boundaries are WAIT. Forecast accuracy counts **every** argmax, including low-confidence predictions. A trade requires a BUY with maximum probability at least 0.55 and an empty position at decision time. Entry is the open one bar later, exit four bars after entry. The compound multiplier is one plus the simple return less 0.0022. No shorts. SELL proposals are counted before spot execution. Reported gross and double-cost results hold the trades fixed.

## Stage 2 • supplied Q1 only

The ZIP contains one fold for each of three feature sets, Jan 1 through Mar 31, 2025. There are 8,635 rows per run, with 2,261 SELL, 4,078 WAIT and 2,296 BUY outcomes. Always WAIT scores 47.23%. The reported 55.84% technical and 55.90% combined accuracies, 39.51% combined balanced accuracy and 3.13% SELL recall are **not reproduced in this archive**. The two stated net returns do match. Other Stage 2 quarters would be needed to test the full-year interpretation.

| MIDAS inputs | Accuracy | Balanced | SELL recall | Accepted SELL / BUY | Trades | Gross | Net | Double cost |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Technical | 50.57% | 42.47% | 0.88% | 0 / 98 | 35 | +3.86% | −3.84% | −10.98% |
| Combined | 50.33% | 42.52% | 1.50% | 0 / 124 | 51 | +8.79% | −2.76% | −13.09% |
| SENTINEL | 42.73% | 36.32% | 0% | 0 / 0 | 0 | 0% | 0% | 0% |

Combined MIDAS called SELL 81 times before gating, with 34 correct. Of the true SELL rows it called WAIT 1,240 times and BUY 987 times. The historical fit block reconstructed from the frozen snapshot contained 5,866 SELL, 10,925 WAIT and 6,301 BUY labels. The November stack block had 766 SELL and 910 BUY labels. The data show moderate imbalance and a broad cost-neutral class. They do not explain the full directional collapse. Both macro-only neural models called WAIT on all 8,635 rows.

## Stage 4 • eight medium runs

The four purged quarters contain 8,635, 8,731, 8,827 and 8,826 decisions per configuration. Pooled counts are 7,818 SELL, 19,127 WAIT and 8,074 BUY. **Always WAIT scores 54.62%** and 33.33% balanced. Scores below use row-weighted pooled accuracy and compounded returns, with no selection based on test-period scores.

| Inputs and model | Accuracy | Balanced | SELL recall | Accepted SELL / BUY | Trades | Win | Net |
|---|---:|---:|---:|---:|---:|---:|---:|
| Technical SCOUT | 55.90% | 39.16% | 8.67% | 1 / 149 | 53 | 45.28% | −10.48% |
| Technical ORACLE | 55.96% | 38.33% | 6.73% | 0 / 69 | 23 | 65.22% | +9.59% |
| Technical PROPHET | 55.85% | 39.08% | 1.47% | 0 / 0 | 0 | — | 0% |
| Technical MIDAS | 55.79% | 39.24% | 6.56% | 0 / 309 | 86 | 34.88% | −22.09% |
| Combined SCOUT | 55.52% | 39.27% | 7.73% | 0 / 449 | 151 | 35.10% | −37.93% |
| Combined ORACLE | 55.48% | 40.06% | 7.81% | 0 / 71 | 25 | 64.00% | +8.43% |
| Combined PROPHET | 51.22% | 38.98% | 2.10% | 0 / 0 | 0 | — | 0% |
| Combined MIDAS | 55.57% | 39.41% | 6.06% | 0 / 234 | 70 | 41.43% | −14.00% |

### What changed the outcome

* **Confidence and direction.** Combined MIDAS chose SELL 1,542 times, WAIT 28,411 and BUY 5,066. The cutoff retained 0 SELL, 15,133 WAIT and 234 BUY. BTC spot rules are applied afterwards. Positive scalar temperature scaling preserves argmax. Stage 2 combined PROPHET went from two raw accepted BUYs to none after temperature 1.521. Stage 4 PROPHET had zero raw accepted directional signals in every fold. Recalibration alone cannot explain Stage 4 inactivity.
* **Stack instability.** Combined Q1 BUY-minus-SELL logit coefficients on the three SCOUT inputs were −1.965, +0.260, +1.787. The corresponding ORACLE coefficients were +0.226, −0.605, +0.462. Q4 SCOUT coefficients changed to +0.449, +0.053, −0.458. Correlated probabilities and a short stacking month make attribution uncertain. This supports testing shrinkage and agreement rules. All 70 combined MIDAS trades occurred in Q1. Gross +0.34% became −14.00% after fees and −26.31% at double costs. Technical MIDAS already lost 5.83% gross. The combined simple average and validation-weighted average each made just three trades, +0.45% net and −0.18% without the best trade.
* **Regime dependence.** In Q3 technical ORACLE reached 64.64% accuracy with 34.13% balanced accuracy and zero trades. WAIT alone scored 5,705 / 8,827 or 64.63%. That illustrates why a nominal 60–65% target can be misleading. Combined SCOUT concentrated 128 of 151 trades in Q4. Quarter effects and market regimes are distinct. The saved reports retain within-fold regime breakdowns.
* **Overfit risk.** All eight Stage 4 ORACLE runs had their best validation loss in epoch one. Combined Q3 training loss fell from 1.0073 to 0.9219 as validation loss rose from 1.0051 to 1.1518. The early-stopping checkpoint is important. PROPHET already had learned position vectors initialized to zero. Initialization initially leaves the preceding tokens exchangeable, and the last token remains distinguished by the readout. Test fixed sinusoidal encoding and longer memory independently. Eight 15-minute observations cover two hours. The archives cannot establish that extending memory improves results.
* **Fragility.** Technical and combined ORACLE gross returns were +15.25% and +14.53%. At double cost they ended at +4.20% and +2.64%. Removing the best UTC exit day leaves +6.79% and +4.72%. A descriptive circular seven-day block bootstrap of realized daily factors including idle days gives 95% ranges of +0.66% to +22.33% and +1.42% to +18.75% (4,000 draws, seed 42). These condition on the few observed trade clusters, ignore selection across experiments and retraining variability, and do not establish an out-of-sample edge.
* **SENTINEL.** The supplied combined Q1 report lists 33 constant fit columns among 48 macro inputs. All 24 missingness masks were constant, eight values entirely unavailable (three surprise fields, three PCE fields and two Treasury changes), and one stale flag flat. Rates and CPI did vary. The seed contains zero consensus forecasts. FRED yield snapshots have knowledge dates after the evaluation window. Backdating them would leak revisions. There are nine original PCE prints through 2025 in the original seed, starting January 2025. The optional 22-release BEA supplement drops the constant count to 30, keeping the remaining omissions explicit. The BLS fallback remains intact.

### Decision

Retain ORACLE and the full v0.5 stack as references. Compare directional recall, probability scoring, coverage, regime stability and trading costs before reviewing profit. Keep the cutoff fixed for initial comparisons. All trading remains simulated. No accuracy, profit or hardware-speed guarantee follows from this study.
