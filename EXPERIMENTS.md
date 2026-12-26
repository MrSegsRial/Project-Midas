# Development evidence · Evolution

**There is no reliable evidence of improved directional performance or after-cost profitability.** The only full-year v0.7 runs here were inexpensive logistic controls. All specialist trials use short CPU samples. No GPU was started.

## Frozen v0.6 comparison

See [the prior GPU investigation](EVOLUTION_DIAGNOSIS.md) for all eleven unique experiments. At 64 bars MIDAS scored 55.78% against 54.62% WAIT. Its 6,594 directional argmaxes got the return sign right exactly 50% of the time. The return of +2.86% after costs came from 31 Q1 trades. Dropping the best gives −0.67%, doubling the 22 bp cost gives −3.93%. The 70 accepted predictions were all BUY before applying the spot execution rule.

## Matched annual history experiment

Rebuilt BTC with `expand.py` from 4,374,557 real UTC minutes. It contained 291,627 candidate bars. The first eligible Q1 fit starts September 19, 2017 at 21:45 UTC under eight-bar context with the one-bar embargo. Expansion gave 243,461 / 252,293 / 260,933 / 269,669 fit rows in Q1 through Q4. Each quarterly regression used eight fixed inputs, a separately fitted StandardScaler and multinomial logistic regression with C=0.01. No quarterly outcome determined selection. The test verified exact timestamps and labels against the archived 64-bar MIDAS predictions for all 35,019 decisions. The historical control differs from the neural system in both features and training, so the within-control rows isolate history most clearly.

| Fit history | Accuracy | Directional argmax count | Sign accuracy there | Log loss |
|---|---:|---:|---:|---:|
| 3 months | 56.00% | 3,630 | 52.12% | 0.9558 |
| 6 months | 55.95% | 3,364 | 51.93% | 0.9554 |
| 12 months | 55.98% | 3,351 | 52.22% | 0.9546 |
| 24 months | 55.88% | 3,278 | 51.07% | 0.9536 |
| 36 months | 55.72% | 2,887 | 50.78% | 0.9542 |
| 60 months | 55.69% | 2,374 | 51.73% | 0.9561 |
| Expanding | 55.52% | 1,999 | 51.53% | 0.9589 |
| Archived MIDAS | 55.78% | 6,594 | 50.00% | 0.940 approximately |

A modest classification gain over always-WAIT is plausible on these development data. The three-month control improved accuracy by 1.38 percentage points over WAIT. Its difference against v0.6 was only +0.22 points, with an unadjusted paired 95% block interval of −0.15 to +0.59 points and Holm-adjusted one-sided p≈0.83. No history length beat v0.6 convincingly. All seven had worse log loss. The expanding control scored 85.71% on Q3 sign guesses, just six correct out of seven. These argmax counts include unexecutable SELL and overlapping outcomes. No portfolio claim follows.

See [fold metrics and time boundaries](evidence/window_probe.json) and [paired comparisons](evidence/window_pairs.json). The key 0 means expanding. Reproduce with `python window_probe.py --results ../TEST-RESULTS/MIDAS-v0.6` after migration, expansion and archive setup.

## Short CPU trials

Each ordinary smoke trial fits on 1,536 rows and evaluates 512 late-quarter decisions. The v0.6 CPU Stage 1 control and v0.7 Stage 0 had identical Q1 evaluation timestamps and labels from March 26 at 14:45 through March 31 at 22:30 UTC. Fit preprocessing, architectures and calibration splits differ. The comparison measures the joint pipeline change.

| Trial | Accuracy | Always WAIT | Balanced | Log loss | MIDAS trades |
|---|---:|---:|---:|---:|---:|
| v0.6 CPU control | 50.59% | 50.59% | 33.33% | 1.0952 | 0 |
| v0.7 Q1 | 50.59% | 50.59% | 33.33% | 1.0401 | 0 |
| Q1 seed 123 | 50.59% | 50.59% | 33.33% | 1.0598 | 0 |
| Q1 volume | 50.39% | 50.59% | 33.20% | 1.0335 | 0 |
| Q2 | 77.93% | 77.93% | 33.33% | 0.8330 | 0 |
| Q3 | 74.41% | 74.41% | 33.33% | 0.7347 | 0 |
| Q4 | 71.29% | 71.29% | 33.33% | 0.7877 | 0 |

On Q1, MIDAS ECE fell from 15.27% to 7.82% but the entire prediction vector still favored WAIT. ORACLE's conditional up head got 51.38% on actual meaningful moves. Its three-class argmax got seven of nine directional signs right, with only 1.76% coverage. PROPHET executed two simulated trades and lost 1.82%. The central 80% forecast interval covered only 58.01% with mean width 0.547 percentage points. The independent two-logit baseline traded 52 times and lost 10.94%. The ordinary linear classifier traded 72 times and lost 13.54%. Higher activity alone did not help. The MLP gating comparator reached its iteration limit. Treat its output as unconverged.

## Historical CHRONOS trial

Three Q2 CPU jobs used the last 1,536 eligible training rows plus 128 randomly replayed older observations from before the three-month window. All evaluated the same Q2 slice. From scratch, warm transfer and frozen-trunk tuning produced log losses of 0.7715, 0.7369 and 0.7219 respectively. Their accuracies were 77.93%, 77.73% and 77.93%. Each had zero MIDAS trades. Transfer retained the prior schema, while the fresh fit selected its own inputs. This small, confounded comparison cannot justify promotion. No candidate was approved.

## Reproduce a bounded check

Run in the migrated research package with default CPU settings.

~~~bash
python evolution.py campaign quick
python evolution.py resume
python evolution.py stage 1 v06-8
python evolution.py stage 9 q2
python evolution.py stage 9 q3
python evolution.py stage 9 q4
python evolution.py stage 9 seed123
python evolution.py stage 5 volume
python replay7.py "$(basename "$(ls -d runs/evolution/jobs/0-smoke-* | head -1)")"
python validate7.py
python evolution.py export
~~~

These runs are already included in Lite as nine specialist jobs plus legacy examples. Stage 1 writes to the separate legacy Lab. Full validation requires locked GPU settings, multiple seeds, regime breakdowns and a future authorized holdout. No settings were chosen using 2026.
