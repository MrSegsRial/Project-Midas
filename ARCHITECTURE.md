# Architecture

| Component | Data flow and boundary |
|---|---|
| `history.py`, `market.py`, `expand.py` | Verified UTC monthly partitions to frozen decision bars and one-minute path data through 2025. |
| `sentinel/dataset.py`, `atlas.py`, `evo/data.py` | Point-in-time inputs, optional groups, trailing context, fit-only feature screening. Outcomes are constructed separately. |
| `evo/net.py` | Lazy batched trailing windows. Continuous targets use separate fit means and scales. Missing conditional targets do not contribute gradients. |
| `evo/train.py` | SCOUT trees, ORACLE and PROPHET specialists, held-out stack, temperature calibration, policy choice, portable parity, immutable-by-receipt job. |
| `evo/evaluate.py`, `risk.py` | Paper ledger from observed minute paths, baseline and paired uncertainty metrics. |
| `chronos.py` | Explicit review and rollback of local research pointers. |
| `evo/web.py`, `sentinel/evolution.html` | Read-only local dashboard and bounded replay. |

SCOUT sees contemporaneous inputs and historical structure when enabled. It optimizes three-class probabilities. A shallow ExtraTrees competitor provides a nonlinear control. SCOUT importance ranks up to ten gain leaders by change in validation log loss after a random circular time shift. Aggregated means and deviations mix the runs present. Inspect individual folds before interpreting stability.

ORACLE estimates movement, conditional upside and signed return. PROPHET additionally models range, timing and volatility through its own heads. With `shared=true` each network predicts the union of tasks using its own shared trunk. The independent controls use two logistic fits and separate ridge models. The architecture controls include linear, left-padded dilated temporal convolutions, GRU, LSTM and Transformer with sinusoidal positions. The causal requirement is at the final token. All input tokens have closed by that time.

MIDAS combines three raw class triplets in fixed SCOUT, ORACLE, PROPHET order, with SELL/WAIT/BUY within each. Logistic stacking sees only distinct later observations. Temperature fits one scalar per expert and stack on a subsequent segment. Competitors include equal, inverse-loss via softmax of negative validation loss, regime-specific weighting, disagreement shrinkage towards uniform, boosted stacking and an MLP predicting which expert assigned greatest probability to the true class. The latter two also consume forecast, regime, quality and economic context. Contextual competitors can use macro context even on technical-only expert runs. Use the primary stack for strict feature comparisons.

The portable bundle scores the three specialists plus the calibrated logistic stack, auxiliary outputs and tree rules. Competitor fits and policy backtests remain research outputs. `weights.npz` is numeric, loaded with pickle disabled. `model.json` records feature order, time spacing, tasks, scales and temperatures. `example.json` contains a prepared historical sequence. The predictor rejects gaps and feature changes. Job ID includes settings, input version and implementation digests. Model version fingerprints the exported weights and schemas. Receipts cover reports, forecasts, miniature replay, logs and released weights. Resumable trainer checkpoints stay local.
