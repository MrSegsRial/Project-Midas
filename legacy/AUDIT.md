# Review of the supplied v0.1

Reviewed MIDAS_v0.1.zip, SHA-256 `1114957ab2c65fe68394a5dcaca6d14669aff6ac9ede14fdbc797c76ee450043`. The larger RAR was inaccessible. The four original tests passed on Python 3.12 before editing. The ZIP had no trained weights or market history.

| Area | Evidence in v0.1 and impact | v0.2 response |
|---|---|---|
| Input | download silently removed every nonnumeric Binance timestamp. A cached path alone counted as success. Import replaced prior CSV history. | Validate full records, digest source and stored partitions, save provenance and gap counts, merge compatible imports and reject conflicts. |
| Missing data | Reproduced an infinite volume passing clean and a missing minute volume being counted as a partial sum. A missing higher bar allowed the old one at its next close. | Strict finite checks, unknown volume propagation, strict close-time expiry. |
| Memory and warm-up | One month of continuous minutes produced zero rows with the default crypto frames because daily EMA200 needed 200 days. All years were concatenated before resampling. | Resample in UTC monthly partitions, bound the requested feature window, make long timeframes explicit and record the selected schema. |
| Leakage | Closed-bar indexing and the original target purge were useful. However sklearn could take a random early-stop subset, test label coverage determined run eligibility, and sequence stride was guessed. | Use explicit chronological folds with purging, fit-only preprocessing, declared cadence, and no class-based rejection of the test data. |
| Simulation | The same instant was used for the final observation and fill. Future P&L was recorded on entry. Shorts on spot omitted borrowing. | Delay execution, account at exit and restrict spot to long or cash. Explain costs and remaining limitations in every report. |
| Training | Baseline used a different classifier than full SCOUT. Old output files could be reused across runs. A partial epoch could be evaluated as complete. The CLI lacked a reproducible short real-data path. | Use XGBoost for SCOUT, separate run directories, checkpoint complete epochs and supply a fixed CPU recipe. |
| Portability | Unpinned npx and executable lookup were fragile on Windows. The batch file checked only the original test module. | Pin the provider client, resolve npx.cmd, support offline import and use test discovery. |

No evidence of an order submission path was found. The project remains simulation only. See README for scope and verification limits.
