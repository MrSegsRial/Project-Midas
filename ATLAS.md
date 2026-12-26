# ATLAS • closed-candle research features

Run the Windows Lite dashboard with RUN_INSIGHT.bat and select ATLAS. The included March 2025 BTC replay uses a tiny CPU integration run. Drag to move, scroll to zoom, use the timeline for historical playback and hover to inspect a bar. The panel shows saved probabilities only at matching decision closes. Other chart timeframes still refer to the model's base decision interval. Training gain describes SCOUT splits across the fitted trees. It cannot explain an individual neural forecast.

## Timing contract

`atlas.compute` accepts ordered unique UTC **close** timestamps and open, high, low, close and volume only. The market downloader stores minute **open** times. Convert those with features.bars before ATLAS. Models receive identical ordered columns and explicit missing flags for ATLAS and optional cross inputs. All training transformations use fit rows. Zero replaces an unavailable value after its mask is produced. Stored grades, regimes and forward targets are excluded from feature generation.

1, 5, 15, 30, 60, 240, 1,440 and 10,080 minute bars are supported. Aggregate only multiples of the source timeframe. Calendar days use UTC midnight, weeks Monday UTC. Exact constituent counts are required. An incomplete FX day or week can be unavailable. Missing higher bars expire at the next due close. Eight-hour session extremes use UTC, while inherited exchange session flags and forex/gold daily technical aggregation in expand.py use IANA time zones. Rolling ATLAS indicators count observed bars across closures. Neural sequences reject a gap anywhere in the trailing window. The replay compresses closures and recomputes a bounded chart history. Long-lived levels near its start can differ from full-history training. Use portable.py for exact model reconstruction.

## Definitions and limitations

The numerical definitions live in atlas.py. Customize internal and external radii, width and lookback n in insight.json under options.atlas_options. Defaults are 2, 8, 0.25 and 32. The ATR proxy is a 14-bar simple mean of true range.

| Group | Definition |
|---|---|
| structure | Confirm the center extreme over 2r+1 bars on the last bar only. Ties prefer the latest. Compare with the previous confirmed price for HH, LH, HL or LL. A first close crossing the prior confirmed high or low is a signed break. Same direction or initial breaks are BOS. Opposite breaks invalidate the trend and mark CHoCH. A flip moving more than one ATR also marks MSS. Strength is signed breaks per bar over 24 observations. |
| zones | Last internal high and low with dynamic half-width 0.25 ATR. Count later intersections, elapsed bars, strongest observed close rejection and exponential age decay. Two successive closes beyond the band confirm role reversal. A later touch holding on the far side is a retest. A return through the near side flags failure. |
| liquidity | Similar confirmed levels within the band flag a potential pool. An excursion beyond the previous level closing back inside is a sweep. An associated wick over half the range flags a stop-run proxy. A three-bar gap requires low above high two bars ago or its mirror. Track remaining distance, partial and complete fills for the newest gap in each direction. A prior opposing candle preceding a body over one ATR closing beyond that candle is a block candidate. A later touch or breach marks mitigation or invalidation. Range position uses trailing extrema. |
| action | Body engulfment, strict inside and outside ranges, wick above two thirds, body within one tenth of range, signed runs and four-bar exhaustion. Similar pivots flag double extremes. Three same-side pivots with near-equal shoulders and a middle extreme beyond the tolerance form a candidate. Contracting eight-bar extrema flag triangles. Similar high and low displacement within half an ATR flags channels. |
| trend | OLS of trailing log closes against time, squared correlation, two residual-deviation bands and distance from the previous fit projected one step. EMA 9, 50 and 200 alignment, persistence and reversals. Divergence compares signs of eight-bar changes in price and RSI, MACD or momentum. |
| statistics | Lag-one correlation, skew, excess kurtosis, volatility, absolute return clustering, relative volatility rank, binary sign entropy, log ratio of 8-step to 1-step volatility divided by log 8, standardized distance to mean, drawdown and change in adjacent means. The short-scale Hurst proxy and change score are descriptive. Volume anomalies are enabled for Binance in the launcher. |
| alignment | Last closed structure trend at base, hourly, four-hour, daily and weekly resolutions where possible. Agreement uses the absolute mean of available signed trends. Dispersion and number available accompany it. |

No OHLC pattern demonstrates institutional activity, stop locations or actual order flow. Some groups are correlated and raw price levels can be nonstationary. Test a group against the control on matched timestamps. Do not interpret a chart label as a trade.

## Export replay

```bash
JOB=$(ls -td runs/lab/*/ | head -1)
python replay_atlas.py "$JOB"
python insight.py zip
```

Use --root runs/with-pce/training or the matching expanded dataset root when needed. Each frame exports at most 600 bars. The server only lists local replay files under 8 MiB. Training builds the cache using the market snapshot, feature implementation, options and feed digests. Change options.cache to false to bypass it. Incremental collection reuses monthly partitions. ATLAS recomputes on a changed snapshot. Streaming indicator state is still future work.
