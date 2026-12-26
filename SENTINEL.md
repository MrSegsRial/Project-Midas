# SENTINEL 0.4

SENTINEL is MIDAS's economic data layer. It maintains an event calendar, computes features known at each decision and measures historical reactions. It has no broker connection, signal execution, training scheduler, billing code or GPU dependency.

## First launch on Windows

1. Download **Lite** for the dashboard and old model viewer, **Complete** for research or **Standalone** for the calendar alone. Right-click the ZIP, choose **Extract All** and open the folder.
2. Install 64-bit Python 3.12 from python.org. Select **Add Python to PATH**. Double-click **INSTALL_SENTINEL.bat** once. Initial installation needs internet for the time zone database.
3. Double-click **RUN_SENTINEL.bat** and choose **1** for saved data. Keep the command window open. The page opens at [127.0.0.1](http://127.0.0.1:8765/). **Comparison** opens the 2025 v0.3 report in Lite and Complete.
4. Choose **2** for a background refresh alongside the dashboard. Choose **3** for one update or **4** for collection alone. Close the window or press Ctrl+C to stop. A refresh of the page reads SQLite. A collector polls the providers. A stale or missing source can leave gaps.
5. For optional background operation create a Windows Task Scheduler task at sign-in pointing to **WATCH_SENTINEL.bat** in this folder. Select “Do not start a new instance”. Use option 1 for viewing while it runs. Disable the task to stop automatic updates. Use one collector per folder.

The countdown uses the computer clock. Keep it synchronized. Times switch between Istanbul and UTC. Replay input always uses UTC. For example, enter 11 January 2024 at 13:29 UTC and search for CPI. Compare with 13:31. A dash marks a missing value. The dashboard shows cached provider data, never a streaming quote. Replay freezes time and suppresses future outcomes and full-period charts. Provider health and storage always describe the current machine. Test fixtures stay outside the dashboard.

## Commands

Run from the project root with Python 3.11 or 3.12. Windows uses .venv-sentinel\Scripts\python.exe after installation. The standalone workflow uses only Python's standard library and tzdata.

~~~sh
python -m pip install -r requirements-sentinel.txt
python -m sentinel serve --open
python -m sentinel stats
python -m sentinel collect
python -m sentinel watch --every 1800 --cache-days 60 --cache-mb 160
python -m sentinel start --port 8765 --open
~~~

The default runs/sentinel folder restores the small verified seed on first use. For a clean independent rebuild from official sources use the following commands. The 2003 backfill can require over a thousand HTTP requests. Download times vary. Check the per-provider failure counts and log, including after a successful exit.

~~~sh
python -m sentinel collect --root runs/rebuild --detail-start 2003-01-01
python -m sentinel stats --root runs/rebuild
python -m sentinel collect --root runs/rebuild --offline --detail-start 2003-01-01
python -m sentinel serve --root runs/rebuild --open
~~~

A normal update rescans indexes and processes detailed bulletins from 2024 onward. Select sources with e.g. --only BLS,BEA,Fed. The minimum poll interval is 900 seconds. Source-specific cache lifetimes range from 15 minutes to a year. The collector limits requests per host and backs off on transient failures. Rate limits stop a provider for the cycle. Resume by repeating the command. A completed partition is committed atomically. An interrupted HTTP response restarts that one document. Raw gzip cache retention and three rotating 256 KiB log backups bound local overhead. SQL history and derived files are retained for reproducibility. Check disk space via stats and the dashboard. The seed contains normalized rows and reaction summaries, so a fresh machine can serve offline even without raw downloads. The --offline collection flag requires a populated HTTP cache for any uncached partitions.

## Interpretation

- Release notices have their own knowledge time. A future schedule from today's archive cannot create historical countdowns. A prior bulletin may announce a time that changes later. Earlier countdowns reflect the notice then available. Unconfirmed or cancelled dates can remain as schedule-only entries. Impact classes are local heuristics.
- A reported change and the latest revised series can disagree. Original values are immutable. Surprise equals first minus available pre-release consensus. Standardization uses up to 36 earlier surprises of that kind, with at least three and nonzero sample deviation. The latest eligible surprise expires in seven days. Raw surprise units vary by event type. No historical consensus was purchased or inferred.
- Density counts announcement families over seven days. Next-event features use known schedules. Prior conditional volatility averages the last 32 completed 15-minute post-event RMS readings of the next known family. Inflation and rate changes compare the two latest observed readings. Direction is the sign of the last policy-rate change. Inflation expires after 65 days, policy after 100 and yield changes after seven. A separate flag marks 45 days without timed announcements. Missing-value masks accompany every macro column.
- A reaction uses the last close before release and the close after the chosen horizon. It requires contiguous minute returns on **both** sides with no gap filling. The chart shows median signed basis points, positive, flat and negative counts, median change in RMS minute log returns and reversal versus the first minute. Reversal excludes flat first moves and the one-minute horizon. Seeded 1,000-resample percentile intervals for the median require at least five events. Windows can overlap and announcements can coincide. Intervals assume independent observations and may be too narrow.
- Regimes come from trailing v0.3 indicators at the latest completed 15-minute bar. Core CPI, unemployment and core PCE share the headline reaction window. BTCUSDT and XAUUSD are included. With equivalent verified v0.3 raw partitions run python -m sentinel reactions --assets EURUSD ETHUSDT. Without regime snapshots results are unclassified. The market window is fixed to 2024–25.

See [sources](DATA_SOURCES.md), [verification](VERIFICATION.md) and the Complete edition's GPU.md for reproducibility and limits.
