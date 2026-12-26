# v0.6 sources

Use [INSIGHT.md](INSIGHT.md) for migration and feed commands. Existing monthly market partitions are unchanged. The six walk snapshots can be restored without the full historical archive. migration.json pins their hashes and those of the optional raw files. The original GPU ZIP SHA-256 is 482f61b81599148ee6d6f7e45cffe08e9f2fd5fe5ee780cb54dcf28742387dcf.

The optional original [BEA releases](https://www.bea.gov/news/2024/personal-income-and-outlays-january-2024) are enumerated individually in sentinel/pce-original.json, alongside the retrieved page digest, reference month, embargo timestamp and two published percentage changes. Knowledge time is embargo plus one minute. No release time is inferred from a monthly observation. Revised values never replace first prints. Neither the BEA archive nor FRED provides a verified historical analyst consensus here. Keep surprise fields missing without a documented vintage.

Optional CSV series use actual first public availability in UTC. Do not backdate final values, holiday closes, daily summaries, corrected data or later analyst estimates. SPY and QQQ are ETF proxies. A perpetual funding or open interest series is separate from spot volume. Verify instrument, frequency, units and redistribution rights before importing.

# v0.5 additions

Binance Vision monthly spot OHLCV uses exchange checksums and millisecond or microsecond epochs. Dukascopy bid OHLCV via dukascopy-node uses local Parquet hashes and source CSV hashes. Excluded off-grid epochs are listed in monthly metadata. See coverage-v05.json for inclusive start date, exclusive end, partitions, rows and absent clock minutes including closures. Rerun history.py for a session-aware report. The original tick and hourly audit findings remain relevant.

If a BLS archive request fails, try the official [BLS Public Data API](https://www.bls.gov/developers/) series endpoint once per series per day. Cache observations with retrieval timestamps and separate source labels. No website permission is bypassed. No new original consensus source was established. The obsolete DFEDTAR series is hidden after December 15, 2008. See ASCENSION.md for diagnostics.

# SENTINEL sources and time conventions

[Verification](VERIFICATION.md) records measured coverage. Provider availability, calendars and vintage histories change. Data are for research. Verify the source release before using an individual figure.

| Source | What is captured | Time policy |
|---|---|---|
| [BLS](https://www.bls.gov/bls/news-release/cpi.htm) CPI, PPI, Employment Situation archives and [iCalendar](https://www.bls.gov/schedule/news_release/bls.ics) | Index dates, original dated bulletins, next-release notices, recent first changes and payroll revision chains | Match embargo date against the archive and convert the stated 08:30 Eastern with historical DST. Allow one minute after the stated time for features. ICS knowledge begins at retrieval. |
| [Fed](https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm) | FOMC meeting end or statement dates, explicit release times, target upper bound, minutes release dates and [selected speeches](https://www.federalreserve.gov/json/ne-speeches.json) | Explicit timed FOMC notices use a one-minute lag. No time inferred for “immediate release”, date-only meetings, minutes or speeches. |
| [BEA](https://www.bea.gov/news/schedule/full) | Linked previous, current and following schedules, advance real GDP growth and personal income and outlays | Match announcement header with schedule, then add one minute for features. Extract explicit preceding-month PCE and core PCE changes only. |
| [ECB](https://www.ecb.europa.eu/press/govcdec/mopo/html/index.en.html) | Dated monetary policy decisions linked from annual archives | Date only. No inferred time or deposit rate. |
| [FRED](https://fred.stlouisfed.org/) | Published snapshots of series below | Use the date as a reference period. Snapshot values become available at retrieval only, including historical revisions. |
| [ALFRED](https://fred.stlouisfed.org/docs/api/fred/series_observations.html) | Optional vintage records including revisions | Start on the next Eastern calendar day after each real-time start date. No intraday surprise inferred. |

FRED series include CPIAUCSL, CPILFESL, PPIFIS, PPIACO, PAYEMS, UNRATE, A191RL1Q225SBEA, PCEPI, PCEPILFE, ICSA, RSAFS, DFEDTAR, DFEDTARU, DGS2 and DGS10. The two PPI definitions differ. Claims and retail sales are series observations only. Daily yields are quoted in percent. The trading dataset uses changes in basis points only when two observations were available. The supplied historical market period predates the retrieved snapshots.

The event database separates identifiers, units, region, currency, importance, provenance, schedule versions, first publications, revision records and retrieval times. All instants are Unix seconds UTC. An embargo or “for release” time anchors an event study. It does not independently certify real dissemination or an exact publication second. Actual publication stays null unless explicitly provided. Unverified timestamps stay outside intraday features. Unmatched wording, missing values, unverified revisions, historical multi-month CPI and pre-2011 CPI changes remain blank. No missing jobs or rates are replaced with current snapshots. An earlier BLS notice can carry its own first figure as the prior reading for the next event. Pay attention to rescheduling and irregular intervals. The archives can be corrected after release, so this is a reconstruction with residual timing and transcription risk.

## Optional inputs

Use local environment variables. Never put credentials in a URL, repository or shared export. Use separate --root folders for optional feeds to avoid overlapping announcements from multiple providers.

- Set FRED_API_KEY to a legitimately issued key and run python -m sentinel collect --only ALFRED --root runs/vintages. Full vintage history may require many pages.
- SENTINEL_URL accepts a trusted HTTPS JSON endpoint with no query credentials. SENTINEL_TOKEN supplies an optional bearer token. SENTINEL_FIELDS is a JSON mapping of incoming field names to canonical names. The endpoint returns an array or an object with an events array. Required fields are id, kind, name, country, currency, importance (high, medium or low), units and scheduled. Optional fields include known, previous, forecast, published, available, first and revisions. Each revision needs available and value. Use ISO 8601 timestamps with explicit offsets. Only send a verifiable pre-release knowledge time for a forecast. Without known or available, retrieval time applies. Preserve stable IDs across schedule updates. Run with --only External.
- The optional sentinel/mt5_calendar.mq5 script exports upcoming schedules to MQL5/Files/sentinel.csv. It contains no order or login code. Compile locally in MetaEditor only if you already use a terminal with authorized calendar access. Specify the broker server UTC offset in minutes and a short window without a server offset change. Set SENTINEL_MT5 to the exported CSV path and collect with --only MT5. It uses the file modification time for knowledge. It never imports broker history as original releases. No terminal or trading account was accessed during development.

Public observations retain source links. The project is independent of the agencies and the Federal Reserve System. Review provider reuse terms before redistribution. Cached announcements, tokens and optional private inputs should remain local.
