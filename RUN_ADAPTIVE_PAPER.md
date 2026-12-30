# Running the Adaptive Paper Strategy

Tomorrow, Saturday, December 5, 2026, is not a regular market session. Run these steps on the next open market day.

## Before market open

If the Kite access token is missing or expired, authenticate first:

```cmd
cd /d C:\scalping-assistant
.venv\Scripts\python.exe main.py
```

Refresh the historical seed for the current contracts:

```cmd
cd /d C:\scalping-assistant
.venv\Scripts\python.exe download_history.py
```

## At market open — CMD window 1

Start the live candle engine and leave this window open:

```cmd
cd /d C:\scalping-assistant
.venv\Scripts\python.exe candle_engine.py
```

## After today's candles are available — CMD window 2

Download today's candles. After the download completes, start the paper monitor in the same window:

```cmd
cd /d C:\scalping-assistant
.venv\Scripts\python.exe download_today_history.py
.venv\Scripts\python.exe adaptive_paper_monitor.py --five-minute-volume
```

The monitor defaults to 1 lot, RV20 >= 1.5x, and T1 protection off.

The one-open-position cap and existing entry-time filter remain enabled (no new entries from 09:30–10:29 or from 14:45 onward). Five-minute-volume mode disables the daily loss limit. This constrained setup will not necessarily reproduce the older report's approximately ₹38k gross, which included overlapping trades and entries during the currently blocked times.

Keep both windows open while the paper session is running. This monitor simulates paper trades only; it does not submit broker orders.

## Offline Scalppinecode options replay

The separate Scalppinecode replay tests index EMA 9/21 crosses confirmed by
RSI(14) and MACD(12,26,9), then buys an ATM CE on bullish signals or an ATM PE
on bearish signals. It applies a 1% premium stop and a 2% premium target,
sizes positions so the planned stop plus estimated trading costs stays within
1% of the configured ₹25,000 capital, and uses the available NIFTY/SENSEX
option candles. It tests completed 5-minute, 15-minute, and 1-hour bars.
Estimated costs include ₹0.05 per side per unit plus the configured exchange
fee assumptions; this is a simulation, not a broker-specific charge quote.

Run it from the project root:

```cmd
cd /d C:\scalping-assistant
python backtest_scalppinecode.py
```

The replay writes `scalppinecode_summary.csv`, `scalppinecode_trades.csv`, and
`scalppinecode_coverage.csv` under `data\reports`. Incomplete resampling
buckets are excluded. Positions still open at a partial archive cutoff are
marked separately rather than counted as realized P&L. This is a historical
paper simulation; it does not submit broker orders. When multiple local files
exist for a date, the runner uses the one with the most regular-session index
bars; the coverage report records the selected source.

## Hilega Milega paper monitor and replay

The HM scanner evaluates completed underlying-index bars only. It maps a
bullish signal to a CE and a bearish signal to a PE, then uses the existing
300-point spot-range selection. It uses the nearest-expiry index future for
VWAP/AVWAP volume; index spot volume is never substituted. The collector and
history downloader include that future. Older archives without future rows
log VWAP/AVWAP rule suppression; pass `--volume-source none` to explicitly
disable those rules and their volume confluence checks.

Run the live paper monitor after the historical seed, today's backfill, and
candle engine are available:

```cmd
cd /d C:\scalping-assistant
.venv\Scripts\python.exe hilega_paper_monitor.py
```

Defaults are 10m/15m entry frames, 75m confirmation, 1 lot, the `strict_sma5`
exit profile, standard RSI-below-EMA3 momentum decay, and consistent hourly
bias. Existing paper entry-time filters, daily loss limit, one-position cap,
premium stop, slippage, costs, and the 15:25 exit deadline remain active. No
broker order API is imported or called.

`strict_sma5` now uses the HM underlying exits without a fixed 2R target;
`fixed_2r` is available as a separate comparison profile. The audit runner
replays the same scanner stream through both profiles and the PDF profile at
0.05, 0.5, and 1.0 points of slippage per fill. SENSEX uses 2x those points
as an explicit stress assumption, not a measured spread estimate.

Replay a stored session without sleeping:

```cmd
.venv\Scripts\python.exe hilega_paper_monitor.py --replay 20261120
```

Run the chronological all-session backtest and training-only parameter
selection followed by one held-out report:

```cmd
.venv\Scripts\python.exe hilega_backtest.py
```

The backtest picks the best raw source per date, never blends overlapping
files, except that it merges rows from the explicitly named
`hm_futures_backfill_*.csv` into the best underlying/options source. It writes
parameter-aware event, coverage, and summary CSVs under `data\reports`. It
tests gap thresholds on training sessions only; the selected setting is then
evaluated once on later held-out sessions. Results with fewer than 30 trades
are marked inconclusive. If warm-up leaves training with no trades, it retains

## Fabio AMT paper monitor (paper-only)

The Fabio runner records estimated order-flow snapshots separately from the
existing minute-candle CSV. Start the monitor first so it tails new snapshots
instead of loading an existing full-session snapshot file. In CMD window 1:

```cmd
cd /d C:\scalping-assistant
.venv\Scripts\python.exe fabio_paper_monitor.py
```

Then start the recorder in CMD window 2:

```cmd
cd /d C:\scalping-assistant
.venv\Scripts\python.exe candle_engine.py
```

The monitor retains futures snapshots for session context and only a rolling
ten-minute option-quote cache. If it finds a snapshot file already present at
startup, it skips the existing contents to avoid a large initial read; run it
before the recorder to capture the full session. Do not start multiple variants
until resource usage has been checked.

The paper monitor reads editable cash/fee inputs from
`fabio_paper_settings.json`. The checked Zerodha values are included there as
a starting point. Verify them against your account and the current broker
schedule before each paper run; update the JSON if anything differs. Values
can also be overridden with CLI flags. Rates are decimal fractions (for
example, 0.18 for 18%):

```powershell
.\.venv\Scripts\python.exe fabio_paper_monitor.py `
  --cash-inr <available-cash> `
  --brokerage-per-order-inr <brokerage-per-order> `
  --exchange-charge-rate <exchange-rate> `
  --gst-rate <gst-rate> `
  --sebi-charge-rate <sebi-rate> `
  --stamp-duty-rate <stamp-rate>
```

Pine-inspired experiments are optional and **off by default** so the existing
paper setup remains the baseline. Enable one feature per test run to keep results
attributable:

```powershell
.\.venv\Scripts\python.exe fabio_paper_monitor.py --vwap-filter
.\.venv\Scripts\python.exe fabio_paper_monitor.py --orb --orb-minutes 30
.\.venv\Scripts\python.exe fabio_paper_monitor.py --triple-a
.\.venv\Scripts\python.exe fabio_paper_monitor.py --atr-trailing
```

The VWAP filter uses completed 5-minute futures bars and requires bullish
signals above session VWAP and bearish signals below it. ORB uses the first
30 minutes from the configured India session open, with a 2R target and a
signal-bar/ATR stop. Triple-A uses one-minute futures bars with an OHLCV
absorption proxy plus classified snapshot-delta confirmation; it is not true
footprint absorption. ATR trailing
is calculated from option premium bars: it activates after a 1.5 ATR favorable
move and trails by 0.5 ATR. These are experimental approximations, not proven
improvements or exact reproductions of the attached Pine strategy. Each
variant writes to a separate event-log filename.

The V2 NIFTY scalper can be paper-monitored separately with:

```cmd
cd /d C:\scalping-assistant
.venv\Scripts\python.exe fabio_paper_monitor.py --hybrid-scalper
```

Signals use completed NIFTY spot one-minute candles and the 09:15–09:30
opening range. The entry patterns remain an opening-range breakout/retest or a
failed breakout, with signal candles requiring a body of at least 55% of their
range and a close in the directional outer 25%; failed breakouts may also use
a rejection-wick confirmation.

The only entry indicators are Wilder RSI(14) and the 1-minute EMA(9/20) cloud.
Long entries require RSI above 50, EMA9 above EMA20, and a close above the
cloud after a breakout or a pullback that touches the cloud and closes back
above it. Shorts require RSI below 50, EMA9 below EMA20, and the mirrored
close/breakdown or pullback-rejection condition. The qualifying price-action
setup must occur on the same signal bar. The earlier 5-minute EMA20/EMA50,
futures VWAP, and futures relative-volume entry filters are removed. RSI and
cloud values are logged with each `HYBRID_SCAN` event.

Stops still use the latest confirmed swing from the current session and are
validated against 1-minute ATR(14) with a 2 ATR maximum; the target remains
1.5R. ATR is retained for risk sizing/validation, not as an entry confirmation.
Implied volatility is not currently an entry filter: the archived candle files
contain no option-IV field, and this monitor does not substitute India VIX for
the selected option's IV.

The paper leg selects the nearest expiry and an ATM or one-strike-ITM option,
subject to fresh quote, spread, depth, sizing, cash, and fee checks. Entry is
simulated at the ask plus slippage. Stop/target triggers come from NIFTY spot;
the option exit is simulated at the available bid less slippage. Entries are
suppressed when estimated round-trip fees, spread, and slippage exceed 20% of
initial risk. Missing exit bids do not fall back to option LTP or candle close;
the exit remains pending until a fresh bid is available. The mode permits one
position, force-exits at 15:20, and remains paper-only.

Start this monitor before `candle_engine.py`. It warms the EMA cloud and RSI
from prior NIFTY spot candles, and evaluates completed spot bars by minute.
Three-, five-, and ten-minute time stops
are intentionally not in this baseline because the blueprint does not define
a measurable progress threshold; evaluate them separately after the baseline.
This mode uses the opening range, not the full P/B/D volume-profile method.
Paper results need multiple complete sessions before judging it.

## Pine-adapted EMA/RSI/VIX variant

The separate `--pine-adapted` variant adapts the attached US Pine strategy to
Indian market data without claiming that unavailable US indicators exist:

```cmd
.venv\Scripts\python.exe fabio_paper_monitor.py --pine-adapted
```

Its entry logic uses EMA20 for price trend, Wilder RSI/RSI70 WMA confirmation,
RSI14, Stochastic RSI, ATR14, and an opening-range breakout. India VIX is
downloaded as NSE instrument 264969 (`INDIA VIX`) by the history and candle
scripts. The monitor uses the previous session's VIX close and previous NIFTY
close to calculate a 1-SD NIFTY range. It requires VIX above
`--india-vix-threshold` when a prior VIX close is available. No VIX value is
invented or taken from the current session if the archive lacks a prior row.

There is no NIFTY TICK feed. The same module therefore uses a clearly labeled
NIFTY futures-EMA21/EMA102 momentum proxy for breadth-style confirmation.
That proxy is not NYSE TICK data, and regular/hiddens divergence checks are
performed against this proxy rather than as a claim of true breadth.

Pyramiding is intentionally disabled even though the attached Pine strategy
allows multiple positions. The paper monitor still permits only one NIFTY
option position, uses the existing ATM/one-strike-ITM selector, ask entry,
bid exit, cost gate, and 15:20 force exit. TICK, Stochastic RSI, divergence,
and VIX data quality are written to `PINE_ADAPT_SCAN` events.

### Test the signal in TradingView

The matching Pine Script v5 approximation is
`nifty_pine_adapted_strategy.pine`. In TradingView, open a NIFTY index chart
on the **1-minute timeframe**, open **Pine Editor**, paste the file contents,
save it, then choose **Add to chart**. Use **Strategy Tester** to inspect the
underlying-price signal backtest. Check the `India VIX symbol` and `NIFTY
futures breadth proxy` inputs against the symbols available from your
TradingView data provider.

This is an underlying-price proxy: Strategy Tester does not select NIFTY CE/PE
strikes or reproduce the Python paper monitor's option bid/ask, premium,
liquidity, fee, and slippage checks. It also cannot use an India VIX or futures
symbol that your TradingView plan/data feed does not provide. The divergence
condition is an explicit recent-window proxy, not the Pine source's exact
USI:TICK pivot-divergence implementation.

### BTC Pine adaptation

`btc_pine_adapted_strategy.pine` (Pine Script v6) applies the same EMA20, RSI70/WMA6, RSI14,
Stochastic RSI, breakout, ATR14 stop, and 1.5R target logic to BTC. Since BTC
trades continuously, it builds the opening range from 00:00–00:15 UTC and
force-flattens at 23:55 UTC. It omits India VIX and uses configurable BTC
perpetual EMA21/EMA102 as a derivatives-momentum proxy instead of NIFTY futures.

Test it on a BTC chart at 1-minute resolution in TradingView Pine Editor and
Strategy Tester. Select a BTC perpetual/futures chart if you want Strategy
Tester to simulate short exposure; a spot chart's short entries are only
synthetic backtest positions. Exchange fees, perpetual funding, liquidation,
slippage, and any BTC options contracts are not modeled.

The default India session rules are continuous trading from 09:15, expiry
contract close at 15:30, non-expiry contract close at 15:45, flat 15 minutes
before the contract close, and no new entries within 20 minutes of that
contract's close. Expiry is read from Kite's instrument master; lot and tick
sizes are also read from that master via the recorder, never inferred from an
index-wide constant. Override the `INDIA_*` environment variables before
starting the candle engine if session times or offsets change. Monitor options
also include `--session-open`, `--expiring-close`, `--non-expiring-close`,
`--flat-by-offset-minutes`, and `--no-new-entry-offset-minutes`; keep these
consistent with the candle engine settings.

Option buy cash is checked as filled premium × instrument-master lot size ×
lots, with available cash adjusted by realized paper P&L. Option sell-side STT
uses the provided 0.15% rule. Brokerage, exchange, GST, SEBI, and stamp rates
must be supplied from your broker's schedule; without them no paper entry is
opened. The checked broker schedule and source URL are printed at startup. The stated
futures sell STT is printed for transparency but the Fabio
paper strategy buys options and does not execute futures. The 15:15–15:45
futures VWAP is reference-only and is not an entry/exit signal. Bank Nifty is
not selected by this runner.

This is not live trading. Snapshot order flow, CVD, bubbles, and GEX are
estimates; Kite historical data does not provide true footprint or historical
depth. Review the event log and validate fills and fees before treating any
paper P&L as meaningful. If warm-up leaves training with no trades, it retains
the specified defaults rather than claiming a fit.

The Nov 27–Dec 3, 2026 futures backfill is in
`data\candles\hm_futures_backfill_20261127_20261203.csv`; its per-day
validation is in `data\reports\hm_futures_backfill_validation_20261127_20261203.csv`.
Run the fixed-parameter exit/slippage/shadow audit (no thresholds are fitted
on this week) with:

```cmd
.venv\Scripts\python.exe hilega_audit.py --start-date 20261127 --end-date 20261203
```

The historical source returned complete 375-minute grids for both nearest
December futures. NIFTY had positive volume in every minute; SENSEX includes
zero-volume, flat-OHLC no-trade minutes. The archive contains no live futures
tick-delta rows, so live-vs-historical volume and VWAP comparison remain
unverified; do not treat historical backfill alone as live-volume validation.
