# Adaptive Paper Trader v2

An isolated, paper-only Kite data and strategy workspace. It does not submit
broker orders. The Adaptive strategy modules are local copies so this project
can evolve without changing the existing scripts.

## What is included

- Kite login using a local callback and a local-only access-token file.
- Nearest-expiry NIFTY and SENSEX options plus index spot subscriptions.
- Seven-calendar-day 1-minute historical warm-up.
- Live 1-minute candle aggregation with SQLite storage and closed-bar markers.
- A paper monitor using the Adaptive/Al Brooks-style setup logic.
- Small tests for universe selection, storage, and candle aggregation.

The default paper setup is 1 lot, option 5-minute RV20 >= 1.5x, no T1
protection, one open position, and no new entries from 09:30-10:29 or from
14:45 onward. These are configuration defaults, not a profit guarantee.

## Windows setup

```cmd
cd /d C:\scalping-assistant\adaptive_paper_v2
py -3.11 -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
copy .env.example .env
```

Edit `.env` with your Kite API key and secret. Keep it private.

## Daily run order

Authenticate once each trading day (Kite access tokens expire daily):

```cmd
python auth.py
```

Before market open, download the recent history used to warm up indicators:

```cmd
python download_history.py
```

Keep the candle collector running in CMD window 1:

```cmd
python live_candles.py
```

Run the paper monitor in CMD window 2:

```cmd
python paper_monitor.py
```

## RexJesus strategy

The separate `rexjesusstratergy` monitor uses completed 3-minute NIFTY/SENSEX
index bars for Supertrend (10, 3), RSI (14), EMA (50), and ATR. It buys the
nearest-expiry ATM CE/PE only when the selected option's volume exceeds its
previous five 3-minute bars' average. Stops and targets use index ATR
(0.8x/1.5x); paper P&L uses option premiums. It allows one open position
globally and at most two trades per index per day, with a 15:15 time exit.
Missing exit-bar option prices are marked using the last available premium
and explicitly labeled in the trade log.

Start the live candle collector first, then run this in another CMD window:

```cmd
python rexjesusstratergy_paper.py
```

This is a paper monitor only; it does not place orders. The strategy rules and
the screenshot's claimed accuracy have not been validated by a historical
backtest.

## NEWKING V3 paper-only research

The isolated `newking_v3_research.py` runner replays archived NIFTY and
SENSEX option candles without submitting orders or changing existing strategy
results. It enforces a 10:00–14:30 IST entry window, uses next-minute option
opens with historical lot sizes, and compares predefined setups, exits,
strike choices, risk sizing, and adverse slippage assumptions. Historical
bid/ask quotes are unavailable, so execution fills are approximations.

Run the archived research and its focused tests from this directory:

```cmd
python newking_v3_research.py
python -m unittest test_newking_v3_research.py
```

By default, outputs are written separately to
`C:\scalping-assistant\data\newking_v3_research`. November and December 2026
are development data, not out-of-sample validation; paper-forward evaluation
on genuinely unseen sessions is required before drawing conclusions.

For an offline replay of daily candles already saved under
`C:\scalping-assistant\data\candles`, run:

```cmd
python backtest_rexjesusstratergy.py
```

The replay writes trade and monthly-summary CSVs under `adaptive_paper_v2\data`.
P&L is gross (trading costs excluded), and incomplete session files are
identified in the summary.

## Kasliwal combined-premium replay

The separate offline replay for the supplied Kasliwal slides uses 1-minute
NIFTY and SENSEX data, one short combined OTM5 CE+PE position per index, and
Supertrend (7, 2) on the combined premium. It opens at 09:30, exits when a
completed combined-premium candle closes above Supertrend, re-enters when it
later closes below, applies one shared ₹3,000 daily loss limit, and exits at
15:20. It does not use VWAP; this follows the selected slide rules rather
than the Pine script's default VWAP toggle. On an expiry day it selects the
next available expiry; if that contract is absent from the archive, that
index/session is skipped and reported.

Run the historical replay with:

```cmd
python backtest_kasliwal_strategy.py
```

It writes the trade ledger, month summary, and index/session coverage report
under `adaptive_paper_v2\data`. The replay is paper-only, uses one lot per
index, and reports gross P&L without fees or slippage. Closed-trade P&L is
reported separately from positions marked at the end of a partial data file;
the latter are not treated as realized trades.

## Gamma Blast options-buying replay

The offline Gamma Blast replay applies the supplied script to the selected
ATM call's own 1-minute candles: EMA momentum, ROC comparison, ATR, and VWAP
all use the option premium, with option volume for VWAP. It selects the
nearest listed expiry available in the archive and the call strike closest to
the 09:29 underlying close, then holds that contract selection for the
session. The ₹10,000 cash budget is converted to whole lots; signals are
skipped when one lot is unaffordable. Only regular-session candles from
09:15 through 15:29 are used.

The expiry arithmetic is preserved literally: Pine's `5 - dayofweek(time)`
allows Monday through Thursday and rejects Friday. It is a weekday filter,
not a check against the actual contract expiry. Entries fill at the next
available option candle's open; stop and target levels are based on the
signal candle's close and ATR. If both levels are crossed in one candle, the
stop is assumed first. Complete sessions close any remaining position at
the last available option candle; a position on a partial data file is marked
at the last candle and reported separately from realized P&L.

Run the replay with:

```cmd
python backtest_gamma_blast.py
```

It writes trade, summary, and coverage CSVs under `adaptive_paper_v2\data`.
P&L is gross and excludes trading costs. The Pine `timeframe_tf` input does
not change the chart timeframe; this replay uses the archived 1-minute bars.

## Kingmaker options-buying replay

The separate Kingmaker replay tests NIFTY and SENSEX independently on
5-minute spot-index bars only. CE entries require a completed bar above
Supertrend (10, 3), RSI(14) strictly above 70, daily R1, and the upper
Bollinger Band (20, 2). PE entries use the mirrored conditions with RSI below
30 and daily S1; that bearish setup is inferred, not confirmed by the video.
Daily pivots use the previous archived complete session's high, low, and close.

The option-selection note “1% premium” is interpreted as selecting the
nearest-expiry CE/PE whose last completed 1-minute premium is closest to 1% of
the signal bar's index close. The selected contract is entered at its next
1-minute open. This is a reproducible test assumption, not a verified video
setting. Entries are allowed from 09:20 until before 14:45 IST; exits occur on
a completed-bar Supertrend flip or at 15:20 IST. The replay uses two lots per
position, allows a new signal after the previous position closes, and reports
gross P&L without fees or slippage. Two lots fit the ₹40,000 budget for the
archived entry premiums tested; verify live premiums, charges, and available
capital before entry. NIFTY and SENSEX are separate experiments; no broker
orders are placed.

Run the 5-minute replay with:

```cmd
python backtest_kingmaker.py
```

It writes trade, summary, coverage, and partial-session mark CSVs under
`adaptive_paper_v2\data`. The coverage report records which archived session
supplied each daily pivot. The archive is sparse, so some sessions may use the
most recent earlier complete session rather than the immediately preceding
market day; review this report before interpreting results.

## November/December paper strategy replay

Replay both two-lot strategies on the currently archived November and
December sessions (through Dec 17, 2026):

```cmd
python backtest_kingmaker.py --output-dir data\nov_dec_paper_backtest
python backtest_supertrend_3bar.py --output-dir data\nov_dec_paper_backtest
```

The second replay applies the live SuperTrend (ATR 22, multiplier 3, HL2,
wicks on) and prior-three-bar close-break rules. Both replays use archived
1-minute option candles for approximate fills; results are gross, exclude
fees/slippage, and are not executable-price guarantees. Open positions at
partial-session ends are reported separately from closed-trade P&L. The
archive contains only selected sessions, not every trading day in either
month; consult the coverage CSVs before comparing results.

## KingUltimate hybrid paper replay

All variants use the SuperTrend + 3-bar breakout as the entry trigger and
exit on an opposite SuperTrend (ATR 22, multiplier 3) direction flip or at
15:20 IST. The replay defaults to one lot, places no broker orders, and reports
gross P&L before fees and slippage. Choose the Kingmaker filter with
`--variant`:

- `trend_rsi` (default): require Kingmaker SuperTrend (10, 3) direction and
  close alignment plus RSI(14) above 50 for CE or below 50 for PE. This omits
  the Bollinger and pivot conditions.
- `kingmaker_window`: require the full Kingmaker signal (SuperTrend (10, 3),
  RSI(14), Bollinger Bands (20, 2), and prior complete session R1/S1) on the
  breakout bar or either of the preceding two 5-minute bars. The current
  Kingmaker SuperTrend direction must still align with the breakout.
- `strict`: require the full Kingmaker signal on the breakout bar, matching
  the original same-bar hybrid.

Run each candidate on the archived Nov–Dec sessions, including the full-session
Dec 17 input, writing each variant to its own output directory:

```cmd
python kingultimate_test.py --variant trend_rsi --candle-dir ..\data\dec17_full_replay_input --output-dir ..\data\nov_dec_kingultimate_trend_rsi
python kingultimate_test.py --variant kingmaker_window --candle-dir ..\data\dec17_full_replay_input --output-dir ..\data\nov_dec_kingultimate_kingmaker_window
```

## NEWKING historical research

The independent `newking_research.py` runner reads the archived NEWKING V2,
NEWKING, pullback, event-study, and one-minute index/option outputs. It does not
modify existing strategies or archived CSVs and places no orders. It writes
the event-level feature panel, matched opportunity comparisons, baseline
replay checks, strategy/exit sensitivity CSVs, and a Markdown report under
`data\newking_research`. A non-empty output directory is refused; use a new
`--output-dir` for another run.

Run from `adaptive_paper_v2`:

```cmd
python newking_research.py --candle-dir ..\data\dec17_full_replay_input --output-dir ..\data\newking_research
```

Archived bid/ask quotes are unavailable, so next-valid-candle-open fills with
adverse slippage are execution approximations. November and December data are
development/comparative data; the report does not call them out-of-sample
validation.

## Newking AMIE + Kingmaker short-hold replay

The separate `newking.py` replay combines AMIE 1-minute context with
Kingmaker's completed 5-minute SuperTrend, RSI, Bollinger, and prior-session
pivot indicators. Entries require aligned EMA21/50 and SuperTrend direction,
an acceleration trigger, and at least four AMIE/Kingmaker confluences. Only
the first signal in a continuous qualified setup is emitted, with entries
restricted to 10:30–14:30 IST. The
240-minute EMA50 confirmation is not used as a gate because this archive does
not contain enough completed higher-timeframe bars to warm it up.

The replay buys the nearest-expiry ATM option with premium of at least ₹20 and
uses two lots, archived option candles, the existing fee schedule, ₹40,000
starting capital, and adverse slippage. It tests 5-, 10-, and 15-minute
maximum holds, with a 1-ATR underlying stop, 1.5R target, and SuperTrend-flip
exit. Fills use option candle opens, not bid/ask quotes, so results are
research estimates rather than executable-price guarantees. November and
December are development data, not out-of-sample validation.

Run the replay with:

```cmd
python newking.py --candle-dir ..\data\dec17_full_replay_input --output-dir ..\data\newking
```

It exports configuration summaries, grouped results, signals, trades,
rejections, session coverage, and assumptions as CSV files.

The output includes trades, monthly and daily summaries, coverage, and open
marks. Review the coverage and open-mark files, especially for partial
sessions, before interpreting the replay.

## NEWKING V2 isolated research

`newking_v2.py` is a new paper-only research runner. It leaves `newking.py`,
the Phase 2 scripts, existing results, and archived candles unchanged. The
settings are in `newking_v2_config.json`. V2 uses completed 1-minute bars,
completed 5-minute SuperTrend confirmation, mandatory AMIE regime/trend
filters, three of six available supporting confirmations, and four
independent price-action setups. It tests one entry per confirmed trend,
independent stop/target variants, 5/10/15-minute exits, ATM/one-step ITM,
one/two lots, slippage sensitivity, and risk controls.

The archive has no bid/ask fields; the replay uses the next valid, positive
volume option candle open with adverse slippage and existing transaction
charges. The 1% risk-controlled run uses full premium debit as a conservative
loss estimate because historical option Greeks are unavailable. November and
December are development data and are not out-of-sample validation.

Run the V2 replay with:

```cmd
python newking_v2.py --candle-dir ..\data\dec17_full_replay_input --output-dir ..\data\newking_v2
```

The output includes the baseline diagnostics, configuration/setup/exit
comparisons, filter ablations, indicator snapshots, trade and rejection logs,
daily/monthly summaries, equity curve, drawdown SVG, and a Markdown report.
New entries are restricted to 10:30–14:30 IST. Time-of-day breakdowns use
executable option entry timestamps; baseline directional-entry ranks follow
the complete signal sequence, including signals blocked by an existing
position.

## Isolated Strategy 1 and Strategy 2 parameter tests

These are separate from the original `backtest_kingmaker.py` and
`backtest_supertrend_3bar.py` scripts:

- `stratergy1kingmaker.py` changes only the Kingmaker RSI thresholds, testing
  55/45, 60/40, 65/35, and 70/30.
- `stratergy2supertrend3bar.py` changes one parameter at a time from the
  original ATR 22, multiplier 3, 3-bar, same-flip-candle baseline. It tests
  ATR 10/14, multipliers 2/2.5, lookbacks 5/7, and entry windows of 1/2/3
  subsequent candles, in addition to the baseline.

Both use two lots and the original strategy's exits, option selection, expiry
selection, and entry windows. Signals use completed 5-minute bars; fills use
the next available option candle open at or after confirmation. The archived
index volume is zero and contains no futures candles, so VWAP and relative
futures-volume filters are omitted. The first-pass reports assume zero extra
slippage because bid/ask quotes are unavailable; this is optimistic.

The scripts apply the Zerodha option charge schedule published on 2026-12-17.
November was used for initial selection. Although December was initially
reported as a holdout, subsequent strategy inspection means it is no longer
pristine out-of-sample data; treat it as comparative development data. Outputs
include per-configuration summaries and rankings, daily P&L, expiry-day
breakdowns, trades, open marks, data coverage, missing option candles, and
assumptions:

```cmd
python stratergy1kingmaker.py
python stratergy2supertrend3bar.py
```

Maximum drawdown is calculated from chronological realized net trade P&L;
unrealized marks are reported separately. Review the assumptions and coverage
CSVs, especially for the partial Dec 9 session, before interpreting the
results.

## Phase 2 exit and filter experiments

Run the isolated Phase 2 replay without changing the original strategies or
Phase 1 results:

```cmd
python phase2_strategy_optimization.py
```

The runner uses the selected Kingmaker RSI 55/45 and 60/40 configurations,
and SuperTrend + 3-bar baseline and flip-window-1 configurations. It tests
each requested ATR/swing stop, fixed target, breakeven, trailing stop, partial
booking, time exit, and ADX/EMA/body-ratio filter independently. Position size,
contract/expiry selection, the two-lot baseline, fee schedule, and 15:20
square-off are retained. Stops and targets use underlying 5-minute bars;
fills use actual archived option candles with adverse per-side slippage
scenarios of 0%, 0.10%, 0.25%, and 0.50%.

The output is written to `..\data\phase2_strategy_optimization`. It includes
trade diagnostics (MFE/MAE, profit giveback, holding time, price movement,
expiry-day classification, and exit reason), per-index and combined metrics,
daily P&L, incomplete-session coverage, open-position marks, tied-config
identity checks, Phase 1 baseline comparisons, rankings at 0.25% slippage,
and 0.50% stress results. November is used for development ranking;
December is comparative only. Fresh out-of-sample validation remains pending
until an untouched chronological dataset with actual index and option data is
available.

## Kingmaker Phase 2 exit research

Run the isolated, paper-only exit research without modifying the Phase 2
strategy or its existing results:

```cmd
python kingmaker_phase2_exit_research.py
```

The runner reconciles the recorded RSI 55/45 baseline trades, reconstructs
their option-candle paths, and compares fixed-time, profit-lock, trailing,
momentum, EMA, ATR, stagnation, hybrid, and feasible one-lot partial exits.
It preserves each frozen entry and caps candidate exits at the original exit.
Close-based signals execute at the next available option candle open;
intrabar trailing stops use only stops active before the current candle.
Output is written to a timestamped `..\data\kingmaker_phase2_exit_research_*`
directory with CSV analyses, SVG charts, and `EXIT_RESEARCH_REPORT.md`.

The existing baseline exits on a Kingmaker SuperTrend flip or the 15:20
square-off; it does not have a separate protective price stop. The research
reports this rather than inventing one. For R-scaled exploratory exits, one R
is a pre-entry 1-minute option ATR volatility proxy, not the baseline's actual
risk or an executable stop. Candle archives do not include historical bid/ask
quotes, so candle-based fills and modeled slippage are estimates. November and
December are retrospective data, not unseen out-of-sample validation; frozen
entry comparisons do not substitute for a full chronological replay with
re-entry behavior.

## Phase 2 Kingmaker signal rejection diagnostics

Run the separate diagnostic without changing the Phase 2 strategy or its
results:

```cmd
python phase2_kingmaker_signal_rejection.py --candle-dir ..\data\dec17_full_replay_input
```

The signal audit examines completed 5-minute bars from 10:00 through 14:30
inclusive, separately by month, index, and CE/PE side. Its five conditions are
SuperTrend (10, 3) direction/close, RSI(14) 55/45, prior-complete-session
R1/S1, Bollinger Bands (20, 2), and ADX(14) above 25. The report includes
independent pass counts, exact four-of-five and five-of-five counts,
single-condition blockers, execution rejection classifications, and
30-minute valid-signal counts.

The diagnostic also reruns the original full-session Phase 2 Kingmaker
configuration after removing each condition individually. It retains two
lots, original option selection and fills, modeled charges, 0.25% per-side
slippage, exits, and square-off. The baseline must reproduce the original
₹108,164.10 net P&L across 26 trades before outputs are written. CSVs are
saved separately under `..\data\phase2_kingmaker_signal_rejection`.
November and December remain development/comparative data; this is not
out-of-sample validation.

## Kingmaker Momentum Scalper research

The independent `kingmaker_momentum_scalper.py` runner studies one-minute
NIFTY/SENSEX spot signals and actual one-minute option candles. It implements
four separate setups: Bollinger squeeze breakout, pivot momentum breakout,
SuperTrend-confirmed pullback continuation, and failed-breakout reversal.
Entries require completed candles within 09:20–14:45 IST, use two lots, a
single open position per replay scope, nearest available expiry, and ATM or
one-strike ITM/OTM contracts. The default ₹40,000 is starting equity; realized
net P&L updates available equity, and the premium debit plus modeled entry
fees must fit that balance.

It scans actual option series for 10%, 20%, 30%, and 50% premium appreciation
labels over 5/10 minutes. The primary event list excludes premiums below ₹20
and stale/invalid bars; event execution-price labels apply 0.25% adverse
per-side slippage. Event labels are outcomes only, never entry features.
Control-feature metrics use a deterministic five-minute sample of nearest-
expiry ATM options and are descriptive, not a validated predictive model.

The backtest executes at the next valid option open within one minute after
signal confirmation, applies the existing transaction-fee schedule, and tests
0%, 0.10%, 0.25%, 0.50%, and 1% adverse per-side slippage. Stops and targets
are based on the underlying; when both are touched in one candle, the stop is
assumed first. Missing option exits are not forward-filled. Baseline runs
cover NIFTY, SENSEX, and a combined one-position portfolio across strike and
slippage choices; controlled one-factor sensitivities run at ATM and 0.25%
slippage to avoid an unrestricted parameter grid. Coverage, rejected fills,
partial-session marks, event data, configuration summaries, and trade logs
are written separately under `..\data\kingmaker_momentum_scalper`.

Run the research replay with:

```cmd
python kingmaker_momentum_scalper.py --candle-dir ..\data\dec17_full_replay_input
```

November and December are development/comparative data only. Require fresh
chronological out-of-sample validation before claiming a reliable edge or
using these results for live trading.

## Phase 3 strategy diagnostics and controlled experiments

Run the separate Phase 3 replay without modifying the original, Phase 1, or
Phase 2 scripts and outputs:

```cmd
python phase3_strategy_diagnostics.py --candle-dir ..\data\dec17_full_replay_input --output-dir ..\data\phase3_strategy_diagnostics
```

The leading SuperTrend experiment is ATR 22, multiplier 3, prior-three-bar
close breakout, flip-window 0 (the flip candle is the only eligible entry
candle), and directional 15-minute EMA 20/50 confirmation. EMA inputs include
only complete groups of three consecutive 5-minute bars, and the EMA value is
available only at or after that 15-minute candle's close. The replay compares
ATM and one-/two-strike ITM/OTM contracts, EMA combined independently with the
Phase 2 best explicit ATR stop and fixed target, plus Kingmaker and SuperTrend
in a shared one-position portfolio. Simultaneous portfolio entries prioritize
SuperTrend, then Kingmaker, and NIFTY before SENSEX within each strategy.

All configurations include separate NIFTY/SENSEX and CE/PE diagnostics,
one- and two-lot runs, and 0%, 0.10%, 0.25%, and 0.50% adverse per-side
slippage. Reports include trade-level MFE/MAE, profit giveback, holding time,
exit reason, concentration robustness after excluding the top one/three/five
profitable trades, peak premium capital, partial-session coverage, open
position marks, and portfolio signals suppressed by the one-position rule.
`phase2_phase3_lead_parity.csv` compares signal/exit timestamps and contract
identity for the Phase 3 ATM EMA baseline versus Phase 2, and identifies
Phase 2 sessions where the required option-selection quote was missing.
Profit totals are not treated as directly comparable when the entry sets or
selected contracts differ.

Outputs are written separately under `..\data\phase3_strategy_diagnostics`.
The candidate freeze is documented in `candidate_freeze.csv`; November and
December remain development/comparative data, and fresh untouched-data
validation is explicitly pending. Peak capital is premium debit plus modeled
entry charges, not margin or a recommendation about required trading funds.

## Kingmaker and SuperTrend + 3-bar paper monitor

The standalone live monitor runs Kingmaker alongside a SuperTrend baseline
(ATR 22, multiplier 3, HL2, wicks on) that enters only when the signal bar
closes beyond the previous three 5-minute bars' high or low. It tracks
NIFTY and SENSEX independently, with two lots per strategy/index. It starts
with no carried positions and does not replay earlier same-day signals.

Authenticate with the root project's `main.py` first, then start this monitor
from the V2 folder:

```cmd
cd /d C:\scalping-assistant\adaptive_paper_v2
python kingmaker_supertrend_paper.py
```

It connects directly to the live Kite feed; do not start another candle
collector for this monitor. Signals use the archived index candles for
indicator warm-up and the previous complete session for pivots. The event
ledger is written to `adaptive_paper_v2\data\kingmaker_supertrend_paper_YYYYMMDD.csv`.
Paper entries, exits, and marks use LTP estimates, not bid/ask or executable
fills. P&L is gross and excludes charges and slippage. No broker orders are
placed; stop the monitor with Ctrl+C.

The standard Adaptive collector and its monitor use the same local SQLite
database; start that collector before its monitor. Stop either with Ctrl+C.
Live candle rows are batched into SQLite, marked closed only after the minute
is complete, and partial startup or shutdown bars are excluded from strategy
scans.

## Kingmaker Momentum Scalper Phase 2 research

The independent `kingmaker_momentum_scalper_phase2.py` runner reads Phase 1
event candidates and baseline trades without modifying the Phase 1 strategy or
its `data\kingmaker_momentum_scalper` outputs. It reports both per-contract
event clusters and underlying-event clusters, samples pre-event features,
matches ordinary and failed-breakout controls by index/session/time/expiry/
premium, diagnoses the existing Bollinger and failed-breakout trades, and
audits every pivot-momentum filter.

The pullback tests change one factor at a time from the preserved baseline:
pullback length, breakout lookback, ADX, EMA pair, maximum hold, target R, or
strike selection. Separate 2- and 3-minute no-follow-through exits and slippage
sensitivity are included. Baseline parity is checked against the Phase 1
14-trade reference before results are written. A simple event-driven candidate
is screened from development-sample features. The initial breakout/anti-late
entry probe was rejected after matching and backtesting; it is retained only
as a diagnostic and must not be treated as a production strategy. Pullback
slippage results are written separately to `pullback_slippage_sensitivity.csv`.

Run the study with:

```cmd
python kingmaker_momentum_scalper_phase2.py --candle-dir ..\data\dec17_full_replay_input
```

Reports are written under `..\data\kingmaker_momentum_scalper_phase2`. Event
labels use future option appreciation only as an outcome; candidate features
are taken from completed bars available before the next-option-open entry.
November and December remain development data. Freeze any candidate rule and
validate it on fresh chronological out-of-sample data before claiming an edge.

## Newtrial AMIE research replay

`newtrial.py` is a separate implementation of the pasted “Adaptive Market
Intelligence Engine” Pine indicator as an options-buying replay. It does not
modify Kingmaker, the momentum scalper, or other strategy scripts. The baseline
uses EMA 21/50, session VWAP/EMA 20, RSI 14, MACD 12/26/9, ATR 14/50, ADX
14/22, 20-bar Bollinger compression, 20-bar volume, 240-minute HTF alignment,
8-bar major structure, an AMIE confluence score of at least 86, and a
bull/bear score advantage of at least 25.

Entries use completed 1-minute NIFTY/SENSEX bars, nearest-expiry ATM options,
the next valid option open within one minute, two lots, existing fees, and
0.25% adverse slippage by side. Baseline exits use a 1-ATR underlying stop,
2R underlying target, stop-first ambiguity, and 15:20 square-off.

Run it with:

```cmd
python newtrial.py --candle-dir ..\data\dec17_full_replay_input --output-dir ..\data\newtrial
```

The November–December replay generated no confirmed AMIE signals, so the
baseline and variants are ₹0 P&L. This is a strict no-trade development
result, not a successful backtest. Results and assumptions are under
`..\data\newtrial`.

Run checks with:

```cmd
python -m unittest discover -s tests -v
```

## Data safety

Credentials and data stay in this project folder. `.env`, `.kite_token`, and
the SQLite database are excluded from version control. The application uses
Kite only for authentication, quotes, instruments, historical candles, and
market ticks. No order placement code is included.
