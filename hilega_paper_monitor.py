"""Paper-only live monitor and deterministic Hilega Milega session replay."""

import argparse
import csv
import time
from datetime import datetime, time as dt_time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from hilega_backtest import (
    REPORT_DIR,
    _parameter_name,
    _print_metrics,
    _trade_rows,
    consolidate_suppressed_events,
    load_archived_sessions,
    run_paper_session,
    summarize_shadow_trades,
    summarize_trades,
)
from hilega_milega import HMConfig, HilegaMilegaScanner, HilegaPaperTrader
from candle_store import CandleStore, CsvTail


BASE_DIR = Path(__file__).resolve().parent
CANDLE_DIR = BASE_DIR / "data" / "candles"
IST = ZoneInfo("Asia/Kolkata")
POLL_SECONDS = 2
MAX_BARS_PER_TOKEN = 20000


def _event_path(config: HMConfig, suffix: str) -> Path:
    return CANDLE_DIR / f"{_parameter_name(config, suffix)}_eventv2_events.csv"


def _write_events(path: Path, events: list[dict[str, str]]) -> None:
    if not events:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=HilegaPaperTrader.EVENT_FIELDS)
        if write_header:
            writer.writeheader()
        writer.writerows(events)
        file.flush()


def _log_events(events: list[dict[str, str]]) -> None:
    for event in events:
        if event["event"] == "PAPER_BUY":
            print(
                f"{event['timestamp']} PAPER BUY {event['index']} "
                f"{event['symbol']} {event['rule_code']} "
                f"lots={event['lots']} price={event['price']} "
                f"stop={event['stop']} "
                f"other_rules={event['other_rules']}"
            )
        elif event["event"] == "PAPER_SELL":
            print(
                f"{event['timestamp']} PAPER EXIT {event['symbol']} "
                f"reason={event['exit_reason']} points={event['points_captured']} "
                f"net INR={event['net_pnl_inr']}"
            )
        elif event["event"] == "SIGNAL_SUPPRESSED":
            print(
                f"{event['timestamp']} SUPPRESSED "
                f"{event['index']} {event['rule_code']} {event['exit_reason']}"
            )
        elif event["event"] == "REGIME_TAG":
            print(
                f"{event['timestamp']} REGIME {event['index']} "
                f"{event['rule_code']}: {event['exit_reason']}"
            )
        elif event["event"] == "DATA_WARNING":
            print(
                f"{event['timestamp']} DATA WARNING: {event['exit_reason']}"
            )


def _config_from_args(args: argparse.Namespace) -> HMConfig:
    return HMConfig(
        underlying_volume_source=args.volume_source,
        htf_timeframe=args.htf,
        exit_profile=args.exit_profile,
        momentum_decay_rule=args.momentum_rule,
        hourly_bias_rule=args.hourly_rule,
        lots=args.lots,
        slippage_points_per_fill=args.slippage_points,
        sensex_slippage_multiplier=args.sensex_slippage_multiplier,
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--replay",
        metavar="YYYYMMDD",
        help="Replay a stored session deterministically without sleeping.",
    )
    parser.add_argument("--volume-source", choices=("future", "none"), default="future")
    parser.add_argument("--htf", choices=("75m", "125m"), default="75m")
    parser.add_argument(
        "--exit-profile",
        choices=("fixed_2r", "strict_sma5", "trend_hold_sma20"),
        default="strict_sma5",
    )
    parser.add_argument(
        "--momentum-rule",
        choices=("rsi_below_ema3", "literal"),
        default="rsi_below_ema3",
    )
    parser.add_argument(
        "--hourly-rule",
        choices=("consistent", "literal"),
        default="consistent",
    )
    parser.add_argument("--lots", type=int, choices=(1, 2), default=1)
    parser.add_argument("--slippage-points", type=float, default=0.05)
    parser.add_argument("--sensex-slippage-multiplier", type=float, default=2.0)
    return parser


def _replay(session_text: str, config: HMConfig) -> None:
    try:
        session_date = datetime.strptime(session_text, "%Y%m%d").date()
    except ValueError as error:
        raise ValueError("--replay must be in YYYYMMDD format") from error
    sessions = load_archived_sessions()
    if session_date not in sessions:
        raise FileNotFoundError(f"No stored candle session for {session_text}")
    source, rows = sessions[session_date]
    prior_rows = [
        row
        for prior_date, (_, day_rows) in sessions.items()
        if prior_date < session_date
        for row in day_rows
        if row.get("option_type") in {"INDEX", "FUTURE"}
        or row.get("is_future") == "1"
    ]
    events, _ = run_paper_session(session_date, rows, prior_rows, config)
    event_path = _event_path(config, session_text)
    with event_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=HilegaPaperTrader.EVENT_FIELDS)
        writer.writeheader()
        writer.writerows(events)
    metrics = summarize_trades(_trade_rows(events), session_text)
    metrics.extend(
        summarize_shadow_trades(_trade_rows(events, shadow_only=True))
    )
    summary_path = REPORT_DIR / (
        f"{_parameter_name(config, session_text)}_summary.csv"
    )
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with summary_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(metrics[0]))
        writer.writeheader()
        writer.writerows(metrics)
    print(f"Replay source: {source}")
    print(f"Paper event log: {event_path}")
    _print_metrics(metrics)


def _live(config: HMConfig) -> None:
    session_date = datetime.now(IST).date()
    sessions = load_archived_sessions()
    if session_date not in sessions:
        raise FileNotFoundError(
            f"No current-session candles found for {session_date}; "
            "run download_today_history.py first."
        )
    _, today_rows = sessions[session_date]
    prior_rows = [
        row
        for prior_date, (_, day_rows) in sessions.items()
        if prior_date < session_date
        for row in day_rows
        if row.get("option_type") in {"INDEX", "FUTURE"}
        or row.get("is_future") == "1"
    ]
    seed_rows = prior_rows + today_rows
    store = CandleStore(seed_rows, max_bars_per_token=MAX_BARS_PER_TOKEN)
    live_file = CANDLE_DIR / f"one_minute_{session_date:%Y%m%d}.csv"
    event_file = _event_path(config, session_date.strftime("%Y%m%d"))
    tail = CsvTail()
    preexisting = tail.read_new_rows(live_file)
    accepted, ignored = store.add_live_rows(preexisting)
    if ignored:
        print(f"Ignored {ignored} live rows for unknown tokens during seed.")
    known_tokens = {
        row["instrument_token"] for row in seed_rows
        if row.get("instrument_token")
    }
    seed_rows.extend(
        row for row in preexisting
        if row.get("instrument_token") in known_tokens
        and row.get("partial") != "1"
    )
    scanner = HilegaMilegaScanner(config)
    scanner.seed(
        seed_rows,
        as_of=datetime.now(IST).replace(tzinfo=None),
    )
    trader = HilegaPaperTrader(config)
    session_events: list[dict[str, str]] = []

    print("HILEGA MILEGA PAPER MONITOR — no broker order APIs or real orders")
    print(
        f"HTF={config.htf_timeframe}; LTF={','.join(config.ltf_timeframes)}; "
        f"volume source={config.underlying_volume_source}; "
        f"exit={config.exit_profile}; momentum={config.momentum_decay_rule}; "
        f"hourly={config.hourly_bias_rule}; lots={config.lots}"
    )
    if config.underlying_volume_source == "none":
        print("VWAP/AVWAP-dependent rules and confluence checks are disabled.")
    print(
        "Entry time restrictions use adaptive_paper.py: blocked 09:30-10:29 "
        "and 14:45 onward; existing positions remain managed."
    )
    print(f"Candle file: {live_file}")
    print(f"Paper event log: {event_file}")
    print(f"Loaded {len(seed_rows)} seed rows; existing live rows={accepted}.")
    print("Waiting for completed one-minute candles...")

    try:
        while True:
            new_rows = tail.read_new_rows(live_file)
            if new_rows:
                accepted, ignored = store.add_live_rows(new_rows)
                if ignored:
                    print(f"Ignored {ignored} live rows for unknown tokens.")
                rows_by_time: dict[str, list[dict[str, str]]] = {}
                for row in new_rows:
                    if row.get("partial") == "1" or not row.get("timestamp"):
                        continue
                    rows_by_time.setdefault(row["timestamp"], []).append(row)
                for value in sorted(rows_by_time):
                    minute = datetime.fromisoformat(value)
                    available_at = minute + timedelta(minutes=1)
                    minute_rows = rows_by_time[value]
                    for row in minute_rows:
                        trader.process_bar(row)
                    signal = scanner.scan(available_at, minute_rows)
                    position = trader.position
                    if position is not None:
                        active_signal = position["signal"]
                        frame = scanner.latest_frames.get(
                            (active_signal.index, active_signal.timeframe)
                        )
                        option_bar = next(
                            (
                                row for row in minute_rows
                                if row.get("symbol") == active_signal.option_symbol
                            ),
                            None,
                        )
                        if frame is not None:
                            trader.process_underlying_frame(frame, option_bar)
                    if signal is not None and not trader.open(signal):
                        if trader.last_skip_reason:
                            trader.record_entry_suppression(
                                signal,
                                trader.last_skip_reason,
                            )
                            print(
                                f"{value} PAPER SKIP {signal.option_symbol}: "
                                f"{trader.last_skip_reason}"
                            )
                    for event in consolidate_suppressed_events(
                        scanner.suppressed_events
                    ):
                        trader.record_suppression(event)
                    trader.close_at_deadline(available_at)
                    events = trader.drain_events()
                    session_events.extend(events)
                    _log_events(events)
                    _write_events(event_file, events)

            now = datetime.now(IST)
            if now.date() == session_date:
                trader.close_at_deadline(now.replace(tzinfo=None))
                events = trader.drain_events()
                session_events.extend(events)
                _log_events(events)
                _write_events(event_file, events)
                if now.time() >= dt_time(15, 40):
                    trader.close_at_session_end(
                        now.replace(tzinfo=None)
                    )
                    events = trader.drain_events()
                    session_events.extend(events)
                    _log_events(events)
                    _write_events(event_file, events)
                    print("Session ended; paper monitor stopped.")
                    _print_metrics(summarize_trades(
                        _trade_rows(session_events),
                        session_date.strftime("%Y%m%d"),
                    ))
                    return
            time.sleep(POLL_SECONDS)
    except KeyboardInterrupt:
        print("\nPaper monitor stopped; no real orders were placed.")


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()
    config = _config_from_args(args)
    if args.replay:
        _replay(args.replay, config)
    else:
        _live(config)


if __name__ == "__main__":
    main()
