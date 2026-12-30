"""Paper-only adaptive monitor; it never submits broker orders.

Run download_today_history.py and candle_engine.py first, then run this file
to simulate adaptive entries from the completed one-minute candle stream.
Use --five-minute-volume to test 5-minute context and option-volume filtering.
Default 5-minute paper settings use 1 lot, RV20 >= 1.5x, and no T1 protection.
"""

import argparse
import csv
from math import isfinite
import time
from datetime import date, datetime, time as dt_time
from pathlib import Path
from zoneinfo import ZoneInfo

from adaptive_paper import (
    DEFAULT_DAILY_LOSS_LIMIT_INR,
    MAX_PAPER_LOTS,
    AdaptivePaperScanner,
    PaperAdaptiveTrader,
)
from signal_monitor import CandleStore, CsvTail


BASE_DIR = Path(__file__).resolve().parent
CANDLE_DIR = BASE_DIR / "data" / "candles"
IST = ZoneInfo("Asia/Kolkata")
POLL_SECONDS = 2
DEFAULT_PAPER_RV20_THRESHOLD = 1.5


def _read_rows(path: Path) -> list[dict[str, str]]:
    with open(path, "r", newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def _write_events(path: Path, events: list[dict[str, str]]) -> None:
    if not events:
        return
    write_header = not path.exists() or path.stat().st_size == 0
    with open(path, "a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=PaperAdaptiveTrader.EVENT_FIELDS,
        )
        if write_header:
            writer.writeheader()
        writer.writerows(events)
        file.flush()


def _today_rows(path: Path, session_date: date) -> list[dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(
            f"Today's candle backfill is missing: {path}. "
            "Run download_today_history.py first."
        )
    rows = [
        row
        for row in _read_rows(path)
        if row.get("timestamp", "").startswith(session_date.isoformat())
        and row.get("partial") != "1"
    ]
    if not rows:
        raise ValueError(f"No completed current-session candles in {path}")
    return rows


def _event_summary(
    method_name: str,
    events: list[dict[str, str]],
) -> None:
    for event in events:
        print(
            method_name,
            event["timestamp"],
            event["event"],
            event["index"],
            event["symbol"],
            "lots=" + event["lots"],
            "price=" + event["price"],
            "stop=" + event["stop"],
            "reason=" + event["exit_reason"],
            "points=" + event["points_captured"],
            "gross INR=" + event["pnl_inr"],
        )


def _daily_loss_limit_for_run(
    *,
    five_minute_volume: bool,
    no_daily_loss_limit: bool,
) -> float | None:
    if five_minute_volume or no_daily_loss_limit:
        return None
    return DEFAULT_DAILY_LOSS_LIMIT_INR


def _paper_trader_runs(
    *,
    compare_no_t1_protection: bool,
    lots: int,
    daily_loss_limit_inr: float | None,
    protect_at_t1: bool,
    events_file: Path,
) -> list[tuple[str, PaperAdaptiveTrader, Path]]:
    if not compare_no_t1_protection:
        return [(
            "Adaptive",
            PaperAdaptiveTrader(
                lots=lots,
                daily_loss_limit_inr=daily_loss_limit_inr,
                protect_at_t1=protect_at_t1,
            ),
            events_file,
        )]
    if not protect_at_t1:
        raise ValueError(
            "The comparison requires the T1-protected method as its baseline"
        )

    protected_file = events_file.with_name(
        f"{events_file.stem}_t1_protect{events_file.suffix}"
    )
    unprotected_file = events_file.with_name(
        f"{events_file.stem}_no_t1_protect{events_file.suffix}"
    )
    return [
        (
            "T1-protected",
            PaperAdaptiveTrader(
                lots=lots,
                daily_loss_limit_inr=daily_loss_limit_inr,
                protect_at_t1=True,
            ),
            protected_file,
        ),
        (
            "No-T1-protection",
            PaperAdaptiveTrader(
                lots=lots,
                daily_loss_limit_inr=daily_loss_limit_inr,
                protect_at_t1=False,
            ),
            unprotected_file,
        ),
    ]


def _build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--no-daily-loss-limit",
        action="store_true",
        help="Disable the daily loss limit for this paper-monitor run.",
    )
    parser.add_argument(
        "--require-liquidity-sweep",
        action="store_true",
        help=(
            "Require an index liquidity sweep, reclaim, and structure break "
            "before paper entries."
        ),
    )
    parser.add_argument(
        "--protect-at-t1",
        action="store_true",
        help=(
            "After T1, activate a protective stop at T1 on the next bar; "
            "retain the existing T2 trailing behavior."
        ),
    )
    parser.add_argument(
        "--five-minute-volume",
        action="store_true",
        help=(
            "Use completed 5-minute index context and require option 5-minute "
            "RV20 at --rv20-threshold; disable the paper daily loss limit."
        ),
    )
    parser.add_argument(
        "--rv20-threshold",
        type=float,
        default=DEFAULT_PAPER_RV20_THRESHOLD,
        help=(
            "Minimum completed option 5-minute RV20 ratio for "
            f"--five-minute-volume (default: "
            f"{DEFAULT_PAPER_RV20_THRESHOLD}x)."
        ),
    )
    parser.add_argument(
        "--lots",
        type=int,
        choices=range(1, MAX_PAPER_LOTS + 1),
        default=1,
        help=f"Paper position size in lots (default: 1; max: {MAX_PAPER_LOTS}).",
    )
    parser.add_argument(
        "--compare-no-t1-protection",
        action="store_true",
        help=(
            "In 5-minute-volume mode, paper-run protected and unprotected "
            "T1 variants independently with separate logs."
        ),
    )
    return parser


def _t1_protection_enabled(args: argparse.Namespace) -> bool:
    return args.protect_at_t1 or args.compare_no_t1_protection


def main() -> None:
    parser = _build_argument_parser()
    args = parser.parse_args()
    if not isfinite(args.rv20_threshold) or args.rv20_threshold <= 0:
        parser.error("--rv20-threshold must be positive and finite")
    if (
        args.rv20_threshold != DEFAULT_PAPER_RV20_THRESHOLD
        and not args.five_minute_volume
    ):
        parser.error("--rv20-threshold requires --five-minute-volume")
    if args.compare_no_t1_protection and not args.five_minute_volume:
        parser.error(
            "--compare-no-t1-protection requires --five-minute-volume"
        )

    session_date = datetime.now(IST).date()
    backfill_file = CANDLE_DIR / (
        f"today_1minute_{session_date:%Y%m%d}.csv"
    )
    live_file = CANDLE_DIR / (
        f"one_minute_{session_date:%Y%m%d}.csv"
    )
    events_file = CANDLE_DIR / (
        f"adaptive_paper_events_{session_date:%Y%m%d}.csv"
    )

    seed_rows = _today_rows(backfill_file, session_date)
    store = CandleStore(seed_rows)
    tail = CsvTail()
    existing_live_rows = tail.read_new_rows(live_file)
    _, ignored = store.add_live_rows(existing_live_rows)
    if ignored:
        print(
            f"Ignored {ignored} existing live rows whose tokens were not "
            "in today's backfill."
        )

    scanner = AdaptivePaperScanner(
        require_liquidity_sweep=args.require_liquidity_sweep,
        five_minute_volume_filter=args.five_minute_volume,
        relative_volume_threshold=args.rv20_threshold,
    )
    scanner.seed(store.snapshot())
    daily_loss_limit = _daily_loss_limit_for_run(
        five_minute_volume=args.five_minute_volume,
        no_daily_loss_limit=args.no_daily_loss_limit,
    )
    protect_at_t1 = _t1_protection_enabled(args)
    trader_runs = _paper_trader_runs(
        compare_no_t1_protection=args.compare_no_t1_protection,
        lots=args.lots,
        daily_loss_limit_inr=daily_loss_limit,
        protect_at_t1=protect_at_t1,
        events_file=events_file,
    )

    print("ADAPTIVE PAPER MONITOR — no broker order APIs; no real orders")
    if args.five_minute_volume:
        print(
            "Strategy mode: 5m Adaptive context + completed 5m option RV20 "
            f">= {args.rv20_threshold:g}x"
        )
    else:
        print("Strategy mode: existing 1m Adaptive paper rules")
    if args.compare_no_t1_protection:
        print(
            f"Paper size: {args.lots} lot(s) per method | "
            "Maximum open positions: 1 per method"
        )
    else:
        print(
            f"Paper size: {args.lots} lot(s) | "
            "Maximum open positions: 1 total"
        )
    if daily_loss_limit is None:
        print("Paper daily loss limit: DISABLED for this run")
    else:
        print(f"Paper daily loss limit: INR {daily_loss_limit:.0f}")
    print("Entry fill: adaptive signal trigger price")
    print(
        "New-entry time filter: blocked 09:30-10:29 and 14:45 onward; "
        "open positions continue to normal exits"
    )
    print(
        "Liquidity-sweep confirmation filter: "
        + ("ON" if args.require_liquidity_sweep else "OFF")
    )
    print(
        "T1 protective stop: "
        + (
            "ON for T1-protected; OFF for no-T1-protection"
            if args.compare_no_t1_protection
            else ("ON" if protect_at_t1 else "OFF")
        )
    )
    print("Today's candle source:", live_file)
    for method_name, _, method_events_file in trader_runs:
        print(f"{method_name} paper event log:", method_events_file)
    if daily_loss_limit is None:
        print(
            "No daily loss limit is active. The configured lot size and "
            "one-position-per-method caps remain in effect. This monitor "
            "cannot place real orders."
        )
    else:
        print(
            "No separate per-trade rupee cap is configured; each entry must "
            "fit the remaining daily loss budget. This monitor cannot place "
            "real orders."
        )
    print("Waiting for candle_engine.py to append completed candles...")

    try:
        while True:
            new_rows = tail.read_new_rows(live_file)
            known_tokens = {
                row["instrument_token"] for row in store.snapshot()
            }
            live_rows = [
                row
                for row in new_rows
                if row.get("instrument_token") in known_tokens
                and row.get("partial") != "1"
            ]
            _, ignored = store.add_live_rows(new_rows)
            if ignored:
                print(
                    f"Ignored {ignored} new live rows whose tokens were "
                    "not in today's backfill."
                )

            timestamps = sorted({
                row["timestamp"]
                for row in live_rows
                if row.get("timestamp")
            })
            for value in timestamps:
                timestamp = datetime.fromisoformat(value)
                snapshot = store.snapshot()
                minute_rows = [
                    row
                    for row in snapshot
                    if row.get("timestamp") == value
                ]
                for row in minute_rows:
                    for _, trader, _ in trader_runs:
                        trader.process_bar(row)

                signal = scanner.scan(timestamp, snapshot)
                if signal is not None:
                    for method_name, trader, _ in trader_runs:
                        if trader.open(signal):
                            print(
                                f"{value} {method_name} PAPER BUY "
                                f"{signal.metadata['symbol']} "
                                f"at {signal.candidate.entry:.2f}"
                            )
                        elif trader.last_skip_reason:
                            print(
                                f"{value} {method_name} PAPER SKIP "
                                f"{signal.metadata['symbol']}: "
                                f"{trader.last_skip_reason}"
                            )

                for method_name, trader, method_events_file in trader_runs:
                    events = trader.drain_events()
                    _event_summary(method_name, events)
                    _write_events(method_events_file, events)

            now = datetime.now(IST)
            if (
                now.date() == session_date
                and now.time() >= dt_time(15, 40)
            ):
                for method_name, trader, method_events_file in trader_runs:
                    trader.close_at_session_end()
                    events = trader.drain_events()
                    _event_summary(method_name, events)
                    _write_events(method_events_file, events)
                print("Session ended; paper monitor stopped.")
                return

            time.sleep(POLL_SECONDS)
    except KeyboardInterrupt:
        print("\nPaper monitor stopped; no real orders were placed.")


if __name__ == "__main__":
    main()
