import argparse
import csv
import logging
import time
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path

from candle_store import CandleStore
from rexjesusstratergy import (
    EntrySignal,
    FORCE_EXIT_TIME,
    RexJesusEngine,
    TradeExit,
    aggregate_three_minute_bars,
)
from settings import DATA_DIR, IST


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)
LOGGER = logging.getLogger("rexjesusstratergy.paper")
POLL_SECONDS = 2.0
LATE_ROW_OVERLAP = timedelta(minutes=5)
RECENT_ONE_MINUTE_WINDOW = timedelta(minutes=12)
BAR_ARRIVAL_GRACE = timedelta(seconds=8)

TRADE_FIELDS = [
    "timestamp",
    "action",
    "index",
    "side",
    "option_symbol",
    "option_entry",
    "option_exit",
    "option_mark_timestamp",
    "index_entry",
    "index_stop",
    "index_target",
    "index_atr",
    "entry_rsi",
    "lots",
    "lot_size",
    "exit_reason",
    "gross_pnl_inr",
]


def _write_event(
    path: Path,
    event: tuple[str, object],
    trader_lots: int,
    prior_position: EntrySignal | None,
) -> None:
    action, payload = event
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists() and path.stat().st_size > 0
    with path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=TRADE_FIELDS)
        if not exists:
            writer.writeheader()
        if action == "ENTRY":
            position = payload
            if not isinstance(position, EntrySignal):
                raise TypeError("ENTRY event must contain an EntrySignal")
            row = {
                "timestamp": position.timestamp.strftime("%Y-%m-%d %H:%M:%S"),
                "action": action,
                "index": position.index,
                "side": position.side,
                "option_symbol": position.option_symbol,
                "option_entry": f"{position.option_entry:.2f}",
                "option_exit": "",
                "option_mark_timestamp": "",
                "index_entry": f"{position.index_entry:.2f}",
                "index_stop": f"{position.stop:.2f}",
                "index_target": f"{position.target:.2f}",
                "index_atr": f"{position.atr:.2f}",
                "entry_rsi": f"{position.rsi:.2f}",
                "lots": trader_lots,
                "lot_size": position.lot_size,
                "exit_reason": "",
                "gross_pnl_inr": "",
            }
        elif action == "EXIT":
            trade_exit = payload
            if not isinstance(trade_exit, TradeExit) or prior_position is None:
                raise TypeError("EXIT event requires a TradeExit and prior position")
            row = {
                "timestamp": trade_exit.timestamp.strftime("%Y-%m-%d %H:%M:%S"),
                "action": action,
                "index": prior_position.index,
                "side": prior_position.side,
                "option_symbol": prior_position.option_symbol,
                "option_entry": f"{prior_position.option_entry:.2f}",
                "option_exit": f"{trade_exit.option_exit:.2f}",
                "option_mark_timestamp": (
                    trade_exit.option_mark_timestamp.strftime(
                        "%Y-%m-%d %H:%M:%S"
                    )
                ),
                "index_entry": f"{prior_position.index_entry:.2f}",
                "index_stop": f"{prior_position.stop:.2f}",
                "index_target": f"{prior_position.target:.2f}",
                "index_atr": f"{prior_position.atr:.2f}",
                "entry_rsi": f"{prior_position.rsi:.2f}",
                "lots": trader_lots,
                "lot_size": prior_position.lot_size,
                "exit_reason": trade_exit.reason,
                "gross_pnl_inr": f"{trade_exit.pnl_inr:.2f}",
            }
        else:
            return
        writer.writerow(row)


def _group_by_timestamp(
    bars: list[dict[str, object]],
) -> dict[str, list[dict[str, object]]]:
    grouped: dict[str, list[dict[str, object]]] = defaultdict(list)
    for bar in bars:
        grouped[str(bar["timestamp"])].append(bar)
    return grouped


def _process_timestamp(
    engine: RexJesusEngine,
    timestamp: datetime,
    minute_bars: list[dict[str, object]],
    *,
    allow_trades: bool,
    log_path: Path | None,
) -> None:
    index_bars = [
        bar for bar in minute_bars if bar["option_type"] == "INDEX"
    ]
    option_bars = [
        bar for bar in minute_bars if bar["option_type"] != "INDEX"
    ]
    prior_position = engine.trader.position
    events = engine.process(
        timestamp,
        index_bars,
        option_bars,
        allow_trades=allow_trades,
    )
    for action, payload in events:
        if action == "ENTRY" and isinstance(payload, EntrySignal):
            LOGGER.info(
                "%s ENTRY %s %s %s option=%.2f index=%.2f "
                "SL=%.2f target=%.2f",
                payload.timestamp,
                payload.index,
                payload.side,
                payload.option_symbol,
                payload.option_entry,
                payload.index_entry,
                payload.stop,
                payload.target,
            )
        elif action == "EXIT" and isinstance(payload, TradeExit):
            LOGGER.info(
                "%s EXIT %s reason=%s option=%.2f gross P&L=%.2f",
                payload.timestamp,
                prior_position.option_symbol if prior_position else "",
                payload.reason,
                payload.option_exit,
                payload.pnl_inr,
            )
        elif action == "EXIT_WAITING_FOR_OPTION_BAR":
            LOGGER.warning(
                "%s: exit signal but no matching option candle for %s",
                timestamp,
                payload,
            )
        if log_path is not None:
            _write_event(
                log_path,
                (action, payload),
                engine.trader.lots,
                prior_position,
            )


def _warm_and_replay(
    engine: RexJesusEngine,
    rows: list[dict[str, str]],
    today,
    log_path: Path,
) -> set[str]:
    three_minute_bars = aggregate_three_minute_bars(rows)
    groups = _group_by_timestamp(three_minute_bars)
    for timestamp_text, minute_bars in sorted(groups.items()):
        timestamp = datetime.fromisoformat(timestamp_text)
        is_today = timestamp.date() == today
        _process_timestamp(
            engine,
            timestamp,
            minute_bars,
            allow_trades=is_today,
            log_path=None,
        )
    return set(groups)


def _force_time_exit(
    engine: RexJesusEngine,
    now: datetime,
    log_path: Path,
) -> None:
    local_now = now.replace(tzinfo=None)
    position = engine.trader.position
    if position is None or local_now.time() < FORCE_EXIT_TIME:
        return
    marks = [
        bar
        for bars in engine.option_history.values()
        for bar in bars
        if bar["symbol"] == position.option_symbol
        and datetime.fromisoformat(str(bar["timestamp"])).date()
        == local_now.date()
        and datetime.fromisoformat(str(bar["timestamp"])) <= local_now
    ]
    latest = max(marks, key=lambda bar: str(bar["timestamp"]), default=None)
    if latest is None:
        LOGGER.error(
            "Cannot force time exit for %s: no same-day option mark exists",
            position.option_symbol,
        )
        return
    mark_time = datetime.fromisoformat(str(latest["timestamp"]))
    reason = (
        "TIME_EXIT"
        if local_now - mark_time <= timedelta(minutes=3)
        else "TIME_EXIT_STALE_MARK"
    )
    prior_position = position
    trade_exit = engine.trader.close(
        local_now,
        float(latest["close"]),
        reason,
        option_mark_timestamp=mark_time,
    )
    LOGGER.warning(
        "%s forced time exit %s at option mark %.2f (mark at %s); gross P&L %.2f",
        now,
        prior_position.option_symbol,
        trade_exit.option_exit,
        trade_exit.option_mark_timestamp,
        trade_exit.pnl_inr,
    )
    _write_event(
        log_path,
        ("EXIT", trade_exit),
        engine.trader.lots,
        prior_position,
    )


def run(lots: int = 1, poll_seconds: float = POLL_SECONDS) -> None:
    today = datetime.now(IST).date()
    store = CandleStore()
    engine = RexJesusEngine(lots=lots)
    log_path = DATA_DIR / f"rexjesusstratergy_trades_{today:%Y%m%d}.csv"
    all_rows = store.read_rows()
    processed_groups = _warm_and_replay(
        engine,
        all_rows,
        today,
        log_path,
    )
    last_minute = max(
        (row["timestamp"] for row in all_rows),
        default=None,
    )
    recent_rows = {
        (int(row["instrument_token"]), row["timestamp"]): row
        for row in all_rows
        if last_minute is not None
        and datetime.fromisoformat(row["timestamp"])
        >= datetime.fromisoformat(last_minute) - RECENT_ONE_MINUTE_WINDOW
    }
    LOGGER.info(
        "Paper-only %s: 3-minute index signals; option volume and premium "
        "fills; %d lot(s); one open position; max two trades per index/day",
        "rexjesusstratergy",
        lots,
    )
    LOGGER.info(
        "Supertrend(10,3), RSI(14), EMA(50), stop 0.8x index ATR, "
        "target 1.5x index ATR; exit by 15:15; no order APIs"
    )
    if engine.trader.position is not None:
        LOGGER.info(
            "Restored paper position: %s %s at option premium %.2f",
            engine.trader.position.index,
            engine.trader.position.option_symbol,
            engine.trader.position.option_entry,
        )

    while True:
        query_after = None
        if last_minute is not None:
            query_after = (
                datetime.fromisoformat(last_minute) - LATE_ROW_OVERLAP
            ).strftime("%Y-%m-%d %H:%M:%S")
        latest_rows = store.read_rows(
            session_date=today,
            after_timestamp=query_after,
        )
        for row in latest_rows:
            recent_rows[(int(row["instrument_token"]), row["timestamp"])] = row
        if latest_rows:
            newest = max(row["timestamp"] for row in latest_rows)
            if last_minute is None or newest > last_minute:
                last_minute = newest
        if last_minute is not None:
            latest_time = datetime.fromisoformat(last_minute)
            cutoff = latest_time - RECENT_ONE_MINUTE_WINDOW
            recent_rows = {
                key: row
                for key, row in recent_rows.items()
                if datetime.fromisoformat(row["timestamp"]) >= cutoff
            }
            recent_three_minute = aggregate_three_minute_bars(
                list(recent_rows.values())
            )
            pending = _group_by_timestamp(recent_three_minute)
            ready_before = datetime.now(IST) - BAR_ARRIVAL_GRACE
            for timestamp_text, minute_bars in sorted(pending.items()):
                if timestamp_text in processed_groups:
                    continue
                timestamp = datetime.fromisoformat(timestamp_text)
                if timestamp > ready_before:
                    continue
                _process_timestamp(
                    engine,
                    timestamp,
                    minute_bars,
                    allow_trades=timestamp.date() == today,
                    log_path=log_path,
                )
                processed_groups.add(timestamp_text)
        now = datetime.now(IST)
        if now.date() == today:
            _force_time_exit(engine, now, log_path)
            if now.time().replace(tzinfo=None) >= FORCE_EXIT_TIME + timedelta(minutes=5):
                LOGGER.info("Session strategy run complete")
                return
        time.sleep(poll_seconds)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Run rexjesusstratergy in paper mode; never submits broker orders."
        )
    )
    parser.add_argument("--lots", type=int, default=1, choices=(1, 2))
    parser.add_argument("--poll-seconds", type=float, default=POLL_SECONDS)
    args = parser.parse_args()
    if args.poll_seconds <= 0:
        parser.error("--poll-seconds must be positive")
    run(args.lots, args.poll_seconds)


if __name__ == "__main__":
    main()
