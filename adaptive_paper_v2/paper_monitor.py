import argparse
import csv
import logging
import time
from collections import defaultdict
from datetime import date, datetime, time as day_time
from pathlib import Path

from adaptive_paper import (
    AdaptivePaperScanner,
    FIVE_MINUTE_RELATIVE_VOLUME_THRESHOLD,
    PaperAdaptiveTrader,
)
from candle_store import CandleStore
from settings import DATA_DIR, IST


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)
LOGGER = logging.getLogger("adaptive_paper_v2.monitor")


def _minute_groups(
    rows: list[dict[str, str]],
) -> list[tuple[str, list[dict[str, str]]]]:
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[row["timestamp"]].append(row)
    return sorted(grouped.items())


def _write_events(path: Path, events: list[dict[str, str]]) -> None:
    if not events:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists() and path.stat().st_size > 0
    with path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=PaperAdaptiveTrader.EVENT_FIELDS,
        )
        if not exists:
            writer.writeheader()
        writer.writerows(events)


def _process_group(
    timestamp_text: str,
    minute_rows: list[dict[str, str]],
    session_rows: list[dict[str, str]],
    scanner: AdaptivePaperScanner,
    trader: PaperAdaptiveTrader,
    log_path: Path | None,
) -> None:
    timestamp = datetime.fromisoformat(timestamp_text)
    session_rows.extend(minute_rows)
    for row in minute_rows:
        trader.process_bar(row)
    signal = scanner.scan(timestamp, session_rows)
    if signal is not None and trader.open(signal):
        LOGGER.info(
            "PAPER BUY %s %s at %.2f; setup=%s",
            signal.metadata["index"],
            signal.metadata["symbol"],
            signal.candidate.entry,
            signal.candidate.setup,
        )
    elif signal is not None and trader.last_skip_reason:
        LOGGER.info(
            "PAPER SKIP %s: %s",
            signal.metadata["symbol"],
            trader.last_skip_reason,
        )
    events = trader.drain_events()
    for event in events:
        LOGGER.info(
            "%s %s %s price=%s P&L=%s",
            event["timestamp"],
            event["event"],
            event["symbol"],
            event["price"],
            event["pnl_inr"],
        )
    if log_path is not None:
        _write_events(log_path, events)


def run(
    *,
    lots: int,
    rv20_threshold: float,
    protect_at_t1: bool,
    poll_seconds: float,
) -> None:
    today = datetime.now(IST).date()
    store = CandleStore()
    all_rows = store.read_rows()
    prior_rows = [
        row for row in all_rows
        if datetime.fromisoformat(row["timestamp"]).date() < today
    ]
    session_rows: list[dict[str, str]] = []
    scanner = AdaptivePaperScanner(
        five_minute_volume_filter=True,
        relative_volume_threshold=rv20_threshold,
    )
    scanner.seed(prior_rows)
    trader = PaperAdaptiveTrader(
        lots=lots,
        daily_loss_limit_inr=None,
        protect_at_t1=protect_at_t1,
    )
    log_path = DATA_DIR / (
        f"paper_events_{today:%Y%m%d}_{lots}lot_rv{rv20_threshold:g}_"
        f"{'t1' if protect_at_t1 else 'no_t1'}.csv"
    )
    todays_rows = [
        row for row in all_rows
        if datetime.fromisoformat(row["timestamp"]).date() == today
    ]
    last_processed = None
    for timestamp_text, minute_rows in _minute_groups(todays_rows):
        _process_group(
            timestamp_text,
            minute_rows,
            session_rows,
            scanner,
            trader,
            None,
        )
        last_processed = timestamp_text
    trader.drain_events()
    LOGGER.info(
        "Paper monitor started: 1-minute candles, RV20 >= %.2fx, %d lot(s), "
        "T1 protection %s; one open position; time filter enabled",
        rv20_threshold,
        lots,
        "ON" if protect_at_t1 else "OFF",
    )
    LOGGER.info("Replayed today's completed bars silently; log: %s", log_path)

    stale_warning_at = None
    try:
        while True:
            new_rows = store.read_rows(
                session_date=today,
                after_timestamp=last_processed,
            )
            if new_rows:
                stale_warning_at = None
                for timestamp_text, minute_rows in _minute_groups(new_rows):
                    _process_group(
                        timestamp_text,
                        minute_rows,
                        session_rows,
                        scanner,
                        trader,
                        log_path,
                    )
                    last_processed = timestamp_text
            else:
                now = datetime.now(IST)
                if (
                    now.date() == today
                    and day_time(9, 15) <= now.time() < day_time(15, 40)
                ):
                    if stale_warning_at is None:
                        stale_warning_at = now
                    elif (now - stale_warning_at).total_seconds() >= 120:
                        LOGGER.warning(
                            "No new completed candle rows for at least "
                            "two minutes during market hours"
                        )
                        stale_warning_at = now
                if now.date() == today and now.time() >= day_time(15, 40):
                    trader.close_at_session_end()
                    _write_events(log_path, trader.drain_events())
                    LOGGER.info("Market session ended; paper monitor stopped")
                    return
                time.sleep(poll_seconds)
    except KeyboardInterrupt:
        LOGGER.info("Stopping paper monitor; no live orders were placed")
        trader.close_at_session_end()
        _write_events(log_path, trader.drain_events())


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the Adaptive paper monitor; no order APIs are used."
    )
    parser.add_argument("--lots", type=int, default=1, choices=(1, 2))
    parser.add_argument(
        "--rv20-threshold",
        type=float,
        default=FIVE_MINUTE_RELATIVE_VOLUME_THRESHOLD,
    )
    parser.add_argument("--protect-at-t1", action="store_true")
    parser.add_argument("--poll-seconds", type=float, default=2.0)
    args = parser.parse_args()
    if args.rv20_threshold <= 0:
        parser.error("--rv20-threshold must be positive")
    if args.poll_seconds <= 0:
        parser.error("--poll-seconds must be positive")
    run(
        lots=args.lots,
        rv20_threshold=args.rv20_threshold,
        protect_at_t1=args.protect_at_t1,
        poll_seconds=args.poll_seconds,
    )


if __name__ == "__main__":
    main()
