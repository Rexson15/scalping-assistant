import csv
import sys
from bisect import bisect_right
from collections import Counter
from dataclasses import dataclass
from datetime import date, datetime, time as dt_time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from option_selection import is_within_spot_range
from signal_engine import (
    Opportunity,
    analyze_frame,
    analyze_frames,
    resample_bars,
    score_frames,
)


BASE_DIR = Path(__file__).resolve().parent
CANDLE_DIR = BASE_DIR / "data" / "candles"
IST = ZoneInfo("Asia/Kolkata")
MAX_ALIGNMENT_GAP = timedelta(minutes=5)
HOLDING_PERIOD = timedelta(minutes=5)
ENTRY_START = dt_time(9, 30)
ENTRY_END = dt_time(15, 30)
INDICATOR_CONFIRMATIONS = {
    "option MACD momentum",
    "option RSI momentum",
    "Bollinger expansion",
    "option volume expansion",
}


@dataclass(frozen=True)
class Trigger:
    index: str
    symbol: str
    option_type: str
    instrument_token: str
    timestamp: datetime
    score: int
    entry: float
    stop: float
    target_1: float
    target_2: float
    indicator_confirmations: tuple[str, ...] = ()
    setup: str | None = None
    market_state: str = "trading_range"
    setup_grade: int = 0


@dataclass(frozen=True)
class Outcome:
    target_1_hit: bool
    target_2_hit: bool
    stop_before_target_1: bool
    stop_after_target_1: bool
    no_exit_within_window: bool


def _parse_time(value: str) -> datetime:
    try:
        return datetime.fromisoformat(value)
    except ValueError as error:
        raise ValueError(f"Invalid candle timestamp: {value!r}") from error


def _in_entry_window(timestamp: datetime, session_date: date) -> bool:
    return (
        timestamp.date() == session_date
        and ENTRY_START <= timestamp.time() <= ENTRY_END
    )


def resolve_outcome(trigger: Trigger, future_bars: list[dict[str, str]]) -> Outcome:
    deadline = trigger.timestamp + HOLDING_PERIOD
    target_1_hit = False
    target_2_hit = False

    for bar in future_bars:
        timestamp = _parse_time(bar["timestamp"])
        if timestamp <= trigger.timestamp:
            continue
        if timestamp > deadline:
            break

        high = float(bar["high"])
        low = float(bar["low"])
        stop_hit = low <= trigger.stop

        if stop_hit:
            return Outcome(
                target_1_hit=target_1_hit,
                target_2_hit=target_2_hit,
                stop_before_target_1=not target_1_hit,
                stop_after_target_1=target_1_hit,
                no_exit_within_window=False,
            )

        if high >= trigger.target_1:
            target_1_hit = True
        if high >= trigger.target_2:
            target_2_hit = True

        if target_2_hit:
            return Outcome(
                target_1_hit=True,
                target_2_hit=True,
                stop_before_target_1=False,
                stop_after_target_1=False,
                no_exit_within_window=False,
            )

    return Outcome(
        target_1_hit=target_1_hit,
        target_2_hit=target_2_hit,
        stop_before_target_1=False,
        stop_after_target_1=False,
        no_exit_within_window=not target_1_hit,
    )


def find_triggers(
    rows: list[dict[str, str]],
    session_date: date,
) -> tuple[list[Trigger], int]:
    indexes: dict[str, list[dict[str, str]]] = {}
    options: dict[tuple[str, str], list[dict[str, str]]] = {}
    metadata = {}

    for row in rows:
        index_name = row.get("index")
        option_type = row.get("option_type")
        token = row.get("instrument_token")
        if not index_name or not option_type or not token:
            raise ValueError("Missing instrument metadata in candle rows")
        if option_type == "INDEX":
            indexes.setdefault(index_name, []).append(row)
        else:
            key = (index_name, token)
            options.setdefault(key, []).append(row)
            metadata[key] = row

    for bars in indexes.values():
        bars.sort(key=lambda row: row["timestamp"])
    for bars in options.values():
        bars.sort(key=lambda row: row["timestamp"])

    index_times = {
        index_name: [_parse_time(row["timestamp"]) for row in bars]
        for index_name, bars in indexes.items()
    }
    index_frames_1m = {
        index_name: analyze_frames(bars, "1m")
        for index_name, bars in indexes.items()
    }
    option_frames = {
        key: analyze_frames(bars, "1m")
        for key, bars in options.items()
    }

    triggers = []
    skipped_stale = 0
    index_frame_cache = {}

    for (index_name, token), option_bars in options.items():
        underlying = indexes.get(index_name, [])
        underlying_times = index_times.get(index_name, [])
        if not underlying:
            raise ValueError(f"No underlying index candles for {index_name}")

        previous_triggered = False
        previous_option_time = None

        for option_index, option_bar in enumerate(option_bars):
            timestamp = _parse_time(option_bar["timestamp"])
            if timestamp.date() < session_date:
                continue
            if timestamp.date() > session_date or timestamp.time() > ENTRY_END:
                break
            if timestamp.time() < dt_time(9, 15):
                continue

            if (
                previous_option_time is not None
                and timestamp - previous_option_time > timedelta(minutes=1)
            ):
                previous_triggered = False

            index_end = bisect_right(underlying_times, timestamp)
            if index_end == 0:
                previous_triggered = False
                previous_option_time = timestamp
                continue

            index_time = underlying_times[index_end - 1]
            if (
                index_time.date() != timestamp.date()
                or timestamp - index_time > MAX_ALIGNMENT_GAP
            ):
                previous_triggered = False
                previous_option_time = timestamp
                continue

            frame_key = (index_name, index_end)
            frames = index_frame_cache.get(frame_key)
            if frames is None:
                index_prefix = underlying[:index_end]
                frames = (
                    index_frames_1m[index_name][index_end - 1],
                    analyze_frame(resample_bars(index_prefix, 5), "5m"),
                    analyze_frame(resample_bars(index_prefix, 15), "15m"),
                )
                index_frame_cache[frame_key] = frames

            option_metadata = metadata[(index_name, token)]
            if not is_within_spot_range(
                float(option_metadata["strike"]),
                frames[0].close,
            ):
                previous_triggered = False
                previous_option_time = timestamp
                continue

            option_frame = option_frames[(index_name, token)][option_index]
            result = score_frames(
                *frames,
                option_frame,
                option_metadata["option_type"],
            )
            triggered = result.qualifies and result.status == "TRIGGERED"

            if (
                _in_entry_window(timestamp, session_date)
                and triggered
                and not previous_triggered
            ):
                if (
                    result.entry_trigger is not None
                    and result.stop_loss is not None
                    and result.target_1 is not None
                    and result.target_2 is not None
                    and result.entry_trigger > result.stop_loss
                ):
                    triggers.append(Trigger(
                        index=index_name,
                        symbol=option_metadata["symbol"],
                        option_type=result.option_type,
                        instrument_token=token,
                        timestamp=timestamp,
                        score=result.score,
                        entry=result.entry_trigger,
                        stop=result.stop_loss,
                        target_1=result.target_1,
                        target_2=result.target_2,
                        indicator_confirmations=tuple(
                            label for label in result.confirmations
                            if label in INDICATOR_CONFIRMATIONS
                        ),
                        setup=result.setup,
                        market_state=index_frame_cache[
                            (index_name, index_end)
                        ][0].market_state,
                        setup_grade=index_frame_cache[
                            (index_name, index_end)
                        ][0].setup_grade,
                    ))
                else:
                    skipped_stale += 1

            previous_triggered = triggered
            previous_option_time = timestamp

    triggers.sort(key=lambda item: (item.timestamp, item.index, item.symbol))
    return triggers, skipped_stale


def _summarize(
    triggers: list[Trigger],
    rows: list[dict[str, str]],
) -> dict[str, int]:
    bars_by_token: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        bars_by_token.setdefault(row["instrument_token"], []).append(row)
    for bars in bars_by_token.values():
        bars.sort(key=lambda row: row["timestamp"])

    totals = {
        "triggers": len(triggers),
        "target_1": 0,
        "target_2": 0,
        "stopped_before_target_1": 0,
        "stopped_after_target_1": 0,
        "no_exit_within_5m": 0,
    }
    for trigger in triggers:
        outcome = resolve_outcome(
            trigger,
            bars_by_token.get(trigger.instrument_token, []),
        )
        totals["target_1"] += int(outcome.target_1_hit)
        totals["target_2"] += int(outcome.target_2_hit)
        totals["stopped_before_target_1"] += int(outcome.stop_before_target_1)
        totals["stopped_after_target_1"] += int(outcome.stop_after_target_1)
        totals["no_exit_within_5m"] += int(outcome.no_exit_within_window)
    return totals


def _latest_history_file() -> Path:
    files = sorted(CANDLE_DIR.glob("historical_1minute_*.csv"))
    if not files:
        raise FileNotFoundError(
            f"No historical candle files found in {CANDLE_DIR}"
        )
    return files[-1]


def main() -> None:
    if len(sys.argv) > 3:
        raise SystemExit(
            "Usage: python backtest_signals.py [YYYY-MM-DD] [history_csv]"
        )

    session_date = (
        date.fromisoformat(sys.argv[1])
        if len(sys.argv) >= 2
        else datetime.now(IST).date() - timedelta(days=1)
    )
    file_path = Path(sys.argv[2]) if len(sys.argv) == 3 else _latest_history_file()

    with open(file_path, "r", newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    if not rows:
        raise ValueError(f"No candles found in {file_path}")

    triggers, skipped = find_triggers(rows, session_date)
    totals = _summarize(triggers, rows)

    print("HISTORICAL RULE-BASED BACKTEST — not a live signal")
    print("File:", file_path)
    print("Session:", session_date, "| entry window: 09:30–15:30 IST")
    print("Continuous triggered episodes:", totals["triggers"])
    print("Target 1 before stop within 5 minutes:", totals["target_1"])
    print("Target 2 before stop within 5 minutes:", totals["target_2"])
    print("Stopped before Target 1:", totals["stopped_before_target_1"])
    print("Stopped after Target 1:", totals["stopped_after_target_1"])
    print("Neither Target 1 nor stop within 5 minutes:", totals["no_exit_within_5m"])
    print("Triggers skipped without valid levels:", skipped)
    if triggers:
        indicator_distribution = Counter(
            len(trigger.indicator_confirmations)
            for trigger in triggers
        )
        indicator_totals = Counter(
            label
            for trigger in triggers
            for label in trigger.indicator_confirmations
        )
        print("\nIndicator confirmations among triggered episodes:")
        for count in range(5):
            print(
                f"{count}/4 indicators: "
                f"{indicator_distribution[count]} episodes"
            )
        for label in sorted(INDICATOR_CONFIRMATIONS):
            print(f"{label}: {indicator_totals[label]} episodes")

    if triggers:
        print("\nTrigger details:")
        for trigger in triggers:
            print(
                f"{trigger.timestamp:%H:%M} {trigger.index} {trigger.symbol} "
                f"{trigger.option_type} score={trigger.score}/12 "
                f"entry={trigger.entry:.2f} stop={trigger.stop:.2f} "
                f"T1={trigger.target_1:.2f} T2={trigger.target_2:.2f}"
            )


if __name__ == "__main__":
    main()
