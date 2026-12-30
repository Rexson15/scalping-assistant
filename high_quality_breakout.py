import csv
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path

from backtest_signals import find_triggers
from signal_engine import (
    analyze_frame,
    resample_bars,
    score_frames,
)


BASE_DIR = Path(__file__).resolve().parent
CANDLE_DIR = BASE_DIR / "data" / "candles"


def is_near_atm(strike: float, index_spot: float, tolerance_points: float) -> bool:
    return abs(strike - index_spot) <= tolerance_points


def next_bar_entry_outcome(
    trigger_entry: float,
    stop_loss: float,
    target_1: float,
    target_2: float,
    bars: list[dict[str, str]],
    trigger_timestamp: datetime,
    slippage_points: float = 0.0,
) -> dict[str, object]:
    entry = trigger_entry + slippage_points
    deadline = trigger_timestamp + timedelta(minutes=6)
    adjusted_stop = stop_loss + slippage_points
    adjusted_target_1 = target_1 + slippage_points
    adjusted_target_2 = target_2 + slippage_points

    following_bars = [
        bar for bar in bars
        if datetime.fromisoformat(bar["timestamp"]) > trigger_timestamp
    ]
    if not following_bars:
        return {
            "exit_reason": "NO_NEXT_BAR",
            "entry": entry,
            "exit": entry,
            "points": 0.0,
            "target_1_hit": False,
            "target_2_hit": False,
        }

    next_bar = following_bars[0]
    next_timestamp = datetime.fromisoformat(next_bar["timestamp"])
    entry = float(next_bar["open"]) + slippage_points
    adjusted_stop = entry - (trigger_entry - stop_loss)
    adjusted_target_1 = entry + (target_1 - trigger_entry)
    adjusted_target_2 = entry + (target_2 - trigger_entry)
    exit_reason = "NO_EXIT_5M"
    exit_price = entry

    for bar in following_bars:
        timestamp = datetime.fromisoformat(bar["timestamp"])
        if timestamp > deadline:
            break

        high = float(bar["high"])
        low = float(bar["low"])
        close = float(bar["close"])

        if low <= adjusted_stop:
            exit_reason = "STOP"
            exit_price = adjusted_stop
            break
        if high >= adjusted_target_2:
            exit_reason = "T2"
            exit_price = adjusted_target_2
            break
        if high >= adjusted_target_1:
            exit_reason = "T1"
            exit_price = adjusted_target_1
            break
        exit_price = close

    return {
        "exit_reason": exit_reason,
        "entry": entry,
        "exit": exit_price,
        "points": exit_price - entry,
        "target_1_hit": exit_reason in ("T1", "T2"),
        "target_2_hit": exit_reason == "T2",
    }


def load_full_day() -> list[dict[str, str]]:
    rows = []
    for file_name in (
        "historical_1minute_20261120.csv",
        "market_day_1minute_20261120.csv",
    ):
        path = CANDLE_DIR / file_name
        if not path.exists():
            continue
        with open(path, "r", newline="", encoding="utf-8") as file:
            rows.extend(csv.DictReader(file))
    return [
        row for row in rows
        if "09:30" <= row["timestamp"][11:16] <= "15:30"
    ]


def main() -> None:
    session_rows = load_full_day()
    triggers, skipped = find_triggers(
        session_rows,
        datetime(2026, 11, 20).date(),
    )

    bars_by_token = defaultdict(list)
    index_bars = defaultdict(list)
    for row in session_rows:
        bars_by_token[row["instrument_token"]].append(row)
        if row["option_type"] == "INDEX":
            index_bars[row["index"]].append(row)
    for bars in bars_by_token.values():
        bars.sort(key=lambda row: row["timestamp"])
    for bars in index_bars.values():
        bars.sort(key=lambda row: row["timestamp"])

    report_rows = []
    for trigger in triggers:
        if trigger.setup not in (
            "Bullish breakout",
            "Bearish breakout",
            "H1",
            "H2",
            "L1",
            "L2",
        ):
            continue

        option_bars = bars_by_token.get(trigger.instrument_token, [])
        index_candle = [
            bar for bar in index_bars.get(trigger.index, [])
            if bar["timestamp"] <= trigger.timestamp.strftime(
                "%Y-%m-%d %H:%M:%S"
            )
        ]
        index_spot = (
            float(index_candle[-1]["close"])
            if index_candle
            else None
        )
        strike = float(
            option_bars[0]["strike"]
        ) if option_bars else None
        atm = (
            is_near_atm(strike, index_spot, 50.0)
            if strike is not None and index_spot is not None
            else False
        )
        if not atm:
            continue

        outcome = next_bar_entry_outcome(
            trigger.entry,
            trigger.stop,
            trigger.target_1,
            trigger.target_2,
            option_bars,
            trigger.timestamp,
        )
        report_rows.append({
            "trigger_timestamp": trigger.timestamp.strftime(
                "%Y-%m-%d %H:%M:%S"
            ),
            "index": trigger.index,
            "symbol": trigger.symbol,
            "option_type": trigger.option_type,
            "setup": trigger.setup,
            "entry": f"{outcome['entry']:.2f}",
            "exit_reason": outcome["exit_reason"],
            "points_captured": f"{outcome['points']:.2f}",
            "target_1_hit": outcome["target_1_hit"],
            "target_2_hit": outcome["target_2_hit"],
            "atm_within_50": atm,
        })

    output_file = CANDLE_DIR / "high_quality_breakout_20261120.csv"
    fields = [
        "trigger_timestamp",
        "index",
        "symbol",
        "option_type",
        "setup",
        "entry",
        "exit_reason",
        "points_captured",
        "target_1_hit",
        "target_2_hit",
        "atm_within_50",
    ]
    with open(output_file, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(report_rows)

    print(f"Saved {len(report_rows)} high-quality breakout candidates")
    print("Output:", output_file)


if __name__ == "__main__":
    main()
