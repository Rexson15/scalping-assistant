import csv
from collections import defaultdict
from datetime import date, datetime, timedelta
from pathlib import Path

from auction_engine import (
    analyze_auction,
    normalize_bars,
    resample_bars,
    score_auction_frames,
)
from option_selection import is_within_spot_range


BASE_DIR = Path(__file__).resolve().parent
CANDLE_DIR = BASE_DIR / "data" / "candles"
SESSION_DATE = date(2026, 11, 20)


def load_rows() -> list[dict[str, str]]:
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


def resolve_outcome(
    trigger_timestamp: datetime,
    entry: float,
    stop: float,
    target_1: float,
    target_2: float,
    option_bars: list[dict[str, str]],
) -> dict[str, object]:
    deadline = trigger_timestamp + timedelta(minutes=5)
    target_1_hit = False
    target_2_hit = False

    for bar in option_bars:
        timestamp = datetime.fromisoformat(bar["timestamp"])
        if timestamp <= trigger_timestamp:
            continue
        if timestamp > deadline:
            break

        high = float(bar["high"])
        low = float(bar["low"])
        if low <= stop:
            return {
                "exit_reason": "STOP",
                "target_1_hit": target_1_hit,
                "target_2_hit": target_2_hit,
                "points_captured": stop - entry,
            }
        if high >= target_2:
            target_2_hit = True
            target_1_hit = True
            return {
                "exit_reason": "T2",
                "target_1_hit": target_1_hit,
                "target_2_hit": target_2_hit,
                "points_captured": target_2 - entry,
            }
        if high >= target_1:
            target_1_hit = True

    exit_points = float(option_bars[-1]["close"]) - entry
    for bar in reversed(option_bars):
        timestamp = datetime.fromisoformat(bar["timestamp"])
        if trigger_timestamp < timestamp <= deadline:
            exit_points = float(bar["close"]) - entry
            break

    return {
        "exit_reason": "NO_EXIT_5M",
        "target_1_hit": target_1_hit,
        "target_2_hit": target_2_hit,
        "points_captured": exit_points,
    }


def main() -> None:
    rows = load_rows()
    index_bars = defaultdict(list)
    option_bars = defaultdict(list)
    metadata = {}

    for row in rows:
        if row["option_type"] == "INDEX":
            index_bars[row["index"]].append(row)
        else:
            key = (row["index"], row["instrument_token"])
            option_bars[key].append(row)
            metadata[key] = row
    for bars in index_bars.values():
        bars.sort(key=lambda row: row["timestamp"])
    for bars in option_bars.values():
        bars.sort(key=lambda row: row["timestamp"])

    index_times = {
        name: [datetime.fromisoformat(row["timestamp"]) for row in bars]
        for name, bars in index_bars.items()
    }
    index_frames = {}
    for name, bars in index_bars.items():
        normalized = normalize_bars(bars)
        frame_maps = {"1m": {}, "5m": {}, "15m": {}}
        for end in range(60, len(normalized) + 1):
            timestamp = normalized[end - 1]["timestamp"]
            prefix = normalized[:end]
            frame_maps["1m"][timestamp] = analyze_auction(prefix, "1m")
            bars5 = resample_bars(prefix, 5)
            bars15 = resample_bars(prefix, 15)
            if len(bars5) >= 12:
                frame_maps["5m"][timestamp] = analyze_auction(bars5, "5m")
            if len(bars15) >= 4:
                frame_maps["15m"][timestamp] = analyze_auction(bars15, "15m")
        index_frames[name] = frame_maps

    option_frames = {}
    for (index_name, token), bars in option_bars.items():
        normalized = normalize_bars(bars)
        frames = {}
        for end in range(60, len(normalized) + 1):
            timestamp = normalized[end - 1]["timestamp"]
            frames[timestamp] = analyze_auction(normalized[:end], "1m")
        option_frames[(index_name, token)] = frames
    report_rows = []
    skipped = 0

    for (index_name, token), bars in option_bars.items():
        underlying = index_bars.get(index_name, [])
        underlying_times = index_times.get(index_name, [])
        previous_qualified = False

        for index, bar in enumerate(bars):
            timestamp = datetime.fromisoformat(bar["timestamp"])
            if timestamp.date() != SESSION_DATE:
                continue

            aligned_index_count = 0
            for index_timestamp in underlying_times:
                if index_timestamp <= timestamp:
                    aligned_index_count += 1
                else:
                    break
            if aligned_index_count < 60:
                previous_qualified = False
                continue

            auction_1m = index_frames[index_name]["1m"].get(timestamp)
            auction_5m = index_frames[index_name]["5m"].get(timestamp)
            auction_15m = index_frames[index_name]["15m"].get(timestamp)
            option_auction = option_frames[(index_name, token)].get(timestamp)
            if (
                auction_1m is None
                or auction_5m is None
                or auction_15m is None
                or option_auction is None
            ):
                previous_qualified = False
                continue

            if not is_within_spot_range(
                float(metadata[(index_name, token)]["strike"]),
                float(underlying[aligned_index_count - 1]["close"]),
            ):
                previous_qualified = False
                continue

            result = score_auction_frames(
                auction_1m,
                auction_5m,
                auction_15m,
                option_auction,
                metadata[(index_name, token)]["option_type"],
            )

            qualifies = result.qualifies
            if qualifies and not previous_qualified:
                if (
                    result.entry_trigger is not None
                    and result.stop_loss is not None
                    and result.target_1 is not None
                    and result.target_2 is not None
                ):
                    outcome = resolve_outcome(
                        timestamp,
                        result.entry_trigger,
                        result.stop_loss,
                        result.target_1,
                        result.target_2,
                        bars,
                    )
                    report_rows.append({
                        "trigger_timestamp": timestamp.strftime(
                            "%Y-%m-%d %H:%M:%S"
                        ),
                        "index": index_name,
                        "instrument_token": token,
                        "symbol": metadata[(index_name, token)]["symbol"],
                        "option_type": result.option_type,
                        "score": result.score,
                        "setup": result.setup,
                        "entry": f"{result.entry_trigger:.2f}",
                        "stop": f"{result.stop_loss:.2f}",
                        "target_1": f"{result.target_1:.2f}",
                        "target_2": f"{result.target_2:.2f}",
                        "exit_reason": outcome["exit_reason"],
                        "target_1_hit": outcome["target_1_hit"],
                        "target_2_hit": outcome["target_2_hit"],
                        "points_captured": (
                            f"{outcome['points_captured']:.2f}"
                        ),
                    })
                else:
                    skipped += 1
            previous_qualified = qualifies

    report_rows.sort(
        key=lambda row: (
            row["trigger_timestamp"],
            row["index"],
            row["symbol"],
        )
    )
    output_file = CANDLE_DIR / "auction_backtest_20261120.csv"
    fields = [
        "trigger_timestamp",
        "index",
        "instrument_token",
        "symbol",
        "option_type",
        "score",
        "setup",
        "entry",
        "stop",
        "target_1",
        "target_2",
        "exit_reason",
        "target_1_hit",
        "target_2_hit",
        "points_captured",
    ]
    with open(output_file, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(report_rows)

    total = len(report_rows)
    t1 = sum(
        bool(row["target_1_hit"])
        for row in report_rows
    )
    t2 = sum(
        bool(row["target_2_hit"])
        for row in report_rows
    )
    points = sum(
        float(row["points_captured"])
        for row in report_rows
    )
    stops = sum(
        row["exit_reason"] == "STOP"
        for row in report_rows
    )

    print("Auction-style Nov 20 backtest")
    print("Trigger episodes:", total)
    print("T1 reached:", t1)
    print("T1 rate:", f"{100 * t1 / total:.1f}%" if total else "0.0%")
    print("T2 reached:", t2)
    print("T2 rate:", f"{100 * t2 / total:.1f}%" if total else "0.0%")
    print("Stop exits:", stops)
    print("Points captured:", f"{points:.2f}")
    print("Average points:", f"{points / total:.2f}" if total else "0.00")
    print("Skipped invalid levels:", skipped)
    print("CSV:", output_file)


if __name__ == "__main__":
    main()
