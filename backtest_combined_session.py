import csv
from collections import defaultdict
from datetime import date, datetime, time as dt_time, timedelta
from pathlib import Path

from combined_profile import score_combined_frames
from option_selection import is_within_spot_range
from signal_engine import analyze_frames, resample_bars


BASE_DIR = Path(__file__).resolve().parent
CANDLE_DIR = BASE_DIR / "data" / "candles"
ENTRY_START = dt_time(9, 30)
ENTRY_END = dt_time(15, 30)
HOLDING_PERIOD = timedelta(minutes=5)


def latest_resampled_frame(frames, timestamp, interval):
    bucket = timestamp.replace(
        minute=timestamp.minute - timestamp.minute % interval,
        second=0,
        microsecond=0,
    )
    prior = [(key, frame) for key, frame in frames.items() if key <= bucket]
    return max(prior, key=lambda item: item[0])[1] if prior else None


def resolve_outcome(timestamp, entry, stop, target_1, target_2, bars):
    deadline = timestamp + HOLDING_PERIOD
    target_1_hit = False
    target_2_hit = False

    for bar in bars:
        current = datetime.fromisoformat(bar["timestamp"])
        if current <= timestamp:
            continue
        if current > deadline:
            break

        high = float(bar["high"])
        low = float(bar["low"])
        if low <= stop:
            return "STOP", stop - entry, target_1_hit, target_2_hit
        if high >= target_2:
            return "T2", target_2 - entry, True, True
        if high >= target_1:
            target_1_hit = True

    close = entry
    for bar in reversed(bars):
        current = datetime.fromisoformat(bar["timestamp"])
        if timestamp < current <= deadline:
            close = float(bar["close"])
            break
    return "NO_EXIT_5M", close - entry, target_1_hit, target_2_hit


def main():
    import sys
    if len(sys.argv) != 2:
        raise SystemExit(
            "Usage: python backtest_combined_session.py YYYY-MM-DD"
        )

    session_date = date.fromisoformat(sys.argv[1])
    file_path = CANDLE_DIR / f"market_day_1minute_{session_date:%Y%m%d}.csv"
    if not file_path.exists():
        raise FileNotFoundError(file_path)

    with open(file_path, "r", newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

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
        frame_maps = {"1m": {}, "5m": {}, "15m": {}}
        frames1m = analyze_frames(bars, "1m")
        for frame, row in zip(frames1m, bars):
            frame_maps["1m"][datetime.fromisoformat(row["timestamp"])] = frame

        bars5 = resample_bars(bars, 5)
        frames5 = analyze_frames(bars5, "5m")
        for frame, row in zip(frames5, bars5):
            frame_maps["5m"][row["timestamp"]] = frame

        bars15 = resample_bars(bars, 15)
        frames15 = analyze_frames(bars15, "15m")
        for frame, row in zip(frames15, bars15):
            frame_maps["15m"][row["timestamp"]] = frame
        index_frames[name] = frame_maps

    option_frames = {}
    for key, bars in option_bars.items():
        frames = {}
        for frame, row in zip(analyze_frames(bars, "1m"), bars):
            frames[datetime.fromisoformat(row["timestamp"])] = frame
        option_frames[key] = frames

    report_rows = []
    previous_by_contract = {}

    for key, bars in option_bars.items():
        index_name, token = key
        underlying_times = index_times[index_name]
        previous_qualified = False

        for position, bar in enumerate(bars):
            timestamp = datetime.fromisoformat(bar["timestamp"])
            if timestamp.date() != session_date:
                continue
            if timestamp.time() < ENTRY_START:
                continue
            if timestamp.time() > ENTRY_END:
                break
            if position + 1 < 60:
                previous_qualified = False
                continue

            index_end = sum(
                1 for index_timestamp in underlying_times
                if index_timestamp <= timestamp
            )
            if index_end < 60:
                previous_qualified = False
                continue

            index_1m = index_frames[index_name]["1m"].get(timestamp)
            index_5m = latest_resampled_frame(
                index_frames[index_name]["5m"],
                timestamp,
                5,
            )
            index_15m = latest_resampled_frame(
                index_frames[index_name]["15m"],
                timestamp,
                15,
            )
            option_1m = option_frames[key].get(timestamp)
            if not all((index_1m, index_5m, index_15m, option_1m)):
                previous_qualified = False
                continue

            if not is_within_spot_range(
                float(metadata[key]["strike"]),
                index_1m.close,
            ):
                previous_qualified = False
                continue

            result = score_combined_frames(
                index_1m,
                index_5m,
                index_15m,
                option_1m,
                metadata[key]["option_type"],
            )
            qualified = result.qualifies

            if qualified and not previous_qualified:
                if (
                    result.entry_trigger is not None
                    and result.stop_loss is not None
                    and result.target_1 is not None
                    and result.target_2 is not None
                ):
                    exit_reason, points, t1, t2 = resolve_outcome(
                        timestamp,
                        result.entry_trigger,
                        result.stop_loss,
                        result.target_1,
                        result.target_2,
                        bars,
                    )
                    report_rows.append({
                        "session_date": session_date.isoformat(),
                        "trigger_timestamp": timestamp.strftime(
                            "%Y-%m-%d %H:%M:%S"
                        ),
                        "index": index_name,
                        "instrument_token": token,
                        "symbol": metadata[key]["symbol"],
                        "expiry": metadata[key]["expiry"],
                        "option_type": result.option_type,
                        "score": result.score,
                        "setup": result.setup,
                        "entry": f"{result.entry_trigger:.2f}",
                        "stop": f"{result.stop_loss:.2f}",
                        "target_1": f"{result.target_1:.2f}",
                        "target_2": f"{result.target_2:.2f}",
                        "exit_reason": exit_reason,
                        "points_captured": f"{points:.2f}",
                        "target_1_hit": t1,
                        "target_2_hit": t2,
                    })

            previous_qualified = qualified

    report_rows.sort(
        key=lambda row: (
            row["trigger_timestamp"],
            row["index"],
            row["symbol"],
        )
    )
    output_file = CANDLE_DIR / (
        f"combined_trade_points_{session_date:%Y%m%d}.csv"
    )
    fields = [
        "session_date",
        "trigger_timestamp",
        "index",
        "instrument_token",
        "symbol",
        "expiry",
        "option_type",
        "score",
        "setup",
        "entry",
        "stop",
        "target_1",
        "target_2",
        "exit_reason",
        "points_captured",
        "target_1_hit",
        "target_2_hit",
    ]
    with open(output_file, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(report_rows)

    total = len(report_rows)
    t1 = sum(bool(row["target_1_hit"]) for row in report_rows)
    t2 = sum(bool(row["target_2_hit"]) for row in report_rows)
    points = sum(
        float(row["points_captured"])
        for row in report_rows
    )

    print("Combined session:", session_date)
    print("Trigger episodes:", total)
    print("T1 hit:", t1)
    print("T1 rate:", f"{100 * t1 / total:.1f}%" if total else "0.0%")
    print("T2 hit:", t2)
    print("T2 rate:", f"{100 * t2 / total:.1f}%" if total else "0.0%")
    print("Points captured:", f"{points:.2f}")
    print("Average:", f"{points / total:.2f}" if total else "0.00")
    print("CSV:", output_file)


if __name__ == "__main__":
    main()
