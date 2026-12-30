import csv
from collections import defaultdict
from datetime import date, datetime, time as dt_time, timedelta
from pathlib import Path

from option_selection import is_within_spot_range
from signal_engine import (
    analyze_frames,
    resample_bars,
    score_frames,
)


BASE_DIR = Path(__file__).resolve().parent
CANDLE_DIR = BASE_DIR / "data" / "candles"
ENTRY_START = dt_time(9, 30)
ENTRY_END = dt_time(15, 30)
HOLDING_PERIOD = timedelta(minutes=5)


def latest_resampled_frame(frames, timestamp, interval_minutes):
    bucket = timestamp.replace(
        minute=timestamp.minute - timestamp.minute % interval_minutes,
        second=0,
        microsecond=0,
    )
    if bucket in frames:
        return frames[bucket]
    prior = [
        (key, frame)
        for key, frame in frames.items()
        if key <= bucket
    ]
    return max(prior, key=lambda item: item[0])[1] if prior else None


def resolve_outcome(trigger_timestamp, entry, stop, target_1, target_2, bars):
    deadline = trigger_timestamp + HOLDING_PERIOD
    target_1_hit = False
    target_2_hit = False

    for bar in bars:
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
                "points": stop - entry,
                "target_1_hit": target_1_hit,
                "target_2_hit": target_2_hit,
            }
        if high >= target_2:
            return {
                "exit_reason": "T2",
                "points": target_2 - entry,
                "target_1_hit": True,
                "target_2_hit": True,
            }
        if high >= target_1:
            target_1_hit = True

    exit_points = entry
    for bar in reversed(bars):
        timestamp = datetime.fromisoformat(bar["timestamp"])
        if trigger_timestamp < timestamp <= deadline:
            exit_points = float(bar["close"])
            break
    return {
        "exit_reason": "NO_EXIT_5M",
        "points": exit_points - entry,
        "target_1_hit": target_1_hit,
        "target_2_hit": target_2_hit,
    }


def main():
    import sys
    if len(sys.argv) != 2:
        raise SystemExit(
            "Usage: python backtest_fourof4_session.py YYYY-MM-DD"
        )
    session_date = date.fromisoformat(sys.argv[1])
    file_path = CANDLE_DIR / f"market_day_1minute_{session_date:%Y%m%d}.csv"
    if not file_path.exists():
        raise FileNotFoundError(f"Session file missing: {file_path}")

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
        normalized = bars
        frames_1m = analyze_frames(normalized, "1m")
        for frame, row in zip(frames_1m, normalized):
            frame_maps["1m"][datetime.fromisoformat(row["timestamp"])] = frame

        bars5 = resample_bars(normalized, 5)
        frames5 = analyze_frames(bars5, "5m")
        for frame, row in zip(frames5, bars5):
            timestamp = row["timestamp"]
            if isinstance(timestamp, datetime):
                frame_maps["5m"][timestamp] = frame

        bars15 = resample_bars(normalized, 15)
        frames15 = analyze_frames(bars15, "15m")
        for frame, row in zip(frames15, bars15):
            timestamp = row["timestamp"]
            if isinstance(timestamp, datetime):
                frame_maps["15m"][timestamp] = frame
        index_frames[name] = frame_maps

    option_frames = {}
    for (index_name, token), bars in option_bars.items():
        frames = {}
        frames1m = analyze_frames(bars, "1m")
        for frame, row in zip(frames1m, bars):
            timestamp = datetime.fromisoformat(row["timestamp"])
            frames[timestamp] = frame
        option_frames[(index_name, token)] = frames

    report_rows = []
    triggers = 0
    old_compatible_trigger_distribution = defaultdict(int)
    indicator_distribution = defaultdict(int)

    for (index_name, token), bars in option_bars.items():
        underlying = index_bars[index_name]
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

            index_end = 0
            for index_timestamp in underlying_times:
                if index_timestamp <= timestamp:
                    index_end += 1
                else:
                    break
            if index_end < 60:
                previous_qualified = False
                continue

            aligned_option = bars[:position + 1]
            if len(aligned_option) < 60:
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
            option_1m = option_frames[(index_name, token)].get(timestamp)
            if (
                index_1m is None
                or index_5m is None
                or index_15m is None
                or option_1m is None
            ):
                previous_qualified = False
                continue

            if not is_within_spot_range(
                float(metadata[(index_name, token)]["strike"]),
                index_1m.close,
            ):
                previous_qualified = False
                continue

            result = score_frames(
                index_1m,
                index_5m,
                index_15m,
                option_1m,
                metadata[(index_name, token)]["option_type"],
            )
            indicator_confirmations = sum((
                "option MACD momentum" in result.confirmations,
                "option RSI momentum" in result.confirmations,
                "Bollinger expansion" in result.confirmations,
                "option volume expansion" in result.confirmations,
            ))
            old_compatible = (
                result.score >= 8
                and "15m index trend" in result.confirmations
                and "5m index trend" in result.confirmations
                and "1m index trend" in result.confirmations
                and "1m index price action" in result.confirmations
                and "1m option price action" in result.confirmations
                and result.entry_trigger is not None
                and result.stop_loss is not None
                and result.entry_trigger > result.stop_loss
            )
            if old_compatible:
                old_compatible_trigger_distribution[
                    indicator_confirmations
                ] += 1

            qualified = old_compatible

            if qualified and not previous_qualified:
                triggers += 1
                indicator_distribution[indicator_confirmations] += 1

                if indicator_confirmations == 3:
                    outcome = resolve_outcome(
                        timestamp,
                        result.entry_trigger,
                        result.stop_loss,
                        result.target_1,
                        result.target_2,
                        bars,
                    )
                    option_metadata = metadata[(index_name, token)]
                    report_rows.append({
                        "session_date": session_date.isoformat(),
                        "trigger_timestamp": timestamp.strftime(
                            "%Y-%m-%d %H:%M:%S"
                        ),
                        "index": index_name,
                        "instrument_token": token,
                        "symbol": option_metadata["symbol"],
                        "expiry": option_metadata["expiry"],
                        "option_type": result.option_type,
                        "score": result.score,
                        "indicator_confirmations": indicator_confirmations,
                        "entry": f"{result.entry_trigger:.2f}",
                        "stop": f"{result.stop_loss:.2f}",
                        "target_1": f"{result.target_1:.2f}",
                        "target_2": f"{result.target_2:.2f}",
                        "exit_reason": outcome["exit_reason"],
                        "points_captured": f"{outcome['points']:.2f}",
                        "target_1_hit": outcome["target_1_hit"],
                        "target_2_hit": outcome["target_2_hit"],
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
        f"four_of_four_trade_points_{session_date:%Y%m%d}.csv"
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
        "indicator_confirmations",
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

    total_4of4 = len(report_rows)
    t1 = sum(row["target_1_hit"] for row in report_rows)
    t2 = sum(row["target_2_hit"] for row in report_rows)
    points = sum(
        float(row["points_captured"]) for row in report_rows
    )

    print("Session:", session_date)
    print("Qualified trigger episodes:", triggers)
    print("4/4 episodes:", total_4of4)
    print("T1 hit:", t1)
    print("T1 rate:", f"{100 * t1 / total_4of4:.1f}%" if total_4of4 else "0.0%")
    print("T2 hit:", t2)
    print("T2 rate:", f"{100 * t2 / total_4of4:.1f}%" if total_4of4 else "0.0%")
    print("Points captured:", f"{points:.2f}")
    print("Average points:", f"{points / total_4of4:.2f}" if total_4of4 else "0.00")
    print("Indicator distribution:", dict(sorted(indicator_distribution.items())))
    print("CSV:", output_file)


if __name__ == "__main__":
    main()
