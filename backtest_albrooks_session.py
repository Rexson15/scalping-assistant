import csv
from collections import defaultdict
from datetime import date, datetime, time as dt_time
from pathlib import Path

from albrooks_strategy import (
    BIG_MOVE_MIN_VOLUME_RATIO,
    is_albrooks_setup_qualified,
    qualifies_big_move_candidate,
    select_one_candidate_per_directional_minute,
)
from option_selection import is_within_spot_range
from signal_engine import analyze_frames, resample_bars, score_frames


BASE_DIR = Path(__file__).resolve().parent
CANDLE_DIR = BASE_DIR / "data" / "candles"
ENTRY_START = dt_time(9, 30)
ENTRY_END = dt_time(15, 30)


def resolve_outcome(timestamp, entry, stop, target_1, target_2, bars):
    target_1_hit = False
    target_2_hit = False
    last_close = None
    last_timestamp = None

    for bar in bars:
        current = datetime.fromisoformat(bar["timestamp"])
        if current <= timestamp:
            continue
        if current.date() != timestamp.date():
            break

        last_close = float(bar["close"])
        last_timestamp = current
        high = float(bar["high"])
        low = float(bar["low"])
        if low <= stop:
            return (
                "STOP",
                stop - entry,
                target_1_hit,
                target_2_hit,
                current,
            )
        if high >= target_2:
            return "T2", target_2 - entry, True, True, current
        if high >= target_1:
            target_1_hit = True

    if last_close is None or last_timestamp is None:
        raise ValueError(f"No same-session bars after entry at {timestamp}")

    return (
        "SESSION_CLOSE",
        last_close - entry,
        target_1_hit,
        target_2_hit,
        last_timestamp,
    )


def resolve_outcome_t1_protect(
    timestamp,
    entry,
    stop,
    target_1,
    target_2,
    bars,
):
    target_1_hit = False
    target_2_hit = False
    protect_active = False
    last_close = None
    last_timestamp = None

    for bar in bars:
        current = datetime.fromisoformat(bar["timestamp"])
        if current <= timestamp:
            continue
        if current.date() != timestamp.date():
            break

        last_close = float(bar["close"])
        last_timestamp = current
        high = float(bar["high"])
        low = float(bar["low"])

        if protect_active:
            if low <= target_1:
                return (
                    "T1_PROTECT",
                    target_1 - entry,
                    True,
                    False,
                    current,
                )
            if high >= target_2:
                return "T2", target_2 - entry, True, True, current
            continue

        if low <= stop:
            return "STOP", stop - entry, target_1_hit, False, current
        if high >= target_2:
            return "T2", target_2 - entry, True, True, current
        if high >= target_1:
            target_1_hit = True
            protect_active = True

    if last_close is None or last_timestamp is None:
        raise ValueError(f"No same-session bars after entry at {timestamp}")

    return (
        "SESSION_CLOSE",
        last_close - entry,
        target_1_hit,
        target_2_hit,
        last_timestamp,
    )


def latest_resampled_frame(frames, timestamp, interval):
    bucket = timestamp.replace(
        minute=timestamp.minute - timestamp.minute % interval,
        second=0,
        microsecond=0,
    )
    prior = [
        (key, frame)
        for key, frame in frames.items()
        if key <= bucket
    ]
    return max(prior, key=lambda item: item[0])[1] if prior else None


def main():
    import sys
    t1_protect = "--t1-protect" in sys.argv[1:]
    arguments = [
        argument
        for argument in sys.argv[1:]
        if argument != "--t1-protect"
    ]
    if len(arguments) != 1:
        raise SystemExit(
            "Usage: python backtest_albrooks_session.py "
            "YYYY-MM-DD [--t1-protect]"
        )

    session_date = date.fromisoformat(arguments[0])
    outcome_resolver = (
        resolve_outcome_t1_protect if t1_protect else resolve_outcome
    )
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

    index_frames = {}
    for name, bars in index_bars.items():
        frame_maps = {"1m": {}, "5m": {}, "15m": {}}
        frames_1m = analyze_frames(bars, "1m")
        for frame, row in zip(frames_1m, bars):
            frame_maps["1m"][datetime.fromisoformat(row["timestamp"])] = frame

        bars5 = resample_bars(bars, 5)
        frames5 = analyze_frames(bars5, "5m")
        for frame, row in zip(frames5, bars5):
            timestamp = row["timestamp"]
            frame_maps["5m"][timestamp] = frame

        bars15 = resample_bars(bars, 15)
        frames15 = analyze_frames(bars15, "15m")
        for frame, row in zip(frames15, bars15):
            timestamp = row["timestamp"]
            frame_maps["15m"][timestamp] = frame
        index_frames[name] = frame_maps

    option_frames = {}
    for key, bars in option_bars.items():
        frames = {}
        for frame, row in zip(analyze_frames(bars, "1m"), bars):
            frames[datetime.fromisoformat(row["timestamp"])] = frame
        option_frames[key] = frames

    index_times = {
        name: [datetime.fromisoformat(row["timestamp"]) for row in bars]
        for name, bars in index_bars.items()
    }
    report_rows = []
    big_move_candidates = []
    previous_by_contract = {}

    for key, bars in option_bars.items():
        index_name, _ = key
        underlying_times = index_times[index_name]
        previous_triggered = False

        for position, bar in enumerate(bars):
            timestamp = datetime.fromisoformat(bar["timestamp"])
            if timestamp.date() != session_date:
                continue
            if timestamp.time() < ENTRY_START:
                continue
            if timestamp.time() > ENTRY_END:
                break

            if position + 1 < 60:
                continue

            index_end = sum(
                1 for index_timestamp in underlying_times
                if index_timestamp <= timestamp
            )
            if index_end < 60:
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
                continue

            strike = float(metadata[key].get("strike") or 0)
            if not is_within_spot_range(strike, index_1m.close):
                previous_triggered = False
                continue

            option_type = metadata[key]["option_type"]
            result = score_frames(
                index_1m,
                index_5m,
                index_15m,
                option_1m,
                option_type,
            )

            qualified = is_albrooks_setup_qualified(
                result,
                index_1m,
                option_type,
            )

            if qualified and not previous_triggered:
                if (
                    result.entry_trigger is not None
                    and result.stop_loss is not None
                    and result.target_1 is not None
                    and result.target_2 is not None
                ):
                    (
                        exit_reason,
                        points,
                        t1,
                        t2,
                        exit_timestamp,
                    ) = outcome_resolver(
                        timestamp,
                        result.entry_trigger,
                        result.stop_loss,
                        result.target_1,
                        result.target_2,
                        bars,
                    )
                    trade_row = {
                        "trigger_timestamp": timestamp.strftime(
                            "%Y-%m-%d %H:%M:%S"
                        ),
                        "index": index_name,
                        "symbol": metadata[key]["symbol"],
                        "expiry": metadata[key]["expiry"],
                        "option_type": option_type,
                        "setup": index_1m.setup,
                        "setup_grade": index_1m.setup_grade,
                        "market_state": index_1m.market_state,
                        "always_in": index_1m.always_in_direction,
                        "entry": f"{result.entry_trigger:.2f}",
                        "stop": f"{result.stop_loss:.2f}",
                        "target_1": f"{result.target_1:.2f}",
                        "target_2": f"{result.target_2:.2f}",
                        "exit_reason": exit_reason,
                        "exit_timestamp": exit_timestamp.strftime(
                            "%Y-%m-%d %H:%M:%S"
                        ),
                        "points_captured": f"{points:.2f}",
                        "target_1_hit": t1,
                        "target_2_hit": t2,
                    }
                    report_rows.append(trade_row)

                    if qualifies_big_move_candidate(
                        index_1m,
                        option_1m,
                        option_type,
                        strike,
                    ):
                        itm_distance = (
                            index_1m.close - strike
                            if option_type == "CE"
                            else strike - index_1m.close
                        )
                        big_move_candidates.append({
                            **trade_row,
                            "itm_distance": f"{itm_distance:.2f}",
                            "relative_volume": (
                                f"{option_1m.volume_ratio:.4f}"
                            ),
                        })

            previous_triggered = qualified

    report_rows.sort(
        key=lambda row: (
            row["trigger_timestamp"],
            row["index"],
            row["symbol"],
        )
    )
    output_suffix = "_t1_protect" if t1_protect else ""
    output_file = CANDLE_DIR / (
        f"albrooks_trade_points{output_suffix}_{session_date:%Y%m%d}.csv"
    )
    fields = [
        "trigger_timestamp",
        "index",
        "symbol",
        "expiry",
        "option_type",
        "setup",
        "setup_grade",
        "market_state",
        "always_in",
        "entry",
        "stop",
        "target_1",
        "target_2",
        "exit_reason",
        "exit_timestamp",
        "points_captured",
        "target_1_hit",
        "target_2_hit",
    ]
    with open(output_file, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(report_rows)

    big_move_rows = select_one_candidate_per_directional_minute(
        big_move_candidates
    )
    big_move_output_file = CANDLE_DIR / (
        "albrooks_momentum_trade_points"
        f"{output_suffix}_{session_date:%Y%m%d}.csv"
    )
    big_move_fields = fields + ["itm_distance", "relative_volume"]
    with open(
        big_move_output_file,
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(file, fieldnames=big_move_fields)
        writer.writeheader()
        writer.writerows(big_move_rows)

    total = len(report_rows)
    t1 = sum(bool(row["target_1_hit"]) for row in report_rows)
    t2 = sum(bool(row["target_2_hit"]) for row in report_rows)
    points = sum(float(row["points_captured"]) for row in report_rows)
    big_move_total = len(big_move_rows)
    big_move_hits = sum(
        float(row["points_captured"]) >= 10
        for row in big_move_rows
    )
    big_move_points = sum(
        float(row["points_captured"])
        for row in big_move_rows
    )

    print(
        "Al Brooks-style session:",
        session_date,
        "(T1 protection)" if t1_protect else "(baseline exits)",
    )
    print("Trigger episodes:", total)
    print("T1 hit:", t1)
    print("T1 rate:", f"{100 * t1 / total:.1f}%" if total else "0.0%")
    print("T2 hit:", t2)
    print("T2 rate:", f"{100 * t2 / total:.1f}%" if total else "0.0%")
    print("Points captured:", f"{points:.2f}")
    print("Average:", f"{points / total:.2f}" if total else "0.00")
    print("CSV:", output_file)
    print("Momentum-filtered directional triggers:", big_move_total)
    print(
        "10-point captures:",
        f"{big_move_hits}/{big_move_total} "
        f"({100 * big_move_hits / big_move_total:.1f}%)"
        if big_move_total
        else "0/0 (0.0%)",
    )
    print(
        "Momentum-filtered average:",
        f"{big_move_points / big_move_total:.2f}"
        if big_move_total
        else "0.00",
    )
    print("Filtered CSV:", big_move_output_file)


if __name__ == "__main__":
    main()
