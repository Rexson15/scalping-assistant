from bisect import bisect_left, bisect_right
from collections import defaultdict
from dataclasses import replace
from datetime import date, datetime, time as dt_time, timedelta

from albrooks_strategy import (
    is_albrooks_setup_qualified,
    qualifies_big_move_candidate,
    select_one_candidate_per_directional_minute,
)
from analyze_history import ScoredCandidate
from option_selection import is_within_spot_range
from signal_engine import analyze_frames, resample_bars, score_frames


ENTRY_START = dt_time(9, 30)
ENTRY_END = dt_time(15, 30)
MAX_OPTION_STALENESS = timedelta(minutes=5)
MAX_SIGNAL_AGE = timedelta(minutes=5)


def _timestamp(value: object) -> datetime:
    if isinstance(value, datetime):
        return value
    return datetime.fromisoformat(str(value))


def _latest_frame(
    frames: dict[datetime, object],
    frame_times: list[datetime],
    timestamp: datetime,
    interval_minutes: int,
):
    bucket = timestamp.replace(
        minute=timestamp.minute - timestamp.minute % interval_minutes,
        second=0,
        microsecond=0,
    )
    index = bisect_right(frame_times, bucket) - 1
    return frames[frame_times[index]] if index >= 0 else None


def analyze_albrooks_rows(
    rows: list[dict[str, str]],
) -> tuple[list[ScoredCandidate], int]:
    if not rows:
        raise ValueError("No candle rows provided")

    index_bars: dict[str, list[dict[str, str]]] = defaultdict(list)
    option_bars: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    metadata = {}
    for row in rows:
        index_name = row.get("index")
        option_type = row.get("option_type")
        token = row.get("instrument_token")
        if not index_name or not option_type or not token:
            raise ValueError("Missing instrument metadata in candle rows")
        if option_type == "INDEX":
            index_bars[index_name].append(row)
        elif option_type in {"CE", "PE"}:
            key = (index_name, token)
            option_bars[key].append(row)
            metadata[key] = row

    for bars in index_bars.values():
        bars.sort(key=lambda row: row["timestamp"])
    for bars in option_bars.values():
        bars.sort(key=lambda row: row["timestamp"])

    index_session_dates: dict[str, date] = {}
    for index_name, bars in index_bars.items():
        session_date = _timestamp(bars[-1]["timestamp"]).date()
        index_session_dates[index_name] = session_date
        index_bars[index_name] = [
            bar for bar in bars
            if _timestamp(bar["timestamp"]).date() == session_date
        ]

    index_frames = {}
    index_times = {}
    for index_name, bars in index_bars.items():
        frame_maps = {"1m": {}, "5m": {}, "15m": {}}
        times = [_timestamp(bar["timestamp"]) for bar in bars]
        frame_start = times[-1] - timedelta(minutes=12)
        selected_1m_indices = [
            position for position, timestamp in enumerate(times)
            if timestamp >= frame_start
        ]
        frames_1m = analyze_frames(
            bars,
            "1m",
            selected_indices=selected_1m_indices,
        )
        for position, frame in zip(selected_1m_indices, frames_1m):
            bar = bars[position]
            frame_maps["1m"][_timestamp(bar["timestamp"])] = frame

        for interval in (5, 15):
            resampled = resample_bars(bars, interval)
            frames = analyze_frames(resampled, f"{interval}m")
            for frame, bar in zip(frames, resampled):
                frame_maps[f"{interval}m"][_timestamp(bar["timestamp"])] = frame

        index_frames[index_name] = {
            interval: (frames, sorted(frames))
            for interval, frames in frame_maps.items()
        }
        index_times[index_name] = [
            _timestamp(bar["timestamp"]) for bar in bars
        ]

    candidate_rows: list[dict[str, str]] = []
    candidates_by_key: dict[tuple[str, str, str], ScoredCandidate] = {}
    stale_count = 0

    for key, bars in option_bars.items():
        index_name, _ = key
        underlying = index_bars.get(index_name, [])
        if not underlying:
            raise ValueError(f"No index candles found for {index_name}")

        session_date = index_session_dates[index_name]
        session_options = [
            bar for bar in bars
            if _timestamp(bar["timestamp"]).date() == session_date
        ]
        if not session_options:
            stale_count += 1
            continue

        last_option_time = _timestamp(session_options[-1]["timestamp"])
        last_index_time = index_times[index_name][-1]
        common_time = min(last_option_time, last_index_time)
        aligned_options = [
            bar for bar in session_options
            if _timestamp(bar["timestamp"]) <= common_time
        ]
        aligned_index = [
            bar for bar in underlying
            if _timestamp(bar["timestamp"]) <= common_time
        ]
        if not aligned_index or not aligned_options:
            stale_count += 1
            continue

        latest_index_time = _timestamp(aligned_index[-1]["timestamp"])
        latest_option_time = _timestamp(aligned_options[-1]["timestamp"])
        if (
            latest_index_time.date() != latest_option_time.date()
            or abs(latest_index_time - latest_option_time)
            > MAX_OPTION_STALENESS
        ):
            stale_count += 1
            continue

        session_options = aligned_options
        session_index_times = [
            timestamp for timestamp in index_times[index_name]
            if timestamp <= latest_option_time
        ]
        if not session_options or not session_index_times:
            stale_count += 1
            continue

        option_type = metadata[key]["option_type"]
        strike = float(metadata[key]["strike"])
        option_times = [
            _timestamp(bar["timestamp"]) for bar in session_options
        ]
        scan_start = bisect_left(
            option_times,
            latest_option_time - MAX_SIGNAL_AGE,
        )
        first_frame_position = max(0, scan_start - 1)
        selected_option_indices = range(
            first_frame_position,
            len(session_options),
        )
        option_frames = analyze_frames(
            session_options,
            "1m",
            selected_indices=selected_option_indices,
        )
        option_frames_by_time = {
            option_times[position]: frame
            for position, frame in zip(selected_option_indices, option_frames)
        }

        def evaluate(position):
            timestamp = option_times[position]
            if timestamp.time() < ENTRY_START or timestamp.time() > ENTRY_END:
                return None
            if position + 1 < 60:
                return None

            index_end = bisect_right(session_index_times, timestamp)
            if index_end < 60:
                return None

            index_1m = index_frames[index_name]["1m"][0].get(timestamp)
            index_5m = _latest_frame(
                *index_frames[index_name]["5m"],
                timestamp,
                5,
            )
            index_15m = _latest_frame(
                *index_frames[index_name]["15m"],
                timestamp,
                15,
            )
            option_1m = option_frames_by_time.get(timestamp)
            if not all((index_1m, index_5m, index_15m, option_1m)):
                return None

            spot = index_1m.close
            if spot is None or not is_within_spot_range(strike, spot):
                return index_1m, option_1m, None, False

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
            return index_1m, option_1m, result, qualified

        previous_evaluation = (
            evaluate(scan_start - 1) if scan_start > 0 else None
        )
        previous_triggered = (
            previous_evaluation[3]
            if previous_evaluation is not None
            else False
        )

        for position in range(scan_start, len(session_options)):
            timestamp = option_times[position]
            evaluation = evaluate(position)
            if evaluation is None:
                continue
            index_1m, option_1m, result, qualified = evaluation
            if result is None:
                previous_triggered = False
                continue
            spot = index_1m.close
            if spot is None:
                continue

            if qualified and not previous_triggered:
                if (
                    result.entry_trigger is not None
                    and result.stop_loss is not None
                    and result.target_1 is not None
                    and result.target_2 is not None
                    and option_1m.volume_ratio is not None
                    and qualifies_big_move_candidate(
                        index_1m,
                        option_1m,
                        option_type,
                        strike,
                    )
                ):
                    trigger_timestamp = timestamp.strftime(
                        "%Y-%m-%d %H:%M:%S"
                    )
                    candidate = ScoredCandidate(
                        index=index_name,
                        symbol=metadata[key]["symbol"],
                        expiry=metadata[key]["expiry"],
                        strike=metadata[key]["strike"],
                        index_close=float(spot),
                        result=replace(
                            result,
                            qualifies=True,
                            status="TRIGGERED",
                        ),
                        last_bar_time=timestamp,
                        relative_volume=float(option_1m.volume_ratio),
                    )
                    candidate_rows.append({
                        "trigger_timestamp": trigger_timestamp,
                        "index": index_name,
                        "symbol": candidate.symbol,
                        "option_type": option_type,
                        "relative_volume": f"{candidate.relative_volume:.4f}",
                    })
                    candidates_by_key[
                        (trigger_timestamp, index_name, candidate.symbol)
                    ] = candidate

            previous_triggered = qualified

    selected_rows = select_one_candidate_per_directional_minute(
        candidate_rows
    )
    selected = [
        candidates_by_key[
            (row["trigger_timestamp"], row["index"], row["symbol"])
        ]
        for row in selected_rows
    ]
    return selected, stale_count
