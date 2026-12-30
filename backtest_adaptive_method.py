import argparse
import csv
from collections import Counter, defaultdict
from dataclasses import replace
from datetime import date, datetime, time as dt_time, timedelta
from math import isfinite
from pathlib import Path
from statistics import mean

from adaptive_paper import (
    _completed_five_minute_bars,
    _paper_entry_time_allowed,
)
from adaptive_method import (
    AdaptiveCandidate,
    build_adaptive_candidate,
    has_recent_liquidity_sweep_and_break,
    resolve_adaptive_exit,
)
from option_selection import MAX_SPOT_DISTANCE
from signal_engine import analyze_frames


BASE_DIR = Path(__file__).resolve().parent
CANDLE_DIR = BASE_DIR / "data" / "candles"
ENTRY_START = dt_time(9, 30)
ENTRY_END = dt_time(15, 30)


def _read_market_data(file_path: Path):
    with open(file_path, "r", newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    index_bars = defaultdict(list)
    option_bars = defaultdict(list)
    metadata = {}
    for row in rows:
        if row["option_type"] == "INDEX":
            index_bars[row["index"]].append(row)
        elif row["option_type"] in ("CE", "PE"):
            key = (row["index"], row["instrument_token"])
            option_bars[key].append(row)
            metadata[key] = row

    for bars in index_bars.values():
        bars.sort(key=lambda row: row["timestamp"])
    for bars in option_bars.values():
        bars.sort(key=lambda row: row["timestamp"])
    return index_bars, option_bars, metadata


def _index_frames(index_bars):
    frames_by_index = {}
    for index_name, bars in index_bars.items():
        frames_by_timestamp = {}
        for frame, bar in zip(analyze_frames(bars, "1m"), bars):
            timestamp = datetime.fromisoformat(bar["timestamp"])
            frames_by_timestamp[timestamp] = frame
        frames_by_index[index_name] = frames_by_timestamp
    return frames_by_index


def _potential_option_keys(option_bars, metadata, index_bars):
    keys = []
    spot_ranges = {}
    for index_name, bars in index_bars.items():
        closes = [float(bar["close"]) for bar in bars]
        spot_ranges[index_name] = (
            min(closes) - MAX_SPOT_DISTANCE,
            max(closes) + MAX_SPOT_DISTANCE,
        )

    for key in option_bars:
        row = metadata[key]
        strike = float(row.get("strike") or 0)
        low, high = spot_ranges[row["index"]]
        if strike and low <= strike <= high:
            keys.append(key)
    return keys


def _five_minute_option_relative_volume_by_timestamp(
    bars: list[dict[str, str]],
) -> dict[datetime, float]:
    if not bars:
        return {}

    last_timestamp = datetime.fromisoformat(bars[-1]["timestamp"])
    completed = _completed_five_minute_bars(
        bars,
        last_timestamp + timedelta(minutes=1),
    )
    volumes = [float(bar["volume"]) for bar in completed]
    relative_volume_at = {}
    for current_index in range(20, len(completed)):
        baseline = mean(volumes[current_index - 20:current_index])
        if baseline <= 0:
            continue
        available_at = datetime.fromisoformat(
            str(completed[current_index]["timestamp"])
        )
        relative_volume_at[available_at] = (
            volumes[current_index] / baseline
        )

    relative_volumes = {}
    available_times = sorted(relative_volume_at)
    available_index = 0
    latest_relative_volume = None
    for bar in bars:
        timestamp = datetime.fromisoformat(bar["timestamp"])
        while (
            available_index < len(available_times)
            and available_times[available_index] <= timestamp
        ):
            latest_relative_volume = relative_volume_at[
                available_times[available_index]
            ]
            available_index += 1
        if latest_relative_volume is not None:
            relative_volumes[timestamp] = latest_relative_volume
    return relative_volumes


def _volume_threshold_for_candidate(
    candidate: AdaptiveCandidate,
    base_threshold: float | None,
    range_reversal_threshold: float | None,
) -> float | None:
    if (
        candidate.regime == "range_reversal"
        and range_reversal_threshold is not None
    ):
        return range_reversal_threshold
    return base_threshold


def run_backtest(
    session_date: date,
    require_liquidity_sweep: bool = False,
    protect_at_t1: bool = False,
    five_minute_option_volume_threshold: float | None = None,
    data_file: Path | None = None,
    range_reversal_five_minute_option_volume_threshold: float | None = None,
    paper_entry_time_filter: bool = False,
    single_position_across_indices: bool = False,
    position_cap: bool = True,
) -> tuple[list[dict[str, object]], int, int]:
    for threshold, name in (
        (
            five_minute_option_volume_threshold,
            "five_minute_option_volume_threshold",
        ),
        (
            range_reversal_five_minute_option_volume_threshold,
            "range_reversal_five_minute_option_volume_threshold",
        ),
    ):
        if threshold is not None and (
            not isfinite(threshold) or threshold <= 0
        ):
            raise ValueError(f"{name} must be positive and finite")

    file_path = data_file or CANDLE_DIR / (
        f"market_day_1minute_{session_date:%Y%m%d}.csv"
    )
    if not file_path.exists():
        raise FileNotFoundError(file_path)

    index_bars, option_bars, metadata = _read_market_data(file_path)
    index_frames = _index_frames(index_bars)
    sweep_confirmations = {}
    if require_liquidity_sweep:
        for index_name, bars in index_bars.items():
            session_bars = []
            for bar in bars:
                timestamp = datetime.fromisoformat(bar["timestamp"])
                if timestamp.date() != session_date:
                    continue
                session_bars.append(bar)
                if not ENTRY_START <= timestamp.time() <= ENTRY_END:
                    continue
                for direction in ("bullish", "bearish"):
                    sweep_confirmations[
                        (index_name, timestamp, direction)
                    ] = has_recent_liquidity_sweep_and_break(
                        session_bars,
                        direction,
                    )
    potential_keys = _potential_option_keys(
        option_bars,
        metadata,
        index_bars,
    )

    selected_signals = {}
    for key in potential_keys:
        bars = option_bars[key]
        five_minute_relative_volumes = (
            _five_minute_option_relative_volume_by_timestamp(bars)
            if (
                five_minute_option_volume_threshold is not None
                or range_reversal_five_minute_option_volume_threshold
                is not None
            )
            else {}
        )
        option_frames = {
            datetime.fromisoformat(bar["timestamp"]): frame
            for frame, bar in zip(analyze_frames(bars, "1m"), bars)
        }
        row_metadata = metadata[key]
        index_name = row_metadata["index"]
        strike = float(row_metadata.get("strike") or 0)
        index_frame_map = index_frames[index_name]
        previous_candidate = False

        for position, bar in enumerate(bars):
            timestamp = datetime.fromisoformat(bar["timestamp"])
            if timestamp.date() != session_date:
                continue
            if timestamp.time() < ENTRY_START:
                continue
            if timestamp.time() > ENTRY_END:
                break
            if position < 60:
                continue

            index_frame = index_frame_map.get(timestamp)
            option_frame = option_frames.get(timestamp)
            if index_frame is None or option_frame is None:
                previous_candidate = False
                continue

            candidate = build_adaptive_candidate(
                index_frame,
                option_frame,
                row_metadata["option_type"],
                strike,
            )
            if candidate is not None:
                volume_threshold = _volume_threshold_for_candidate(
                    candidate,
                    five_minute_option_volume_threshold,
                    range_reversal_five_minute_option_volume_threshold,
                )
            else:
                volume_threshold = None
            if candidate is not None and volume_threshold is not None:
                relative_volume = five_minute_relative_volumes.get(timestamp)
                if (
                    relative_volume is None
                    or relative_volume < volume_threshold
                ):
                    candidate = None
                else:
                    candidate = replace(
                        candidate,
                        relative_volume=relative_volume,
                    )
            if (
                candidate is not None
                and require_liquidity_sweep
                and not sweep_confirmations.get(
                    (index_name, timestamp, candidate.direction),
                    False,
                )
            ):
                candidate = None
            if candidate is not None and not previous_candidate:
                previous_close = float(bars[position - 1]["close"])
                premium_momentum = (
                    (option_frame.close - previous_close) / previous_close
                    if previous_close > 0
                    else float("-inf")
                )
                relative_volume = (
                    candidate.relative_volume
                    if candidate.relative_volume is not None
                    else float("-inf")
                )
                distance_from_atm = abs(strike - index_frame.close)
                signal_key = (
                    timestamp,
                    index_name,
                    row_metadata["option_type"],
                )
                selected = selected_signals.get(signal_key)
                rank = (
                    premium_momentum,
                    relative_volume,
                    -distance_from_atm,
                )
                if (
                    selected is None
                    or rank > selected["rank"]
                    or (
                        rank == selected["rank"]
                        and row_metadata["symbol"] < selected["metadata"]["symbol"]
                    )
                ):
                    selected_signals[signal_key] = {
                        "timestamp": timestamp,
                        "bars": bars,
                        "candidate": candidate,
                        "metadata": row_metadata,
                        "rank": rank,
                    }
            previous_candidate = candidate is not None

    signals_by_index_minute = defaultdict(list)
    for selected in selected_signals.values():
        grouping_key = (
            selected["timestamp"]
            if single_position_across_indices or not position_cap
            else (selected["timestamp"], selected["metadata"]["index"])
        )
        signals_by_index_minute[
            grouping_key
        ].append(selected)

    one_per_index_minute = []
    for candidates in signals_by_index_minute.values():
        one_per_index_minute.append(min(
            candidates,
            key=lambda row: (
                -row["rank"][0],
                -row["rank"][1],
                -row["rank"][2],
                row["metadata"]["symbol"],
            ),
        ))
    one_per_index_minute.sort(
        key=lambda row: (
            row["timestamp"],
            row["metadata"]["index"],
            row["metadata"]["symbol"],
        )
    )

    report_rows = []
    next_available_by_index = {}
    next_available_globally = None
    skipped_while_open = 0
    for selected in one_per_index_minute:
        timestamp = selected["timestamp"]
        candidate = selected["candidate"]
        row_metadata = selected["metadata"]
        if (
            paper_entry_time_filter
            and not _paper_entry_time_allowed(timestamp)
        ):
            continue
        if position_cap:
            next_available = (
                next_available_globally
                if single_position_across_indices
                else next_available_by_index.get(row_metadata["index"])
            )
            if next_available is not None and timestamp <= next_available:
                skipped_while_open += 1
                continue

        (
            exit_reason,
            points,
            target_1_hit,
            target_2_hit,
            exit_timestamp,
        ) = resolve_adaptive_exit(
            timestamp,
            candidate.entry,
            candidate.stop,
            candidate.target_1,
            candidate.target_2,
            selected["bars"],
            protect_at_t1=protect_at_t1,
        )
        if position_cap:
            if single_position_across_indices:
                next_available_globally = exit_timestamp
            else:
                next_available_by_index[row_metadata["index"]] = exit_timestamp
        report_rows.append({
            "trigger_timestamp": timestamp.strftime("%Y-%m-%d %H:%M:%S"),
            "index": row_metadata["index"],
            "symbol": row_metadata["symbol"],
            "expiry": row_metadata["expiry"],
            "option_type": row_metadata["option_type"],
            "market_regime": candidate.regime,
            "index_setup": candidate.setup,
            "entry": f"{candidate.entry:.2f}",
            "stop": f"{candidate.stop:.2f}",
            "risk_points": f"{candidate.entry - candidate.stop:.2f}",
            "target_1": f"{candidate.target_1:.2f}",
            "target_2": f"{candidate.target_2:.2f}",
            "relative_volume": (
                f"{candidate.relative_volume:.4f}"
                if candidate.relative_volume is not None
                else ""
            ),
            "exit_reason": exit_reason,
            "exit_timestamp": exit_timestamp.strftime("%Y-%m-%d %H:%M:%S"),
            "points_captured": f"{points:.2f}",
            "target_1_hit": target_1_hit,
            "target_2_hit": target_2_hit,
        })

    report_rows.sort(
        key=lambda row: (
            row["trigger_timestamp"],
            row["index"],
            row["option_type"],
            row["symbol"],
        )
    )
    return report_rows, len(selected_signals), skipped_while_open


def _write_report(
    session_date: date,
    rows: list[dict[str, object]],
    require_liquidity_sweep: bool = False,
    protect_at_t1: bool = False,
) -> Path:
    prefix = (
        "adaptive_method_smc"
        if require_liquidity_sweep
        else "adaptive_method"
    )
    if protect_at_t1:
        prefix += "_t1_protect"
    output_file = CANDLE_DIR / (
        f"{prefix}_trade_points_{session_date:%Y%m%d}.csv"
    )
    fields = [
        "trigger_timestamp",
        "index",
        "symbol",
        "expiry",
        "option_type",
        "market_regime",
        "index_setup",
        "entry",
        "stop",
        "risk_points",
        "target_1",
        "target_2",
        "relative_volume",
        "exit_reason",
        "exit_timestamp",
        "points_captured",
        "target_1_hit",
        "target_2_hit",
    ]
    with open(output_file, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return output_file


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("session_date", type=date.fromisoformat)
    parser.add_argument(
        "--require-liquidity-sweep",
        action="store_true",
        help="Require a liquidity sweep, reclaim, and structure break.",
    )
    parser.add_argument(
        "--protect-at-t1",
        action="store_true",
        help=(
            "Protect T1 gains from the next bar while retaining T2 trailing."
        ),
    )
    args = parser.parse_args()

    rows, signal_count, skipped_while_open = run_backtest(
        args.session_date,
        require_liquidity_sweep=args.require_liquidity_sweep,
        protect_at_t1=args.protect_at_t1,
    )
    output_file = _write_report(
        args.session_date,
        rows,
        require_liquidity_sweep=args.require_liquidity_sweep,
        protect_at_t1=args.protect_at_t1,
    )

    regime_counts = Counter(row["market_regime"] for row in rows)
    positive = sum(float(row["points_captured"]) > 0 for row in rows)
    target_1_hits = sum(bool(row["target_1_hit"]) for row in rows)
    target_2_hits = sum(bool(row["target_2_hit"]) for row in rows)
    net_points = sum(float(row["points_captured"]) for row in rows)
    stopped = sum(row["exit_reason"] == "STOP" for row in rows)
    trail_stops = sum(row["exit_reason"] == "TRAIL_STOP" for row in rows)
    total_risk = sum(float(row["risk_points"]) for row in rows)
    average_risk = total_risk / len(rows) if rows else 0
    maximum_risk = max(
        (float(row["risk_points"]) for row in rows),
        default=0,
    )
    small_risk_trades = sum(
        float(row["risk_points"]) < 2
        for row in rows
    )

    print(f"Candidate signals: {signal_count}")
    print(
        "Liquidity-sweep confirmation filter: "
        + ("ON" if args.require_liquidity_sweep else "OFF")
    )
    print(
        "T1 protective stop: "
        + ("ON" if args.protect_at_t1 else "OFF")
    )
    print(f"Signals skipped while index position open: {skipped_while_open}")
    print(f"Trades taken: {len(rows)}")
    print(
        f"Positive exits: {positive} "
        f"({100 * positive / len(rows):.1f}%)" if rows
        else "Positive exits: 0 (0.0%)"
    )
    print(f"T1 reached: {target_1_hits}")
    print(f"T2 reached: {target_2_hits}")
    print(f"Initial stops: {stopped}")
    print(f"Trailing stops: {trail_stops}")
    print(
        "Initial risk distance: "
        f"{total_risk:.2f} premium points summed across trades "
        f"(average {average_risk:.2f}, max {maximum_risk:.2f})"
    )
    print(
        "Trades with less than 2 premium points of initial risk: "
        f"{small_risk_trades}"
    )
    print(f"Net premium points (unweighted): {net_points:.2f}")
    print(f"Regimes: {dict(regime_counts)}")
    print(f"Report: {output_file}")


if __name__ == "__main__":
    main()
