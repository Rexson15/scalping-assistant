"""One-factor-at-a-time SuperTrend + breakout parameter variants."""

import argparse
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Mapping, Sequence

from backtest_rexjesusstratergy import DEFAULT_INSTRUMENT_MASTER
from kingmaker_strategy import ENTRY_START, FORCE_EXIT_TIME
from strategy_variant_common import (
    DEFAULT_CANDLE_DIR,
    DEFAULT_END_DATE,
    DEFAULT_START_DATE,
    add_period_and_config,
    default_output_dir,
    five_minute_bars,
    last_option_bar,
    load_replay_data,
    make_mark_record,
    make_position,
    make_trade_record,
    next_option_bar,
    select_option_contract,
    write_reports,
    ReplayData,
)


STRATEGY_NAME = "strategy2supertrend3bar"
BASELINE = {
    "config_id": "baseline_atr22_mult3_lb3_window0",
    "atr_length": 22,
    "atr_multiplier": 3.0,
    "breakout_lookback": 3,
    "flip_window": 0,
}
CONFIGS = (
    BASELINE,
    {
        "config_id": "atr10_mult3_lb3_window0",
        "atr_length": 10,
        "atr_multiplier": 3.0,
        "breakout_lookback": 3,
        "flip_window": 0,
    },
    {
        "config_id": "atr14_mult3_lb3_window0",
        "atr_length": 14,
        "atr_multiplier": 3.0,
        "breakout_lookback": 3,
        "flip_window": 0,
    },
    {
        "config_id": "atr22_mult2_lb3_window0",
        "atr_length": 22,
        "atr_multiplier": 2.0,
        "breakout_lookback": 3,
        "flip_window": 0,
    },
    {
        "config_id": "atr22_mult2_5_lb3_window0",
        "atr_length": 22,
        "atr_multiplier": 2.5,
        "breakout_lookback": 3,
        "flip_window": 0,
    },
    {
        "config_id": "atr22_mult3_lb5_window0",
        "atr_length": 22,
        "atr_multiplier": 3.0,
        "breakout_lookback": 5,
        "flip_window": 0,
    },
    {
        "config_id": "atr22_mult3_lb7_window0",
        "atr_length": 22,
        "atr_multiplier": 3.0,
        "breakout_lookback": 7,
        "flip_window": 0,
    },
    {
        "config_id": "atr22_mult3_lb3_window1",
        "atr_length": 22,
        "atr_multiplier": 3.0,
        "breakout_lookback": 3,
        "flip_window": 1,
    },
    {
        "config_id": "atr22_mult3_lb3_window2",
        "atr_length": 22,
        "atr_multiplier": 3.0,
        "breakout_lookback": 3,
        "flip_window": 2,
    },
    {
        "config_id": "atr22_mult3_lb3_window3",
        "atr_length": 22,
        "atr_multiplier": 3.0,
        "breakout_lookback": 3,
        "flip_window": 3,
    },
)


def supertrend_directions(
    bars: Sequence[Mapping[str, object]],
    atr_length: int,
    multiplier: float,
) -> list[int | None]:
    if atr_length < 1 or multiplier <= 0:
        raise ValueError("ATR length and multiplier must be positive")
    size = len(bars)
    true_ranges: list[float] = []
    previous_close: float | None = None
    for bar in bars:
        high = float(bar["high"])
        low = float(bar["low"])
        close = float(bar["close"])
        true_ranges.append(
            high - low
            if previous_close is None
            else max(
                high - low,
                abs(high - previous_close),
                abs(low - previous_close),
            )
        )
        previous_close = close

    atr: list[float | None] = [None] * size
    if size >= atr_length:
        atr[atr_length - 1] = sum(true_ranges[:atr_length]) / atr_length
        for index in range(atr_length, size):
            previous_atr = atr[index - 1]
            if previous_atr is None:
                continue
            atr[index] = (
                previous_atr * (atr_length - 1) + true_ranges[index]
            ) / atr_length

    long_stop: list[float | None] = [None] * size
    short_stop: list[float | None] = [None] * size
    direction: list[int | None] = [None] * size
    for index, bar in enumerate(bars):
        current_atr = atr[index]
        if current_atr is None:
            continue

        high = float(bar["high"])
        low = float(bar["low"])
        open_price = float(bar["open"])
        close = float(bar["close"])
        midpoint = (high + low) / 2
        basic_long = midpoint - multiplier * current_atr
        basic_short = midpoint + multiplier * current_atr
        prior_long = long_stop[index - 1] if index else None
        prior_short = short_stop[index - 1] if index else None
        if prior_long is None:
            prior_long = basic_long
        if prior_short is None:
            prior_short = basic_short

        doji = open_price == close == low == high
        if basic_long > 0:
            if doji:
                basic_long = prior_long
            elif index and float(bars[index - 1]["low"]) > prior_long:
                basic_long = max(basic_long, prior_long)
        else:
            basic_long = prior_long

        if basic_short > 0:
            if doji:
                basic_short = prior_short
            elif index and float(bars[index - 1]["high"]) < prior_short:
                basic_short = min(basic_short, prior_short)
        else:
            basic_short = prior_short

        long_stop[index] = basic_long
        short_stop[index] = basic_short
        prior_direction = direction[index - 1] if index else 1
        if prior_direction is None:
            prior_direction = 1
        if prior_direction == -1 and high > prior_short:
            direction[index] = 1
        elif prior_direction == 1 and low < prior_long:
            direction[index] = -1
        else:
            direction[index] = prior_direction
    return direction


def _flip_side(
    bars: Sequence[Mapping[str, object]],
    directions: Sequence[int | None],
    index: int,
) -> str | None:
    if index <= 0:
        return None
    current_time = datetime.fromisoformat(str(bars[index]["timestamp"]))
    previous_time = datetime.fromisoformat(str(bars[index - 1]["timestamp"]))
    if (
        current_time.date() != previous_time.date()
        or current_time - previous_time != timedelta(minutes=5)
    ):
        return None
    previous = directions[index - 1]
    current = directions[index]
    if previous == -1 and current == 1:
        return "CE"
    if previous == 1 and current == -1:
        return "PE"
    return None


def _breakout_side(
    bars: Sequence[Mapping[str, object]],
    directions: Sequence[int | None],
    index: int,
    lookback: int,
) -> str | None:
    if index < lookback or index >= len(bars):
        return None
    direction = directions[index]
    if direction not in (-1, 1):
        return None
    current_time = datetime.fromisoformat(str(bars[index]["timestamp"]))
    previous_bars = bars[index - lookback:index]
    previous_times = [
        datetime.fromisoformat(str(bar["timestamp"]))
        for bar in previous_bars
    ]
    if (
        len(previous_bars) != lookback
        or any(timestamp.date() != current_time.date() for timestamp in previous_times)
        or any(
            current - previous != timedelta(minutes=5)
            for previous, current in zip(previous_times, previous_times[1:])
        )
        or current_time - previous_times[-1] != timedelta(minutes=5)
    ):
        return None
    close = float(bars[index]["close"])
    if direction == 1 and close > max(float(bar["high"]) for bar in previous_bars):
        return "CE"
    if direction == -1 and close < min(float(bar["low"]) for bar in previous_bars):
        return "PE"
    return None


def _run_config(
    *,
    data: ReplayData,
    config: Mapping[str, object],
) -> tuple[
    list[dict[str, object]],
    list[dict[str, object]],
    list[dict[str, object]],
]:
    trades: list[dict[str, object]] = []
    marks: list[dict[str, object]] = []
    coverage: list[dict[str, object]] = []

    for index in ("NIFTY", "SENSEX"):
        bars_by_date, ordered_bars, index_coverage = five_minute_bars(
            data,
            index,
        )
        directions = supertrend_directions(
            ordered_bars,
            int(config["atr_length"]),
            float(config["atr_multiplier"]),
        )
        if len(directions) != len(ordered_bars):
            raise RuntimeError("SuperTrend output does not match bar count")

        offsets: dict[date, int] = {}
        offset = 0
        directions_by_date: dict[date, list[int | None]] = {}
        for session_date in sorted(bars_by_date):
            offsets[session_date] = offset
            count = len(bars_by_date[session_date])
            directions_by_date[session_date] = directions[offset:offset + count]
            offset += count

        for base in index_coverage:
            coverage.append(add_period_and_config(
                {
                    **base,
                    "missing_selection_quotes": 0,
                    "missing_post_signal_option_bars": 0,
                    "missing_exit_option_bars": 0,
                },
                strategy=STRATEGY_NAME,
                config=config,
            ))
        coverage_by_date = {
            date.fromisoformat(str(row["session_date"])): row
            for row in coverage
            if row["index"] == index and row["config_id"] == config["config_id"]
        }

        lookback = int(config["breakout_lookback"])
        flip_window = int(config["flip_window"])
        for session_date in sorted(bars_by_date):
            bars = bars_by_date[session_date]
            session_directions = directions_by_date[session_date]
            start_index = offsets[session_date]
            position: dict[str, object] | None = None
            active_setup_side: str | None = None
            setup_flip_index: int | None = None
            skip_entry_on_bar = False

            for local_index, bar in enumerate(bars):
                absolute_index = start_index + local_index
                timestamp = datetime.fromisoformat(str(bar["timestamp"]))
                complete = data.complete_dates.get(session_date, False)

                if position is not None and timestamp.time() >= FORCE_EXIT_TIME:
                    exit_bar = next_option_bar(
                        index=index,
                        symbol=str(position["option_symbol"]),
                        timestamp=datetime.combine(session_date, FORCE_EXIT_TIME),
                        rows_by_symbol=data.rows_by_symbol,
                    )
                    if exit_bar is not None:
                        trades.append(make_trade_record(
                            position,
                            exit_bar,
                            "TIME_EXIT",
                        ))
                        position = None
                        active_setup_side = None
                        setup_flip_index = None
                        skip_entry_on_bar = True
                    elif complete:
                        raise RuntimeError(
                            "No option candle at or after 15:20 for "
                            f"{position['option_symbol']} on {session_date}"
                        )
                    else:
                        coverage_by_date[session_date][
                            "missing_exit_option_bars"
                        ] += 1
                        position["unfilled_exit_reason"] = "TIME_EXIT"

                direction = directions[absolute_index]
                if position is not None:
                    side = str(position["side"])
                    opposing = (
                        (side == "CE" and direction == -1)
                        or (side == "PE" and direction == 1)
                    )
                    if opposing:
                        exit_bar = next_option_bar(
                            index=index,
                            symbol=str(position["option_symbol"]),
                            timestamp=timestamp,
                            rows_by_symbol=data.rows_by_symbol,
                        )
                        if exit_bar is None:
                            if complete:
                                raise RuntimeError(
                                    "No option candle at or after opposing "
                                    f"SuperTrend flip at {timestamp}"
                                )
                            coverage_by_date[session_date][
                                "missing_exit_option_bars"
                            ] += 1
                            position["unfilled_exit_reason"] = (
                                "OPPOSITE_SUPERTREND_FLIP"
                            )
                        else:
                            trades.append(make_trade_record(
                                position,
                                exit_bar,
                                "OPPOSITE_SUPERTREND_FLIP",
                            ))
                            position = None
                            active_setup_side = None
                            setup_flip_index = None
                            skip_entry_on_bar = True

                if position is not None or skip_entry_on_bar:
                    skip_entry_on_bar = False
                    continue
                if not (ENTRY_START <= timestamp.time() < FORCE_EXIT_TIME):
                    continue

                new_flip = _flip_side(
                    ordered_bars,
                    directions,
                    absolute_index,
                )
                if new_flip is not None:
                    active_setup_side = new_flip
                    setup_flip_index = local_index
                elif (
                    active_setup_side is not None
                    and direction
                    != (1 if active_setup_side == "CE" else -1)
                ):
                    active_setup_side = None
                    setup_flip_index = None

                if (
                    active_setup_side is None
                    or setup_flip_index is None
                    or local_index - setup_flip_index > flip_window
                ):
                    if (
                        active_setup_side is not None
                        and setup_flip_index is not None
                        and local_index - setup_flip_index > flip_window
                    ):
                        active_setup_side = None
                        setup_flip_index = None
                    continue

                breakout = _breakout_side(
                    bars,
                    session_directions,
                    local_index,
                    lookback,
                )
                if breakout != active_setup_side:
                    continue
                selection = select_option_contract(
                    index=index,
                    side=breakout,
                    signal_time=timestamp,
                    spot_close=float(bar["close"]),
                    options_by_time=data.options_by_time,
                    selection_mode="supertrend",
                )
                if selection is None:
                    coverage_by_date[session_date][
                        "missing_selection_quotes"
                    ] += 1
                    continue
                selected, target_premium = selection
                fill = next_option_bar(
                    index=index,
                    symbol=selected["symbol"],
                    timestamp=timestamp,
                    rows_by_symbol=data.rows_by_symbol,
                    before_time=FORCE_EXIT_TIME,
                )
                if fill is None:
                    coverage_by_date[session_date][
                        "missing_post_signal_option_bars"
                    ] += 1
                    continue
                position = make_position(
                    strategy=STRATEGY_NAME,
                    config=config,
                    index=index,
                    session_date=session_date,
                    signal_time=timestamp,
                    side=breakout,
                    selected=selected,
                    selection_premium=float(selected["close"]),
                    fill=fill,
                )
                position["target_premium"] = target_premium
                position["flip_timestamp"] = bars[
                    setup_flip_index
                ]["timestamp"]
                position["entry_window_offset"] = (
                    local_index - setup_flip_index
                )
                position["exit_fill_model"] = (
                    "next option candle open at/after completed signal bar"
                )
                active_setup_side = None
                setup_flip_index = None

            if position is None:
                continue
            if data.complete_dates.get(session_date, False):
                exit_bar = next_option_bar(
                    index=index,
                    symbol=str(position["option_symbol"]),
                    timestamp=datetime.combine(session_date, FORCE_EXIT_TIME),
                    rows_by_symbol=data.rows_by_symbol,
                )
                if exit_bar is None:
                    raise RuntimeError(
                        "Complete session lacks a force-exit option candle "
                        f"for {position['option_symbol']} on {session_date}"
                    )
                trades.append(make_trade_record(
                    position,
                    exit_bar,
                    "TIME_EXIT",
                ))
            else:
                mark_bar = last_option_bar(
                    index=index,
                    symbol=str(position["option_symbol"]),
                    session_date=session_date,
                    rows_by_symbol=data.rows_by_symbol,
                )
                if mark_bar is None:
                    raise RuntimeError(
                        "No option candle to mark open position "
                        f"{position['option_symbol']} on {session_date}"
                    )
                mark = make_mark_record(position, mark_bar)
                if "unfilled_exit_reason" in position:
                    mark["status"] = (
                        "EXIT_SIGNAL_WITHOUT_OPTION_CANDLE_PARTIAL_SESSION"
                    )
                    mark["unfilled_exit_reason"] = position[
                        "unfilled_exit_reason"
                    ]
                marks.append(mark)
    return trades, marks, coverage


def replay(
    candle_dir: Path = DEFAULT_CANDLE_DIR,
    output_dir: Path | None = None,
    instrument_master: Path = DEFAULT_INSTRUMENT_MASTER,
    start_date: date = DEFAULT_START_DATE,
    end_date: date = DEFAULT_END_DATE,
) -> dict[str, Path]:
    data = load_replay_data(
        candle_dir=candle_dir,
        instrument_master=instrument_master,
        start_date=start_date,
        end_date=end_date,
    )
    all_trades: list[dict[str, object]] = []
    all_marks: list[dict[str, object]] = []
    all_coverage: list[dict[str, object]] = []
    for config in CONFIGS:
        trades, marks, coverage = _run_config(data=data, config=config)
        all_trades.extend(trades)
        all_marks.extend(marks)
        all_coverage.extend(coverage)

    report_dir = output_dir or default_output_dir(STRATEGY_NAME)
    return write_reports(
        output_dir=report_dir,
        strategy=STRATEGY_NAME,
        configs=CONFIGS,
        trades=all_trades,
        marks=all_marks,
        coverage=all_coverage,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Compare one-factor-at-a-time SuperTrend and breakout variants."
        )
    )
    parser.add_argument("--candle-dir", type=Path, default=DEFAULT_CANDLE_DIR)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--instrument-master",
        type=Path,
        default=DEFAULT_INSTRUMENT_MASTER,
    )
    parser.add_argument("--start-date", type=date.fromisoformat, default=DEFAULT_START_DATE)
    parser.add_argument("--end-date", type=date.fromisoformat, default=DEFAULT_END_DATE)
    args = parser.parse_args()
    paths = replay(
        candle_dir=args.candle_dir,
        output_dir=args.output_dir,
        instrument_master=args.instrument_master,
        start_date=args.start_date,
        end_date=args.end_date,
    )
    for label, path in paths.items():
        print(f"{label}: {path}")


if __name__ == "__main__":
    main()
