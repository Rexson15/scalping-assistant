"""RSI-threshold variants of the Kingmaker options-buying replay."""

import argparse
from datetime import date, datetime
from pathlib import Path
from typing import Mapping

from backtest_rexjesusstratergy import DEFAULT_INSTRUMENT_MASTER
from kingmaker_strategy import (
    ENTRY_CUTOFF,
    ENTRY_START,
    FORCE_EXIT_TIME,
    IndicatorBar,
    calculate_indicators,
    exit_reason,
)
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


STRATEGY_NAME = "strategy1kingmaker"
CONFIGS = (
    {"config_id": "rsi_55_45", "rsi_upper": 55.0, "rsi_lower": 45.0},
    {"config_id": "rsi_60_40", "rsi_upper": 60.0, "rsi_lower": 40.0},
    {"config_id": "rsi_65_35", "rsi_upper": 65.0, "rsi_lower": 35.0},
    {"config_id": "rsi_70_30", "rsi_upper": 70.0, "rsi_lower": 30.0},
)


def _entry_side(
    bar: IndicatorBar,
    *,
    resistance_1: float,
    support_1: float,
    config: Mapping[str, object],
) -> str | None:
    if (
        bar.supertrend is None
        or bar.supertrend_direction is None
        or bar.rsi is None
        or bar.bollinger_upper is None
        or bar.bollinger_lower is None
    ):
        return None

    bullish = (
        bar.supertrend_direction == 1
        and bar.close > bar.supertrend
        and bar.rsi > float(config["rsi_upper"])
        and bar.close > resistance_1
        and bar.close > bar.bollinger_upper
    )
    if bullish:
        return "CE"

    bearish = (
        bar.supertrend_direction == -1
        and bar.close < bar.supertrend
        and bar.rsi < float(config["rsi_lower"])
        and bar.close < support_1
        and bar.close < bar.bollinger_lower
    )
    return "PE" if bearish else None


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
        indicators = calculate_indicators(ordered_bars)
        if len(indicators) != len(ordered_bars):
            raise RuntimeError("Kingmaker indicator output does not match bars")
        indicators_by_date: dict[date, list[IndicatorBar]] = {}
        for indicator in indicators:
            indicators_by_date.setdefault(
                indicator.timestamp.date(),
                [],
            ).append(indicator)

        for base in index_coverage:
            session_date = date.fromisoformat(str(base["session_date"]))
            pivot = data.pivots.get((index, session_date))
            row = {
                **base,
                "pivot_source_date": pivot[2].isoformat() if pivot else "",
                "status": "READY" if pivot else "NO_PRIOR_COMPLETE_PIVOT",
                "missing_selection_quotes": 0,
                "missing_post_signal_option_bars": 0,
                "missing_exit_option_bars": 0,
            }
            coverage.append(add_period_and_config(
                row,
                strategy=STRATEGY_NAME,
                config=config,
            ))

        coverage_by_date = {
            date.fromisoformat(str(row["session_date"])): row
            for row in coverage
            if row["index"] == index and row["config_id"] == config["config_id"]
        }

        for session_date in sorted(bars_by_date):
            bars = indicators_by_date.get(session_date, [])
            position: dict[str, object] | None = None
            skip_entry_on_bar = False
            for bar in bars:
                timestamp = bar.timestamp
                complete = data.complete_dates.get(session_date, False)

                if position is not None and timestamp.time() >= FORCE_EXIT_TIME:
                    exit_bar = next_option_bar(
                        index=index,
                        symbol=str(position["option_symbol"]),
                        timestamp=datetime.combine(
                            session_date,
                            FORCE_EXIT_TIME,
                        ),
                        rows_by_symbol=data.rows_by_symbol,
                    )
                    if exit_bar is not None:
                        trades.append(make_trade_record(
                            position,
                            exit_bar,
                            "TIME_EXIT",
                        ))
                        position = None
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

                if position is not None:
                    reason = exit_reason(str(position["side"]), bar)
                    if reason is not None:
                        exit_bar = next_option_bar(
                            index=index,
                            symbol=str(position["option_symbol"]),
                            timestamp=timestamp,
                            rows_by_symbol=data.rows_by_symbol,
                        )
                        if exit_bar is None:
                            if complete:
                                raise RuntimeError(
                                    "No option candle at or after the "
                                    f"SuperTrend exit for {position['option_symbol']} "
                                    f"at {timestamp}"
                                )
                            coverage_by_date[session_date][
                                "missing_exit_option_bars"
                            ] += 1
                            position["unfilled_exit_reason"] = reason
                        else:
                            trades.append(make_trade_record(
                                position,
                                exit_bar,
                                reason,
                            ))
                            position = None
                            skip_entry_on_bar = True

                if position is not None or skip_entry_on_bar:
                    skip_entry_on_bar = False
                    continue
                if not (ENTRY_START <= timestamp.time() < ENTRY_CUTOFF):
                    continue
                pivot = data.pivots.get((index, session_date))
                if pivot is None:
                    continue
                resistance_1, support_1, _ = pivot
                side = _entry_side(
                    bar,
                    resistance_1=resistance_1,
                    support_1=support_1,
                    config=config,
                )
                if side is None:
                    continue
                selection = select_option_contract(
                    index=index,
                    side=side,
                    signal_time=timestamp,
                    spot_close=bar.close,
                    options_by_time=data.options_by_time,
                    selection_mode="kingmaker",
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
                    side=side,
                    selected=selected,
                    selection_premium=float(selected["close"]),
                    fill=fill,
                )
                position["target_premium"] = target_premium
                position["supertrend_at_entry"] = bar.supertrend
                position["exit_fill_model"] = (
                    "next option candle open at/after completed signal bar"
                )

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
            "Compare Kingmaker RSI thresholds while keeping other rules fixed."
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
