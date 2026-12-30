"""Replay Kingmaker on archived 1-minute NIFTY and SENSEX candles."""

import argparse
import csv
from collections import defaultdict
from datetime import date, datetime, timedelta
from pathlib import Path

from backtest_rexjesusstratergy import (
    DEFAULT_CANDLE_DIR,
    DEFAULT_INSTRUMENT_MASTER,
    DEFAULT_OUTPUT_DIR,
    _lot_size_maps,
    _read_rows,
    discover_session_files,
)
from kingmaker_strategy import (
    ENTRY_CUTOFF,
    ENTRY_START,
    FORCE_EXIT_TIME,
    SUPPORTED_TIMEFRAMES,
    IndicatorBar,
    aggregate_bars,
    calculate_indicators,
    entry_side,
    exit_reason,
    traditional_pivots,
)


LOTS = 2
PREMIUM_FRACTION_OF_SPOT = 0.01
TRADE_FIELDS = (
    "timeframe_minutes",
    "index",
    "session_date",
    "signal_timestamp",
    "entry_timestamp",
    "exit_timestamp",
    "side",
    "signal_rule_status",
    "option_symbol",
    "option_expiry",
    "strike",
    "target_premium",
    "selection_premium",
    "option_entry",
    "option_exit",
    "initial_supertrend_stop",
    "final_supertrend_stop",
    "lots",
    "lot_size",
    "gross_pnl_inr",
    "exit_reason",
)
SUMMARY_FIELDS = (
    "timeframe_minutes",
    "index",
    "sessions_with_pivots",
    "complete_sessions",
    "partial_sessions",
    "closed_trades",
    "wins",
    "losses",
    "gross_pnl_inr",
    "win_rate_pct",
    "profit_factor",
    "marked_positions",
    "marked_pnl_inr",
)
COVERAGE_FIELDS = (
    "session_date",
    "index",
    "timeframe_minutes",
    "source_file",
    "session_complete",
    "one_minute_index_bars",
    "signal_bars",
    "pivot_source_date",
    "status",
)
MARK_FIELDS = (
    "timeframe_minutes",
    "index",
    "session_date",
    "signal_timestamp",
    "entry_timestamp",
    "mark_timestamp",
    "side",
    "option_symbol",
    "option_entry",
    "option_mark",
    "marked_pnl_inr",
    "status",
)


def _session_pivots(
    index_bars: dict[tuple[str, date], list[dict[str, str]]],
    sessions: list[tuple[date, Path, bool]],
) -> tuple[
    dict[tuple[str, date], tuple[float, float, date]],
    dict[date, bool],
]:
    complete_dates = {
        session_date: complete
        for session_date, _, complete in sessions
    }
    available_dates = {
        index: sorted(
            session_date
            for name, session_date in index_bars
            if name == index
        )
        for index in ("NIFTY", "SENSEX")
    }
    result: dict[tuple[str, date], tuple[float, float, date]] = {}
    for index, dates in available_dates.items():
        prior_complete_dates: list[date] = []
        for session_date in dates:
            if prior_complete_dates:
                source_date = prior_complete_dates[-1]
                _, resistance_1, support_1 = traditional_pivots(
                    index_bars[(index, source_date)]
                )
                result[(index, session_date)] = (
                    resistance_1,
                    support_1,
                    source_date,
                )
            if complete_dates.get(session_date, False):
                prior_complete_dates.append(session_date)
    return result, complete_dates


def _option_indexes(
    rows_by_session: dict[date, list[dict[str, str]]],
) -> tuple[
    dict[tuple[str, str, str], list[dict[str, str]]],
    dict[tuple[str, str], list[dict[str, str]]],
]:
    by_time: dict[tuple[str, str, str], list[dict[str, str]]] = defaultdict(list)
    by_symbol: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for rows in rows_by_session.values():
        for row in rows:
            side = row.get("option_type", "")
            if side not in ("CE", "PE"):
                continue
            timestamp = row["timestamp"]
            by_time[(row["index"], side, timestamp)].append(row)
            by_symbol[(row["index"], row["symbol"])].append(row)
    for bars in by_symbol.values():
        bars.sort(key=lambda bar: bar["timestamp"])
    return by_time, by_symbol


def _expiry_date(row: dict[str, str]) -> date | None:
    try:
        return date.fromisoformat(row.get("expiry", "")[:10])
    except ValueError:
        return None


def _select_option(
    *,
    index: str,
    side: str,
    signal_bar: IndicatorBar,
    options_by_time: dict[tuple[str, str, str], list[dict[str, str]]],
    rows_by_symbol: dict[tuple[str, str], list[dict[str, str]]],
) -> tuple[dict[str, str], dict[str, str], float] | None:
    selection_time = signal_bar.timestamp - timedelta(minutes=1)
    selection_text = selection_time.strftime("%Y-%m-%d %H:%M:%S")
    signal_text = signal_bar.timestamp.strftime("%Y-%m-%d %H:%M:%S")
    quoted = options_by_time.get((index, side, selection_text), [])
    eligible = [
        row
        for row in quoted
        if _expiry_date(row) is not None
        and _expiry_date(row) >= signal_bar.timestamp.date()
        and float(row.get("close") or 0) > 0
    ]
    if not eligible:
        return None

    nearest_expiry = min(_expiry_date(row) for row in eligible)
    same_expiry = [
        row for row in eligible if _expiry_date(row) == nearest_expiry
    ]
    target_premium = signal_bar.close * PREMIUM_FRACTION_OF_SPOT
    selected = min(
        same_expiry,
        key=lambda row: (
            abs(float(row["close"]) - target_premium),
            abs(float(row.get("strike") or 0) - signal_bar.close),
            row["symbol"],
        ),
    )
    matching = rows_by_symbol.get((index, selected["symbol"]), [])
    fill = next(
        (
            row for row in matching
            if row["timestamp"] == signal_text
            and float(row.get("open") or 0) > 0
        ),
        None,
    )
    if fill is None:
        return None
    return selected, fill, target_premium


def _option_mark(
    index: str,
    symbol: str,
    at_or_after: datetime,
    rows_by_symbol: dict[tuple[str, str], list[dict[str, str]]],
) -> dict[str, str] | None:
    target_text = at_or_after.strftime("%Y-%m-%d %H:%M:%S")
    for row in rows_by_symbol.get((index, symbol), []):
        if (
            row["timestamp"] >= target_text
            and row["timestamp"][:10] == target_text[:10]
            and float(row.get("open") or 0) > 0
        ):
            return row
    return None


def _last_option_mark(
    index: str,
    symbol: str,
    session_date: date,
    rows_by_symbol: dict[tuple[str, str], list[dict[str, str]]],
) -> dict[str, str] | None:
    session_text = session_date.isoformat()
    bars = [
        row
        for row in rows_by_symbol.get((index, symbol), [])
        if row["timestamp"].startswith(session_text)
        and float(row.get("close") or 0) > 0
    ]
    return bars[-1] if bars else None


def _trade_record(
    position: dict[str, object],
    exit_bar: dict[str, str],
    reason: str,
    timeframe: int,
) -> dict[str, object]:
    option_exit = float(exit_bar["open"])
    option_entry = float(position["option_entry"])
    lot_size = int(position["lot_size"])
    pnl = (option_exit - option_entry) * lot_size * LOTS
    return {
        "timeframe_minutes": timeframe,
        "index": position["index"],
        "session_date": position["session_date"],
        "signal_timestamp": position["signal_timestamp"],
        "entry_timestamp": position["entry_timestamp"],
        "exit_timestamp": exit_bar["timestamp"],
        "side": position["side"],
        "signal_rule_status": (
            "INFERRED_MIRRORED_PE"
            if position["side"] == "PE"
            else "CE_RULES_FROM_VIDEO"
        ),
        "option_symbol": position["option_symbol"],
        "option_expiry": position["option_expiry"],
        "strike": position["strike"],
        "target_premium": f"{float(position['target_premium']):.2f}",
        "selection_premium": f"{float(position['selection_premium']):.2f}",
        "option_entry": f"{option_entry:.2f}",
        "option_exit": f"{option_exit:.2f}",
        "initial_supertrend_stop": f"{float(position['initial_stop']):.2f}",
        "final_supertrend_stop": f"{float(position['trailing_stop']):.2f}",
        "lots": LOTS,
        "lot_size": lot_size,
        "gross_pnl_inr": f"{pnl:.2f}",
        "exit_reason": reason,
    }


def _marked_record(
    position: dict[str, object],
    mark: dict[str, str],
    timeframe: int,
) -> dict[str, object]:
    option_mark = float(mark["close"])
    option_entry = float(position["option_entry"])
    pnl = (
        option_mark - option_entry
    ) * int(position["lot_size"]) * LOTS
    return {
        "timeframe_minutes": timeframe,
        "index": position["index"],
        "session_date": position["session_date"],
        "signal_timestamp": position["signal_timestamp"],
        "entry_timestamp": position["entry_timestamp"],
        "mark_timestamp": mark["timestamp"],
        "side": position["side"],
        "option_symbol": position["option_symbol"],
        "option_entry": f"{option_entry:.2f}",
        "option_mark": f"{option_mark:.2f}",
        "marked_pnl_inr": f"{pnl:.2f}",
        "status": "UNREALIZED_PARTIAL_SESSION",
    }


def _simulate_variant(
    *,
    index: str,
    timeframe: int,
    bars_by_date: dict[date, list[IndicatorBar]],
    pivots: dict[tuple[str, date], tuple[float, float, date]],
    complete_dates: dict[date, bool],
    options_by_time: dict[tuple[str, str, str], list[dict[str, str]]],
    rows_by_symbol: dict[tuple[str, str], list[dict[str, str]]],
) -> tuple[list[dict[str, object]], list[dict[str, object]], int]:
    trades: list[dict[str, object]] = []
    marks: list[dict[str, object]] = []
    missed_contract_entries = 0

    for session_date, indicators in sorted(bars_by_date.items()):
        position: dict[str, object] | None = None
        skip_entry_on_bar = False
        for bar in indicators:
            if position is not None and bar.timestamp.time() >= FORCE_EXIT_TIME:
                force_time = datetime.combine(session_date, FORCE_EXIT_TIME)
                exit_bar = _option_mark(
                    index,
                    str(position["option_symbol"]),
                    force_time,
                    rows_by_symbol,
                )
                if exit_bar is not None:
                    trades.append(_trade_record(
                        position,
                        exit_bar,
                        "TIME_EXIT",
                        timeframe,
                    ))
                    position = None
                    skip_entry_on_bar = True
                elif complete_dates.get(session_date, False):
                    raise RuntimeError(
                        "No option mark at or after the 15:20 force-exit "
                        f"time for {position['option_symbol']} on {session_date}"
                    )

            if position is not None:
                reason = exit_reason(str(position["side"]), bar)
                if reason is not None:
                    exit_bar = _option_mark(
                        index,
                        str(position["option_symbol"]),
                        bar.timestamp,
                        rows_by_symbol,
                    )
                    if exit_bar is None:
                        raise RuntimeError(
                            "No option mark at or after the Supertrend exit "
                            f"for {position['option_symbol']} on "
                            f"{bar.timestamp}"
                        )
                    trades.append(_trade_record(
                        position,
                        exit_bar,
                        reason,
                        timeframe,
                    ))
                    position = None
                    skip_entry_on_bar = True
                elif (
                    bar.supertrend is not None
                    and bar.supertrend_direction
                    == (1 if position["side"] == "CE" else -1)
                ):
                    position["trailing_stop"] = bar.supertrend

            if position is not None or skip_entry_on_bar:
                skip_entry_on_bar = False
                continue

            clock = bar.timestamp.time()
            if not (ENTRY_START <= clock < ENTRY_CUTOFF):
                continue
            levels = pivots.get((index, session_date))
            if levels is None:
                continue
            resistance_1, support_1, _ = levels
            side = entry_side(
                bar,
                resistance_1=resistance_1,
                support_1=support_1,
            )
            if side is None:
                continue
            selection = _select_option(
                index=index,
                side=side,
                signal_bar=bar,
                options_by_time=options_by_time,
                rows_by_symbol=rows_by_symbol,
            )
            if selection is None:
                missed_contract_entries += 1
                continue
            selected, fill, target_premium = selection
            if bar.supertrend is None:
                continue
            lot_size = int(float(fill.get("lot_size") or 0))
            if lot_size <= 0:
                raise ValueError(
                    f"Missing positive lot size for {fill['symbol']}"
                )
            position = {
                "index": index,
                "side": side,
                "session_date": session_date.isoformat(),
                "signal_timestamp": bar.timestamp.strftime(
                    "%Y-%m-%d %H:%M:%S"
                ),
                "entry_timestamp": fill["timestamp"],
                "option_symbol": fill["symbol"],
                "option_expiry": selected["expiry"],
                "strike": selected["strike"],
                "target_premium": target_premium,
                "selection_premium": float(selected["close"]),
                "option_entry": float(fill["open"]),
                "initial_stop": bar.supertrend,
                "trailing_stop": bar.supertrend,
                "lot_size": lot_size,
            }

        if position is not None:
            final_mark = _last_option_mark(
                index,
                str(position["option_symbol"]),
                session_date,
                rows_by_symbol,
            )
            if final_mark is None:
                raise RuntimeError(
                    "No option candle available to mark open position "
                    f"{position['option_symbol']} on {session_date}"
                )
            if complete_dates.get(session_date, False):
                force_time = datetime.combine(session_date, FORCE_EXIT_TIME)
                exit_bar = _option_mark(
                    index,
                    str(position["option_symbol"]),
                    force_time,
                    rows_by_symbol,
                )
                if exit_bar is None:
                    raise RuntimeError(
                        "Complete session lacks a force-exit option mark for "
                        f"{position['option_symbol']} on {session_date}"
                    )
                trades.append(_trade_record(
                    position,
                    exit_bar,
                    "TIME_EXIT",
                    timeframe,
                ))
            else:
                marks.append(_marked_record(position, final_mark, timeframe))

    return trades, marks, missed_contract_entries


def _summary_rows(
    trades: list[dict[str, object]],
    marks: list[dict[str, object]],
    coverage: list[dict[str, object]],
) -> list[dict[str, object]]:
    result = []
    for timeframe in SUPPORTED_TIMEFRAMES:
        for index in ("NIFTY", "SENSEX"):
            variant_trades = [
                trade for trade in trades
                if trade["timeframe_minutes"] == timeframe
                and trade["index"] == index
            ]
            pnl_values = [
                float(trade["gross_pnl_inr"]) for trade in variant_trades
            ]
            wins = sum(value > 0 for value in pnl_values)
            losses = sum(value < 0 for value in pnl_values)
            gross_profit = sum(value for value in pnl_values if value > 0)
            gross_loss = -sum(value for value in pnl_values if value < 0)
            variant_marks = [
                mark for mark in marks
                if mark["timeframe_minutes"] == timeframe
                and mark["index"] == index
            ]
            variant_coverage = [
                row for row in coverage
                if row["timeframe_minutes"] == timeframe
                and row["index"] == index
            ]
            session_dates = {
                row["session_date"]
                for row in variant_coverage
                if row["pivot_source_date"]
            }
            complete = sum(
                any(
                    row["session_date"] == session_date
                    and row["session_complete"] == "yes"
                    for row in variant_coverage
                )
                for session_date in session_dates
            )
            partial = len(session_dates) - complete
            marked_pnl = sum(
                float(mark["marked_pnl_inr"]) for mark in variant_marks
            )
            result.append({
                "timeframe_minutes": timeframe,
                "index": index,
                "sessions_with_pivots": len(session_dates),
                "complete_sessions": complete,
                "partial_sessions": partial,
                "closed_trades": len(pnl_values),
                "wins": wins,
                "losses": losses,
                "gross_pnl_inr": f"{sum(pnl_values):.2f}",
                "win_rate_pct": (
                    f"{100 * wins / len(pnl_values):.2f}"
                    if pnl_values else "0.00"
                ),
                "profit_factor": (
                    f"{gross_profit / gross_loss:.3f}"
                    if gross_loss > 0
                    else ("inf" if gross_profit > 0 else "0.000")
                ),
                "marked_positions": len(variant_marks),
                "marked_pnl_inr": f"{marked_pnl:.2f}",
            })
    return result


def replay(
    candle_dir: Path = DEFAULT_CANDLE_DIR,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    instrument_master: Path = DEFAULT_INSTRUMENT_MASTER,
) -> tuple[Path, Path, Path, Path]:
    sessions = discover_session_files(candle_dir)
    if not sessions:
        raise FileNotFoundError(
            f"No supported daily 1-minute candle files in {candle_dir}"
        )

    lot_lookup = _lot_size_maps(instrument_master)
    rows_by_session: dict[date, list[dict[str, str]]] = {}
    index_bars: dict[
        tuple[str, date],
        list[dict[str, str]],
    ] = defaultdict(list)
    coverage_by_date = {
        session_date: (path, complete)
        for session_date, path, complete in sessions
    }
    for session_date, path, _ in sessions:
        rows = _read_rows(path, lot_lookup)
        rows_by_session[session_date] = rows
        for row in rows:
            if row.get("option_type") == "INDEX":
                index_bars[(row["index"], session_date)].append(row)

    pivots, complete_dates = _session_pivots(index_bars, sessions)
    options_by_time, rows_by_symbol = _option_indexes(rows_by_session)

    all_trades: list[dict[str, object]] = []
    all_marks: list[dict[str, object]] = []
    coverage: list[dict[str, object]] = []
    missed_by_variant: dict[tuple[int, str], int] = defaultdict(int)

    for timeframe in SUPPORTED_TIMEFRAMES:
        for index in ("NIFTY", "SENSEX"):
            bars_by_date: dict[date, list[IndicatorBar]] = {}
            aggregated_by_date: dict[date, list[dict[str, object]]] = {}
            for session_date in sorted(rows_by_session):
                one_minute = index_bars.get((index, session_date), [])
                if not one_minute:
                    continue
                aggregated = aggregate_bars(one_minute, timeframe)
                aggregated_by_date[session_date] = aggregated
                source_path, session_complete = coverage_by_date[session_date]
                pivot_levels = pivots.get((index, session_date))
                coverage.append({
                    "session_date": session_date.isoformat(),
                    "index": index,
                    "timeframe_minutes": timeframe,
                    "source_file": source_path.name,
                    "session_complete": "yes" if session_complete else "no",
                    "one_minute_index_bars": len(one_minute),
                    "signal_bars": len(aggregated),
                    "pivot_source_date": (
                        pivot_levels[2].isoformat() if pivot_levels else ""
                    ),
                    "status": (
                        "READY"
                        if pivot_levels is not None
                        else "NO_PRIOR_COMPLETE_SESSION_PIVOT"
                    ),
                })
            full_history = [
                bar
                for session_date in sorted(aggregated_by_date)
                for bar in aggregated_by_date[session_date]
            ]
            for indicator in calculate_indicators(full_history):
                bars_by_date.setdefault(indicator.timestamp.date(), []).append(
                    indicator
                )

            trades, marks, missed = _simulate_variant(
                index=index,
                timeframe=timeframe,
                bars_by_date=bars_by_date,
                pivots=pivots,
                complete_dates=complete_dates,
                options_by_time=options_by_time,
                rows_by_symbol=rows_by_symbol,
            )
            all_trades.extend(trades)
            all_marks.extend(marks)
            missed_by_variant[(timeframe, index)] = missed

    output_dir.mkdir(parents=True, exist_ok=True)
    trades_path = output_dir / "kingmaker_backtest_trades.csv"
    summary_path = output_dir / "kingmaker_backtest_summary.csv"
    coverage_path = output_dir / "kingmaker_backtest_coverage.csv"
    marks_path = output_dir / "kingmaker_backtest_open_marks.csv"

    with trades_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=TRADE_FIELDS)
        writer.writeheader()
        writer.writerows(all_trades)
    summary_rows = _summary_rows(
        all_trades,
        all_marks,
        coverage,
    )
    for row in summary_rows:
        row["missed_entries_no_option_quote"] = missed_by_variant.get(
            (int(row["timeframe_minutes"]), str(row["index"])),
            0,
        )
    summary_fields = SUMMARY_FIELDS + ("missed_entries_no_option_quote",)
    with summary_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=summary_fields)
        writer.writeheader()
        writer.writerows(summary_rows)
    with coverage_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=COVERAGE_FIELDS)
        writer.writeheader()
        writer.writerows(coverage)
    with marks_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=MARK_FIELDS)
        writer.writeheader()
        writer.writerows(all_marks)
    return trades_path, summary_path, coverage_path, marks_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Replay Kingmaker on archived NIFTY and SENSEX candles. "
            "Gross P&L excludes fees and slippage."
        )
    )
    parser.add_argument("--candle-dir", type=Path, default=DEFAULT_CANDLE_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--instrument-master",
        type=Path,
        default=DEFAULT_INSTRUMENT_MASTER,
    )
    args = parser.parse_args()
    paths = replay(
        args.candle_dir,
        args.output_dir,
        args.instrument_master,
    )
    print(f"Trades: {paths[0]}")
    print(f"Summary: {paths[1]}")
    print(f"Coverage: {paths[2]}")
    print(f"Open marks: {paths[3]}")


if __name__ == "__main__":
    main()
