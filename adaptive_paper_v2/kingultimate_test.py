"""Replay a Kingmaker-filtered SuperTrend + 3-bar paper strategy."""

import argparse
import csv
from collections import defaultdict
from datetime import date, datetime
from pathlib import Path

from backtest_kingmaker import _option_indexes, _session_pivots
from backtest_rexjesusstratergy import (
    DEFAULT_INSTRUMENT_MASTER,
    _lot_size_maps,
    _read_rows,
    discover_session_files,
)
from backtest_supertrend_3bar import (
    _last_option_bar,
    _option_bar_at_or_after,
    _select_option,
)
from kingmaker_strategy import (
    ENTRY_CUTOFF,
    ENTRY_START,
    FORCE_EXIT_TIME,
    IndicatorBar,
    aggregate_bars,
    calculate_indicators,
    entry_side,
)
from kingmaker_supertrend_paper import (
    baseline_supertrend_directions,
    supertrend_breakout_side,
)


WORKSPACE_DIR = Path(__file__).resolve().parents[1]
DEFAULT_CANDLE_DIR = WORKSPACE_DIR / "data" / "dec17_full_replay_input"
START_DATE = date(2026, 11, 1)
END_DATE = date(2026, 12, 31)
TIMEFRAME_MINUTES = 5
DEFAULT_LOTS = 1
DEFAULT_VARIANT = "trend_rsi"
VARIANTS = ("trend_rsi", "kingmaker_window", "strict")

TRADE_FIELDS = (
    "month",
    "variant",
    "index",
    "session_date",
    "signal_timestamp",
    "entry_timestamp",
    "exit_timestamp",
    "side",
    "filter_confirmation_side",
    "three_bar_breakout_side",
    "option_symbol",
    "option_expiry",
    "strike",
    "selection_premium",
    "target_premium",
    "option_entry",
    "option_exit",
    "lots",
    "lot_size",
    "gross_pnl_inr",
    "exit_reason",
)
MARK_FIELDS = (
    "month",
    "variant",
    "index",
    "session_date",
    "signal_timestamp",
    "entry_timestamp",
    "mark_timestamp",
    "side",
    "option_symbol",
    "option_entry",
    "option_mark",
    "lots",
    "lot_size",
    "marked_pnl_inr",
    "status",
)
COVERAGE_FIELDS = (
    "variant",
    "session_date",
    "index",
    "source_file",
    "session_complete",
    "one_minute_index_bars",
    "five_minute_bars",
    "pivot_source_date",
    "status",
)
SUMMARY_FIELDS = (
    "month",
    "variant",
    "index",
    "sessions_with_bars",
    "complete_sessions",
    "partial_sessions",
    "closed_trades",
    "wins",
    "losses",
    "gross_pnl_inr",
    "win_rate_pct",
    "open_positions",
    "open_mark_pnl_inr",
    "missed_entries_no_option_quote",
)
DAILY_FIELDS = (
    "session_date",
    "variant",
    "index",
    "source_file",
    "session_complete",
    "one_minute_index_bars",
    "five_minute_bars",
    "pivot_source_date",
    "status",
    "closed_trades",
    "wins",
    "losses",
    "gross_pnl_inr",
    "open_positions",
    "open_mark_pnl_inr",
    "missed_entries_no_option_quote",
)


def _combined_entry_side(
    kingmaker_side: str | None,
    breakout_side: str | None,
) -> str | None:
    if kingmaker_side not in ("CE", "PE") or breakout_side != kingmaker_side:
        return None
    return kingmaker_side


def _trend_rsi_side(indicator: IndicatorBar) -> str | None:
    if (
        indicator.supertrend is None
        or indicator.supertrend_direction is None
        or indicator.rsi is None
    ):
        return None
    if (
        indicator.supertrend_direction == 1
        and indicator.close > indicator.supertrend
        and indicator.rsi > 50
    ):
        return "CE"
    if (
        indicator.supertrend_direction == -1
        and indicator.close < indicator.supertrend
        and indicator.rsi < 50
    ):
        return "PE"
    return None


def _hybrid_entry_side(
    *,
    variant: str,
    indicator: IndicatorBar,
    kingmaker_sides: list[str | None],
    breakout_side: str | None,
    bar_index: int,
) -> str | None:
    if breakout_side not in ("CE", "PE"):
        return None
    if variant == "strict":
        return _combined_entry_side(
            kingmaker_sides[bar_index],
            breakout_side,
        )
    if variant == "trend_rsi":
        return (
            breakout_side
            if _trend_rsi_side(indicator) == breakout_side
            else None
        )
    if variant == "kingmaker_window":
        expected_direction = 1 if breakout_side == "CE" else -1
        first_bar = max(0, bar_index - 2)
        recent_confirmation = any(
            side == breakout_side
            for side in kingmaker_sides[first_bar:bar_index + 1]
        )
        if (
            indicator.supertrend_direction == expected_direction
            and recent_confirmation
        ):
            return breakout_side
        return None
    raise ValueError(f"Unknown KingUltimate variant: {variant}")


def _trade_record(
    position: dict[str, object],
    exit_bar: dict[str, str],
    reason: str,
    lots: int,
) -> dict[str, object]:
    entry = float(position["option_entry"])
    exit_price = float(exit_bar["open"])
    lot_size = int(position["lot_size"])
    pnl = (exit_price - entry) * lot_size * lots
    session_date = date.fromisoformat(str(position["session_date"]))
    return {
        "month": session_date.strftime("%Y-%m"),
        "variant": position["variant"],
        "index": position["index"],
        "session_date": session_date.isoformat(),
        "signal_timestamp": position["signal_timestamp"],
        "entry_timestamp": position["entry_timestamp"],
        "exit_timestamp": exit_bar["timestamp"],
        "side": position["side"],
        "filter_confirmation_side": position["filter_confirmation_side"],
        "three_bar_breakout_side": position["three_bar_breakout_side"],
        "option_symbol": position["option_symbol"],
        "option_expiry": position["option_expiry"],
        "strike": position["strike"],
        "selection_premium": f"{float(position['selection_premium']):.2f}",
        "target_premium": f"{float(position['target_premium']):.2f}",
        "option_entry": f"{entry:.2f}",
        "option_exit": f"{exit_price:.2f}",
        "lots": lots,
        "lot_size": lot_size,
        "gross_pnl_inr": f"{pnl:.2f}",
        "exit_reason": reason,
    }


def _mark_record(
    position: dict[str, object],
    mark_bar: dict[str, str],
    lots: int,
) -> dict[str, object]:
    entry = float(position["option_entry"])
    mark = float(mark_bar["close"])
    lot_size = int(position["lot_size"])
    session_date = date.fromisoformat(str(position["session_date"]))
    pnl = (mark - entry) * lot_size * lots
    return {
        "month": session_date.strftime("%Y-%m"),
        "variant": position["variant"],
        "index": position["index"],
        "session_date": session_date.isoformat(),
        "signal_timestamp": position["signal_timestamp"],
        "entry_timestamp": position["entry_timestamp"],
        "mark_timestamp": mark_bar["timestamp"],
        "side": position["side"],
        "option_symbol": position["option_symbol"],
        "option_entry": f"{entry:.2f}",
        "option_mark": f"{mark:.2f}",
        "lots": lots,
        "lot_size": lot_size,
        "marked_pnl_inr": f"{pnl:.2f}",
        "status": "UNREALIZED_PARTIAL_SESSION",
    }


def _simulate_index(
    *,
    index: str,
    sessions: list[tuple[date, Path, bool]],
    index_bars: dict[tuple[str, date], list[dict[str, str]]],
    pivots: dict[tuple[str, date], tuple[float, float, date]],
    options_by_time: dict[tuple[str, str, str], list[dict[str, str]]],
    rows_by_symbol: dict[tuple[str, str], list[dict[str, str]]],
    lots: int,
    variant: str,
) -> tuple[
    list[dict[str, object]],
    list[dict[str, object]],
    list[dict[str, object]],
    dict[date, int],
]:
    complete_dates = {session_date: complete for session_date, _, complete in sessions}
    bars_by_date: dict[date, list[dict[str, object]]] = {}
    coverage = []
    for session_date, path, complete in sessions:
        one_minute = index_bars.get((index, session_date), [])
        if not one_minute:
            continue
        bars = aggregate_bars(one_minute, TIMEFRAME_MINUTES)
        bars_by_date[session_date] = bars
        pivot_levels = pivots.get((index, session_date))
        coverage.append({
            "variant": variant,
            "session_date": session_date.isoformat(),
            "index": index,
            "source_file": path.name,
            "session_complete": "yes" if complete else "no",
            "one_minute_index_bars": len(one_minute),
            "five_minute_bars": len(bars),
            "pivot_source_date": (
                pivot_levels[2].isoformat() if pivot_levels else ""
            ),
            "status": (
                "READY"
                if variant == "trend_rsi" or pivot_levels is not None
                else "NO_PRIOR_COMPLETE_SESSION_PIVOT"
            ),
        })

    ordered_bars = [
        bar
        for session_date in sorted(bars_by_date)
        for bar in bars_by_date[session_date]
    ]
    indicators: list[IndicatorBar] = calculate_indicators(ordered_bars)
    if len(indicators) != len(ordered_bars):
        raise RuntimeError("Kingmaker indicator output does not match bar count")
    directions = baseline_supertrend_directions(ordered_bars)
    if len(directions) != len(ordered_bars):
        raise RuntimeError("SuperTrend direction output does not match bar count")

    kingmaker_sides: list[str | None] = []
    breakout_sides: list[str | None] = []
    for position, bar in enumerate(ordered_bars):
        timestamp = datetime.fromisoformat(str(bar["timestamp"]))
        levels = pivots.get((index, timestamp.date()))
        kingmaker_side = None
        if levels is not None:
            resistance_1, support_1, _ = levels
            kingmaker_side = entry_side(
                indicators[position],
                resistance_1=resistance_1,
                support_1=support_1,
            )
        kingmaker_sides.append(kingmaker_side)
        breakout_side = supertrend_breakout_side(
            ordered_bars,
            directions,
            position,
        )
        breakout_sides.append(breakout_side)

    offsets = {}
    offset = 0
    for session_date in sorted(bars_by_date):
        offsets[session_date] = offset
        offset += len(bars_by_date[session_date])

    trades: list[dict[str, object]] = []
    marks: list[dict[str, object]] = []
    missed_entries: dict[date, int] = defaultdict(int)
    for session_date in sorted(bars_by_date):
        position: dict[str, object] | None = None
        skip_entry_on_bar = False
        bars = bars_by_date[session_date]
        for bar_index, bar in enumerate(bars):
            absolute_index = offsets[session_date] + bar_index
            timestamp = datetime.fromisoformat(str(bar["timestamp"]))
            if position is not None and timestamp.time() >= FORCE_EXIT_TIME:
                exit_bar = _option_bar_at_or_after(
                    index=index,
                    symbol=str(position["option_symbol"]),
                    timestamp=datetime.combine(session_date, FORCE_EXIT_TIME),
                    rows_by_symbol=rows_by_symbol,
                )
                if exit_bar is not None:
                    trades.append(_trade_record(
                        position,
                        exit_bar,
                        "TIME_EXIT",
                        lots,
                    ))
                    position = None
                    skip_entry_on_bar = True
                elif complete_dates.get(session_date, False):
                    raise RuntimeError(
                        "No option bar at or after 15:20 for "
                        f"{position['option_symbol']} on {session_date}"
                    )

            if position is not None:
                direction = directions[absolute_index]
                side = str(position["side"])
                opposing = (
                    (side == "CE" and direction == -1)
                    or (side == "PE" and direction == 1)
                )
                if opposing:
                    exit_bar = _option_bar_at_or_after(
                        index=index,
                        symbol=str(position["option_symbol"]),
                        timestamp=timestamp,
                        rows_by_symbol=rows_by_symbol,
                    )
                    if exit_bar is None:
                        raise RuntimeError(
                            "No option bar at or after the opposite "
                            f"SuperTrend flip for {position['option_symbol']} "
                            f"at {timestamp}"
                        )
                    trades.append(_trade_record(
                        position,
                        exit_bar,
                        "OPPOSITE_SUPERTREND_FLIP",
                        lots,
                    ))
                    position = None
                    skip_entry_on_bar = True

            if position is not None or skip_entry_on_bar:
                skip_entry_on_bar = False
                continue
            if not (ENTRY_START <= timestamp.time() < ENTRY_CUTOFF):
                continue
            side = _hybrid_entry_side(
                variant=variant,
                indicator=indicators[absolute_index],
                kingmaker_sides=kingmaker_sides,
                breakout_side=breakout_sides[absolute_index],
                bar_index=absolute_index,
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
                missed_entries[session_date] += 1
                continue
            selected, fill, target_premium = selection
            lot_size = int(float(fill.get("lot_size") or 0))
            if lot_size <= 0:
                raise ValueError(f"Missing positive lot size for {fill['symbol']}")
            position = {
                "variant": variant,
                "index": index,
                "side": side,
                "session_date": session_date.isoformat(),
                "signal_timestamp": timestamp.strftime("%Y-%m-%d %H:%M:%S"),
                "entry_timestamp": fill["timestamp"],
                "filter_confirmation_side": side,
                "three_bar_breakout_side": side,
                "option_symbol": fill["symbol"],
                "option_expiry": selected["expiry"],
                "strike": selected["strike"],
                "selection_premium": float(selected["close"]),
                "target_premium": target_premium,
                "option_entry": float(fill["open"]),
                "lot_size": lot_size,
            }

        if position is not None:
            mark_bar = _last_option_bar(
                index=index,
                symbol=str(position["option_symbol"]),
                session_date=session_date,
                rows_by_symbol=rows_by_symbol,
            )
            if mark_bar is None:
                raise RuntimeError(
                    f"No option data to mark {position['option_symbol']} "
                    f"on {session_date}"
                )
            if complete_dates.get(session_date, False):
                exit_bar = _option_bar_at_or_after(
                    index=index,
                    symbol=str(position["option_symbol"]),
                    timestamp=datetime.combine(session_date, FORCE_EXIT_TIME),
                    rows_by_symbol=rows_by_symbol,
                )
                if exit_bar is None:
                    raise RuntimeError(
                        f"Complete session lacks a force-exit mark for "
                        f"{position['option_symbol']} on {session_date}"
                    )
                trades.append(_trade_record(
                    position,
                    exit_bar,
                    "TIME_EXIT",
                    lots,
                ))
            else:
                marks.append(_mark_record(position, mark_bar, lots))

    return trades, marks, coverage, dict(missed_entries)


def _summary_rows(
    trades: list[dict[str, object]],
    marks: list[dict[str, object]],
    coverage: list[dict[str, object]],
    missed_by_index: dict[str, int],
    variant: str,
) -> list[dict[str, object]]:
    months = sorted({str(row["session_date"])[:7] for row in coverage})
    summary = []
    for month in months:
        for index in ("NIFTY", "SENSEX", "TOTAL"):
            month_coverage = [
                row for row in coverage
                if row["session_date"].startswith(month)
                and (index == "TOTAL" or row["index"] == index)
            ]
            month_trades = [
                row for row in trades
                if row["month"] == month
                and (index == "TOTAL" or row["index"] == index)
            ]
            month_marks = [
                row for row in marks
                if row["month"] == month
                and (index == "TOTAL" or row["index"] == index)
            ]
            pnl_values = [float(row["gross_pnl_inr"]) for row in month_trades]
            wins = sum(value > 0 for value in pnl_values)
            losses = sum(value < 0 for value in pnl_values)
            positions = len(month_marks)
            marked_pnl = sum(
                float(row["marked_pnl_inr"]) for row in month_marks
            )
            sessions_with_bars = {
                row["session_date"] for row in month_coverage
            }
            complete_sessions = {
                row["session_date"] for row in month_coverage
                if row["session_complete"] == "yes"
            }
            missed = (
                sum(missed_by_index.values())
                if index == "TOTAL"
                else missed_by_index[index]
            )
            summary.append({
                "month": month,
                "variant": variant,
                "index": index,
                "sessions_with_bars": len(sessions_with_bars),
                "complete_sessions": len(complete_sessions),
                "partial_sessions": len(sessions_with_bars - complete_sessions),
                "closed_trades": len(pnl_values),
                "wins": wins,
                "losses": losses,
                "gross_pnl_inr": f"{sum(pnl_values):.2f}",
                "win_rate_pct": (
                    f"{100 * wins / len(pnl_values):.2f}"
                    if pnl_values else "0.00"
                ),
                "open_positions": positions,
                "open_mark_pnl_inr": f"{marked_pnl:.2f}",
                "missed_entries_no_option_quote": missed,
            })
    return summary


def _daily_summary_rows(
    trades: list[dict[str, object]],
    marks: list[dict[str, object]],
    coverage: list[dict[str, object]],
    missed_by_session: dict[tuple[str, str], int],
    variant: str,
) -> list[dict[str, object]]:
    result = []
    for session in coverage:
        session_date = str(session["session_date"])
        index = str(session["index"])
        day_trades = [
            row for row in trades
            if row["session_date"] == session_date and row["index"] == index
        ]
        day_marks = [
            row for row in marks
            if row["session_date"] == session_date and row["index"] == index
        ]
        pnl_values = [float(row["gross_pnl_inr"]) for row in day_trades]
        result.append({
            **session,
            "variant": variant,
            "closed_trades": len(day_trades),
            "wins": sum(value > 0 for value in pnl_values),
            "losses": sum(value < 0 for value in pnl_values),
            "gross_pnl_inr": f"{sum(pnl_values):.2f}",
            "open_positions": len(day_marks),
            "open_mark_pnl_inr": f"{sum(float(row['marked_pnl_inr']) for row in day_marks):.2f}",
            "missed_entries_no_option_quote": missed_by_session.get(
                (session_date, index),
                0,
            ),
        })
    return result


def _write_csv(
    path: Path,
    fields: tuple[str, ...],
    rows: list[dict[str, object]],
) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def replay(
    candle_dir: Path = DEFAULT_CANDLE_DIR,
    output_dir: Path | None = None,
    instrument_master: Path = DEFAULT_INSTRUMENT_MASTER,
    start_date: date = START_DATE,
    end_date: date = END_DATE,
    lots: int = DEFAULT_LOTS,
    variant: str = DEFAULT_VARIANT,
) -> tuple[Path, Path, Path, Path, Path]:
    if lots < 1:
        raise ValueError("lots must be at least one")
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}")
    if end_date < start_date:
        raise ValueError("end_date must be on or after start_date")
    if output_dir is None:
        output_dir = (
            WORKSPACE_DIR
            / "data"
            / f"nov_dec_kingultimate_{variant}"
        )
    sessions = [
        session for session in discover_session_files(candle_dir)
        if start_date <= session[0] <= end_date
    ]
    if not sessions:
        raise FileNotFoundError(
            f"No daily candle files from {start_date} through {end_date}"
        )

    lot_lookup = _lot_size_maps(instrument_master)
    rows_by_session: dict[date, list[dict[str, str]]] = {}
    index_bars: dict[tuple[str, date], list[dict[str, str]]] = defaultdict(list)
    for session_date, path, _ in sessions:
        rows = _read_rows(path, lot_lookup)
        rows_by_session[session_date] = rows
        for row in rows:
            if row.get("option_type") == "INDEX":
                index_bars[(row["index"], session_date)].append(row)

    pivots, _ = _session_pivots(index_bars, sessions)
    options_by_time, rows_by_symbol = _option_indexes(rows_by_session)
    all_trades: list[dict[str, object]] = []
    all_marks: list[dict[str, object]] = []
    all_coverage: list[dict[str, object]] = []
    missed_by_index: dict[str, int] = {}
    missed_by_session: dict[tuple[str, str], int] = {}
    for index in ("NIFTY", "SENSEX"):
        trades, marks, coverage, missed = _simulate_index(
            index=index,
            sessions=sessions,
            index_bars=index_bars,
            pivots=pivots,
            options_by_time=options_by_time,
            rows_by_symbol=rows_by_symbol,
            lots=lots,
            variant=variant,
        )
        all_trades.extend(trades)
        all_marks.extend(marks)
        all_coverage.extend(coverage)
        missed_by_index[index] = sum(missed.values())
        missed_by_session.update({
            (session_date.isoformat(), index): count
            for session_date, count in missed.items()
        })

    output_dir.mkdir(parents=True, exist_ok=True)
    paths = (
        output_dir / "kingultimate_test_trades.csv",
        output_dir / "kingultimate_test_summary.csv",
        output_dir / "kingultimate_test_coverage.csv",
        output_dir / "kingultimate_test_open_marks.csv",
        output_dir / "kingultimate_test_daily_summary.csv",
    )
    _write_csv(paths[0], TRADE_FIELDS, all_trades)
    _write_csv(
        paths[1],
        SUMMARY_FIELDS,
        _summary_rows(
            all_trades,
            all_marks,
            all_coverage,
            missed_by_index,
            variant,
        ),
    )
    _write_csv(paths[2], COVERAGE_FIELDS, all_coverage)
    _write_csv(paths[3], MARK_FIELDS, all_marks)
    _write_csv(
        paths[4],
        DAILY_FIELDS,
        _daily_summary_rows(
            all_trades,
            all_marks,
            all_coverage,
            missed_by_session,
            variant,
        ),
    )
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Paper-replay the Kingmaker-filtered SuperTrend + 3-bar strategy."
        )
    )
    parser.add_argument("--candle-dir", type=Path, default=DEFAULT_CANDLE_DIR)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--instrument-master",
        type=Path,
        default=DEFAULT_INSTRUMENT_MASTER,
    )
    parser.add_argument("--start-date", type=date.fromisoformat, default=START_DATE)
    parser.add_argument("--end-date", type=date.fromisoformat, default=END_DATE)
    parser.add_argument("--lots", type=int, default=DEFAULT_LOTS)
    parser.add_argument(
        "--variant",
        choices=VARIANTS,
        default=DEFAULT_VARIANT,
    )
    args = parser.parse_args()
    paths = replay(
        candle_dir=args.candle_dir,
        output_dir=args.output_dir,
        instrument_master=args.instrument_master,
        start_date=args.start_date,
        end_date=args.end_date,
        lots=args.lots,
        variant=args.variant,
    )
    for label, path in zip(
        ("Trades", "Summary", "Coverage", "Open marks", "Daily summary"),
        paths,
    ):
        print(f"{label}: {path}")


if __name__ == "__main__":
    main()
