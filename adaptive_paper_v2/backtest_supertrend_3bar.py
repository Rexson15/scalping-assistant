"""Replay the SuperTrend + prior-three-bar breakout paper strategy."""

import argparse
import csv
from collections import defaultdict
from datetime import date, datetime, timedelta
from pathlib import Path

from backtest_kingmaker import _option_indexes
from backtest_rexjesusstratergy import (
    DEFAULT_CANDLE_DIR,
    DEFAULT_INSTRUMENT_MASTER,
    DEFAULT_OUTPUT_DIR,
    _lot_size_maps,
    _read_rows,
    discover_session_files,
)
from instrument_universe import DEFAULT_STRIKE_RANGE
from kingmaker_strategy import ENTRY_START, FORCE_EXIT_TIME, aggregate_bars
from kingmaker_supertrend_paper import (
    LOTS,
    baseline_supertrend_directions,
    supertrend_breakout_side,
)


START_DATE = date(2026, 11, 1)
END_DATE = date(2026, 12, 17)
STRIKE_RANGE = DEFAULT_STRIKE_RANGE
TRADE_FIELDS = (
    "month",
    "index",
    "session_date",
    "signal_timestamp",
    "entry_timestamp",
    "exit_timestamp",
    "side",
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
COVERAGE_FIELDS = (
    "session_date",
    "index",
    "source_file",
    "session_complete",
    "one_minute_index_bars",
    "five_minute_bars",
)
SUMMARY_FIELDS = (
    "month",
    "index",
    "sessions_with_bars",
    "complete_sessions",
    "partial_sessions",
    "closed_trades",
    "wins",
    "losses",
    "gross_pnl_inr",
    "open_positions",
    "open_mark_pnl_inr",
    "missed_entries_no_option_quote",
)


def _expiry_date(row: dict[str, str]) -> date | None:
    try:
        return date.fromisoformat(row.get("expiry", "")[:10])
    except ValueError:
        return None


def _select_option(
    *,
    index: str,
    side: str,
    signal_bar: dict[str, object],
    options_by_time: dict[tuple[str, str, str], list[dict[str, str]]],
    rows_by_symbol: dict[tuple[str, str], list[dict[str, str]]],
) -> tuple[dict[str, str], dict[str, str], float] | None:
    signal_time = datetime.fromisoformat(str(signal_bar["timestamp"]))
    selection_time = (signal_time - timedelta(minutes=1)).strftime(
        "%Y-%m-%d %H:%M:%S"
    )
    signal_text = signal_time.strftime("%Y-%m-%d %H:%M:%S")
    spot = float(signal_bar["close"])
    target_premium = spot * 0.01
    candidates = []
    for row in options_by_time.get((index, side, selection_time), []):
        expiry = _expiry_date(row)
        premium = float(row.get("close") or 0)
        strike = float(row.get("strike") or 0)
        if (
            expiry is None
            or expiry < signal_time.date()
            or premium <= 0
            or abs(strike - spot) > STRIKE_RANGE
        ):
            continue
        candidates.append((expiry, row))
    if not candidates:
        return None

    nearest_expiry = min(expiry for expiry, _ in candidates)
    eligible = [
        row for expiry, row in candidates
        if expiry == nearest_expiry
    ]
    selected = min(
        eligible,
        key=lambda row: (
            abs(float(row["strike"]) - spot),
            abs(float(row["close"]) - target_premium),
            row["symbol"],
        ),
    )
    fill = next(
        (
            row for row in rows_by_symbol.get((index, selected["symbol"]), [])
            if row["timestamp"] == signal_text
            and float(row.get("open") or 0) > 0
        ),
        None,
    )
    if fill is None:
        return None
    return selected, fill, target_premium


def _option_bar_at_or_after(
    *,
    index: str,
    symbol: str,
    timestamp: datetime,
    rows_by_symbol: dict[tuple[str, str], list[dict[str, str]]],
) -> dict[str, str] | None:
    target = timestamp.strftime("%Y-%m-%d %H:%M:%S")
    for row in rows_by_symbol.get((index, symbol), []):
        if (
            row["timestamp"] >= target
            and row["timestamp"][:10] == target[:10]
            and float(row.get("open") or 0) > 0
        ):
            return row
    return None


def _last_option_bar(
    *,
    index: str,
    symbol: str,
    session_date: date,
    rows_by_symbol: dict[tuple[str, str], list[dict[str, str]]],
) -> dict[str, str] | None:
    bars = [
        row for row in rows_by_symbol.get((index, symbol), [])
        if row["timestamp"].startswith(session_date.isoformat())
        and float(row.get("close") or 0) > 0
    ]
    return bars[-1] if bars else None


def _trade_record(
    position: dict[str, object],
    exit_bar: dict[str, str],
    reason: str,
) -> dict[str, object]:
    entry = float(position["option_entry"])
    exit_price = float(exit_bar["open"])
    lot_size = int(position["lot_size"])
    pnl = (exit_price - entry) * lot_size * LOTS
    session_date = date.fromisoformat(str(position["session_date"]))
    return {
        "month": session_date.strftime("%Y-%m"),
        "index": position["index"],
        "session_date": session_date.isoformat(),
        "signal_timestamp": position["signal_timestamp"],
        "entry_timestamp": position["entry_timestamp"],
        "exit_timestamp": exit_bar["timestamp"],
        "side": position["side"],
        "option_symbol": position["option_symbol"],
        "option_expiry": position["option_expiry"],
        "strike": position["strike"],
        "selection_premium": f"{float(position['selection_premium']):.2f}",
        "target_premium": f"{float(position['target_premium']):.2f}",
        "option_entry": f"{entry:.2f}",
        "option_exit": f"{exit_price:.2f}",
        "lots": LOTS,
        "lot_size": lot_size,
        "gross_pnl_inr": f"{pnl:.2f}",
        "exit_reason": reason,
    }


def _mark_record(
    position: dict[str, object],
    mark_bar: dict[str, str],
) -> dict[str, object]:
    entry = float(position["option_entry"])
    mark = float(mark_bar["close"])
    lot_size = int(position["lot_size"])
    session_date = date.fromisoformat(str(position["session_date"]))
    pnl = (mark - entry) * lot_size * LOTS
    return {
        "month": session_date.strftime("%Y-%m"),
        "index": position["index"],
        "session_date": session_date.isoformat(),
        "signal_timestamp": position["signal_timestamp"],
        "entry_timestamp": position["entry_timestamp"],
        "mark_timestamp": mark_bar["timestamp"],
        "side": position["side"],
        "option_symbol": position["option_symbol"],
        "option_entry": f"{entry:.2f}",
        "option_mark": f"{mark:.2f}",
        "marked_pnl_inr": f"{pnl:.2f}",
        "status": "UNREALIZED_PARTIAL_SESSION",
    }


def _simulate_index(
    *,
    index: str,
    sessions: list[tuple[date, Path, bool]],
    index_rows: dict[tuple[str, date], list[dict[str, str]]],
    options_by_time: dict[tuple[str, str, str], list[dict[str, str]]],
    rows_by_symbol: dict[tuple[str, str], list[dict[str, str]]],
) -> tuple[
    list[dict[str, object]],
    list[dict[str, object]],
    list[dict[str, object]],
    dict[str, int],
]:
    five_minute_by_date = {}
    coverage = []
    completeness = {}
    for session_date, path, complete in sessions:
        raw_bars = index_rows.get((index, session_date), [])
        if not raw_bars:
            continue
        five_minute = aggregate_bars(raw_bars, 5)
        five_minute_by_date[session_date] = five_minute
        completeness[session_date] = complete
        coverage.append({
            "session_date": session_date.isoformat(),
            "index": index,
            "source_file": path.name,
            "session_complete": "yes" if complete else "no",
            "one_minute_index_bars": len(raw_bars),
            "five_minute_bars": len(five_minute),
        })

    ordered_bars = [
        bar
        for session_date in sorted(five_minute_by_date)
        for bar in five_minute_by_date[session_date]
    ]
    directions = baseline_supertrend_directions(ordered_bars)
    offsets = {}
    offset = 0
    for session_date in sorted(five_minute_by_date):
        offsets[session_date] = offset
        offset += len(five_minute_by_date[session_date])

    trades = []
    marks = []
    missed_entries = 0
    for session_date in sorted(five_minute_by_date):
        bars = five_minute_by_date[session_date]
        start = offsets[session_date]
        position = None
        skip_entry_on_bar = False
        for bar_index, bar in enumerate(bars):
            absolute_index = start + bar_index
            timestamp = datetime.fromisoformat(str(bar["timestamp"]))
            if position is not None and timestamp.time() >= FORCE_EXIT_TIME:
                exit_timestamp = datetime.combine(
                    session_date,
                    FORCE_EXIT_TIME,
                )
                exit_bar = _option_bar_at_or_after(
                    index=index,
                    symbol=str(position["option_symbol"]),
                    timestamp=exit_timestamp,
                    rows_by_symbol=rows_by_symbol,
                )
                if exit_bar is not None:
                    trades.append(_trade_record(position, exit_bar, "TIME_EXIT"))
                    position = None
                    skip_entry_on_bar = True
                elif completeness.get(session_date, False):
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
                            "No option bar at or after opposite SuperTrend "
                            f"flip for {position['option_symbol']} at {timestamp}"
                        )
                    trades.append(_trade_record(
                        position,
                        exit_bar,
                        "OPPOSITE_SUPERTREND_FLIP",
                    ))
                    position = None
                    skip_entry_on_bar = True

            if position is not None or skip_entry_on_bar:
                skip_entry_on_bar = False
                continue
            if not (ENTRY_START <= timestamp.time() < FORCE_EXIT_TIME):
                continue

            side = supertrend_breakout_side(
                ordered_bars,
                directions,
                absolute_index,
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
                missed_entries += 1
                continue
            selected, fill, target_premium = selection
            lot_size = int(float(fill.get("lot_size") or 0))
            if lot_size <= 0:
                raise ValueError(f"Missing positive lot size for {fill['symbol']}")
            position = {
                "index": index,
                "side": side,
                "session_date": session_date.isoformat(),
                "signal_timestamp": timestamp.strftime("%Y-%m-%d %H:%M:%S"),
                "entry_timestamp": fill["timestamp"],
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
            if completeness.get(session_date, False):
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
                trades.append(_trade_record(position, exit_bar, "TIME_EXIT"))
            else:
                marks.append(_mark_record(position, mark_bar))

    return trades, marks, coverage, {"missed_entries_no_option_quote": missed_entries}


def _summary_rows(
    trades: list[dict[str, object]],
    marks: list[dict[str, object]],
    coverage: list[dict[str, object]],
) -> list[dict[str, object]]:
    months = sorted({
        str(row["session_date"])[:7]
        for row in coverage
    })
    result = []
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
            sessions_with_bars = {
                row["session_date"] for row in month_coverage
            }
            complete_sessions = {
                row["session_date"]
                for row in month_coverage
                if row["session_complete"] == "yes"
            }
            partial_sessions = sessions_with_bars - complete_sessions
            pnls = [float(row["gross_pnl_inr"]) for row in month_trades]
            result.append({
                "month": month,
                "index": index,
                "sessions_with_bars": len(sessions_with_bars),
                "complete_sessions": len(complete_sessions),
                "partial_sessions": len(partial_sessions),
                "closed_trades": len(pnls),
                "wins": sum(value > 0 for value in pnls),
                "losses": sum(value < 0 for value in pnls),
                "gross_pnl_inr": f"{sum(pnls):.2f}",
                "open_positions": len(month_marks),
                "open_mark_pnl_inr": f"{sum(float(row['marked_pnl_inr']) for row in month_marks):.2f}",
                "missed_entries_no_option_quote": "",
            })
    return result


def replay(
    candle_dir: Path = DEFAULT_CANDLE_DIR,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    instrument_master: Path = DEFAULT_INSTRUMENT_MASTER,
    start_date: date = START_DATE,
    end_date: date = END_DATE,
) -> tuple[Path, Path, Path, Path]:
    if end_date < start_date:
        raise ValueError("end_date must be on or after start_date")
    sessions = [
        session for session in discover_session_files(candle_dir)
        if start_date <= session[0] <= end_date
    ]
    if not sessions:
        raise FileNotFoundError(
            f"No daily candle files from {start_date} through {end_date}"
        )

    lot_lookup = _lot_size_maps(instrument_master)
    index_rows: dict[tuple[str, date], list[dict[str, str]]] = defaultdict(list)
    rows_by_session = {}
    for session_date, path, _ in sessions:
        rows = _read_rows(path, lot_lookup)
        rows_by_session[session_date] = rows
        for row in rows:
            if row.get("option_type") == "INDEX":
                index_rows[(row["index"], session_date)].append(row)
    options_by_time, rows_by_symbol = _option_indexes(rows_by_session)

    all_trades = []
    all_marks = []
    all_coverage = []
    missed_by_index = {}
    for index in ("NIFTY", "SENSEX"):
        trades, marks, coverage, missed = _simulate_index(
            index=index,
            sessions=sessions,
            index_rows=index_rows,
            options_by_time=options_by_time,
            rows_by_symbol=rows_by_symbol,
        )
        all_trades.extend(trades)
        all_marks.extend(marks)
        all_coverage.extend(coverage)
        missed_by_index[index] = missed["missed_entries_no_option_quote"]

    output_dir.mkdir(parents=True, exist_ok=True)
    trades_path = output_dir / "supertrend_3bar_backtest_trades.csv"
    summary_path = output_dir / "supertrend_3bar_backtest_summary.csv"
    coverage_path = output_dir / "supertrend_3bar_backtest_coverage.csv"
    marks_path = output_dir / "supertrend_3bar_backtest_open_marks.csv"
    with trades_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=TRADE_FIELDS)
        writer.writeheader()
        writer.writerows(all_trades)
    summary = _summary_rows(all_trades, all_marks, all_coverage)
    for row in summary:
        row["missed_entries_no_option_quote"] = (
            sum(missed_by_index.values())
            if row["index"] == "TOTAL"
            else missed_by_index[str(row["index"])]
        )
    with summary_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(summary)
    with coverage_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=COVERAGE_FIELDS)
        writer.writeheader()
        writer.writerows(all_coverage)
    with marks_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=MARK_FIELDS)
        writer.writeheader()
        writer.writerows(all_marks)
    return trades_path, summary_path, coverage_path, marks_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Replay the two-lot SuperTrend + 3-bar strategy on available "
            "NIFTY and SENSEX candles. P&L is gross."
        )
    )
    parser.add_argument("--candle-dir", type=Path, default=DEFAULT_CANDLE_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--instrument-master",
        type=Path,
        default=DEFAULT_INSTRUMENT_MASTER,
    )
    parser.add_argument("--start-date", type=date.fromisoformat, default=START_DATE)
    parser.add_argument("--end-date", type=date.fromisoformat, default=END_DATE)
    args = parser.parse_args()
    paths = replay(
        args.candle_dir,
        args.output_dir,
        args.instrument_master,
        args.start_date,
        args.end_date,
    )
    for label, path in zip(
        ("Trades", "Summary", "Coverage", "Open marks"),
        paths,
    ):
        print(f"{label}: {path}")


if __name__ == "__main__":
    main()
