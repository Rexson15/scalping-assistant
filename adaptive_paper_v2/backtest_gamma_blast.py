"""Replay the Gamma Blast strategy on available 1-minute option candles."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from datetime import date, datetime, time
from pathlib import Path

from backtest_rexjesusstratergy import (
    DEFAULT_CANDLE_DIR,
    DEFAULT_INSTRUMENT_MASTER,
    DEFAULT_OUTPUT_DIR,
    _lot_size_maps,
    _read_rows,
    discover_session_files,
)
from gamma_blast_strategy import (
    DEFAULT_CASH_BUDGET_INR,
    GammaTrade,
    calculate_signal_bars,
    literal_expiry_window,
    simulate_option_day,
)


INDEXES = ("NIFTY", "SENSEX")
SESSION_OPEN = time(9, 15)
LAST_SESSION_BAR = time(15, 29)
TRADE_FIELDS = (
    "session_date",
    "index",
    "expiry",
    "strike",
    "option_symbol",
    "signal_timestamp",
    "entry_timestamp",
    "exit_timestamp",
    "option_entry",
    "option_exit",
    "stop",
    "target",
    "lot_size",
    "lots",
    "entry_notional_inr",
    "gross_pnl_inr",
    "exit_reason",
)
COVERAGE_FIELDS = (
    "session_date",
    "index",
    "source_file",
    "complete_session",
    "expiry",
    "strike",
    "option_symbol",
    "paired_bars",
    "entry_signals",
    "trades",
    "status",
)
SUMMARY_FIELDS = (
    "period",
    "sessions",
    "complete_sessions",
    "partial_sessions",
    "eligible_index_sessions",
    "closed_trades",
    "marked_positions",
    "wins",
    "losses",
    "breakeven",
    "gross_pnl_inr",
    "marked_pnl_inr",
    "win_rate_pct",
)


def _is_market_bar(row: dict[str, str], session: date) -> bool:
    if int(row.get("partial") or 0):
        return False
    timestamp = datetime.fromisoformat(row["timestamp"])
    return (
        timestamp.date() == session
        and SESSION_OPEN <= timestamp.time() <= LAST_SESSION_BAR
    )


def _session_spot(
    rows: list[dict[str, str]],
    index: str,
    session: date,
) -> float | None:
    cutoff = datetime.combine(session, time(9, 29))
    candidates = [
        row
        for row in rows
        if row["index"] == index
        and row["option_type"] == "INDEX"
        and _is_market_bar(row, session)
        and datetime.fromisoformat(row["timestamp"]) <= cutoff
    ]
    if not candidates:
        return None
    latest = max(candidates, key=lambda row: row["timestamp"])
    return float(latest["close"])


def _select_atm_call(
    session: date,
    spot: float,
    rows: list[dict[str, str]],
) -> tuple[str, float, str, int] | None:
    eligible = [
        row
        for row in rows
        if row["index"] in INDEXES
        and row["option_type"] == "CE"
        and row.get("expiry")
        and date.fromisoformat(row["expiry"][:10]) >= session
        and row.get("strike")
    ]
    if not eligible:
        return None
    expiry = min(row["expiry"][:10] for row in eligible)
    calls = [row for row in eligible if row["expiry"][:10] == expiry]
    strikes = sorted({float(row["strike"]) for row in calls})
    strike = min(strikes, key=lambda candidate: (abs(candidate - spot), candidate))
    contract_rows = [
        row
        for row in calls
        if float(row["strike"]) == strike
    ]
    first = contract_rows[0]
    symbol = first["symbol"]
    lot_size = int(float(first.get("lot_size") or 0))
    if lot_size <= 0:
        return None
    return expiry, strike, symbol, lot_size


def _trade_record(
    session: date,
    index: str,
    expiry: str,
    strike: float,
    symbol: str,
    trade: GammaTrade,
) -> dict[str, object]:
    return {
        "session_date": session.isoformat(),
        "index": index,
        "expiry": expiry,
        "strike": f"{strike:g}",
        "option_symbol": symbol,
        "signal_timestamp": trade.signal_timestamp.strftime("%Y-%m-%d %H:%M:%S"),
        "entry_timestamp": trade.entry_timestamp.strftime("%Y-%m-%d %H:%M:%S"),
        "exit_timestamp": trade.exit_timestamp.strftime("%Y-%m-%d %H:%M:%S"),
        "option_entry": f"{trade.option_entry:.2f}",
        "option_exit": f"{trade.option_exit:.2f}",
        "stop": f"{trade.stop:.2f}",
        "target": f"{trade.target:.2f}",
        "lot_size": trade.lot_size,
        "lots": trade.lots,
        "entry_notional_inr": (
            f"{trade.option_entry * trade.lot_size * trade.lots:.2f}"
        ),
        "gross_pnl_inr": f"{trade.pnl_inr:.2f}",
        "exit_reason": trade.exit_reason,
    }


def _index_session(
    session: date,
    index: str,
    source_file: Path,
    complete_session: bool,
    rows: list[dict[str, str]],
    budget_inr: float,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    coverage: dict[str, object] = {
        "session_date": session.isoformat(),
        "index": index,
        "source_file": source_file.name,
        "complete_session": int(complete_session),
        "expiry": "",
        "strike": "",
        "option_symbol": "",
        "paired_bars": 0,
        "entry_signals": 0,
        "trades": 0,
        "status": "",
    }
    if not literal_expiry_window(datetime.combine(session, time(12))):
        coverage["status"] = "WEEKDAY_FILTERED"
        return coverage, []

    spot = _session_spot(rows, index, session)
    if spot is None:
        coverage["status"] = "INDEX_SPOT_MISSING"
        return coverage, []

    index_rows = [
        row
        for row in rows
        if row["index"] == index
        and row["option_type"] == "CE"
        and _is_market_bar(row, session)
    ]
    selected = _select_atm_call(session, spot, index_rows)
    if selected is None:
        coverage["status"] = "NO_ELIGIBLE_ATM_CALL"
        return coverage, []
    expiry, strike, symbol, lot_size = selected
    coverage.update({
        "expiry": expiry,
        "strike": f"{strike:g}",
        "option_symbol": symbol,
    })

    option_rows = [
        row
        for row in index_rows
        if row["symbol"] == symbol
    ]
    if not option_rows:
        coverage["status"] = "OPTION_CANDLES_MISSING"
        return coverage, []
    signals = calculate_signal_bars(option_rows)
    coverage["paired_bars"] = len(signals)
    coverage["entry_signals"] = sum(bar.long_condition for bar in signals)

    option_last_time = max(bar.timestamp for bar in signals)
    option_session_complete = (
        complete_session
        and option_last_time >= datetime.combine(session, time(15, 29))
    )
    simulated_trades = simulate_option_day(
        signals,
        lot_size=lot_size,
        cash_budget_inr=budget_inr,
        complete_session=option_session_complete,
    )
    records = [
        _trade_record(session, index, expiry, strike, symbol, trade)
        for trade in simulated_trades
    ]
    coverage["trades"] = len(records)
    coverage["status"] = "READY" if records else "READY_NO_TRADES"
    return coverage, records


def _summary_rows(
    sessions: list[tuple[date, Path, bool]],
    coverage: list[dict[str, object]],
    trades: list[dict[str, object]],
) -> list[dict[str, object]]:
    complete_by_month: dict[str, list[bool]] = defaultdict(list)
    for session, _, complete in sessions:
        complete_by_month[session.strftime("%Y-%m")].append(complete)
    coverage_by_month: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in coverage:
        coverage_by_month[str(row["session_date"])[:7]].append(row)
    trades_by_month: dict[str, list[dict[str, object]]] = defaultdict(list)
    for trade in trades:
        trades_by_month[str(trade["session_date"])[:7]].append(trade)

    result = []
    for month in sorted(complete_by_month):
        month_trades = trades_by_month.get(month, [])
        closed = [
            row for row in month_trades
            if row["exit_reason"] != "DATA_END_LAST_MARK"
        ]
        marked = [
            row for row in month_trades
            if row["exit_reason"] == "DATA_END_LAST_MARK"
        ]
        pnl = [float(row["gross_pnl_inr"]) for row in closed]
        marked_pnl = sum(float(row["gross_pnl_inr"]) for row in marked)
        wins = sum(value > 0 for value in pnl)
        losses = sum(value < 0 for value in pnl)
        flags = complete_by_month[month]
        result.append({
            "period": month,
            "sessions": len(flags),
            "complete_sessions": sum(flags),
            "partial_sessions": len(flags) - sum(flags),
            "eligible_index_sessions": sum(
                row["status"] in ("READY", "READY_NO_TRADES")
                for row in coverage_by_month.get(month, [])
            ),
            "closed_trades": len(closed),
            "marked_positions": len(marked),
            "wins": wins,
            "losses": losses,
            "breakeven": len(pnl) - wins - losses,
            "gross_pnl_inr": f"{sum(pnl):.2f}",
            "marked_pnl_inr": f"{marked_pnl:.2f}",
            "win_rate_pct": (
                f"{100 * wins / len(pnl):.2f}" if pnl else "0.00"
            ),
        })

    closed = [
        row for row in trades
        if row["exit_reason"] != "DATA_END_LAST_MARK"
    ]
    marked = [
        row for row in trades
        if row["exit_reason"] == "DATA_END_LAST_MARK"
    ]
    pnl = [float(row["gross_pnl_inr"]) for row in closed]
    marked_pnl = sum(float(row["gross_pnl_inr"]) for row in marked)
    wins = sum(value > 0 for value in pnl)
    losses = sum(value < 0 for value in pnl)
    result.append({
        "period": "TOTAL",
        "sessions": len(sessions),
        "complete_sessions": sum(complete for _, _, complete in sessions),
        "partial_sessions": sum(not complete for _, _, complete in sessions),
        "eligible_index_sessions": sum(
            row["status"] in ("READY", "READY_NO_TRADES")
            for row in coverage
        ),
        "closed_trades": len(closed),
        "marked_positions": len(marked),
        "wins": wins,
        "losses": losses,
        "breakeven": len(pnl) - wins - losses,
        "gross_pnl_inr": f"{sum(pnl):.2f}",
        "marked_pnl_inr": f"{marked_pnl:.2f}",
        "win_rate_pct": (
            f"{100 * wins / len(pnl):.2f}" if pnl else "0.00"
        ),
    })
    return result


def replay(
    candle_dir: Path,
    output_dir: Path,
    budget_inr: float = DEFAULT_CASH_BUDGET_INR,
) -> tuple[Path, Path, Path]:
    sessions = discover_session_files(candle_dir)
    if not sessions:
        raise FileNotFoundError(
            f"No session candle CSVs found in {candle_dir}"
        )
    if budget_inr <= 0:
        raise ValueError("budget_inr must be positive")

    lot_size_lookup = _lot_size_maps(DEFAULT_INSTRUMENT_MASTER)
    coverage: list[dict[str, object]] = []
    trades: list[dict[str, object]] = []
    for session, source_file, complete in sessions:
        rows = _read_rows(source_file, lot_size_lookup)
        for index in INDEXES:
            row, index_trades = _index_session(
                session,
                index,
                source_file,
                complete,
                rows,
                budget_inr,
            )
            coverage.append(row)
            trades.extend(index_trades)
        eligible_count = sum(
            row["session_date"] == session.isoformat()
            and row["status"] in ("READY", "READY_NO_TRADES")
            for row in coverage
        )
        trade_count = sum(
            row["session_date"] == session.isoformat()
            for row in trades
        )
        print(
            f"{session} {'complete' if complete else 'partial'}: "
            f"{eligible_count} index session(s) eligible; "
            f"{trade_count} trade(s)",
            flush=True,
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    trades_path = output_dir / "gamma_blast_backtest_trades.csv"
    summary_path = output_dir / "gamma_blast_backtest_summary.csv"
    coverage_path = output_dir / "gamma_blast_backtest_coverage.csv"
    outputs = (
        (trades_path, TRADE_FIELDS, trades),
        (summary_path, SUMMARY_FIELDS, _summary_rows(sessions, coverage, trades)),
        (coverage_path, COVERAGE_FIELDS, coverage),
    )
    for output_path, fields, records in outputs:
        with output_path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            writer.writerows(records)
    return trades_path, summary_path, coverage_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Replay Gamma Blast on archived 1-minute ATM call candles. "
            "P&L is gross and excludes trading costs."
        )
    )
    parser.add_argument("--candle-dir", type=Path, default=DEFAULT_CANDLE_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--budget-inr",
        type=float,
        default=DEFAULT_CASH_BUDGET_INR,
        help="Maximum premium budget for each entry (default: 10000)",
    )
    args = parser.parse_args()
    paths = replay(args.candle_dir, args.output_dir, args.budget_inr)
    for path in paths:
        print(f"Output: {path}")


if __name__ == "__main__":
    main()
