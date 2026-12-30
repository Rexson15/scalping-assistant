"""Replay the slide-defined short combined-premium strategy on daily candles."""

import argparse
import csv
from datetime import date
from pathlib import Path
from typing import Any

from backtest_rexjesusstratergy import (
    DEFAULT_CANDLE_DIR,
    DEFAULT_INSTRUMENT_MASTER,
    DEFAULT_OUTPUT_DIR,
    _lot_size_maps,
    _read_rows,
    discover_session_files,
)
from kasliwal_strategy import (
    DAILY_LOSS_LIMIT_INR,
    ClosedTrade,
    add_supertrend,
    build_combined_bars,
    simulate_short_premium_day,
)


TRADE_FIELDS = (
    "session_date",
    "index",
    "expiry",
    "call_strike",
    "put_strike",
    "entry_timestamp",
    "exit_timestamp",
    "exit_mark_timestamp",
    "entry_combined_premium",
    "exit_combined_premium",
    "lot_size",
    "lots",
    "reentry",
    "gross_pnl_inr",
    "exit_reason",
)
COVERAGE_FIELDS = (
    "session_date",
    "index",
    "source_file",
    "complete_session",
    "selected_expiry",
    "call_strike",
    "put_strike",
    "paired_bars",
    "status",
)
SUMMARY_FIELDS = (
    "period",
    "sessions",
    "complete_sessions",
    "partial_sessions",
    "eligible_index_sessions",
    "daily_loss_stops",
    "trades",
    "marked_positions",
    "wins",
    "losses",
    "breakeven",
    "gross_pnl_inr",
    "marked_pnl_inr",
    "win_rate_pct",
)
OTM_STEPS = 5
MAX_CURRENT_WEEK_DAYS = 8


def _normalize_expiry(value: object) -> date | None:
    try:
        return date.fromisoformat(str(value)[:10])
    except ValueError:
        return None


def _select_expiry(
    session: date,
    options: list[dict[str, str]],
) -> tuple[str | None, str]:
    expiries = sorted({
        expiry
        for row in options
        if (expiry := _normalize_expiry(row.get("expiry"))) is not None
        and expiry >= session
    })
    if not expiries:
        return None, "NO_ELIGIBLE_EXPIRY"
    if expiries[0] == session:
        next_expiry = next(
            (expiry for expiry in expiries if expiry > session),
            None,
        )
        if next_expiry is None:
            return None, "EXPIRY_DAY_NEXT_WEEK_DATA_MISSING"
        expiry = next_expiry
    else:
        expiry = expiries[0]
    if (expiry - session).days > MAX_CURRENT_WEEK_DAYS:
        return None, "AVAILABLE_EXPIRY_MORE_THAN_8_DAYS_AWAY"
    return expiry.isoformat(), "OK"


def _select_otm5_strikes(
    spot: float,
    options: list[dict[str, str]],
    expiry: str,
) -> tuple[float, float] | None:
    types_by_strike: dict[float, set[str]] = {}
    for row in options:
        if row["expiry"][:10] != expiry:
            continue
        strike = float(row["strike"])
        types_by_strike.setdefault(strike, set()).add(row["option_type"])
    strikes = sorted(
        strike
        for strike, kinds in types_by_strike.items()
        if {"CE", "PE"}.issubset(kinds)
    )
    if not strikes:
        return None
    atm_index = min(range(len(strikes)), key=lambda index: abs(strikes[index] - spot))
    call_index = atm_index + OTM_STEPS
    put_index = atm_index - OTM_STEPS
    if call_index >= len(strikes) or put_index < 0:
        return None
    return strikes[call_index], strikes[put_index]


def _index_rows(
    rows: list[dict[str, str]],
    index: str,
) -> list[dict[str, str]]:
    return [
        row for row in rows
        if row["index"] == index and row["option_type"] == "INDEX"
    ]


def _prepare_index(
    session: date,
    index: str,
    rows: list[dict[str, str]],
) -> tuple[
    list[Any] | None,
    tuple[str, float, float, int] | None,
    str,
]:
    index_options = [
        row
        for row in rows
        if row["index"] == index and row["option_type"] in ("CE", "PE")
    ]
    expiry, expiry_status = _select_expiry(session, index_options)
    if expiry is None:
        return None, None, expiry_status

    spot_at_selection = next(
        (
            float(row["close"])
            for row in _index_rows(rows, index)
            if row["timestamp"].endswith("09:29:00")
        ),
        None,
    )
    if spot_at_selection is None:
        return None, None, "SPOT_BAR_AT_09:29_MISSING"

    strikes = _select_otm5_strikes(spot_at_selection, index_options, expiry)
    if strikes is None:
        return None, None, "OTM5_STRIKES_NOT_AVAILABLE"
    call_strike, put_strike = strikes
    selected = [
        row
        for row in index_options
        if row["expiry"][:10] == expiry
        and (
            (row["option_type"] == "CE" and float(row["strike"]) == call_strike)
            or (row["option_type"] == "PE" and float(row["strike"]) == put_strike)
        )
    ]
    call_rows = [row for row in selected if row["option_type"] == "CE"]
    put_rows = [row for row in selected if row["option_type"] == "PE"]
    lot_sizes = {
        int(row["lot_size"])
        for row in selected
        if row.get("lot_size")
    }
    if len(lot_sizes) != 1:
        return None, None, "OPTION_LOT_SIZE_MISSING_OR_INCONSISTENT"
    combined = add_supertrend(
        build_combined_bars(call_rows, put_rows)
    )
    if not any(
        bar.timestamp.time().strftime("%H:%M:%S") == "09:30:00"
        for bar in combined
    ):
        return None, None, "PAIRED_OPTION_BAR_AT_09:30_MISSING"
    return (
        combined,
        (expiry, call_strike, put_strike, next(iter(lot_sizes))),
        "READY",
    )


def _trade_row(trade: ClosedTrade, session: date, lots: int) -> dict[str, object]:
    position = trade.position
    return {
        "session_date": session.isoformat(),
        "index": position.index,
        "expiry": position.expiry,
        "call_strike": position.call_strike,
        "put_strike": position.put_strike,
        "entry_timestamp": position.entry_timestamp.strftime(
            "%Y-%m-%d %H:%M:%S"
        ),
        "exit_timestamp": trade.exit_timestamp.strftime(
            "%Y-%m-%d %H:%M:%S"
        ),
        "exit_mark_timestamp": trade.exit_mark_timestamp.strftime(
            "%Y-%m-%d %H:%M:%S"
        ),
        "entry_combined_premium": f"{position.entry_premium:.2f}",
        "exit_combined_premium": f"{trade.exit_premium:.2f}",
        "lot_size": position.lot_size,
        "lots": lots,
        "reentry": int(position.reentry),
        "gross_pnl_inr": f"{trade.pnl_inr:.2f}",
        "exit_reason": trade.exit_reason,
    }


def _summary(
    sessions: list[tuple[date, Path, bool]],
    coverage: list[dict[str, object]],
    trades: list[dict[str, object]],
    daily_stops: dict[date, bool],
) -> list[dict[str, object]]:
    complete_by_month: dict[str, list[bool]] = {}
    for session, _, complete in sessions:
        complete_by_month.setdefault(session.strftime("%Y-%m"), []).append(complete)
    trades_by_month: dict[str, list[dict[str, object]]] = {}
    for trade in trades:
        month = str(trade["session_date"])[:7]
        trades_by_month.setdefault(month, []).append(trade)
    coverage_by_month: dict[str, list[dict[str, object]]] = {}
    for item in coverage:
        month = str(item["session_date"])[:7]
        coverage_by_month.setdefault(month, []).append(item)

    rows = []
    for month in sorted(complete_by_month):
        month_trades = trades_by_month.get(month, [])
        closed_trades = [
            trade
            for trade in month_trades
            if trade["exit_reason"] != "DATA_END_LAST_MARK"
        ]
        marked = [
            trade
            for trade in month_trades
            if trade["exit_reason"] == "DATA_END_LAST_MARK"
        ]
        pnl = [float(trade["gross_pnl_inr"]) for trade in closed_trades]
        marked_pnl = sum(float(trade["gross_pnl_inr"]) for trade in marked)
        wins = sum(value > 0 for value in pnl)
        losses = sum(value < 0 for value in pnl)
        month_sessions = [
            session for session, _, _ in sessions
            if session.strftime("%Y-%m") == month
        ]
        rows.append({
            "period": month,
            "sessions": len(complete_by_month[month]),
            "complete_sessions": sum(complete_by_month[month]),
            "partial_sessions": (
                len(complete_by_month[month]) - sum(complete_by_month[month])
            ),
            "eligible_index_sessions": sum(
                item["status"] == "READY"
                for item in coverage_by_month.get(month, [])
            ),
            "daily_loss_stops": sum(
                daily_stops.get(session, False) for session in month_sessions
            ),
            "trades": len(closed_trades),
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

    closed_trades = [
        trade for trade in trades
        if trade["exit_reason"] != "DATA_END_LAST_MARK"
    ]
    marked = [
        trade for trade in trades
        if trade["exit_reason"] == "DATA_END_LAST_MARK"
    ]
    pnl = [float(trade["gross_pnl_inr"]) for trade in closed_trades]
    marked_pnl = sum(float(trade["gross_pnl_inr"]) for trade in marked)
    wins = sum(value > 0 for value in pnl)
    losses = sum(value < 0 for value in pnl)
    rows.append({
        "period": "TOTAL",
        "sessions": len(sessions),
        "complete_sessions": sum(complete for _, _, complete in sessions),
        "partial_sessions": sum(not complete for _, _, complete in sessions),
        "eligible_index_sessions": sum(
            item["status"] == "READY" for item in coverage
        ),
        "daily_loss_stops": sum(daily_stops.values()),
        "trades": len(closed_trades),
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
    return rows


def replay(
    candle_dir: Path,
    output_dir: Path,
    *,
    lots: int = 1,
) -> tuple[Path, Path, Path]:
    sessions = discover_session_files(candle_dir)
    if not sessions:
        raise FileNotFoundError(f"No daily candle CSVs found in {candle_dir}")
    lot_size_lookup = _lot_size_maps(DEFAULT_INSTRUMENT_MASTER)
    trades: list[dict[str, object]] = []
    coverage: list[dict[str, object]] = []
    daily_stops: dict[date, bool] = {}

    for session, path, complete in sessions:
        rows = _read_rows(path, lot_size_lookup)
        bars_by_index = {}
        contract_info = {}
        for index in ("NIFTY", "SENSEX"):
            bars, contract, status = _prepare_index(session, index, rows)
            if bars is not None and contract is not None:
                bars_by_index[index] = bars
                contract_info[index] = contract
            coverage.append({
                "session_date": session.isoformat(),
                "index": index,
                "source_file": path.name,
                "complete_session": int(complete),
                "selected_expiry": contract[0] if contract else "",
                "call_strike": contract[1] if contract else "",
                "put_strike": contract[2] if contract else "",
                "paired_bars": len(bars) if bars is not None else 0,
                "status": status,
            })

        day_trades, _, daily_stops[session] = simulate_short_premium_day(
            bars_by_index,
            contract_info,
            lots=lots,
            daily_loss_limit_inr=DAILY_LOSS_LIMIT_INR,
        )
        trades.extend(_trade_row(trade, session, lots) for trade in day_trades)
        ready = sum(item["status"] == "READY" for item in coverage[-2:])
        print(
            f"{session} {'complete' if complete else 'partial'}: "
            f"{ready}/2 indices eligible; {len(day_trades)} closed trade(s); "
            f"daily loss stop={daily_stops[session]}",
            flush=True,
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    trades_path = output_dir / "kasliwal_backtest_trades.csv"
    summary_path = output_dir / "kasliwal_backtest_summary.csv"
    coverage_path = output_dir / "kasliwal_backtest_coverage.csv"
    for output_path, fields, records in (
        (trades_path, TRADE_FIELDS, trades),
        (summary_path, SUMMARY_FIELDS, _summary(
            sessions,
            coverage,
            trades,
            daily_stops,
        )),
        (coverage_path, COVERAGE_FIELDS, coverage),
    ):
        with output_path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            writer.writerows(records)
    return trades_path, summary_path, coverage_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Offline one-minute replay of the slide-defined Kasliwal "
            "combined-premium short strategy. Gross P&L excludes fees."
        )
    )
    parser.add_argument("--candle-dir", type=Path, default=DEFAULT_CANDLE_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--lots", type=int, default=1, choices=(1, 2))
    args = parser.parse_args()
    paths = replay(args.candle_dir, args.output_dir, lots=args.lots)
    for path in paths:
        print(f"Output: {path}")


if __name__ == "__main__":
    main()
