"""Replay available 1-minute Kite candles through the RexJesus paper engine."""

import argparse
import csv
from collections import defaultdict
from datetime import date, datetime
from pathlib import Path
import re

from rexjesusstratergy import (
    EntrySignal,
    RexJesusEngine,
    TradeExit,
    aggregate_three_minute_bars,
)


PROJECT_DIR = Path(__file__).resolve().parent
WORKSPACE_DIR = PROJECT_DIR.parent
DEFAULT_CANDLE_DIR = WORKSPACE_DIR / "data" / "candles"
DEFAULT_INSTRUMENT_MASTER = WORKSPACE_DIR / "data" / "kite_instruments.csv"
DEFAULT_OUTPUT_DIR = PROJECT_DIR / "data"
SESSION_FILE_PATTERN = re.compile(
    r"^(?:market_day|today)_1minute_(\d{8})\.csv$"
)

TRADE_FIELDS = (
    "entry_timestamp",
    "exit_timestamp",
    "index",
    "side",
    "option_symbol",
    "option_entry",
    "option_exit",
    "option_mark_timestamp",
    "lots",
    "lot_size",
    "gross_pnl_inr",
    "exit_reason",
)
SUMMARY_FIELDS = (
    "period",
    "sessions",
    "complete_sessions",
    "partial_sessions",
    "trades",
    "wins",
    "losses",
    "breakeven",
    "gross_pnl_inr",
    "win_rate_pct",
)


def _session_date(path: Path) -> date | None:
    match = SESSION_FILE_PATTERN.match(path.name)
    if match is None:
        return None
    try:
        return datetime.strptime(match.group(1), "%Y%m%d").date()
    except ValueError:
        return None


def _file_coverage(path: Path) -> tuple[str | None, str | None]:
    latest_index = None
    latest_option = None
    with path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        if not reader.fieldnames or not {
            "timestamp", "option_type",
        }.issubset(reader.fieldnames):
            raise ValueError(f"Unsupported candle CSV schema: {path}")
        for row in reader:
            timestamp = row["timestamp"]
            if row["option_type"] == "INDEX":
                latest_index = max(latest_index or timestamp, timestamp)
            else:
                latest_option = max(latest_option or timestamp, timestamp)
    return latest_index, latest_option


def discover_session_files(
    candle_dir: Path,
) -> list[tuple[date, Path, bool]]:
    selected: dict[date, tuple[Path, str, str, int]] = {}
    for path in candle_dir.glob("*.csv"):
        session = _session_date(path)
        if session is None:
            continue
        latest_index, latest_option = _file_coverage(path)
        if latest_index is None or latest_option is None:
            continue
        priority = 1 if path.name.startswith("market_day_") else 0
        previous = selected.get(session)
        candidate = (path, latest_index, latest_option, priority)
        if previous is None or (
            latest_index,
            latest_option,
            priority,
        ) > (
            previous[1],
            previous[2],
            previous[3],
        ):
            selected[session] = candidate
    return [
        (
            session,
            values[0],
            values[1] >= f"{session.isoformat()} 15:29:00",
        )
        for session, values in sorted(selected.items())
    ]


def _lot_size_maps(
    instrument_master: Path,
) -> tuple[dict[str, int], dict[tuple[str, str], set[int]], dict[str, set[int]]]:
    by_symbol: dict[str, int] = {}
    by_expiry: dict[tuple[str, str], set[int]] = defaultdict(set)
    by_index: dict[str, set[int]] = defaultdict(set)
    with instrument_master.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        required = {
            "tradingsymbol", "name", "expiry", "lot_size", "instrument_type",
        }
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError(f"Unsupported instrument master schema: {instrument_master}")
        for row in reader:
            if (
                row["name"] not in ("NIFTY", "SENSEX")
                or row["instrument_type"] not in ("CE", "PE")
                or not row["lot_size"]
            ):
                continue
            lot_size = int(float(row["lot_size"]))
            by_symbol[row["tradingsymbol"]] = lot_size
            expiry = row["expiry"][:10]
            by_expiry[(row["name"], expiry)].add(lot_size)
            by_index[row["name"]].add(lot_size)
    if not by_symbol:
        raise ValueError(f"No option lot sizes found in {instrument_master}")
    return by_symbol, by_expiry, by_index


def _historical_lot_size(
    row: dict[str, str],
    lookup: tuple[
        dict[str, int],
        dict[tuple[str, str], set[int]],
        dict[str, set[int]],
    ],
) -> int:
    by_symbol, by_expiry, by_index = lookup
    symbol = row["symbol"]
    if symbol in by_symbol:
        return by_symbol[symbol]
    index = row["index"]
    expiry = row["expiry"][:10]
    exact_expiry_sizes = by_expiry.get((index, expiry), set())
    if len(exact_expiry_sizes) == 1:
        return next(iter(exact_expiry_sizes))
    month_sizes = {
        size
        for (underlying, expiry_date), sizes in by_expiry.items()
        if underlying == index and expiry_date[:7] == expiry[:7]
        for size in sizes
    }
    if len(month_sizes) == 1:
        return next(iter(month_sizes))
    index_sizes = by_index.get(index, set())
    if len(index_sizes) == 1:
        return next(iter(index_sizes))
    raise ValueError(
        f"Cannot determine lot size for {symbol} ({index}, expiry {expiry})"
    )


def _read_rows(
    path: Path,
    lot_size_lookup: tuple[
        dict[str, int],
        dict[tuple[str, str], set[int]],
        dict[str, set[int]],
    ],
) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        required = {
            "timestamp", "instrument_token", "index", "symbol", "expiry",
            "strike", "option_type", "open", "high", "low", "close",
            "volume",
        }
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError(f"Unsupported candle CSV schema: {path}")
        rows = []
        parsed_date = _session_date(path)
        if parsed_date is None:
            raise ValueError(f"Unable to parse session date from {path}")
        session_text = parsed_date.isoformat()
        for row in reader:
            if not row.get("timestamp", "").startswith(session_text):
                continue
            if row.get("option_type") != "INDEX" and not row.get("lot_size"):
                row["lot_size"] = str(_historical_lot_size(
                    row,
                    lot_size_lookup,
                ))
            rows.append(row)
        return rows


def _trade_record(
    position: EntrySignal,
    result: TradeExit,
    lots: int,
) -> dict[str, object]:
    return {
        "entry_timestamp": position.timestamp.strftime("%Y-%m-%d %H:%M:%S"),
        "exit_timestamp": result.timestamp.strftime("%Y-%m-%d %H:%M:%S"),
        "index": position.index,
        "side": position.side,
        "option_symbol": position.option_symbol,
        "option_entry": f"{position.option_entry:.2f}",
        "option_exit": f"{result.option_exit:.2f}",
        "option_mark_timestamp": (
            result.option_mark_timestamp.strftime("%Y-%m-%d %H:%M:%S")
        ),
        "lots": lots,
        "lot_size": position.lot_size,
        "gross_pnl_inr": f"{result.pnl_inr:.2f}",
        "exit_reason": result.reason,
    }


def _finish_open_position(
    engine: RexJesusEngine,
    session: date,
    lots: int,
) -> dict[str, object] | None:
    position = engine.trader.position
    if position is None:
        return None
    marks = [
        bar
        for bars in engine.option_history.values()
        for bar in bars
        if bar["symbol"] == position.option_symbol
        and str(bar["timestamp"]).startswith(session.isoformat())
    ]
    latest = max(marks, key=lambda bar: str(bar["timestamp"]), default=None)
    if latest is None:
        raise RuntimeError(
            f"No same-session option mark to close {position.option_symbol}"
        )
    mark_time = datetime.fromisoformat(str(latest["timestamp"]))
    result = engine.trader.close(
        mark_time,
        float(latest["close"]),
        "DATA_END_LAST_MARK",
        option_mark_timestamp=mark_time,
    )
    return _trade_record(position, result, lots)


def _summary_rows(
    sessions: list[tuple[date, Path, bool]],
    trades: list[dict[str, object]],
) -> list[dict[str, object]]:
    session_counts: dict[str, list[bool]] = defaultdict(list)
    for session, _, complete in sessions:
        session_counts[session.strftime("%Y-%m")].append(complete)
    by_period: dict[str, list[dict[str, object]]] = defaultdict(list)
    for trade in trades:
        by_period[str(trade["entry_timestamp"])[:7]].append(trade)

    periods = sorted(set(session_counts) | set(by_period))
    result = []
    for period in periods:
        period_trades = by_period.get(period, [])
        pnl_values = [float(trade["gross_pnl_inr"]) for trade in period_trades]
        wins = sum(pnl > 0 for pnl in pnl_values)
        losses = sum(pnl < 0 for pnl in pnl_values)
        session_status = session_counts.get(period, [])
        result.append({
            "period": period,
            "sessions": len(session_status),
            "complete_sessions": sum(session_status),
            "partial_sessions": len(session_status) - sum(session_status),
            "trades": len(pnl_values),
            "wins": wins,
            "losses": losses,
            "breakeven": len(pnl_values) - wins - losses,
            "gross_pnl_inr": f"{sum(pnl_values):.2f}",
            "win_rate_pct": (
                f"{100 * wins / len(pnl_values):.2f}"
                if pnl_values else "0.00"
            ),
        })

    all_pnl = [float(trade["gross_pnl_inr"]) for trade in trades]
    wins = sum(pnl > 0 for pnl in all_pnl)
    losses = sum(pnl < 0 for pnl in all_pnl)
    result.append({
        "period": "TOTAL",
        "sessions": len(sessions),
        "complete_sessions": sum(complete for _, _, complete in sessions),
        "partial_sessions": sum(not complete for _, _, complete in sessions),
        "trades": len(all_pnl),
        "wins": wins,
        "losses": losses,
        "breakeven": len(all_pnl) - wins - losses,
        "gross_pnl_inr": f"{sum(all_pnl):.2f}",
        "win_rate_pct": (
            f"{100 * wins / len(all_pnl):.2f}" if all_pnl else "0.00"
        ),
    })
    return result


def replay(
    candle_dir: Path,
    output_dir: Path,
    lots: int = 1,
) -> tuple[Path, Path]:
    sessions = discover_session_files(candle_dir)
    if not sessions:
        raise FileNotFoundError(
            f"No market_day_1minute_YYYYMMDD.csv or "
            f"today_1minute_YYYYMMDD.csv files in {candle_dir}"
        )

    engine = RexJesusEngine(lots=lots)
    trades: list[dict[str, object]] = []
    lot_size_lookup = _lot_size_maps(DEFAULT_INSTRUMENT_MASTER)
    for session, path, complete in sessions:
        rows = _read_rows(path, lot_size_lookup)
        grouped = defaultdict(list)
        for bar in aggregate_three_minute_bars(rows):
            grouped[str(bar["timestamp"])].append(bar)
        for timestamp_text, minute_bars in sorted(grouped.items()):
            timestamp = datetime.fromisoformat(timestamp_text)
            index_bars = [
                bar for bar in minute_bars if bar["option_type"] == "INDEX"
            ]
            option_bars = [
                bar for bar in minute_bars if bar["option_type"] != "INDEX"
            ]
            prior_position = engine.trader.position
            events = engine.process(
                timestamp,
                index_bars,
                option_bars,
                allow_trades=True,
            )
            for action, payload in events:
                if action == "ENTRY":
                    if not isinstance(payload, EntrySignal):
                        raise TypeError("Unexpected entry event payload")
                elif action == "EXIT":
                    if not isinstance(payload, TradeExit):
                        raise TypeError("Unexpected exit event payload")
                    if prior_position is None:
                        raise RuntimeError("Exit event has no prior position")
                    trades.append(_trade_record(
                        prior_position,
                        payload,
                        lots,
                    ))
        unclosed_trade = _finish_open_position(engine, session, lots)
        if unclosed_trade is not None:
            trades.append(unclosed_trade)
        status = "complete" if complete else "partial"
        print(
            f"{session} {status}: {path.name}; "
            f"{len(rows)} one-minute rows; "
            f"{sum(str(row['entry_timestamp']).startswith(session.isoformat()) for row in trades)} "
            "trade(s) opened in this session",
            flush=True,
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    trades_path = output_dir / "rexjesusstratergy_backtest_trades.csv"
    summary_path = output_dir / "rexjesusstratergy_backtest_summary.csv"
    with trades_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=TRADE_FIELDS)
        writer.writeheader()
        writer.writerows(trades)
    with summary_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(_summary_rows(sessions, trades))
    return trades_path, summary_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Replay RexJesus strategy on available daily Kite candle CSVs. "
            "Reported P&L is gross and excludes trading costs."
        )
    )
    parser.add_argument("--candle-dir", type=Path, default=DEFAULT_CANDLE_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--lots", type=int, choices=(1, 2), default=1)
    args = parser.parse_args()
    trades_path, summary_path = replay(
        args.candle_dir,
        args.output_dir,
        lots=args.lots,
    )
    print(f"Trades: {trades_path}")
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()
