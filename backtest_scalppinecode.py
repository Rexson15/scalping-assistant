"""Replay the Scalppinecode EMA/RSI/MACD options method on local candles."""

from __future__ import annotations

import csv
from collections import defaultdict
from datetime import date, datetime, time
from pathlib import Path

from scalppinecode import (
    CAPITAL_INR,
    LOT_SIZES,
    SESSION_CLOSE,
    SESSION_OPEN,
    STOP_FRACTION,
    Signal,
    estimate_round_trip_costs,
    resample_index_bars,
    resolve_exit,
    signals_from_timeframe_bars,
    size_position,
)


BASE_DIR = Path(__file__).resolve().parent
CANDLE_DIR = BASE_DIR / "data" / "candles"
REPORT_DIR = BASE_DIR / "data" / "reports"
TIMEFRAMES = {"5m": 5, "15m": 15, "1h": 60}
INDEX_NAMES = ("NIFTY", "SENSEX")
SOURCE_PRIORITY = {
    "historical_1minute_": 0,
    "today_1minute_": 1,
    "market_day_1minute_": 2,
}


def _session_files() -> dict[date, Path]:
    candidates: dict[date, list[Path]] = defaultdict(list)
    for prefix in SOURCE_PRIORITY:
        for path in CANDLE_DIR.glob(f"{prefix}2026*.csv"):
            date_text = path.stem[-8:]
            if not (date_text.startswith("202611") or date_text.startswith("202612")):
                continue
            try:
                session_date = datetime.strptime(date_text, "%Y%m%d").date()
            except ValueError:
                continue
            candidates[session_date].append(path)

    selected: dict[date, Path] = {}
    for session_date, paths in candidates.items():
        scored = [
            (_file_coverage(path, session_date), _priority(path), path)
            for path in paths
        ]
        selected[session_date] = max(scored, key=lambda row: (row[0], row[1]))[2]
    return dict(sorted(selected.items()))


def _priority(path: Path) -> int:
    return next(
        (
            priority
            for prefix, priority in SOURCE_PRIORITY.items()
            if path.name.startswith(prefix)
        ),
        0,
    )


def _file_coverage(path: Path, session_date: date) -> int:
    timestamps: dict[str, set[str]] = defaultdict(set)
    with path.open("r", newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            if row.get("partial") == "1":
                continue
            try:
                timestamp = datetime.fromisoformat(row["timestamp"])
            except (KeyError, ValueError):
                continue
            if (
                timestamp.date() == session_date
                and SESSION_OPEN <= timestamp.time() < SESSION_CLOSE
                and row.get("option_type") == "INDEX"
            ):
                timestamps[row.get("index", "")].add(row["timestamp"])
    return sum(len(values) for values in timestamps.values())


def _read_session(path: Path, session_date: date):
    index_bars: dict[str, dict[str, dict[str, str]]] = defaultdict(dict)
    option_bars: dict[str, dict[str, dict[str, str]]] = defaultdict(dict)
    option_metadata: dict[str, dict[str, str]] = {}
    with path.open("r", newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            if row.get("partial") == "1":
                continue
            try:
                timestamp = datetime.fromisoformat(row["timestamp"])
            except (KeyError, ValueError):
                continue
            if (
                timestamp.date() != session_date
                or not SESSION_OPEN <= timestamp.time() < SESSION_CLOSE
                or row.get("index") not in INDEX_NAMES
            ):
                continue
            token = row.get("instrument_token", "")
            if row.get("option_type") == "INDEX":
                index_bars[row["index"]][row["timestamp"]] = row
            elif token and row.get("option_type") in {"CE", "PE"}:
                option_bars[token][row["timestamp"]] = row
                option_metadata[token] = row

    sorted_index = {
        name: sorted(bars.values(), key=lambda row: row["timestamp"])
        for name, bars in index_bars.items()
    }
    sorted_options = {
        token: dict(sorted(bars.items()))
        for token, bars in option_bars.items()
    }
    return sorted_index, sorted_options, option_metadata


def _choose_atm_contract(
    index_name: str,
    option_type: str,
    signal: Signal,
    session_date: date,
    option_bars: dict[str, dict[str, dict[str, str]]],
    option_metadata: dict[str, dict[str, str]],
) -> tuple[str, dict[str, str]] | None:
    candidates = []
    for token, bars in option_bars.items():
        row = bars.get(signal.timestamp.isoformat(sep=" "))
        metadata = option_metadata[token]
        if (
            row is None
            or metadata.get("index") != index_name
            or metadata.get("option_type") != option_type
        ):
            continue
        try:
            expiry = date.fromisoformat(metadata["expiry"])
            strike = float(metadata["strike"])
            open_price = float(row["open"])
            if expiry < session_date or strike <= 0 or open_price <= 0:
                continue
        except (KeyError, ValueError):
            continue
        candidates.append((
            abs(strike - signal.spot_close),
            expiry,
            token,
            row,
        ))
    if not candidates:
        return None
    _, _, token, row = min(candidates, key=lambda item: (item[0], item[1], item[2]))
    return token, row


def _trade_signal(
    index_name: str,
    timeframe: str,
    signal: Signal,
    session_date: date,
    option_bars: dict[str, dict[str, dict[str, str]]],
    option_metadata: dict[str, dict[str, str]],
) -> tuple[dict[str, object] | None, str | None]:
    option_type = "CE" if signal.direction == "bullish" else "PE"
    selected = _choose_atm_contract(
        index_name,
        option_type,
        signal,
        session_date,
        option_bars,
        option_metadata,
    )
    if selected is None:
        return None, "no_atm_option_bar_at_entry"
    token, entry_bar = selected
    entry_price = float(entry_bar["open"])
    lots, quantity = size_position(index_name, entry_price, CAPITAL_INR)
    if lots == 0:
        return None, "one_lot_exceeds_risk_or_capital_limit"

    exit_reason = "DATA_CUTOFF"
    exit_price = float(entry_bar["close"])
    exit_timestamp = signal.timestamp
    last_option_time = datetime.fromisoformat(
        next(reversed(option_bars[token]))
    )
    if last_option_time.time() >= time(15, 29):
        exit_reason = "SESSION_CLOSE"
    for timestamp_text, bar in option_bars[token].items():
        timestamp = datetime.fromisoformat(timestamp_text)
        if timestamp < signal.timestamp:
            continue
        outcome = resolve_exit(entry_price, bar)
        if outcome is not None:
            exit_reason, exit_price = outcome
            exit_timestamp = timestamp
            break
        exit_price = float(bar["close"])
        exit_timestamp = timestamp

    gross = (exit_price - entry_price) * quantity
    costs = estimate_round_trip_costs(
        index_name,
        entry_price,
        exit_price,
        quantity,
    )
    metadata = option_metadata[token]
    expected_stop_risk = (
        entry_price * STOP_FRACTION * quantity
        + estimate_round_trip_costs(
            index_name,
            entry_price,
            entry_price * (1 - STOP_FRACTION),
            quantity,
        )
    )
    return {
        "Date": session_date.isoformat(),
        "Index": index_name,
        "Timeframe": timeframe,
        "SignalTime": signal.timestamp.isoformat(sep=" "),
        "EntryTime": signal.timestamp.isoformat(sep=" "),
        "ExitTime": exit_timestamp.isoformat(sep=" "),
        "Direction": signal.direction,
        "Contract": metadata.get("symbol", ""),
        "Expiry": metadata.get("expiry", ""),
        "Strike": metadata.get("strike", ""),
        "OptionType": option_type,
        "EntryPrice": f"{entry_price:.2f}",
        "ExitPrice": f"{exit_price:.2f}",
        "ExitReason": exit_reason,
        "PnlStatus": (
            "MARK_TO_MARKET"
            if exit_reason == "DATA_CUTOFF"
            else "REALIZED"
        ),
        "Lots": lots,
        "Quantity": quantity,
        "RiskBudgetINR": f"{CAPITAL_INR * 0.01:.2f}",
        "ExpectedStopRiskINR": f"{expected_stop_risk:.2f}",
        "GrossINR": f"{gross:.2f}",
        "EstimatedCostsINR": f"{costs:.2f}",
        "EstimatedNetINR": f"{gross - costs:.2f}",
    }, None


def run_backtest():
    sessions = _session_files()
    if not sessions:
        raise FileNotFoundError("No November/December 2026 candle files found")

    loaded = {}
    index_history: dict[str, list[dict[str, str]]] = defaultdict(list)
    for session_date, source in sessions.items():
        index_bars, option_bars, metadata = _read_session(source, session_date)
        loaded[session_date] = (index_bars, option_bars, metadata, source)
        for index_name, bars in index_bars.items():
            index_history[index_name].extend(bars)

    signals: dict[tuple[str, str], list[Signal]] = {}
    for index_name, bars in index_history.items():
        for timeframe, interval in TIMEFRAMES.items():
            candles = resample_index_bars(bars, interval)
            signals[(index_name, timeframe)] = signals_from_timeframe_bars(candles)

    trade_rows: list[dict[str, object]] = []
    coverage_rows: list[dict[str, object]] = []
    for session_date, (indices, options, metadata, source) in loaded.items():
        for index_name in INDEX_NAMES:
            index_session = indices.get(index_name, [])
            index_times = {
                datetime.fromisoformat(bar["timestamp"])
                for bar in index_session
            }
            option_count = sum(
                1
                for row in metadata.values()
                if row.get("index") == index_name
            )
            for timeframe in TIMEFRAMES:
                day_signals = [
                    signal
                    for signal in signals.get((index_name, timeframe), [])
                    if signal.timestamp.date() == session_date
                ]
                day_signals.sort(key=lambda signal: signal.timestamp)
                session_trades: list[dict[str, object]] = []
                skipped = 0
                last_exit = datetime.min
                for signal in day_signals:
                    if signal.timestamp <= last_exit:
                        skipped += 1
                        continue
                    trade, _ = _trade_signal(
                        index_name,
                        timeframe,
                        signal,
                        session_date,
                        options,
                        metadata,
                    )
                    if trade is None:
                        skipped += 1
                        continue
                    session_trades.append(trade)
                    last_exit = datetime.fromisoformat(str(trade["ExitTime"]))
                trade_rows.extend(session_trades)
                last_index_time = max(index_times) if index_times else None
                coverage_rows.append({
                    "Date": session_date.isoformat(),
                    "Source": source.name,
                    "Index": index_name,
                    "Timeframe": timeframe,
                    "IndexBars": len(index_session),
                    "OptionContracts": option_count,
                    "LastIndexBar": (
                        last_index_time.isoformat(sep=" ")
                        if last_index_time else ""
                    ),
                    "PartialSession": bool(
                        last_index_time
                        and last_index_time.time() < time(15, 29)
                    ),
                    "Signals": len(day_signals),
                    "Trades": len(session_trades),
                    "SkippedSignals": skipped,
                })

    summary_rows = _summarize(trade_rows, coverage_rows)
    return trade_rows, summary_rows, coverage_rows


def _summarize(trades, coverage):
    group_keys = set()
    for row in coverage:
        month = row["Date"][:7]
        group_keys.add((month, row["Timeframe"], row["Index"]))
        group_keys.add((month, row["Timeframe"], "ALL"))
        group_keys.add(("ALL", row["Timeframe"], row["Index"]))
        group_keys.add(("ALL", row["Timeframe"], "ALL"))

    rows = []
    for month, timeframe, index_name in sorted(group_keys):
        matching_coverage = [
            row for row in coverage
            if row["Timeframe"] == timeframe
            and (month == "ALL" or row["Date"].startswith(month))
            and (index_name == "ALL" or row["Index"] == index_name)
        ]
        matching_trades = [
            row for row in trades
            if (month == "ALL" or str(row["Date"]).startswith(month))
            and row["Timeframe"] == timeframe
            and (index_name == "ALL" or row["Index"] == index_name)
        ]
        realized = [
            row for row in matching_trades if row["PnlStatus"] == "REALIZED"
        ]
        marked = [
            row for row in matching_trades if row["PnlStatus"] != "REALIZED"
        ]
        wins = sum(float(row["EstimatedNetINR"]) > 0 for row in realized)
        losses = sum(float(row["EstimatedNetINR"]) < 0 for row in realized)
        rows.append({
            "Month": month,
            "Timeframe": timeframe,
            "Index": index_name,
            "Sessions": len({row["Date"] for row in matching_coverage}),
            "Signals": sum(int(row["Signals"]) for row in matching_coverage),
            "Trades": len(matching_trades),
            "RealizedTrades": len(realized),
            "MarkedPositions": len(marked),
            "Wins": wins,
            "Losses": losses,
            "GrossINR": f"{sum(float(row['GrossINR']) for row in realized):.2f}",
            "EstimatedCostsINR": f"{sum(float(row['EstimatedCostsINR']) for row in realized):.2f}",
            "EstimatedNetINR": f"{sum(float(row['EstimatedNetINR']) for row in realized):.2f}",
            "CutoffMarkedNetINR": f"{sum(float(row['EstimatedNetINR']) for row in marked):.2f}",
        })
    return rows


def _write_csv(path: Path, rows: list[dict[str, object]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    trades, summary, coverage = run_backtest()
    trade_file = REPORT_DIR / "scalppinecode_trades.csv"
    summary_file = REPORT_DIR / "scalppinecode_summary.csv"
    coverage_file = REPORT_DIR / "scalppinecode_coverage.csv"

    trade_fields = [
        "Date", "Index", "Timeframe", "SignalTime", "EntryTime", "ExitTime", "Direction",
        "Contract", "Expiry", "Strike", "OptionType", "EntryPrice", "ExitPrice",
        "ExitReason", "PnlStatus", "Lots", "Quantity", "RiskBudgetINR",
        "ExpectedStopRiskINR", "GrossINR", "EstimatedCostsINR", "EstimatedNetINR",
    ]
    summary_fields = [
        "Month", "Timeframe", "Index", "Sessions", "Signals", "Trades",
        "RealizedTrades", "MarkedPositions", "Wins", "Losses", "GrossINR",
        "EstimatedCostsINR", "EstimatedNetINR", "CutoffMarkedNetINR",
    ]
    coverage_fields = [
        "Date", "Source", "Index", "Timeframe", "IndexBars", "OptionContracts",
        "LastIndexBar", "PartialSession", "Signals", "Trades", "SkippedSignals",
    ]
    _write_csv(trade_file, trades, trade_fields)
    _write_csv(summary_file, summary, summary_fields)
    _write_csv(coverage_file, coverage, coverage_fields)

    print("Offline options replay; no broker orders were submitted.")
    print(
        "Rules: EMA 9/21 cross + RSI(14) >/< 50 + MACD(12,26,9) confirmation; "
        "buy ATM CE/PE; 1% premium stop; 2% premium target."
    )
    print(
        f"Capital INR {CAPITAL_INR:.0f}; max planned stop risk INR "
        f"{CAPITAL_INR * 0.01:.0f} per trade; lot sizes: {LOT_SIZES}."
    )
    print(
        f"Sessions: {len({row['Date'] for row in coverage})}; "
        f"trades: {len(trades)}; timeframe bars are completed, "
        "missing-minute buckets are excluded."
    )
    for row in summary:
        if row["Month"] == "ALL" and row["Index"] == "ALL":
            print(
                f"{row['Timeframe']} total: {row['Trades']} trades, "
                f"net INR {row['EstimatedNetINR']}"
            )
    print(f"Summary: {summary_file}")
    print(f"Trades: {trade_file}")
    print(f"Coverage: {coverage_file}")


if __name__ == "__main__":
    main()
