"""Shared data, execution-cost, and reporting helpers for isolated variants."""

import csv
import json
import math
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from pathlib import Path
from statistics import mean
from typing import Mapping, Sequence

from backtest_kingmaker import _option_indexes, _session_pivots
from backtest_rexjesusstratergy import (
    DEFAULT_INSTRUMENT_MASTER,
    _lot_size_maps,
    _read_rows,
    discover_session_files,
)
from instrument_universe import DEFAULT_STRIKE_RANGE
from kingmaker_strategy import aggregate_bars


WORKSPACE_DIR = Path(__file__).resolve().parents[1]
DEFAULT_CANDLE_DIR = WORKSPACE_DIR / "data" / "dec17_full_replay_input"
DEFAULT_START_DATE = date(2026, 11, 1)
DEFAULT_END_DATE = date(2026, 12, 31)
LOTS = 2
SLIPPAGE_PER_SIDE_INR = 0.0
FEE_SCHEDULE_AS_OF = "2026-12-17"
ZERODHA_CHARGES_URL = "https://zerodha.com/charges/"
GST_RATE = 0.18
STT_SELL_RATE = 0.0015
STAMP_BUY_RATE = 0.00003
SEBI_RATE = 10 / 10_000_000
IPFT_RATE = 0.01 / 10_000_000
NSE_OPTION_TRANSACTION_RATE = 0.0003553
BSE_OPTION_TRANSACTION_RATE = 0.000325
BROKERAGE_PER_ORDER = 20.0
EXIT_TIME = datetime.strptime("15:20", "%H:%M").time()
SELECTION_MONTH = "2026-11"
HOLDOUT_MONTH = "2026-12"


@dataclass
class ReplayData:
    sessions: list[tuple[date, Path, bool]]
    index_bars: dict[tuple[str, date], list[dict[str, str]]]
    options_by_time: dict[tuple[str, str, str], list[dict[str, str]]]
    rows_by_symbol: dict[tuple[str, str], list[dict[str, str]]]
    pivots: dict[tuple[str, date], tuple[float, float, date]]
    complete_dates: dict[date, bool]


def load_replay_data(
    candle_dir: Path = DEFAULT_CANDLE_DIR,
    instrument_master: Path = DEFAULT_INSTRUMENT_MASTER,
    start_date: date = DEFAULT_START_DATE,
    end_date: date = DEFAULT_END_DATE,
) -> ReplayData:
    if end_date < start_date:
        raise ValueError("end_date must be on or after start_date")
    sessions = [
        session for session in discover_session_files(candle_dir)
        if start_date <= session[0] <= end_date
    ]
    if not sessions:
        raise FileNotFoundError(
            f"No candle files from {start_date} through {end_date} in "
            f"{candle_dir}"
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

    pivots, complete_dates = _session_pivots(index_bars, sessions)
    options_by_time, rows_by_symbol = _option_indexes(rows_by_session)
    return ReplayData(
        sessions=sessions,
        index_bars=dict(index_bars),
        options_by_time=options_by_time,
        rows_by_symbol=rows_by_symbol,
        pivots=pivots,
        complete_dates=complete_dates,
    )


def five_minute_bars(
    data: ReplayData,
    index: str,
) -> tuple[
    dict[date, list[dict[str, object]]],
    list[dict[str, object]],
    list[dict[str, object]],
]:
    bars_by_date: dict[date, list[dict[str, object]]] = {}
    coverage: list[dict[str, object]] = []
    session_paths = {
        session_date: (path, complete)
        for session_date, path, complete in data.sessions
    }
    for session_date in sorted(session_paths):
        raw_bars = data.index_bars.get((index, session_date), [])
        if not raw_bars:
            continue
        bars = aggregate_bars(raw_bars, 5)
        bars_by_date[session_date] = bars
        path, complete = session_paths[session_date]
        coverage.append({
            "session_date": session_date.isoformat(),
            "index": index,
            "source_file": path.name,
            "session_complete": "yes" if complete else "no",
            "one_minute_index_bars": len(raw_bars),
            "five_minute_bars": len(bars),
        })
    ordered = [
        bar
        for session_date in sorted(bars_by_date)
        for bar in bars_by_date[session_date]
    ]
    return bars_by_date, ordered, coverage


def select_option_contract(
    *,
    index: str,
    side: str,
    signal_time: datetime,
    spot_close: float,
    options_by_time: Mapping[
        tuple[str, str, str],
        list[dict[str, str]],
    ],
    selection_mode: str,
) -> tuple[dict[str, str], float] | None:
    quote_time = signal_time - timedelta(minutes=1)
    quoted = options_by_time.get(
        (index, side, quote_time.strftime("%Y-%m-%d %H:%M:%S")),
        [],
    )
    target_premium = spot_close * 0.01
    candidates: list[tuple[date, dict[str, str]]] = []
    for row in quoted:
        try:
            expiry = date.fromisoformat(row.get("expiry", "")[:10])
            premium = float(row.get("close") or 0)
            strike = float(row.get("strike") or 0)
        except (TypeError, ValueError):
            continue
        if expiry < signal_time.date() or premium <= 0:
            continue
        if (
            selection_mode == "supertrend"
            and abs(strike - spot_close) > DEFAULT_STRIKE_RANGE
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
    if selection_mode == "kingmaker":
        selected = min(
            eligible,
            key=lambda row: (
                abs(float(row["close"]) - target_premium),
                abs(float(row.get("strike") or 0) - spot_close),
                row["symbol"],
            ),
        )
    elif selection_mode == "supertrend":
        selected = min(
            eligible,
            key=lambda row: (
                abs(float(row.get("strike") or 0) - spot_close),
                abs(float(row["close"]) - target_premium),
                row["symbol"],
            ),
        )
    else:
        raise ValueError(f"Unknown option selection mode: {selection_mode}")
    return selected, target_premium


def next_option_bar(
    *,
    index: str,
    symbol: str,
    timestamp: datetime,
    rows_by_symbol: Mapping[tuple[str, str], list[dict[str, str]]],
    before_time: time | None = None,
) -> dict[str, str] | None:
    target_date = timestamp.date().isoformat()
    target_timestamp = timestamp.strftime("%Y-%m-%d %H:%M:%S")
    for row in rows_by_symbol.get((index, symbol), []):
        if (
            row["timestamp"] < target_timestamp
            or not row["timestamp"].startswith(target_date)
        ):
            continue
        row_time = datetime.fromisoformat(row["timestamp"])
        if before_time is not None and row_time.time() >= before_time:
            return None
        if float(row.get("open") or 0) > 0:
            return row
    return None


def last_option_bar(
    *,
    index: str,
    symbol: str,
    session_date: date,
    rows_by_symbol: Mapping[tuple[str, str], list[dict[str, str]]],
) -> dict[str, str] | None:
    bars = [
        row for row in rows_by_symbol.get((index, symbol), [])
        if row["timestamp"].startswith(session_date.isoformat())
        and float(row.get("close") or 0) > 0
    ]
    return bars[-1] if bars else None


def _rounded(value: float) -> float:
    return round(value + 1e-10, 2)


def option_order_charges(
    *,
    index: str,
    premium: float,
    quantity: int,
    is_buy: bool,
) -> dict[str, float]:
    if quantity <= 0 or premium < 0:
        raise ValueError("quantity must be positive and premium non-negative")
    turnover = premium * quantity
    transaction_rate = (
        NSE_OPTION_TRANSACTION_RATE
        if index == "NIFTY"
        else BSE_OPTION_TRANSACTION_RATE
        if index == "SENSEX"
        else None
    )
    if transaction_rate is None:
        raise ValueError(f"Unsupported index for charges: {index}")

    brokerage = BROKERAGE_PER_ORDER
    transaction = turnover * transaction_rate
    sebi = turnover * SEBI_RATE
    ipft = turnover * IPFT_RATE
    stt = 0.0 if is_buy else turnover * STT_SELL_RATE
    stamp = turnover * STAMP_BUY_RATE if is_buy else 0.0
    gst = GST_RATE * (brokerage + transaction + sebi + ipft)
    rounded = {
        "brokerage_inr": _rounded(brokerage),
        "stt_inr": _rounded(stt),
        "exchange_transaction_inr": _rounded(transaction),
        "sebi_inr": _rounded(sebi),
        "ipft_inr": _rounded(ipft),
        "gst_inr": _rounded(gst),
        "stamp_duty_inr": _rounded(stamp),
    }
    rounded["total_charges_inr"] = _rounded(sum(rounded.values()))
    return rounded


def make_trade(
    position: dict[str, object],
    exit_bar: dict[str, str],
    exit_reason: str,
) -> dict[str, object]:
    exit_price = float(exit_bar["open"])
    entry_price = float(position["option_entry"])
    quantity = int(position["lot_size"]) * int(position["lots"])
    gross = (exit_price - entry_price) * quantity
    exit_charges = option_order_charges(
        index=str(position["index"]),
        premium=exit_price,
        quantity=quantity,
        is_buy=False,
    )
    entry_charges = float(position["entry_charges_inr"])
    total_charges = entry_charges + exit_charges["total_charges_inr"]
    exit_time = datetime.fromisoformat(exit_bar["timestamp"])
    entry_time = datetime.fromisoformat(str(position["entry_timestamp"]))
    session_date = date.fromisoformat(str(position["session_date"]))
    expiry_date = date.fromisoformat(str(position["option_expiry"])[:10])
    record = dict(position)
    record.update({
        "exit_timestamp": exit_bar["timestamp"],
        "option_exit": exit_price,
        "exit_reason": exit_reason,
        "exit_charges_inr": exit_charges["total_charges_inr"],
        "gross_pnl_inr": _rounded(gross),
        "total_charges_inr": _rounded(total_charges),
        "net_pnl_inr": _rounded(gross - total_charges),
        "holding_minutes": _rounded(
            (exit_time - entry_time).total_seconds() / 60
        ),
        "is_expiry_day": "yes" if expiry_date == session_date else "no",
        "exit_charge_breakdown": json.dumps(exit_charges, sort_keys=True),
    })
    return record


def make_open_mark(
    position: dict[str, object],
    mark_bar: dict[str, str],
) -> dict[str, object]:
    mark_price = float(mark_bar["close"])
    entry_price = float(position["option_entry"])
    quantity = int(position["lot_size"]) * int(position["lots"])
    gross = (mark_price - entry_price) * quantity
    estimated_exit = option_order_charges(
        index=str(position["index"]),
        premium=mark_price,
        quantity=quantity,
        is_buy=False,
    )
    entry_charges = float(position["entry_charges_inr"])
    total_charges = entry_charges + estimated_exit["total_charges_inr"]
    session_date = date.fromisoformat(str(position["session_date"]))
    expiry_date = date.fromisoformat(str(position["option_expiry"])[:10])
    record = dict(position)
    record.update({
        "mark_timestamp": mark_bar["timestamp"],
        "option_mark": mark_price,
        "open_mark_gross_pnl_inr": _rounded(gross),
        "entry_charges_inr": _rounded(entry_charges),
        "estimated_exit_charges_inr": estimated_exit["total_charges_inr"],
        "estimated_total_charges_inr": _rounded(total_charges),
        "open_mark_net_if_closed_inr": _rounded(gross - total_charges),
        "status": "UNREALIZED_PARTIAL_SESSION",
        "is_expiry_day": "yes" if expiry_date == session_date else "no",
        "estimated_exit_charge_breakdown": json.dumps(
            estimated_exit,
            sort_keys=True,
        ),
    })
    return record


def period_for(session_date: str) -> str:
    month = session_date[:7]
    if month == SELECTION_MONTH:
        return "selection"
    if month == HOLDOUT_MONTH:
        return "holdout"
    return "outside_split"


def _value(row: Mapping[str, object], key: str) -> float:
    try:
        return float(row.get(key) or 0)
    except (TypeError, ValueError):
        return 0.0


def _profit_factor(trades: Sequence[Mapping[str, object]]) -> float:
    profits = sum(max(0.0, _value(row, "net_pnl_inr")) for row in trades)
    losses = abs(sum(min(0.0, _value(row, "net_pnl_inr")) for row in trades))
    if losses > 0:
        return profits / losses
    return math.inf if profits > 0 else 0.0


def _max_drawdown(trades: Sequence[Mapping[str, object]]) -> float:
    balance = 0.0
    peak = 0.0
    maximum = 0.0
    for row in sorted(trades, key=lambda item: str(item["exit_timestamp"])):
        balance += _value(row, "net_pnl_inr")
        peak = max(peak, balance)
        maximum = max(maximum, peak - balance)
    return maximum


def _max_consecutive_losses(
    trades: Sequence[Mapping[str, object]],
) -> int:
    longest = 0
    current = 0
    for row in sorted(trades, key=lambda item: str(item["exit_timestamp"])):
        if _value(row, "net_pnl_inr") < 0:
            current += 1
            longest = max(longest, current)
        else:
            current = 0
    return longest


def _max_capital_deployed(
    trades: Sequence[Mapping[str, object]],
    marks: Sequence[Mapping[str, object]],
) -> float:
    events: list[tuple[str, int, float]] = []
    for row in trades:
        capital = _value(row, "option_entry") * int(row["lot_size"]) * int(row["lots"])
        events.append((str(row["entry_timestamp"]), 1, capital))
        events.append((str(row["exit_timestamp"]), 0, -capital))
    for row in marks:
        capital = _value(row, "option_entry") * int(row["lot_size"]) * int(row["lots"])
        events.append((str(row["entry_timestamp"]), 1, capital))
        events.append((str(row["mark_timestamp"]), 0, -capital))
    deployed = 0.0
    maximum = 0.0
    for _, _, change in sorted(events, key=lambda event: (event[0], event[1])):
        deployed += change
        maximum = max(maximum, deployed)
    return maximum


def trade_metrics(
    trades: Sequence[Mapping[str, object]],
    marks: Sequence[Mapping[str, object]] = (),
) -> dict[str, object]:
    ordered = sorted(trades, key=lambda row: str(row["exit_timestamp"]))
    net_values = [_value(row, "net_pnl_inr") for row in ordered]
    wins = [value for value in net_values if value > 0]
    losses = [value for value in net_values if value < 0]
    count = len(ordered)
    gross = sum(_value(row, "gross_pnl_inr") for row in ordered)
    charges = sum(_value(row, "total_charges_inr") for row in ordered)
    net = sum(net_values)
    open_gross = sum(_value(row, "open_mark_gross_pnl_inr") for row in marks)
    open_net = sum(_value(row, "open_mark_net_if_closed_inr") for row in marks)
    return {
        "closed_trades": count,
        "wins": len(wins),
        "losses": len(losses),
        "gross_pnl_inr": _rounded(gross),
        "total_charges_inr": _rounded(charges),
        "net_pnl_inr": _rounded(net),
        "win_rate_pct": _rounded(100 * len(wins) / count) if count else 0.0,
        "profit_factor": _profit_factor(ordered),
        "maximum_drawdown_net_inr": _rounded(_max_drawdown(ordered)),
        "average_winning_trade_net_inr": _rounded(mean(wins)) if wins else 0.0,
        "average_losing_trade_net_inr": _rounded(mean(losses)) if losses else 0.0,
        "expectancy_net_inr": _rounded(net / count) if count else 0.0,
        "maximum_consecutive_losses": _max_consecutive_losses(ordered),
        "average_holding_minutes": (
            _rounded(mean(_value(row, "holding_minutes") for row in ordered))
            if ordered else 0.0
        ),
        "maximum_capital_deployed_inr": _rounded(
            _max_capital_deployed(ordered, marks)
        ),
        "open_positions": len(marks),
        "open_mark_gross_pnl_inr": _rounded(open_gross),
        "open_mark_net_if_closed_inr": _rounded(open_net),
    }


def _profit_factor_sort(value: object) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return 0.0
    return parsed


def rank_configurations(
    summary_rows: Sequence[Mapping[str, object]],
) -> list[dict[str, object]]:
    metrics = (
        ("net_pnl_inr", True),
        ("maximum_drawdown_net_inr", False),
        ("expectancy_net_inr", True),
        ("profit_factor", True),
    )
    result = []
    for index in ("NIFTY", "SENSEX", "TOTAL"):
        selection_rows = [
            row for row in summary_rows
            if row["period"] == "selection" and row["index"] == index
        ]
        if not selection_rows:
            continue
        ranks: dict[str, dict[str, float]] = {}
        for metric, descending in metrics:
            ordered = sorted(
                selection_rows,
                key=lambda row: (
                    _profit_factor_sort(row[metric])
                    if metric == "profit_factor"
                    else _value(row, metric)
                ),
                reverse=descending,
            )
            start = 0
            while start < len(ordered):
                first_value = (
                    _profit_factor_sort(ordered[start][metric])
                    if metric == "profit_factor"
                    else _value(ordered[start], metric)
                )
                end = start + 1
                while end < len(ordered):
                    next_value = (
                        _profit_factor_sort(ordered[end][metric])
                        if metric == "profit_factor"
                        else _value(ordered[end], metric)
                    )
                    if not math.isclose(
                        first_value,
                        next_value,
                        rel_tol=1e-10,
                        abs_tol=1e-10,
                    ):
                        break
                    end += 1
                average_tied_rank = (start + 1 + end) / 2
                for row in ordered[start:end]:
                    ranks.setdefault(str(row["config_id"]), {})[metric] = (
                        average_tied_rank
                    )
                start = end
        for row in selection_rows:
            config_id = str(row["config_id"])
            metric_ranks = ranks[config_id]
            result.append({
                "index": index,
                "config_id": config_id,
                "parameters": row["parameters"],
                "selection_month": SELECTION_MONTH,
                "net_pnl_inr": row["net_pnl_inr"],
                "maximum_drawdown_net_inr": row[
                    "maximum_drawdown_net_inr"
                ],
                "expectancy_net_inr": row["expectancy_net_inr"],
                "profit_factor": row["profit_factor"],
                "net_pnl_rank": metric_ranks["net_pnl_inr"],
                "drawdown_rank": metric_ranks[
                    "maximum_drawdown_net_inr"
                ],
                "expectancy_rank": metric_ranks["expectancy_net_inr"],
                "profit_factor_rank": metric_ranks["profit_factor"],
                "average_rank": _rounded(mean(metric_ranks.values())),
            })
    return sorted(
        result,
        key=lambda row: (
            str(row["index"]),
            float(row["average_rank"]),
            -_value(row, "net_pnl_inr"),
        ),
    )


def _aggregate_rows(
    *,
    strategy: str,
    configs: Sequence[Mapping[str, object]],
    trades: Sequence[Mapping[str, object]],
    marks: Sequence[Mapping[str, object]],
    coverage: Sequence[Mapping[str, object]],
) -> tuple[list[dict[str, object]], list[dict[str, object]], list[dict[str, object]]]:
    summaries: list[dict[str, object]] = []
    daily: list[dict[str, object]] = []
    expiry_rows: list[dict[str, object]] = []
    months = sorted({str(row["session_date"])[:7] for row in coverage})

    for config in configs:
        config_id = str(config["config_id"])
        parameters = json.dumps(
            {key: value for key, value in config.items() if key != "config_id"},
            sort_keys=True,
        )
        config_trades = [row for row in trades if row["config_id"] == config_id]
        config_marks = [row for row in marks if row["config_id"] == config_id]
        config_coverage = [
            row for row in coverage if row["config_id"] == config_id
        ]
        for month in months:
            period = period_for(month + "-01")
            for index in ("NIFTY", "SENSEX", "TOTAL"):
                selected_coverage = [
                    row for row in config_coverage
                    if str(row["session_date"]).startswith(month)
                    and (index == "TOTAL" or row["index"] == index)
                ]
                selected_trades = [
                    row for row in config_trades
                    if str(row["session_date"]).startswith(month)
                    and (index == "TOTAL" or row["index"] == index)
                ]
                selected_marks = [
                    row for row in config_marks
                    if str(row["session_date"]).startswith(month)
                    and (index == "TOTAL" or row["index"] == index)
                ]
                sessions = {str(row["session_date"]) for row in selected_coverage}
                complete = {
                    str(row["session_date"]) for row in selected_coverage
                    if row["session_complete"] == "yes"
                }
                missing_selection = sum(
                    int(row["missing_selection_quotes"])
                    for row in selected_coverage
                )
                missing_fill = sum(
                    int(row["missing_post_signal_option_bars"])
                    for row in selected_coverage
                )
                stats = trade_metrics(selected_trades, selected_marks)
                summaries.append({
                    "strategy": strategy,
                    "config_id": config_id,
                    "parameters": parameters,
                    "period": period,
                    "month": month,
                    "index": index,
                    "sessions_with_bars": len(sessions),
                    "complete_sessions": len(complete),
                    "partial_sessions": len(sessions - complete),
                    "missing_selection_quotes": missing_selection,
                    "missing_post_signal_option_bars": missing_fill,
                    "missing_exit_option_bars": sum(
                        int(row["missing_exit_option_bars"])
                        for row in selected_coverage
                    ),
                    **stats,
                })

        day_dates = sorted({
            str(row["session_date"]) for row in config_coverage
        })
        for session_text in day_dates:
            for index in ("NIFTY", "SENSEX", "TOTAL"):
                selected_coverage = [
                    row for row in config_coverage
                    if row["session_date"] == session_text
                    and (index == "TOTAL" or row["index"] == index)
                ]
                if not selected_coverage:
                    continue
                day_trades = [
                    row for row in config_trades
                    if row["session_date"] == session_text
                    and (index == "TOTAL" or row["index"] == index)
                ]
                day_marks = [
                    row for row in config_marks
                    if row["session_date"] == session_text
                    and (index == "TOTAL" or row["index"] == index)
                ]
                stats = trade_metrics(day_trades, day_marks)
                daily.append({
                    "strategy": strategy,
                    "config_id": config_id,
                    "period": period_for(session_text),
                    "session_date": session_text,
                    "index": index,
                    "session_complete": (
                        "yes"
                        if all(
                            row["session_complete"] == "yes"
                            for row in selected_coverage
                        )
                        else "no"
                    ),
                    "gross_realized_pnl_inr": stats["gross_pnl_inr"],
                    "charges_inr": stats["total_charges_inr"],
                    "net_realized_pnl_inr": stats["net_pnl_inr"],
                    "closed_trades": stats["closed_trades"],
                    "wins": stats["wins"],
                    "losses": stats["losses"],
                    "open_positions": stats["open_positions"],
                    "open_mark_gross_pnl_inr": stats[
                        "open_mark_gross_pnl_inr"
                    ],
                    "open_mark_net_if_closed_inr": stats[
                        "open_mark_net_if_closed_inr"
                    ],
                    "missing_selection_quotes": sum(
                        int(row["missing_selection_quotes"])
                        for row in selected_coverage
                    ),
                    "missing_post_signal_option_bars": sum(
                        int(row["missing_post_signal_option_bars"])
                        for row in selected_coverage
                    ),
                    "missing_exit_option_bars": sum(
                        int(row["missing_exit_option_bars"])
                        for row in selected_coverage
                    ),
                })

        for period in ("selection", "holdout"):
            for index in ("NIFTY", "SENSEX", "TOTAL"):
                selected = [
                    row for row in config_trades
                    if period_for(str(row["session_date"])) == period
                    and (index == "TOTAL" or row["index"] == index)
                ]
                selected_marks = [
                    row for row in config_marks
                    if period_for(str(row["session_date"])) == period
                    and (index == "TOTAL" or row["index"] == index)
                ]
                for expiry_class in ("expiry_day", "non_expiry_day"):
                    subset = [
                        row for row in selected
                        if row["is_expiry_day"]
                        == ("yes" if expiry_class == "expiry_day" else "no")
                    ]
                    mark_subset = [
                        row for row in selected_marks
                        if row["is_expiry_day"]
                        == ("yes" if expiry_class == "expiry_day" else "no")
                    ]
                    if not subset and not mark_subset:
                        continue
                    expiry_rows.append({
                        "strategy": strategy,
                        "config_id": config_id,
                        "parameters": parameters,
                        "period": period,
                        "index": index,
                        "expiry_class": expiry_class,
                        **trade_metrics(subset, mark_subset),
                    })
    return summaries, daily, expiry_rows


def _write_csv(
    path: Path,
    rows: Sequence[Mapping[str, object]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as file:
        if not fields:
            file.write("")
            return
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)


def write_reports(
    *,
    output_dir: Path,
    strategy: str,
    configs: Sequence[Mapping[str, object]],
    trades: Sequence[Mapping[str, object]],
    marks: Sequence[Mapping[str, object]],
    coverage: Sequence[Mapping[str, object]],
) -> dict[str, Path]:
    summary, daily, expiry = _aggregate_rows(
        strategy=strategy,
        configs=configs,
        trades=trades,
        marks=marks,
        coverage=coverage,
    )
    rankings = rank_configurations(summary)
    assumptions = [
        {"assumption": "lots_per_trade", "value": str(LOTS)},
        {"assumption": "slippage_per_side_inr", "value": "0.00"},
        {
            "assumption": "fill_model",
            "value": (
                "Next available option candle open at/after completed "
                "5-minute signal timestamp; no extra slippage applied."
            ),
        },
        {
            "assumption": "zerodha_charge_schedule",
            "value": (
                f"Published schedule fetched {FEE_SCHEDULE_AS_OF}: ₹20/order; "
                "STT 0.15% sell premium; NSE 0.03553% / BSE 0.0325% "
                "transaction charge; SEBI ₹10/crore; IPFT ₹0.01/crore; "
                "stamp duty 0.003% buy premium; GST 18% on brokerage, "
                f"SEBI, exchange and IPFT charges. {ZERODHA_CHARGES_URL}"
            ),
        },
        {
            "assumption": "selection_period",
            "value": "November 2026 only; rankings use selection-period metrics.",
        },
        {
            "assumption": "holdout_period",
            "value": "December 2026; reported after selection, never used for ranking.",
        },
        {
            "assumption": "volume_filters",
            "value": "Omitted: spot-index volume in archive is zero; no futures candles.",
        },
        {
            "assumption": "max_drawdown_method",
            "value": (
                "Maximum peak-to-trough drawdown on chronological realized "
                "net trade P&L; open marks reported separately."
            ),
        },
        {
            "assumption": "maximum_capital_method",
            "value": "Peak overlapping option premium debit, excluding charges.",
        },
    ]
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "summary": output_dir / "configuration_summary.csv",
        "ranking": output_dir / "selection_ranking.csv",
        "trades": output_dir / "trade_log.csv",
        "open_marks": output_dir / "open_marks.csv",
        "daily": output_dir / "daily_pnl.csv",
        "expiry": output_dir / "expiry_day_performance.csv",
        "coverage": output_dir / "coverage.csv",
        "assumptions": output_dir / "assumptions.csv",
    }
    _write_csv(paths["summary"], summary)
    _write_csv(paths["ranking"], rankings)
    _write_csv(paths["trades"], trades)
    _write_csv(paths["open_marks"], marks)
    _write_csv(paths["daily"], daily)
    _write_csv(paths["expiry"], expiry)
    _write_csv(paths["coverage"], coverage)
    _write_csv(paths["assumptions"], assumptions)
    return paths


def add_period_and_config(
    record: dict[str, object],
    *,
    strategy: str,
    config: Mapping[str, object],
) -> dict[str, object]:
    record["strategy"] = strategy
    record["config_id"] = config["config_id"]
    record["parameters"] = json.dumps(
        {key: value for key, value in config.items() if key != "config_id"},
        sort_keys=True,
    )
    record["period"] = period_for(str(record["session_date"]))
    return record


def make_position(
    *,
    strategy: str,
    config: Mapping[str, object],
    index: str,
    session_date: date,
    signal_time: datetime,
    side: str,
    selected: dict[str, str],
    selection_premium: float,
    fill: dict[str, str],
    lots: int = LOTS,
) -> dict[str, object]:
    lot_size = int(float(fill.get("lot_size") or 0))
    if lot_size <= 0:
        raise ValueError(f"Missing positive lot size for {fill['symbol']}")
    entry_price = float(fill["open"])
    quantity = lot_size * lots
    entry_charges = option_order_charges(
        index=index,
        premium=entry_price,
        quantity=quantity,
        is_buy=True,
    )
    fill_time = datetime.fromisoformat(fill["timestamp"])
    record: dict[str, object] = {
        "index": index,
        "session_date": session_date.isoformat(),
        "signal_timestamp": signal_time.strftime("%Y-%m-%d %H:%M:%S"),
        "entry_timestamp": fill["timestamp"],
        "entry_delay_seconds": _rounded(
            (fill_time - signal_time).total_seconds()
        ),
        "side": side,
        "option_symbol": fill["symbol"],
        "option_expiry": selected["expiry"],
        "strike": selected["strike"],
        "selection_quote_timestamp": (
            signal_time - timedelta(minutes=1)
        ).strftime("%Y-%m-%d %H:%M:%S"),
        "selection_premium": selection_premium,
        "option_entry": entry_price,
        "lots": lots,
        "lot_size": lot_size,
        "entry_charges_inr": entry_charges["total_charges_inr"],
        "entry_charge_breakdown": json.dumps(entry_charges, sort_keys=True),
        "slippage_per_side_inr": SLIPPAGE_PER_SIDE_INR,
    }
    return add_period_and_config(record, strategy=strategy, config=config)


def make_trade_record(
    position: dict[str, object],
    exit_bar: dict[str, str],
    reason: str,
) -> dict[str, object]:
    return make_trade(position, exit_bar, reason)


def make_mark_record(
    position: dict[str, object],
    mark_bar: dict[str, str],
) -> dict[str, object]:
    return make_open_mark(position, mark_bar)


def default_output_dir(script_stem: str) -> Path:
    return WORKSPACE_DIR / "data" / f"nov_dec_{script_stem}"
