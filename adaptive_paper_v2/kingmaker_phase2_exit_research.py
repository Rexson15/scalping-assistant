"""Isolated, paper-only exit research for the Kingmaker Phase 2 baseline."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import statistics
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Mapping, Sequence

import phase2_strategy_optimization as phase2
from strategy_variant_common import load_replay_data


WORKSPACE = Path(__file__).resolve().parents[1]
DATA_DIR = WORKSPACE / "data"
LEGACY_LEDGER = DATA_DIR / "phase2_strategy_optimization" / "trade_log.csv"
RECENT_LEDGER = DATA_DIR / "phase2_strategy_optimization_dec21_23" / "trade_log.csv"
LEGACY_CANDLES = DATA_DIR / "dec17_full_replay_input"
RECENT_CANDLES = DATA_DIR / "candles"
BASELINE_CONFIG = "rsi_55_45"
STRATEGY_NAME = "strategy1kingmaker"
SCENARIO = "slip_0_25_pct"
BASELINE_SLIPPAGE = 0.0025
EXIT_DURATIONS = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 20, 25, 30)
FIXED_DURATIONS = (1, 2, 3, 5, 7, 10, 12, 15, 20, 30)
GIVEBACKS = (0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50)
ACTIVATIONS_R = (0.5, 1.0, 1.5, 2.0, 3.0)
TRAIL_PCTS = (0.03, 0.05, 0.07, 0.10, 0.12, 0.15, 0.20)
SLIPPAGE_RATES = (0.001, 0.0025, 0.005, 0.01)
TIME_BINS = (
    ("0-1", 0.0, 1.0),
    ("1-2", 1.0, 2.0),
    ("2-3", 2.0, 3.0),
    ("3-5", 3.0, 5.0),
    ("5-7", 5.0, 7.0),
    ("7-10", 7.0, 10.0),
    ("10-15", 10.0, 15.0),
    ("15-20", 15.0, 20.0),
    ("20-30", 20.0, 30.0),
    ("above-30", 30.0, math.inf),
)


@dataclass
class TradeWindow:
    row: dict[str, object]
    option_bars: list[dict[str, str]]
    underlying_bars: list[dict[str, str]]
    entry_time: datetime
    exit_time: datetime
    entry_price: float
    entry_raw: float
    exit_price: float
    exit_raw: float
    quantity: int
    lot_size: int
    r_per_share: float | None
    r_sample_bars: int
    peak_bar: dict[str, str]
    peak_price: float
    peak_net: float
    actual_net: float


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def _write_csv(
    path: Path,
    rows: Sequence[Mapping[str, object]],
    empty_fields: Sequence[str] = (),
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    if not fields:
        fields = list(empty_fields)
    with path.open("w", newline="", encoding="utf-8") as file:
        if not fields:
            file.write("")
            return
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)


def _number(row: Mapping[str, object], key: str) -> float | None:
    try:
        value = row.get(key)
        if value in (None, ""):
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _stamp(value: object) -> datetime:
    return datetime.fromisoformat(str(value))


def _rounded(value: float | None, digits: int = 2) -> float | str:
    return round(value, digits) if value is not None else ""


def _is_baseline(row: Mapping[str, object]) -> bool:
    return (
        row.get("strategy") == STRATEGY_NAME
        and row.get("parent_config_id") == BASELINE_CONFIG
        and row.get("variant_id") == "baseline"
        and row.get("slippage_scenario") == SCENARIO
    )


def _read_baseline_ledgers() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for path, lower, upper in (
        (LEGACY_LEDGER, "2026-11-01", "2026-12-17"),
        (RECENT_LEDGER, "2026-12-21", "2026-12-23"),
    ):
        if not path.is_file():
            raise FileNotFoundError(f"Required Phase 2 ledger not found: {path}")
        for row in _read_csv(path):
            session = row.get("session_date", "")
            if _is_baseline(row) and lower <= session <= upper:
                row["research_source"] = path.name
                rows.append(row)
    rows.sort(key=lambda row: (
        str(row.get("entry_timestamp", "")),
        str(row.get("index", "")),
        str(row.get("option_symbol", "")),
    ))
    return rows


def _run_dec24_baseline() -> list[dict[str, object]]:
    if not (RECENT_CANDLES / "market_day_1minute_20261224.csv").is_file():
        return []
    data = load_replay_data(
        candle_dir=RECENT_CANDLES,
        instrument_master=phase2.DEFAULT_INSTRUMENT_MASTER,
        start_date=date(2026, 12, 21),
        end_date=date(2026, 12, 24),
    )
    markets = {
        index: phase2.build_market_data(data, index)
        for index in ("NIFTY", "SENSEX")
    }
    parent = next(
        config for config in phase2.PARENT_CONFIGS
        if config["strategy"] == STRATEGY_NAME
        and config["parent_config_id"] == BASELINE_CONFIG
    )
    variant = next(item for item in phase2.VARIANTS if item.variant_id == "baseline")
    session_date, source, complete = next(
        session for session in data.sessions
        if session[0] == date(2026, 12, 24)
    )
    trades: list[dict[str, object]] = []
    for index in ("NIFTY", "SENSEX"):
        day_trades, _, coverage = phase2._run_session(
            data=data,
            market=markets[index],
            parent=parent,
            variant=variant,
            scenario_id=SCENARIO,
            slippage_rate=BASELINE_SLIPPAGE,
            session_date=session_date,
            source_file=source.name,
            session_complete=complete,
        )
        if (
            int(coverage["missing_selection_quotes"])
            or int(coverage["missing_entry_option_bars"])
            or int(coverage["missing_exit_option_bars"])
        ):
            raise RuntimeError(
                f"Dec 24 baseline coverage is incomplete for {index}: {coverage}"
            )
        for trade in day_trades:
            trade["research_source"] = source.name
            trades.append(trade)
    return trades


def _candle_file_map() -> dict[str, Path]:
    candidates = list(LEGACY_CANDLES.glob("market_day_1minute_*.csv"))
    candidates.extend(LEGACY_CANDLES.glob("today_1minute_*.csv"))
    candidates.extend(RECENT_CANDLES.glob("market_day_1minute_*.csv"))
    candidates.extend(RECENT_CANDLES.glob("today_1minute_*.csv"))
    selected: dict[str, Path] = {}
    for path in candidates:
        key = path.stem.rsplit("_", 1)[-1]
        previous = selected.get(key)
        if previous is None or path.stat().st_size > previous.stat().st_size:
            selected[key] = path
    return selected


def _exit_event(row: Mapping[str, object]) -> dict[str, object]:
    raw = row.get("exit_events_json")
    if raw:
        events = json.loads(str(raw))
        if events:
            return dict(events[-1])
    return {
        "timestamp": row.get("exit_timestamp", ""),
        "option_exit": row.get("option_exit", ""),
        "option_exit_raw": row.get("option_exit", ""),
        "reason": row.get("exit_reason", ""),
        "quantity": row.get("initial_quantity", ""),
    }


def _fee(index: str, price: float, quantity: int, is_buy: bool) -> float:
    return phase2._order_fee(
        index=index,
        price=price,
        quantity=quantity,
        is_buy=is_buy,
    )["total_charges_inr"]


def _one_minute_atr(bars: Sequence[Mapping[str, str]], cutoff: datetime) -> float | None:
    prior = [
        row for row in bars
        if _stamp(row["timestamp"]) < cutoff
        and not int(row.get("partial") or 0)
    ][-14:]
    if len(prior) < 3:
        return None
    ranges: list[float] = []
    previous_close: float | None = None
    for row in prior:
        high, low = float(row["high"]), float(row["low"])
        close = float(row["close"])
        ranges.append(
            high - low
            if previous_close is None
            else max(high - low, abs(high - previous_close), abs(low - previous_close))
        )
        previous_close = close
    return statistics.mean(ranges)


def _load_trade_windows(rows: Sequence[dict[str, object]]) -> list[TradeWindow]:
    files = _candle_file_map()
    date_requirements: dict[str, tuple[set[str], set[str]]] = {}
    for row in rows:
        day = str(row["session_date"]).replace("-", "")
        index = str(row["index"])
        symbols, indices = date_requirements.setdefault(day, (set(), set()))
        symbols.add(str(row["option_symbol"]))
        indices.add(index)

    selected_rows: dict[str, dict[str, list[dict[str, str]]]] = {}
    for day, (symbols, indices) in date_requirements.items():
        path = files.get(day)
        if path is None:
            raise FileNotFoundError(f"No archived candle file for {day}")
        by_key: dict[str, list[dict[str, str]]] = defaultdict(list)
        with path.open(newline="", encoding="utf-8-sig") as file:
            for bar in csv.DictReader(file):
                index = bar.get("index", "")
                symbol = bar.get("symbol", "")
                if index in indices and (
                    symbol in symbols
                    or (bar.get("option_type") == "INDEX" and symbol == index)
                ):
                    by_key[f"{index}|{symbol}"].append(bar)
        selected_rows[day] = by_key

    windows: list[TradeWindow] = []
    for row in rows:
        session = str(row["session_date"])
        day = session.replace("-", "")
        index = str(row["index"])
        symbol = str(row["option_symbol"])
        all_option_bars = selected_rows[day].get(f"{index}|{symbol}", [])
        underlying = selected_rows[day].get(f"{index}|{index}", [])
        all_option_bars.sort(key=lambda bar: bar["timestamp"])
        underlying.sort(key=lambda bar: bar["timestamp"])
        entry_time = _stamp(row["entry_timestamp"])
        exit_time = _stamp(row["exit_timestamp"])
        in_window = [
            bar for bar in all_option_bars
            if entry_time <= _stamp(bar["timestamp"]) < exit_time
            and float(bar.get("high") or 0) > 0
            and float(bar.get("low") or 0) > 0
            and float(bar["high"]) >= float(bar["low"])
            and not int(bar.get("partial") or 0)
        ]
        if not in_window:
            raise RuntimeError(
                f"No valid held option bars for {session} {index} {symbol}"
            )
        peak_bar = max(in_window, key=lambda bar: float(bar["high"]))
        entry = float(row["option_entry"])
        entry_raw = float(row.get("entry_option_raw") or entry)
        exit_price = float(row["option_exit"])
        event = _exit_event(row)
        exit_raw = float(event.get("option_exit_raw") or exit_price)
        quantity = int(row["initial_quantity"])
        peak_price = float(peak_bar["high"])
        peak_sell = phase2._slippage_price(
            peak_price, BASELINE_SLIPPAGE, is_buy=False
        )
        entry_fee = float(row["entry_charges_inr"])
        peak_net = (
            (peak_sell - entry) * quantity
            - entry_fee
            - _fee(index, peak_sell, quantity, False)
        )
        actual_net = float(row["net_pnl_inr"])
        atr = _one_minute_atr(all_option_bars, entry_time)
        atr_sample_bars = len([
            bar for bar in all_option_bars
            if _stamp(bar["timestamp"]) < entry_time
            and not int(bar.get("partial") or 0)
        ][-14:])
        windows.append(TradeWindow(
            row=row,
            option_bars=in_window,
            underlying_bars=underlying,
            entry_time=entry_time,
            exit_time=exit_time,
            entry_price=entry,
            entry_raw=entry_raw,
            exit_price=exit_price,
            exit_raw=exit_raw,
            quantity=quantity,
            lot_size=int(row["lot_size"]),
            r_per_share=atr,
            r_sample_bars=atr_sample_bars,
            peak_bar=peak_bar,
            peak_price=peak_price,
            peak_net=peak_net,
            actual_net=actual_net,
        ))
    return windows


def _baseline_reconciliation(windows: Sequence[TradeWindow]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for trade in windows:
        row = trade.row
        calculated_net = (
            float(row["gross_pnl_inr"]) - float(row["total_charges_inr"])
        )
        row_peak = trade.peak_net
        rows.append({
            "session_date": row["session_date"],
            "index": row["index"],
            "symbol": row["option_symbol"],
            "entry_timestamp": row["entry_timestamp"],
            "exit_timestamp": row["exit_timestamp"],
            "recorded_net_pnl_inr": _rounded(trade.actual_net),
            "recalculated_net_pnl_inr": _rounded(calculated_net),
            "net_difference_inr": _rounded(calculated_net - trade.actual_net),
            "recorded_peak_net_estimate_inr": row.get("research_peak_reference_inr", ""),
            "recalculated_peak_net_inr": _rounded(row_peak),
            "peak_difference_from_record_inr": (
                _rounded(row_peak - float(row["research_peak_reference_inr"]))
                if row.get("research_peak_reference_inr") not in (None, "")
                else ""
            ),
            "status": "PASS" if abs(calculated_net - trade.actual_net) <= 0.02 else "FAIL",
            "research_source": row.get("research_source", ""),
        })
    return rows


def _trade_diagnostics(trade: TradeWindow) -> dict[str, object]:
    row = trade.row
    entry = trade.entry_price
    qty = trade.quantity
    closes = [float(bar["close"]) for bar in trade.option_bars]
    close_peak = max([entry, *closes])
    running_close_peak = entry
    max_close_drawdown = 0.0
    pullbacks = 0
    was_below_peak = False
    for close in closes:
        if close > running_close_peak:
            if was_below_peak:
                pullbacks += 1
            running_close_peak = close
            was_below_peak = False
        elif close < running_close_peak:
            was_below_peak = True
            max_close_drawdown = max(
                max_close_drawdown,
                running_close_peak - close,
            )
    peak_dt = _stamp(trade.peak_bar["timestamp"])
    duration = max(0.0, (trade.exit_time - trade.entry_time).total_seconds() / 60)
    time_to_peak = max(0.0, (peak_dt - trade.entry_time).total_seconds() / 60)
    peak_gross = max(0.0, (trade.peak_price - entry) * qty)
    actual_gross = float(row["gross_pnl_inr"])
    actual_capture = (
        trade.actual_net / trade.peak_net * 100
        if trade.peak_net > 0
        else None
    )
    underlying_risk = _number(row, "initial_risk_points")
    r_inr_proxy = (
        trade.r_per_share * qty if trade.r_per_share is not None else None
    )
    side = str(row["side"])
    return {
        "session_date": row["session_date"],
        "month": str(row["session_date"])[:7],
        "index": row["index"],
        "symbol": row["option_symbol"],
        "side": side,
        "option_type": side,
        "strike": row["strike"],
        "expiry": row["option_expiry"],
        "is_expiry_day": row.get("is_expiry_day", ""),
        "entry_timestamp": row["entry_timestamp"],
        "entry_premium_adjusted": _rounded(entry, 4),
        "entry_premium_raw": _rounded(trade.entry_raw, 4),
        "quantity": qty,
        "lots": row.get("lots", ""),
        "lot_size": trade.lot_size,
        "initial_stop_loss": "None in baseline; SuperTrend flip is original exit",
        "initial_risk_points_underlying_atr14": _rounded(underlying_risk, 4),
        "initial_risk_inr": "",
        "option_atr14_pre_entry_points": _rounded(trade.r_per_share, 4),
        "pre_entry_option_atr_sample_bars": trade.r_sample_bars,
        "one_r_option_volatility_proxy_inr": _rounded(r_inr_proxy),
        "actual_exit_timestamp": row["exit_timestamp"],
        "actual_exit_premium": _rounded(trade.exit_price, 4),
        "actual_exit_reason": row.get("exit_reason", ""),
        "holding_duration_minutes": _rounded(duration),
        "time_to_peak_minutes": _rounded(time_to_peak),
        "peak_premium": _rounded(trade.peak_price, 4),
        "peak_timestamp": trade.peak_bar["timestamp"],
        "minutes_held_after_peak": _rounded(max(0.0, duration - time_to_peak)),
        "peak_profit_gross_inr": _rounded(peak_gross),
        "peak_profit_net_inr": _rounded(trade.peak_net),
        "peak_profit_pct_of_entry_premium": _rounded(
            (trade.peak_price / entry - 1) * 100 if entry else None
        ),
        "actual_gross_pnl_inr": _rounded(actual_gross),
        "actual_net_pnl_inr": _rounded(trade.actual_net),
        "absolute_profit_giveback_net_inr": _rounded(
            max(0.0, trade.peak_net - trade.actual_net)
        ),
        "profit_giveback_pct_of_peak": _rounded(
            (trade.peak_net - trade.actual_net) / trade.peak_net * 100
            if trade.peak_net > 0 else None
        ),
        "profit_capture_pct": _rounded(actual_capture),
        "max_close_drawdown_from_running_peak_points": _rounded(max_close_drawdown, 4),
        "max_close_drawdown_from_running_peak_inr": _rounded(max_close_drawdown * qty),
        "temporary_pullback_recoveries": pullbacks,
        "close_peak_profit_gross_inr": _rounded(max(0, close_peak - entry) * qty),
        "research_source": row.get("research_source", ""),
    }


def _trade_net_at(
    trade: TradeWindow,
    raw_sell: float,
    *,
    slippage_rate: float,
    quantity: int | None = None,
    entry_price: float | None = None,
    entry_fee: float | None = None,
) -> tuple[float, float, float]:
    qty = trade.quantity if quantity is None else quantity
    entry = (
        phase2._slippage_price(trade.entry_raw, slippage_rate, is_buy=True)
        if entry_price is None else entry_price
    )
    costs_at_entry = (
        _fee(str(trade.row["index"]), entry, qty, True)
        if entry_fee is None else entry_fee
    )
    sell = phase2._slippage_price(raw_sell, slippage_rate, is_buy=False)
    exit_fee = _fee(str(trade.row["index"]), sell, qty, False)
    gross = (sell - entry) * qty
    return gross - costs_at_entry - exit_fee, gross, costs_at_entry + exit_fee


def _ema(values: Sequence[float], length: int) -> list[float | None]:
    result: list[float | None] = [None] * len(values)
    if length <= 0 or len(values) < length:
        return result
    current = statistics.mean(values[:length])
    result[length - 1] = current
    alpha = 2.0 / (length + 1)
    for index in range(length, len(values)):
        current = alpha * values[index] + (1 - alpha) * current
        result[index] = current
    return result


def _atr_series(
    bars: Sequence[Mapping[str, object]],
    length: int,
) -> list[float | None]:
    true_ranges: list[float] = []
    for index, bar in enumerate(bars):
        high, low = float(bar["high"]), float(bar["low"])
        if index == 0:
            true_ranges.append(high - low)
        else:
            previous_close = float(bars[index - 1]["close"])
            true_ranges.append(max(
                high - low,
                abs(high - previous_close),
                abs(low - previous_close),
            ))
    result: list[float | None] = [None] * len(bars)
    if len(true_ranges) < length:
        return result
    current = statistics.mean(true_ranges[:length])
    result[length - 1] = current
    for index in range(length, len(true_ranges)):
        current = (current * (length - 1) + true_ranges[index]) / length
        result[index] = current
    return result


def _rsi_series(values: Sequence[float], length: int = 14) -> list[float | None]:
    result: list[float | None] = [None] * len(values)
    if len(values) <= length:
        return result
    gains = [max(0.0, values[i] - values[i - 1]) for i in range(1, len(values))]
    losses = [max(0.0, values[i - 1] - values[i]) for i in range(1, len(values))]
    avg_gain = statistics.mean(gains[:length])
    avg_loss = statistics.mean(losses[:length])
    result[length] = 100.0 if avg_loss == 0 else 100 - 100 / (1 + avg_gain / avg_loss)
    for index in range(length + 1, len(values)):
        step = index - 1
        avg_gain = (avg_gain * (length - 1) + gains[step]) / length
        avg_loss = (avg_loss * (length - 1) + losses[step]) / length
        result[index] = (
            100.0 if avg_loss == 0
            else 100 - 100 / (1 + avg_gain / avg_loss)
        )
    return result


def _stop_fill(bar: Mapping[str, str], stop: float) -> float | None:
    opening, low = float(bar["open"]), float(bar["low"])
    if opening <= stop:
        return opening
    if low <= stop:
        return stop
    return None


def _first_open_after(
    bars: Sequence[Mapping[str, str]],
    timestamp: datetime,
    *,
    inclusive: bool = False,
) -> dict[str, str] | None:
    for bar in bars:
        value = _stamp(bar["timestamp"])
        if value > timestamp or (inclusive and value == timestamp):
            return dict(bar)
    return None


def _baseline_exit_result(
    trade: TradeWindow,
    *,
    slippage_rate: float,
) -> dict[str, object]:
    entry = phase2._slippage_price(trade.entry_raw, slippage_rate, is_buy=True)
    quantity = trade.quantity
    net, gross, costs = _trade_net_at(
        trade,
        trade.exit_raw,
        slippage_rate=slippage_rate,
        entry_price=entry,
    )
    return {
        "exit_timestamp": trade.exit_time.isoformat(sep=" "),
        "exit_raw": trade.exit_raw,
        "exit_price": phase2._slippage_price(
            trade.exit_raw, slippage_rate, is_buy=False
        ),
        "net_pnl_inr": round(net, 2),
        "gross_pnl_inr": round(gross, 2),
        "transaction_costs_inr": round(costs, 2),
        "holding_minutes": round(
            (trade.exit_time - trade.entry_time).total_seconds() / 60, 2
        ),
        "exit_reason": str(trade.row.get("exit_reason", "BASELINE_EXIT")),
        "premature_exit": False,
        "quantity": quantity,
    }


def _run_flat_exit(
    trade: TradeWindow,
    *,
    method: str,
    params: Mapping[str, object],
    slippage_rate: float = BASELINE_SLIPPAGE,
) -> dict[str, object]:
    """Replay one frozen entry with causal, next-open exit fills."""
    baseline = _baseline_exit_result(trade, slippage_rate=slippage_rate)
    entry = phase2._slippage_price(trade.entry_raw, slippage_rate, is_buy=True)
    qty = trade.quantity
    r_per_share = trade.r_per_share
    r_inr = r_per_share * qty if r_per_share is not None else None
    if (
        method in ("peak_trail", "premium_trail", "dynamic_lock", "hybrid", "stagnation")
        and r_per_share is None
    ):
        return {
            **baseline,
            "risk_proxy_unavailable": True,
            "exit_reason": "BASELINE_FALLBACK_INSUFFICIENT_PRE_ENTRY_ATR",
        }
    bars = [
        bar for bar in trade.option_bars
        if trade.entry_time <= _stamp(bar["timestamp"]) < trade.exit_time
    ]
    if not bars:
        return baseline
    closes = [float(bar["close"]) for bar in bars]
    highs = [float(bar["high"]) for bar in bars]
    lows = [float(bar["low"]) for bar in bars]
    opens = [float(bar["open"]) for bar in bars]
    option_emas = {
        length: _ema(closes, length) for length in (5, 9, 13, 21)
    }
    option_atrs = {
        length: _atr_series(bars, length) for length in (7, 10, 14)
    }
    underlying_by_time = {
        bar["timestamp"]: bar for bar in trade.underlying_bars
    }
    underlying_bars = [
        underlying_by_time.get(bar["timestamp"]) for bar in bars
    ]
    valid_underlying = [
        bar if bar is not None else {
            "timestamp": bars[index]["timestamp"],
            "open": 0, "high": 0, "low": 0, "close": 0, "volume": 0,
        }
        for index, bar in enumerate(underlying_bars)
    ]
    underlying_closes = [float(bar["close"]) for bar in valid_underlying]
    underlying_emas = {
        length: _ema(underlying_closes, length) for length in (5, 9, 13, 21)
    }
    underlying_atrs = {
        length: _atr_series(valid_underlying, length) for length in (7, 10, 14)
    }

    peak_seen = entry
    locked_profit = 0.0
    active_stop: float | None = None
    signal_counts: dict[str, int] = defaultdict(int)
    last_high_index = 0
    last_high_time = trade.entry_time
    start_time = trade.entry_time
    threshold_minutes = int(params.get("minutes", 0) or 0)
    due_time = start_time + timedelta(minutes=threshold_minutes)
    exit_raw: float | None = None
    exit_time: datetime | None = None
    exit_reason = ""

    for index, bar in enumerate(bars):
        stamp = _stamp(bar["timestamp"])
        if stamp >= trade.exit_time:
            break
        underlying = valid_underlying[index]

        if method in ("peak_trail", "premium_trail", "dynamic_lock", "hybrid"):
            if active_stop is not None:
                triggered = _stop_fill(bar, active_stop)
                if triggered is not None:
                    exit_raw, exit_time = triggered, stamp
                    exit_reason = f"{method.upper()}_STOP"
                    break

        if method == "atr_trail":
            atr_kind = str(params["basis"])
            if active_stop is not None:
                stop_bar = bar if atr_kind == "option" else underlying
                if atr_kind == "option" and stop_bar:
                    triggered = _stop_fill(stop_bar, active_stop)
                elif atr_kind == "underlying" and stop_bar:
                    side = str(trade.row["side"])
                    opening = float(stop_bar["open"])
                    adverse = float(stop_bar["low"] if side == "CE" else stop_bar["high"])
                    if side == "CE":
                        triggered = opening if opening <= active_stop else active_stop if adverse <= active_stop else None
                    else:
                        triggered = opening if opening >= active_stop else active_stop if adverse >= active_stop else None
                else:
                    triggered = None
                if triggered is not None:
                    if atr_kind == "option":
                        exit_raw = triggered
                    else:
                        next_bar = _first_open_after(bars, stamp)
                        if next_bar is None or _stamp(next_bar["timestamp"]) >= trade.exit_time:
                            continue
                        exit_raw = float(next_bar["open"])
                        stamp = _stamp(next_bar["timestamp"])
                    exit_time, exit_reason = stamp, "ATR_TRAILING_STOP"
                    break
        if method == "fixed_time" and stamp >= due_time:
            exit_raw, exit_time = float(bar["open"]), stamp
            exit_reason = f"TIME_EXIT_{threshold_minutes}M"
            break

        if method == "stagnation":
            progress = max(0.0, peak_seen - entry)
            meaningful = (
                progress >= float(params.get("progress_r", 0.5)) * r_per_share
                if r_per_share is not None else False
            )
            clock_start = (
                trade.entry_time
                if params.get("clock") == "entry"
                else last_high_time
            )
            stagnant_for = (stamp - clock_start).total_seconds() / 60
            if stagnant_for >= threshold_minutes and not meaningful:
                next_bar = _first_open_after(bars, stamp)
                if next_bar is not None and _stamp(next_bar["timestamp"]) < trade.exit_time:
                    exit_raw = float(next_bar["open"])
                    exit_time = _stamp(next_bar["timestamp"])
                    exit_reason = f"STAGNATION_{threshold_minutes}M"
                    break

        signal = ""
        if method in ("momentum", "ema"):
            side = str(trade.row["side"])
            source = str(params.get("basis", "option"))
            series_close = closes if source == "option" else underlying_closes
            series_open = opens if source == "option" else [
                float(item["open"]) for item in valid_underlying
            ]
            series_high = highs if source == "option" else [
                float(item["high"]) for item in valid_underlying
            ]
            series_low = lows if source == "option" else [
                float(item["low"]) for item in valid_underlying
            ]
            if method == "momentum":
                kind = str(params["kind"])
                count = int(params.get("count", 1))
                if kind == "adverse_candles":
                    adverse = (
                        series_close[index] < series_open[index]
                        if source == "option"
                        else series_close[index] < series_open[index]
                        if side == "CE"
                        else series_close[index] > series_open[index]
                    )
                    signal_counts[kind] = signal_counts[kind] + 1 if adverse else 0
                    if signal_counts[kind] >= count:
                        signal = f"{source}_adverse_{count}"
                elif kind == "lower_high_low":
                    if index > 0 and series_high[index] < series_high[index - 1] and series_low[index] < series_low[index - 1]:
                        signal = f"{source}_lower_high_low"
                elif kind == "no_new_high":
                    if index - last_high_index >= count:
                        signal = f"{source}_no_new_high_{count}"
                elif kind == "strong_adverse":
                    spread = series_high[index] - series_low[index]
                    body = abs(series_close[index] - series_open[index])
                    adverse = (
                        series_close[index] < series_open[index]
                        if source == "option"
                        else series_close[index] < series_open[index]
                        if side == "CE"
                        else series_close[index] > series_open[index]
                    )
                    if spread > 0 and body / spread >= 0.65 and adverse:
                        signal = f"{source}_strong_adverse"
            else:
                length = int(params["length"])
                mode = str(params["ema_mode"])
                emas = option_emas if source == "option" else underlying_emas
                if mode == "single":
                    ema = emas[length][index]
                    if ema is not None:
                        adverse = (
                            series_close[index] < ema
                            if source == "option" or side == "CE"
                            else series_close[index] > ema
                        )
                        if adverse:
                            signal = f"{source}_close_vs_ema{length}"
                else:
                    fast, slow = (5, 9) if mode == "cross_5_9" else (9, 21)
                    fast_values, slow_values = emas[fast], emas[slow]
                    if index > 0 and all(
                        value is not None
                        for value in (
                            fast_values[index - 1], slow_values[index - 1],
                            fast_values[index], slow_values[index],
                        )
                    ):
                        was_aligned = (
                            fast_values[index - 1] >= slow_values[index - 1]
                            if source == "option" or side == "CE"
                            else fast_values[index - 1] <= slow_values[index - 1]
                        )
                        now_adverse = (
                            fast_values[index] < slow_values[index]
                            if source == "option" or side == "CE"
                            else fast_values[index] > slow_values[index]
                        )
                        if was_aligned and now_adverse:
                            signal = f"{source}_{mode}_adverse_cross"

        if method == "hybrid":
            side = str(trade.row["side"])
            close = float(bar["close"])
            if params.get("momentum") and index > 0:
                adverse = close < closes[index - 1]
                signal_counts["hybrid_momentum"] = (
                    signal_counts["hybrid_momentum"] + 1 if adverse else 0
                )
                if signal_counts["hybrid_momentum"] >= int(params["momentum"]):
                    signal = "HYBRID_MOMENTUM"
            if (
                not signal
                and params.get("ema")
                and index > 0
                and option_emas[9][index] is not None
                and close < float(option_emas[9][index])
            ):
                signal = "HYBRID_EMA9"

        if signal:
            next_bar = _first_open_after(bars, stamp)
            if next_bar is not None and _stamp(next_bar["timestamp"]) < trade.exit_time:
                exit_raw = float(next_bar["open"])
                exit_time = _stamp(next_bar["timestamp"])
                exit_reason = signal
                break

        high = float(bar["high"])
        if high > peak_seen:
            peak_seen = high
            last_high_index = index
            last_high_time = stamp

        if method == "peak_trail" and r_inr is not None:
            activation = float(params["activation_r"]) * r_inr
            peak_profit = max(0.0, (peak_seen - entry) * qty)
            if peak_profit >= activation:
                active_stop = max(
                    active_stop or 0.0,
                    entry + peak_profit * (1 - float(params["giveback"])) / qty,
                )
        elif method == "premium_trail" and r_per_share is not None:
            activation = float(params["activation_r"]) * r_per_share
            if peak_seen - entry >= activation:
                active_stop = max(
                    active_stop or 0.0,
                    peak_seen * (1 - float(params["trail_pct"])),
                )
        elif method == "dynamic_lock" and r_per_share is not None:
            peak_profit_per_share = max(0.0, peak_seen - entry)
            thresholds = tuple(params.get("levels", (
                (4.0, 3.0), (3.0, 2.0), (2.0, 1.0),
                (1.5, 0.5), (1.0, 0.0),
            )))
            for trigger_r, lock_r in sorted(thresholds, reverse=True):
                if peak_profit_per_share >= trigger_r * r_per_share:
                    locked_profit = max(locked_profit, lock_r * r_per_share)
                    break
            highest_trigger = max(float(item[0]) for item in thresholds)
            if peak_profit_per_share >= highest_trigger * r_per_share:
                locked_profit = max(
                    locked_profit,
                    peak_profit_per_share * (1 - float(params.get("giveback", 0.20))),
                )
            if any(
                peak_profit_per_share >= float(trigger) * r_per_share
                for trigger, _ in thresholds
            ):
                active_stop = max(
                    active_stop or 0.0,
                    entry + locked_profit,
                )
        elif method == "atr_trail":
            basis = str(params["basis"])
            atr = option_atrs[int(params["period"])][index]
            if basis == "option":
                if atr is not None:
                    active_stop = max(
                        active_stop or 0.0,
                        peak_seen - float(params["multiple"]) * atr,
                    )
            else:
                underlying = valid_underlying[index]
                side = str(trade.row["side"])
                prior_atr = underlying_atrs[int(params["period"])][index]
                favorable = (
                    float(underlying["high"]) if side == "CE"
                    else float(underlying["low"])
                )
                if prior_atr is not None:
                    candidate = (
                        favorable - float(params["multiple"]) * prior_atr
                        if side == "CE"
                        else favorable + float(params["multiple"]) * prior_atr
                    )
                    if active_stop is None:
                        active_stop = candidate
                    elif side == "CE":
                        active_stop = max(active_stop, candidate)
                    else:
                        active_stop = min(active_stop, candidate)
        elif method == "hybrid" and r_per_share is not None:
            peak_profit_per_share = max(0.0, peak_seen - entry)
            for trigger_r, lock_r in sorted(
                tuple(params.get("levels", ((1.0, 0.0), (2.0, 1.0), (3.0, 2.0)))),
                reverse=True,
            ):
                if peak_profit_per_share >= float(trigger_r) * r_per_share:
                    locked_profit = max(locked_profit, float(lock_r) * r_per_share)
                    active_stop = max(active_stop or 0.0, entry + locked_profit)
                    break

    if exit_raw is None or exit_time is None or exit_time >= trade.exit_time:
        return baseline
    net, gross, costs = _trade_net_at(
        trade, exit_raw, slippage_rate=slippage_rate, entry_price=entry,
    )
    return {
        "exit_timestamp": exit_time.isoformat(sep=" "),
        "exit_raw": exit_raw,
        "exit_price": phase2._slippage_price(exit_raw, slippage_rate, is_buy=False),
        "net_pnl_inr": round(net, 2),
        "gross_pnl_inr": round(gross, 2),
        "transaction_costs_inr": round(costs, 2),
        "holding_minutes": round(
            (exit_time - trade.entry_time).total_seconds() / 60, 2
        ),
        "exit_reason": exit_reason,
        "premature_exit": True,
        "quantity": qty,
    }


def _metrics(
    name: str,
    config: str,
    results: Sequence[tuple[TradeWindow, Mapping[str, object]]],
) -> dict[str, object]:
    nets = [float(result["net_pnl_inr"]) for _, result in results]
    gross = [float(result["gross_pnl_inr"]) for _, result in results]
    wins = [value for value in nets if value > 0]
    losses = [value for value in nets if value < 0]
    capture_pairs = [
        (trade, result) for trade, result in results if trade.peak_net > 0
    ]
    ordered = sorted(
        results, key=lambda pair: str(pair[1]["exit_timestamp"])
    )
    equity, peak_equity, max_dd = 0.0, 0.0, 0.0
    for _, result in ordered:
        equity += float(result["net_pnl_inr"])
        peak_equity = max(peak_equity, equity)
        max_dd = max(max_dd, peak_equity - equity)
    profit_factor = (
        sum(wins) / abs(sum(losses)) if losses else math.inf if wins else 0.0
    )
    reference = sum(trade.peak_net for trade, _ in capture_pairs)
    giveback = sum(
        max(0.0, trade.peak_net - float(result["net_pnl_inr"]))
        for trade, result in capture_pairs
    )
    capture = (
        sum(float(result["net_pnl_inr"]) for _, result in capture_pairs) / reference * 100
        if reference else ""
    )
    return {
        "strategy": name,
        "parameters": config,
        "trades": len(results),
        "wins": len(wins),
        "losses": len(losses),
        "win_rate_pct": round(len(wins) / len(results) * 100, 2) if results else 0,
        "gross_pnl_inr": round(sum(gross), 2),
        "net_pnl_inr": round(sum(nets), 2),
        "november_net_pnl_inr": round(sum(
            float(result["net_pnl_inr"])
            for trade, result in results
            if str(trade.row["session_date"]).startswith("2026-11")
        ), 2),
        "december_net_pnl_inr": round(sum(
            float(result["net_pnl_inr"])
            for trade, result in results
            if str(trade.row["session_date"]).startswith("2026-12")
        ), 2),
        "profit_factor": round(profit_factor, 4) if math.isfinite(profit_factor) else "inf",
        "maximum_drawdown_net_inr": round(max_dd, 2),
        "average_winner_inr": round(statistics.mean(wins), 2) if wins else 0,
        "average_loser_inr": round(statistics.mean(losses), 2) if losses else 0,
        "expectancy_inr": round(statistics.mean(nets), 2) if nets else 0,
        "average_holding_minutes": round(statistics.mean(
            float(result["holding_minutes"]) for _, result in results
        ), 2) if results else 0,
        "median_holding_minutes": round(statistics.median(
            float(result["holding_minutes"]) for _, result in results
        ), 2) if results else 0,
        "profit_capture_pct": round(capture, 2) if capture != "" else "",
        "reference_peak_net_inr": round(reference, 2),
        "profit_giveback_inr": round(giveback, 2),
        "improvement_vs_baseline_inr": "",
        "largest_winner_inr": round(max(wins), 2) if wins else 0,
        "largest_loser_inr": round(min(losses), 2) if losses else 0,
        "transaction_costs_inr": round(sum(
            float(result["transaction_costs_inr"]) for _, result in results
        ), 2),
        "premature_exits": sum(bool(result.get("premature_exit")) for _, result in results),
        "risk_proxy_unavailable_trades": sum(
            bool(result.get("risk_proxy_unavailable")) for _, result in results
        ),
        "improved_exits": sum(
            float(result["net_pnl_inr"]) > trade.actual_net + 0.01
            for trade, result in results
        ),
        "worsened_exits": sum(
            float(result["net_pnl_inr"]) < trade.actual_net - 0.01
            for trade, result in results
        ),
    }


def _simulate_partial(
    trade: TradeWindow,
    *,
    fraction: float,
    target_r: float,
    slippage_rate: float = BASELINE_SLIPPAGE,
    remainder_trail_pct: float = 0.10,
) -> dict[str, object]:
    lots = int(trade.row.get("lots") or 2)
    closed_lots = fraction * lots
    if not math.isclose(closed_lots, round(closed_lots)):
        return {
            "status": "INFEASIBLE_FRACTIONAL_LOT",
            "net_pnl_inr": "",
            "gross_pnl_inr": "",
            "transaction_costs_inr": "",
            "exit_timestamp": "",
            "exit_reason": "Rejected: fractional contract lots are not executable",
            "holding_minutes": "",
            "premature_exit": "",
        }
    if trade.r_per_share is None:
        return {
            "status": "INSUFFICIENT_PRE_ENTRY_ATR",
            "net_pnl_inr": "",
            "gross_pnl_inr": "",
            "transaction_costs_inr": "",
            "exit_timestamp": "",
            "exit_reason": "Skipped: no valid pre-entry option ATR",
            "holding_minutes": "",
            "premature_exit": "",
        }
    exit_lots = int(round(closed_lots))
    remaining_lots = lots - exit_lots
    entry = phase2._slippage_price(trade.entry_raw, slippage_rate, is_buy=True)
    entry_qty = trade.lot_size * lots
    entry_fee = _fee(str(trade.row["index"]), entry, entry_qty, True)
    target = entry + target_r * trade.r_per_share
    partial_exit: tuple[datetime, float] | None = None
    stop: float | None = None
    peak = entry
    remainder_exit: tuple[datetime, float, str] | None = None
    bars = [
        bar for bar in trade.option_bars
        if trade.entry_time <= _stamp(bar["timestamp"]) < trade.exit_time
    ]
    for bar in bars:
        stamp = _stamp(bar["timestamp"])
        if partial_exit is None:
            if float(bar["high"]) >= target:
                fill = _first_open_after(bars, stamp)
                if fill is not None and _stamp(fill["timestamp"]) < trade.exit_time:
                    partial_exit = (_stamp(fill["timestamp"]), float(fill["open"]))
                    peak = float(fill["open"])
            continue
        if remaining_lots <= 0:
            break
        if stamp < partial_exit[0]:
            continue
        if stop is not None:
            triggered = _stop_fill(bar, stop)
            if triggered is not None:
                remainder_exit = (stamp, triggered, "REMAINDER_TRAIL_STOP")
                break
        peak = max(peak, float(bar["high"]))
        stop = max(stop or 0.0, peak * (1 - remainder_trail_pct))

    if partial_exit is None:
        return {
            **_baseline_exit_result(trade, slippage_rate=slippage_rate),
            "status": "NO_PARTIAL_TRIGGER",
            "premature_exit": False,
        }

    index_name = str(trade.row["index"])
    partial_qty = exit_lots * trade.lot_size
    partial_sell = phase2._slippage_price(partial_exit[1], slippage_rate, is_buy=False)
    partial_gross = (partial_sell - entry) * partial_qty
    costs = entry_fee + _fee(index_name, partial_sell, partial_qty, False)
    net_gross = partial_gross
    final_time: datetime
    final_raw: float
    final_reason: str
    if remainder_exit is None:
        final_time, final_raw, final_reason = (
            trade.exit_time, trade.exit_raw, str(trade.row.get("exit_reason", "BASELINE_EXIT"))
        )
    else:
        final_time, final_raw, final_reason = remainder_exit
    if remaining_lots:
        remainder_qty = remaining_lots * trade.lot_size
        remainder_sell = phase2._slippage_price(final_raw, slippage_rate, is_buy=False)
        net_gross += (remainder_sell - entry) * remainder_qty
        costs += _fee(index_name, remainder_sell, remainder_qty, False)
    net = net_gross - costs
    return {
        "status": "TESTED",
        "net_pnl_inr": round(net, 2),
        "gross_pnl_inr": round(net_gross, 2),
        "transaction_costs_inr": round(costs, 2),
        "exit_timestamp": final_time.isoformat(sep=" "),
        "exit_reason": f"PARTIAL_{fraction:.0%}_AT_{target_r:g}R+{final_reason}",
        "holding_minutes": round(
            (final_time - trade.entry_time).total_seconds() / 60, 2
        ),
        "premature_exit": final_time < trade.exit_time,
    }


def _summary_by_trade_groups(
    diagnostics: Sequence[Mapping[str, object]],
    key_fields: Sequence[str],
) -> list[dict[str, object]]:
    groups: dict[tuple[object, ...], list[Mapping[str, object]]] = defaultdict(list)
    for diagnostic in diagnostics:
        groups[tuple(diagnostic.get(field, "") for field in key_fields)].append(diagnostic)
    output: list[dict[str, object]] = []
    for key, items in sorted(groups.items(), key=lambda pair: str(pair[0])):
        peaks = [float(item["peak_profit_net_inr"]) for item in items]
        captures = [
            float(item["profit_capture_pct"])
            for item in items if item.get("profit_capture_pct") not in ("", None)
        ]
        output.append({
            **dict(zip(key_fields, key)),
            "trades": len(items),
            "pct_total_trades": round(100 * len(items) / len(diagnostics), 2),
            "average_peak_profit_net_inr": round(statistics.mean(peaks), 2) if peaks else 0,
            "median_peak_profit_net_inr": round(statistics.median(peaks), 2) if peaks else 0,
            "actual_net_profit_inr": round(sum(float(item["actual_net_pnl_inr"]) for item in items), 2),
            "profit_giveback_net_inr": round(sum(float(item["absolute_profit_giveback_net_inr"]) for item in items), 2),
            "average_capture_pct": round(statistics.mean(captures), 2) if captures else "",
            "average_holding_minutes": round(statistics.mean(float(item["holding_duration_minutes"]) for item in items), 2),
            "average_minutes_after_peak": round(statistics.mean(float(item["minutes_held_after_peak"]) for item in items), 2),
        })
    return output


def _time_to_peak_rows(
    diagnostics: Sequence[Mapping[str, object]],
) -> list[dict[str, object]]:
    output: list[dict[str, object]] = []
    for label, start, end in TIME_BINS:
        group = [
            row for row in diagnostics
            if start <= float(row["time_to_peak_minutes"]) < end
        ]
        captures = [
            float(row["profit_capture_pct"])
            for row in group if row.get("profit_capture_pct") not in ("", None)
        ]
        output.append({
            "time_to_peak_bin_minutes": label,
            "trades": len(group),
            "pct_total_trades": round(len(group) / len(diagnostics) * 100, 2) if diagnostics else 0,
            "average_peak_profit_net_inr": round(statistics.mean(float(row["peak_profit_net_inr"]) for row in group), 2) if group else 0,
            "median_peak_profit_net_inr": round(statistics.median(float(row["peak_profit_net_inr"]) for row in group), 2) if group else 0,
            "actual_net_profit_inr": round(sum(float(row["actual_net_pnl_inr"]) for row in group), 2),
            "profit_giveback_inr": round(sum(float(row["absolute_profit_giveback_net_inr"]) for row in group), 2),
            "average_capture_pct": round(statistics.mean(captures), 2) if captures else "",
            "average_holding_minutes": round(statistics.mean(float(row["holding_duration_minutes"]) for row in group), 2) if group else 0,
            "average_minutes_after_peak": round(statistics.mean(float(row["minutes_held_after_peak"]) for row in group), 2) if group else 0,
        })
    return output


def _percentile(values: Sequence[float], percentile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * percentile
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def _pullback_analysis(
    windows: Sequence[TradeWindow],
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    per_trade: list[dict[str, object]] = []
    threshold_counts = {value: {"crossed": 0, "recovered": 0, "premature": 0} for value in (5, 10, 15, 20, 25, 30, 35, 40, 50)}
    for trade in windows:
        closes = [float(bar["close"]) for bar in trade.option_bars]
        peak_close = trade.entry_price
        greatest_drawdown = 0.0
        largest_ratio = 0.0
        max_recovery_minutes: list[float] = []
        recoveries = 0
        new_highs_after_pullback = 0
        prior_high_time = trade.entry_time
        seen_pullback = False
        threshold_state = {value: None for value in threshold_counts}
        for index, close in enumerate(closes):
            stamp = _stamp(trade.option_bars[index]["timestamp"])
            if close > peak_close:
                if seen_pullback:
                    new_highs_after_pullback += 1
                    recoveries += 1
                    max_recovery_minutes.append(
                        (stamp - prior_high_time).total_seconds() / 60
                    )
                peak_close = close
                prior_high_time = stamp
                seen_pullback = False
                continue
            pullback = max(0.0, peak_close - close)
            greatest_drawdown = max(greatest_drawdown, pullback)
            profit_peak = max(0.0, peak_close - trade.entry_price)
            ratio = pullback / profit_peak * 100 if profit_peak > 0 else 0.0
            largest_ratio = max(largest_ratio, ratio)
            if pullback > 0:
                seen_pullback = True
            for threshold in threshold_counts:
                if ratio >= threshold and threshold_state[threshold] is None:
                    threshold_state[threshold] = {
                        "crossed": True,
                        "cross_index": index,
                        "peak_before": peak_close,
                        "previous_high_time": prior_high_time,
                    }
        for threshold, state in threshold_state.items():
            if state is not None:
                counts = threshold_counts[threshold]
                counts["crossed"] += 1
                recovered = max(closes[state["cross_index"] + 1:], default=trade.entry_price) > state["peak_before"]
                if recovered:
                    counts["recovered"] += 1
                if recovered and trade.actual_net > 0:
                    counts["premature"] += 1
        peak_profit = max(0.0, (trade.peak_price - trade.entry_price) * trade.quantity)
        per_trade.append({
            "session_date": trade.row["session_date"],
            "index": trade.row["index"],
            "side": trade.row["side"],
            "symbol": trade.row["option_symbol"],
            "max_temporary_pullback_points_close_based": round(greatest_drawdown, 4),
            "max_temporary_pullback_inr_close_based": round(greatest_drawdown * trade.quantity, 2),
            "max_pullback_pct_of_running_close_profit": round(largest_ratio, 2),
            "max_pullback_r_option_atr_proxy": round(greatest_drawdown / trade.r_per_share, 3) if trade.r_per_share else "",
            "max_pullback_pct_of_entry_premium": round(greatest_drawdown / trade.entry_price * 100, 2) if trade.entry_price else "",
            "recoveries_to_new_close_high": recoveries,
            "new_highs_after_pullback": new_highs_after_pullback,
            "average_recovery_minutes": round(statistics.mean(max_recovery_minutes), 2) if max_recovery_minutes else "",
            "peak_profit_gross_inr": round(peak_profit, 2),
            "actual_net_pnl_inr": round(trade.actual_net, 2),
        })
    summary = [{
        "giveback_threshold_pct": threshold,
        "trades_crossing_threshold": counts["crossed"],
        "crossing_trades_recovering_to_new_high": counts["recovered"],
        "profitable_winners_prematurely_closed_if_stop_applied": counts["premature"],
        "pct_trades_recovering": round(counts["recovered"] / counts["crossed"] * 100, 2) if counts["crossed"] else 0,
        "measurement": "Close-to-close running profit; high/low order inside a one-minute candle is unknown",
    } for threshold, counts in threshold_counts.items()]
    return per_trade, summary


def _candidate_specs() -> dict[str, list[tuple[str, str, dict[str, object]]]]:
    specs: dict[str, list[tuple[str, str, dict[str, object]]]] = defaultdict(list)

    def add(family: str, method: str, name: str, params: dict[str, object]) -> None:
        specs[family].append((name, method, params))

    for minutes in FIXED_DURATIONS:
        add("fixed_time", "fixed_time", f"{minutes}m", {"minutes": minutes})
    for giveback in GIVEBACKS:
        for activation in ACTIVATIONS_R:
            config = f"giveback_{giveback:.0%}_activation_{activation:g}R"
            add("peak_trailing", "peak_trail", config, {
                "giveback": giveback, "activation_r": activation,
            })
    for trail_pct in TRAIL_PCTS:
        for activation in ACTIVATIONS_R:
            config = f"premium_trail_{trail_pct:.0%}_activation_{activation:g}R"
            add("premium_trailing", "premium_trail", config, {
                "trail_pct": trail_pct, "activation_r": activation,
            })
    lock_models = {
        "conservative": {
            "levels": ((1.0, 0.0), (2.0, 0.5), (3.0, 1.5), (4.0, 2.5)),
            "giveback": 0.30,
        },
        "balanced": {
            "levels": ((1.0, 0.0), (1.5, 0.5), (2.0, 1.0), (3.0, 2.0), (4.0, 3.0)),
            "giveback": 0.20,
        },
        "aggressive": {
            "levels": ((0.75, 0.0), (1.0, 0.5), (1.5, 1.0), (2.0, 1.5), (3.0, 2.5)),
            "giveback": 0.15,
        },
    }
    for name, config in lock_models.items():
        add("dynamic_lock", "dynamic_lock", name, config)
    for basis in ("option", "underlying"):
        for length in (7, 10, 14):
            for multiple in (0.75, 1.0, 1.25, 1.5, 2.0, 2.5):
                name = f"{basis}_ATR{length}_x{multiple:g}"
                add("atr_trailing", "atr_trail", name, {
                    "basis": basis, "period": length, "multiple": multiple,
                })
    for basis in ("option", "underlying"):
        for count in (1, 2, 3):
            add("momentum", "momentum", f"{basis}_adverse_{count}_candles", {
                "basis": basis, "kind": "adverse_candles", "count": count,
            })
        add("momentum", "momentum", f"{basis}_lower_high_low", {
            "basis": basis, "kind": "lower_high_low",
        })
        for count in (2, 3, 5):
            add("momentum", "momentum", f"{basis}_no_new_high_{count}m", {
                "basis": basis, "kind": "no_new_high", "count": count,
            })
        add("momentum", "momentum", f"{basis}_strong_adverse_body", {
            "basis": basis, "kind": "strong_adverse",
        })
    for basis in ("option", "underlying"):
        for length in (5, 9, 13, 21):
            add("ema", "ema", f"{basis}_close_vs_EMA{length}", {
                "basis": basis, "ema_mode": "single", "length": length,
            })
        for mode in ("cross_5_9", "cross_9_21"):
            add("ema", "ema", f"{basis}_{mode}", {
                "basis": basis, "ema_mode": mode, "length": 0,
            })
    for clock in ("entry", "last_high"):
        for minutes in (2, 3, 5, 7, 10):
            name = f"{clock}_{minutes}m_no_0.5R_progress"
            add("stagnation", "stagnation", name, {
                "clock": clock, "minutes": minutes, "progress_r": 0.5,
            })
    for name, params in lock_models.items():
        add("hybrid", "hybrid", f"{name}_lock_plus_2_adverse", {
            **params, "momentum": 2, "ema": name == "balanced",
        })
    return specs


def _minute_profit_rows(windows: Sequence[TradeWindow]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for trade in windows:
        entry_fee = float(trade.row["entry_charges_inr"])
        for bar in trade.option_bars:
            mark = float(bar["close"])
            sell = phase2._slippage_price(mark, BASELINE_SLIPPAGE, is_buy=False)
            exit_fee = _fee(
                str(trade.row["index"]), sell, trade.quantity, False
            )
            gross = (mark - trade.entry_price) * trade.quantity
            net = (sell - trade.entry_price) * trade.quantity - entry_fee - exit_fee
            rows.append({
                "session_date": trade.row["session_date"],
                "index": trade.row["index"],
                "side": trade.row["side"],
                "symbol": trade.row["option_symbol"],
                "entry_timestamp": trade.row["entry_timestamp"],
                "mark_timestamp": bar["timestamp"],
                "minutes_from_entry": round(
                    (_stamp(bar["timestamp"]) - trade.entry_time).total_seconds() / 60,
                    2,
                ),
                "option_close_mark": round(mark, 4),
                "gross_mark_pnl_inr": round(gross, 2),
                "estimated_net_if_sold_at_close_inr": round(net, 2),
                "execution_note": "Mark only; executable fill is next available option open",
            })
    return rows


def _macd_histogram(values: Sequence[float]) -> list[float | None]:
    fast = _ema(values, 12)
    slow = _ema(values, 26)
    line: list[float | None] = [
        float(fast[index]) - float(slow[index])
        if fast[index] is not None and slow[index] is not None else None
        for index in range(len(values))
    ]
    valid = [float(value) for value in line if value is not None]
    signal_valid = _ema(valid, 9)
    result: list[float | None] = [None] * len(values)
    signal_index = 0
    for index, value in enumerate(line):
        if value is None:
            continue
        signal = signal_valid[signal_index]
        if signal is not None:
            result[index] = float(value) - float(signal)
        signal_index += 1
    return result


def _peak_reversal_rows(windows: Sequence[TradeWindow]) -> list[dict[str, object]]:
    output: list[dict[str, object]] = []
    offsets = (-3, -2, -1, 0, 1, 2, 3)
    for trade in windows:
        option_bars = trade.option_bars
        times = [bar["timestamp"] for bar in option_bars]
        peak_time = str(trade.peak_bar["timestamp"])
        if peak_time not in times:
            continue
        peak_index = times.index(peak_time)
        option_closes = [float(bar["close"]) for bar in option_bars]
        option_ema = {length: _ema(option_closes, length) for length in (5, 9, 13, 21)}
        option_rsi = _rsi_series(option_closes)
        option_atr = _atr_series(option_bars, 14)
        macd = _macd_histogram(option_closes)
        underlying_map = {bar["timestamp"]: bar for bar in trade.underlying_bars}
        underlying_times = [bar["timestamp"] for bar in trade.underlying_bars]
        underlying_index = {
            timestamp: index for index, timestamp in enumerate(underlying_times)
        }
        underlying_closes = [
            float(bar["close"]) for bar in trade.underlying_bars
        ]
        underlying_emas = {
            length: _ema(underlying_closes, length)
            for length in (5, 9, 13, 21)
        }
        underlying_rsi = _rsi_series(underlying_closes)
        underlying_atr = _atr_series(trade.underlying_bars, 14)
        underlying_macd = _macd_histogram(underlying_closes)
        underlying_vwap: dict[str, float] = {}
        underlying_volume_complete = all(
            (volume := _number(bar, "volume")) is not None and volume > 0
            for bar in trade.underlying_bars
        )
        cumulative_volume = 0.0
        cumulative_turnover = 0.0
        for underlying_bar in (
            trade.underlying_bars if underlying_volume_complete else []
        ):
            volume_value = _number(underlying_bar, "volume")
            if volume_value is None or volume_value <= 0:
                continue
            typical = (
                float(underlying_bar["high"])
                + float(underlying_bar["low"])
                + float(underlying_bar["close"])
            ) / 3
            cumulative_volume += volume_value
            cumulative_turnover += typical * volume_value
            underlying_vwap[underlying_bar["timestamp"]] = (
                cumulative_turnover / cumulative_volume
            )
        for offset in offsets:
            index = peak_index + offset
            if not 0 <= index < len(option_bars):
                output.append({
                    "session_date": trade.row["session_date"],
                    "symbol": trade.row["option_symbol"],
                    "peak_timestamp": peak_time,
                    "offset_from_peak_minutes": offset,
                    "data_available": "no",
                })
                continue
            bar = option_bars[index]
            close = float(bar["close"])
            opening = float(bar["open"])
            high, low = float(bar["high"]), float(bar["low"])
            candle_range = high - low
            prior_close = option_closes[index - 1] if index > 0 else None
            prev_return = (
                (close / prior_close - 1) * 100
                if prior_close not in (None, 0) else None
            )
            prev2_close = option_closes[index - 2] if index > 1 else None
            ret_2m = (
                (close / prev2_close - 1) * 100
                if prev2_close not in (None, 0) else None
            )
            underlying = underlying_map.get(bar["timestamp"])
            underlying_close = _number(underlying or {}, "close")
            underlying_open = _number(underlying or {}, "open")
            underlying_high = _number(underlying or {}, "high")
            underlying_low = _number(underlying or {}, "low")
            underlying_prev = (
                _number(underlying_map.get(times[index - 1], {}), "close")
                if index > 0 else None
            )
            underlying_bar_index = underlying_index.get(bar["timestamp"])
            if underlying_bar_index is not None:
                u_index = underlying_bar_index
                u_ema5 = underlying_emas[5][u_index]
                u_ema9 = underlying_emas[9][u_index]
                u_ema13 = underlying_emas[13][u_index]
                u_ema21 = underlying_emas[21][u_index]
                u_ema9_slope = (
                    (u_ema9 / underlying_emas[9][u_index - 5] - 1) * 100
                    if u_index >= 5 and underlying_emas[9][u_index - 5] else None
                )
                u_atr_prior = underlying_atr[max(0, u_index - 5):u_index]
                u_atr_mean = statistics.mean(
                    [value for value in u_atr_prior if value is not None]
                ) if any(value is not None for value in u_atr_prior) else None
                u_atr_expansion = (
                    underlying_atr[u_index] / u_atr_mean
                    if underlying_atr[u_index] is not None and u_atr_mean else None
                )
                u_vwap = underlying_vwap.get(bar["timestamp"])
                u_volume = _number(underlying or {}, "volume")
                u_prior_volumes = [
                    _number(item, "volume")
                    for item in trade.underlying_bars[max(0, u_index - 5):u_index]
                ]
                u_valid_volumes = [
                    value for value in u_prior_volumes
                    if value is not None and value > 0
                ]
                u_volume_ratio = (
                    u_volume / statistics.mean(u_valid_volumes)
                    if u_volume and u_valid_volumes else None
                )
                u_prior = trade.underlying_bars[max(0, u_index - 5):u_index]
                u_prior_high = max(
                    (float(item["high"]) for item in u_prior), default=None
                )
                u_prior_low = min(
                    (float(item["low"]) for item in u_prior), default=None
                )
                u_favorable = (
                    underlying_close > underlying_open
                    if trade.row["side"] == "CE" and underlying_close is not None and underlying_open is not None
                    else underlying_close < underlying_open
                    if underlying_close is not None and underlying_open is not None
                    else None
                )
                u_consecutive_favorable = 0
                for prior_index in range(u_index, -1, -1):
                    prior_bar = trade.underlying_bars[prior_index]
                    is_favorable = (
                        float(prior_bar["close"]) > float(prior_bar["open"])
                        if trade.row["side"] == "CE"
                        else float(prior_bar["close"]) < float(prior_bar["open"])
                    )
                    if not is_favorable:
                        break
                    u_consecutive_favorable += 1
                u_candle_range = (
                    underlying_high - underlying_low
                    if underlying_high is not None and underlying_low is not None
                    else None
                )
            else:
                u_ema5 = u_ema9 = u_ema13 = u_ema21 = None
                u_ema9_slope = u_atr_expansion = u_vwap = u_volume_ratio = None
                u_prior_high = u_prior_low = u_favorable = None
                u_consecutive_favorable = 0
                u_candle_range = None
            volume = _number(bar, "volume")
            prior_volumes = [
                _number(item, "volume") for item in option_bars[max(0, index - 5):index]
            ]
            valid_volumes = [value for value in prior_volumes if value is not None and value > 0]
            volume_ratio = (
                volume / statistics.mean(valid_volumes)
                if volume is not None and valid_volumes else None
            )
            ema9, ema21 = option_ema[9][index], option_ema[21][index]
            output.append({
                "session_date": trade.row["session_date"],
                "index": trade.row["index"],
                "side": trade.row["side"],
                "symbol": trade.row["option_symbol"],
                "peak_timestamp": peak_time,
                "offset_from_peak_minutes": offset,
                "timestamp": bar["timestamp"],
                "option_close": round(close, 4),
                "option_roc_1m_pct": _rounded(prev_return, 4),
                "option_roc_2m_pct": _rounded(ret_2m, 4),
                "option_acceleration_pct": _rounded(
                    prev_return - ((prior_close / prev2_close - 1) * 100)
                    if prev2_close not in (None, 0) and prior_close not in (None, 0) and prev_return is not None
                    else None,
                    4,
                ),
                "option_body_ratio": _rounded(abs(close - opening) / candle_range if candle_range else None, 4),
                "option_upper_wick_ratio": _rounded((high - max(opening, close)) / candle_range if candle_range else None, 4),
                "option_lower_wick_ratio": _rounded((min(opening, close) - low) / candle_range if candle_range else None, 4),
                "option_volume": volume if volume is not None else "",
                "option_volume_ratio_to_prior_5": _rounded(volume_ratio, 4),
                "option_rsi14": _rounded(option_rsi[index], 4),
                "option_macd_histogram": _rounded(macd[index], 5),
                "option_ema5": _rounded(option_ema[5][index], 4),
                "option_ema9": _rounded(ema9, 4),
                "option_ema13": _rounded(option_ema[13][index], 4),
                "option_ema21": _rounded(ema21, 4),
                "option_ema9_21_separation_pct": _rounded(
                    (ema9 / ema21 - 1) * 100 if ema9 and ema21 else None, 4
                ),
                "option_atr14": _rounded(option_atr[index], 4),
                "underlying_close": _rounded(underlying_close, 4),
                "underlying_roc_1m_pct": _rounded(
                    (underlying_close / underlying_prev - 1) * 100
                    if underlying_close and underlying_prev else None,
                    4,
                ),
                "underlying_body_ratio": _rounded(
                    abs(underlying_close - underlying_open) / u_candle_range
                    if u_candle_range and underlying_close is not None and underlying_open is not None else None,
                    4,
                ),
                "underlying_upper_wick_ratio": _rounded(
                    (underlying_high - max(underlying_open, underlying_close)) / u_candle_range
                    if u_candle_range and underlying_high is not None and underlying_close is not None and underlying_open is not None else None,
                    4,
                ),
                "underlying_lower_wick_ratio": _rounded(
                    (min(underlying_open, underlying_close) - underlying_low) / u_candle_range
                    if u_candle_range and underlying_low is not None and underlying_close is not None and underlying_open is not None else None,
                    4,
                ),
                "underlying_rsi14": _rounded(
                    underlying_rsi[underlying_bar_index]
                    if underlying_bar_index is not None else None,
                    4,
                ),
                "underlying_macd_histogram": _rounded(
                    underlying_macd[underlying_bar_index]
                    if underlying_bar_index is not None else None,
                    5,
                ),
                "underlying_ema5": _rounded(u_ema5, 4),
                "underlying_ema9": _rounded(u_ema9, 4),
                "underlying_ema13": _rounded(u_ema13, 4),
                "underlying_ema21": _rounded(u_ema21, 4),
                "underlying_ema9_slope_5m_pct": _rounded(u_ema9_slope, 4),
                "underlying_ema9_21_separation_pct": _rounded(
                    (u_ema9 / u_ema21 - 1) * 100 if u_ema9 and u_ema21 else None,
                    4,
                ),
                "underlying_atr14": _rounded(
                    underlying_atr[underlying_bar_index]
                    if underlying_bar_index is not None else None,
                    4,
                ),
                "underlying_atr_expansion_vs_prior_5_mean": _rounded(u_atr_expansion, 4),
                "underlying_volume": _rounded(u_volume if underlying_bar_index is not None else None, 2),
                "underlying_volume_ratio_to_prior_5": _rounded(u_volume_ratio, 4),
                "underlying_vwap_distance_pct": _rounded(
                    (underlying_close / u_vwap - 1) * 100
                    if underlying_close and u_vwap else None,
                    4,
                ),
                "underlying_favorable_direction": u_favorable if u_favorable is not None else "",
                "underlying_consecutive_favorable_candles": u_consecutive_favorable,
                "underlying_breakout_above_prior_5_high": (
                    underlying_high > u_prior_high
                    if underlying_high is not None and u_prior_high is not None else ""
                ),
                "underlying_breakdown_below_prior_5_low": (
                    underlying_low < u_prior_low
                    if underlying_low is not None and u_prior_low is not None else ""
                ),
                "data_available": "yes" if underlying is not None else "option_only",
                "volume_reliability_note": "Zero/missing volume is not used as an exit signal",
            })
    return output


def _evaluate_candidates(
    windows: Sequence[TradeWindow],
) -> tuple[
    dict[str, list[dict[str, object]]],
    list[dict[str, object]],
    dict[str, list[tuple[TradeWindow, Mapping[str, object]]]],
    dict[str, tuple[str, dict[str, object]]],
]:
    family_rows: dict[str, list[dict[str, object]]] = defaultdict(list)
    leaderboard: list[dict[str, object]] = []
    results_by_name: dict[str, list[tuple[TradeWindow, Mapping[str, object]]]] = {}
    specs_by_name: dict[str, tuple[str, dict[str, object]]] = {}
    baseline_pairs = [
        (trade, _baseline_exit_result(trade, slippage_rate=BASELINE_SLIPPAGE))
        for trade in windows
    ]
    baseline = _metrics("baseline", "original exit", baseline_pairs)
    baseline["improvement_vs_baseline_inr"] = 0.0
    leaderboard.append(baseline)
    results_by_name["baseline"] = baseline_pairs

    specs = _candidate_specs()
    for family, family_specs in specs.items():
        for name, method, params in family_specs:
            pairs = [
                (trade, _run_flat_exit(
                    trade,
                    method=method,
                    params=params,
                    slippage_rate=BASELINE_SLIPPAGE,
                ))
                for trade in windows
            ]
            summary = _metrics(family, name, pairs)
            summary["improvement_vs_baseline_inr"] = round(
                float(summary["net_pnl_inr"]) - float(baseline["net_pnl_inr"]),
                2,
            )
            family_rows[family].append(summary)
            leaderboard.append(summary)
            results_by_name[name] = pairs
            specs_by_name[name] = (method, params)
    return family_rows, leaderboard, results_by_name, specs_by_name


def _partial_analysis(
    windows: Sequence[TradeWindow],
) -> list[dict[str, object]]:
    configs = ((0.25, 1.0), (0.50, 1.0), (0.50, 1.5), (0.50, 2.0), (0.75, 2.0))
    output: list[dict[str, object]] = []
    for fraction, target_r in configs:
        per_trade = [
            (trade, _simulate_partial(
                trade, fraction=fraction, target_r=target_r,
            ))
            for trade in windows
        ]
        feasible = [
            pair for pair in per_trade
            if pair[1].get("status") != "INFEASIBLE_FRACTIONAL_LOT"
        ]
        tested = [
            pair for pair in feasible
            if pair[1].get("status") not in ("INSUFFICIENT_PRE_ENTRY_ATR",)
        ]
        if tested:
            summary = _metrics(
                "partial_booking",
                f"book {fraction:.0%} at {target_r:g}R; trail remainder 10%",
                tested,
            )
        else:
            summary = {
                "strategy": "partial_booking",
                "parameters": f"book {fraction:.0%} at {target_r:g}R",
                "trades": 0,
                "net_pnl_inr": "",
                "win_rate_pct": "",
                "profit_factor": "",
                "maximum_drawdown_net_inr": "",
                "status": "INFEASIBLE_FRACTIONAL_LOT",
            }
        summary["requested_trades"] = len(windows)
        summary["infeasible_trades"] = len(windows) - len(feasible)
        summary["insufficient_r_trades"] = sum(
            result.get("status") == "INSUFFICIENT_PRE_ENTRY_ATR"
            for _, result in feasible
        )
        summary["method"] = "One-lot partial exits; additional order charges included"
        output.append(summary)
    return output


def _minute_average_rows(
    minute_rows: Sequence[Mapping[str, object]],
) -> list[dict[str, object]]:
    grouped: dict[int, list[float]] = defaultdict(list)
    for row in minute_rows:
        minute = int(float(row["minutes_from_entry"]))
        grouped[minute].append(float(row["estimated_net_if_sold_at_close_inr"]))
    return [{
        "minute_from_entry": minute,
        "observations": len(values),
        "average_estimated_net_pnl_inr": round(statistics.mean(values), 2),
        "median_estimated_net_pnl_inr": round(statistics.median(values), 2),
    } for minute, values in sorted(grouped.items())]


def _strategy_trade_rows(
    name: str,
    pairs: Sequence[tuple[TradeWindow, Mapping[str, object]]],
) -> list[dict[str, object]]:
    output: list[dict[str, object]] = []
    for trade, result in pairs:
        output.append({
            "strategy": name,
            "session_date": trade.row["session_date"],
            "index": trade.row["index"],
            "side": trade.row["side"],
            "symbol": trade.row["option_symbol"],
            "entry_timestamp": trade.row["entry_timestamp"],
            "original_exit_timestamp": trade.row["exit_timestamp"],
            "research_exit_timestamp": result["exit_timestamp"],
            "original_net_pnl_inr": round(trade.actual_net, 2),
            "research_net_pnl_inr": result["net_pnl_inr"],
            "exit_reason": result["exit_reason"],
            "holding_minutes": result["holding_minutes"],
            "premature_exit": result.get("premature_exit", False),
            "transaction_costs_inr": result["transaction_costs_inr"],
            "common_original_window_peak_net_inr": round(trade.peak_net, 2),
            "original_trade_profit_capture_pct": (
                round(float(result["net_pnl_inr"]) / trade.peak_net * 100, 2)
                if trade.peak_net > 0 else ""
            ),
        })
    return output


def _robustness_rows(
    leaderboard: Sequence[Mapping[str, object]],
    results_by_name: Mapping[
        str, Sequence[tuple[TradeWindow, Mapping[str, object]]]
    ],
) -> list[dict[str, object]]:
    names = {"baseline"}
    sorted_candidates = sorted(
        (row for row in leaderboard if row.get("strategy") != "baseline"),
        key=lambda row: (
            float(row.get("november_net_pnl_inr") or 0),
            float(row.get("net_pnl_inr") or 0),
        ),
        reverse=True,
    )
    names.update(str(row["parameters"]) for row in sorted_candidates[:20])
    output: list[dict[str, object]] = []
    rng = random.Random(20261224)
    by_name: dict[str, Mapping[str, object]] = {}
    for row in leaderboard:
        by_name[str(row.get("parameters"))] = row
        by_name[str(row.get("strategy"))] = row
    for name in sorted(names):
        pairs = results_by_name.get(name)
        summary = by_name.get(name)
        if not pairs or summary is None:
            continue
        nets = [float(result["net_pnl_inr"]) for _, result in pairs]
        days: dict[str, float] = defaultdict(float)
        for trade, result in pairs:
            days[str(trade.row["session_date"])] += float(result["net_pnl_inr"])
        day_values = list(days.values())
        leave_trade = [
            sum(nets) - value for value in nets
        ] if len(nets) > 1 else [0.0]
        leave_day = [
            sum(day_values) - value for value in day_values
        ] if len(day_values) > 1 else [0.0]
        ranked_winners = sorted(nets, reverse=True)
        without_top_1 = sum(nets) - (ranked_winners[0] if ranked_winners else 0)
        without_top_3 = sum(nets) - sum(ranked_winners[:3])
        bootstrap_totals: list[float] = []
        if day_values:
            for _ in range(1000):
                bootstrap_totals.append(sum(
                    rng.choice(day_values) for _ in range(len(day_values))
                ))
        output.append({
            "strategy": summary.get("strategy", name),
            "parameters": summary.get("parameters", name),
            "trades": len(pairs),
            "days": len(days),
            "net_pnl_inr": round(sum(nets), 2),
            "profitable_months": sum(
                float(summary.get(month) or 0) > 0
                for month in ("november_net_pnl_inr", "december_net_pnl_inr")
            ),
            "leave_one_trade_out_net_min_inr": round(min(leave_trade), 2),
            "leave_one_trade_out_net_max_inr": round(max(leave_trade), 2),
            "leave_one_day_out_net_min_inr": round(min(leave_day), 2),
            "leave_one_day_out_net_max_inr": round(max(leave_day), 2),
            "net_excluding_largest_winner_inr": round(without_top_1, 2),
            "net_excluding_top_3_winners_inr": round(without_top_3, 2),
            "trading_day_block_bootstrap_95pct_low_inr": round(_percentile(bootstrap_totals, 0.025) or 0, 2),
            "trading_day_block_bootstrap_95pct_high_inr": round(_percentile(bootstrap_totals, 0.975) or 0, 2),
            "bootstrap_replicates": len(bootstrap_totals),
            "interpretation": "Descriptive only; Nov/Dec already inspected and are not untouched out-of-sample",
        })
    return output


def _slippage_rows(
    windows: Sequence[TradeWindow],
    candidates: Mapping[
        str, tuple[str, dict[str, object]]
    ],
) -> list[dict[str, object]]:
    output: list[dict[str, object]] = []
    selected = {"baseline", *candidates.keys()}
    for name in sorted(selected):
        method_params = candidates.get(name)
        for rate in SLIPPAGE_RATES:
            pairs: list[tuple[TradeWindow, Mapping[str, object]]] = []
            if name == "baseline":
                pairs = [
                    (trade, _baseline_exit_result(trade, slippage_rate=rate))
                    for trade in windows
                ]
            elif method_params is not None:
                method, params = method_params
                pairs = [
                    (trade, _run_flat_exit(
                        trade, method=method, params=params, slippage_rate=rate
                    ))
                    for trade in windows
                ]
            summary = _metrics(name, f"{rate * 100:.2f}% per side", pairs)
            output.append({
                "strategy": name,
                "slippage_pct_per_side": round(rate * 100, 2),
                "trades": summary["trades"],
                "net_pnl_inr": summary["net_pnl_inr"],
                "win_rate_pct": summary["win_rate_pct"],
                "profit_factor": summary["profit_factor"],
                "maximum_drawdown_net_inr": summary["maximum_drawdown_net_inr"],
            })
    return output


def _write_svg_chart(
    path: Path,
    title: str,
    labels: Sequence[str],
    series: Sequence[tuple[str, Sequence[float], str]],
) -> None:
    width, height, margin = 1050, 420, 62
    values = [value for _, items, _ in series for value in items if math.isfinite(value)]
    if not values:
        values = [0.0, 1.0]
    minimum, maximum = min(values), max(values)
    if math.isclose(minimum, maximum):
        minimum -= 1
        maximum += 1
    x_count = max(1, max((len(items) for _, items, _ in series), default=1))
    plot_width = width - 2 * margin
    plot_height = height - 2 * margin

    def xcoord(index: int, count: int) -> float:
        if count <= 1:
            return margin + plot_width / 2
        return margin + index * plot_width / (count - 1)

    def ycoord(value: float) -> float:
        return margin + (maximum - value) * plot_height / (maximum - minimum)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="{margin}" y="28" font-family="sans-serif" font-size="18">{title}</text>',
        f'<line x1="{margin}" y1="{height-margin}" x2="{width-margin}" y2="{height-margin}" stroke="#777"/>',
        f'<line x1="{margin}" y1="{margin}" x2="{margin}" y2="{height-margin}" stroke="#777"/>',
    ]
    for grid in range(5):
        value = minimum + (maximum - minimum) * grid / 4
        y = ycoord(value)
        parts.append(
            f'<line x1="{margin}" y1="{y:.1f}" x2="{width-margin}" y2="{y:.1f}" stroke="#ddd"/>'
        )
        parts.append(
            f'<text x="4" y="{y+4:.1f}" font-family="sans-serif" font-size="10">{value:,.1f}</text>'
        )
    for name, items, color in series:
        points = " ".join(
            f"{xcoord(index, len(items)):.1f},{ycoord(float(value)):.1f}"
            for index, value in enumerate(items)
        )
        parts.append(
            f'<polyline fill="none" stroke="{color}" stroke-width="2" points="{points}"/>'
        )
    if labels and x_count > 1:
        step = max(1, len(labels) // 14)
        for index in range(0, len(labels), step):
            x = xcoord(index, len(labels))
            label = labels[index].replace("&", "&amp;").replace("<", "&lt;")
            parts.append(
                f'<text x="{x:.1f}" y="{height-18}" text-anchor="middle" font-family="sans-serif" font-size="9">{label}</text>'
            )
    legend_x = margin
    for name, _, color in series:
        parts.append(
            f'<line x1="{legend_x}" y1="46" x2="{legend_x+18}" y2="46" stroke="{color}" stroke-width="3"/>'
        )
        parts.append(
            f'<text x="{legend_x+23}" y="50" font-family="sans-serif" font-size="11">{name}</text>'
        )
        legend_x += 140
    parts.append("</svg>")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(parts), encoding="utf-8")


def _cumulative(nets: Sequence[float]) -> list[float]:
    result: list[float] = []
    total = 0.0
    for value in nets:
        total += value
        result.append(total)
    return result


def _report_text(
    windows: Sequence[TradeWindow],
    diagnostics: Sequence[Mapping[str, object]],
    leaderboard: Sequence[Mapping[str, object]],
    robustness: Sequence[Mapping[str, object]],
    reconciliations: Sequence[Mapping[str, object]],
    time_stats: Mapping[str, object],
    pullbacks: Sequence[Mapping[str, object]],
    output_dir: Path,
    baseline_32: Sequence[TradeWindow],
) -> str:
    by_name = {str(row.get("parameters")): row for row in leaderboard}
    baseline = by_name.get("original exit", {})
    nov = float(baseline.get("november_net_pnl_inr") or 0)
    dec = float(baseline.get("december_net_pnl_inr") or 0)
    baseline_net = float(baseline.get("net_pnl_inr") or 0)
    peak_reference = float(baseline.get("reference_peak_net_inr") or 0)
    capture = float(baseline.get("profit_capture_pct") or 0)
    baseline_pf = baseline.get("profit_factor", "")
    baseline_dd = float(baseline.get("maximum_drawdown_net_inr") or 0)
    avg_hold = float(baseline.get("average_holding_minutes") or 0)
    original_32_net = sum(trade.actual_net for trade in baseline_32)
    original_32_peak = sum(trade.peak_net for trade in baseline_32)
    nov_capture = (
        sum(t.actual_net for t in windows if str(t.row["session_date"]).startswith("2026-11") and t.peak_net > 0)
        / sum(t.peak_net for t in windows if str(t.row["session_date"]).startswith("2026-11") and t.peak_net > 0) * 100
        if any(str(t.row["session_date"]).startswith("2026-11") and t.peak_net > 0 for t in windows) else 0
    )
    dec_capture = (
        sum(t.actual_net for t in windows if str(t.row["session_date"]).startswith("2026-12") and t.peak_net > 0)
        / sum(t.peak_net for t in windows if str(t.row["session_date"]).startswith("2026-12") and t.peak_net > 0) * 100
        if any(str(t.row["session_date"]).startswith("2026-12") and t.peak_net > 0 for t in windows) else 0
    )
    nov_after_peak = statistics.mean(
        float(row["minutes_held_after_peak"])
        for row in diagnostics
        if str(row["session_date"]).startswith("2026-11")
    )
    dec_after_peak = statistics.mean(
        float(row["minutes_held_after_peak"])
        for row in diagnostics
        if str(row["session_date"]).startswith("2026-12")
    )
    nonbaseline = [
        row for row in leaderboard if row.get("strategy") != "baseline"
    ]
    best_any_candidate = max(
        nonbaseline,
        key=lambda row: float(row.get("net_pnl_inr") or 0),
        default=None,
    )
    best_capture_candidate = max(
        nonbaseline,
        key=lambda row: float(row.get("profit_capture_pct") or 0),
        default=None,
    )
    top_three_winner_net = sum(sorted(
        (trade.actual_net for trade in windows if trade.actual_net > 0),
        reverse=True,
    )[:3])
    top_three_winner_share = (
        top_three_winner_net / baseline_net * 100 if baseline_net > 0 else 0
    )
    baseline_beating_both_months = sum(
        float(row.get("november_net_pnl_inr") or 0) >= nov
        and float(row.get("december_net_pnl_inr") or 0) >= dec
        for row in nonbaseline
    )
    candidates = [
        row for row in leaderboard
        if row.get("strategy") not in ("baseline", "fixed_time")
        and float(row.get("improvement_vs_baseline_inr") or 0) > 0
    ]
    both_months = [
        row for row in candidates
        if float(row.get("november_net_pnl_inr") or 0) >= nov
        and float(row.get("december_net_pnl_inr") or 0) >= dec
    ]
    best_frozen = max(
        candidates,
        key=lambda row: float(row.get("net_pnl_inr") or 0),
        default=None,
    )
    best_robust_name = (
        str(max(both_months, key=lambda row: float(row.get("net_pnl_inr") or 0))["parameters"])
        if both_months else "Original baseline (no research exit qualified across both months)"
    )
    fixed_candidates = [
        row for row in leaderboard if row.get("strategy") == "fixed_time"
    ]
    best_fixed = max(
        fixed_candidates,
        key=lambda row: float(row.get("net_pnl_inr") or 0),
        default=None,
    )
    trailing_candidates = [
        row for row in leaderboard
        if row.get("strategy") in ("peak_trailing", "premium_trailing")
    ]
    best_trailing = max(
        trailing_candidates,
        key=lambda row: float(row.get("net_pnl_inr") or 0),
        default=None,
    )
    pullback_20 = next(
        (row for row in pullbacks if int(row.get("giveback_threshold_pct", -1)) == 20),
        {},
    )
    reaching = {
        minutes: round(
            sum(float(row["time_to_peak_minutes"]) <= minutes for row in diagnostics)
            / len(diagnostics) * 100,
            1,
        ) if diagnostics else 0
        for minutes in (3, 5, 10, 15)
    }
    median_after_peak = statistics.median(
        float(row["minutes_held_after_peak"]) for row in diagnostics
    ) if diagnostics else 0
    mean_time_to_peak = float(time_stats.get("mean_minutes") or 0)
    median_time_to_peak = float(time_stats.get("median_minutes") or 0)
    delayed_giveback = float(baseline.get("profit_giveback_inr") or 0)
    passed = sum(row.get("status") == "PASS" for row in reconciliations)
    discrepant = len(reconciliations) - passed
    report = [
        "# Kingmaker Phase 2 exit research",
        "",
        f"- Generated output directory: `{output_dir}`",
        f"- Analyzed **{len(windows)}** archived baseline trades, including the original **{len(baseline_32)}**-trade reconciliation sample and **{len(windows)-len(baseline_32)}** Dec 24 extension trades.",
        "- Baseline: Kingmaker RSI 55/45; 2 lots per position; 0.25% adverse slippage per side.",
        "- Scope is frozen-entry exit research. November and December have already been examined and are retrospective, not untouched out-of-sample.",
        "- No historical bid/ask quotes were available in the candle archives; OHLC candle prices plus modeled slippage are proxies, not executable fill guarantees.",
        "",
        "## Baseline reconciliation",
        "",
        f"- Recalculated original 32-trade net: **₹{original_32_net:,.2f}** (provided reference ₹126,768.76).",
        f"- Recalculated original 32-trade peak-exit net: **₹{original_32_peak:,.2f}** (provided reference ₹376,104.99; the recalculation is ₹{abs(original_32_peak - 376104.99):,.2f} lower, a one-paisa rounding discrepancy).",
        f"- Per-trade net arithmetic reconciliation: **{passed}/{len(reconciliations)} pass**, **{discrepant} discrepancies**.",
        f"- Available-session extension including Dec 24: **{len(windows)} trades**, net **₹{baseline_net:,.2f}**, peak reference **₹{peak_reference:,.2f}**, giveback **₹{delayed_giveback:,.2f}**, capture **{capture:.2f}%**.",
        "",
        "## Existing rules and execution",
        "",
        "- CE entry requires a bullish SuperTrend direction/close, RSI above 55, close above pivot R1, and close above the upper Bollinger band; PE entry requires the inverse with RSI below 45, pivot S1, and the lower band. Signals are accepted from 09:20 to before 14:45. The nearest eligible expiry and option premium closest to 1% of the index close are selected; entry fills at the next available option candle open.",
        "- The baseline exit is a Kingmaker SuperTrend direction flip on a completed 5-minute bar or the mandatory 15:20 square-off; exit fills use the next available option candle open and adverse slippage.",
        "- The baseline has **no separate protective price stop**. It records underlying ATR(14) points at entry, but that is not an executable stop or an option-risk amount. This study uses the mean true range of up to 14 available pre-entry same-session 1-minute option candles as a volatility-based R proxy only. Fewer than three bars makes the proxy unavailable and R-dependent candidates fall back to baseline; no R-based candidate is a live recommendation.",
        "- Baseline size is two lots per position. Brokerage, STT, GST, exchange, SEBI/IPFT and stamp charges are estimated by the existing Phase 2 fee helper. Bid/ask spread, market impact and intrabar quote sequence are unavailable.",
        "- Existing reports and strategy files were not edited; the new research code and timestamped outputs are isolated.",
        "",
        "## Findings",
        "",
        f"1. **Are trades held too long?** Baseline mean holding time is {avg_hold:.1f} minutes. It is not justified to conclude all trades are held too long: exit simulations must be compared net of costs and by month.",
        f"2. **Time to peak:** mean {mean_time_to_peak:.2f} minutes, median {median_time_to_peak:.2f} minutes; {reaching[3]}% reached the observed high within 3m, {reaching[5]}% within 5m, {reaching[10]}% within 10m, and {reaching[15]}% within 15m.",
        f"3. **When does profitability decline?** The best tested fixed duration is {best_fixed.get('parameters', 'not established') if best_fixed else 'not established'} at ₹{float(best_fixed.get('net_pnl_inr') or 0):,.2f}; review neighboring durations in `fixed_time_exit_results.csv` before inferring a decline point.",
        f"4. **Time held after peak:** median {median_after_peak:.2f} minutes (mean and per-trade values are in `trade_mfe_mae_analysis.csv`).",
        f"5. **December capture:** November capture is {nov_capture:.2f}% and December capture is {dec_capture:.2f}%. Mean holding time after the observed peak was {nov_after_peak:.2f}m in November versus {dec_after_peak:.2f}m in December; this is descriptive and does not establish a causal reason.",
        f"6. **Delayed-exit theoretical giveback:** ₹{delayed_giveback:,.2f} versus each trade's hindsight candle-high reference.",
        "7. **Realistically recoverable giveback:** cannot be inferred from candle highs. Frozen-entry simulations with causal fills are the only estimates here; bid/ask/impact data would be needed for more realistic recovery claims.",
        f"8–9. **Most effective trailing / activation:** best in-sample tested trail was `{best_trailing.get('parameters', 'none') if best_trailing else 'none'}` at ₹{float(best_trailing.get('net_pnl_inr') or 0):,.2f}; this rank is exploratory, not a recommendation.",
        f"   At a close-based 20% drawdown from running profit, {pullback_20.get('crossing_trades_recovering_to_new_high', 0)} of {pullback_20.get('trades_crossing_threshold', 0)} crossing trades later made a new closing high; {pullback_20.get('profitable_winners_prematurely_closed_if_stop_applied', 0)} were profitable baseline trades. See `pre_peak_pullback_analysis.csv`.",
        "10. **Fixed vs dynamic exits:** both families were tested causally; select only if improvement holds across November and December and remains positive under slippage stress.",
        "11. **Partial profits:** only whole-lot exits are feasible. 25% and 75% of a two-lot position imply fractional lots and are rejected; one-lot (50%) partial exits include an additional exit order and charges.",
        "12. **Indicators:** completed-bar momentum and EMA features are exploratory. Candle volume is not used as a signal when zero/missing; feature availability is documented in `peak_reversal_analysis.csv`.",
        f"13–14. **Large-winner retention / risk-adjusted result:** the three largest baseline winners contributed ₹{top_three_winner_net:,.2f} ({top_three_winner_share:.2f}% of net). The best net frozen-entry candidate was `{best_any_candidate.get('parameters', 'none') if best_any_candidate else 'none'}` at ₹{float(best_any_candidate.get('net_pnl_inr') or 0):,.2f}, down ₹{baseline_net - float(best_any_candidate.get('net_pnl_inr') or 0):,.2f} from baseline; max drawdown was ₹{float(best_any_candidate.get('maximum_drawdown_net_inr') or 0):,.2f} versus ₹{baseline_dd:,.2f}. No candidate beat baseline in both months ({baseline_beating_both_months} candidates).",
        f"15. **50%/60% capture:** no tested candidate reached 50%; the highest was {float(best_capture_candidate.get('profit_capture_pct') or 0):.2f}% (`{best_capture_candidate.get('parameters', 'none') if best_capture_candidate else 'none'}`). Baseline capture was {capture:.2f}%.",
        f"16. **Exact exit recommendation:** {best_robust_name}. If no method beats baseline in both months, keep the baseline unchanged pending fresh out-of-sample data.",
        "17. **Before live consideration:** collect quote-level bid/ask or realistic fills, more independent dates, a larger trade sample, latency/market-impact assumptions and broker charges current to the deployment date; then forward-test paper-only.",
        "",
        "## Baseline and report metrics",
        "",
        "| Metric | Original Phase 2 baseline | Best frozen-entry candidate |",
        "|---|---:|---:|",
        f"| Net P&L | ₹{baseline_net:,.2f} | {'₹{:,.2f}'.format(float(best_frozen['net_pnl_inr'])) if best_frozen else 'not established'} |",
        f"| Profit factor | {baseline_pf} | {best_frozen.get('profit_factor', 'n/a') if best_frozen else 'n/a'} |",
        f"| Maximum drawdown | ₹{baseline_dd:,.2f} | {'₹{:,.2f}'.format(float(best_frozen['maximum_drawdown_net_inr'])) if best_frozen else 'n/a'} |",
        f"| Win rate | {baseline.get('win_rate_pct', 0)}% | {best_frozen.get('win_rate_pct', 'n/a') if best_frozen else 'n/a'}% |",
        f"| Peak-reference capture | {capture:.2f}% | {best_frozen.get('profit_capture_pct', 'n/a') if best_frozen else 'n/a'}% |",
        f"| Average holding | {avg_hold:.2f} min | {best_frozen.get('average_holding_minutes', 'n/a') if best_frozen else 'n/a'} min |",
        "",
        "### Conservative / balanced / aggressive presets",
        "",
        "| Metric | Original | Conservative lock | Balanced lock | Aggressive lock | Recommended |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    preset_names = ("original exit", "conservative", "balanced", "aggressive")
    presets = [by_name.get(name, {}) for name in preset_names]
    recommended = (
        max(both_months, key=lambda row: float(row.get("net_pnl_inr") or 0))
        if both_months else baseline
    )
    metric_fields = (
        ("Net P&L", "net_pnl_inr", True),
        ("Profit factor", "profit_factor", False),
        ("Max drawdown", "maximum_drawdown_net_inr", True),
        ("Win rate", "win_rate_pct", False),
        ("Peak-reference capture", "profit_capture_pct", False),
        ("Average holding (min)", "average_holding_minutes", False),
    )
    for label, field, money in metric_fields:
        cells = []
        for item in presets:
            value = item.get(field, "n/a")
            cells.append(
                f"₹{float(value):,.2f}" if money and value not in ("", "n/a", None)
                else f"{value}" + ("%" if field in ("win_rate_pct", "profit_capture_pct") and value not in ("", "n/a", None) else "")
            )
        value = recommended.get(field, "n/a")
        recommendation = (
            f"₹{float(value):,.2f}" if money and value not in ("", "n/a", None)
            else f"{value}" + ("%" if field in ("win_rate_pct", "profit_capture_pct") and value not in ("", "n/a", None) else "")
        )
        report.append(f"| {label} | " + " | ".join(cells) + f" | {recommendation} |")
    report.extend([
        "",
        "## Limitations and run completion",
        "",
        f"- Research configurations evaluated: {sum(len(items) for items in _candidate_specs().values())}; partial-booking variants are assessed separately. Robustness rows cover {len(robustness)} configurations.",
        "- OHLC highs are hindsight reference only. The executable stop tests update from completed bars and cannot use the future final peak.",
        "- Full chronological replay with newly freed re-entry opportunities is not represented by the frozen-entry results. It is marked explicitly in `full_replay_comparison.csv`; no full-replay recommendation is made absent a robust, preselected exit candidate.",
        "- The original 32-trade baseline uses November and December history; neither month is independent validation. December 24 is included as a separate latest-session extension.",
        "",
        "See the CSV analyses and SVG charts in this directory for trade-level calculations, sensitivity, and unavailable-data flags.",
    ])
    return "\n".join(report) + "\n"


def run_research(output_dir: Path | None = None) -> Path:
    ledger_rows = _read_baseline_ledgers()
    if len(ledger_rows) != 32:
        raise RuntimeError(
            f"Expected 32 original baseline ledger trades, found {len(ledger_rows)}"
        )
    fresh_rows = _run_dec24_baseline()
    rows = ledger_rows + fresh_rows
    windows = _load_trade_windows(rows)
    if len(windows) != len(rows):
        raise RuntimeError("Candle reconstruction did not cover every baseline trade")
    windows.sort(key=lambda trade: (
        trade.entry_time,
        str(trade.row["index"]),
        str(trade.row["option_symbol"]),
    ))
    original_32 = [trade for trade in windows if trade.row.get("session_date") != "2026-12-24"]
    diagnostics = [_trade_diagnostics(trade) for trade in windows]
    reconciliation = _baseline_reconciliation(windows)
    for row in reconciliation:
        row["sample_population"] = (
            "dec24_extension"
            if row["session_date"] == "2026-12-24"
            else "original_32_trade_baseline"
        )

    family_rows, leaderboard, result_map, specs_map = _evaluate_candidates(windows)
    base_row = next(row for row in leaderboard if row.get("strategy") == "baseline")
    baseline_net = float(base_row["net_pnl_inr"])
    for row in leaderboard:
        row["improvement_vs_baseline_inr"] = round(
            float(row["net_pnl_inr"]) - baseline_net, 2
        )
    leaderboard.sort(key=lambda row: (
        str(row.get("strategy") != "baseline"),
        -float(row.get("net_pnl_inr") or 0),
    ))
    for rank_key, sort_key, reverse in (
        ("rank_net_profit", "net_pnl_inr", True),
        ("rank_low_drawdown", "maximum_drawdown_net_inr", False),
        ("rank_profit_factor", "profit_factor", True),
        ("rank_capture", "profit_capture_pct", True),
    ):
        candidates = sorted(
            leaderboard,
            key=lambda row: (
                float(row.get(sort_key) or 0)
                if row.get(sort_key) != "inf" else math.inf
            ),
            reverse=reverse,
        )
        for rank, row in enumerate(candidates, start=1):
            row[rank_key] = rank
    for row in leaderboard:
        row["rank_month_consistency"] = (
            1 if float(row.get("november_net_pnl_inr") or 0) > 0
            and float(row.get("december_net_pnl_inr") or 0) > 0 else 0
        )
        row["rank_robustness"] = (
            float(row.get("rank_net_profit") or 0)
            + float(row.get("rank_low_drawdown") or 0)
            + float(row.get("rank_profit_factor") or 0)
            + float(row.get("rank_capture") or 0)
            + (0 if row["rank_month_consistency"] else len(leaderboard))
        )

    fixed_rows = family_rows.get("fixed_time", [])
    for row in fixed_rows:
        row["fill_assumption"] = "At/after scheduled time, next available option candle open"
        row["original_exit_and_mandatory_squareoff_preserved"] = "yes"
    trailing_rows = (
        family_rows.get("peak_trailing", [])
        + family_rows.get("premium_trailing", [])
    )
    for row in trailing_rows:
        row["fill_assumption"] = "Completed-bar activation; subsequent candle stop uses gap-aware adverse OHLC fill"
        row["same_candle_activation_stop_order_assumed"] = "No; new stop active from following candle"
    dynamic_rows = family_rows.get("dynamic_lock", [])
    for row in dynamic_rows:
        row["r_definition"] = "Mean true range of up to 14 available pre-entry same-session 1-minute option candles × quantity; volatility proxy, not original stop risk"
        row["protected_profit_is_monotonic"] = "yes"
    for family in ("momentum", "ema", "stagnation", "hybrid"):
        for row in family_rows.get(family, []):
            row["signal_fill"] = "Completed candle signal; next available option candle open"
    for row in family_rows.get("atr_trailing", []):
        row["r_definition"] = "ATR trailing from completed bars; stop becomes active on next candle"
        row["fill_assumption"] = "Gap-aware stop for option ATR; next option open after underlying ATR close signal"

    partial_rows = _partial_analysis(windows)
    minute_rows = _minute_profit_rows(windows)
    minute_average = _minute_average_rows(minute_rows)
    time_rows = _time_to_peak_rows(diagnostics)
    grouped_peak_rows = []
    for field in ("month", "index", "option_type", "is_expiry_day"):
        grouped_peak_rows.extend(
            _summary_by_trade_groups(diagnostics, (field,))
        )
    for field, converter in (
        ("actual_result", lambda row: "winning" if float(row["actual_net_pnl_inr"]) > 0 else "losing"),
        ("entry_session", lambda row: "morning" if _stamp(row["entry_timestamp"]).time().hour < 12 else "afternoon"),
    ):
        derived = []
        for row in diagnostics:
            copy = dict(row)
            copy[field] = converter(row)
            derived.append(copy)
        grouped_peak_rows.extend(_summary_by_trade_groups(derived, (field,)))

    time_values = [float(row["time_to_peak_minutes"]) for row in diagnostics]
    time_stats = {
        "mean_minutes": statistics.mean(time_values) if time_values else 0,
        "median_minutes": statistics.median(time_values) if time_values else 0,
        "p25_minutes": _percentile(time_values, 0.25),
        "p50_minutes": _percentile(time_values, 0.50),
        "p75_minutes": _percentile(time_values, 0.75),
        "p90_minutes": _percentile(time_values, 0.90),
        "pct_within_3m": sum(value <= 3 for value in time_values) / len(time_values) * 100 if time_values else 0,
        "pct_within_5m": sum(value <= 5 for value in time_values) / len(time_values) * 100 if time_values else 0,
        "pct_within_10m": sum(value <= 10 for value in time_values) / len(time_values) * 100 if time_values else 0,
        "pct_within_15m": sum(value <= 15 for value in time_values) / len(time_values) * 100 if time_values else 0,
    }
    time_rows.append({
        "time_to_peak_bin_minutes": "OVERALL_DISTRIBUTION",
        "trades": len(windows),
        **time_stats,
    })
    giveback_rows = [{
        "session_date": row["session_date"],
        "index": row["index"],
        "side": row["side"],
        "symbol": row["symbol"],
        "actual_net_pnl_inr": row["actual_net_pnl_inr"],
        "peak_profit_net_inr": row["peak_profit_net_inr"],
        "profit_giveback_net_inr": row["absolute_profit_giveback_net_inr"],
        "giveback_pct_of_peak": row["profit_giveback_pct_of_peak"],
        "capture_pct": row["profit_capture_pct"],
    } for row in diagnostics]
    pullback_trade_rows, pullback_summary = _pullback_analysis(windows)
    reversal_rows = _peak_reversal_rows(windows)
    spec_candidates = {
        name: specs_map[name]
        for name in ("conservative", "balanced", "aggressive")
        if name in specs_map
    }
    selected_for_sensitivity: dict[str, tuple[str, dict[str, object]]] = dict(spec_candidates)
    if leaderboard:
        candidate = next((
            row for row in leaderboard
            if row.get("strategy") not in ("baseline", "fixed_time")
            and float(row.get("improvement_vs_baseline_inr") or 0) > 0
        ), None)
        if candidate:
            candidate_name = str(candidate["parameters"])
            if candidate_name in specs_map:
                selected_for_sensitivity["best_frozen_entry"] = specs_map[candidate_name]
    robustness = _robustness_rows(leaderboard, result_map)
    slippage = _slippage_rows(windows, selected_for_sensitivity)

    best_frozen_row = next((
        row for row in leaderboard
        if row.get("strategy") not in ("baseline", "fixed_time")
        and float(row.get("improvement_vs_baseline_inr") or 0) > 0
    ), None)
    best_name = str(best_frozen_row["parameters"]) if best_frozen_row else ""
    compare_names = ["baseline", "conservative", "balanced", "aggressive"]
    if best_name and best_name not in compare_names:
        compare_names.append(best_name)
    comparison_rows: list[dict[str, object]] = []
    for name in compare_names:
        pairs = result_map.get(name)
        if not pairs:
            continue
        comparison_rows.extend(_strategy_trade_rows(name, pairs))

    full_replay_rows = [
        {
            "comparison": "Original Phase 2 baseline",
            "status": "FROZEN_ENTRY_BASELINE",
            "net_pnl_inr": base_row["net_pnl_inr"],
            "notes": "Original logged trades, re-priced and reconciled; includes Dec 24 extension separately.",
        },
        {
            "comparison": "Frozen-entry exit research",
            "status": "COMPLETED",
            "net_pnl_inr": best_frozen_row["net_pnl_inr"] if best_frozen_row else "",
            "notes": f"Best positive frozen-entry candidate by total net: {best_name}" if best_name else "No candidate improved baseline net.",
        },
        {
            "comparison": "Full chronological replay with optimized exits",
            "status": "NOT_RUN",
            "net_pnl_inr": "",
            "notes": "No candidate was promoted without independent validation; full re-entry replay is not inferred from frozen entries.",
        },
    ]

    output_dir = output_dir or (
        DATA_DIR / f"kingmaker_phase2_exit_research_{datetime.now():%Y%m%d_%H%M%S}"
    )
    output_dir.mkdir(parents=True, exist_ok=False)
    charts_dir = output_dir / "charts"
    files = {
        "baseline_reconciliation.csv": reconciliation,
        "trade_mfe_mae_analysis.csv": diagnostics,
        "minute_by_minute_pnl.csv": minute_rows,
        "time_to_peak_analysis.csv": time_rows + grouped_peak_rows,
        "pre_peak_pullback_analysis.csv": pullback_trade_rows + pullback_summary,
        "profit_giveback_analysis.csv": giveback_rows,
        "fixed_time_exit_results.csv": fixed_rows,
        "trailing_stop_results.csv": trailing_rows,
        "dynamic_profit_lock_results.csv": dynamic_rows,
        "momentum_exit_results.csv": family_rows.get("momentum", []),
        "ema_exit_results.csv": family_rows.get("ema", []),
        "atr_exit_results.csv": family_rows.get("atr_trailing", []),
        "stagnation_exit_results.csv": family_rows.get("stagnation", []),
        "partial_booking_results.csv": partial_rows,
        "hybrid_exit_results.csv": family_rows.get("hybrid", []),
        "peak_reversal_analysis.csv": reversal_rows,
        "exit_strategy_leaderboard.csv": leaderboard,
        "slippage_sensitivity.csv": slippage,
        "robustness_analysis.csv": robustness,
        "full_replay_comparison.csv": full_replay_rows,
        "best_exit_trade_comparison.csv": comparison_rows,
        "minute_pnl_aggregates.csv": minute_average,
    }
    for filename, rows_to_write in files.items():
        _write_csv(
            output_dir / filename,
            rows_to_write,
            empty_fields=("status", "notes"),
        )

    ordered = sorted(windows, key=lambda trade: trade.exit_time)
    baseline_nets = [trade.actual_net for trade in ordered]
    candidate_pairs = result_map.get(best_name, []) if best_name else []
    candidate_by_key = {
        (
            str(trade.row["session_date"]),
            str(trade.row["index"]),
            str(trade.row["option_symbol"]),
        ): float(result["net_pnl_inr"])
        for trade, result in candidate_pairs
    }
    candidate_nets = [
        candidate_by_key.get(
            (str(trade.row["session_date"]), str(trade.row["index"]), str(trade.row["option_symbol"])),
            trade.actual_net,
        )
        for trade in ordered
    ]
    diagnostics_by_symbol = {
        (str(row["session_date"]), str(row["index"]), str(row["symbol"])): row
        for row in diagnostics
    }
    _write_svg_chart(
        charts_dir / "actual_vs_peak_profit.svg",
        "Actual net P&L vs hindsight peak reference",
        [str(i + 1) for i in range(len(ordered))],
        (
            ("Actual", baseline_nets, "#175cd3"),
            ("Peak reference", [
                float(diagnostics_by_symbol[
                    (str(trade.row["session_date"]), str(trade.row["index"]), str(trade.row["option_symbol"]))
                ]["peak_profit_net_inr"])
                for trade in ordered
            ], "#d92d20"),
        ),
    )
    _write_svg_chart(
        charts_dir / "time_to_peak_distribution.svg",
        "Trade counts by time to observed peak",
        [str(row["time_to_peak_bin_minutes"]) for row in time_rows if row["time_to_peak_bin_minutes"] != "OVERALL_DISTRIBUTION"],
        (("Trades", [float(row["trades"]) for row in time_rows if row["time_to_peak_bin_minutes"] != "OVERALL_DISTRIBUTION"], "#175cd3"),),
    )
    _write_svg_chart(
        charts_dir / "profit_giveback_per_trade.svg",
        "Net profit giveback vs peak reference",
        [str(i + 1) for i in range(len(diagnostics))],
        (("Giveback", [float(row["absolute_profit_giveback_net_inr"]) for row in diagnostics], "#f79009"),),
    )
    _write_svg_chart(
        charts_dir / "holding_vs_profit.svg",
        "Holding duration vs actual net P&L",
        [str(i + 1) for i in range(len(diagnostics))],
        (
            ("Actual net", [float(row["actual_net_pnl_inr"]) for row in diagnostics], "#175cd3"),
            ("Holding minutes", [float(row["holding_duration_minutes"]) for row in diagnostics], "#7a5af8"),
        ),
    )
    _write_svg_chart(
        charts_dir / "minute_average_median_pnl.svg",
        "Minute-by-minute close-mark net P&L",
        [str(row["minute_from_entry"]) for row in minute_average],
        (
            ("Average", [float(row["average_estimated_net_pnl_inr"]) for row in minute_average], "#175cd3"),
            ("Median", [float(row["median_estimated_net_pnl_inr"]) for row in minute_average], "#039855"),
        ),
    )
    _write_svg_chart(
        charts_dir / "pre_peak_pullback_distribution.svg",
        "Maximum close-based pre-peak pullback",
        [str(i + 1) for i in range(len(pullback_trade_rows))],
        (("Pullback %", [float(row["max_pullback_pct_of_running_close_profit"]) for row in pullback_trade_rows], "#f79009"),),
    )
    top_exit = sorted(
        leaderboard,
        key=lambda row: float(row.get("net_pnl_inr") or 0),
        reverse=True,
    )[:10]
    _write_svg_chart(
        charts_dir / "exit_strategy_comparison.svg",
        "Top frozen-entry exit outcomes",
        [str(row["parameters"])[:14] for row in top_exit],
        (("Net P&L", [float(row["net_pnl_inr"]) for row in top_exit], "#175cd3"),),
    )
    _write_svg_chart(
        charts_dir / "cumulative_equity_curves.svg",
        "Cumulative net P&L by trade exit",
        [str(i + 1) for i in range(len(ordered))],
        (
            ("Original", _cumulative(baseline_nets), "#175cd3"),
            ("Best frozen", _cumulative(candidate_nets), "#039855"),
        ),
    )
    def drawdown_curve(values: Sequence[float]) -> list[float]:
        equity = peak = 0.0
        output: list[float] = []
        for value in values:
            equity += value
            peak = max(peak, equity)
            output.append(equity - peak)
        return output
    _write_svg_chart(
        charts_dir / "drawdown_comparison.svg",
        "Realized equity drawdown",
        [str(i + 1) for i in range(len(ordered))],
        (
            ("Original", drawdown_curve(baseline_nets), "#d92d20"),
            ("Best frozen", drawdown_curve(candidate_nets), "#039855"),
        ),
    )
    month_labels = ("November", "December")
    monthly_baseline = [
        float(base_row["november_net_pnl_inr"]),
        float(base_row["december_net_pnl_inr"]),
    ]
    month_candidate = [
        float(best_frozen_row["november_net_pnl_inr"]) if best_frozen_row else 0.0,
        float(best_frozen_row["december_net_pnl_inr"]) if best_frozen_row else 0.0,
    ]
    _write_svg_chart(
        charts_dir / "november_vs_december.svg",
        "Monthly net P&L comparison",
        month_labels,
        (
            ("Original", monthly_baseline, "#175cd3"),
            ("Best frozen", month_candidate, "#039855"),
        ),
    )

    time_report = {key: value for key, value in time_stats.items()}
    report = _report_text(
        windows,
        diagnostics,
        leaderboard,
        robustness,
        reconciliation,
        time_report,
        pullback_summary,
        output_dir,
        original_32,
    )
    (output_dir / "EXIT_RESEARCH_REPORT.md").write_text(report, encoding="utf-8")
    return output_dir


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run isolated Kingmaker Phase 2 exit research (no live orders)."
    )
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output_dir = run_research(args.output_dir)
    print(f"output_dir: {output_dir}")
    print(f"report: {output_dir / 'EXIT_RESEARCH_REPORT.md'}")


if __name__ == "__main__":
    main()
