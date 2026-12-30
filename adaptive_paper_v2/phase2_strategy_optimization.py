"""Controlled Phase 2 exit and entry-filter experiments.

This runner is separate from the Phase 1 scripts and outputs. December is
development/comparative data here; it is not treated as an untouched holdout.
"""

import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Mapping, Sequence

from backtest_rexjesusstratergy import DEFAULT_INSTRUMENT_MASTER
from kingmaker_strategy import (
    ENTRY_CUTOFF,
    ENTRY_START,
    IndicatorBar,
    calculate_indicators,
    exit_reason as kingmaker_exit_reason,
)
from strategy_variant_common import (
    DEFAULT_CANDLE_DIR,
    DEFAULT_END_DATE,
    DEFAULT_START_DATE,
    ReplayData,
    five_minute_bars,
    last_option_bar,
    load_replay_data,
    next_option_bar,
    option_order_charges,
    select_option_contract,
)
from stratergy1kingmaker import _entry_side as kingmaker_entry_side
from stratergy2supertrend3bar import (
    _breakout_side,
    _flip_side,
    supertrend_directions,
)


LOTS = 2
SLIPPAGE_SCENARIOS = (
    ("slip_0", 0.0),
    ("slip_0_10_pct", 0.001),
    ("slip_0_25_pct", 0.0025),
    ("slip_0_50_pct", 0.005),
)
SELECTION_MONTH = "2026-11"
COMPARISON_MONTH = "2026-12"
EXIT_TIME = time(15, 20)
SESSION_OPEN = time(9, 15)

PARENT_CONFIGS: tuple[dict[str, object], ...] = (
    {
        "strategy": "strategy1kingmaker",
        "parent_config_id": "rsi_55_45",
        "rsi_upper": 55.0,
        "rsi_lower": 45.0,
    },
    {
        "strategy": "strategy1kingmaker",
        "parent_config_id": "rsi_60_40",
        "rsi_upper": 60.0,
        "rsi_lower": 40.0,
    },
    {
        "strategy": "strategy2supertrend3bar",
        "parent_config_id": "baseline_atr22_mult3_lb3_window0",
        "atr_length": 22,
        "atr_multiplier": 3.0,
        "breakout_lookback": 3,
        "flip_window": 0,
    },
    {
        "strategy": "strategy2supertrend3bar",
        "parent_config_id": "atr22_mult3_lb3_window1",
        "atr_length": 22,
        "atr_multiplier": 3.0,
        "breakout_lookback": 3,
        "flip_window": 1,
    },
)


@dataclass(frozen=True)
class Variant:
    variant_id: str
    category: str
    parameter: str
    value: str


def build_variants() -> tuple[Variant, ...]:
    variants = [Variant("baseline", "baseline", "none", "none")]
    for multiplier in (1.0, 1.5, 2.0):
        variants.append(Variant(
            f"atr_stop_{str(multiplier).replace('.', '_')}",
            "exit",
            "atr_stop_multiple",
            str(multiplier),
        ))
    for lookback in (3, 5):
        variants.append(Variant(
            f"swing_stop_{lookback}",
            "exit",
            "swing_lookback_bars",
            str(lookback),
        ))
    for multiple in (1.5, 2.0, 3.0):
        variants.append(Variant(
            f"target_{str(multiple).replace('.', '_')}R",
            "exit",
            "target_R",
            str(multiple),
        ))
    for multiple in (1.0, 1.5):
        variants.append(Variant(
            f"breakeven_{str(multiple).replace('.', '_')}R",
            "exit",
            "breakeven_trigger_R",
            str(multiple),
        ))
    for multiple in (1.0, 1.5, 2.0):
        variants.append(Variant(
            f"atr_trail_{str(multiple).replace('.', '_')}",
            "exit",
            "atr_trail_multiple",
            str(multiple),
        ))
    variants.append(Variant(
        "partial_1_5R_trail_1ATR",
        "exit",
        "partial_exit",
        "one lot at 1.5R; one lot trails at 1 ATR",
    ))
    for minutes in (15, 30, 45):
        variants.append(Variant(
            f"time_exit_{minutes}m",
            "exit",
            "time_exit_minutes",
            str(minutes),
        ))
    variants.extend((
        Variant("filter_adx_20", "filter", "minimum_ADX14", "20"),
        Variant("filter_adx_25", "filter", "minimum_ADX14", "25"),
        Variant("filter_ema_9_21", "filter", "EMA_confirmation", "9/21"),
        Variant("filter_ema_15m_20_50", "filter", "15m_EMA_confirmation", "20/50"),
        Variant("filter_body_50", "filter", "minimum_body_ratio", "0.50"),
        Variant("filter_body_55", "filter", "minimum_body_ratio", "0.55"),
        Variant("filter_body_65", "filter", "minimum_body_ratio", "0.65"),
    ))
    return tuple(variants)


VARIANTS = build_variants()


def _ema(values: Sequence[float], length: int) -> list[float | None]:
    result: list[float | None] = [None] * len(values)
    if length <= 0:
        raise ValueError("EMA length must be positive")
    if len(values) < length:
        return result
    current = sum(values[:length]) / length
    result[length - 1] = current
    alpha = 2.0 / (length + 1)
    for index in range(length, len(values)):
        current = alpha * values[index] + (1 - alpha) * current
        result[index] = current
    return result


def _atr(
    bars: Sequence[Mapping[str, object]],
    length: int,
) -> list[float | None]:
    result: list[float | None] = [None] * len(bars)
    if length <= 0:
        raise ValueError("ATR length must be positive")
    true_ranges: list[float] = []
    previous_close: float | None = None
    for bar in bars:
        high, low, close = (
            float(bar["high"]),
            float(bar["low"]),
            float(bar["close"]),
        )
        true_ranges.append(
            high - low
            if previous_close is None
            else max(
                high - low,
                abs(high - previous_close),
                abs(low - previous_close),
            )
        )
        previous_close = close
    if len(bars) < length:
        return result
    current = sum(true_ranges[:length]) / length
    result[length - 1] = current
    for index in range(length, len(bars)):
        current = (current * (length - 1) + true_ranges[index]) / length
        result[index] = current
    return result


def _adx(
    bars: Sequence[Mapping[str, object]],
    length: int = 14,
) -> list[float | None]:
    size = len(bars)
    result: list[float | None] = [None] * size
    if length <= 0:
        raise ValueError("ADX length must be positive")
    if size < length * 2:
        return result

    tr_values = [0.0] * size
    plus_dm = [0.0] * size
    minus_dm = [0.0] * size
    for index in range(1, size):
        current = bars[index]
        previous = bars[index - 1]
        high, low = float(current["high"]), float(current["low"])
        previous_high, previous_low = (
            float(previous["high"]),
            float(previous["low"]),
        )
        previous_close = float(previous["close"])
        tr_values[index] = max(
            high - low,
            abs(high - previous_close),
            abs(low - previous_close),
        )
        upward = high - previous_high
        downward = previous_low - low
        if upward > downward and upward > 0:
            plus_dm[index] = upward
        if downward > upward and downward > 0:
            minus_dm[index] = downward

    smoothed_tr = sum(tr_values[1:length + 1])
    smoothed_plus = sum(plus_dm[1:length + 1])
    smoothed_minus = sum(minus_dm[1:length + 1])
    dx_values: list[tuple[int, float]] = []
    for index in range(length, size):
        if index > length:
            smoothed_tr = smoothed_tr - smoothed_tr / length + tr_values[index]
            smoothed_plus = (
                smoothed_plus - smoothed_plus / length + plus_dm[index]
            )
            smoothed_minus = (
                smoothed_minus - smoothed_minus / length + minus_dm[index]
            )
        if smoothed_tr <= 0:
            dx = 0.0
        else:
            plus_di = 100 * smoothed_plus / smoothed_tr
            minus_di = 100 * smoothed_minus / smoothed_tr
            denominator = plus_di + minus_di
            dx = (
                100 * abs(plus_di - minus_di) / denominator
                if denominator > 0
                else 0.0
            )
        dx_values.append((index, dx))
    if len(dx_values) < length:
        return result
    first_index = dx_values[length - 1][0]
    current_adx = sum(value for _, value in dx_values[:length]) / length
    result[first_index] = current_adx
    for index, dx in dx_values[length:]:
        current_adx = (current_adx * (length - 1) + dx) / length
        result[index] = current_adx
    return result


def _fifteen_minute_closes(
    bars_by_date: Mapping[date, Sequence[Mapping[str, object]]],
) -> list[tuple[datetime, float]]:
    fifteen: list[tuple[datetime, float]] = []
    for session_date in sorted(bars_by_date):
        groups: dict[int, list[Mapping[str, object]]] = defaultdict(list)
        for bar in bars_by_date[session_date]:
            timestamp = datetime.fromisoformat(str(bar["timestamp"]))
            offset = int(
                (timestamp - datetime.combine(session_date, SESSION_OPEN))
                .total_seconds()
                // 60
            )
            if offset <= 0:
                continue
            groups[(offset - 1) // 15].append(bar)
        for group in sorted(groups):
            members = sorted(
                groups[group],
                key=lambda bar: str(bar["timestamp"]),
            )
            if len(members) != 3:
                continue
            times = [
                datetime.fromisoformat(str(bar["timestamp"]))
                for bar in members
            ]
            if any(
                current - previous != timedelta(minutes=5)
                for previous, current in zip(times, times[1:])
            ):
                continue
            fifteen.append((times[-1], float(members[-1]["close"])))
    return fifteen


@dataclass
class IndexMarket:
    index: str
    ordered_bars: list[dict[str, object]]
    bars_by_date: dict[date, list[dict[str, object]]]
    indicators: list[IndicatorBar]
    atr14: list[float | None]
    adx14: list[float | None]
    ema9: list[float | None]
    ema21: list[float | None]
    ema20_15m_by_timestamp: dict[str, float | None]
    ema50_15m_by_timestamp: dict[str, float | None]
    directions_by_parent: dict[str, list[int | None]]
    offsets_by_date: dict[date, int]
    index_rows_by_date: dict[date, list[dict[str, str]]]


def build_market_data(
    data: ReplayData,
    index: str,
) -> IndexMarket:
    bars_by_date, ordered_raw, _ = five_minute_bars(data, index)
    ordered = [dict(bar) for bar in ordered_raw]
    indicators = calculate_indicators(ordered)
    if len(indicators) != len(ordered):
        raise RuntimeError(f"Indicator count mismatch for {index}")

    closes = [float(bar["close"]) for bar in ordered]
    ema9, ema21 = _ema(closes, 9), _ema(closes, 21)
    atr14, adx14 = _atr(ordered, 14), _adx(ordered, 14)

    fifteen = _fifteen_minute_closes(bars_by_date)
    fifteen_closes = [close for _, close in fifteen]
    ema20_values = _ema(fifteen_closes, 20)
    ema50_values = _ema(fifteen_closes, 50)
    fifteen_times = [timestamp for timestamp, _ in fifteen]
    ema20_by_timestamp: dict[str, float | None] = {}
    ema50_by_timestamp: dict[str, float | None] = {}
    pointer = 0
    current20: float | None = None
    current50: float | None = None
    for bar in ordered:
        timestamp = datetime.fromisoformat(str(bar["timestamp"]))
        while pointer < len(fifteen_times) and fifteen_times[pointer] <= timestamp:
            current20 = ema20_values[pointer]
            current50 = ema50_values[pointer]
            pointer += 1
        key = str(bar["timestamp"])
        ema20_by_timestamp[key] = current20
        ema50_by_timestamp[key] = current50

    offsets: dict[date, int] = {}
    offset = 0
    baseline_directions = supertrend_directions(ordered, 22, 3.0)
    directions_by_parent: dict[str, list[int | None]] = {
        "baseline_atr22_mult3_lb3_window0": baseline_directions,
        "atr22_mult3_lb3_window1": baseline_directions,
    }
    for session_date in sorted(bars_by_date):
        offsets[session_date] = offset
        offset += len(bars_by_date[session_date])

    index_rows: dict[date, list[dict[str, str]]] = {}
    for (bar_index, session_date), rows in data.index_bars.items():
        if bar_index == index:
            index_rows[session_date] = sorted(
                (row for row in rows if not int(row.get("partial") or 0)),
                key=lambda row: row["timestamp"],
            )

    return IndexMarket(
        index=index,
        ordered_bars=ordered,
        bars_by_date={key: list(value) for key, value in bars_by_date.items()},
        indicators=indicators,
        atr14=atr14,
        adx14=adx14,
        ema9=ema9,
        ema21=ema21,
        ema20_15m_by_timestamp=ema20_by_timestamp,
        ema50_15m_by_timestamp=ema50_by_timestamp,
        directions_by_parent=directions_by_parent,
        offsets_by_date=offsets,
        index_rows_by_date=index_rows,
    )


def feature_for(
    market: IndexMarket,
    absolute_index: int,
) -> dict[str, float | None]:
    bar = market.ordered_bars[absolute_index]
    timestamp = str(bar["timestamp"])
    high, low = float(bar["high"]), float(bar["low"])
    candle_range = high - low
    body_ratio = (
        abs(float(bar["close"]) - float(bar["open"])) / candle_range
        if candle_range > 0
        else 0.0
    )
    return {
        "atr14": market.atr14[absolute_index],
        "adx14": market.adx14[absolute_index],
        "ema9": market.ema9[absolute_index],
        "ema21": market.ema21[absolute_index],
        "ema20_15m": market.ema20_15m_by_timestamp[timestamp],
        "ema50_15m": market.ema50_15m_by_timestamp[timestamp],
        "body_ratio": body_ratio,
    }


def filter_passes(
    side: str,
    feature: Mapping[str, float | None],
    variant_id: str,
) -> bool:
    if variant_id == "baseline":
        return True
    if variant_id == "filter_adx_20":
        return feature["adx14"] is not None and feature["adx14"] > 20
    if variant_id == "filter_adx_25":
        return feature["adx14"] is not None and feature["adx14"] > 25
    if variant_id == "filter_ema_9_21":
        fast, slow = feature["ema9"], feature["ema21"]
        return (
            fast is not None
            and slow is not None
            and (fast > slow if side == "CE" else fast < slow)
        )
    if variant_id == "filter_ema_15m_20_50":
        fast, slow = feature["ema20_15m"], feature["ema50_15m"]
        return (
            fast is not None
            and slow is not None
            and (fast > slow if side == "CE" else fast < slow)
        )
    body_threshold = {
        "filter_body_50": 0.50,
        "filter_body_55": 0.55,
        "filter_body_65": 0.65,
    }.get(variant_id)
    if body_threshold is not None:
        return (
            feature["body_ratio"] is not None
            and feature["body_ratio"] >= body_threshold
        )
    raise ValueError(f"Unknown entry filter: {variant_id}")


def _slippage_price(price: float, rate: float, *, is_buy: bool) -> float:
    adjusted = price * (1 + rate if is_buy else 1 - rate)
    return round(max(0.0, adjusted), 4)


def _period_for(value: str) -> str:
    month = value[:7]
    if month == SELECTION_MONTH:
        return "november_development"
    if month == COMPARISON_MONTH:
        return "december_comparative"
    return "other"


def _exit_fill(
    *,
    data: ReplayData,
    index: str,
    symbol: str,
    signal_time: datetime,
) -> dict[str, str] | None:
    bar = next_option_bar(
        index=index,
        symbol=symbol,
        timestamp=signal_time,
        rows_by_symbol=data.rows_by_symbol,
    )
    if bar is None:
        return None
    if datetime.fromisoformat(bar["timestamp"]).time() > EXIT_TIME:
        return None
    return bar


def _entry_fill(
    *,
    data: ReplayData,
    index: str,
    symbol: str,
    signal_time: datetime,
) -> dict[str, str] | None:
    return next_option_bar(
        index=index,
        symbol=symbol,
        timestamp=signal_time,
        rows_by_symbol=data.rows_by_symbol,
        before_time=EXIT_TIME,
    )


def _order_fee(
    *,
    index: str,
    price: float,
    quantity: int,
    is_buy: bool,
) -> dict[str, float]:
    return option_order_charges(
        index=index,
        premium=price,
        quantity=quantity,
        is_buy=is_buy,
    )


def _new_position(
    *,
    data: ReplayData,
    parent: Mapping[str, object],
    index: str,
    session_date: date,
    signal_time: datetime,
    side: str,
    selected: Mapping[str, str],
    fill: Mapping[str, str],
    spot_signal_close: float,
    feature: Mapping[str, float | None],
    previous_bars: Sequence[Mapping[str, object]],
    slippage_rate: float,
    scenario_id: str,
    variant: Variant,
) -> dict[str, object]:
    raw_entry = float(fill["open"])
    entry_price = _slippage_price(raw_entry, slippage_rate, is_buy=True)
    lot_size = int(float(selected.get("lot_size") or 0))
    if lot_size <= 0:
        raise ValueError(f"Invalid lot size for {selected.get('symbol')}")
    quantity = lot_size * LOTS
    entry_fee = _order_fee(
        index=index,
        price=entry_price,
        quantity=quantity,
        is_buy=True,
    )
    entry_time = datetime.fromisoformat(fill["timestamp"])
    underlying_row = next(
        (
            row for row in data.index_bars.get((index, session_date), [])
            if row["timestamp"] == fill["timestamp"]
        ),
        None,
    )
    if underlying_row is None:
        spot_entry = spot_signal_close
    else:
        spot_entry = float(underlying_row["open"])

    atr14 = feature["atr14"]
    risk = float(atr14) if atr14 is not None and float(atr14) > 0 else None
    previous = list(previous_bars)
    swing_levels: dict[int, float | None] = {}
    for lookback in (3, 5):
        if len(previous) >= lookback:
            sample = previous[-lookback:]
            swing_levels[lookback] = (
                min(float(bar["low"]) for bar in sample)
                if side == "CE"
                else max(float(bar["high"]) for bar in sample)
            )
        else:
            swing_levels[lookback] = None

    return {
        "strategy": parent["strategy"],
        "parent_config_id": parent["parent_config_id"],
        "variant_id": variant.variant_id,
        "variant_category": variant.category,
        "slippage_scenario": scenario_id,
        "slippage_rate": slippage_rate,
        "slippage_rate_pct_per_side": round(slippage_rate * 100, 4),
        "index": index,
        "session_date": session_date.isoformat(),
        "signal_timestamp": signal_time.isoformat(sep=" "),
        "entry_timestamp": entry_time.isoformat(sep=" "),
        "side": side,
        "option_symbol": selected["symbol"],
        "option_expiry": selected["expiry"],
        "strike": selected["strike"],
        "lots": LOTS,
        "lot_size": lot_size,
        "initial_quantity": quantity,
        "remaining_lots": LOTS,
        "entry_option_raw": raw_entry,
        "option_entry": entry_price,
        "entry_slippage_inr": round((entry_price - raw_entry) * quantity, 2),
        "entry_charges_inr": entry_fee["total_charges_inr"],
        "entry_charge_breakdown": json.dumps(entry_fee, sort_keys=True),
        "underlying_signal_close": spot_signal_close,
        "underlying_entry": spot_entry,
        "initial_risk_points": risk,
        "atr14_at_entry": risk,
        "swing_low_3": swing_levels[3] if side == "CE" else None,
        "swing_high_3": swing_levels[3] if side == "PE" else None,
        "swing_low_5": swing_levels[5] if side == "CE" else None,
        "swing_high_5": swing_levels[5] if side == "PE" else None,
        "target_premium": round(spot_signal_close * 0.01, 4),
        "exit_events": [],
        "gross_realized_pnl_inr": 0.0,
        "exit_charges_inr": 0.0,
        "exit_slippage_inr": 0.0,
        "partial_lots_exited": 0,
        "best_favorable_underlying": spot_entry,
        "active_stop_level": None,
        "breakeven_activated": False,
        "partial_target_hit": False,
        "pending_exit": None,
        "unfilled_exit_reason": "",
    }


def _record_exit(
    position: dict[str, object],
    exit_bar: Mapping[str, str],
    reason: str,
    *,
    slippage_rate: float,
    lots_to_exit: int,
) -> bool:
    if lots_to_exit <= 0 or lots_to_exit > int(position["remaining_lots"]):
        raise ValueError("Invalid exit lot count")
    raw_price = float(exit_bar["open"])
    price = _slippage_price(raw_price, slippage_rate, is_buy=False)
    quantity = int(position["lot_size"]) * lots_to_exit
    entry_price = float(position["option_entry"])
    gross = (price - entry_price) * quantity
    charges = _order_fee(
        index=str(position["index"]),
        price=price,
        quantity=quantity,
        is_buy=False,
    )
    exit_time = datetime.fromisoformat(exit_bar["timestamp"])
    position["exit_events"].append({
        "timestamp": exit_bar["timestamp"],
        "reason": reason,
        "lots": lots_to_exit,
        "quantity": quantity,
        "option_exit_raw": raw_price,
        "option_exit": price,
        "exit_slippage_inr": round((raw_price - price) * quantity, 2),
        "gross_pnl_inr": round(gross, 2),
        "charges_inr": charges["total_charges_inr"],
        "charge_breakdown": charges,
    })
    position["gross_realized_pnl_inr"] = round(
        float(position["gross_realized_pnl_inr"]) + gross,
        2,
    )
    position["exit_charges_inr"] = round(
        float(position["exit_charges_inr"])
        + float(charges["total_charges_inr"]),
        2,
    )
    position["exit_slippage_inr"] = round(
        float(position["exit_slippage_inr"])
        + (raw_price - price) * quantity,
        2,
    )
    position["remaining_lots"] = (
        int(position["remaining_lots"]) - lots_to_exit
    )
    position["partial_lots_exited"] = (
        int(position["partial_lots_exited"]) + lots_to_exit
    )
    position["last_exit_timestamp"] = exit_time.isoformat(sep=" ")
    position["last_exit_price"] = price
    position["last_exit_reason"] = reason
    return int(position["remaining_lots"]) == 0


def _position_trade_record(
    position: Mapping[str, object],
    market: IndexMarket,
    data: ReplayData,
) -> dict[str, object]:
    exits = list(position["exit_events"])
    if not exits:
        raise ValueError("Cannot create a completed trade without an exit")
    exit_time = datetime.fromisoformat(str(exits[-1]["timestamp"]))
    entry_time = datetime.fromisoformat(str(position["entry_timestamp"]))
    symbol = str(position["option_symbol"])
    index = str(position["index"])
    session_date = date.fromisoformat(str(position["session_date"]))
    option_bars = [
        row for row in data.rows_by_symbol.get((index, symbol), [])
        if row["timestamp"].startswith(session_date.isoformat())
        and entry_time <= datetime.fromisoformat(row["timestamp"]) < exit_time
    ]
    exit_price = float(position["last_exit_price"])
    entry_price = float(position["option_entry"])
    option_highs = [float(row["high"]) for row in option_bars]
    option_lows = [float(row["low"]) for row in option_bars]
    option_mfe_points = max([exit_price, entry_price, *option_highs]) - entry_price
    option_mae_points = min([exit_price, entry_price, *option_lows]) - entry_price
    quantity = int(position["initial_quantity"])
    option_mfe = max(0.0, option_mfe_points * quantity)
    option_mae = min(0.0, option_mae_points * quantity)

    index_rows = market.index_rows_by_date.get(session_date, [])
    underlying_bars = [
        row for row in index_rows
        if entry_time <= datetime.fromisoformat(row["timestamp"]) < exit_time
    ]
    entry_row = next(
        (row for row in index_rows if row["timestamp"] == position["entry_timestamp"]),
        None,
    )
    exit_time_text = str(exits[-1]["timestamp"])
    exit_row = next(
        (row for row in index_rows if row["timestamp"] == exit_time_text),
        None,
    )
    if exit_row is None:
        exit_candidates = [
            row for row in index_rows if row["timestamp"] < exit_time_text
        ]
        exit_row = exit_candidates[-1] if exit_candidates else None
    underlying_entry = (
        float(entry_row["open"])
        if entry_row is not None
        else float(position["underlying_entry"])
    )
    underlying_exit = (
        float(exit_row["open"])
        if exit_row is not None and exit_row["timestamp"] == exit_time_text
        else float(exit_row["close"])
        if exit_row is not None
        else None
    )
    direction = 1 if position["side"] == "CE" else -1
    favorable_moves: list[float] = []
    adverse_moves: list[float] = []
    for row in underlying_bars:
        high, low = float(row["high"]), float(row["low"])
        if direction == 1:
            favorable_moves.append(high - underlying_entry)
            adverse_moves.append(low - underlying_entry)
        else:
            favorable_moves.append(underlying_entry - low)
            adverse_moves.append(underlying_entry - high)
    if underlying_exit is not None:
        favorable_moves.append(direction * (underlying_exit - underlying_entry))
        adverse_moves.append(direction * (underlying_exit - underlying_entry))
    underlying_mfe_points = max([0.0, *favorable_moves])
    underlying_mae_points = min([0.0, *adverse_moves])
    realized_gross = float(position["gross_realized_pnl_inr"])
    entry_charges = float(position["entry_charges_inr"])
    exit_charges = float(position["exit_charges_inr"])
    total_charges = entry_charges + exit_charges
    net = realized_gross - total_charges
    expiry_date = date.fromisoformat(str(position["option_expiry"])[:10])
    weighted_exit = sum(
        float(item["option_exit"]) * int(item["quantity"])
        for item in exits
    ) / quantity
    record = dict(position)
    record.pop("exit_events", None)
    record.pop("pending_exit", None)
    record.update({
        "exit_timestamp": exits[-1]["timestamp"],
        "option_exit": round(weighted_exit, 4),
        "exit_reason": "+".join(str(item["reason"]) for item in exits),
        "exit_events_json": json.dumps(exits, sort_keys=True),
        "exit_charges_inr": round(exit_charges, 2),
        "total_charges_inr": round(total_charges, 2),
        "gross_pnl_inr": round(realized_gross, 2),
        "net_pnl_inr": round(net, 2),
        "total_slippage_inr": round(
            float(position["entry_slippage_inr"])
            + float(position["exit_slippage_inr"]),
            2,
        ),
        "holding_minutes": round(
            (exit_time - entry_time).total_seconds() / 60,
            2,
        ),
        "is_expiry_day": "yes" if expiry_date == session_date else "no",
        "underlying_exit": underlying_exit,
        "underlying_move_points": (
            round(underlying_exit - underlying_entry, 4)
            if underlying_exit is not None
            else ""
        ),
        "underlying_move_pct": (
            round((underlying_exit / underlying_entry - 1) * 100, 4)
            if underlying_entry and underlying_exit is not None
            else 0.0
        ),
        "underlying_directional_move_points": (
            round(direction * (underlying_exit - underlying_entry), 4)
            if underlying_exit is not None
            else ""
        ),
        "underlying_mfe_points": round(underlying_mfe_points, 4),
        "underlying_mae_points": round(underlying_mae_points, 4),
        "option_premium_move_points": round(weighted_exit - entry_price, 4),
        "option_premium_move_pct": (
            round((weighted_exit / entry_price - 1) * 100, 4)
            if entry_price
            else 0.0
        ),
        "mfe_option_points": round(option_mfe_points, 4),
        "mae_option_points": round(option_mae_points, 4),
        "maximum_unrealized_profit_gross_inr": round(option_mfe, 2),
        "maximum_unrealized_loss_gross_inr": round(option_mae, 2),
        "realized_profit_pct_of_mfe": (
            round(realized_gross / option_mfe * 100, 2)
            if option_mfe > 0
            else ""
        ),
        "profit_given_back_gross_inr": round(
            max(0.0, option_mfe - realized_gross),
            2,
        ),
        "session_period": _period_for(str(position["session_date"])),
        "initial_quantity": quantity,
        "entry_charges_inr": round(entry_charges, 2),
        "exit_charge_breakdown": json.dumps(
            [item["charge_breakdown"] for item in exits],
            sort_keys=True,
        ),
    })
    return record


def _risk_levels(
    position: dict[str, object],
    variant: Variant,
) -> tuple[float | None, float | None, float | None]:
    side = str(position["side"])
    entry = float(position["underlying_entry"])
    risk = position["initial_risk_points"]
    if risk is None or float(risk) <= 0:
        return None, None, None
    risk = float(risk)
    stop: float | None = None
    target: float | None = None
    partial_target: float | None = None
    if variant.variant_id.startswith("atr_stop_"):
        multiple = float(variant.value)
        stop = entry - multiple * risk if side == "CE" else entry + multiple * risk
    elif variant.variant_id.startswith("swing_stop_"):
        lookback = int(variant.value)
        stop = (
            position["swing_low_3"] if lookback == 3 else position["swing_low_5"]
        ) if side == "CE" else (
            position["swing_high_3"] if lookback == 3 else position["swing_high_5"]
        )
        stop = float(stop) if stop is not None else None
    elif variant.variant_id.startswith("target_"):
        multiple = float(variant.value.rstrip("R"))
        target = entry + multiple * risk if side == "CE" else entry - multiple * risk
    elif variant.variant_id.startswith("breakeven_"):
        trigger = float(variant.value.rstrip("R")) * risk
        position["breakeven_trigger_points"] = trigger
    elif variant.variant_id.startswith("atr_trail_"):
        multiple = float(variant.value)
        stop = entry - multiple * risk if side == "CE" else entry + multiple * risk
        position["trail_multiple"] = multiple
    elif variant.variant_id == "partial_1_5R_trail_1ATR":
        partial_target = entry + 1.5 * risk if side == "CE" else entry - 1.5 * risk
        position["trail_multiple"] = 1.0
    return stop, target, partial_target


def _check_price_exit(
    position: dict[str, object],
    variant: Variant,
    bar: Mapping[str, object],
) -> tuple[str, int] | None:
    side = str(position["side"])
    high, low = float(bar["high"]), float(bar["low"])
    stop, target, partial_target = _risk_levels(position, variant)

    active_stop = stop
    if position.get("active_stop_level") is not None:
        old_stop = float(position["active_stop_level"])
        if active_stop is None:
            active_stop = old_stop
        elif side == "CE":
            active_stop = max(active_stop, old_stop)
        else:
            active_stop = min(active_stop, old_stop)

    if variant.variant_id.startswith("breakeven_"):
        if position.get("breakeven_activated"):
            active_stop = float(position["underlying_entry"])

    stop_hit = (
        active_stop is not None
        and (low <= active_stop if side == "CE" else high >= active_stop)
    )
    target_hit = (
        target is not None
        and (high >= target if side == "CE" else low <= target)
    )
    partial_hit = (
        partial_target is not None
        and not position["partial_target_hit"]
        and (high >= partial_target if side == "CE" else low <= partial_target)
    )
    if stop_hit:
        return "CUSTOM_STOP", int(position["remaining_lots"])
    if target_hit:
        return "FIXED_TARGET", int(position["remaining_lots"])
    if partial_hit:
        return "PARTIAL_TARGET_1_5R", 1
    return None


def _update_protective_state(
    position: dict[str, object],
    variant: Variant,
    bar: Mapping[str, object],
    feature: Mapping[str, float | None],
) -> None:
    side = str(position["side"])
    entry = float(position["underlying_entry"])
    high, low = float(bar["high"]), float(bar["low"])
    risk = position["initial_risk_points"]
    if risk is not None and float(risk) > 0:
        favorable = high - entry if side == "CE" else entry - low
        if variant.variant_id.startswith("breakeven_"):
            trigger = float(position.get("breakeven_trigger_points") or 0)
            if favorable >= trigger:
                position["breakeven_activated"] = True
        if variant.variant_id.startswith("atr_trail_") or (
            variant.variant_id == "partial_1_5R_trail_1ATR"
            and position["partial_target_hit"]
        ):
            multiple = float(position.get("trail_multiple") or 1.0)
            previous_best = float(position["best_favorable_underlying"])
            best = max(previous_best, high) if side == "CE" else min(previous_best, low)
            position["best_favorable_underlying"] = best
            current_atr = feature["atr14"]
            if current_atr is not None and float(current_atr) > 0:
                proposed = (
                    best - multiple * float(current_atr)
                    if side == "CE"
                    else best + multiple * float(current_atr)
                )
                old_stop = position.get("active_stop_level")
                if old_stop is None:
                    position["active_stop_level"] = proposed
                elif side == "CE":
                    position["active_stop_level"] = max(
                        float(old_stop),
                        proposed,
                    )
                else:
                    position["active_stop_level"] = min(
                        float(old_stop),
                        proposed,
                    )


def _activate_partial_trail(
    position: dict[str, object],
    feature: Mapping[str, float | None],
) -> None:
    risk = position["initial_risk_points"]
    atr = feature["atr14"]
    if risk is None or atr is None or float(atr) <= 0:
        return
    side = str(position["side"])
    entry = float(position["underlying_entry"])
    target = entry + 1.5 * float(risk) if side == "CE" else entry - 1.5 * float(risk)
    position["best_favorable_underlying"] = target
    position["active_stop_level"] = (
        target - float(atr) if side == "CE" else target + float(atr)
    )


def _generate_entry(
    *,
    data: ReplayData,
    market: IndexMarket,
    parent: Mapping[str, object],
    variant: Variant,
    session_date: date,
    timestamp: datetime,
    local_index: int,
    absolute_index: int,
    bars: Sequence[Mapping[str, object]],
    directions: Sequence[int | None],
    active_setup: dict[str, object],
) -> tuple[str | None, dict[str, object]]:
    state = active_setup
    feature = feature_for(market, absolute_index)
    if parent["strategy"] == "strategy1kingmaker":
        if not (ENTRY_START <= timestamp.time() < ENTRY_CUTOFF):
            return None, state
        pivot = data.pivots.get((market.index, session_date))
        if pivot is None:
            return None, state
        indicator = market.indicators[absolute_index]
        side = kingmaker_entry_side(
            indicator,
            resistance_1=pivot[0],
            support_1=pivot[1],
            config=parent,
        )
        if side and filter_passes(side, feature, variant.variant_id):
            return side, state
        return None, state

    if not (ENTRY_START <= timestamp.time() < EXIT_TIME):
        return None, state
    absolute = market.offsets_by_date[session_date] + local_index
    new_flip = _flip_side(market.ordered_bars, directions, absolute)
    direction = directions[absolute]
    if new_flip is not None:
        state["side"] = new_flip
        state["flip_index"] = local_index
    elif (
        state.get("side") is not None
        and direction != (1 if state["side"] == "CE" else -1)
    ):
        state["side"] = None
        state["flip_index"] = None
    flip_window = int(parent["flip_window"])
    flip_index = state.get("flip_index")
    setup_side = state.get("side")
    if setup_side is None or flip_index is None:
        return None, state
    if local_index - int(flip_index) > flip_window:
        state["side"] = None
        state["flip_index"] = None
        return None, state
    breakout = _breakout_side(
        bars,
        directions[
            market.offsets_by_date[session_date]:
            market.offsets_by_date[session_date] + len(bars)
        ],
        local_index,
        int(parent["breakout_lookback"]),
    )
    if breakout == setup_side and filter_passes(
        breakout,
        feature,
        variant.variant_id,
    ):
        state["entry_flip_index"] = int(flip_index)
        return breakout, state
    return None, state


def _new_coverage(
    *,
    parent: Mapping[str, object],
    variant: Variant,
    scenario_id: str,
    index: str,
    session_date: date,
    session_complete: bool,
    source_file: str,
) -> dict[str, object]:
    return {
        "strategy": parent["strategy"],
        "parent_config_id": parent["parent_config_id"],
        "variant_id": variant.variant_id,
        "slippage_scenario": scenario_id,
        "slippage_rate_pct_per_side": 0.0,
        "index": index,
        "session_date": session_date.isoformat(),
        "period": _period_for(session_date.isoformat()),
        "source_file": source_file,
        "session_complete": "yes" if session_complete else "no",
        "missing_selection_quotes": 0,
        "missing_entry_option_bars": 0,
        "missing_exit_option_bars": 0,
        "unfilled_exit_reasons": "",
        "status": "READY",
    }


def _session_rows(
    market: IndexMarket,
    session_date: date,
) -> tuple[list[dict[str, object]], list[IndicatorBar], list[int | None]]:
    bars = market.bars_by_date.get(session_date, [])
    if not bars:
        return [], [], []
    start = market.offsets_by_date[session_date]
    stop = start + len(bars)
    indicators = market.indicators[start:stop]
    directions = market.directions_by_parent[
        "baseline_atr22_mult3_lb3_window0"
    ][start:stop]
    return bars, indicators, directions


def _underlying_exit_reason(
    parent: Mapping[str, object],
    position: Mapping[str, object],
    indicator: IndicatorBar,
    direction: int | None,
) -> str | None:
    if parent["strategy"] == "strategy1kingmaker":
        return kingmaker_exit_reason(str(position["side"]), indicator)
    side = str(position["side"])
    if side == "CE" and direction == -1:
        return "OPPOSITE_SUPERTREND_FLIP"
    if side == "PE" and direction == 1:
        return "OPPOSITE_SUPERTREND_FLIP"
    return None


def _finish_exit(
    position: dict[str, object],
    pending: Mapping[str, object],
    *,
    slippage_rate: float,
) -> bool:
    fill = pending["fill"]
    closed = _record_exit(
        position,
        fill,
        str(pending["reason"]),
        slippage_rate=slippage_rate,
        lots_to_exit=int(pending["lots"]),
    )
    if str(pending["reason"]) == "PARTIAL_TARGET_1_5R":
        position["partial_target_hit"] = True
    position["pending_exit"] = None
    return closed


def _schedule_exit(
    position: dict[str, object],
    *,
    data: ReplayData,
    trigger_time: datetime,
    reason: str,
    lots_to_exit: int,
    slippage_rate: float,
    current_time: datetime,
    coverage: dict[str, object],
) -> bool:
    fill = _exit_fill(
        data=data,
        index=str(position["index"]),
        symbol=str(position["option_symbol"]),
        signal_time=trigger_time,
    )
    if fill is None:
        coverage["missing_exit_option_bars"] = (
            int(coverage["missing_exit_option_bars"]) + 1
        )
        coverage["unfilled_exit_reasons"] = (
            str(coverage["unfilled_exit_reasons"]) + f"{reason};"
        )
        position["unfilled_exit_reason"] = reason
        return False
    pending = {
        "fill": fill,
        "fill_timestamp": fill["timestamp"],
        "reason": reason,
        "lots": lots_to_exit,
    }
    fill_time = datetime.fromisoformat(fill["timestamp"])
    if fill_time <= current_time:
        closed = _finish_exit(
            position,
            pending,
            slippage_rate=slippage_rate,
        )
        position["last_exit_decision_time"] = current_time.isoformat(sep=" ")
        return closed
    position["pending_exit"] = pending
    return False


def _close_record_if_ready(
    position: dict[str, object] | None,
    *,
    closed: bool,
    market: IndexMarket,
    data: ReplayData,
    trades: list[dict[str, object]],
) -> dict[str, object] | None:
    if not closed or position is None:
        return position
    trades.append(_position_trade_record(position, market, data))
    return None


def _trade_signature(row: Mapping[str, object]) -> tuple[str, ...]:
        return tuple(
            str(row.get(key, ""))
            for key in (
                "index",
                "session_date",
                "side",
                "option_symbol",
                "signal_timestamp",
                "entry_timestamp",
                "exit_timestamp",
                "exit_reason",
            )
        )


def _identity_report(
        trade_log_path: Path,
        *,
        strategy: str,
        first_config: str,
        second_config: str,
) -> dict[str, object]:
        if not trade_log_path.exists():
            return {
                "comparison_source": "phase1_trade_log",
                "strategy": strategy,
                "first_config": first_config,
                "second_config": second_config,
                "first_trade_count": 0,
                "second_trade_count": 0,
                "identical_entries_and_exits": "phase1_trade_log_missing",
            }
        with trade_log_path.open(newline="", encoding="utf-8") as file:
            rows = list(csv.DictReader(file))
        first = sorted(
            _trade_signature(row)
            for row in rows
            if row.get("config_id") == first_config
        )
        second = sorted(
            _trade_signature(row)
            for row in rows
            if row.get("config_id") == second_config
        )
        return {
            "comparison_source": "phase1_trade_log",
            "strategy": strategy,
            "first_config": first_config,
            "second_config": second_config,
            "first_trade_count": len(first),
            "second_trade_count": len(second),
            "identical_entries_and_exits": (
                "yes"
                if first and second and first == second
                else "no_trades"
                if not first and not second
                else "no"
            ),
        }


def _phase2_identity_report(
        trades: Sequence[Mapping[str, object]],
        *,
        strategy: str,
        first_config: str,
        second_config: str,
) -> dict[str, object]:
        selected = [
            row for row in trades
            if row.get("strategy") == strategy
            and row.get("variant_id") == "baseline"
            and row.get("slippage_scenario") == "slip_0"
        ]
        first = sorted(
            _trade_signature(row)
            for row in selected
            if row.get("parent_config_id") == first_config
        )
        second = sorted(
            _trade_signature(row)
            for row in selected
            if row.get("parent_config_id") == second_config
        )
        return {
            "comparison_source": "phase2_baseline_zero_slippage",
            "strategy": strategy,
            "first_config": first_config,
            "second_config": second_config,
            "first_trade_count": len(first),
            "second_trade_count": len(second),
            "identical_entries_and_exits": "yes" if first == second else "no",
        }


def _metric_rows(
        trades: Sequence[Mapping[str, object]],
        marks: Sequence[Mapping[str, object]],
) -> dict[str, object]:
        ordered = sorted(
            trades,
            key=lambda row: str(row.get("exit_timestamp", "")),
        )
        net_values = [float(row.get("net_pnl_inr") or 0) for row in ordered]
        wins = [value for value in net_values if value > 0]
        losses = [value for value in net_values if value < 0]
        profits = sum(wins)
        loss_total = abs(sum(losses))
        balance = 0.0
        peak = 0.0
        drawdown = 0.0
        pnl_by_exit: dict[str, float] = defaultdict(float)
        for row in ordered:
            pnl_by_exit[str(row.get("exit_timestamp", ""))] += float(
                row.get("net_pnl_inr") or 0
            )
        for timestamp in sorted(pnl_by_exit):
            balance += pnl_by_exit[timestamp]
            peak = max(peak, balance)
            drawdown = max(drawdown, peak - balance)
        mfe = [
            float(row["maximum_unrealized_profit_gross_inr"])
            for row in ordered
            if row.get("maximum_unrealized_profit_gross_inr") not in (None, "")
        ]
        mae = [
            float(row["maximum_unrealized_loss_gross_inr"])
            for row in ordered
            if row.get("maximum_unrealized_loss_gross_inr") not in (None, "")
        ]
        realized_pct = [
            float(row["realized_profit_pct_of_mfe"])
            for row in ordered
            if row.get("realized_profit_pct_of_mfe") not in (None, "")
        ]
        giveback = [
            float(row["profit_given_back_gross_inr"])
            for row in ordered
            if row.get("profit_given_back_gross_inr") not in (None, "")
        ]
        return {
            "closed_trades": len(ordered),
            "wins": len(wins),
            "losses": len(losses),
            "net_pnl_inr": round(sum(net_values), 2),
            "gross_pnl_inr": round(
                sum(float(row.get("gross_pnl_inr") or 0) for row in ordered),
                2,
            ),
            "total_charges_inr": round(
                sum(float(row.get("total_charges_inr") or 0) for row in ordered),
                2,
            ),
            "total_slippage_inr": round(
                sum(float(row.get("total_slippage_inr") or 0) for row in ordered),
                2,
            ),
            "win_rate_pct": round(100 * len(wins) / len(ordered), 2) if ordered else 0,
            "profit_factor": (
                round(profits / loss_total, 6)
                if loss_total
                else (math.inf if profits else 0.0)
            ),
            "maximum_drawdown_net_inr": round(drawdown, 2),
            "expectancy_net_inr": (
                round(sum(net_values) / len(ordered), 2) if ordered else 0.0
            ),
            "average_mfe_gross_inr": round(statistics.mean(mfe), 2) if mfe else 0.0,
            "median_mfe_gross_inr": round(statistics.median(mfe), 2) if mfe else 0.0,
            "average_mae_gross_inr": round(statistics.mean(mae), 2) if mae else 0.0,
            "median_mae_gross_inr": round(statistics.median(mae), 2) if mae else 0.0,
            "average_realized_pct_of_mfe": (
                round(statistics.mean(realized_pct), 2) if realized_pct else 0.0
            ),
            "average_profit_given_back_gross_inr": (
                round(statistics.mean(giveback), 2) if giveback else 0.0
            ),
            "open_positions": len(marks),
            "open_mark_gross_unrealized_inr": round(
                sum(float(row.get("open_mark_gross_unrealized_inr") or 0) for row in marks),
                2,
            ),
            "open_realized_partial_net_inr": round(
                sum(float(row.get("realized_partial_net_pnl_inr") or 0) for row in marks),
                2,
            ),
            "open_mark_net_if_closed_inr": round(
                sum(float(row.get("open_mark_net_if_closed_inr") or 0) for row in marks),
                2,
            ),
            "average_holding_minutes": (
                round(
                    statistics.mean(
                        float(row.get("holding_minutes") or 0)
                        for row in ordered
                    ),
                    2,
                )
                if ordered
                else 0.0
            ),
        }


def _aggregate_reports(
        trades: Sequence[Mapping[str, object]],
        marks: Sequence[Mapping[str, object]],
        coverage: Sequence[Mapping[str, object]],
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
        summary: list[dict[str, object]] = []
        daily: list[dict[str, object]] = []
        keys = (
            "strategy",
            "parent_config_id",
            "variant_id",
            "slippage_scenario",
            "slippage_rate_pct_per_side",
        )
        groups: dict[tuple[object, ...], list[Mapping[str, object]]] = defaultdict(list)
        for row in trades:
            groups[tuple(row.get(key) for key in keys)].append(row)
        mark_groups: dict[tuple[object, ...], list[Mapping[str, object]]] = defaultdict(list)
        for row in marks:
            mark_groups[tuple(row.get(key) for key in keys)].append(row)
        coverage_groups: dict[tuple[object, ...], list[Mapping[str, object]]] = defaultdict(list)
        for row in coverage:
            coverage_groups[tuple(row.get(key) for key in keys)].append(row)

        all_group_keys = sorted(
            set(groups) | set(mark_groups) | set(coverage_groups),
            key=repr,
        )
        for group_key in all_group_keys:
            group_trades = groups.get(group_key, [])
            group_marks = mark_groups.get(group_key, [])
            group_coverage = coverage_groups.get(group_key, [])
            base = dict(zip(keys, group_key))
            for period in (
                "november_development",
                "december_comparative",
                "all_available_descriptive",
            ):
                for index in ("NIFTY", "SENSEX", "TOTAL"):
                    period_trades = [
                        row for row in group_trades
                        if (
                            period == "all_available_descriptive"
                            or row.get("period") == period
                        )
                        and (index == "TOTAL" or row.get("index") == index)
                    ]
                    period_marks = [
                        row for row in group_marks
                        if (
                            period == "all_available_descriptive"
                            or row.get("period") == period
                        )
                        and (index == "TOTAL" or row.get("index") == index)
                    ]
                    period_coverage = [
                        row for row in group_coverage
                        if (
                            period == "all_available_descriptive"
                            or row.get("period") == period
                        )
                        and (index == "TOTAL" or row.get("index") == index)
                    ]
                    if not period_trades and not period_marks and not period_coverage:
                        continue
                    complete_dates = {
                        row["session_date"] for row in period_coverage
                        if row["session_complete"] == "yes"
                    }
                    all_dates = {
                        row["session_date"] for row in period_coverage
                    }
                    summary.append({
                        **base,
                        "period": period,
                        "index": index,
                        "sessions_with_bars": len(all_dates),
                        "complete_sessions": len(complete_dates),
                        "partial_sessions": len(all_dates - complete_dates),
                        "missing_selection_quotes": sum(
                            int(row["missing_selection_quotes"])
                            for row in period_coverage
                        ),
                        "missing_entry_option_bars": sum(
                            int(row["missing_entry_option_bars"])
                            for row in period_coverage
                        ),
                        "missing_exit_option_bars": sum(
                            int(row["missing_exit_option_bars"])
                            for row in period_coverage
                        ),
                        **_metric_rows(period_trades, period_marks),
                    })

            group_dates = sorted({
                str(row["session_date"])
                for row in group_coverage
            })
            for day in group_dates:
                for index in ("NIFTY", "SENSEX", "TOTAL"):
                    day_trades = [
                        row for row in group_trades
                        if row.get("session_date") == day
                        and (index == "TOTAL" or row.get("index") == index)
                    ]
                    day_marks = [
                        row for row in group_marks
                        if row.get("session_date") == day
                        and (index == "TOTAL" or row.get("index") == index)
                    ]
                    day_coverage = [
                        row for row in group_coverage
                        if row.get("session_date") == day
                        and (index == "TOTAL" or row.get("index") == index)
                    ]
                    if not day_coverage:
                        continue
                    daily.append({
                        **base,
                        "period": _period_for(day),
                        "session_date": day,
                        "index": index,
                        "session_complete": (
                            "yes"
                            if all(row["session_complete"] == "yes" for row in day_coverage)
                            else "no"
                        ),
                        **_metric_rows(day_trades, day_marks),
                    })
        return summary, daily


def _rank_025(
        summary: Sequence[Mapping[str, object]],
) -> list[dict[str, object]]:
        metrics = (
            ("net_pnl_inr", True),
            ("maximum_drawdown_net_inr", False),
            ("profit_factor", True),
            ("expectancy_net_inr", True),
        )
        output: list[dict[str, object]] = []
        for index in ("NIFTY", "SENSEX", "TOTAL"):
            candidates = [
                row for row in summary
                if row["period"] == "november_development"
                and row["index"] == index
                and row["slippage_scenario"] == "slip_0_25_pct"
                and row["parent_config_id"] in (
                    "rsi_55_45",
                    "baseline_atr22_mult3_lb3_window0",
                )
            ]
            if not candidates:
                continue
            rank_by_key: dict[tuple[str, str], dict[str, float]] = {}
            for metric, high_is_good in metrics:
                ordered = sorted(
                    candidates,
                    key=lambda row: float(row.get(metric) or 0),
                    reverse=high_is_good,
                )
                start = 0
                while start < len(ordered):
                    value = float(ordered[start].get(metric) or 0)
                    end = start + 1
                    while end < len(ordered) and math.isclose(
                        value,
                        float(ordered[end].get(metric) or 0),
                        rel_tol=1e-10,
                        abs_tol=1e-10,
                    ):
                        end += 1
                    rank = (start + 1 + end) / 2
                    for row in ordered[start:end]:
                        rank_by_key.setdefault(
                            (str(row["strategy"]), str(row["variant_id"])),
                            {},
                        )[metric] = rank
                    start = end
            for row in candidates:
                ranks = rank_by_key[(str(row["strategy"]), str(row["variant_id"]))]
                output.append({
                    "strategy": row["strategy"],
                    "entry_equivalence_group": (
                        "kingmaker_55_45_60_40"
                        if row["strategy"] == "strategy1kingmaker"
                        else "supertrend_baseline_window1"
                    ),
                    "variant_id": row["variant_id"],
                    "index": index,
                    "selection_period": SELECTION_MONTH,
                    "slippage_scenario": "slip_0_25_pct",
                    "net_pnl_inr": row["net_pnl_inr"],
                    "maximum_drawdown_net_inr": row[
                        "maximum_drawdown_net_inr"
                    ],
                    "profit_factor": row["profit_factor"],
                    "expectancy_net_inr": row["expectancy_net_inr"],
                    "net_pnl_rank": ranks["net_pnl_inr"],
                    "drawdown_rank": ranks["maximum_drawdown_net_inr"],
                    "profit_factor_rank": ranks["profit_factor"],
                    "expectancy_rank": ranks["expectancy_net_inr"],
                    "average_rank": round(statistics.mean(ranks.values()), 4),
                })
        return sorted(
            output,
            key=lambda row: (
                str(row["index"]),
                float(row["average_rank"]),
                str(row["strategy"]),
                str(row["variant_id"]),
            ),
        )


def _phase1_comparison(
        summary: Sequence[Mapping[str, object]],
        workspace: Path,
) -> list[dict[str, object]]:
        phase1_dirs = {
            "strategy1kingmaker": workspace
            / "data"
            / "nov_dec_strategy1kingmaker",
            "strategy2supertrend3bar": workspace
            / "data"
            / "nov_dec_strategy2supertrend3bar",
        }
        results: list[dict[str, object]] = []
        for row in summary:
            if (
                row["period"] not in (
                    "november_development",
                    "december_comparative",
                )
                or row["index"] != "TOTAL"
                or row["variant_id"] != "baseline"
                or row["slippage_scenario"] != "slip_0"
            ):
                continue
            folder = phase1_dirs[str(row["strategy"])]
            phase1_path = folder / "configuration_summary.csv"
            matching = None
            if phase1_path.exists():
                with phase1_path.open(newline="", encoding="utf-8") as file:
                    matching = next(
                        (
                            item for item in csv.DictReader(file)
                            if item.get("config_id") == row["parent_config_id"]
                            and item.get("index") == "TOTAL"
                            and (
                                item.get("period")
                                == (
                                    "selection"
                                    if row["period"] == "november_development"
                                    else "holdout"
                                )
                            )
                        ),
                        None,
                    )
            results.append({
                "strategy": row["strategy"],
                "parent_config_id": row["parent_config_id"],
                "period": row["period"],
                "index": "TOTAL",
                "phase2_zero_slippage_net_pnl_inr": row["net_pnl_inr"],
                "phase1_net_pnl_inr": (
                    matching.get("net_pnl_inr", "") if matching else ""
                ),
                "phase2_zero_slippage_profit_factor": row["profit_factor"],
                "phase1_profit_factor": (
                    matching.get("profit_factor", "") if matching else ""
                ),
                "phase2_zero_slippage_max_drawdown_inr": (
                    row["maximum_drawdown_net_inr"]
                ),
                "phase2_closed_trades": row["closed_trades"],
                "phase1_closed_trades": (
                    matching.get("closed_trades", "")
                    if matching
                    else ""
                ),
                "phase1_max_drawdown_inr": (
                    matching.get("maximum_drawdown_net_inr", "")
                    if matching
                    else ""
                ),
                "net_pnl_difference_inr": (
                    round(
                        float(row["net_pnl_inr"])
                        - float(matching["net_pnl_inr"]),
                        2,
                    )
                    if matching
                    else ""
                ),
                "phase1_comparison_status": (
                    (
                        "matched"
                        if matching
                        and math.isclose(
                            float(row["net_pnl_inr"]),
                            float(matching["net_pnl_inr"]),
                            abs_tol=0.01,
                            rel_tol=0,
                        )
                        and math.isclose(
                            float(row["maximum_drawdown_net_inr"]),
                            float(matching["maximum_drawdown_net_inr"]),
                            abs_tol=0.01,
                            rel_tol=0,
                        )
                        and math.isclose(
                            float(row["profit_factor"]),
                            float(matching["profit_factor"]),
                            abs_tol=1e-6,
                            rel_tol=0,
                        )
                        else "mismatch"
                        if matching
                        else "phase1_summary_missing"
                    )
                ),
            })
        return results


def _write_csv(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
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


def run_phase2(
        *,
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
        markets = {
            index: build_market_data(data, index)
            for index in ("NIFTY", "SENSEX")
        }
        sources = {
            session_date: (path.name, complete)
            for session_date, path, complete in data.sessions
        }
        all_trades: list[dict[str, object]] = []
        all_marks: list[dict[str, object]] = []
        all_coverage: list[dict[str, object]] = []

        for parent in PARENT_CONFIGS:
            for variant in VARIANTS:
                for scenario_id, slippage_rate in SLIPPAGE_SCENARIOS:
                    for index in ("NIFTY", "SENSEX"):
                        market = markets[index]
                        for session_date in sorted(sources):
                            source_file, complete = sources[session_date]
                            trades, marks, coverage = _run_session(
                                data=data,
                                market=market,
                                parent=parent,
                                variant=variant,
                                scenario_id=scenario_id,
                                slippage_rate=slippage_rate,
                                session_date=session_date,
                                source_file=source_file,
                                session_complete=complete,
                            )
                            for trade in trades:
                                trade["period"] = _period_for(
                                    str(trade["session_date"])
                                )
                                all_trades.append(trade)
                            for mark in marks:
                                mark["period"] = _period_for(
                                    str(mark["session_date"])
                                )
                                all_marks.append(mark)
                            all_coverage.append(coverage)

        summary, daily = _aggregate_reports(
            all_trades,
            all_marks,
            all_coverage,
        )
        rankings = _rank_025(summary)
        stress = [
            row for row in summary
            if row["slippage_scenario"] == "slip_0_50_pct"
        ]
        workspace = Path(__file__).resolve().parents[1]
        identity = [
            _identity_report(
                workspace
                / "data"
                / "nov_dec_strategy1kingmaker"
                / "trade_log.csv",
                strategy="strategy1kingmaker",
                first_config="rsi_55_45",
                second_config="rsi_60_40",
            ),
            _identity_report(
                workspace
                / "data"
                / "nov_dec_strategy2supertrend3bar"
                / "trade_log.csv",
                strategy="strategy2supertrend3bar",
                first_config="baseline_atr22_mult3_lb3_window0",
                second_config="atr22_mult3_lb3_window1",
            ),
            _phase2_identity_report(
                all_trades,
                strategy="strategy1kingmaker",
                first_config="rsi_55_45",
                second_config="rsi_60_40",
            ),
            _phase2_identity_report(
                all_trades,
                strategy="strategy2supertrend3bar",
                first_config="baseline_atr22_mult3_lb3_window0",
                second_config="atr22_mult3_lb3_window1",
            ),
        ]
        phase1_compare = _phase1_comparison(summary, workspace)
        assumptions = [
            {"assumption": "phase1_preservation", "value": "No Phase 1 scripts or result files are changed."},
            {"assumption": "development_data", "value": f"Existing archive: {candle_dir}; dates {start_date} through {end_date}."},
            {"assumption": "december_usage", "value": "December is comparative development data and is not a pristine holdout."},
            {"assumption": "fresh_validation", "value": "Pending a fresh, previously unseen dataset with actual index and option OHLCV."},
            {"assumption": "position_size", "value": "Two lots per position; Phase 1 strike and expiry selection retained."},
            {"assumption": "fees", "value": "Uses the unchanged Phase 1 modeled Zerodha charge schedule."},
            {"assumption": "slippage", "value": "Adverse slippage on entry buys and exit sells at 0%, 0.10%, 0.25%, and 0.50% of option premium per side."},
            {"assumption": "primary_ranking", "value": "November development results at 0.25% slippage; equal-weight average ranks for net P&L, maximum drawdown (lower is better), profit factor, and expectancy."},
            {"assumption": "stress_test", "value": "0.50% slippage scenario is reported separately for robustness."},
            {"assumption": "stop_basis", "value": "ATR, swing, R targets, breakeven, and trailing rules use underlying index 5-minute OHLC; stops are evaluated at completed bars."},
            {"assumption": "ambiguous_intrabar", "value": "If a 5-minute bar crosses both a custom stop and target, the stop is assumed first. An adverse baseline SuperTrend exit takes precedence over a target on the same bar."},
            {"assumption": "option_fills", "value": "Actual archived option premium; next available 1-minute option candle open at/after the completed signal/trigger time, then adverse slippage."},
            {"assumption": "R_definition", "value": "One R is the 5-minute underlying ATR(14) at entry; target/BE/partial triggers use that initial ATR distance."},
            {"assumption": "partial_booking", "value": "Sell one lot at 1.5R; trail the remaining lot by 1 ATR(14), updating after completed 5-minute bars."},
            {"assumption": "filters", "value": "ADX(14), EMA(9/21), completed 15-minute EMA(20/50), and 5-minute candle body ratio; no VWAP or futures-volume filters."},
            {"assumption": "mandatory_exit", "value": "15:20 IST square-off retained; positions with no available option candle are flagged and marked separately."},
            {"assumption": "drawdown", "value": "Peak-to-trough drawdown of chronological realized net trade P&L; open and partially realized positions are reported separately."},
        ]
        validation = [{
            "status": "PENDING_FRESH_DATA",
            "current_archive": str(candle_dir),
            "current_start_date": min(
                session[0] for session in data.sessions
            ).isoformat(),
            "current_end_date": max(
                session[0] for session in data.sessions
            ).isoformat(),
            "fresh_validation_results": "not run",
            "note": "The current Nov-Dec archive has already been inspected; do not treat it as untouched validation.",
        }]
        output_dir = output_dir or workspace / "data" / "phase2_strategy_optimization"
        output_dir.mkdir(parents=True, exist_ok=True)
        paths = {
            "summary": output_dir / "configuration_summary.csv",
            "ranking": output_dir / "selection_ranking_025.csv",
            "stress": output_dir / "stress_summary_050.csv",
            "trades": output_dir / "trade_log.csv",
            "open_marks": output_dir / "open_marks.csv",
            "daily": output_dir / "daily_pnl.csv",
            "coverage": output_dir / "coverage.csv",
            "trade_identity": output_dir / "tied_config_identity.csv",
            "phase1_comparison": output_dir / "phase1_comparison.csv",
            "assumptions": output_dir / "assumptions.csv",
            "validation_status": output_dir / "validation_status.csv",
        }
        _write_csv(paths["summary"], summary)
        _write_csv(paths["ranking"], rankings)
        _write_csv(paths["stress"], stress)
        _write_csv(paths["trades"], all_trades)
        _write_csv(paths["open_marks"], all_marks)
        _write_csv(paths["daily"], daily)
        _write_csv(paths["coverage"], all_coverage)
        _write_csv(paths["trade_identity"], identity)
        _write_csv(paths["phase1_comparison"], phase1_compare)
        _write_csv(paths["assumptions"], assumptions)
        _write_csv(paths["validation_status"], validation)
        return paths


def main() -> None:
        parser = argparse.ArgumentParser(
            description="Run Phase 2 controlled strategy optimization."
        )
        parser.add_argument("--candle-dir", type=Path, default=DEFAULT_CANDLE_DIR)
        parser.add_argument("--output-dir", type=Path)
        parser.add_argument(
            "--instrument-master",
            type=Path,
            default=DEFAULT_INSTRUMENT_MASTER,
        )
        parser.add_argument(
            "--start-date",
            type=date.fromisoformat,
            default=DEFAULT_START_DATE,
        )
        parser.add_argument(
            "--end-date",
            type=date.fromisoformat,
            default=DEFAULT_END_DATE,
        )
        args = parser.parse_args()
        paths = run_phase2(
            candle_dir=args.candle_dir,
            output_dir=args.output_dir,
            instrument_master=args.instrument_master,
            start_date=args.start_date,
            end_date=args.end_date,
        )
        for label, path in paths.items():
            print(f"{label}: {path}")


def _run_session(
    *,
    data: ReplayData,
    market: IndexMarket,
    parent: Mapping[str, object],
    variant: Variant,
    scenario_id: str,
    slippage_rate: float,
    session_date: date,
    source_file: str,
    session_complete: bool,
) -> tuple[list[dict[str, object]], list[dict[str, object]], dict[str, object]]:
    index = market.index
    trades: list[dict[str, object]] = []
    marks: list[dict[str, object]] = []
    coverage = _new_coverage(
        parent=parent,
        variant=variant,
        scenario_id=scenario_id,
        index=index,
        session_date=session_date,
        session_complete=session_complete,
        source_file=source_file,
    )
    coverage["slippage_rate_pct_per_side"] = round(slippage_rate * 100, 4)
    bars, indicators, directions = _session_rows(market, session_date)
    if not bars:
        coverage["status"] = "NO_COMPLETE_5M_BARS"
        return trades, marks, coverage

    active_setup: dict[str, object] = {"side": None, "flip_index": None}
    position: dict[str, object] | None = None
    skip_entry_at: datetime | None = None
    filter_id = variant.variant_id if variant.category == "filter" else "baseline"
    entry_mode = (
        "kingmaker"
        if parent["strategy"] == "strategy1kingmaker"
        else "supertrend"
    )
    for local_index, bar in enumerate(bars):
        timestamp = datetime.fromisoformat(str(bar["timestamp"]))
        absolute_index = market.offsets_by_date[session_date] + local_index
        feature = feature_for(market, absolute_index)
        indicator = indicators[local_index]
        direction = directions[local_index]
        did_exit = False

        if position is not None and position.get("pending_exit") is not None:
            pending = position["pending_exit"]
            fill_time = datetime.fromisoformat(str(pending["fill_timestamp"]))
            if fill_time <= timestamp:
                was_closed = _finish_exit(
                    position,
                    pending,
                    slippage_rate=slippage_rate,
                )
                did_exit = True
                position = _close_record_if_ready(
                    position,
                    closed=was_closed,
                    market=market,
                    data=data,
                    trades=trades,
                )
            else:
                continue

        if (
            position is not None
            and position.get("unfilled_exit_reason")
            and position.get("pending_exit") is None
        ):
            continue

        if position is not None and timestamp.time() >= EXIT_TIME:
            did_exit = True
            was_closed = _schedule_exit(
                position,
                data=data,
                trigger_time=datetime.combine(session_date, EXIT_TIME),
                reason="MANDATORY_15_20_SQUARE_OFF",
                lots_to_exit=int(position["remaining_lots"]),
                slippage_rate=slippage_rate,
                current_time=timestamp,
                coverage=coverage,
            )
            position = _close_record_if_ready(
                position,
                closed=was_closed,
                market=market,
                data=data,
                trades=trades,
            )
            if position is not None:
                continue

        if position is not None:
            entry_time = datetime.fromisoformat(str(position["entry_timestamp"]))
            if entry_time < timestamp:
                due_exit: tuple[datetime, str] | None = None
                if variant.variant_id.startswith("time_exit_"):
                    minutes = int(variant.value)
                    due = entry_time + timedelta(minutes=minutes)
                    if due <= timestamp and due.time() < EXIT_TIME:
                        due_exit = (due, f"TIME_EXIT_{minutes}M")
                if due_exit is not None:
                    did_exit = True
                    was_closed = _schedule_exit(
                        position,
                        data=data,
                        trigger_time=due_exit[0],
                        reason=due_exit[1],
                        lots_to_exit=int(position["remaining_lots"]),
                        slippage_rate=slippage_rate,
                        current_time=timestamp,
                        coverage=coverage,
                    )
                    position = _close_record_if_ready(
                        position,
                        closed=was_closed,
                        market=market,
                        data=data,
                        trades=trades,
                    )

        if position is not None and not did_exit:
            price_exit = _check_price_exit(position, variant, bar)
            baseline_reason = _underlying_exit_reason(
                parent,
                position,
                indicator,
                direction,
            )
            reason_to_exit: str | None = None
            lots_to_exit = int(position["remaining_lots"])
            if price_exit is not None and price_exit[0] == "CUSTOM_STOP":
                reason_to_exit, lots_to_exit = price_exit
            elif baseline_reason is not None:
                reason_to_exit = baseline_reason
            elif price_exit is not None:
                reason_to_exit, lots_to_exit = price_exit
            if reason_to_exit is not None:
                was_closed = _schedule_exit(
                    position,
                    data=data,
                    trigger_time=timestamp,
                    reason=reason_to_exit,
                    lots_to_exit=lots_to_exit,
                    slippage_rate=slippage_rate,
                    current_time=timestamp,
                    coverage=coverage,
                )
                if (
                    reason_to_exit == "PARTIAL_TARGET_1_5R"
                    and position is not None
                ):
                    _activate_partial_trail(position, feature)
                did_exit = True
                position = _close_record_if_ready(
                    position,
                    closed=was_closed,
                    market=market,
                    data=data,
                    trades=trades,
                )

        if position is None and not did_exit:
            if skip_entry_at == timestamp:
                continue
            side, active_setup = _generate_entry(
                data=data,
                market=market,
                parent=parent,
                variant=Variant(
                    variant_id=filter_id,
                    category="filter" if filter_id != "baseline" else "baseline",
                    parameter="",
                    value="",
                ),
                session_date=session_date,
                timestamp=timestamp,
                local_index=local_index,
                absolute_index=absolute_index,
                bars=bars,
                directions=market.directions_by_parent[
                    "baseline_atr22_mult3_lb3_window0"
                ],
                active_setup=active_setup,
            )
            if side is not None:
                selection = select_option_contract(
                    index=index,
                    side=side,
                    signal_time=timestamp,
                    spot_close=float(bar["close"]),
                    options_by_time=data.options_by_time,
                    selection_mode=entry_mode,
                )
                if selection is None:
                    coverage["missing_selection_quotes"] = (
                        int(coverage["missing_selection_quotes"]) + 1
                    )
                else:
                    selected, _ = selection
                    fill = _entry_fill(
                        data=data,
                        index=index,
                        symbol=selected["symbol"],
                        signal_time=timestamp,
                    )
                    if fill is None:
                        coverage["missing_entry_option_bars"] = (
                            int(coverage["missing_entry_option_bars"]) + 1
                        )
                    else:
                        previous_bars = bars[:local_index]
                        position = _new_position(
                            data=data,
                            parent=parent,
                            index=index,
                            session_date=session_date,
                            signal_time=timestamp,
                            side=side,
                            selected=selected,
                            fill=fill,
                            spot_signal_close=float(bar["close"]),
                            feature=feature,
                            previous_bars=previous_bars,
                            slippage_rate=slippage_rate,
                            scenario_id=scenario_id,
                            variant=variant,
                        )
                        if parent["strategy"] == "strategy2supertrend3bar":
                            flip_index = active_setup.get("entry_flip_index")
                            if flip_index is not None:
                                position["flip_timestamp"] = bars[
                                    int(flip_index)
                                ]["timestamp"]
                                position["entry_window_offset"] = (
                                    local_index - int(flip_index)
                                )
                            active_setup["side"] = None
                            active_setup["flip_index"] = None
                            active_setup.pop("entry_flip_index", None)
            if position is None and side is None:
                pass

        if position is not None and not did_exit:
            entry_time = datetime.fromisoformat(str(position["entry_timestamp"]))
            if entry_time < timestamp:
                _update_protective_state(
                    position,
                    variant,
                    bar,
                    feature,
                )
        if did_exit:
            skip_entry_at = timestamp

    if position is not None:
        pending = position.get("pending_exit")
        if pending is not None:
            fill = pending["fill"]
            was_closed = _finish_exit(
                position,
                pending,
                slippage_rate=slippage_rate,
            )
            position = _close_record_if_ready(
                position,
                closed=was_closed,
                market=market,
                data=data,
                trades=trades,
            )
        if position is not None:
            if session_complete and not position.get("unfilled_exit_reason"):
                forced = _exit_fill(
                    data=data,
                    index=index,
                    symbol=str(position["option_symbol"]),
                    signal_time=datetime.combine(session_date, EXIT_TIME),
                )
                if forced is not None:
                    was_closed = _record_exit(
                        position,
                        forced,
                        "MANDATORY_15_20_SQUARE_OFF",
                        slippage_rate=slippage_rate,
                        lots_to_exit=int(position["remaining_lots"]),
                    )
                    position = _close_record_if_ready(
                        position,
                        closed=was_closed,
                        market=market,
                        data=data,
                        trades=trades,
                    )
                else:
                    coverage["missing_exit_option_bars"] = (
                        int(coverage["missing_exit_option_bars"]) + 1
                    )
                    coverage["unfilled_exit_reasons"] = (
                        str(coverage["unfilled_exit_reasons"])
                        + "MANDATORY_15_20_SQUARE_OFF;"
                    )
            if position is not None:
                mark_bar = last_option_bar(
                    index=index,
                    symbol=str(position["option_symbol"]),
                    session_date=session_date,
                    rows_by_symbol=data.rows_by_symbol,
                )
                if mark_bar is None:
                    coverage["status"] = "OPEN_POSITION_MISSING_MARK"
                    marks.append({
                        "strategy": parent["strategy"],
                        "parent_config_id": parent["parent_config_id"],
                        "variant_id": variant.variant_id,
                        "slippage_scenario": scenario_id,
                        "index": index,
                        "session_date": session_date.isoformat(),
                        "status": "OPEN_POSITION_MISSING_MARK",
                        "option_symbol": position["option_symbol"],
                        "remaining_lots": position["remaining_lots"],
                    })
                else:
                    raw_mark = float(mark_bar["close"])
                    mark_price = _slippage_price(
                        raw_mark,
                        slippage_rate,
                        is_buy=False,
                    )
                    remaining_qty = (
                        int(position["lot_size"])
                        * int(position["remaining_lots"])
                    )
                    open_gross = (
                        mark_price - float(position["option_entry"])
                    ) * remaining_qty
                    entry_charge_share = (
                        float(position["entry_charges_inr"])
                        * int(position["remaining_lots"])
                        / LOTS
                    )
                    estimated_exit = _order_fee(
                        index=index,
                        price=mark_price,
                        quantity=remaining_qty,
                        is_buy=False,
                    )
                    partial_gross = float(position["gross_realized_pnl_inr"])
                    partial_net = (
                        partial_gross
                        - float(position["exit_charges_inr"])
                        - float(position["entry_charges_inr"])
                        * int(position["partial_lots_exited"])
                        / LOTS
                    )
                    mark_record = dict(position)
                    mark_record["exit_events_json"] = json.dumps(
                        position["exit_events"],
                        sort_keys=True,
                    )
                    mark_record.pop("exit_events", None)
                    mark_record.pop("pending_exit", None)
                    expiry_date = date.fromisoformat(
                        str(position["option_expiry"])[:10]
                    )
                    mark_record["is_expiry_day"] = (
                        "yes" if expiry_date == session_date else "no"
                    )
                    marks.append({
                        **mark_record,
                        "mark_timestamp": mark_bar["timestamp"],
                        "option_mark_raw": raw_mark,
                        "option_mark": mark_price,
                        "remaining_quantity": remaining_qty,
                        "realized_partial_gross_pnl_inr": round(partial_gross, 2),
                        "realized_partial_net_pnl_inr": round(partial_net, 2),
                        "open_mark_gross_unrealized_inr": round(open_gross, 2),
                        "estimated_exit_charges_inr": estimated_exit[
                            "total_charges_inr"
                        ],
                        "estimated_total_charges_inr": round(
                            entry_charge_share
                            + float(estimated_exit["total_charges_inr"]),
                            2,
                        ),
                        "open_mark_net_if_closed_inr": round(
                            open_gross
                            + partial_net
                            - entry_charge_share
                            - float(estimated_exit["total_charges_inr"]),
                            2,
                        ),
                        "status": (
                            "UNREALIZED_PARTIAL_SESSION"
                            if not session_complete
                            else "EXIT_SIGNAL_WITHOUT_OPTION_CANDLE"
                        ),
                        "unfilled_exit_reason": position.get(
                            "unfilled_exit_reason",
                            "",
                        ),
                    })

    return trades, marks, coverage


if __name__ == "__main__":
    main()
