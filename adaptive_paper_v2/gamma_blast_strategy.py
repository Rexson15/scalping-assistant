"""Paper-only replay mechanics for the Gamma Blast option-chart strategy."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from math import floor
from statistics import mean
from typing import Mapping, Sequence


ATR_LENGTH = 10
ATR_MULTIPLIER = 1.5
EMA_FAST_LENGTH = 3
EMA_SLOW_LENGTH = 8
DEFAULT_CASH_BUDGET_INR = 10_000.0
EXPIRY_DAYS = 3


@dataclass(frozen=True)
class SignalBar:
    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float
    atr: float | None
    price_momentum: float
    vwap: float | None
    long_condition: bool


@dataclass(frozen=True)
class GammaTrade:
    signal_timestamp: datetime
    entry_timestamp: datetime
    exit_timestamp: datetime
    option_entry: float
    option_exit: float
    stop: float
    target: float
    lot_size: int
    lots: int
    pnl_inr: float
    exit_reason: str


@dataclass
class _Position:
    signal_timestamp: datetime
    entry_timestamp: datetime
    entry_price: float
    stop: float
    target: float
    lot_size: int
    lots: int


def _ema(values: Sequence[float], length: int) -> list[float]:
    alpha = 2.0 / (length + 1)
    result = [values[0]]
    for value in values[1:]:
        result.append(alpha * value + (1 - alpha) * result[-1])
    return result


def _atr(
    bars: Sequence[Mapping[str, object]],
) -> list[float | None]:
    true_ranges = []
    previous_close = None
    for bar in bars:
        high = float(bar["high"])
        low = float(bar["low"])
        close = float(bar["close"])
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

    result: list[float | None] = [None] * len(bars)
    if len(bars) < ATR_LENGTH:
        return result
    current = mean(true_ranges[:ATR_LENGTH])
    result[ATR_LENGTH - 1] = current
    for index in range(ATR_LENGTH, len(bars)):
        current = (
            current * (ATR_LENGTH - 1) + true_ranges[index]
        ) / ATR_LENGTH
        result[index] = current
    return result


def _roc(values: Sequence[float], index: int, length: int) -> float | None:
    previous = values[index - length]
    if previous == 0:
        return None
    return (values[index] - previous) / previous * 100


def literal_expiry_window(timestamp: datetime) -> bool:
    """Replicate Pine's `5 - dayofweek(time)` with Pine weekday values."""
    days_to_friday = 3 - timestamp.weekday()
    return 0 <= days_to_friday <= EXPIRY_DAYS


def calculate_signal_bars(
    bars: Sequence[Mapping[str, object]],
) -> list[SignalBar]:
    ordered = sorted(bars, key=lambda bar: str(bar["timestamp"]))
    if not ordered:
        return []

    closes = [float(bar["close"]) for bar in ordered]
    fast = _ema(closes, EMA_FAST_LENGTH)
    slow = _ema(closes, EMA_SLOW_LENGTH)
    momentum = [fast_value - slow_value for fast_value, slow_value in zip(fast, slow)]
    atr_values = _atr(ordered)

    result = []
    cumulative_pv = 0.0
    cumulative_volume = 0.0
    for index, bar in enumerate(ordered):
        volume = float(bar.get("volume") or 0)
        cumulative_pv += closes[index] * volume
        cumulative_volume += volume
        vwap = (
            cumulative_pv / cumulative_volume
            if cumulative_volume > 0
            else None
        )
        roc_one = _roc(momentum, index, 1) if index >= 1 else None
        roc_three = _roc(momentum, index, 3) if index >= 3 else None
        atr = atr_values[index]
        momentum_positive = momentum[index] > 0
        gamma_squeeze = (
            roc_one is not None
            and roc_three is not None
            and roc_one > roc_three
        )
        timestamp = datetime.fromisoformat(str(bar["timestamp"]))
        long_condition = (
            momentum_positive
            and gamma_squeeze
            and literal_expiry_window(timestamp)
            and vwap is not None
            and closes[index] > vwap
        )
        result.append(SignalBar(
            timestamp=timestamp,
            open=float(bar["open"]),
            high=float(bar["high"]),
            low=float(bar["low"]),
            close=closes[index],
            volume=volume,
            atr=atr,
            price_momentum=momentum[index],
            vwap=vwap,
            long_condition=long_condition,
        ))
    return result


def _exit_fill(bar: SignalBar, stop: float, target: float) -> tuple[float, str] | None:
    if bar.open <= stop:
        return bar.open, "STOP_GAP"
    if bar.open >= target:
        return bar.open, "TARGET_GAP"
    stop_hit = bar.low <= stop
    target_hit = bar.high >= target
    if stop_hit:
        return stop, "STOP"
    if target_hit:
        return target, "TARGET"
    return None


def simulate_option_day(
    bars: Sequence[SignalBar],
    *,
    lot_size: int,
    cash_budget_inr: float = DEFAULT_CASH_BUDGET_INR,
    complete_session: bool = True,
) -> list[GammaTrade]:
    if lot_size <= 0:
        raise ValueError("lot_size must be positive")
    if cash_budget_inr <= 0:
        raise ValueError("cash_budget_inr must be positive")

    ordered = sorted(bars, key=lambda bar: bar.timestamp)
    trades: list[GammaTrade] = []
    position: _Position | None = None
    pending: tuple[datetime, float, float] | None = None

    for index, bar in enumerate(ordered):
        if pending is not None:
            signal_timestamp, signal_close, signal_atr = pending
            pending = None
            if bar.open > 0:
                lots = floor(cash_budget_inr / (bar.open * lot_size))
                if lots > 0:
                    position = _Position(
                        signal_timestamp=signal_timestamp,
                        entry_timestamp=bar.timestamp,
                        entry_price=bar.open,
                        stop=signal_close - ATR_MULTIPLIER * signal_atr,
                        target=signal_close + 2 * ATR_MULTIPLIER * signal_atr,
                        lot_size=lot_size,
                        lots=lots,
                    )

        if position is not None:
            exit_fill = _exit_fill(bar, position.stop, position.target)
            if exit_fill is not None:
                option_exit, reason = exit_fill
                trades.append(GammaTrade(
                    signal_timestamp=position.signal_timestamp,
                    entry_timestamp=position.entry_timestamp,
                    exit_timestamp=bar.timestamp,
                    option_entry=position.entry_price,
                    option_exit=option_exit,
                    stop=position.stop,
                    target=position.target,
                    lot_size=position.lot_size,
                    lots=position.lots,
                    pnl_inr=(
                        (option_exit - position.entry_price)
                        * position.lot_size
                        * position.lots
                    ),
                    exit_reason=reason,
                ))
                position = None

        if bar.long_condition and bar.atr is not None and bar.atr > 0:
            if position is None:
                if index + 1 < len(ordered):
                    pending = (bar.timestamp, bar.close, bar.atr)
            else:
                position.stop = bar.close - ATR_MULTIPLIER * bar.atr
                position.target = (
                    bar.close + 2 * ATR_MULTIPLIER * bar.atr
                )

    if position is not None and ordered:
        last_bar = ordered[-1]
        reason = (
            "SESSION_END_CLOSE"
            if complete_session
            else "DATA_END_LAST_MARK"
        )
        trades.append(GammaTrade(
            signal_timestamp=position.signal_timestamp,
            entry_timestamp=position.entry_timestamp,
            exit_timestamp=last_bar.timestamp,
            option_entry=position.entry_price,
            option_exit=last_bar.close,
            stop=position.stop,
            target=position.target,
            lot_size=position.lot_size,
            lots=position.lots,
            pnl_inr=(
                (last_bar.close - position.entry_price)
                * position.lot_size
                * position.lots
            ),
            exit_reason=reason,
        ))
    return trades
