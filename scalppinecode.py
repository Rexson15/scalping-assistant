"""Signal and risk logic for the Scalppinecode options replay."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from math import floor
from typing import Mapping, Sequence


SESSION_OPEN = time(9, 15)
SESSION_CLOSE = time(15, 30)
CAPITAL_INR = 25_000.0
RISK_FRACTION = 0.01
STOP_FRACTION = 0.01
TARGET_FRACTION = 0.02
LOT_SIZES = {"NIFTY": 65, "SENSEX": 20}
SLIPPAGE_POINTS_PER_FILL = 0.05
BROKERAGE_PER_ORDER_INR = 20.0
STT_SELL_RATE = 0.0015
EXCHANGE_RATE = {"NIFTY": 0.0003553, "SENSEX": 0.000325}
SEBI_RATE = 0.000001
STAMP_DUTY_BUY_RATE = 0.00003
GST_RATE = 0.18

Bar = Mapping[str, str]


@dataclass(frozen=True)
class Signal:
    timestamp: datetime
    direction: str
    spot_close: float


def resample_index_bars(
    bars: Sequence[Bar],
    interval_minutes: int,
) -> list[dict[str, object]]:
    if interval_minutes not in {5, 15, 60}:
        raise ValueError("interval_minutes must be 5, 15, or 60")

    by_day: dict[date, dict[datetime, Bar]] = {}
    for bar in bars:
        timestamp = datetime.fromisoformat(bar["timestamp"])
        if not SESSION_OPEN <= timestamp.time() < SESSION_CLOSE:
            continue
        by_day.setdefault(timestamp.date(), {})[timestamp] = bar

    result: list[dict[str, object]] = []
    for session_date, minute_bars in sorted(by_day.items()):
        session_start = datetime.combine(session_date, SESSION_OPEN)
        slots: dict[int, list[tuple[datetime, Bar]]] = {}
        for timestamp, bar in minute_bars.items():
            slot = int((timestamp - session_start).total_seconds() // 60)
            slots.setdefault(slot // interval_minutes, []).append((timestamp, bar))

        for slot, members in sorted(slots.items()):
            members.sort(key=lambda item: item[0])
            if len(members) != interval_minutes:
                continue
            expected_start = session_start + timedelta(
                minutes=slot * interval_minutes
            )
            expected_times = [
                expected_start + timedelta(minutes=offset)
                for offset in range(interval_minutes)
            ]
            if [timestamp for timestamp, _ in members] != expected_times:
                continue

            rows = [bar for _, bar in members]
            result.append({
                "timestamp": expected_start + timedelta(
                    minutes=interval_minutes
                ),
                "open": float(rows[0]["open"]),
                "high": max(float(row["high"]) for row in rows),
                "low": min(float(row["low"]) for row in rows),
                "close": float(rows[-1]["close"]),
            })
    return result


def _ema(values: Sequence[float | None], period: int) -> list[float | None]:
    alpha = 2.0 / (period + 1)
    result: list[float | None] = []
    current: float | None = None
    for value in values:
        if value is None:
            result.append(None)
        else:
            current = (
                value
                if current is None
                else alpha * value + (1 - alpha) * current
            )
            result.append(current)
    return result


def _rsi(values: Sequence[float], period: int = 14) -> list[float | None]:
    result: list[float | None] = [None] * len(values)
    if len(values) <= period:
        return result

    changes = [values[index] - values[index - 1] for index in range(1, len(values))]
    average_gain = sum(max(change, 0.0) for change in changes[:period]) / period
    average_loss = sum(max(-change, 0.0) for change in changes[:period]) / period

    def rsi_value(gain: float, loss: float) -> float:
        if gain == 0 and loss == 0:
            return 50.0
        if loss == 0:
            return 100.0
        return 100.0 - 100.0 / (1.0 + gain / loss)

    result[period] = rsi_value(average_gain, average_loss)
    for index in range(period + 1, len(values)):
        change = changes[index - 1]
        average_gain = (average_gain * (period - 1) + max(change, 0.0)) / period
        average_loss = (average_loss * (period - 1) + max(-change, 0.0)) / period
        result[index] = rsi_value(average_gain, average_loss)
    return result


def signals_from_timeframe_bars(
    bars: Sequence[Mapping[str, object]],
) -> list[Signal]:
    closes = [float(bar["close"]) for bar in bars]
    fast = _ema(closes, 9)
    slow = _ema(closes, 21)
    macd_fast = _ema(closes, 12)
    macd_slow = _ema(closes, 26)
    macd_line = [
        left - right if left is not None and right is not None else None
        for left, right in zip(macd_fast, macd_slow)
    ]
    macd_signal = _ema(macd_line, 9)
    rsi = _rsi(closes, 14)

    signals: list[Signal] = []
    for index in range(1, len(bars)):
        if (
            fast[index - 1] is None
            or slow[index - 1] is None
            or fast[index] is None
            or slow[index] is None
            or rsi[index] is None
            or macd_line[index] is None
            or macd_signal[index] is None
        ):
            continue

        bullish = (
            fast[index - 1] <= slow[index - 1]
            and fast[index] > slow[index]
            and rsi[index] > 50
            and macd_line[index] > macd_signal[index]
        )
        bearish = (
            fast[index - 1] >= slow[index - 1]
            and fast[index] < slow[index]
            and rsi[index] < 50
            and macd_line[index] < macd_signal[index]
        )
        if bullish or bearish:
            timestamp = bars[index]["timestamp"]
            if not isinstance(timestamp, datetime):
                raise TypeError("timeframe bar timestamps must be datetime values")
            signals.append(Signal(
                timestamp=timestamp,
                direction="bullish" if bullish else "bearish",
                spot_close=closes[index],
            ))
    return signals


def estimate_round_trip_costs(
    index_name: str,
    entry: float,
    exit_price: float,
    quantity: int,
) -> float:
    entry_fill = entry + SLIPPAGE_POINTS_PER_FILL
    exit_fill = max(0.0, exit_price - SLIPPAGE_POINTS_PER_FILL)
    slippage = 2 * SLIPPAGE_POINTS_PER_FILL * quantity
    turnover = (entry_fill + exit_fill) * quantity
    brokerage = 2 * BROKERAGE_PER_ORDER_INR
    stt = exit_fill * quantity * STT_SELL_RATE
    exchange = turnover * EXCHANGE_RATE[index_name]
    sebi = turnover * SEBI_RATE
    stamp_duty = entry_fill * quantity * STAMP_DUTY_BUY_RATE
    gst = GST_RATE * (brokerage + exchange + sebi)
    return round(
        slippage + brokerage + stt + exchange + sebi + stamp_duty + gst,
        2,
    )


def size_position(
    index_name: str,
    entry_price: float,
    capital_inr: float = CAPITAL_INR,
) -> tuple[int, float]:
    if entry_price <= 0 or capital_inr <= 0:
        return 0, 0.0
    lot_size = LOT_SIZES[index_name]
    per_lot_stop_risk = entry_price * STOP_FRACTION * lot_size
    expected_costs = estimate_round_trip_costs(
        index_name,
        entry_price,
        entry_price * (1 - STOP_FRACTION),
        lot_size,
    )
    risk_per_lot = per_lot_stop_risk + expected_costs
    risk_limit = capital_inr * RISK_FRACTION
    risk_lots = floor(risk_limit / risk_per_lot)
    capital_lots = floor(capital_inr / (entry_price * lot_size))
    lots = max(0, min(risk_lots, capital_lots))
    return lots, lots * lot_size


def resolve_exit(
    entry_price: float,
    bar: Bar,
) -> tuple[str, float] | None:
    stop = entry_price * (1 - STOP_FRACTION)
    target = entry_price * (1 + TARGET_FRACTION)
    bar_open = float(bar["open"])
    bar_low = float(bar["low"])
    bar_high = float(bar["high"])

    if bar_open <= stop:
        return "STOP", bar_open
    if bar_open >= target:
        return "TARGET", target
    hit_stop = bar_low <= stop
    hit_target = bar_high >= target
    if hit_stop:
        return "STOP", stop
    if hit_target:
        return "TARGET", target
    return None
