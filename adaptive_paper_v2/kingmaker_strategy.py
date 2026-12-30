"""Paper-only Kingmaker indicator calculations and entry rules."""

from collections import defaultdict
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from math import sqrt
from statistics import mean
from typing import Mapping, Sequence


STRATEGY_NAME = "Kingmaker"
SUPERTREND_LENGTH = 10
SUPERTREND_MULTIPLIER = 3.0
RSI_LENGTH = 14
RSI_BULLISH_THRESHOLD = 70.0
RSI_BEARISH_THRESHOLD = 30.0
BOLLINGER_LENGTH = 20
BOLLINGER_DEVIATIONS = 2.0
SESSION_OPEN = time(9, 15)
ENTRY_START = time(9, 20)
ENTRY_CUTOFF = time(14, 45)
FORCE_EXIT_TIME = time(15, 20)
SUPPORTED_TIMEFRAMES = (5,)

Bar = Mapping[str, object]


@dataclass(frozen=True)
class IndicatorBar:
    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    supertrend: float | None
    supertrend_direction: int | None
    rsi: float | None
    bollinger_upper: float | None
    bollinger_lower: float | None


def _wilder_atr(
    bars: Sequence[Bar],
    length: int,
) -> list[float | None]:
    result: list[float | None] = [None] * len(bars)
    if len(bars) < length:
        return result

    true_ranges: list[float] = []
    previous_close: float | None = None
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

    current = mean(true_ranges[:length])
    result[length - 1] = current
    for index in range(length, len(bars)):
        current = (
            current * (length - 1) + true_ranges[index]
        ) / length
        result[index] = current
    return result


def _wilder_rsi(
    closes: Sequence[float],
    length: int,
) -> list[float | None]:
    result: list[float | None] = [None] * len(closes)
    if len(closes) <= length:
        return result

    changes = [
        closes[index] - closes[index - 1]
        for index in range(1, len(closes))
    ]
    average_gain = mean(max(change, 0.0) for change in changes[:length])
    average_loss = mean(max(-change, 0.0) for change in changes[:length])

    def rsi_value(gain: float, loss: float) -> float:
        if loss == 0:
            return 100.0 if gain > 0 else 50.0
        return 100.0 - 100.0 / (1.0 + gain / loss)

    result[length] = rsi_value(average_gain, average_loss)
    for index in range(length + 1, len(closes)):
        change = changes[index - 1]
        average_gain = (
            average_gain * (length - 1) + max(change, 0.0)
        ) / length
        average_loss = (
            average_loss * (length - 1) + max(-change, 0.0)
        ) / length
        result[index] = rsi_value(average_gain, average_loss)
    return result


def _supertrend(
    bars: Sequence[Bar],
    atr_values: Sequence[float | None],
    length: int,
    multiplier: float,
) -> tuple[list[float | None], list[int | None]]:
    lines: list[float | None] = [None] * len(bars)
    directions: list[int | None] = [None] * len(bars)
    final_upper: list[float | None] = [None] * len(bars)
    final_lower: list[float | None] = [None] * len(bars)
    first_valid = next(
        (index for index, value in enumerate(atr_values) if value is not None),
        None,
    )
    if first_valid is None:
        return lines, directions

    for index in range(first_valid, len(bars)):
        atr = atr_values[index]
        if atr is None:
            continue

        high = float(bars[index]["high"])
        low = float(bars[index]["low"])
        close = float(bars[index]["close"])
        midpoint = (high + low) / 2
        basic_upper = midpoint + multiplier * atr
        basic_lower = midpoint - multiplier * atr

        if index == first_valid:
            final_upper[index] = basic_upper
            final_lower[index] = basic_lower
            directions[index] = 1
            lines[index] = basic_lower
            continue

        previous_close = float(bars[index - 1]["close"])
        previous_upper = final_upper[index - 1]
        previous_lower = final_lower[index - 1]
        previous_direction = directions[index - 1]
        if (
            previous_upper is None
            or previous_lower is None
            or previous_direction is None
        ):
            final_upper[index] = basic_upper
            final_lower[index] = basic_lower
            directions[index] = 1
            lines[index] = basic_lower
            continue

        upper = (
            basic_upper
            if basic_upper < previous_upper or previous_close > previous_upper
            else previous_upper
        )
        lower = (
            basic_lower
            if basic_lower > previous_lower or previous_close < previous_lower
            else previous_lower
        )
        final_upper[index] = upper
        final_lower[index] = lower

        if previous_direction == -1 and close > previous_upper:
            direction = 1
        elif previous_direction == 1 and close < previous_lower:
            direction = -1
        else:
            direction = previous_direction
        directions[index] = direction
        lines[index] = lower if direction == 1 else upper

    return lines, directions


def calculate_indicators(bars: Sequence[Bar]) -> list[IndicatorBar]:
    ordered = sorted(bars, key=lambda bar: str(bar["timestamp"]))
    if not ordered:
        return []

    closes = [float(bar["close"]) for bar in ordered]
    atr_values = _wilder_atr(ordered, SUPERTREND_LENGTH)
    rsi_values = _wilder_rsi(closes, RSI_LENGTH)
    supertrend_lines, directions = _supertrend(
        ordered,
        atr_values,
        SUPERTREND_LENGTH,
        SUPERTREND_MULTIPLIER,
    )

    upper_values: list[float | None] = [None] * len(ordered)
    lower_values: list[float | None] = [None] * len(ordered)
    for index in range(BOLLINGER_LENGTH - 1, len(ordered)):
        window = closes[index - BOLLINGER_LENGTH + 1:index + 1]
        average = mean(window)
        deviation = sqrt(
            sum((value - average) ** 2 for value in window)
            / BOLLINGER_LENGTH
        )
        upper_values[index] = average + BOLLINGER_DEVIATIONS * deviation
        lower_values[index] = average - BOLLINGER_DEVIATIONS * deviation

    return [
        IndicatorBar(
            timestamp=datetime.fromisoformat(str(bar["timestamp"])),
            open=float(bar["open"]),
            high=float(bar["high"]),
            low=float(bar["low"]),
            close=closes[index],
            supertrend=supertrend_lines[index],
            supertrend_direction=directions[index],
            rsi=rsi_values[index],
            bollinger_upper=upper_values[index],
            bollinger_lower=lower_values[index],
        )
        for index, bar in enumerate(ordered)
    ]


def traditional_pivots(
    previous_session_bars: Sequence[Bar],
) -> tuple[float, float, float]:
    if not previous_session_bars:
        raise ValueError("previous_session_bars must not be empty")
    high = max(float(bar["high"]) for bar in previous_session_bars)
    low = min(float(bar["low"]) for bar in previous_session_bars)
    final_bar = max(
        previous_session_bars,
        key=lambda bar: str(bar["timestamp"]),
    )
    close = float(final_bar["close"])
    pivot = (high + low + close) / 3
    return pivot, 2 * pivot - low, 2 * pivot - high


def entry_side(
    bar: IndicatorBar,
    *,
    resistance_1: float,
    support_1: float,
) -> str | None:
    if (
        bar.supertrend is None
        or bar.supertrend_direction is None
        or bar.rsi is None
        or bar.bollinger_upper is None
        or bar.bollinger_lower is None
    ):
        return None

    bullish = (
        bar.supertrend_direction == 1
        and bar.close > bar.supertrend
        and bar.rsi > RSI_BULLISH_THRESHOLD
        and bar.close > resistance_1
        and bar.close > bar.bollinger_upper
    )
    if bullish:
        return "CE"

    bearish = (
        bar.supertrend_direction == -1
        and bar.close < bar.supertrend
        and bar.rsi < RSI_BEARISH_THRESHOLD
        and bar.close < support_1
        and bar.close < bar.bollinger_lower
    )
    if bearish:
        return "PE"
    return None


def exit_reason(side: str, bar: IndicatorBar) -> str | None:
    if side not in ("CE", "PE"):
        raise ValueError("side must be CE or PE")
    if side == "CE" and bar.supertrend_direction == -1:
        return "SUPERTREND_FLIP"
    if side == "PE" and bar.supertrend_direction == 1:
        return "SUPERTREND_FLIP"
    return None


def aggregate_bars(
    rows: Sequence[Bar],
    timeframe_minutes: int,
) -> list[dict[str, object]]:
    if timeframe_minutes not in SUPPORTED_TIMEFRAMES:
        raise ValueError(
            f"timeframe_minutes must be one of {SUPPORTED_TIMEFRAMES}"
        )

    grouped: dict[tuple[date, int], dict[int, Bar]] = defaultdict(dict)
    for row in rows:
        if int(row.get("partial") or 0):
            continue
        timestamp = datetime.fromisoformat(str(row["timestamp"]))
        session_start = datetime.combine(timestamp.date(), SESSION_OPEN)
        minute_offset = int(
            (timestamp - session_start).total_seconds() // 60
        )
        if minute_offset < 0:
            continue
        bucket = minute_offset // timeframe_minutes
        grouped[(timestamp.date(), bucket)][minute_offset % timeframe_minutes] = row

    result: list[dict[str, object]] = []
    for (session_date, _), minutes in grouped.items():
        if set(minutes) != set(range(timeframe_minutes)):
            continue
        ordered = [minutes[index] for index in range(timeframe_minutes)]
        timestamps = [
            datetime.fromisoformat(str(row["timestamp"]))
            for row in ordered
        ]
        if any(
            current - previous != timedelta(minutes=1)
            for previous, current in zip(timestamps, timestamps[1:])
        ):
            continue
        result.append({
            "timestamp": (
                timestamps[0] + timedelta(minutes=timeframe_minutes)
            ).strftime("%Y-%m-%d %H:%M:%S"),
            "open": float(ordered[0]["open"]),
            "high": max(float(row["high"]) for row in ordered),
            "low": min(float(row["low"]) for row in ordered),
            "close": float(ordered[-1]["close"]),
            "volume": sum(float(row.get("volume") or 0) for row in ordered),
        })

    return sorted(result, key=lambda bar: str(bar["timestamp"]))
