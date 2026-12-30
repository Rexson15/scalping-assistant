"""Pure, testable market analysis primitives for the scalping assistant.

The price-action labels are rule-based approximations, not a substitute for
discretionary Al Brooks analysis. This module never places orders or sends alerts.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from math import sqrt
from statistics import mean
from typing import Mapping, Sequence


Bar = Mapping[str, object]


@dataclass(frozen=True)
class FrameAnalysis:
    timeframe: str
    bias: str
    close: float | None
    rsi: float | None
    macd_histogram: float | None
    bollinger_middle: float | None
    bollinger_upper: float | None
    bollinger_lower: float | None
    bollinger_expanding: bool
    volume_ratio: float | None
    setup: str | None
    setup_direction: str | None
    entry_trigger: float | None
    stop_loss: float | None
    setup_triggered: bool
    swing_structure: str = "unclear"
    market_state: str = "trading_range"
    always_in_direction: str = "neutral"
    setup_grade: int = 0
    context: str = "No usable swing context"


@dataclass(frozen=True)
class Opportunity:
    option_type: str
    score: int
    maximum_score: int
    qualifies: bool
    status: str | None
    setup: str | None
    entry_trigger: float | None
    stop_loss: float | None
    target_1: float | None
    target_2: float | None
    confirmations: tuple[str, ...]
    missing_confirmations: tuple[str, ...]


def _as_float(value: object) -> float | None:
    try:
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _normalize_bars(bars: Sequence[Bar]) -> list[dict[str, float | datetime]]:
    normalized = []
    for bar in bars:
        timestamp = bar.get("timestamp")
        if isinstance(timestamp, str):
            try:
                timestamp = datetime.fromisoformat(timestamp)
            except ValueError:
                continue
        if not isinstance(timestamp, datetime):
            continue

        values = {
            key: _as_float(bar.get(key))
            for key in ("open", "high", "low", "close", "volume")
        }
        if any(value is None for value in values.values()):
            continue

        row: dict[str, float | datetime] = {"timestamp": timestamp}
        row.update({key: value for key, value in values.items() if value is not None})
        if row["high"] < row["low"]:
            continue
        normalized.append(row)

    return sorted(normalized, key=lambda row: row["timestamp"])


def resample_bars(bars: Sequence[Bar], interval_minutes: int) -> list[dict[str, object]]:
    """Aggregate chronological minute bars into clock-aligned OHLCV bars."""
    if interval_minutes < 1:
        raise ValueError("interval_minutes must be at least 1")

    groups: dict[datetime, list[dict[str, float | datetime]]] = {}
    for bar in _normalize_bars(bars):
        timestamp = bar["timestamp"]
        if not isinstance(timestamp, datetime):
            continue
        minute = timestamp.minute - timestamp.minute % interval_minutes
        bucket = timestamp.replace(minute=minute, second=0, microsecond=0)
        groups.setdefault(bucket, []).append(bar)

    aggregated = []
    for bucket, group in sorted(groups.items()):
        aggregated.append({
            "timestamp": bucket,
            "open": group[0]["open"],
            "high": max(row["high"] for row in group),
            "low": min(row["low"] for row in group),
            "close": group[-1]["close"],
            "volume": sum(row["volume"] for row in group),
        })
    return aggregated


def _ema(values: Sequence[float], period: int) -> list[float | None]:
    result: list[float | None] = [None] * len(values)
    if period < 1 or len(values) < period:
        return result

    current = mean(values[:period])
    result[period - 1] = current
    multiplier = 2 / (period + 1)
    for index in range(period, len(values)):
        current = values[index] * multiplier + current * (1 - multiplier)
        result[index] = current
    return result


def _rsi(values: Sequence[float], period: int = 14) -> list[float | None]:
    result: list[float | None] = [None] * len(values)
    if period < 1 or len(values) <= period:
        return result

    changes = [values[index] - values[index - 1] for index in range(1, len(values))]
    average_gain = mean(max(change, 0) for change in changes[:period])
    average_loss = mean(max(-change, 0) for change in changes[:period])

    def rsi_value(gain: float, loss: float) -> float:
        if loss == 0:
            return 100.0 if gain > 0 else 50.0
        return 100 - 100 / (1 + gain / loss)

    result[period] = rsi_value(average_gain, average_loss)
    for index in range(period + 1, len(values)):
        change = changes[index - 1]
        average_gain = (average_gain * (period - 1) + max(change, 0)) / period
        average_loss = (average_loss * (period - 1) + max(-change, 0)) / period
        result[index] = rsi_value(average_gain, average_loss)
    return result


def _macd_histogram(values: Sequence[float]) -> list[float | None]:
    fast = _ema(values, 12)
    slow = _ema(values, 26)
    macd = [
        fast_value - slow_value
        if fast_value is not None and slow_value is not None
        else None
        for fast_value, slow_value in zip(fast, slow)
    ]

    available = [value for value in macd if value is not None]
    signal_values = _ema(available, 9)
    signal_iter = iter(signal_values)
    histogram: list[float | None] = []
    for value in macd:
        if value is None:
            histogram.append(None)
            continue
        signal = next(signal_iter)
        histogram.append(value - signal if signal is not None else None)
    return histogram


def _bollinger(
    values: Sequence[float], period: int = 20
) -> list[tuple[float, float, float] | None]:
    result: list[tuple[float, float, float] | None] = [None] * len(values)
    for index in range(period - 1, len(values)):
        window = values[index - period + 1:index + 1]
        middle = mean(window)
        deviation = sqrt(mean((value - middle) ** 2 for value in window))
        result[index] = (middle, middle + 2 * deviation, middle - 2 * deviation)
    return result


def _brooks_context(
    bars: Sequence[Bar],
    bias: str,
    setup: str | None,
    setup_direction: str | None,
) -> tuple[str, str, str, int, str]:
    """Return objective Al Brooks-style market-context labels."""
    if len(bars) < 6:
        return "unclear", "trading_range", "neutral", 0, "No usable swing context"

    normalized = bars
    closes = [float(bar["close"]) for bar in normalized]
    highs = [float(bar["high"]) for bar in normalized]
    lows = [float(bar["low"]) for bar in normalized]

    swing_window = normalized[-20:]
    recent_high = max(float(bar["high"]) for bar in swing_window)
    recent_low = min(float(bar["low"]) for bar in swing_window)
    middle = (recent_high + recent_low) / 2
    latest_close = closes[-1]

    rising_swings = sum(
        swing_window[index]["close"] > swing_window[index - 1]["close"]
        for index in range(1, len(swing_window))
    )
    falling_swings = len(swing_window) - 1 - rising_swings

    if rising_swings >= 12:
        swing_structure = "higher highs / higher lows"
    elif falling_swings >= 12:
        swing_structure = "lower highs / lower lows"
    else:
        swing_structure = "overlapping swing structure"

    if bias != "neutral" and swing_structure != "overlapping swing structure":
        ema20 = _ema(closes, 20)
        ema50 = _ema(closes, 50)
        ema20_value = ema20[-1] if ema20 else None
        ema50_value = ema50[-1] if ema50 else None
        if ema20_value is not None and ema50_value is not None:
            aligned = (
                bias == "bullish"
                and ema20_value > ema50_value
                and latest_close > middle
            ) or (
                bias == "bearish"
                and ema20_value < ema50_value
                and latest_close < middle
            )
            market_state = "trend" if aligned else "unclear_trend"
        else:
            market_state = "unclear_trend"
    else:
        market_state = "trading_range"

    if bias == "bullish" or (latest_close > middle and rising_swings > falling_swings):
        always_in = "bullish"
    elif bias == "bearish" or (latest_close < middle and falling_swings > rising_swings):
        always_in = "bearish"
    else:
        always_in = "neutral"

    grade = 0
    if market_state == "trend":
        grade += 1
    if setup_direction is not None and setup_direction == always_in:
        grade += 1
    if setup in ("H1", "H2", "L1", "L2"):
        grade += 1
    if setup in ("Bullish breakout", "Bearish breakout"):
        grade += 1
    if setup in ("Failed upside breakout", "Failed downside breakout"):
        grade += 1
    if len(normalized) >= 50:
        grade += 1

    grade = min(6, grade)
    context_parts = [
        f"{market_state}",
        f"Always-In {always_in}",
        swing_structure,
    ]
    if setup:
        context_parts.append(f"setup {setup}")
    context = " | ".join(context_parts)
    return swing_structure, market_state, always_in, grade, context


def _signal_bar(bar: Bar, direction: str) -> bool:
    open_price = _as_float(bar.get("open"))
    high = _as_float(bar.get("high"))
    low = _as_float(bar.get("low"))
    close = _as_float(bar.get("close"))
    if None in (open_price, high, low, close) or high == low:
        return False

    close_position = (close - low) / (high - low)
    body_ratio = abs(close - open_price) / (high - low)
    if direction == "bullish":
        return close > open_price and close_position >= 0.65 and body_ratio >= 0.35
    return close < open_price and close_position <= 0.35 and body_ratio >= 0.35


def _pullback_count(bars: Sequence[Bar], signal_index: int, direction: str) -> int:
    count = 0
    for index in range(signal_index - 1, 0, -1):
        previous = _as_float(bars[index - 1].get("close"))
        current = _as_float(bars[index].get("close"))
        if previous is None or current is None:
            break
        is_pullback = current < previous if direction == "bullish" else current > previous
        if not is_pullback:
            break
        count += 1
        if count == 3:
            return count
    return count


def _find_setup(bars: Sequence[Bar], bias: str) -> tuple[
    str | None, str | None, float | None, float | None, bool
]:
    return _find_setup_at(bars, bias, len(bars) - 1)


def _find_setup_at(
    bars: Sequence[Bar],
    bias: str,
    end_index: int,
) -> tuple[str | None, str | None, float | None, float | None, bool]:
    end = end_index + 1
    if end < 3:
        return None, None, None, None, False

    latest = bars[end - 1]
    latest_high = _as_float(latest.get("high"))
    latest_low = _as_float(latest.get("low"))
    latest_close = _as_float(latest.get("close"))
    if None in (latest_high, latest_low, latest_close):
        return None, None, None, None, False

    prior = bars[max(0, end - 11):end - 1]
    if prior:
        prior_high = max(_as_float(bar.get("high")) or 0 for bar in prior)
        prior_low = min(_as_float(bar.get("low")) or 0 for bar in prior)
        if latest_close > prior_high:
            return "Bullish breakout", "bullish", prior_high, latest_low, True
        if latest_close < prior_low:
            return "Bearish breakout", "bearish", prior_low, latest_high, True
        if latest_high > prior_high:
            return "Failed upside breakout", "bearish", latest_low, latest_high, True
        if latest_low < prior_low:
            return "Failed downside breakout", "bullish", latest_high, latest_low, True

    for signal_index in (end - 1, end - 2):
        signal = bars[signal_index]
        for direction in ("bullish", "bearish"):
            if bias not in (direction, "neutral") or not _signal_bar(signal, direction):
                continue
            pullback_count = _pullback_count(bars, signal_index, direction)
            if pullback_count not in (1, 2):
                continue

            signal_high = _as_float(signal.get("high"))
            signal_low = _as_float(signal.get("low"))
            if signal_high is None or signal_low is None:
                continue
            if direction == "bullish":
                setup = "H1" if pullback_count == 1 else "H2"
                triggered = (
                    signal_index == end - 2
                    and latest_close > signal_high
                )
                return setup, direction, signal_high, signal_low, triggered

            setup = "L1" if pullback_count == 1 else "L2"
            triggered = (
                signal_index == end - 2
                and latest_close < signal_low
            )
            return setup, direction, signal_low, signal_high, triggered

    return None, None, None, None, False


def analyze_frames(
    bars: Sequence[Bar],
    timeframe: str = "1m",
    *,
    selected_indices: Sequence[int] | None = None,
) -> list[FrameAnalysis]:
    """Calculate causal analysis results for every closed-bar prefix."""
    normalized = _normalize_bars(bars)
    closes = [float(bar["close"]) for bar in normalized]
    volumes = [float(bar["volume"]) for bar in normalized]
    indices = (
        range(len(closes))
        if selected_indices is None
        else selected_indices
    )
    if any(index < 0 or index >= len(closes) for index in indices):
        raise IndexError("selected frame index is outside the candle range")

    ema20 = _ema(closes, 20)
    ema50 = _ema(closes, 50)
    latest_ema20 = ema20[-1] if ema20 else None
    latest_ema50 = ema50[-1] if ema50 else None
    if latest_ema20 is not None and latest_ema50 is not None:
        if closes[-1] > latest_ema20 and latest_ema20 > latest_ema50:
            bias = "bullish"
        elif closes[-1] < latest_ema20 and latest_ema20 < latest_ema50:
            bias = "bearish"
        else:
            bias = "neutral"
    else:
        bias = "neutral"

    rsi_values = _rsi(closes)
    macd_values = _macd_histogram(closes)
    bands = _bollinger(closes)

    frames = []
    for index in indices:
        close = closes[index]
        ema20_value = ema20[index]
        ema50_value = ema50[index]
        if ema20_value is not None and ema50_value is not None:
            if close > ema20_value and ema20_value > ema50_value:
                bias = "bullish"
            elif close < ema20_value and ema20_value < ema50_value:
                bias = "bearish"
            else:
                bias = "neutral"
        else:
            bias = "neutral"

        current_bands = bands[index]
        previous_bands = bands[index - 1] if index > 0 else None
        expanding = bool(
            current_bands
            and previous_bands
            and current_bands[1] - current_bands[2]
            > previous_bands[1] - previous_bands[2]
        )

        volume_ratio = None
        if index >= 20:
            baseline = mean(volumes[index - 20:index])
            if baseline > 0:
                volume_ratio = volumes[index] / baseline

        setup, direction, trigger, stop, triggered = _find_setup_at(
            normalized,
            bias,
            index,
        )
        swing_structure, market_state, always_in, setup_grade, context = (
            _brooks_context(
                normalized[:index + 1],
                bias,
                setup,
                direction,
            )
        )
        frames.append(FrameAnalysis(
            timeframe=timeframe,
            bias=bias,
            close=close,
            rsi=rsi_values[index],
            macd_histogram=macd_values[index],
            bollinger_middle=current_bands[0] if current_bands else None,
            bollinger_upper=current_bands[1] if current_bands else None,
            bollinger_lower=current_bands[2] if current_bands else None,
            bollinger_expanding=expanding,
            volume_ratio=volume_ratio,
            setup=setup,
            setup_direction=direction,
            entry_trigger=trigger,
            stop_loss=stop,
            setup_triggered=triggered,
            swing_structure=swing_structure,
            market_state=market_state,
            always_in_direction=always_in,
            setup_grade=setup_grade,
            context=context,
        ))
    return frames


def analyze_frame(bars: Sequence[Bar], timeframe: str = "1m") -> FrameAnalysis:
    """Calculate indicator and approximate price-action facts for closed bars."""
    frames = analyze_frames(bars, timeframe)
    if frames:
        return frames[-1]
    return FrameAnalysis(
        timeframe=timeframe,
        bias="neutral",
        close=None,
        rsi=None,
        macd_histogram=None,
        bollinger_middle=None,
        bollinger_upper=None,
        bollinger_lower=None,
        bollinger_expanding=False,
        volume_ratio=None,
        setup=None,
        setup_direction=None,
        entry_trigger=None,
        stop_loss=None,
        setup_triggered=False,
    )


def analyze_opportunity(
    index_bars_1m: Sequence[Bar],
    option_bars_1m: Sequence[Bar],
    option_type: str,
) -> Opportunity:
    """Score one long-option candidate; high/low timeframe alignment is mandatory."""
    index_1m = analyze_frame(index_bars_1m, "1m")
    index_5m = analyze_frame(resample_bars(index_bars_1m, 5), "5m")
    index_15m = analyze_frame(resample_bars(index_bars_1m, 15), "15m")
    option_1m = analyze_frame(option_bars_1m, "1m")
    return score_frames(index_1m, index_5m, index_15m, option_1m, option_type)


def score_frames(
    index_1m: FrameAnalysis,
    index_5m: FrameAnalysis,
    index_15m: FrameAnalysis,
    option_1m: FrameAnalysis,
    option_type: str,
) -> Opportunity:
    """Score precomputed timeframes using the same confluence rules."""
    normalized_type = option_type.upper()
    if normalized_type not in ("CE", "PE"):
        raise ValueError("option_type must be CE or PE")

    desired_index_bias = "bullish" if normalized_type == "CE" else "bearish"

    confirmations = []
    missing = []

    def record(condition: bool, points: int, label: str) -> int:
        (confirmations if condition else missing).append(label)
        return points if condition else 0

    score = 0
    score += record(index_15m.bias == desired_index_bias, 2, "15m index trend")
    score += record(index_5m.bias == desired_index_bias, 2, "5m index trend")
    score += record(index_1m.bias == desired_index_bias, 1, "1m index trend")
    aligned_setup = index_1m.setup_direction == desired_index_bias
    score += record(aligned_setup, 2, "1m index price action")
    option_setup = option_1m.setup_direction == "bullish"
    score += record(option_setup, 1, "1m option price action")
    score += record(
        option_1m.macd_histogram is not None and option_1m.macd_histogram > 0,
        1,
        "option MACD momentum",
    )
    score += record(
        option_1m.rsi is not None and 50 <= option_1m.rsi <= 75,
        1,
        "option RSI momentum",
    )
    score += record(
        option_1m.bollinger_middle is not None
        and option_1m.close is not None
        and option_1m.close > option_1m.bollinger_middle
        and option_1m.bollinger_expanding,
        1,
        "Bollinger expansion",
    )
    score += record(
        option_1m.volume_ratio is not None and option_1m.volume_ratio >= 1.5,
        1,
        "option volume expansion",
    )

    higher_timeframes_aligned = (
        index_15m.bias == desired_index_bias
        and index_5m.bias == desired_index_bias
    )
    valid_risk_levels = (
        option_1m.entry_trigger is not None
        and option_1m.stop_loss is not None
        and option_1m.entry_trigger > option_1m.stop_loss
    )
    indicator_confirmations = sum((
        option_1m.macd_histogram is not None
        and option_1m.macd_histogram > 0,
        option_1m.rsi is not None
        and 50 <= option_1m.rsi <= 75,
        option_1m.bollinger_middle is not None
        and option_1m.close is not None
        and option_1m.close > option_1m.bollinger_middle
        and option_1m.bollinger_expanding,
        option_1m.volume_ratio is not None
        and option_1m.volume_ratio >= 1.5,
    ))
    qualifies = (
        higher_timeframes_aligned
        and aligned_setup
        and option_setup
        and indicator_confirmations >= 4
        and valid_risk_levels
        and score >= 8
    )
    triggered = qualifies and option_1m.setup_triggered
    risk = None
    target_1 = None
    target_2 = None
    if option_1m.entry_trigger is not None and option_1m.stop_loss is not None:
        risk = option_1m.entry_trigger - option_1m.stop_loss
        if risk > 0:
            target_1 = option_1m.entry_trigger + risk
            target_2 = option_1m.entry_trigger + 2 * risk

    return Opportunity(
        option_type=normalized_type,
        score=score,
        maximum_score=12,
        qualifies=qualifies,
        status="TRIGGERED" if triggered else "DEVELOPING" if qualifies else None,
        setup=index_1m.setup,
        entry_trigger=option_1m.entry_trigger,
        stop_loss=option_1m.stop_loss,
        target_1=target_1,
        target_2=target_2,
        confirmations=tuple(confirmations),
        missing_confirmations=tuple(missing),
    )
