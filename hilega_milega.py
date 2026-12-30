"""Paper-only Hilega Milega indicators, scanner, and premium-risk trader."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from math import isfinite, sqrt
from statistics import mean
from typing import Mapping, Sequence

from adaptive_paper import (
    DEFAULT_DAILY_LOSS_LIMIT_INR,
    LOT_SIZES,
    MAX_PAPER_LOTS,
    _paper_entry_time_allowed,
)
from option_selection import is_within_spot_range
from signal_engine import analyze_frames


Bar = Mapping[str, str]
INTERVALS = {"10m": 10, "15m": 15, "1h": 60, "75m": 75, "125m": 125}
SESSION_OPEN = time(9, 15)
SESSION_CLOSE = time(15, 30)


@dataclass(frozen=True)
class HMConfig:
    ltf_timeframes: tuple[str, ...] = ("10m", "15m")
    htf_timeframe: str = "75m"
    underlying_volume_source: str = "future"
    avwap_anchor: str = "session_open"
    exit_profile: str = "strict_sma5"
    momentum_decay_rule: str = "rsi_below_ema3"
    hourly_bias_rule: str = "consistent"
    use_sma5_confirm: bool = False
    rsi_period: int = 9
    wma_period: int = 21
    ema_period: int = 3
    sma5_period: int = 5
    sma20_period: int = 20
    atr_period: int = 14
    bollinger_period: int = 20
    bollinger_deviations: float = 2.0
    bb_width_lookback: int = 100
    band_touch_lookback: int = 8
    gap_min: float = 3.0
    gap_confirm_bars: int = 2
    parallel_tol: float = 2.0
    rsi_midline: float = 50.0
    parallel_bars: int = 4
    sma5_confirm_bars: int = 2
    final_stop_near_atr: float = 0.25
    final_stop_rsi_distance: float = 5.0
    final_stop_gap: float = 3.0
    flat_bars: int = 8
    flat_atr_mult: float = 1.5
    open_tol_atr_fraction: float = 0.005
    sr_buffer_atr: float = 0.5
    min_confluence: int = 3
    bb_narrow_percentile: float = 20.0
    accumulation_rsi_distance: float = 5.0
    range_min_minutes: int = 40
    ud_jaa_time: time = time(12, 45)
    ud_jaa_window_minutes: int = 15
    ud_jaa_touch_count: int = 2
    htf_warmup_bars: int = 30
    hourly_warmup_bars: int = 30
    warmup_sessions: int = 15
    steep_drop: float = 5.0
    flat_rsi_slope: float = 2.0
    swing_lookback: int = 20
    swing_left_bars: int = 2
    swing_right_bars: int = 2
    gap_open_atr_mult: float = 0.5
    option_atr_period: int = 14
    option_stop_atr_mult: float = 1.0
    target_r_multiple: float = 2.0
    lots: int = 1
    max_lots: int = MAX_PAPER_LOTS
    daily_loss_limit_inr: float | None = DEFAULT_DAILY_LOSS_LIMIT_INR
    exit_time: time = time(15, 25)
    slippage_points_per_fill: float = 0.05
    sensex_slippage_multiplier: float = 2.0

    def __post_init__(self) -> None:
        if not self.ltf_timeframes or any(
            timeframe not in {"10m", "15m"} for timeframe in self.ltf_timeframes
        ):
            raise ValueError("ltf_timeframes must contain 10m and/or 15m")
        if self.htf_timeframe not in {"75m", "125m"}:
            raise ValueError("htf_timeframe must be 75m or 125m")
        if self.underlying_volume_source not in {"future", "none"}:
            raise ValueError("underlying_volume_source must be future or none")
        if self.avwap_anchor not in {
            "session_open", "prior_swing_high", "prior_swing_low", "gap_open"
        }:
            raise ValueError("unsupported avwap_anchor")
        if self.exit_profile not in {"fixed_2r", "strict_sma5", "trend_hold_sma20"}:
            raise ValueError("unsupported exit_profile")
        if self.momentum_decay_rule not in {"rsi_below_ema3", "literal"}:
            raise ValueError("unsupported momentum_decay_rule")
        if self.hourly_bias_rule not in {"consistent", "literal"}:
            raise ValueError("unsupported hourly_bias_rule")
        if not 1 <= self.lots <= self.max_lots <= MAX_PAPER_LOTS:
            raise ValueError("lots must be within the paper lot limit")
        for value_name in (
            "rsi_period", "wma_period", "ema_period", "sma5_period",
            "sma20_period", "atr_period", "bollinger_period",
            "bb_width_lookback", "band_touch_lookback", "gap_confirm_bars",
            "parallel_bars", "sma5_confirm_bars", "flat_bars",
            "range_min_minutes", "ud_jaa_window_minutes", "ud_jaa_touch_count",
            "htf_warmup_bars", "hourly_warmup_bars", "warmup_sessions",
            "option_atr_period", "swing_lookback", "swing_left_bars",
            "swing_right_bars", "min_confluence",
        ):
            if getattr(self, value_name) < 1:
                raise ValueError(f"{value_name} must be positive")
        for value_name in (
            "bollinger_deviations", "gap_min", "parallel_tol",
            "flat_atr_mult", "open_tol_atr_fraction", "sr_buffer_atr",
            "gap_open_atr_mult", "option_stop_atr_mult", "target_r_multiple",
            "slippage_points_per_fill", "sensex_slippage_multiplier",
            "accumulation_rsi_distance",
        ):
            value = getattr(self, value_name)
            if not isfinite(value) or value < 0:
                raise ValueError(f"{value_name} must be finite and non-negative")
        if self.daily_loss_limit_inr is not None and self.daily_loss_limit_inr <= 0:
            raise ValueError("daily_loss_limit_inr must be positive or None")


@dataclass(frozen=True)
class HMFrame:
    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    rsi: float | None
    wma: float | None
    ema: float | None
    gap: float | None
    sma5: float | None
    sma20: float | None
    atr: float | None
    bb_upper: float | None
    bb_middle: float | None
    bb_lower: float | None
    bb_width_percentile: float | None
    vwap: float | None
    avwap: float | None
    pivots: Mapping[str, float]
    gap_increasing: bool
    gap_decreasing: bool
    gap_widening_up: bool
    gap_widening_down: bool
    parallel: bool
    rsi_wma_parallel: bool
    parallel_up_cross: bool
    parallel_down_cross: bool
    steep_rsi_drop: bool
    steep_rsi_rise: bool
    close_crossed_sma5_up: bool
    close_crossed_sma5_down: bool
    rsi_crossed_50_up: bool
    rsi_crossed_50_down: bool
    flat: bool
    narrow: bool
    previous_flat: bool
    previous_flat_high: float | None
    previous_flat_low: float | None
    three_higher_closes: bool
    three_lower_closes: bool
    open_low: bool
    open_high: bool
    lower_band_touch: bool
    upper_band_touch: bool
    lower_band_touches_recent: int
    upper_band_touches_recent: int
    htf_state: str = "unknown"
    htf_flat_bullish: bool = False
    htf_flat_bearish: bool = False
    hourly_state: str = "unknown"
    accumulation_zone: bool = False
    rsi_slope: float | None = None
    wma_slope: float | None = None


@dataclass(frozen=True)
class HMCandidate:
    index: str
    timeframe: str
    timestamp: datetime
    direction: str
    rule_code: str
    close: float
    underlying_stop: float | None
    target_level: float | None
    tags: tuple[str, ...]
    frame: HMFrame
    htf_state: str
    filters_passed: str
    signal_strength: float


@dataclass(frozen=True)
class HMSignal(HMCandidate):
    option_symbol: str
    option_type: str
    expiry: str
    strike: float
    option_bar: Bar
    option_bars: tuple[Bar, ...]
    other_rules: tuple[str, ...] = ()


def _ema(values: Sequence[float | None], period: int) -> list[float | None]:
    result: list[float | None] = [None] * len(values)
    if period < 1:
        raise ValueError("period must be positive")
    alpha = 2 / (period + 1)
    current: float | None = None
    for index, value in enumerate(values):
        if value is None:
            continue
        current = value if current is None else alpha * value + (1 - alpha) * current
        result[index] = current
    return result


def wilder_rsi(values: Sequence[float], period: int = 9) -> list[float | None]:
    result: list[float | None] = [None] * len(values)
    if period < 1 or len(values) <= period:
        return result
    changes = [values[i] - values[i - 1] for i in range(1, len(values))]
    avg_gain = sum(max(change, 0.0) for change in changes[:period]) / period
    avg_loss = sum(max(-change, 0.0) for change in changes[:period]) / period

    def value(gain: float, loss: float) -> float:
        if gain == 0 and loss == 0:
            return 50.0
        if loss == 0:
            return 100.0
        return 100.0 - 100.0 / (1.0 + gain / loss)

    result[period] = value(avg_gain, avg_loss)
    for index in range(period + 1, len(values)):
        change = changes[index - 1]
        avg_gain = (avg_gain * (period - 1) + max(change, 0.0)) / period
        avg_loss = (avg_loss * (period - 1) + max(-change, 0.0)) / period
        result[index] = value(avg_gain, avg_loss)
    return result


def weighted_moving_average(
    values: Sequence[float | None],
    period: int = 21,
) -> list[float | None]:
    if period < 1:
        raise ValueError("period must be positive")
    result: list[float | None] = [None] * len(values)
    denominator = period * (period + 1) / 2
    for index in range(period - 1, len(values)):
        window = values[index - period + 1:index + 1]
        if any(value is None for value in window):
            continue
        result[index] = sum(
            float(value) * weight
            for value, weight in zip(window, range(1, period + 1))
        ) / denominator
    return result


def _sma(values: Sequence[float], period: int) -> list[float | None]:
    if period < 1:
        raise ValueError("period must be positive")
    result: list[float | None] = [None] * len(values)
    for index in range(period - 1, len(values)):
        result[index] = mean(values[index - period + 1:index + 1])
    return result


def _atr(
    bars: Sequence[Mapping[str, object]],
    period: int,
) -> list[float | None]:
    if period < 1:
        raise ValueError("period must be positive")
    ranges = []
    previous_close = None
    for bar in bars:
        high, low, close = (
            float(bar[key]) for key in ("high", "low", "close")
        )
        ranges.append(
            high - low
            if previous_close is None
            else max(high - low, abs(high - previous_close), abs(low - previous_close))
        )
        previous_close = close
    result: list[float | None] = [None] * len(ranges)
    if len(ranges) < period:
        return result
    current = mean(ranges[:period])
    result[period - 1] = current
    for index in range(period, len(ranges)):
        current = (current * (period - 1) + ranges[index]) / period
        result[index] = current
    return result


def _bollinger(
    closes: Sequence[float],
    period: int,
    deviations: float,
) -> list[tuple[float, float, float] | None]:
    if period < 1 or deviations < 0:
        raise ValueError("period must be positive and deviations non-negative")
    result: list[tuple[float, float, float] | None] = [None] * len(closes)
    for index in range(period - 1, len(closes)):
        window = closes[index - period + 1:index + 1]
        middle = mean(window)
        deviation = sqrt(mean((value - middle) ** 2 for value in window))
        result[index] = (
            middle,
            middle + deviations * deviation,
            middle - deviations * deviation,
        )
    return result


def resample_fixed_grid(
    rows: Sequence[Bar],
    interval_minutes: int,
    as_of: datetime,
) -> list[dict[str, object]]:
    """Resample closed 1m rows on the 09:15 grid, retaining partial buckets."""
    if interval_minutes < 1:
        raise ValueError("interval_minutes must be positive")
    grouped: dict[tuple[date, int], list[tuple[datetime, Bar]]] = defaultdict(list)
    for row in rows:
        if row.get("partial") == "1":
            continue
        timestamp = datetime.fromisoformat(row["timestamp"])
        if timestamp + timedelta(minutes=1) > as_of:
            continue
        if not SESSION_OPEN <= timestamp.time() < SESSION_CLOSE:
            continue
        session_start = datetime.combine(timestamp.date(), SESSION_OPEN)
        elapsed = int((timestamp - session_start).total_seconds() // 60)
        grouped[(timestamp.date(), elapsed // interval_minutes)].append(
            (timestamp, row)
        )

    output = []
    for (session_date, slot), values in sorted(grouped.items()):
        values.sort(key=lambda item: item[0])
        bucket_end = datetime.combine(session_date, SESSION_OPEN) + timedelta(
            minutes=(slot + 1) * interval_minutes
        )
        if bucket_end > as_of:
            continue
        bars = [row for _, row in values]
        output.append({
            "timestamp": bucket_end,
            "open": float(bars[0]["open"]),
            "high": max(float(row["high"]) for row in bars),
            "low": min(float(row["low"]) for row in bars),
            "close": float(bars[-1]["close"]),
            "volume": sum(float(row.get("volume") or 0) for row in bars),
            "bars_present": len(bars),
            "bars_expected": interval_minutes,
        })
    return output


def _pivot_values(prior: Sequence[Bar]) -> dict[str, float]:
    high = max(float(row["high"]) for row in prior)
    low = min(float(row["low"]) for row in prior)
    close = float(max(prior, key=lambda row: row["timestamp"])["close"])
    pivot = (high + low + close) / 3
    bc = (high + low) / 2
    tc = 2 * pivot - bc
    return {
        "P": pivot,
        "BC": bc,
        "TC": tc,
        "R1": 2 * pivot - low,
        "S1": 2 * pivot - high,
        "R2": pivot + (high - low),
        "S2": pivot - (high - low),
        "PDH": high,
        "PDL": low,
    }


def _pivots_for_sessions(
    index_bars: Sequence[Bar],
    current_dates: Sequence[date],
) -> dict[date, dict[str, float]]:
    by_day: dict[date, list[Bar]] = defaultdict(list)
    for row in index_bars:
        day = datetime.fromisoformat(row["timestamp"]).date()
        by_day[day].append(row)
    ordered_dates = sorted(by_day)
    result = {}
    for current_date in set(current_dates):
        prior_dates = [day for day in ordered_dates if day < current_date]
        result[current_date] = (
            _pivot_values(by_day[prior_dates[-1]])
            if prior_dates
            else {}
        )
    return result


def _available_volume_rows(
    rows: Sequence[Bar],
    index_name: str,
    session_date: date,
    as_of: datetime,
) -> list[Bar]:
    candidates: dict[str, tuple[date, list[Bar]]] = {}
    for row in rows:
        if (
            row.get("index") != index_name
            or not (
                row.get("is_future") == "1"
                or row.get("option_type") == "FUTURE"
            )
        ):
            continue
        expiry_text = row.get("expiry", "")
        try:
            expiry = date.fromisoformat(expiry_text)
        except ValueError:
            continue
        if expiry < session_date:
            continue
        token = row.get("instrument_token", "")
        if token not in candidates or expiry < candidates[token][0]:
            candidates[token] = (expiry, [])

    if not candidates:
        return []
    selected_token = min(candidates, key=lambda token: candidates[token][0])
    for row in rows:
        if (
            row.get("instrument_token") == selected_token
            and row.get("index") == index_name
            and datetime.fromisoformat(row["timestamp"]).date() == session_date
            and datetime.fromisoformat(row["timestamp"]) + timedelta(minutes=1)
            <= as_of
            and row.get("partial") != "1"
        ):
            candidates[selected_token][1].append(row)
    return sorted(candidates[selected_token][1], key=lambda row: row["timestamp"])


def _volume_lines(
    future_rows: Sequence[Bar],
    index_bars: Sequence[Bar],
    as_of: datetime,
    config: HMConfig,
) -> tuple[float | None, float | None]:
    if config.underlying_volume_source == "none" or not future_rows:
        return None, None
    available = [
        row for row in future_rows
        if datetime.fromisoformat(row["timestamp"]) + timedelta(minutes=1) <= as_of
    ]
    weighted = []
    total_volume = 0.0
    total_value = 0.0
    for row in available:
        volume = float(row.get("volume") or 0)
        if volume <= 0:
            weighted.append((0.0, 0.0))
            continue
        typical = (
            float(row["high"]) + float(row["low"]) + float(row["close"])
        ) / 3
        total_value += typical * volume
        total_volume += volume
        weighted.append((typical * volume, volume))
    vwap = total_value / total_volume if total_volume > 0 else None
    if not available or total_volume <= 0:
        return vwap, None

    anchor = 0
    if config.avwap_anchor in {"prior_swing_high", "prior_swing_low"}:
        field = "high" if config.avwap_anchor == "prior_swing_high" else "low"
        start = max(
            config.swing_left_bars,
            len(available) - config.swing_lookback,
        )
        end = len(available) - config.swing_right_bars
        pivots = []
        for pivot_index in range(start, end):
            price = float(available[pivot_index][field])
            left = [
                float(available[i][field])
                for i in range(pivot_index - config.swing_left_bars, pivot_index)
            ]
            right = [
                float(available[i][field])
                for i in range(pivot_index + 1, pivot_index + 1 + config.swing_right_bars)
            ]
            if left and right and (
                (field == "high" and price >= max(left + right))
                or (field == "low" and price <= min(left + right))
            ):
                pivots.append(pivot_index)
        if not pivots:
            return vwap, None
        anchor = pivots[-1]
    elif config.avwap_anchor == "gap_open":
        prior_dates = sorted({
            datetime.fromisoformat(row["timestamp"]).date()
            for row in index_bars
            if datetime.fromisoformat(row["timestamp"]).date()
            < datetime.fromisoformat(available[0]["timestamp"]).date()
        })
        if not prior_dates:
            return vwap, None
        prior_rows = [
            row for row in index_bars
            if datetime.fromisoformat(row["timestamp"]).date() == prior_dates[-1]
        ]
        if not prior_rows:
            return vwap, None
        prior_rows.sort(key=lambda row: row["timestamp"])
        prev_close = float(prior_rows[-1]["close"])
        first_open = float(available[0]["open"])
        prior_atr_values = _atr(prior_rows, config.atr_period)
        prior_atr = prior_atr_values[-1] if prior_atr_values else None
        if prior_atr is None or abs(first_open - prev_close) < (
            config.gap_open_atr_mult * prior_atr
        ):
            return vwap, None

    anchored_volume = sum(volume for _, volume in weighted[anchor:])
    anchored_value = sum(value for value, _ in weighted[anchor:])
    avwap = anchored_value / anchored_volume if anchored_volume > 0 else None
    return vwap, avwap


def _slope(values: Sequence[float | None], bars: int) -> float | None:
    window = values[-bars:]
    if len(window) < bars or any(value is None for value in window):
        return None
    return (float(window[-1]) - float(window[0])) / (bars - 1)


def _build_hm_frames(
    bars: Sequence[Mapping[str, object]],
    config: HMConfig,
    index_bars: Sequence[Bar],
    futures: Sequence[Bar],
    as_of: datetime,
) -> list[HMFrame]:
    if not bars:
        return []
    closes = [float(bar["close"]) for bar in bars]
    highs = [float(bar["high"]) for bar in bars]
    lows = [float(bar["low"]) for bar in bars]
    opens = [float(bar["open"]) for bar in bars]
    timestamps = [bar["timestamp"] for bar in bars]
    rsi = wilder_rsi(closes, config.rsi_period)
    wma = weighted_moving_average(rsi, config.wma_period)
    ema = _ema(rsi, config.ema_period)
    sma5 = _sma(closes, config.sma5_period)
    sma20 = _sma(closes, config.sma20_period)
    atr = _atr(bars, config.atr_period)
    bands = _bollinger(closes, config.bollinger_period, config.bollinger_deviations)
    widths = [
        None if band is None else band[1] - band[2]
        for band in bands
    ]
    width_percentiles: list[float | None] = [None] * len(bars)
    for index, width in enumerate(widths):
        if width is None or index + 1 < config.bb_width_lookback:
            continue
        window = [
            value for value in widths[index + 1 - config.bb_width_lookback:index + 1]
            if value is not None
        ]
        if len(window) == config.bb_width_lookback:
            width_percentiles[index] = (
                sum(value <= width for value in window) / len(window) * 100
            )

    session_dates = [
        timestamp.date() if isinstance(timestamp, datetime) else date.min
        for timestamp in timestamps
    ]
    session_start_indices = []
    session_start = 0
    for index, session_date in enumerate(session_dates):
        if index and session_date != session_dates[index - 1]:
            session_start = index
        session_start_indices.append(session_start)
    pivots_by_date = _pivots_for_sessions(index_bars, session_dates)
    pivots = [pivots_by_date[session_date] for session_date in session_dates]
    volume_lines = []
    for timestamp in timestamps:
        if not isinstance(timestamp, datetime):
            volume_lines.append((None, None))
        else:
            volume_lines.append(_volume_lines(
                futures,
                index_bars,
                min(as_of, timestamp),
                config,
            ))

    output = []
    for index in range(len(bars)):
        band = bands[index]
        gap = (
            float(rsi[index]) - float(wma[index])
            if rsi[index] is not None and wma[index] is not None
            else None
        )
        gap_increasing = bool(
            gap is not None
            and index >= config.gap_confirm_bars
            and all(
                rsi[pos] is not None and wma[pos] is not None
                and rsi[pos - 1] is not None and wma[pos - 1] is not None
                and float(rsi[pos]) - float(wma[pos])
                > float(rsi[pos - 1]) - float(wma[pos - 1])
                for pos in range(index - config.gap_confirm_bars + 1, index + 1)
            )
        )
        gap_decreasing = bool(
            gap is not None
            and index >= config.gap_confirm_bars
            and all(
                rsi[pos] is not None and wma[pos] is not None
                and rsi[pos - 1] is not None and wma[pos - 1] is not None
                and float(rsi[pos]) - float(wma[pos])
                < float(rsi[pos - 1]) - float(wma[pos - 1])
                for pos in range(index - config.gap_confirm_bars + 1, index + 1)
            )
        )
        gap_widening_up = bool(gap is not None and gap > 0 and gap_increasing)
        gap_widening_down = bool(gap is not None and gap < 0 and gap_decreasing)
        wma_slope = _slope(wma[:index + 1], config.parallel_bars)
        ema_slope = _slope(ema[:index + 1], config.parallel_bars)
        rsi_slope = _slope(rsi[:index + 1], config.parallel_bars)
        parallel = bool(
            wma_slope is not None
            and ema_slope is not None
            and abs(wma_slope - ema_slope) < config.parallel_tol
        )
        rsi_wma_parallel = bool(
            rsi_slope is not None
            and wma_slope is not None
            and abs(rsi_slope - wma_slope) < config.parallel_tol
        )
        prior_parallel = False
        if index > 0:
            prior_wma_slope = _slope(wma[:index], config.parallel_bars)
            prior_ema_slope = _slope(ema[:index], config.parallel_bars)
            prior_parallel = bool(
                prior_wma_slope is not None
                and prior_ema_slope is not None
                and abs(prior_wma_slope - prior_ema_slope) < config.parallel_tol
            )
        parallel_up_cross = bool(
            index > 0
            and ema[index] is not None and wma[index] is not None
            and ema[index - 1] is not None and wma[index - 1] is not None
            and float(ema[index - 1]) <= float(wma[index - 1])
            and float(ema[index]) > float(wma[index])
            and prior_parallel
        )
        parallel_down_cross = bool(
            index > 0
            and ema[index] is not None and wma[index] is not None
            and ema[index - 1] is not None and wma[index - 1] is not None
            and float(ema[index - 1]) >= float(wma[index - 1])
            and float(ema[index]) < float(wma[index])
            and prior_parallel
        )
        steep_rsi_drop = bool(
            index >= 3
            and rsi[index] is not None
            and rsi[index - 3] is not None
            and float(rsi[index - 3]) - float(rsi[index]) > config.steep_drop
            and wma_slope is not None
            and abs(wma_slope) <= config.flat_rsi_slope
        )
        steep_rsi_rise = bool(
            index >= 3
            and rsi[index] is not None
            and rsi[index - 3] is not None
            and float(rsi[index]) - float(rsi[index - 3]) > config.steep_drop
            and wma_slope is not None
            and abs(wma_slope) <= config.flat_rsi_slope
        )
        close_crossed_up = bool(
            index > 0
            and session_dates[index] == session_dates[index - 1]
            and sma5[index] is not None and sma5[index - 1] is not None
            and closes[index - 1] <= float(sma5[index - 1])
            and closes[index] > float(sma5[index])
        )
        close_crossed_down = bool(
            index > 0
            and session_dates[index] == session_dates[index - 1]
            and sma5[index] is not None and sma5[index - 1] is not None
            and closes[index - 1] >= float(sma5[index - 1])
            and closes[index] < float(sma5[index])
        )
        rsi_cross_up = bool(
            index > 0
            and session_dates[index] == session_dates[index - 1]
            and rsi[index] is not None and rsi[index - 1] is not None
            and float(rsi[index - 1]) <= config.rsi_midline
            < float(rsi[index])
        )
        rsi_cross_down = bool(
            index > 0
            and session_dates[index] == session_dates[index - 1]
            and rsi[index] is not None and rsi[index - 1] is not None
            and float(rsi[index - 1]) >= config.rsi_midline
            > float(rsi[index])
        )
        recent_start = max(
            session_start_indices[index],
            index - config.flat_bars + 1,
        )
        flat = bool(
            atr[index] is not None
            and index - recent_start + 1 == config.flat_bars
            and max(highs[recent_start:index + 1])
            - min(lows[recent_start:index + 1])
            <= config.flat_atr_mult * float(atr[index])
        )
        previous_flat = False
        previous_flat_high = previous_flat_low = None
        if index - config.flat_bars >= session_start_indices[index]:
            begin = index - config.flat_bars
            end = index
            prior_atr = atr[index - 1]
            if prior_atr is not None:
                previous_flat_high = max(highs[begin:end])
                previous_flat_low = min(lows[begin:end])
                previous_flat = (
                    previous_flat_high - previous_flat_low
                    <= config.flat_atr_mult * float(prior_atr)
                )
        if band is None:
            middle = upper = lower = None
        else:
            middle, upper, lower = band
        lower_touches = sum(
            bands[pos] is not None and lows[pos] <= bands[pos][2]
            for pos in range(
                max(
                    session_start_indices[index],
                    index - config.band_touch_lookback + 1,
                ),
                index + 1,
            )
        )
        upper_touches = sum(
            bands[pos] is not None and highs[pos] >= bands[pos][1]
            for pos in range(
                max(
                    session_start_indices[index],
                    index - config.band_touch_lookback + 1,
                ),
                index + 1,
            )
        )
        open_tolerance = (
            float(atr[index]) * config.open_tol_atr_fraction
            if atr[index] is not None
            else 0.0
        )
        three_up = (
            index >= 3
            and session_dates[index] == session_dates[index - 1]
            == session_dates[index - 2] == session_dates[index - 3]
            and closes[index] > closes[index - 1] > closes[index - 2] > closes[index - 3]
        )
        three_down = (
            index >= 3
            and session_dates[index] == session_dates[index - 1]
            == session_dates[index - 2] == session_dates[index - 3]
            and closes[index] < closes[index - 1] < closes[index - 2] < closes[index - 3]
        )
        frame_timestamp = timestamps[index]
        if not isinstance(frame_timestamp, datetime):
            raise TypeError("resampled HM bar timestamp must be datetime")
        output.append(HMFrame(
            timestamp=frame_timestamp,
            open=opens[index],
            high=highs[index],
            low=lows[index],
            close=closes[index],
            rsi=rsi[index],
            wma=wma[index],
            ema=ema[index],
            gap=gap,
            sma5=sma5[index],
            sma20=sma20[index],
            atr=atr[index],
            bb_upper=upper,
            bb_middle=middle,
            bb_lower=lower,
            bb_width_percentile=width_percentiles[index],
            vwap=volume_lines[index][0],
            avwap=volume_lines[index][1],
            pivots=pivots[index],
            gap_increasing=gap_increasing,
            gap_decreasing=gap_decreasing,
            gap_widening_up=gap_widening_up,
            gap_widening_down=gap_widening_down,
            parallel=parallel,
            rsi_wma_parallel=rsi_wma_parallel,
            parallel_up_cross=parallel_up_cross,
            parallel_down_cross=parallel_down_cross,
            steep_rsi_drop=steep_rsi_drop,
            steep_rsi_rise=steep_rsi_rise,
            close_crossed_sma5_up=close_crossed_up,
            close_crossed_sma5_down=close_crossed_down,
            rsi_crossed_50_up=rsi_cross_up,
            rsi_crossed_50_down=rsi_cross_down,
            flat=flat,
            narrow=(
                width_percentiles[index] is not None
                and width_percentiles[index] <= config.bb_narrow_percentile
            ),
            previous_flat=previous_flat,
            previous_flat_high=previous_flat_high,
            previous_flat_low=previous_flat_low,
            three_higher_closes=three_up,
            three_lower_closes=three_down,
            open_low=abs(opens[index] - lows[index]) <= open_tolerance,
            open_high=abs(highs[index] - opens[index]) <= open_tolerance,
            lower_band_touch=lower is not None and lows[index] <= lower,
            upper_band_touch=upper is not None and highs[index] >= upper,
            lower_band_touches_recent=lower_touches,
            upper_band_touches_recent=upper_touches,
            rsi_slope=rsi_slope,
            wma_slope=wma_slope,
            accumulation_zone=bool(
                flat
                and rsi[index] is not None
                and wma[index] is not None
                and abs(float(rsi[index]) - config.rsi_midline)
                <= config.accumulation_rsi_distance
                and abs(float(wma[index]) - config.rsi_midline)
                <= config.accumulation_rsi_distance
            ),
        ))
    return output


def _hm_state(frame: HMFrame | None, midline: float = 50.0) -> str:
    if frame is None or frame.rsi is None or frame.wma is None:
        return "unknown"
    if frame.rsi > frame.wma and frame.rsi > midline:
        return "bullish"
    if frame.rsi < frame.wma and frame.rsi < midline:
        return "bearish"
    return "neutral"


def _set_higher_states(
    frames: list[HMFrame],
    higher_frames: list[HMFrame],
    hourly_frames: list[HMFrame],
    config: HMConfig,
) -> list[HMFrame]:
    if not frames:
        return []
    result = []
    for frame in frames:
        higher = next(
            (item for item in reversed(higher_frames) if item.timestamp <= frame.timestamp),
            None,
        )
        hourly = next(
            (item for item in reversed(hourly_frames) if item.timestamp <= frame.timestamp),
            None,
        )
        htf_state = _hm_state(higher, config.rsi_midline)
        hourly_state = _hm_state(hourly, config.rsi_midline)
        htf_flat_bullish = bool(
            higher is not None
            and htf_state == "bullish"
            and higher.rsi_slope is not None
            and higher.wma_slope is not None
            and abs(higher.rsi_slope) <= config.flat_rsi_slope
            and abs(higher.wma_slope) <= config.flat_rsi_slope
        )
        htf_flat_bearish = bool(
            higher is not None
            and htf_state == "bearish"
            and higher.rsi_slope is not None
            and higher.wma_slope is not None
            and abs(higher.rsi_slope) <= config.flat_rsi_slope
            and abs(higher.wma_slope) <= config.flat_rsi_slope
        )
        result.append(HMFrame(
            **{
                **frame.__dict__,
                "htf_state": htf_state,
                "htf_flat_bullish": htf_flat_bullish,
                "htf_flat_bearish": htf_flat_bearish,
                "hourly_state": hourly_state,
            }
        ))
    return result


def _static_levels(frame: HMFrame) -> list[float]:
    return [float(value) for value in frame.pivots.values()]


def _nearby_static(frame: HMFrame, direction: str, config: HMConfig) -> bool:
    if frame.atr is None:
        return True
    buffer = frame.atr * config.sr_buffer_atr
    ahead = [
        level for level in _static_levels(frame)
        if 0 <= (level - frame.close) * (1 if direction == "bullish" else -1) <= buffer
    ]
    return bool(ahead)


def _candidate_rules(
    history: Sequence[HMFrame],
    timeframe: str,
    config: HMConfig,
) -> list[tuple[str, str, float | None, float | None, tuple[str, ...], int]]:
    if not history:
        return []
    frame = history[-1]
    previous = (
        history[-2]
        if len(history) > 1
        and history[-2].timestamp.date() == frame.timestamp.date()
        else None
    )
    if any(value is None for value in (
        frame.rsi, frame.wma, frame.ema, frame.sma5, frame.sma20,
        frame.atr, frame.bb_upper, frame.bb_lower, frame.bb_middle,
    )):
        return []
    gap = float(frame.gap or 0)
    increasing_up = frame.gap_increasing and gap >= config.gap_min
    increasing_down = frame.gap_decreasing and gap <= -config.gap_min
    rules = []

    # A. Trend long/short. The optional EMA3/WMA cross confirmation is
    # explicit in config and off unless a user enables it.
    bullish_confirm = (
        not config.use_sma5_confirm
        or (
            frame.parallel_up_cross
            and len(history) >= config.sma5_confirm_bars
            and all(
                item.sma5 is not None and item.close > item.sma5
                for item in history[-config.sma5_confirm_bars:]
            )
        )
    )
    if (
        frame.rsi > frame.wma
        and increasing_up
        and frame.close_crossed_sma5_up
        and bullish_confirm
    ):
        rules.append(("TREND_LONG", "bullish", None, None, (), 60))
    bearish_confirm = (
        not config.use_sma5_confirm
        or (
            frame.parallel_down_cross
            and len(history) >= config.sma5_confirm_bars
            and all(
                item.sma5 is not None and item.close < item.sma5
                for item in history[-config.sma5_confirm_bars:]
            )
        )
    )
    if (
        frame.rsi < frame.wma
        and increasing_down
        and frame.close_crossed_sma5_down
        and bearish_confirm
    ):
        rules.append(("TREND_SHORT", "bearish", None, None, (), 60))

    # B. Pullbacks in a flat, bullish HTF.
    if frame.htf_flat_bullish:
        supports = [
            ("OPEN_LOW", frame.low) if frame.open_low else ("", None),
            ("VWAP", frame.vwap),
            ("SMA5", frame.sma5),
            ("SMA20", frame.sma20),
        ]
        if frame.atr is not None:
            touched = [
                (name, level) for name, level in supports
                if level is not None
                and abs(frame.low - level) <= config.sr_buffer_atr * frame.atr
                and frame.close > level
            ]
            if touched and frame.close > frame.open:
                rules.append((
                    "DIP_BUY", "bullish", float(touched[0][1]), None,
                    (f"pullback:{touched[0][0]}",), 40
                ))

    # C. Tight range followed by an HTF-confirmed upside breakout.
    if (
        frame.previous_flat
        and frame.narrow
        and frame.rsi > frame.wma > config.rsi_midline
        and frame.htf_state == "bullish"
        and frame.previous_flat_high is not None
        and frame.close > frame.previous_flat_high
    ):
        rules.append((
            "FLAT_BREAKOUT_LONG", "bullish", frame.sma5, None, (), 50
        ))

    # D. Lower-half BB rejection from the middle band.
    if (
        frame.rsi < config.rsi_midline
        and frame.wma < config.rsi_midline
        and frame.rsi < frame.wma
        and frame.rsi_wma_parallel
        and frame.close < frame.bb_middle
        and frame.high >= frame.bb_middle - config.sr_buffer_atr * frame.atr
        and frame.close < frame.open
    ):
        supports = [
            value for key, value in frame.pivots.items()
            if key in {"PDL", "S1", "S2"} and value < frame.close
        ]
        target = max(supports) if supports else frame.bb_lower
        rules.append((
            "SHORT_AT_SMA20", "bearish", frame.bb_middle, target, (), 45
        ))

    # E. Band blast, mirrored around the upper/lower bands.
    if (
        frame.close < frame.sma5
        and frame.lower_band_touch
        and frame.rsi < frame.wma
        and frame.gap_widening_down
        and frame.three_lower_closes
        and not _nearby_static(frame, "bearish", config)
    ):
        rules.append(("BAND_BLAST_SHORT", "bearish", frame.bb_upper, frame.bb_lower, (), 70))
    if (
        frame.close > frame.sma5
        and frame.upper_band_touch
        and frame.rsi > frame.wma
        and frame.gap_widening_up
        and frame.three_higher_closes
        and not _nearby_static(frame, "bullish", config)
    ):
        rules.append(("BAND_BLAST_LONG", "bullish", frame.bb_lower, frame.bb_upper, (), 70))

    # F. Open-low/high reversal candles require AVWAP.
    if (
        frame.avwap is not None
        and frame.open_low
        and frame.close > frame.sma5
        and frame.close > frame.avwap
        and frame.rsi > frame.wma
    ):
        tags = (
            ("SMA20_REVERSION_RISK",)
            if frame.lower_band_touch
            else ()
        )
        rules.append(("OPEN_LOW_LONG", "bullish", frame.low, None, tags, 80))
    elif (
        frame.avwap is not None
        and
        frame.open_high
        and frame.close < frame.sma5
        and frame.close < frame.avwap
        and frame.rsi < frame.wma
    ):
        rules.append(("OPEN_HIGH_SHORT", "bearish", frame.high, None, (), 80))

    # G. Failed Bollinger breakout, tagged on expiry day by the trader.
    if (
        previous is not None
        and
        previous.high >= (previous.bb_upper or float("inf"))
        and frame.close < frame.sma5
        and frame.close < frame.bb_upper
    ):
        rules.append(("KILLER_WAVE_SHORT", "bearish", frame.bb_upper, frame.bb_lower, (), 75))
    if (
        previous is not None
        and
        previous.low <= (previous.bb_lower or float("-inf"))
        and frame.close > frame.sma5
        and frame.close > frame.bb_lower
    ):
        rules.append(("BB_TRAP_LONG", "bullish", frame.bb_lower, frame.bb_upper, (), 75))

    # H. Ud Jaa/Gir Ja is only defined on the 10-minute chart.
    if timeframe == "10m" and frame.vwap is not None:
        in_window = abs(
            (frame.timestamp.time().hour * 60 + frame.timestamp.time().minute)
            - (config.ud_jaa_time.hour * 60 + config.ud_jaa_time.minute)
        ) <= config.ud_jaa_window_minutes
        preceding = history[-max(1, config.range_min_minutes // 10 + 1):-1]
        hm_bullish = (
            frame.rsi is not None and frame.wma is not None
            and frame.rsi > frame.wma
        )
        hm_bearish = (
            frame.rsi is not None and frame.wma is not None
            and frame.rsi < frame.wma
        )
        narrow_range = bool(
            len(preceding) >= config.range_min_minutes // 10
            and all(item.vwap is not None and item.atr is not None for item in preceding)
            and max(item.high for item in preceding)
            - min(item.low for item in preceding)
            <= config.flat_atr_mult * float(preceding[-1].atr)
        )
        if (
            in_window
            and narrow_range
            and all(item.close > item.vwap for item in preceding if item.vwap is not None)
            and hm_bullish
            and frame.three_higher_closes
            and frame.close > frame.vwap
            and frame.upper_band_touches_recent >= config.ud_jaa_touch_count
        ):
            rules.append(("UD_JAA", "bullish", frame.vwap, frame.bb_upper, (), 90))
        if (
            in_window
            and narrow_range
            and all(item.close < item.vwap for item in preceding if item.vwap is not None)
            and hm_bearish
            and frame.three_lower_closes
            and frame.close < frame.vwap
            and frame.lower_band_touches_recent >= config.ud_jaa_touch_count
        ):
            rules.append(("GIR_JA", "bearish", frame.vwap, frame.bb_lower, (), 90))
    return rules


class HilegaMilegaScanner:
    """Causal scanner shared by the live monitor and offline replay."""

    def __init__(self, config: HMConfig = HMConfig()) -> None:
        self.config = config
        self._market_rows: dict[tuple[str, str], Bar] = {}
        self._option_rows_by_minute: dict[
            tuple[str, str, str], dict[str, Bar]
        ] = defaultdict(dict)
        self._option_rows_by_token: dict[str, dict[str, Bar]] = defaultdict(dict)
        self._last_scanned: dict[tuple[str, str], datetime] = {}
        self._logged_suppressions: set[tuple[object, ...]] = set()
        self.suppressed_events: list[dict[str, str]] = []
        self.shadow_candidates: list[tuple[HMSignal, str]] = []
        self._logged_volume_warning_dates: set[date] = set()
        self.latest_frames: dict[tuple[str, str], HMFrame] = {}

    @staticmethod
    def _is_market_row(row: Bar) -> bool:
        return (
            row.get("option_type") == "INDEX"
            or row.get("option_type") == "FUTURE"
            or row.get("is_future") == "1"
        )

    def seed(
        self,
        rows: Sequence[Bar],
        as_of: datetime | None = None,
    ) -> None:
        for row in rows:
            if row.get("partial") == "1":
                continue
            if self._is_market_row(row):
                key = (row["instrument_token"], row["timestamp"])
                self._market_rows[key] = row
            elif row.get("option_type") in {"CE", "PE"}:
                self._store_option_row(row)
        for index_name in ("NIFTY", "SENSEX"):
            index_rows = [
                row for row in self._market_rows.values()
                if row.get("index") == index_name
                and row.get("option_type") == "INDEX"
            ]
            for timeframe in self.config.ltf_timeframes:
                seed_as_of = as_of or datetime.max
                bars = resample_fixed_grid(
                    index_rows,
                    INTERVALS[timeframe],
                    seed_as_of,
                )
                if bars:
                    self._last_scanned[(index_name, timeframe)] = bars[-1]["timestamp"]

    def _append_rows(
        self,
        rows: Sequence[Bar],
        timestamp: datetime,
        *,
        include_options: bool,
    ) -> None:
        for row in rows:
            if row.get("partial") == "1":
                continue
            row_time = datetime.fromisoformat(row["timestamp"])
            if row_time.date() != timestamp.date():
                continue
            if self._is_market_row(row):
                key = (row["instrument_token"], row["timestamp"])
                self._market_rows[key] = row
            elif include_options and row.get("option_type") in {"CE", "PE"}:
                self._store_option_row(row)

    def _store_option_row(self, row: Bar) -> None:
        token = row["instrument_token"]
        timestamp = row["timestamp"]
        self._option_rows_by_minute[
            (row.get("index", ""), row.get("option_type", ""), timestamp)
        ][token] = row
        self._option_rows_by_token[token][timestamp] = row

    def _record_suppression(
        self,
        index_name: str,
        timeframe: str,
        timestamp: datetime,
        reason: str,
        rule_code: str = "",
        event_type: str = "SIGNAL_SUPPRESSED",
    ) -> None:
        key = (
            index_name, timeframe, timestamp.date(), reason, rule_code, event_type
        )
        if key in self._logged_suppressions:
            return
        self._logged_suppressions.add(key)
        self.suppressed_events.append({
            "timestamp": timestamp.isoformat(sep=" "),
            "index": index_name,
            "timeframe": timeframe,
            "rule_code": rule_code,
            "reason": reason,
            "event_type": event_type,
        })

    def _option_for_candidate(
        self,
        candidate: HMCandidate,
        timestamp: datetime,
        other_rules: tuple[str, ...] = (),
    ) -> HMSignal | None:
        desired_type = "CE" if candidate.direction == "bullish" else "PE"
        signal_minute = timestamp - timedelta(minutes=1)
        rows_by_token: dict[str, list[Bar]] = defaultdict(list)
        signal_minute_text = signal_minute.isoformat(sep=" ")
        for token, row in self._option_rows_by_minute.get(
            (candidate.index, desired_type, signal_minute_text),
            {},
        ).items():
            try:
                expiry = date.fromisoformat(row.get("expiry", ""))
                strike = float(row.get("strike") or 0)
                premium = float(row.get("close") or 0)
            except ValueError:
                continue
            if (
                expiry >= timestamp.date()
                and premium > 0
                and is_within_spot_range(strike, candidate.close)
            ):
                rows_by_token[token].append(row)
        if not rows_by_token:
            self._record_suppression(
                candidate.index,
                candidate.timeframe,
                timestamp,
                "no eligible completed signal-minute option bar within the existing spot range",
                candidate.rule_code,
            )
            return None
        latest_expiry = {
            token: date.fromisoformat(rows[0]["expiry"])
            for token, rows in rows_by_token.items()
        }
        nearest_expiry = min(latest_expiry.values())
        eligible_tokens = [
            token for token in rows_by_token
            if latest_expiry[token] == nearest_expiry
        ]
        selected_token = min(
            eligible_tokens,
            key=lambda token: (
                abs(float(rows_by_token[token][0]["strike"]) - candidate.close),
                token,
            ),
        )
        entry_bar = rows_by_token[selected_token][0]
        expiry = entry_bar["expiry"]
        tags = candidate.tags + (
            ("EXPIRY_DAY",)
            if date.fromisoformat(expiry) == timestamp.date()
            else ()
        )
        history = tuple(sorted(
            (
                row for row in self._option_rows_by_token[selected_token].values()
                if datetime.fromisoformat(row["timestamp"]).date() == timestamp.date()
                and datetime.fromisoformat(row["timestamp"]) <= signal_minute
            ),
            key=lambda row: row["timestamp"],
        ))
        return HMSignal(
            **{
                **candidate.__dict__,
                "tags": tags,
            },
            option_symbol=entry_bar["symbol"],
            option_type=desired_type,
            expiry=expiry,
            strike=float(entry_bar["strike"]),
            option_bar=entry_bar,
            option_bars=history,
            other_rules=other_rules,
        )

    def scan(self, timestamp: datetime, rows: Sequence[Bar]) -> HMSignal | None:
        self.suppressed_events = []
        self.shadow_candidates = []
        self.latest_frames = {}
        prior_session_counts = []
        for index_name in ("NIFTY", "SENSEX"):
            prior_session_counts.append(len({
                datetime.fromisoformat(row["timestamp"]).date()
                for row in self._market_rows.values()
                if row.get("index") == index_name
                and row.get("option_type") == "INDEX"
                and datetime.fromisoformat(row["timestamp"]).date() < timestamp.date()
            }))
        include_options = any(
            count >= self.config.warmup_sessions
            for count in prior_session_counts
        )
        self._append_rows(
            rows,
            timestamp,
            include_options=include_options,
        )
        market_rows = list(self._market_rows.values())
        index_bars_by_name: dict[str, list[Bar]] = defaultdict(list)
        for row in market_rows:
            if row.get("option_type") == "INDEX":
                index_bars_by_name[row["index"]].append(row)
        valid_candidates: list[HMCandidate] = []
        for index_name in ("NIFTY", "SENSEX"):
            index_rows = sorted(
                index_bars_by_name.get(index_name, []),
                key=lambda row: row["timestamp"],
            )
            if not index_rows:
                continue
            prior_sessions = {
                datetime.fromisoformat(row["timestamp"]).date()
                for row in index_rows
                if datetime.fromisoformat(row["timestamp"]).date() < timestamp.date()
            }
            for timeframe in self.config.ltf_timeframes:
                ltf_bars = resample_fixed_grid(
                    index_rows,
                    INTERVALS[timeframe],
                    timestamp,
                )
                if not ltf_bars:
                    continue
                latest = ltf_bars[-1]
                last_key = (index_name, timeframe)
                if (
                    latest["timestamp"] > timestamp
                    or latest["timestamp"] <= self._last_scanned.get(last_key, datetime.min)
                ):
                    continue
                htf_bars = resample_fixed_grid(
                    index_rows,
                    INTERVALS[self.config.htf_timeframe],
                    timestamp,
                )
                hourly_bars = resample_fixed_grid(
                    index_rows,
                    INTERVALS["1h"],
                    timestamp,
                )
                future_rows = _available_volume_rows(
                    market_rows,
                    index_name,
                    timestamp.date(),
                    timestamp,
                )
                volume_available = any(
                    float(row.get("volume") or 0) > 0
                    for row in future_rows
                )
                warmup_reason = None
                if len(prior_sessions) < self.config.warmup_sessions:
                    warmup_reason = (
                        f"warmup needs {self.config.warmup_sessions} prior sessions; "
                        f"has {len(prior_sessions)}"
                    )
                elif len(ltf_bars) < self.config.bb_width_lookback:
                    warmup_reason = (
                        f"LTF warmup needs {self.config.bb_width_lookback} bars; "
                        f"has {len(ltf_bars)}"
                    )
                elif len(htf_bars) < self.config.htf_warmup_bars:
                    warmup_reason = (
                        f"{self.config.htf_timeframe} warmup needs "
                        f"{self.config.htf_warmup_bars} bars; has {len(htf_bars)}"
                    )
                elif len(hourly_bars) < self.config.hourly_warmup_bars:
                    warmup_reason = (
                        f"hourly warmup needs {self.config.hourly_warmup_bars} "
                        f"bars; has {len(hourly_bars)}"
                    )
                if warmup_reason:
                    self._record_suppression(
                        index_name, timeframe, timestamp, warmup_reason
                    )
                    self._last_scanned[last_key] = latest["timestamp"]
                    continue

                ltf_frames = _build_hm_frames(
                    ltf_bars,
                    self.config,
                    index_rows,
                    future_rows,
                    timestamp,
                )
                htf_frames = _build_hm_frames(
                    htf_bars,
                    self.config,
                    index_rows,
                    future_rows,
                    timestamp,
                )
                hourly_frames = _build_hm_frames(
                    hourly_bars,
                    self.config,
                    index_rows,
                    future_rows,
                    timestamp,
                )
                enriched = _set_higher_states(
                    ltf_frames,
                    htf_frames,
                    hourly_frames,
                    self.config,
                )
                current = enriched[-1]
                self.latest_frames[(index_name, timeframe)] = current
                if current.accumulation_zone:
                    self._record_suppression(
                        index_name,
                        timeframe,
                        timestamp,
                        "ACCUMULATION_ZONE regime tag only; no probability implied",
                        "ACCUMULATION_ZONE",
                        "REGIME_TAG",
                    )
                self._last_scanned[last_key] = latest["timestamp"]
                htf = next(
                    (
                        item for item in reversed(htf_frames)
                        if item.timestamp <= current.timestamp
                    ),
                    None,
                )
                hourly = next(
                    (
                        item for item in reversed(hourly_frames)
                        if item.timestamp <= current.timestamp
                    ),
                    None,
                )
                if htf is None or htf.rsi is None or htf.wma is None:
                    self._record_suppression(
                        index_name, timeframe, timestamp, "HTF indicators are not warmed"
                    )
                    continue
                if hourly is None or hourly.rsi is None or hourly.wma is None:
                    self._record_suppression(
                        index_name, timeframe, timestamp, "hourly indicators are not warmed"
                    )
                    continue

                candidates = _candidate_rules(enriched, timeframe, self.config)
                if current.avwap is None and (
                    current.open_low
                    and current.sma5 is not None
                    and current.rsi is not None
                    and current.wma is not None
                    and current.close > current.sma5
                    and current.rsi > current.wma
                ):
                    self._record_suppression(
                        index_name,
                        timeframe,
                        timestamp,
                        "AVWAP-dependent open-low rule disabled or unavailable",
                        "OPEN_LOW_LONG",
                    )
                if current.avwap is None and (
                    current.open_high
                    and current.sma5 is not None
                    and current.rsi is not None
                    and current.wma is not None
                    and current.close < current.sma5
                    and current.rsi < current.wma
                ):
                    self._record_suppression(
                        index_name,
                        timeframe,
                        timestamp,
                        "AVWAP-dependent open-high rule disabled or unavailable",
                        "OPEN_HIGH_SHORT",
                    )
                in_ud_window = abs(
                    current.timestamp.hour * 60 + current.timestamp.minute
                    - (
                        self.config.ud_jaa_time.hour * 60
                        + self.config.ud_jaa_time.minute
                    )
                ) <= self.config.ud_jaa_window_minutes
                if (
                    timeframe == "10m"
                    and current.vwap is None
                    and in_ud_window
                    and (
                        current.upper_band_touches_recent
                        >= self.config.ud_jaa_touch_count
                        or current.lower_band_touches_recent
                        >= self.config.ud_jaa_touch_count
                    )
                ):
                    self._record_suppression(
                        index_name,
                        timeframe,
                        timestamp,
                        "VWAP-dependent UD_JAA/GIR_JA rule disabled or unavailable",
                        "UD_JAA/GIR_JA",
                    )
                if (
                    self.config.underlying_volume_source == "future"
                    and not volume_available
                ):
                    if timestamp.date() not in self._logged_volume_warning_dates:
                        self._record_suppression(
                            "",
                            "",
                            timestamp,
                            "future volume unavailable; VWAP/AVWAP-dependent rules disabled",
                            "VWAP_DEPENDENT",
                            "DATA_WARNING",
                        )
                        self._logged_volume_warning_dates.add(timestamp.date())
                    for rule, direction, *_ in candidates:
                        if rule in {"OPEN_LOW_LONG", "OPEN_HIGH_SHORT", "UD_JAA", "GIR_JA"}:
                            self._record_suppression(
                                index_name, timeframe, timestamp,
                                "future volume unavailable; VWAP/AVWAP-dependent rule disabled",
                                rule,
                            )
                    candidates = [
                        item for item in candidates
                        if item[0] not in {
                            "OPEN_LOW_LONG", "OPEN_HIGH_SHORT", "UD_JAA", "GIR_JA"
                        }
                    ]
                if current.accumulation_zone:
                    candidates = [
                        (
                            rule,
                            direction,
                            stop,
                            target,
                            tags + ("ACCUMULATION_ZONE",),
                            priority,
                        )
                        for rule, direction, stop, target, tags, priority
                        in candidates
                    ]
                for rule, direction, stop, target, tags, priority in candidates:
                    reason = self._filters(
                        current,
                        direction,
                        hourly,
                        self.config,
                    )
                    if reason:
                        self._record_suppression(
                            index_name, timeframe, timestamp, reason, rule
                        )
                        shadow_signal = self._option_for_candidate(
                            HMCandidate(
                                index=index_name,
                                timeframe=timeframe,
                                timestamp=current.timestamp,
                                direction=direction,
                                rule_code=rule,
                                close=current.close,
                                underlying_stop=stop,
                                target_level=target,
                                tags=tags,
                                frame=current,
                                htf_state=current.htf_state,
                                filters_passed=f"SHADOW_ONLY: {reason}",
                                signal_strength=priority + abs(current.gap or 0),
                            ),
                            current.timestamp,
                        )
                        if shadow_signal is not None:
                            self.shadow_candidates.append((shadow_signal, reason))
                        continue
                    passed, total = self._confluence(
                        current, direction, self.config
                    )
                    if passed < self.config.min_confluence:
                        reason = (
                            f"confluence {passed}/{total} below "
                            f"{self.config.min_confluence}"
                        )
                        self._record_suppression(
                            index_name,
                            timeframe,
                            timestamp,
                            reason,
                            rule,
                        )
                        shadow_signal = self._option_for_candidate(
                            HMCandidate(
                                index=index_name,
                                timeframe=timeframe,
                                timestamp=current.timestamp,
                                direction=direction,
                                rule_code=rule,
                                close=current.close,
                                underlying_stop=stop,
                                target_level=target,
                                tags=tags,
                                frame=current,
                                htf_state=current.htf_state,
                                filters_passed=f"SHADOW_ONLY: {reason}",
                                signal_strength=priority + abs(current.gap or 0),
                            ),
                            current.timestamp,
                        )
                        if shadow_signal is not None:
                            self.shadow_candidates.append((shadow_signal, reason))
                        continue
                    valid_candidates.append(HMCandidate(
                        index=index_name,
                        timeframe=timeframe,
                        timestamp=current.timestamp,
                        direction=direction,
                        rule_code=rule,
                        close=current.close,
                        underlying_stop=stop,
                        target_level=target,
                        tags=tags,
                        frame=current,
                        htf_state=current.htf_state,
                        filters_passed=(
                            f"HTF=PASS;hourly={current.hourly_state};"
                            f"no_short=PASS;confluence={passed}/{total}"
                        ),
                        signal_strength=priority + abs(current.gap or 0),
                    ))

        if not valid_candidates:
            return None
        ordered_candidates = sorted(
            valid_candidates,
            key=lambda item: (-item.signal_strength, item.index, item.timeframe),
        )
        for candidate in ordered_candidates:
            other_rules = tuple(sorted({
                item.rule_code
                for item in ordered_candidates
                if item.timestamp == candidate.timestamp
                and item.rule_code != candidate.rule_code
            }))
            signal = self._option_for_candidate(
                candidate,
                candidate.timestamp,
                other_rules,
            )
            if signal is not None:
                return signal
        return None

    def _filters(
        self,
        frame: HMFrame,
        direction: str,
        hourly: HMFrame,
        config: HMConfig,
    ) -> str | None:
        if frame.htf_state != direction:
            return f"HTF confirmation blocked direction={direction}, state={frame.htf_state}"
        if direction == "bearish" and frame.htf_state == "bullish":
            return "no-short filter: HTF remains bullish"
        if config.hourly_bias_rule == "consistent":
            if hourly and hourly.rsi is not None and hourly.wma is not None:
                state = _hm_state(hourly, config.rsi_midline)
                if state in {"bullish", "bearish"} and state != direction:
                    return f"hourly consistent bias blocks {direction}; hourly={state}"
        elif (
            config.hourly_bias_rule == "literal"
            and hourly.rsi is not None
            and hourly.wma is not None
            and hourly.rsi > hourly.wma
            and direction != "bearish"
        ):
            return "literal hourly rule permits shorts only when RSI>WMA"
        return None

    def _confluence(
        self,
        frame: HMFrame,
        direction: str,
        config: HMConfig,
    ) -> tuple[int, int]:
        sign = 1 if direction == "bullish" else -1
        checks: list[bool] = []
        for level in (frame.vwap, frame.sma5, frame.sma20, frame.avwap):
            if level is not None:
                checks.append((frame.close - level) * sign > 0)
        if frame.rsi is not None and frame.wma is not None:
            checks.append(
                frame.rsi > frame.wma and frame.rsi > config.rsi_midline
                if direction == "bullish"
                else frame.rsi < frame.wma and frame.rsi < config.rsi_midline
            )
        checks.append(frame.htf_state == direction)
        checks.append(not _nearby_static(frame, direction, config))
        return sum(checks), len(checks)


class HilegaPaperTrader:
    EVENT_FIELDS = [
        "timestamp", "event", "index", "timeframe", "symbol", "expiry", "option_type",
        "lots", "price", "stop", "target_1", "target_2", "exit_reason",
        "points_captured", "net_pnl_inr", "gross_pnl_inr", "costs_inr",
        "rule_code", "other_rules", "tags", "filters_passed", "htf_state",
        "exit_profile", "momentum_rule", "hourly_rule", "position_id",
        "shadow_reason", "slippage_per_fill",
    ]

    def __init__(self, config: HMConfig = HMConfig()) -> None:
        self.config = config
        self.position: dict[str, object] | None = None
        self.daily_realized_pnl_inr = 0.0
        self.daily_halted = False
        self.last_skip_reason: str | None = None
        self.last_exit_timestamp: datetime | None = None
        self.events: list[dict[str, str]] = []

    def open(
        self,
        signal: HMSignal,
        *,
        shadow: bool = False,
        shadow_reason: str = "",
    ) -> bool:
        self.last_skip_reason = None
        if self.position is not None:
            self.last_skip_reason = "one open position per method"
            return False
        if not shadow and self.daily_halted:
            self.last_skip_reason = "paper daily-loss limit reached"
            return False
        if not shadow and not _paper_entry_time_allowed(signal.timestamp):
            self.last_skip_reason = "existing paper entry-time filter blocked entry"
            return False
        if (
            self.last_exit_timestamp is not None
            and signal.timestamp <= self.last_exit_timestamp
        ):
            self.last_skip_reason = "signal is not after the previous exit"
            return False
        entry_bar = signal.option_bar
        entry = float(entry_bar["close"])
        option_bars = [
            dict(row) for row in signal.option_bars
            if datetime.fromisoformat(row["timestamp"]) <= signal.timestamp
        ]
        option_frames = analyze_frames(option_bars, "1m") if option_bars else []
        frame = option_frames[-1] if option_frames else None
        stop = None
        if frame is not None and frame.stop_loss is not None:
            proposed = float(frame.stop_loss)
            if 0 < proposed < entry:
                stop = proposed
        if stop is None and len(option_bars) >= self.config.option_atr_period:
            atrs = _atr(option_bars, self.config.option_atr_period)
            last_atr = atrs[-1]
            if last_atr is not None:
                stop = entry - last_atr * self.config.option_stop_atr_mult
        if stop is None or stop <= 0 or stop >= entry:
            self.last_skip_reason = "existing premium risk model has no valid stop"
            return False
        lot_size = LOT_SIZES[signal.index]
        slippage = self._slippage_for_index(signal.index)
        entry_fill = entry + slippage
        planned_risk = (
            entry_fill - max(0.01, stop - slippage)
        ) * self.config.lots * lot_size
        if not shadow and self.config.daily_loss_limit_inr is not None:
            remaining = max(
                0.0,
                self.config.daily_loss_limit_inr + self.daily_realized_pnl_inr,
            )
            if planned_risk > remaining:
                self.last_skip_reason = (
                    f"planned premium stop risk INR {planned_risk:.2f} exceeds "
                    f"daily budget INR {remaining:.2f}"
                )
                return False
        target = (
            entry_fill + (entry_fill - stop) * self.config.target_r_multiple
            if self.config.exit_profile == "fixed_2r"
            else None
        )
        position_id = "|".join((
            signal.timestamp.isoformat(sep=" "),
            signal.index,
            signal.option_symbol,
            signal.rule_code,
            "shadow" if shadow else "paper",
            shadow_reason,
        ))
        self.position = {
            "signal": signal,
            "entry": entry_fill,
            "stop": stop,
            "target": target,
            "shadow": shadow,
            "shadow_reason": shadow_reason,
            "position_id": position_id,
            "lots": self.config.lots,
            "quantity": self.config.lots * lot_size,
            "last_price": entry_fill,
            "last_bar": dict(entry_bar),
            "rule_code": signal.rule_code,
            "tags": "|".join(signal.tags),
            "last_frame": signal.frame,
        }
        self._record(
            signal.timestamp,
            "SHADOW_BUY" if shadow else "PAPER_BUY",
            price=entry_fill,
            stop=stop,
        )
        return True

    def process_bar(self, bar: Bar) -> None:
        position = self.position
        if position is None:
            return
        signal = position["signal"]
        if bar.get("symbol") != signal.option_symbol:
            return
        timestamp = datetime.fromisoformat(bar["timestamp"])
        if timestamp < signal.timestamp:
            return
        available_at = timestamp + timedelta(minutes=1)
        position["last_price"] = float(bar["close"])
        position["last_bar"] = dict(bar)
        stop = float(position["stop"])
        target = position["target"]
        target = float(target) if target is not None else None
        slippage = self._slippage_for_index(signal.index)
        bar_open = float(bar["open"])
        bar_low = float(bar["low"])
        bar_high = float(bar["high"])
        outcome = None
        if bar_open <= stop:
            outcome = ("STOP", min(stop, bar_open) - slippage)
        elif target is not None and bar_open >= target:
            outcome = (
                "TARGET",
                target - slippage,
            )
        elif bar_low <= stop:
            outcome = ("STOP", min(stop, bar_open) - slippage)
        elif target is not None and bar_high >= target:
            outcome = ("TARGET", target - slippage)
        if outcome is not None:
            self._finish(outcome[0], max(0.01, outcome[1]), available_at)
            return
        if available_at.time() >= self.config.exit_time:
            self._finish(
                "TIME_EXIT",
                max(0.01, float(bar["close"]) - slippage),
                available_at,
            )

    def process_underlying_frame(
        self,
        frame: HMFrame,
        option_bar: Bar | None,
    ) -> None:
        position = self.position
        if position is None:
            return
        signal = position["signal"]
        if frame.timestamp.date() != signal.timestamp.date():
            return
        if option_bar is None:
            return
        if (
            self.config.exit_profile != "fixed_2r"
            and signal.underlying_stop is not None
            and (
                frame.close <= signal.underlying_stop
                if signal.direction == "bullish"
                else frame.close >= signal.underlying_stop
            )
        ):
            self._finish(
                "UNDERLYING_RULE_STOP",
                max(
                    0.01,
                    float(option_bar["close"])
                    - self._slippage_for_index(signal.index),
                ),
                frame.timestamp,
            )
            return
        if (
            self.config.exit_profile != "fixed_2r"
            and signal.target_level is not None
            and (
                frame.high >= signal.target_level
                if signal.direction == "bullish"
                else frame.low <= signal.target_level
            )
        ):
            self._finish(
                "UNDERLYING_TARGET",
                max(
                    0.01,
                    float(option_bar["close"])
                    - self._slippage_for_index(signal.index),
                ),
                frame.timestamp,
            )
            return
        current_direction = signal.direction
        exit_reason = (
            self._underlying_exit_reason(
                frame,
                position.get("last_frame"),
                current_direction,
            )
            if self.config.exit_profile != "fixed_2r"
            else None
        )
        position["last_frame"] = frame
        if exit_reason is None:
            return
        price = float(option_bar["close"])
        self._finish(
            exit_reason,
            max(0.01, price - self._slippage_for_index(signal.index)),
            frame.timestamp,
        )

    def _underlying_exit_reason(
        self,
        frame: HMFrame,
        previous: object,
        direction: str,
    ) -> str | None:
        long = direction == "bullish"
        if frame.sma5 is None or frame.sma20 is None:
            return None
        rsi_cross_against = (
            frame.rsi_crossed_50_down if long else frame.rsi_crossed_50_up
        )
        if self.config.momentum_decay_rule == "rsi_below_ema3":
            momentum_decay = (
                frame.rsi is not None and frame.ema is not None
                and (frame.rsi < frame.ema if long else frame.rsi > frame.ema)
            )
        else:
            momentum_decay = (
                frame.rsi is not None and frame.ema is not None
                and (frame.ema < frame.rsi if long else frame.ema > frame.rsi)
            )
        if self.config.exit_profile == "trend_hold_sma20":
            prior_gap = previous.gap if isinstance(previous, HMFrame) else None
            gap_fell = (
                frame.gap is not None and prior_gap is not None
                and (frame.gap < prior_gap if long else frame.gap > prior_gap)
            )
            beyond_sma20 = frame.close < frame.sma20 if long else frame.close > frame.sma20
            if beyond_sma20:
                return "UNDERLYING_SMA20"
            if gap_fell:
                return "MOMENTUM_GAP_SHRINK"
            return None
        if rsi_cross_against:
            return "RSI_50_CROSS"
        steep_move = frame.steep_rsi_drop if long else frame.steep_rsi_rise
        if steep_move:
            return "STEEP_RSI_MOVE"
        if momentum_decay:
            return "MOMENTUM_DECAY"
        crosses_sma5 = (
            frame.close < frame.sma5
            if long
            else frame.close > frame.sma5
        )
        if crosses_sma5:
            near_all = (
                frame.atr is not None
                and abs(frame.close - frame.sma5)
                <= frame.atr * self.config.final_stop_near_atr
                and frame.rsi is not None
                and abs(frame.rsi - self.config.rsi_midline)
                <= self.config.final_stop_rsi_distance
                and frame.gap is not None
                and abs(frame.gap) <= self.config.final_stop_gap
            )
            if near_all and (
                frame.close < frame.sma20
                if long
                else frame.close > frame.sma20
            ):
                return "FINAL_SMA20_STOP"
            if not near_all:
                return "SMA5_CLOSE"
        return None

    def _slippage_for_index(self, index: str) -> float:
        multiplier = (
            self.config.sensex_slippage_multiplier if index == "SENSEX" else 1.0
        )
        return self.config.slippage_points_per_fill * multiplier

    def close_at_session_end(self, timestamp: datetime | None = None) -> None:
        if self.position is None:
            return
        position = self.position
        last_bar = position["last_bar"]
        close = float(last_bar["close"])
        last_timestamp = datetime.fromisoformat(last_bar["timestamp"])
        self._finish(
            "SESSION_CLOSE",
            max(0.01, close - self._slippage_for_index(position["signal"].index)),
            timestamp or last_timestamp,
        )

    def close_at_deadline(self, timestamp: datetime) -> None:
        if self.position is None or timestamp.time() < self.config.exit_time:
            return
        last_price = float(self.position["last_price"])
        self._finish(
            "TIME_EXIT",
            max(
                0.01,
                last_price
                - self._slippage_for_index(self.position["signal"].index),
            ),
            timestamp,
        )

    def record_suppression(self, event: Mapping[str, str]) -> None:
        self.events.append({
            "timestamp": event.get("timestamp", ""),
            "event": event.get("event_type", "SIGNAL_SUPPRESSED"),
            "index": event.get("index", ""),
            "timeframe": event.get("timeframe", ""),
            "symbol": "",
            "expiry": "",
            "option_type": "",
            "lots": "",
            "price": "",
            "stop": "",
            "target_1": "",
            "target_2": "",
            "exit_reason": event.get("reason", ""),
            "points_captured": "",
            "net_pnl_inr": "",
            "gross_pnl_inr": "",
            "costs_inr": "",
            "rule_code": event.get("rule_code", ""),
            "other_rules": event.get("other_rules", ""),
            "tags": event.get("tags", ""),
            "filters_passed": event.get("filters_passed", ""),
            "htf_state": event.get("htf_state", ""),
            "exit_profile": self.config.exit_profile,
            "momentum_rule": self.config.momentum_decay_rule,
            "hourly_rule": self.config.hourly_bias_rule,
            "position_id": "",
            "shadow_reason": event.get("shadow_reason", ""),
            "slippage_per_fill": "",
        })

    def record_entry_suppression(self, signal: HMSignal, reason: str) -> None:
        self.record_suppression({
            "timestamp": signal.timestamp.isoformat(sep=" "),
            "index": signal.index,
            "timeframe": signal.timeframe,
            "rule_code": signal.rule_code,
            "reason": reason,
            "filters_passed": signal.filters_passed,
            "htf_state": signal.htf_state,
        })

    def drain_events(self) -> list[dict[str, str]]:
        result, self.events = self.events, []
        return result

    def _record(
        self,
        timestamp: datetime,
        event: str,
        *,
        price: float,
        stop: float,
        exit_reason: str = "",
        points: float | None = None,
        pnl_inr: float | None = None,
        gross_pnl_inr: float | None = None,
        costs_inr: float | None = None,
    ) -> None:
        position = self.position
        if position is None:
            raise RuntimeError("Cannot record an event without a position")
        signal = position["signal"]
        self.events.append({
            "timestamp": timestamp.isoformat(sep=" "),
            "event": event,
            "index": signal.index,
            "timeframe": signal.timeframe,
            "symbol": signal.option_symbol,
            "expiry": signal.expiry,
            "option_type": signal.option_type,
            "lots": str(position["lots"]),
            "price": f"{price:.2f}",
            "stop": f"{stop:.2f}",
            "target_1": (
                "" if position["target"] is None
                else f"{float(position['target']):.2f}"
            ),
            "target_2": (
                "" if position["target"] is None
                else f"{float(position['target']):.2f}"
            ),
            "exit_reason": exit_reason,
            "points_captured": "" if points is None else f"{points:.2f}",
            "net_pnl_inr": "" if pnl_inr is None else f"{pnl_inr:.2f}",
            "gross_pnl_inr": (
                "" if gross_pnl_inr is None else f"{gross_pnl_inr:.2f}"
            ),
            "costs_inr": "" if costs_inr is None else f"{costs_inr:.2f}",
            "rule_code": signal.rule_code,
            "other_rules": "|".join(signal.other_rules),
            "tags": "|".join(signal.tags),
            "filters_passed": signal.filters_passed,
            "htf_state": signal.htf_state,
            "exit_profile": self.config.exit_profile,
            "momentum_rule": self.config.momentum_decay_rule,
            "hourly_rule": self.config.hourly_bias_rule,
            "position_id": str(position["position_id"]),
            "shadow_reason": str(position["shadow_reason"]),
            "slippage_per_fill": f"{self._slippage_for_index(signal.index):.2f}",
        })

    def _finish(self, reason: str, exit_price: float, timestamp: datetime) -> None:
        position = self.position
        if position is None:
            raise RuntimeError("Cannot close a position that is not open")
        signal = position["signal"]
        entry = float(position["entry"])
        points = exit_price - entry
        quantity = int(position["quantity"])
        gross = points * quantity
        costs = _estimate_hm_fees(
            signal.index,
            entry,
            exit_price,
            quantity,
        )
        net = round(gross - costs, 2)
        self._record(
            timestamp,
            "SHADOW_SELL" if position["shadow"] else "PAPER_SELL",
            price=exit_price,
            stop=float(position["stop"]),
            exit_reason=reason,
            points=points,
            pnl_inr=net,
            gross_pnl_inr=gross,
            costs_inr=costs,
        )
        self.last_exit_timestamp = timestamp
        self.daily_realized_pnl_inr += net
        if (
            self.config.daily_loss_limit_inr is not None
            and self.daily_realized_pnl_inr <= -self.config.daily_loss_limit_inr
        ):
            self.daily_halted = True
        self.position = None


def _estimate_hm_fees(
    index_name: str,
    entry: float,
    exit_price: float,
    quantity: int,
) -> float:
    turnover = (entry + exit_price) * quantity
    brokerage = 40.0
    stt = exit_price * quantity * 0.0015
    exchange_rate = {"NIFTY": 0.0003553, "SENSEX": 0.000325}[index_name]
    exchange = turnover * exchange_rate
    sebi = turnover * 0.000001
    stamp = entry * quantity * 0.00003
    gst = 0.18 * (brokerage + exchange + sebi)
    return round(brokerage + stt + exchange + sebi + stamp + gst, 2)
