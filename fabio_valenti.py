"""Paper-only Fabio Valentini AMT/order-flow approximation.

This module deliberately does not contain live broker order code. Fabio Valentini's
original method is discretionary and depends on footprint/DOM/MBO data that Kite does
not provide. Order-flow, GEX and pressure fields are estimated proxies, never presented
as observed aggressor, dealer or market-maker data.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, time, timedelta
from math import isfinite
from typing import Iterable, Mapping, Sequence

from india_market_rules import DEFAULT_INDIA_SESSION, IndiaSessionConfig

Bar = Mapping[str, object]


@dataclass(frozen=True)
class FabioConfig:
    future_bin_nifty: float = 1.0
    future_bin_sensex: float = 2.0
    profile_smoothing_bins: int = 3
    value_area_pct: float = 0.70
    balance_overlap_pct: float = 0.70
    out_balance_close_count: int = 2
    out_balance_minutes: int = 60
    range_expansion_atr: float = 1.5
    cvd_z_threshold: float = 1.0
    volume_z_threshold: float = 1.0
    poc_crosses_for_balance: int = 3
    bubble_abs_lots: float = 30.0
    bubble_rolling_minutes: int = 20
    lvn_smoothing: float = 0.25
    lvn_width_bins: int = 2
    lvn_reaction_bins: int = 1
    bubble_window_minutes: int = 5
    target_min_r: float = 1.0
    inside_buffer_points: float = 5.0
    break_even_expansion_atr: float = 0.5
    consolidation_bars: int = 3
    exhaustion_bars: int = 3
    gex_enabled: bool = True
    gex_r_multiple: float = 5.0
    target_mode: str = "poc_full_exit"
    vwap_filter_enabled: bool = False
    orb_enabled: bool = False
    orb_minutes: int = 30
    triple_a_enabled: bool = False
    atr_trailing_enabled: bool = False
    hybrid_scalper_enabled: bool = False
    pine_adapted_enabled: bool = False
    india_vix_threshold: float = 15.0
    atr_trail_activation_multiple: float = 1.5
    atr_trail_offset_multiple: float = 0.5
    risk_pct: float = 0.25
    fixed_risk_inr: float | None = None
    max_lots: int = 2
    min_stop_to_spread_ratio: float = 4.0
    max_spread_abs: float = 20.0
    max_spread_pct: float = 0.10
    min_bid_ask_qty_lots: int = 1
    snapshot_fresh_seconds: float = 3.0
    max_trades_day: int | None = None
    daily_loss_limit_inr: float | None = 1000.0
    consecutive_loss_pause: int = 2
    split_entry_enabled: bool = False
    allow_expiry_day: bool = True
    option_delta_min: float = 0.50
    option_delta_max: float = 0.65
    option_premium_min: float = 30.0
    option_premium_max: float = 1500.0
    session: IndiaSessionConfig = DEFAULT_INDIA_SESSION
    available_cash_inr: float | None = None
    brokerage_per_order_inr: float | None = None
    exchange_charge_rate: float | None = None
    nse_option_exchange_charge_rate: float | None = None
    bse_option_exchange_charge_rate: float | None = None
    gst_rate: float | None = None
    sebi_charge_rate: float | None = None
    stamp_duty_rate: float | None = None
    option_sell_stt_rate: float = 0.0015
    option_exercise_stt_rate: float = 0.0015
    futures_sell_stt_rate: float = 0.0005
    slippage_points: float = 0.05
    sensex_slippage_multiplier: float = 2.0

    def __post_init__(self) -> None:
        if self.target_mode not in {"poc_full_exit", "uncapped_trail", "gex_zone"}:
            raise ValueError("unsupported target_mode")
        if self.india_vix_threshold < 0:
            raise ValueError("India VIX threshold cannot be negative")
        if not 0.25 <= self.risk_pct <= 0.5:
            raise ValueError("risk_pct must be between 0.25 and 0.5")
        if self.max_lots < 1:
            raise ValueError("max_lots must be positive")
        if self.max_trades_day is not None and self.max_trades_day < 1:
            raise ValueError("max_trades_day must be positive when set")
        if self.orb_minutes < 1:
            raise ValueError("orb_minutes must be positive")
        if (
            self.atr_trail_activation_multiple < 0
            or self.atr_trail_offset_multiple < 0
        ):
            raise ValueError("ATR trailing multiples must be non-negative")
        if self.profile_smoothing_bins < 1 or self.lvn_width_bins < 1:
            raise ValueError("profile smoothing and LVN width must be positive")
        if not 0 < self.value_area_pct <= 1:
            raise ValueError("value_area_pct must be in (0, 1]")
        for field_name in (
            "available_cash_inr",
            "brokerage_per_order_inr",
            "exchange_charge_rate",
            "nse_option_exchange_charge_rate",
            "bse_option_exchange_charge_rate",
            "gst_rate",
            "sebi_charge_rate",
            "stamp_duty_rate",
        ):
            value = getattr(self, field_name)
            if value is not None and (not isfinite(value) or value < 0):
                raise ValueError(f"{field_name} must be finite and non-negative")


@dataclass(frozen=True)
class VolumeProfile:
    poc: float
    vah: float
    val: float
    volumes: Mapping[float, float]


@dataclass(frozen=True)
class FabioCandidate:
    timestamp: datetime
    index: str
    setup: str
    state: str
    direction: str
    zone_low: float
    zone_high: float
    bubble_size: float
    cvd_state: str
    obi: float
    spread: float
    stop: float
    target: float
    target_r: float
    model_delta: float
    gex_features: Mapping[str, object]
    data_quality_flags: tuple[str, ...]


def _as_float(value: object) -> float | None:
    try:
        number = float(value)
        return number if isfinite(number) else None
    except (TypeError, ValueError):
        return None


def atr(bars: Sequence[Bar], period: int = 14) -> float | None:
    normalized = []
    previous_close = None
    for bar in bars:
        high = _as_float(bar.get("high"))
        low = _as_float(bar.get("low"))
        close = _as_float(bar.get("close"))
        if high is None or low is None or close is None:
            continue
        true_range = high - low
        if previous_close is not None:
            true_range = max(true_range, abs(high - previous_close), abs(low - previous_close))
        normalized.append(true_range)
        previous_close = close
    if len(normalized) < period:
        return None
    return sum(normalized[-period:]) / period


def calculate_session_vwap(bars: Sequence[Bar]) -> float | None:
    weighted_price = 0.0
    total_volume = 0.0
    for bar in bars:
        high = _as_float(bar.get("high"))
        low = _as_float(bar.get("low"))
        close = _as_float(bar.get("close"))
        volume = _as_float(bar.get("volume"))
        if (
            high is None or low is None or close is None
            or volume is None or volume <= 0
        ):
            continue
        weighted_price += ((high + low + close) / 3) * volume
        total_volume += volume
    if total_volume <= 0:
        return None
    return weighted_price / total_volume


def _ema_values(values: Sequence[float], period: int) -> list[float]:
    if period < 1:
        raise ValueError("EMA period must be positive")
    if not values:
        return []
    multiplier = 2 / (period + 1)
    result = [values[0]]
    for value in values[1:]:
        result.append((value - result[-1]) * multiplier + result[-1])
    return result


def _wilder_rsi_values(
    closes: Sequence[float],
    period: int = 14,
) -> list[float | None]:
    if period < 1:
        raise ValueError("RSI period must be positive")
    result: list[float | None] = [None] * len(closes)
    if len(closes) <= period:
        return result

    changes = [
        closes[index] - closes[index - 1]
        for index in range(1, len(closes))
    ]
    average_gain = sum(max(change, 0.0) for change in changes[:period]) / period
    average_loss = sum(max(-change, 0.0) for change in changes[:period]) / period

    def rsi_value(gain: float, loss: float) -> float:
        if loss == 0:
            return 100.0 if gain > 0 else 50.0
        return 100.0 - 100.0 / (1.0 + gain / loss)

    result[period] = rsi_value(average_gain, average_loss)
    for index in range(period + 1, len(closes)):
        change = changes[index - 1]
        average_gain = (
            average_gain * (period - 1) + max(change, 0.0)
        ) / period
        average_loss = (
            average_loss * (period - 1) + max(-change, 0.0)
        ) / period
        result[index] = rsi_value(average_gain, average_loss)
    return result


def _weighted_moving_average(values: Sequence[float], period: int) -> list[float | None]:
    if period < 1:
        raise ValueError("WMA period must be positive")
    result: list[float | None] = [None] * len(values)
    weight_total = period * (period + 1) / 2
    for index in range(period - 1, len(values)):
        window = values[index - period + 1:index + 1]
        result[index] = sum(
            value * (weight_index + 1)
            for weight_index, value in enumerate(window)
        ) / weight_total
    return result


def _stochastic_rsi(values: Sequence[float], rsi_period: int = 14,
                    stochastic_period: int = 14,
                    smooth_k: int = 3,
                    smooth_d: int = 3) -> tuple[list[float | None], list[float | None]]:
    rsi_values = _wilder_rsi_values(list(values), rsi_period)
    stochastic: list[float | None] = [None] * len(values)
    for index in range(stochastic_period - 1, len(values)):
        window = [
            value
            for value in rsi_values[index - stochastic_period + 1:index + 1]
            if value is not None
        ]
        if len(window) != stochastic_period:
            continue
        lowest = min(window)
        highest = max(window)
        if highest > lowest and rsi_values[index] is not None:
            stochastic[index] = (
                (float(rsi_values[index]) - lowest) / (highest - lowest) * 100
            )

    raw_k: list[float | None] = [None] * len(values)
    for index in range(smooth_k - 1, len(values)):
        window = stochastic[index - smooth_k + 1:index + 1]
        if all(value is not None for value in window):
            raw_k[index] = sum(float(value) for value in window) / smooth_k

    d_values: list[float | None] = [None] * len(values)
    for index in range(smooth_k + smooth_d - 2, len(values)):
        window = raw_k[index - smooth_d + 1:index + 1]
        if all(value is not None for value in window):
            d_values[index] = sum(float(value) for value in window) / smooth_d
    return raw_k, d_values


def _brooks_confirmation(
    bars: Sequence[Bar],
    direction: str,
) -> str | None:
    if direction not in {"long", "short"} or len(bars) < 2:
        return None

    highs = [float(bar["high"]) for bar in bars]
    lows = [float(bar["low"]) for bar in bars]
    pullback_extreme: float | None = None
    previous_pullback_extreme: float | None = None
    count = 0

    for index in range(1, len(bars)):
        if direction == "long":
            if lows[index] < lows[index - 1]:
                pullback_extreme = (
                    lows[index]
                    if pullback_extreme is None
                    else min(pullback_extreme, lows[index])
                )
            resumed = highs[index] > highs[index - 1]
            improved_pullback = (
                previous_pullback_extreme is None
                or (
                    pullback_extreme is not None
                    and pullback_extreme > previous_pullback_extreme
                )
            )
            label = "H"
        else:
            if highs[index] > highs[index - 1]:
                pullback_extreme = (
                    highs[index]
                    if pullback_extreme is None
                    else max(pullback_extreme, highs[index])
                )
            resumed = lows[index] < lows[index - 1]
            improved_pullback = (
                previous_pullback_extreme is None
                or (
                    pullback_extreme is not None
                    and pullback_extreme < previous_pullback_extreme
                )
            )
            label = "L"

        if resumed and pullback_extreme is not None:
            count = 1 if improved_pullback else count + 1
            previous_pullback_extreme = pullback_extreme
            pullback_extreme = None
            if index == len(bars) - 1 and count in {1, 2}:
                return f"{label}{count}"

    if len(bars) < 4:
        return None

    signal = bars[-1]
    parent_high, parent_low = highs[-4], lows[-4]
    middle_high, middle_low = highs[-3], lows[-3]
    inside_high, inside_low = highs[-2], lows[-2]
    middle_inside = middle_high <= parent_high and middle_low >= parent_low
    inside_inside = inside_high <= middle_high and inside_low >= middle_low
    middle_outside = (
        middle_high >= parent_high
        and middle_low <= parent_low
        and (middle_high > parent_high or middle_low < parent_low)
    )
    signal_close = float(signal["close"])

    if direction == "long":
        if middle_inside and inside_inside and signal_close > parent_high:
            return "II_BREAKOUT"
        if middle_outside and inside_inside and signal_close > middle_high:
            return "IOI_BREAKOUT"
    else:
        if middle_inside and inside_inside and signal_close < parent_low:
            return "II_BREAKOUT"
        if middle_outside and inside_inside and signal_close < middle_low:
            return "IOI_BREAKOUT"
    return None


def hybrid_scalper_candidate(
    bars: Sequence[Bar],
    index_name: str,
    session_open: time = time(9, 15),
    opening_range_minutes: int = 15,
    entry_end: time = time(15, 20),
    pivot_length: int = 3,
    body_threshold: float = 0.55,
    close_location: float = 0.75,
    atr_period: int = 14,
    max_stop_atr: float = 2.0,
    reward_risk: float = 1.5,
    diagnostics: dict[str, object] | None = None,
) -> FabioCandidate | None:
    """Create a spot-price candidate using RSI, the EMA cloud, and price action."""
    if (
        opening_range_minutes < 1
        or pivot_length < 1
        or atr_period < 1
        or max_stop_atr <= 0
        or reward_risk <= 0
        or not 0 < body_threshold <= 1
        or not 0.5 <= close_location <= 1
        or not bars
    ):
        return None

    ordered = sorted(
        (
            bar for bar in bars
            if isinstance(bar.get("timestamp"), datetime)
        ),
        key=lambda bar: bar["timestamp"],
    )
    if len(ordered) < max(atr_period, pivot_length * 2 + 1, 21):
        return None

    current = ordered[-1]
    timestamp = current["timestamp"]
    session_date = timestamp.date()
    session_start = datetime.combine(session_date, session_open)
    range_end = session_start + timedelta(minutes=opening_range_minutes)
    if not range_end.time() <= timestamp.time() < entry_end:
        return None

    current_session = [
        bar for bar in ordered
        if bar["timestamp"].date() == session_date
        and session_start < bar["timestamp"] <= timestamp
    ]
    opening_bars = [
        bar for bar in current_session
        if bar["timestamp"] <= range_end
    ]
    expected_opening_timestamps = [
        session_start + timedelta(minutes=minute)
        for minute in range(1, opening_range_minutes + 1)
    ]
    if (
        [bar["timestamp"] for bar in opening_bars]
        != expected_opening_timestamps
        or current["timestamp"] <= range_end
    ):
        return None

    closes = [_as_float(bar.get("close")) for bar in ordered]
    highs = [_as_float(bar.get("high")) for bar in ordered]
    lows = [_as_float(bar.get("low")) for bar in ordered]
    opens = [_as_float(bar.get("open")) for bar in ordered]
    if any(
        value is None
        for values in (closes, highs, lows, opens)
        for value in values
    ):
        return None
    close_values = [float(value) for value in closes if value is not None]
    high_values = [float(value) for value in highs if value is not None]
    low_values = [float(value) for value in lows if value is not None]
    open_values = [float(value) for value in opens if value is not None]
    current_close = close_values[-1]
    current_high = high_values[-1]
    current_low = low_values[-1]
    current_open = open_values[-1]

    fast_emas = _ema_values(close_values, 9)
    slow_emas = _ema_values(close_values, 20)
    fast_ema = fast_emas[-1]
    slow_ema = slow_emas[-1]
    cloud_top = max(fast_ema, slow_ema)
    cloud_bottom = min(fast_ema, slow_ema)
    previous_cloud_top = max(fast_emas[-2], slow_emas[-2])
    previous_cloud_bottom = min(fast_emas[-2], slow_emas[-2])
    rsi = _wilder_rsi_values(close_values)[-1]
    if rsi is None:
        if diagnostics is not None:
            diagnostics["result"] = "RSI_UNAVAILABLE"
        return None
    cloud_bull = fast_ema > slow_ema
    cloud_bear = fast_ema < slow_ema
    previous_close = close_values[-2]
    long_cloud_entry = (
        current_close > cloud_top
        and (previous_close <= previous_cloud_top or current_low <= cloud_top)
    )
    short_cloud_entry = (
        current_close < cloud_bottom
        and (
            previous_close >= previous_cloud_bottom
            or current_high >= cloud_bottom
        )
    )

    confirmed_end = len(ordered) - pivot_length
    session_first_index = len(ordered) - len(current_session)
    pivot_highs = []
    pivot_lows = []
    for pivot_index in range(
        max(pivot_length, session_first_index),
        confirmed_end,
    ):
        left = range(pivot_index - pivot_length, pivot_index)
        right = range(pivot_index + 1, pivot_index + pivot_length + 1)
        if all(
            high_values[pivot_index] > high_values[index]
            for index in (*left, *right)
        ):
            pivot_highs.append(high_values[pivot_index])
        if all(
            low_values[pivot_index] < low_values[index]
            for index in (*left, *right)
        ):
            pivot_lows.append(low_values[pivot_index])
    structure_bull = len(pivot_highs) >= 2 and len(pivot_lows) >= 2 and (
        pivot_highs[-1] > pivot_highs[-2]
        and pivot_lows[-1] > pivot_lows[-2]
    )
    structure_bear = len(pivot_highs) >= 2 and len(pivot_lows) >= 2 and (
        pivot_highs[-1] < pivot_highs[-2]
        and pivot_lows[-1] < pivot_lows[-2]
    )

    candle_range = current_high - current_low
    if candle_range <= 0:
        return None
    body_ratio = abs(current_close - current_open) / candle_range
    close_position = (current_close - current_low) / candle_range
    bull_signal_bar = (
        current_close > current_open
        and body_ratio >= body_threshold
        and close_position >= close_location
    )
    bear_signal_bar = (
        current_close < current_open
        and body_ratio >= body_threshold
        and close_position <= 1 - close_location
    )
    bull_rejection = (
        min(current_open, current_close) - current_low
    ) / candle_range >= 0.40
    bear_rejection = (
        current_high - max(current_open, current_close)
    ) / candle_range >= 0.40

    opening_high = max(float(bar["high"]) for bar in opening_bars)
    opening_low = min(float(bar["low"]) for bar in opening_bars)
    prior_session_bars = [
        bar for bar in current_session
        if bar["timestamp"] < timestamp
    ]
    broke_above = any(float(bar["close"]) > opening_high for bar in prior_session_bars)
    broke_below = any(float(bar["close"]) < opening_low for bar in prior_session_bars)
    long_break_retest = (
        current_close > opening_high
        and (
            previous_close <= opening_high
            or (
                previous_close > opening_high
                and broke_above
                and current_low <= opening_high
            )
        )
        and bull_signal_bar
    )
    short_break_retest = (
        current_close < opening_low
        and (
            previous_close >= opening_low
            or (
                previous_close < opening_low
                and broke_below
                and current_high >= opening_low
            )
        )
        and bear_signal_bar
    )
    failed_bull_auction = (
        current_high > opening_high
        and current_close < opening_high
        and (bear_signal_bar or bear_rejection)
    )
    failed_bear_auction = (
        current_low < opening_low
        and current_close > opening_low
        and (bull_signal_bar or bull_rejection)
    )

    long_setup = (
        (failed_bear_auction, "FAILED_BREAKOUT")
        if failed_bear_auction
        else (long_break_retest, "ORB_RETEST")
    )
    short_setup = (
        (failed_bull_auction, "FAILED_BREAKOUT")
        if failed_bull_auction
        else (short_break_retest, "ORB_RETEST")
    )
    long_brooks_confirmation = _brooks_confirmation(current_session, "long")
    short_brooks_confirmation = _brooks_confirmation(current_session, "short")
    if diagnostics is not None:
        diagnostics.update({
            "ema9_20_cloud": (
                "BULLISH" if cloud_bull
                else "BEARISH" if cloud_bear
                else "FLAT"
            ),
            "rsi14": round(rsi, 2),
            "structure": (
                "BULLISH" if structure_bull
                else "BEARISH" if structure_bear
                else "MIXED"
            ),
            "brooks_long": long_brooks_confirmation or "NONE",
            "brooks_short": short_brooks_confirmation or "NONE",
            "orb_long": long_setup[1] if long_setup[0] else "NONE",
            "orb_short": short_setup[1] if short_setup[0] else "NONE",
            "cloud_entry_long": long_cloud_entry,
            "cloud_entry_short": short_cloud_entry,
        })

    if (
        long_setup[0]
        and cloud_bull
        and rsi > 50
        and long_cloud_entry
    ):
        direction = "long"
        setup_name = long_setup[1]
        brooks_confirmation = long_brooks_confirmation
        swing = pivot_lows[-1] if pivot_lows else current_low
        stop = min(swing, current_low) if swing < current_close else current_low
    elif (
        short_setup[0]
        and cloud_bear
        and rsi < 50
        and short_cloud_entry
    ):
        direction = "short"
        setup_name = short_setup[1]
        brooks_confirmation = short_brooks_confirmation
        swing = pivot_highs[-1] if pivot_highs else current_high
        stop = max(swing, current_high) if swing > current_close else current_high
    else:
        if diagnostics is not None:
            has_price_action = long_setup[0] or short_setup[0]
            if has_price_action and not (
                (cloud_bull and rsi > 50 and long_cloud_entry)
                or (cloud_bear and rsi < 50 and short_cloud_entry)
            ):
                diagnostics["result"] = "RSI_CLOUD_NOT_ALIGNED"
            else:
                diagnostics["result"] = "NO_ALIGNED_SETUP"
        return None

    atr_value = atr(ordered, atr_period)
    if atr_value is None or atr_value <= 0:
        if diagnostics is not None:
            diagnostics["result"] = "ATR_UNAVAILABLE"
        return None
    risk = current_close - stop if direction == "long" else stop - current_close
    if risk <= 0 or risk > atr_value * max_stop_atr:
        if diagnostics is not None:
            diagnostics["result"] = "STOP_RISK_INVALID"
        return None
    if diagnostics is not None:
        diagnostics["result"] = f"CANDIDATE_{direction.upper()}"
    target = (
        current_close + risk * reward_risk
        if direction == "long"
        else current_close - risk * reward_risk
    )
    return build_candidate(
        timestamp=timestamp,
        index_name=index_name,
        setup=f"HYBRID_{setup_name}",
        state="BULL_TREND" if direction == "long" else "BEAR_TREND",
        direction=direction,
        zone_low=current_close,
        zone_high=current_close,
        bubble_size=0.0,
        cvd_state="not_used",
        obi=0.0,
        spread=0.0,
        stop=stop,
        target=target,
        model_delta=0.55,
        data_quality_flags=(
            "NIFTY_SPOT_SIGNAL",
            "OPENING_RANGE_15M",
            "EMA_CLOUD_9_20_1M",
            "RSI14_1M_DIRECTIONAL_FILTER",
            "ATR14_1M_RISK",
            (
                "SWING_STRUCTURE_LOG_ONLY_BULLISH"
                if structure_bull
                else "SWING_STRUCTURE_LOG_ONLY_BEARISH"
                if structure_bear
                else "SWING_STRUCTURE_LOG_ONLY_MIXED"
            ),
            (
                f"AL_BROOKS_{brooks_confirmation}_LOG_ONLY"
                if brooks_confirmation
                else "AL_BROOKS_NO_CONFIRMATION_LOG_ONLY"
            ),
            "ESTIMATED_DELTA_REMOVED",
        ),
    )


def pine_adapted_candidate(
    bars: Sequence[Bar],
    breadth_bars: Sequence[Bar],
    index_name: str,
    session_open: time = time(9, 15),
    entry_end: time = time(15, 20),
    india_vix: float | None = None,
    india_vix_threshold: float = 15.0,
    vix_expected_range_low: float | None = None,
    vix_expected_range_high: float | None = None,
    atr_period: int = 14,
    reward_risk: float = 1.5,
    divergence_enabled: bool = True,
    diagnostics: dict[str, object] | None = None,
) -> FabioCandidate | None:
    """Pine-style EMA/RSI/VIX trend candidate adapted to an India options paper run."""
    ordered = sorted(
        (bar for bar in bars if isinstance(bar.get("timestamp"), datetime)),
        key=lambda bar: bar["timestamp"],
    )
    breadth = sorted(
        (
            bar for bar in breadth_bars
            if isinstance(bar.get("timestamp"), datetime)
        ),
        key=lambda bar: bar["timestamp"],
    )
    if len(ordered) < 102 or len(breadth) < 102:
        if diagnostics is not None:
            diagnostics["result"] = "INSUFFICIENT_PINE_CONTEXT"
        return None

    timestamp = ordered[-1]["timestamp"]
    session_start = datetime.combine(timestamp.date(), session_open)
    if timestamp.time() < session_start.time() or timestamp.time() >= entry_end:
        if diagnostics is not None:
            diagnostics["result"] = "OUTSIDE_ENTRY_WINDOW"
        return None

    closes = [_as_float(bar.get("close")) for bar in ordered]
    highs = [_as_float(bar.get("high")) for bar in ordered]
    lows = [_as_float(bar.get("low")) for bar in ordered]
    opens = [_as_float(bar.get("open")) for bar in ordered]
    if any(value is None for value in closes + highs + lows + opens):
        return None
    if india_vix is None and diagnostics is not None:
        diagnostics["india_vix"] = "UNAVAILABLE"
    close_values = [float(value) for value in closes]
    high_values = [float(value) for value in highs]
    low_values = [float(value) for value in lows]
    open_values = [float(value) for value in opens]
    if india_vix is not None and india_vix < india_vix_threshold:
        if diagnostics is not None:
            diagnostics["result"] = "INDIA_VIX_BELOW_THRESHOLD"
        return None
    if (
        india_vix is not None
        and vix_expected_range_low is not None
        and vix_expected_range_high is not None
        and not vix_expected_range_low <= close_values[-1] <= vix_expected_range_high
    ):
        if diagnostics is not None:
            diagnostics["result"] = "OUTSIDE_INDIA_VIX_EXPECTED_RANGE"
        return None

    ema20 = _ema_values(close_values, 20)
    ema20_current = ema20[-1]
    rsi70 = _wilder_rsi_values(close_values, 70)
    rsi70_current = rsi70[-1]
    rsi70_values = [value for value in rsi70 if value is not None]
    slow_rsi_ma = _weighted_moving_average(rsi70_values, 6)
    slow_rsi = slow_rsi_ma[-1] if slow_rsi_ma and slow_rsi_ma[-1] is not None else None
    rsi14 = _wilder_rsi_values(close_values, 14)[-1]

    k_values, d_values = _stochastic_rsi(close_values)
    k_current = k_values[-1]
    k_previous = k_values[-2] if len(k_values) > 1 else None
    d_current = d_values[-1]

    breadth_closes = [_as_float(bar.get("close")) for bar in breadth]
    if any(value is None for value in breadth_closes):
        return None
    breadth_values = [float(value) for value in breadth_closes]
    breadth_fast = _ema_values(breadth_values, 21)[-1]
    breadth_slow = _ema_values(breadth_values, 102)[-1]
    breadth_bull = breadth_fast > breadth_slow
    breadth_bear = breadth_fast < breadth_slow

    bullish_divergence = False
    bearish_divergence = False
    if divergence_enabled and len(ordered) >= 16:
        left = low_values[-16:-5]
        right = low_values[-5:]
        breadth_left = breadth_values[-16:-5]
        breadth_right = breadth_values[-5:]
        bullish_divergence = (
            right[-1] > right[0]
            and breadth_right[-1] < breadth_right[0]
            and min(right) > min(left)
        )
        bearish_divergence = (
            right[-1] < right[0]
            and breadth_right[-1] > breadth_right[0]
            and max(right) < max(left)
        )

    slow_rsi_bull = (
        slow_rsi is not None
        and slow_rsi > 50
        and slow_rsi < 65
    )
    slow_rsi_bear = (
        slow_rsi is not None
        and slow_rsi < 50
        and slow_rsi > 35
    )
    stochastic_long = (
        k_current is not None
        and k_previous is not None
        and k_current < 65
        and k_current > k_previous
    )
    stochastic_short = (
        k_current is not None
        and k_previous is not None
        and k_current > 35
        and k_current < k_previous
    )

    current_close = close_values[-1]
    previous_close = close_values[-2]
    opening_bars = [
        bar for bar in ordered
        if session_start < bar["timestamp"] <= session_start + timedelta(minutes=15)
    ]
    if len(opening_bars) != 15:
        if diagnostics is not None:
            diagnostics["result"] = "OPENING_RANGE_INCOMPLETE"
        return None
    opening_high = max(float(bar["high"]) for bar in opening_bars)
    opening_low = min(float(bar["low"]) for bar in opening_bars)

    candle_range = high_values[-1] - low_values[-1]
    bull_candle = (
        candle_range > 0
        and current_close > open_values[-1]
        and (current_close - low_values[-1]) / candle_range >= 0.75
    )
    bear_candle = (
        candle_range > 0
        and current_close < open_values[-1]
        and (high_values[-1] - current_close) / candle_range >= 0.75
    )

    direction: str | None = None
    setup_name = ""
    if (
        current_close > opening_high
        and bull_candle
        and breadth_bull
        and slow_rsi_bull
        and rsi14 is not None
        and rsi14 > 50
        and current_close > ema20_current
        and (stochastic_long or bullish_divergence)
    ):
        direction = "long"
        setup_name = "PINE_STOCHASTIC_BREAKOUT" if stochastic_long else "PINE_TICK_DIVERGENCE"
    elif (
        current_close < opening_low
        and bear_candle
        and breadth_bear
        and slow_rsi_bear
        and rsi14 is not None
        and rsi14 < 50
        and current_close < ema20_current
        and (stochastic_short or bearish_divergence)
    ):
        direction = "short"
        setup_name = "PINE_STOCHASTIC_BREAKDOWN" if stochastic_short else "PINE_TICK_DIVERGENCE"

    if direction is None:
        if diagnostics is not None:
            diagnostics.update({
                "ema20": round(ema20_current, 2),
                "slow_rsi": None if slow_rsi is None else round(slow_rsi, 2),
                "rsi14": None if rsi14 is None else round(rsi14, 2),
                "stochastic_k": None if k_current is None else round(k_current, 2),
                "stochastic_d": None if d_current is None else round(d_current, 2),
                "breadth_proxy": "BULLISH" if breadth_bull else "BEARISH" if breadth_bear else "FLAT",
                "india_vix": india_vix,
                "result": "NO_PINE_ADAPTED_SETUP",
            })
        return None

    atr_value = atr(ordered, atr_period)
    if atr_value is None or atr_value <= 0:
        if diagnostics is not None:
            diagnostics["result"] = "ATR_UNAVAILABLE"
        return None
    if direction == "long":
        stop = min(
            low_values[-5],
            current_close - atr_value,
        )
        risk = current_close - stop
    else:
        stop = max(
            high_values[-5],
            current_close + atr_value,
        )
        risk = stop - current_close
    if risk <= 0 or risk > atr_value * 2:
        if diagnostics is not None:
            diagnostics["result"] = "STOP_RISK_INVALID"
        return None
    target = (
        current_close + risk * reward_risk
        if direction == "long"
        else current_close - risk * reward_risk
    )
    if diagnostics is not None:
        diagnostics.update({
            "ema20": round(ema20_current, 2),
            "slow_rsi": None if slow_rsi is None else round(slow_rsi, 2),
            "rsi14": None if rsi14 is None else round(rsi14, 2),
            "stochastic_k": None if k_current is None else round(k_current, 2),
            "stochastic_d": None if d_current is None else round(d_current, 2),
            "breadth_proxy": "BULLISH" if breadth_bull else "BEARISH",
            "india_vix": india_vix,
            "result": f"CANDIDATE_{direction.upper()}",
        })
    return build_candidate(
        timestamp=timestamp,
        index_name=index_name,
        setup=setup_name,
        state="BULL_TREND" if direction == "long" else "BEAR_TREND",
        direction=direction,
        zone_low=current_close,
        zone_high=current_close,
        bubble_size=0.0,
        cvd_state="not_used",
        obi=0.0,
        spread=0.0,
        stop=stop,
        target=target,
        model_delta=0.55,
        data_quality_flags=(
            "PINE_ADAPT_INDIA",
            "EMA20_PRICE_FILTER",
            "RSI70_WMA6_FILTER",
            "RSI14_FILTER",
            "STOCHASTIC_RSI_FILTER",
            "INDIA_VIX_FILTER_OPTIONAL",
            "NIFTY_FUTURES_BREADTH_PROXY",
            "ATR14_RISK",
            "NO_US_TICK_DATA",
        ),
    )


def opening_range_breakout_candidate(
    bars: Sequence[Bar],
    index_name: str,
    session_open: time,
    range_minutes: int = 30,
    reward_risk: float = 2.0,
) -> FabioCandidate | None:
    if range_minutes < 1 or reward_risk <= 0 or len(bars) < 2:
        return None
    try:
        timestamps = [bar.get("timestamp") for bar in bars]
        current_time = timestamps[-1]
        previous_close = _as_float(bars[-2].get("close"))
        current_close = _as_float(bars[-1].get("close"))
        current_low = _as_float(bars[-1].get("low"))
        current_high = _as_float(bars[-1].get("high"))
    except (IndexError, TypeError):
        return None
    if not isinstance(current_time, datetime):
        return None
    session_start = datetime.combine(current_time.date(), session_open)
    range_end = session_start + timedelta(minutes=range_minutes)
    if current_time <= range_end:
        return None
    opening_bars = [
        bar for bar, timestamp in zip(bars, timestamps)
        if isinstance(timestamp, datetime)
        and session_start < timestamp <= range_end
    ]
    if not opening_bars:
        return None
    opening_highs = [_as_float(bar.get("high")) for bar in opening_bars]
    opening_lows = [_as_float(bar.get("low")) for bar in opening_bars]
    if (
        previous_close is None or current_close is None
        or current_low is None or current_high is None
        or any(value is None for value in opening_highs + opening_lows)
    ):
        return None
    orb_high = max(value for value in opening_highs if value is not None)
    orb_low = min(value for value in opening_lows if value is not None)
    atr_value = atr(bars)
    if atr_value is None or atr_value <= 0:
        return None
    if current_close > orb_high and previous_close <= orb_high:
        direction = "long"
        stop = current_low - atr_value
        target = current_close + (current_close - stop) * reward_risk
        state = "OPENING_RANGE_BREAKOUT_UP"
    elif current_close < orb_low and previous_close >= orb_low:
        direction = "short"
        stop = current_high + atr_value
        target = current_close - (stop - current_close) * reward_risk
        state = "OPENING_RANGE_BREAKOUT_DOWN"
    else:
        return None
    return build_candidate(
        timestamp=current_time,
        index_name=index_name,
        setup="PINE_ORB_BREAKOUT_OHLCV_PROXY",
        state=state,
        direction=direction,
        zone_low=current_close,
        zone_high=current_close,
        bubble_size=0.0,
        cvd_state="not_used",
        obi=0.0,
        spread=0.0,
        stop=stop,
        target=target,
        model_delta=0.55,
        data_quality_flags=("OHLCV_ORB_PROXY",),
    )


def triple_a_candidate(
    bars: Sequence[Bar],
    index_name: str,
    absorption_volume_multiple: float = 2.0,
    absorption_body_atr_max: float = 0.3,
    contraction_multiple: float = 0.6,
    expansion_multiple: float = 1.2,
    expansion_volume_multiple: float = 1.5,
    reward_risk: float = 2.0,
) -> FabioCandidate | None:
    """Approximate Pine's absorption-contraction-aggression pattern from completed bars."""
    if len(bars) < 60 or reward_risk <= 0:
        return None
    highs = [_as_float(bar.get("high")) for bar in bars]
    lows = [_as_float(bar.get("low")) for bar in bars]
    opens = [_as_float(bar.get("open")) for bar in bars]
    closes = [_as_float(bar.get("close")) for bar in bars]
    volumes = [_as_float(bar.get("volume")) for bar in bars]
    deltas = [_as_float(bar.get("delta")) for bar in bars]
    if any(
        value is None
        for values in (highs, lows, opens, closes, volumes, deltas)
        for value in values
    ):
        return None
    high_values = [float(value) for value in highs if value is not None]
    low_values = [float(value) for value in lows if value is not None]
    open_values = [float(value) for value in opens if value is not None]
    close_values = [float(value) for value in closes if value is not None]
    volume_values = [float(value) for value in volumes if value is not None]
    delta_values = [float(value) for value in deltas if value is not None]
    range_sizes = [
        max(high_values[index - 9:index + 1])
        - min(low_values[index - 9:index + 1])
        for index in range(9, len(bars))
    ]
    range_offset = 9

    def avg(values: Sequence[float]) -> float:
        return sum(values) / len(values) if values else 0.0

    def range_average(bar_index: int) -> float | None:
        range_index = bar_index - range_offset
        if range_index < 0 or range_index >= len(range_sizes):
            return None
        sample = range_sizes[max(0, range_index - 49):range_index + 1]
        return avg(sample) if len(sample) == 50 else None

    def is_absorption(bar_index: int) -> str | None:
        if bar_index < 20:
            return None
        average_volume = avg(volume_values[bar_index - 20:bar_index])
        bar_atr = atr(bars[:bar_index + 1])
        if bar_atr is None or bar_atr <= 0 or average_volume <= 0:
            return None
        if volume_values[bar_index] <= average_volume * absorption_volume_multiple:
            return None
        body_atr = abs(close_values[bar_index] - open_values[bar_index]) / bar_atr
        if body_atr >= absorption_body_atr_max:
            return None
        if close_values[bar_index] > open_values[bar_index]:
            return "long"
        if close_values[bar_index] < open_values[bar_index]:
            return "short"
        return None

    current_index = len(bars) - 1
    prior_range_average = range_average(current_index - 1)
    current_range_average = range_average(current_index)
    current_atr = atr(bars)
    if (
        prior_range_average is None or current_range_average is None
        or current_atr is None or current_atr <= 0
    ):
        return None
    prior_contraction = range_sizes[current_index - 1 - range_offset] < (
        prior_range_average * contraction_multiple
    )
    current_expansion = range_sizes[current_index - range_offset] > (
        current_range_average * expansion_multiple
    )
    average_volume = avg(volume_values[-20:])
    average_delta = avg(delta_values[-5:])
    if average_volume <= 0 or not current_expansion:
        return None
    if volume_values[-1] <= average_volume * expansion_volume_multiple:
        return None
    direction = None
    if average_delta > 0 and close_values[-1] > open_values[-1]:
        direction = "long"
    elif average_delta < 0 and close_values[-1] < open_values[-1]:
        direction = "short"
    if direction is None or not prior_contraction:
        return None
    if not any(is_absorption(current_index - offset) == direction for offset in (3, 4, 5)):
        return None
    timestamp = bars[-1].get("timestamp")
    if not isinstance(timestamp, datetime):
        return None
    spot = close_values[-1]
    if direction == "long":
        stop = low_values[-1] - current_atr
        target = spot + (spot - stop) * reward_risk
        state = "TRIPLE_A_UP"
    else:
        stop = high_values[-1] + current_atr
        target = spot - (stop - spot) * reward_risk
        state = "TRIPLE_A_DOWN"
    return build_candidate(
        timestamp=timestamp,
        index_name=index_name,
        setup="PINE_TRIPLE_A_OHLCV_PROXY",
        state=state,
        direction=direction,
        zone_low=spot,
        zone_high=spot,
        bubble_size=0.0,
        cvd_state="snapshot_delta_proxy",
        obi=0.0,
        spread=0.0,
        stop=stop,
        target=target,
        model_delta=0.55,
        data_quality_flags=(
            "OHLCV_ABSORPTION_PROXY",
            "SNAPSHOT_CLASSIFIED_DELTA_PROXY",
        ),
    )


def update_atr_trailing_stop(
    entry_price: float,
    highest_price: float,
    atr_value: float | None,
    initial_stop: float,
    activation_multiple: float = 1.5,
    offset_multiple: float = 0.5,
) -> float | None:
    if atr_value is None or atr_value <= 0:
        return None
    if highest_price < entry_price + atr_value * activation_multiple:
        return None
    return max(initial_stop, highest_price - atr_value * offset_multiple)


def calculate_volume_profile(
    bars: Sequence[Bar],
    bin_size: float,
    value_area_pct: float = 0.70,
) -> VolumeProfile | None:
    if bin_size <= 0:
        raise ValueError("bin_size must be positive")
    buckets: dict[float, float] = {}
    lows: list[float] = []
    highs: list[float] = []
    for bar in bars:
        low = _as_float(bar.get("low"))
        high = _as_float(bar.get("high"))
        volume = _as_float(bar.get("volume"))
        if low is None or high is None or volume is None or volume < 0:
            continue
        lows.append(low)
        highs.append(high)
        first = int(low // bin_size)
        last = int(high // bin_size)
        bins = max(1, last - first + 1)
        per_bin = volume / bins
        for bucket in range(first, last + 1):
            price = bucket * bin_size
            buckets[price] = buckets.get(price, 0.0) + per_bin
    if not buckets:
        return None

    poc = max(buckets, key=lambda price: buckets[price])
    target = sum(buckets.values()) * value_area_pct
    selected = {poc}
    selected_volume = buckets[poc]
    while selected_volume < target:
        candidates = [
            (price, volume)
            for price, volume in buckets.items()
            if price not in selected
            and any(abs(price - chosen) <= bin_size for chosen in selected)
        ]
        if not candidates:
            break
        price, volume = max(candidates, key=lambda item: item[1])
        selected.add(price)
        selected_volume += volume
    return VolumeProfile(
        poc=poc,
        vah=max(selected),
        val=min(selected),
        volumes=dict(sorted(buckets.items())),
    )


def smooth_profile(profile: VolumeProfile, bins: int, bin_size: float) -> dict[float, float]:
    if bins < 1:
        raise ValueError("bins must be positive")
    result: dict[float, float] = {}
    prices = sorted(profile.volumes)
    for price in prices:
        bucket_values = [
            profile.volumes.get(price + offset * bin_size, 0.0)
            for offset in range(-bins, bins + 1)
        ]
        result[price] = sum(bucket_values) / len(bucket_values)
    return result


def detect_lvns(
    profile: VolumeProfile,
    bin_size: float,
    threshold_fraction: float = 0.25,
    width_bins: int = 2,
) -> list[tuple[float, float]]:
    if threshold_fraction < 0:
        raise ValueError("threshold_fraction must be non-negative")
    if width_bins < 1:
        raise ValueError("width_bins must be positive")
    smoothed = smooth_profile(profile, width_bins, bin_size)
    poc_volume = profile.volumes.get(profile.poc, 0.0)
    threshold = poc_volume * threshold_fraction
    prices = sorted(smoothed)
    lvns: list[tuple[float, float]] = []
    for index, price in enumerate(prices):
        if index == 0 or index == len(prices) - 1:
            continue
        volume = smoothed[price]
        if (
            volume <= threshold
            and volume <= smoothed[prices[index - 1]]
            and volume <= smoothed[prices[index + 1]]
        ):
            lvns.append((price - bin_size, price + bin_size))
    return lvns


def classify_am_t_state(
    bars: Sequence[Bar],
    profile: VolumeProfile,
    atr_value: float | None,
    poc_crosses: int,
    outside_close_count: int,
    outside_minutes: int,
) -> str:
    if not bars:
        return "TRANSITION"
    recent = bars[-outside_close_count:]
    if atr_value is None or not recent:
        return "TRANSITION"
    closes = [_as_float(bar.get("close")) for bar in recent]
    if any(close is None for close in closes):
        return "TRANSITION"
    first = closes[-outside_close_count]
    latest = closes[-1]
    assert first is not None and latest is not None
    outside_up = all(close is not None and close >= profile.vah for close in closes)
    outside_down = all(close is not None and close <= profile.val for close in closes)
    expansion_up = latest - first >= atr_value
    expansion_down = first - latest >= atr_value
    inside_count = sum(
        profile.val <= float(close) <= profile.vah
        for close in closes
    )
    if (outside_up and expansion_up) or (outside_down and expansion_down):
        return "OUT_OF_BALANCE_UP" if outside_up else "OUT_OF_BALANCE_DOWN"
    if outside_minutes >= 60 and poc_crosses >= 3:
        return "BALANCE"
    if inside_count >= outside_close_count:
        return "BALANCE"
    return "TRANSITION"


def classify_trade(
    previous_tradeable_volume: float,
    last_price: float,
    trade_price: float,
    bid: float,
    ask: float,
    classified_volume: float,
) -> tuple[str, str]:
    """Quote rule, then tick rule, then carry."""
    if classified_volume <= 0:
        return "buy" if trade_price >= last_price else "sell", "carry"
    if bid > 0 and ask > 0:
        if trade_price >= ask:
            return "buy", "quote"
        if trade_price <= bid:
            return "sell", "quote"
    if trade_price > last_price:
        return "buy", "tick"
    if trade_price < last_price:
        return "sell", "tick"
    return ("buy" if previous_tradeable_volume >= 0 else "sell"), "carry"


def detect_bubbles(
    snapshot_rows: Sequence[Mapping[str, object]],
    lot_size: int,
    rolling_minutes: int = 20,
    absolute_lots: float = 30.0,
) -> list[dict[str, object]]:
    """Return estimated-bubble snapshots; these are proxies, not footprint prints."""
    if lot_size < 1 or rolling_minutes < 1:
        raise ValueError("lot_size and rolling_minutes must be positive")
    candidates: list[dict[str, object]] = []
    ordered = sorted(snapshot_rows, key=lambda row: str(row.get("timestamp", "")))
    for index in range(len(ordered)):
        row = ordered[index]
        timestamp = str(row.get("timestamp", ""))
        minute = timestamp[:16]
        current_dv = _as_float(row.get("dv")) or 0.0
        recent = [
            previous
            for previous in ordered[max(0, index - rolling_minutes):index]
            if str(previous.get("timestamp", ""))[:16] != minute
        ]
        recent_dv = [
            abs(_as_float(previous.get("dv")) or 0.0)
            for previous in recent
        ]
        percentile_p95 = 0.0
        if recent_dv:
            ordered_dv = sorted(recent_dv)
            percentile_p95 = ordered_dv[
                min(len(ordered_dv) - 1, int(0.95 * len(ordered_dv)))
            ]
        threshold = max(absolute_lots * lot_size, percentile_p95)
        if current_dv >= threshold:
            candidates.append({
                "timestamp": timestamp,
                "price": _as_float(row.get("ltp")) or 0.0,
                "side": str(row.get("classified_side", "")),
                "size": current_dv,
                "threshold": threshold,
                "proxy": True,
            })
    return candidates


def calculate_gex_proxy(
    option_chain_rows: Sequence[Mapping[str, object]],
    spot: float,
    lot_size: int,
    gamma: float = 0.01,
) -> dict[str, object]:
    """Approximate per-strike GEX only; NSE OI does not reveal dealer positioning."""
    if spot <= 0 or lot_size < 1:
        raise ValueError("spot and lot_size must be positive")
    exposures: list[dict[str, object]] = []
    for row in option_chain_rows:
        strike = _as_float(row.get("strike"))
        oi = _as_float(row.get("oi"))
        option_type = str(row.get("option_type", "")).upper()
        if strike is None or oi is None or option_type not in {"CE", "PE"}:
            continue
        gex = oi * lot_size * gamma * (spot * spot) * 0.01
        signed_gex = gex if option_type == "CE" else -gex
        exposures.append({
            "strike": strike,
            "option_type": option_type,
            "oi": oi,
            "gex_proxy": signed_gex,
        })
    if not exposures:
        return {
            "enabled": True,
            "call_wall": None,
            "put_wall": None,
            "gamma_flip": None,
            "top_absolute_gex": [],
            "mm_pressure_proxy": 0.0,
            "assumption": "NO_OPTION_CHAIN_GEX_DATA; OI_PROXY_ONLY",
        }
    calls = [row for row in exposures if row["option_type"] == "CE"]
    puts = [row for row in exposures if row["option_type"] == "PE"]
    call_wall = max(calls, key=lambda row: float(row["oi"]))["strike"] if calls else None
    put_wall = max(puts, key=lambda row: float(row["oi"]))["strike"] if puts else None
    positive = [row for row in exposures if float(row["gex_proxy"]) > 0]
    negative = [row for row in exposures if float(row["gex_proxy"]) < 0]
    flip_rows = sorted(
        (
            row for row in exposures
            if row["option_type"] == "CE"
        ),
        key=lambda row: abs(float(row["strike"]) - spot),
    )
    gamma_flip = flip_rows[0]["strike"] if flip_rows else None
    top = sorted(exposures, key=lambda row: abs(float(row["gex_proxy"])), reverse=True)[:5]
    positive_gex = sum(float(row["gex_proxy"]) for row in positive)
    negative_gex = sum(float(row["gex_proxy"]) for row in negative)
    down_pressure = (positive_gex + negative_gex) * -0.0025
    up_pressure = (positive_gex + negative_gex) * 0.0025
    return {
        "enabled": True,
        "call_wall": call_wall,
        "put_wall": put_wall,
        "gamma_flip": gamma_flip,
        "top_absolute_gex": [
            {"strike": row["strike"], "gex_proxy": row["gex_proxy"]}
            for row in top
        ],
        "mm_pressure_proxy": up_pressure - down_pressure,
        "positive_gex_proxy": positive_gex,
        "negative_gex_proxy": negative_gex,
        "assumption": "OI x lot_size x fixed_gamma_proxy x spot^2; DEALER_POSITIONING_UNKNOWN",
    }


def setup1_expansion_candidate(
    timestamp: datetime,
    state: str,
    direction: str,
    spot: float,
    lvns: Sequence[tuple[float, float]],
    bubble_direction: str | None,
    bubble_size: float,
    bubble_threshold: float,
    cvd_leading: bool,
    balance_poc: float,
    target_min_r: float = 1.0,
    reaction_tolerance: float = 0.0,
) -> FabioCandidate | None:
    """Setup 1: LVN reaction plus aligned bubble and CVD."""
    if direction not in {"long", "short"}:
        return None
    expected_state = "OUT_OF_BALANCE_UP" if direction == "long" else "OUT_OF_BALANCE_DOWN"
    if state != expected_state or bubble_direction != direction:
        return None
    if bubble_size < bubble_threshold or not cvd_leading:
        return None
    zone = next(
        (
            (low, high)
            for low, high in lvns
            if low - reaction_tolerance <= spot <= high + reaction_tolerance
        ),
        None,
    )
    if zone is None:
        return None
    long_risk = spot - (zone[0] - 1.0)
    short_risk = (zone[1] + 1.0) - spot
    stop = zone[0] - 1.0 if direction == "long" else zone[1] + 1.0
    target = balance_poc
    risk = abs(spot - stop)
    target_r = abs(target - spot) / risk if risk > 0 else 0.0
    if target_r < target_min_r:
        return None
    return build_candidate(
        timestamp=timestamp,
        index_name="",
        setup="SETUP1_OUT_OF_BALANCE_EXPANSION",
        state=state,
        direction=direction,
        zone_low=zone[0],
        zone_high=zone[1],
        bubble_size=bubble_size,
        cvd_state="leading" if cvd_leading else "diverging",
        obi=0.0,
        spread=0.0,
        stop=stop,
        target=target,
        model_delta=0.55,
        gex_features={},
        data_quality_flags=("ESTIMATED_ORDER_FLOW_PROXY",),
    )


def setup2_mean_reversion_candidate(
    timestamp: datetime,
    state: str,
    price: float,
    previous_price: float,
    vah: float,
    val: float,
    balance_poc: float,
    bubble_direction: str | None,
    bubble_size: float,
    bubble_threshold: float,
    inside_buffer_points: float = 5.0,
) -> FabioCandidate | None:
    """Setup 2: first close back inside balance after an extreme first-move push."""
    if state != "BALANCE":
        return None
    long_reversion = previous_price > vah and price <= vah
    short_reversion = previous_price < val and price >= val
    if not long_reversion and not short_reversion:
        return None
    direction = "short" if long_reversion else "long"
    bubble_expected = "sell" if direction == "short" else "buy"
    if bubble_direction != bubble_expected or bubble_size < bubble_threshold:
        return None
    stop = vah - inside_buffer_points if direction == "short" else val + inside_buffer_points
    return build_candidate(
        timestamp=timestamp,
        index_name="",
        setup="SETUP2_BALANCE_MEAN_REVERSION",
        state=state,
        direction=direction,
        zone_low=val,
        zone_high=vah,
        bubble_size=bubble_size,
        cvd_state="proxy",
        obi=0.0,
        spread=0.0,
        stop=stop,
        target=balance_poc,
        model_delta=0.55,
        gex_features={},
        data_quality_flags=("ESTIMATED_ORDER_FLOW_PROXY",),
    )


def build_candidate(
    timestamp: datetime,
    index_name: str,
    setup: str,
    state: str,
    direction: str,
    zone_low: float,
    zone_high: float,
    bubble_size: float,
    cvd_state: str,
    obi: float,
    spread: float,
    stop: float,
    target: float,
    model_delta: float,
    gex_features: Mapping[str, object] | None = None,
    data_quality_flags: Iterable[str] = (),
) -> FabioCandidate:
    risk = abs((zone_high + zone_low) / 2 - stop)
    target_r = abs(target - (zone_high + zone_low) / 2) / risk if risk > 0 else 0.0
    return FabioCandidate(
        timestamp=timestamp,
        index=index_name,
        setup=setup,
        state=state,
        direction=direction,
        zone_low=zone_low,
        zone_high=zone_high,
        bubble_size=bubble_size,
        cvd_state=cvd_state,
        obi=obi,
        spread=spread,
        stop=stop,
        target=target,
        target_r=target_r,
        model_delta=model_delta,
        gex_features=dict(gex_features or {}),
        data_quality_flags=tuple(data_quality_flags),
    )
