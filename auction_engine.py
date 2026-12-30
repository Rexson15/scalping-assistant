"""Rule-based auction, VWAP, and absorption prototype.

This is an adaptation of publicly described auction concepts. It uses only
OHLCV candle data available in the Kite project, not proprietary order-flow,
DOM, or depth data.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from statistics import mean
from typing import Mapping, Sequence


Bar = Mapping[str, object]


@dataclass(frozen=True)
class AuctionAnalysis:
    timestamp: datetime
    bias: str
    market_state: str
    vwap: float
    value_area_low: float
    value_area_high: float
    point_of_control: float
    breakout_level: float
    setup: str | None
    setup_direction: str | None
    volume_ratio: float
    absorption: bool
    expansion: bool
    contraction: bool


@dataclass(frozen=True)
class AuctionOpportunity:
    option_type: str
    score: int
    maximum_score: int
    qualifies: bool
    setup: str | None
    side_bias: str
    entry_trigger: float | None
    stop_loss: float | None
    target_1: float | None
    target_2: float | None
    confirmations: tuple[str, ...]
    missing_confirmations: tuple[str, ...]


def _float(value: object) -> float | None:
    try:
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def normalize_bars(bars: Sequence[Bar]) -> list[dict[str, object]]:
    result = []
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
            key: _float(bar.get(key))
            for key in ("open", "high", "low", "close", "volume")
        }
        if any(value is None for value in values.values()):
            continue
        if values["high"] < values["low"]:
            continue

        result.append({
            "timestamp": timestamp,
            **values,
        })
    return sorted(result, key=lambda row: row["timestamp"])


def _ema(values: Sequence[float], period: int) -> float | None:
    if len(values) < period:
        return None
    current = mean(values[:period])
    multiplier = 2 / (period + 1)
    for value in values[period:]:
        current = value * multiplier + current * (1 - multiplier)
    return current


def calculate_vwap(bars: Sequence[dict[str, object]]) -> float:
    cumulative_notional = 0.0
    cumulative_volume = 0.0
    for bar in bars:
        high = float(bar["high"])
        low = float(bar["low"])
        close = float(bar["close"])
        volume = float(bar["volume"])
        typical = (high + low + close) / 3
        cumulative_notional += typical * volume
        cumulative_volume += volume
    if cumulative_volume <= 0:
        closes = [float(bar["close"]) for bar in bars]
        return mean(closes) if closes else 0.0
    return cumulative_notional / cumulative_volume


def calculate_value_area(
    bars: Sequence[dict[str, object]],
    coverage: float = 0.70,
) -> tuple[float, float, float]:
    if not bars:
        return 0.0, 0.0, 0.0

    lowest = min(float(bar["low"]) for bar in bars)
    highest = max(float(bar["high"]) for bar in bars)
    tick = max((highest - lowest) / 80, 0.01)
    buckets: dict[int, float] = {}

    for bar in bars:
        low = float(bar["low"])
        high = float(bar["high"])
        volume = float(bar["volume"])
        bucket_count = max(1, int(round((high - low) / tick)))
        per_bucket = volume / bucket_count
        first = int(low // tick)
        last = int(high // tick)
        for bucket in range(first, last + 1):
            buckets[bucket] = buckets.get(bucket, 0.0) + per_bucket

    if not buckets:
        return lowest, highest, (lowest + highest) / 2

    point_of_control = (
        max(buckets, key=buckets.get) * tick
    )
    target_volume = sum(buckets.values()) * coverage
    selected = set([max(buckets, key=buckets.get)])
    selected_volume = buckets[next(iter(selected))]

    while selected_volume < target_volume:
        candidates = []
        for bucket in selected:
            for neighbor in (bucket - 1, bucket + 1):
                if neighbor not in selected and neighbor in buckets:
                    candidates.append(neighbor)
        if not candidates:
            break
        selected_neighbor = max(candidates, key=lambda bucket: buckets[bucket])
        selected.add(selected_neighbor)
        selected_volume += buckets[selected_neighbor]

    value_low = min(selected) * tick
    value_high = (max(selected) + 1) * tick
    return value_low, value_high, point_of_control


def resample_bars(
    bars: Sequence[dict[str, object]],
    interval_minutes: int,
) -> list[dict[str, object]]:
    if interval_minutes < 1:
        raise ValueError("interval_minutes must be at least 1")

    groups = {}
    for bar in bars:
        timestamp = bar["timestamp"]
        if not isinstance(timestamp, datetime):
            continue
        minute = timestamp.minute - timestamp.minute % interval_minutes
        bucket = timestamp.replace(minute=minute, second=0, microsecond=0)
        groups.setdefault(bucket, []).append(bar)

    result = []
    for bucket in sorted(groups):
        group = groups[bucket]
        result.append({
            "timestamp": bucket,
            "open": group[0]["open"],
            "high": max(float(row["high"]) for row in group),
            "low": min(float(row["low"]) for row in group),
            "close": group[-1]["close"],
            "volume": sum(float(row["volume"]) for row in group),
        })
    return result


def analyze_auction(
    bars: Sequence[Bar],
    timeframe: str = "1m",
) -> AuctionAnalysis:
    normalized = normalize_bars(bars)
    if not normalized:
        raise ValueError("No valid OHLCV bars")

    latest = normalized[-1]
    timestamp = latest["timestamp"]
    if not isinstance(timestamp, datetime):
        raise ValueError("No valid timestamp")

    profile_window = normalized[-60:]
    value_low, value_high, point_of_control = calculate_value_area(profile_window)
    vwap = calculate_vwap(profile_window)

    latest_close = float(latest["close"])
    latest_open = float(latest["open"])
    latest_high = float(latest["high"])
    latest_low = float(latest["low"])
    latest_volume = float(latest["volume"])

    ema20 = _ema(
        [float(bar["close"]) for bar in profile_window],
        20,
    )
    ema50 = _ema(
        [float(bar["close"]) for bar in profile_window],
        50,
    )
    if ema20 is not None and ema50 is not None:
        if latest_close > vwap and ema20 > ema50:
            bias = "bullish"
        elif latest_close < vwap and ema20 < ema50:
            bias = "bearish"
        else:
            bias = "neutral"
    else:
        bias = "bullish" if latest_close > vwap else "bearish"

    previous = normalized[-21:-1]
    volume_ratio = 1.0
    if previous:
        baseline = mean(
            float(bar["volume"]) for bar in previous
        )
        if baseline > 0:
            volume_ratio = latest_volume / baseline

    latest_range = latest_high - latest_low
    prior_ranges = [
        float(bar["high"]) - float(bar["low"])
        for bar in normalized[-21:-1]
    ]
    average_prior_range = mean(prior_ranges) if prior_ranges else latest_range
    contraction = latest_range < average_prior_range * 0.75
    expansion = latest_range > average_prior_range * 1.25

    upper_wick = latest_high - latest_close
    lower_wick = latest_close - latest_low
    candle_range = latest_range
    absorption = (
        volume_ratio >= 1.5
        and (
            lower_wick >= candle_range * 0.55
            or upper_wick >= candle_range * 0.55
        )
    )

    prior_window = normalized[-21:-1]
    breakout_level = (
        max(float(bar["high"]) for bar in prior_window)
        if prior_window
        else latest_high
    )
    prior_low = (
        min(float(bar["low"]) for bar in prior_window)
        if prior_window
        else latest_low
    )

    setup = None
    setup_direction = None
    if latest_close > breakout_level and latest_close > vwap:
        setup = "Bullish breakout"
        setup_direction = "bullish"
    elif latest_close < prior_low:
        setup = "Bearish breakout"
        setup_direction = "bearish"
    elif (
        absorption
        and latest_close > latest_open
        and latest_close >= point_of_control
    ):
        setup = "Seller absorption / failed auction low"
        setup_direction = "bullish"
    elif (
        absorption
        and latest_close < latest_open
        and latest_close <= point_of_control
    ):
        setup = "Buyer absorption / failed auction high"
        setup_direction = "bearish"

    if contraction:
        market_state = "contraction"
    elif expansion:
        market_state = "expansion"
    elif value_low <= latest_close <= value_high:
        market_state = "balance"
    else:
        market_state = "auction"

    return AuctionAnalysis(
        timestamp=timestamp,
        bias=bias,
        market_state=market_state,
        vwap=vwap,
        value_area_low=value_low,
        value_area_high=value_high,
        point_of_control=point_of_control,
        breakout_level=breakout_level,
        setup=setup,
        setup_direction=setup_direction,
        volume_ratio=volume_ratio,
        absorption=absorption,
        expansion=expansion,
        contraction=contraction,
    )


def analyze_auction_opportunity(
    index_bars: Sequence[Bar],
    option_bars: Sequence[Bar],
    option_type: str,
    include_auction_contraction: bool = False,
) -> AuctionOpportunity:
    option_type = option_type.upper()
    if option_type not in ("CE", "PE"):
        raise ValueError("option_type must be CE or PE")

    index_1m = normalize_bars(index_bars)
    index_5m = resample_bars(index_1m, 5)
    index_15m = resample_bars(index_1m, 15)
    auction_1m = analyze_auction(index_1m, "1m")
    auction_5m = analyze_auction(index_5m, "5m")
    auction_15m = analyze_auction(index_15m, "15m")
    option_normalized = normalize_bars(option_bars)
    option_auction = analyze_auction(option_normalized, "1m")

    desired = "bullish" if option_type == "CE" else "bearish"
    confirmations = []
    missing = []

    def record(condition: bool, points: int, label: str) -> int:
        (confirmations if condition else missing).append(label)
        return points if condition else 0

    score = 0
    score += record(auction_15m.bias == desired, 2, "15m auction trend")
    score += record(auction_5m.bias == desired, 2, "5m auction trend")
    score += record(auction_1m.bias == desired, 1, "1m auction trend")
    score += record(
        auction_1m.setup_direction == desired,
        2,
        "1m auction setup",
    )
    score += record(
        auction_1m.vwap < float(index_1m[-1]["close"])
        if desired == "bullish"
        else auction_1m.vwap > float(index_1m[-1]["close"]),
        1,
        "VWAP control",
    )
    score += record(
        auction_1m.expansion,
        1,
        "range expansion",
    )
    score += record(
        auction_1m.absorption,
        1,
        "absorption",
    )
    score += record(
        auction_1m.volume_ratio >= 1.5,
        1,
        "index relative volume",
    )
    score += record(
        option_auction.volume_ratio >= 1.5
        and option_auction.setup_direction
        in (
            "bullish",
            "bearish",
        ),
        1,
        "option participation",
    )

    state_allowed = include_auction_contraction or (
        auction_1m.market_state in ("expansion", "auction")
    )
    qualifies = (
        auction_15m.bias == desired
        and auction_5m.bias == desired
        and auction_1m.setup_direction == desired
        and state_allowed
        and score >= 9
    )

    entry = option_auction.breakout_level
    stop = auction_1m.value_area_low if desired == "bullish" else auction_1m.value_area_high
    if desired == "bullish":
        risk = entry - stop
    else:
        risk = stop - entry
    target_1 = entry + risk if desired == "bullish" else entry - risk
    target_2 = entry + 2 * risk if desired == "bullish" else entry - 2 * risk

    if risk <= 0:
        entry = None
        stop = None
        target_1 = None
        target_2 = None

    return AuctionOpportunity(
        option_type=option_type,
        score=score,
        maximum_score=12,
        qualifies=qualifies,
        setup=auction_1m.setup,
        side_bias=desired,
        entry_trigger=entry,
        stop_loss=stop,
        target_1=target_1,
        target_2=target_2,
        confirmations=tuple(confirmations),
        missing_confirmations=tuple(missing),
    )


def score_auction_frames(
    auction_1m: AuctionAnalysis,
    auction_5m: AuctionAnalysis,
    auction_15m: AuctionAnalysis,
    option_auction: AuctionAnalysis,
    option_type: str,
) -> AuctionOpportunity:
    option_type = option_type.upper()
    if option_type not in ("CE", "PE"):
        raise ValueError("option_type must be CE or PE")

    desired = "bullish" if option_type == "CE" else "bearish"
    confirmations = []
    missing = []

    def record(condition: bool, points: int, label: str) -> int:
        (confirmations if condition else missing).append(label)
        return points if condition else 0

    score = 0
    score += record(auction_15m.bias == desired, 2, "15m auction trend")
    score += record(auction_5m.bias == desired, 2, "5m auction trend")
    score += record(auction_1m.bias == desired, 1, "1m auction trend")
    score += record(
        auction_1m.setup_direction == desired,
        2,
        "1m auction setup",
    )
    score += record(
        auction_1m.vwap < option_auction.vwap
        if desired == "bullish"
        else auction_1m.vwap > option_auction.vwap,
        1,
        "VWAP control",
    )
    score += record(auction_1m.expansion, 1, "range expansion")
    score += record(auction_1m.absorption, 1, "absorption")
    score += record(
        auction_1m.volume_ratio >= 1.5,
        1,
        "index relative volume",
    )
    score += record(
        option_auction.volume_ratio >= 1.5,
        1,
        "option participation",
    )

    qualifies = (
        auction_15m.bias == desired
        and auction_5m.bias == desired
        and auction_1m.setup_direction == desired
        and auction_1m.market_state in ("expansion", "auction")
        and score >= 9
    )
    entry = option_auction.breakout_level
    stop = (
        option_auction.value_area_low
        if desired == "bullish"
        else option_auction.value_area_high
    )
    risk = (
        entry - stop
        if desired == "bullish"
        else stop - entry
    )
    target_1 = entry + risk if desired == "bullish" else entry - risk
    target_2 = entry + 2 * risk if desired == "bullish" else entry - 2 * risk
    if risk <= 0:
        entry = stop = target_1 = target_2 = None

    return AuctionOpportunity(
        option_type=option_type,
        score=score,
        maximum_score=12,
        qualifies=qualifies,
        setup=auction_1m.setup,
        side_bias=desired,
        entry_trigger=entry,
        stop_loss=stop,
        target_1=target_1,
        target_2=target_2,
        confirmations=tuple(confirmations),
        missing_confirmations=tuple(missing),
    )
