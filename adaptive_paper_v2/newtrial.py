"""Standalone replay for the pasted Adaptive Market Intelligence Engine trial.

This module is isolated from all existing strategy scripts. It implements the
Pine AMIE trend, HTF, VWAP/EMA mean, RSI/MACD, ADX/DMI, compression, volume,
major-structure, and confirmed-trend confluence gates using completed 1-minute
underlying bars.
"""

import argparse
import csv
import math
import statistics
from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass, replace
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Mapping, Sequence

import phase2_strategy_optimization as p2
from backtest_rexjesusstratergy import DEFAULT_INSTRUMENT_MASTER
from strategy_variant_common import (
    DEFAULT_CANDLE_DIR,
    DEFAULT_END_DATE,
    DEFAULT_START_DATE,
    ReplayData,
    load_replay_data,
    option_order_charges,
)


WORKSPACE = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = WORKSPACE / "data" / "newtrial"
ENTRY_START = time(9, 20)
ENTRY_END = time(14, 45)
SQUARE_OFF = time(15, 20)
LOTS = 2
CAPITAL_INR = 40_000.0


@dataclass(frozen=True)
class Config:
    config_id: str = "baseline"
    fast_ema: int = 21
    slow_ema: int = 50
    mean_ema: int = 20
    htf_minutes: int = 240
    rsi_length: int = 14
    macd_fast: int = 12
    macd_slow: int = 26
    macd_signal: int = 9
    atr_length: int = 14
    atr_baseline: int = 50
    adx_length: int = 14
    adx_smooth: int = 14
    trend_adx_threshold: float = 22.0
    range_adx_threshold: float = 18.0
    bb_length: int = 20
    bb_multiplier: float = 2.0
    bb_baseline: int = 50
    compression_multiplier: float = 0.75
    expansion_multiplier: float = 1.10
    min_ema_separation_atr: float = 0.20
    structure_separation_atr: float = 0.30
    volume_length: int = 20
    volume_multiplier: float = 1.0
    signal_volume_multiplier: float = 1.05
    minimum_signal_score: int = 86
    minimum_score_advantage: int = 25
    trend_reset_bars: int = 6
    structure_pivot: int = 8
    structure_break_buffer_atr: float = 0.05
    require_htf: bool = True
    require_volume: bool = True
    require_structure: bool = True
    require_adx: bool = True
    stop_atr: float = 1.0
    target_r: float = 2.0
    hold_minutes: int | None = None
    strike_selection: str = "ATM"
    min_premium: float = 20.0
    slippage_rate: float = 0.0025


@dataclass
class NewTrialStore:
    data: ReplayData
    features: dict[tuple[str, date], list[dict[str, object]]]
    sessions: dict[date, tuple[str, bool]]


def _ema(values: Sequence[float], length: int) -> list[float | None]:
    result: list[float | None] = [None] * len(values)
    if length <= 0 or len(values) < length:
        return result
    current = statistics.mean(values[:length])
    result[length - 1] = current
    alpha = 2.0 / (length + 1)
    for i in range(length, len(values)):
        current = values[i] * alpha + current * (1 - alpha)
        result[i] = current
    return result


def _wilder_rsi(values: Sequence[float], length: int) -> list[float | None]:
    result: list[float | None] = [None] * len(values)
    if len(values) <= length:
        return result
    changes = [values[i] - values[i - 1] for i in range(1, len(values))]
    gain = statistics.mean(max(change, 0.0) for change in changes[:length])
    loss = statistics.mean(max(-change, 0.0) for change in changes[:length])

    def rsi(gain_value: float, loss_value: float) -> float:
        if loss_value == 0:
            return 100.0 if gain_value > 0 else 50.0
        ratio = gain_value / loss_value
        return 100.0 - 100.0 / (1.0 + ratio)

    result[length] = rsi(gain, loss)
    for i in range(length + 1, len(values)):
        change = changes[i - 1]
        gain = (gain * (length - 1) + max(change, 0.0)) / length
        loss = (loss * (length - 1) + max(-change, 0.0)) / length
        result[i] = rsi(gain, loss)
    return result


def _macd_histogram(values: Sequence[float], fast: int, slow: int, signal: int) -> list[float | None]:
    fast_ema = _ema(values, fast)
    slow_ema = _ema(values, slow)
    macd = [
        fast_value - slow_value
        if fast_value is not None and slow_value is not None
        else None
        for fast_value, slow_value in zip(fast_ema, slow_ema)
    ]
    available = [value for value in macd if value is not None]
    signal_values = _ema(available, signal)
    signal_iter = iter(signal_values)
    output: list[float | None] = []
    for value in macd:
        if value is None:
            output.append(None)
            continue
        signal_value = next(signal_iter)
        output.append(
            value - signal_value if signal_value is not None else None
        )
    return output


def _bollinger_width(
    values: Sequence[float],
    length: int,
    multiplier: float,
) -> list[float | None]:
    output: list[float | None] = [None] * len(values)
    for i in range(length - 1, len(values)):
        window = values[i - length + 1:i + 1]
        middle = statistics.mean(window)
        deviation = statistics.pstdev(window) * multiplier
        output[i] = 2.0 * deviation / middle * 100.0 if middle else None
    return output


def _vwap(bars: Sequence[Mapping[str, object]], i: int) -> float | None:
    session_date = datetime.fromisoformat(str(bars[i]["timestamp"])).date()
    session_start = datetime.combine(session_date, time(9, 15))
    cumulative = 0.0
    volume = 0.0
    for bar in bars[:i + 1]:
        stamp = datetime.fromisoformat(str(bar["timestamp"]))
        if stamp < session_start:
            continue
        if stamp.date() != session_date:
            break
        typical = (
            float(bar["high"]) + float(bar["low"]) + float(bar["close"])
        ) / 3.0
        bar_volume = float(bar.get("volume") or 0)
        if bar_volume > 0:
            cumulative += typical * bar_volume
            volume += bar_volume
    if volume > 0:
        return cumulative / volume
    return None


def _resample_bars(
    bars: Sequence[Mapping[str, object]],
    interval_minutes: int,
) -> list[dict[str, object]]:
    groups: dict[datetime, list[Mapping[str, object]]] = defaultdict(list)
    for bar in bars:
        stamp = datetime.fromisoformat(str(bar["timestamp"]))
        session_midnight = stamp.replace(hour=0, minute=0, second=0, microsecond=0)
        elapsed_minutes = int(
            (stamp - session_midnight).total_seconds() // 60
        )
        bucket_offset = (
            elapsed_minutes // interval_minutes
        ) * interval_minutes
        bucket = session_midnight + timedelta(minutes=bucket_offset)
        groups[bucket].append(bar)
    result: list[dict[str, object]] = []
    for stamp in sorted(groups):
        group = groups[stamp]
        result.append({
            "timestamp": stamp,
            "open": float(group[0]["open"]),
            "high": max(float(row["high"]) for row in group),
            "low": min(float(row["low"]) for row in group),
            "close": float(group[-1]["close"]),
            "volume": sum(float(row.get("volume") or 0) for row in group),
        })
    return result


def _htf_alignment(
    index_bars: Sequence[Mapping[str, object]],
    stamp: datetime,
    fast_length: int,
    slow_length: int,
    htf_minutes: int,
    cache: dict[tuple[datetime, int, int, int], tuple[bool, bool]],
    htf_bars: Sequence[Mapping[str, object]] | None = None,
) -> tuple[bool, bool]:
    cache_key = (stamp, fast_length, slow_length, htf_minutes)
    if cache_key in cache:
        return cache[cache_key]
    if htf_bars is None:
        htf_bars = _resample_bars(index_bars, htf_minutes)
    end = bisect_right(
        [datetime.fromisoformat(str(row["timestamp"])) for row in htf_bars],
        stamp,
    )
    completed = htf_bars[:end]
    if len(completed) < slow_length:
        return False, False
    closes = [float(row["close"]) for row in completed]
    fast = _ema(closes, fast_length)
    slow = _ema(closes, slow_length)
    fast_value = fast[-2] if len(fast) >= 2 else fast[-1]
    slow_value = slow[-2] if len(slow) >= 2 else slow[-1]
    close_value = float(completed[-2]["close"]) if len(completed) >= 2 else closes[-1]
    if fast_value is None or slow_value is None:
        return False, False
    result = fast_value > slow_value and close_value > fast_value, (
        fast_value < slow_value and close_value < fast_value
    )
    cache[cache_key] = result
    return result


def _has_volume(bar: Mapping[str, object]) -> bool:
    try:
        return float(bar.get("volume") or 0) > 0
    except (TypeError, ValueError):
        return False


def _sma(values: Sequence[float | None], length: int) -> list[float | None]:
    output: list[float | None] = [None] * len(values)
    for i in range(length - 1, len(values)):
        window = [
            value for value in values[i - length + 1:i + 1]
            if value is not None
        ]
        if len(window) == length:
            output[i] = statistics.mean(window)
    return output


def _dmi(
    bars: Sequence[Mapping[str, object]],
    length: int,
) -> tuple[list[float | None], list[float | None]]:
    size = len(bars)
    plus_output: list[float | None] = [None] * size
    minus_output: list[float | None] = [None] * size
    if size < length + 1:
        return plus_output, minus_output
    tr_values = [0.0] * size
    plus_dm = [0.0] * size
    minus_dm = [0.0] * size
    for i in range(1, size):
        current = bars[i]
        previous = bars[i - 1]
        high = float(current["high"])
        low = float(current["low"])
        previous_high = float(previous["high"])
        previous_low = float(previous["low"])
        previous_close = float(previous["close"])
        tr_values[i] = max(
            high - low,
            abs(high - previous_close),
            abs(low - previous_close),
        )
        upward = high - previous_high
        downward = previous_low - low
        if upward > downward and upward > 0:
            plus_dm[i] = upward
        if downward > upward and downward > 0:
            minus_dm[i] = downward
    smoothed_tr = sum(tr_values[1:length + 1])
    smoothed_plus = sum(plus_dm[1:length + 1])
    smoothed_minus = sum(minus_dm[1:length + 1])
    for i in range(length, size):
        if i > length:
            smoothed_tr = smoothed_tr - smoothed_tr / length + tr_values[i]
            smoothed_plus = smoothed_plus - smoothed_plus / length + plus_dm[i]
            smoothed_minus = smoothed_minus - smoothed_minus / length + minus_dm[i]
        plus_di = (
            100 * smoothed_plus / smoothed_tr
            if smoothed_tr > 0 else 0.0
        )
        minus_di = (
            100 * smoothed_minus / smoothed_tr
            if smoothed_tr > 0 else 0.0
        )
        plus_output[i] = plus_di
        minus_output[i] = minus_di
    return plus_output, minus_output


def _build_features(data: ReplayData, config: Config) -> NewTrialStore:
    sessions = {
        session_date: (path.name, complete)
        for session_date, path, complete in data.sessions
    }
    all_index_bars: dict[str, list[dict[str, str]]] = defaultdict(list)
    for (index, session_date), bars in data.index_bars.items():
        all_index_bars[index].extend(
            sorted(
                (row for row in bars if not int(row.get("partial") or 0)),
                key=lambda row: row["timestamp"],
            )
        )
    for index in all_index_bars:
        all_index_bars[index].sort(key=lambda row: str(row["timestamp"]))
    htf_bars_by_index = {
        index: _resample_bars(all_index_bars[index], config.htf_minutes)
        for index in all_index_bars
    }

    features: dict[tuple[str, date], list[dict[str, object]]] = {}
    htf_cache: dict[
        tuple[datetime, int, int, int],
        tuple[bool, bool],
    ] = {}
    for (index, session_date), bars in data.index_bars.items():
        ordered = sorted(
            (row for row in bars if not int(row.get("partial") or 0)),
            key=lambda row: row["timestamp"],
        )
        if len(ordered) < 2:
            continue
        closes = [float(row["close"]) for row in ordered]
        fast = _ema(closes, config.fast_ema)
        slow = _ema(closes, config.slow_ema)
        mean = _ema(closes, config.mean_ema)
        rsi = _wilder_rsi(closes, config.rsi_length)
        macd = _macd_histogram(
            closes,
            config.macd_fast,
            config.macd_slow,
            config.macd_signal,
        )
        atr = p2._atr(ordered, config.atr_length)
        atr_baseline_by_index = {
            i: value
            for i, value in enumerate(_sma(atr, config.atr_baseline))
        }
        bb_width = _bollinger_width(
            closes,
            config.bb_length,
            config.bb_multiplier,
        )
        bb_baseline_by_index = {
            i: value
            for i, value in enumerate(_sma(bb_width, config.bb_baseline))
        }
        adx = p2._adx(ordered, config.adx_length)
        plus_di, minus_di = _dmi(ordered, config.adx_length)
        output: list[dict[str, object]] = []

        external_direction = 0
        last_major_high: float | None = None
        last_major_low: float | None = None
        last_major_high_broken = False
        last_major_low_broken = False
        trend_state = 0
        trend_reset = 0
        new_signal: int | None = None

        for i, bar in enumerate(ordered):
            stamp = datetime.fromisoformat(str(bar["timestamp"]))
            high = float(bar["high"])
            low = float(bar["low"])
            close = float(bar["close"])
            atr_value = atr[i]
            bb_value = bb_width[i]
            bb_base = bb_baseline_by_index.get(i)
            atr_base = atr_baseline_by_index.get(i)
            compression = (
                bb_value is not None
                and bb_base is not None
                and bb_value < bb_base * config.compression_multiplier
            )
            volatility_expansion = (
                atr_value is not None
                and atr_base is not None
                and atr_value > atr_base * config.expansion_multiplier
            )
            ema_separation = (
                abs(fast[i] - slow[i]) / atr_value
                if fast[i] is not None
                and slow[i] is not None
                and atr_value is not None
                and atr_value > 0
                else 0.0
            )
            adx_value = adx[i]
            plus_value = plus_di[i]
            minus_value = minus_di[i]
            range_bound = (
                compression
                or (
                    adx_value is not None
                    and adx_value < config.range_adx_threshold
                    and ema_separation < config.min_ema_separation_atr
                )
            )
            directional = (
                not range_bound
                and (
                    (adx_value is not None and adx_value >= config.trend_adx_threshold)
                    or ema_separation >= config.structure_separation_atr
                    or volatility_expansion
                )
            )

            pivot = config.structure_pivot
            if i >= pivot * 2:
                center = i - pivot
                center_high = float(ordered[center]["high"])
                center_low = float(ordered[center]["low"])
                prior_high = max(
                    float(row["high"]) for row in ordered[center - pivot:center]
                )
                prior_low = min(
                    float(row["low"]) for row in ordered[center - pivot:center]
                )
                next_high = max(
                    float(row["high"]) for row in ordered[center + 1:i + 1]
                )
                if center_high > prior_high and center_high >= next_high:
                    last_major_high = center_high
                    last_major_high_broken = False
                next_low = min(
                    float(row["low"]) for row in ordered[center + 1:i + 1]
                )
                if center_low < prior_low and center_low <= next_low:
                    last_major_low = center_low
                    last_major_low_broken = False

            bull_break = (
                directional
                and last_major_high is not None
                and not last_major_high_broken
                and atr_value is not None
                and close > last_major_high + atr_value * config.structure_break_buffer_atr
            )
            bear_break = (
                directional
                and last_major_low is not None
                and not last_major_low_broken
                and atr_value is not None
                and close < last_major_low - atr_value * config.structure_break_buffer_atr
            )
            if bull_break:
                external_direction = 1
                last_major_high_broken = True
            elif bear_break:
                external_direction = -1
                last_major_low_broken = True

            bull_trend = (
                fast[i] is not None
                and slow[i] is not None
                and fast[i] > slow[i]
                and close > fast[i]
            )
            bear_trend = (
                fast[i] is not None
                and slow[i] is not None
                and fast[i] < slow[i]
                and close < fast[i]
            )
            vwap = _vwap(ordered, i)
            mean_value = vwap if vwap is not None else mean[i]
            above_mean = mean_value is not None and close > mean_value
            below_mean = mean_value is not None and close < mean_value

            htf_bull = False
            htf_bear = False
            if config.require_htf:
                htf_bull, htf_bear = _htf_alignment(
                    all_index_bars[index],
                    stamp,
                    config.fast_ema,
                    config.slow_ema,
                    config.htf_minutes,
                    htf_cache,
                    htf_bars_by_index[index],
                )

            bull_rsi = rsi[i] is not None and rsi[i] > 52
            bear_rsi = rsi[i] is not None and rsi[i] < 48
            bull_macd = macd[i] is not None and macd[i] > 0
            bear_macd = macd[i] is not None and macd[i] < 0
            bullish_adx = (
                adx_value is not None
                and plus_value is not None
                and minus_value is not None
                and adx_value >= config.trend_adx_threshold
                and plus_value > minus_value
            )
            bearish_adx = (
                adx_value is not None
                and plus_value is not None
                and minus_value is not None
                and adx_value >= config.trend_adx_threshold
                and minus_value > plus_value
            )

            prior_volumes = [
                float(row.get("volume") or 0)
                for row in ordered[max(0, i - config.volume_length):i]
            ]
            avg_volume = (
                statistics.mean(prior_volumes)
                if prior_volumes else 0.0
            )
            volume = float(bar.get("volume") or 0)
            has_volume = _has_volume(bar)
            bull_volume = (
                has_volume
                and avg_volume > 0
                and volume > avg_volume * config.volume_multiplier
                and close > float(bar["open"])
            )
            bear_volume = (
                has_volume
                and avg_volume > 0
                and volume > avg_volume * config.volume_multiplier
                and close < float(bar["open"])
            )
            participation_bull = (
                not config.require_volume
                or not has_volume
                or (
                    volume >= avg_volume * config.signal_volume_multiplier
                    and close > float(bar["open"])
                )
            )
            participation_bear = (
                not config.require_volume
                or not has_volume
                or (
                    volume >= avg_volume * config.signal_volume_multiplier
                    and close < float(bar["open"])
                )
            )

            bullish_structure = external_direction == 1
            bearish_structure = external_direction == -1
            bull_score = (
                (15 if bull_trend else 0)
                + (20 if htf_bull else 0)
                + (20 if bullish_structure else 0)
                + (10 if bull_rsi else 0)
                + (5 if bull_macd else 0)
                + (10 if above_mean else 0)
                + (10 if bull_volume and has_volume else 5)
                + (10 if bullish_adx else 0)
            )
            bear_score = (
                (15 if bear_trend else 0)
                + (20 if htf_bear else 0)
                + (20 if bearish_structure else 0)
                + (10 if bear_rsi else 0)
                + (5 if bear_macd else 0)
                + (10 if below_mean else 0)
                + (10 if bear_volume and has_volume else 5)
                + (10 if bearish_adx else 0)
            )
            score_difference = bull_score - bear_score
            bull_htf_ok = not config.require_htf or htf_bull
            bear_htf_ok = not config.require_htf or htf_bear
            bull_structure_ok = not config.require_structure or bullish_structure
            bear_structure_ok = not config.require_structure or bearish_structure
            bull_adx_ok = not config.require_adx or bullish_adx
            bear_adx_ok = not config.require_adx or bearish_adx
            confirmed_bull = (
                not range_bound
                and not compression
                and directional
                and bull_trend
                and above_mean
                and bull_htf_ok
                and bull_structure_ok
                and bull_adx_ok
                and participation_bull
                and bull_score >= config.minimum_signal_score
                and score_difference >= config.minimum_score_advantage
            )
            confirmed_bear = (
                not range_bound
                and not compression
                and directional
                and bear_trend
                and below_mean
                and bear_htf_ok
                and bear_structure_ok
                and bear_adx_ok
                and participation_bear
                and bear_score >= config.minimum_signal_score
                and score_difference <= -config.minimum_score_advantage
            )

            new_signal = None
            if trend_state == 0:
                trend_reset = 0
                if confirmed_bull:
                    trend_state = 1
                    new_signal = "CE"
                elif confirmed_bear:
                    trend_state = -1
                    new_signal = "PE"
            elif trend_state == 1:
                if confirmed_bear:
                    trend_state = -1
                    trend_reset = 0
                    new_signal = "PE"
                elif bull_trend and not range_bound and not compression and score_difference > 0:
                    trend_reset = 0
                else:
                    trend_reset += 1
                    if trend_reset >= config.trend_reset_bars:
                        trend_state = 0
                        trend_reset = 0
            else:
                if confirmed_bull:
                    trend_state = 1
                    trend_reset = 0
                    new_signal = "CE"
                elif bear_trend and not range_bound and not compression and score_difference < 0:
                    trend_reset = 0
                else:
                    trend_reset += 1
                    if trend_reset >= config.trend_reset_bars:
                        trend_state = 0
                        trend_reset = 0

            output.append({
                "timestamp": stamp,
                "open": float(bar["open"]),
                "high": high,
                "low": low,
                "close": close,
                "volume": volume,
                "fast_ema": fast[i],
                "slow_ema": slow[i],
                "mean_line": mean_value,
                "rsi": rsi[i],
                "macd_histogram": macd[i],
                "atr": atr_value,
                "atr_baseline": atr_base,
                "adx": adx_value,
                "plus_di": plus_value,
                "minus_di": minus_value,
                "bb_width": bb_value,
                "bb_width_baseline": bb_base,
                "compression": compression,
                "range_bound": range_bound,
                "directional_regime": directional,
                "htf_bull": htf_bull,
                "htf_bear": htf_bear,
                "bull_score": bull_score,
                "bear_score": bear_score,
                "score_difference": score_difference,
                "external_structure": external_direction,
                "bull_confirmed": confirmed_bull,
                "bear_confirmed": confirmed_bear,
                "new_signal": new_signal,
            })
        features[(index, session_date)] = output
    return NewTrialStore(data=data, features=features, sessions=sessions)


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


def _metric_rows(trades: Sequence[Mapping[str, object]]) -> dict[str, object]:
    net = [float(row["net_pnl_inr"]) for row in trades]
    gross = [float(row["gross_pnl_inr"]) for row in trades]
    wins = [value for value in net if value > 0]
    losses = [value for value in net if value < 0]
    gross_wins = sum(max(0.0, value) for value in gross)
    gross_losses = abs(sum(min(0.0, value) for value in gross))
    running = peak = max_dd = 0.0
    for value in net:
        running += value
        peak = max(peak, running)
        max_dd = max(max_dd, peak - running)
    holds = [float(row["holding_minutes"]) for row in trades]
    return {
        "trades": len(trades),
        "wins": len(wins),
        "losses": len(losses),
        "net_pnl_inr": round(sum(net), 2),
        "profit_factor": round(sum(wins) / abs(sum(losses)), 6) if losses else (math.inf if wins else 0.0),
        "max_drawdown_inr": round(max_dd, 2),
        "expectancy_inr": round(statistics.mean(net), 2) if net else 0.0,
        "win_rate_pct": round(100 * len(wins) / len(net), 2) if net else 0.0,
        "average_holding_minutes": round(statistics.mean(holds), 2) if holds else 0.0,
    }


def _valid_option_bar(row: Mapping[str, str]) -> bool:
    try:
        prices = [float(row.get(key) or 0) for key in ("open", "high", "low", "close")]
    except (TypeError, ValueError):
        return False
    return (
        all(value > 0 for value in prices)
        and float(row["high"]) >= float(row["low"])
        and not int(row.get("partial") or 0)
    )


def _option_rows(store: NewTrialStore, index: str, session_date: date):
    series: dict[str, list[dict[str, str]]] = defaultdict(list)
    for (row_index, symbol), rows in store.data.rows_by_symbol.items():
        if row_index != index:
            continue
        for row in rows:
            if datetime.fromisoformat(row["timestamp"]).date() == session_date:
                series[symbol].append(row)
    return series


def _select_contract(
    store: NewTrialStore,
    index: str,
    side: str,
    session_date: date,
    signal_time: datetime,
    spot_close: float,
    config: Config,
) -> tuple[dict[str, str], float] | None:
    quotes = store.data.options_by_time.get(
        (index, side, signal_time.strftime("%Y-%m-%d %H:%M:%S")),
        [],
    )
    eligible: list[tuple[date, float, dict[str, str]]] = []
    for row in quotes:
        try:
            expiry = date.fromisoformat(str(row.get("expiry", ""))[:10])
            strike = float(row.get("strike") or 0)
        except (TypeError, ValueError):
            continue
        if expiry >= session_date and strike > 0 and _valid_option_bar(row):
            try:
                premium = float(row["close"])
            except (TypeError, ValueError):
                continue
            if premium >= config.min_premium:
                eligible.append((expiry, strike, row))
    if not eligible:
        return None
    nearest_expiry = min(item[0] for item in eligible)
    nearest = [
        item for item in eligible
        if item[0] == nearest_expiry
    ]
    strike = min(
        (item[1] for item in nearest),
        key=lambda value: abs(value - spot_close),
    )
    same_strike = [item for item in nearest if item[1] == strike]
    return min(same_strike, key=lambda item: abs(float(item[2]["close"]) - spot_close * 0.01))[2], strike


def _next_valid_option(
    series: Sequence[Mapping[str, str]],
    timestamp: datetime,
    max_delay_minutes: int = 1,
) -> dict[str, str] | None:
    for row in series:
        stamp = datetime.fromisoformat(str(row["timestamp"]))
        if stamp < timestamp:
            continue
        if stamp > timestamp + timedelta(minutes=max_delay_minutes):
            break
        if _valid_option_bar(row):
            return dict(row)
    return None


def _execution_price(raw: float, slippage: float, is_buy: bool) -> float:
    return raw * (1 + slippage) if is_buy else raw * (1 - slippage)


def _run_backtest(
    store: NewTrialStore,
    config: Config,
    scope: str = "COMBINED",
    initial_capital: float = CAPITAL_INR,
) -> tuple[list[dict[str, object]], list[dict[str, object]], list[dict[str, object]]]:
    indices = ("NIFTY", "SENSEX") if scope == "COMBINED" else (scope,)
    trades: list[dict[str, object]] = []
    marks: list[dict[str, object]] = []
    rejects: list[dict[str, object]] = []
    equity = initial_capital

    for session_date in sorted(store.sessions):
        day_map = {
            index: store.features[(index, session_date)]
            for index in indices
            if (index, session_date) in store.features
        }
        timeline = sorted({
            feature["timestamp"]
            for features in day_map.values()
            for feature in features
        })
        position: dict[str, object] | None = None
        position_exit_pending: tuple[dict[str, str], str] | None = None
        skip_timestamp: datetime | None = None

        for stamp in timeline:
            if position is not None and position_exit_pending is not None:
                exit_row, reason = position_exit_pending
                exit_time = datetime.fromisoformat(str(exit_row["timestamp"]))
                if exit_time <= stamp:
                    trade = _build_trade(
                        store,
                        config,
                        position,
                        exit_row,
                        reason,
                    )
                    trade["scope"] = scope
                    trade["equity_at_entry_inr"] = equity
                    equity += float(trade["net_pnl_inr"])
                    trade["equity_after_exit_inr"] = equity
                    trades.append(trade)
                    position = None
                    position_exit_pending = None
                    skip_timestamp = stamp

            if position is not None and position_exit_pending is None:
                index = str(position["index"])
                features = day_map[index]
                feature = next(
                    (item for item in features if item["timestamp"] == stamp),
                    None,
                )
                if feature is not None:
                    entry_time = datetime.fromisoformat(str(position["entry_row"]["timestamp"]))
                    if stamp > entry_time:
                        side = str(position["side"])
                        spot_entry = float(position["entry_spot"])
                        risk = float(position["risk"])
                        target = spot_entry + config.target_r * risk * (
                            1 if side == "CE" else -1
                        )
                        stop_hit = (
                            float(feature["low"]) <= float(position["stop"])
                            if side == "CE"
                            else float(feature["high"]) >= float(position["stop"])
                        )
                        target_hit = (
                            float(feature["high"]) >= target
                            if side == "CE"
                            else float(feature["low"]) <= target
                        )
                        reason = (
                            "STOP_LOSS" if stop_hit
                            else "TARGET" if target_hit
                            else None
                        )
                        if reason is None and config.hold_minutes is not None:
                            elapsed = stamp + timedelta(minutes=1) - entry_time
                            if elapsed >= timedelta(minutes=config.hold_minutes):
                                reason = "TIME_EXIT"
                        if reason:
                            exit_time = stamp + timedelta(minutes=1)
                            series = _option_rows(store, index, session_date).get(
                                str(position["selected"]["symbol"]),
                                [],
                            )
                            exit_row = _next_valid_option(series, exit_time)
                            if exit_row is None:
                                rejects.append({
                                    "setup": "newtrial",
                                    "configuration": config.config_id,
                                    "scope": scope,
                                    "index": index,
                                    "session_date": session_date.isoformat(),
                                    "signal_timestamp": position["signal_timestamp"],
                                    "reject_reason": "missing_exit_option_price",
                                })
                                position["missing_exit"] = True
                            else:
                                position_exit_pending = (exit_row, reason)

            if position is not None:
                continue
            if skip_timestamp == stamp:
                continue

            candidates: list[tuple[str, dict[str, object]]] = []
            for index in indices:
                features = day_map.get(index)
                if not features:
                    continue
                feature = next(
                    (item for item in features if item["timestamp"] == stamp),
                    None,
                )
                if feature is None:
                    continue
                signal = feature["new_signal"]
                confirmation = stamp + timedelta(minutes=1)
                if signal and ENTRY_START <= confirmation.time() <= ENTRY_END:
                    candidates.append((index, feature))

            for index, feature in candidates:
                side = str(feature["new_signal"])
                selected_result = _select_contract(
                    store,
                    index,
                    side,
                    session_date,
                    stamp,
                    float(feature["close"]),
                    config,
                )
                if selected_result is None:
                    rejects.append({
                        "setup": "newtrial",
                        "configuration": config.config_id,
                        "scope": scope,
                        "index": index,
                        "session_date": session_date.isoformat(),
                        "signal_timestamp": stamp.isoformat(sep=" "),
                        "reject_reason": "missing_contract_or_premium_liquidity_filter",
                    })
                    continue
                selected, strike = selected_result
                entry_time = stamp + timedelta(minutes=1)
                series = _option_rows(store, index, session_date).get(
                    str(selected["symbol"]),
                    [],
                )
                entry_row = _next_valid_option(series, entry_time)
                if entry_row is None:
                    rejects.append({
                        "setup": "newtrial",
                        "configuration": config.config_id,
                        "scope": scope,
                        "index": index,
                        "session_date": session_date.isoformat(),
                        "signal_timestamp": stamp.isoformat(sep=" "),
                        "reject_reason": "missing_entry_option_price",
                    })
                    continue
                raw_entry = float(entry_row["open"])
                entry_price = _execution_price(
                    raw_entry,
                    config.slippage_rate,
                    True,
                )
                lot_size = int(float(selected.get("lot_size") or 0))
                quantity = lot_size * LOTS
                capital = entry_price * quantity + option_order_charges(
                    index=index,
                    premium=entry_price,
                    quantity=quantity,
                    is_buy=True,
                )["total_charges_inr"]
                if lot_size <= 0 or capital > equity:
                    rejects.append({
                        "setup": "newtrial",
                        "configuration": config.config_id,
                        "scope": scope,
                        "index": index,
                        "session_date": session_date.isoformat(),
                        "signal_timestamp": stamp.isoformat(sep=" "),
                        "reject_reason": "lot_size_or_insufficient_available_equity",
                    })
                    continue
                spot_fill = next(
                    (
                        float(row["open"])
                        for row in store.data.index_bars[(index, session_date)]
                        if row["timestamp"] == entry_row["timestamp"]
                    ),
                    float(feature["close"]),
                )
                atr_value = feature["atr"]
                if atr_value is None:
                    rejects.append({
                        "setup": "newtrial",
                        "configuration": config.config_id,
                        "scope": scope,
                        "index": index,
                        "session_date": session_date.isoformat(),
                        "signal_timestamp": stamp.isoformat(sep=" "),
                        "reject_reason": "missing_atr",
                    })
                    continue
                stop = (
                    spot_fill - config.stop_atr * float(atr_value)
                    if side == "CE"
                    else spot_fill + config.stop_atr * float(atr_value)
                )
                risk = (
                    spot_fill - stop if side == "CE"
                    else stop - spot_fill
                )
                position = {
                    "index": index,
                    "session_date": session_date,
                    "side": side,
                    "stop": stop,
                    "selected": selected,
                    "strike": strike,
                    "entry_row": entry_row,
                    "entry_spot": spot_fill,
                    "risk": risk,
                    "signal_timestamp": stamp.isoformat(sep=" "),
                    "missing_exit": False,
                }
                break

        if position is not None:
            if position["missing_exit"]:
                marks.append({
                    "setup": "newtrial",
                    "configuration": config.config_id,
                    "scope": scope,
                    "index": position["index"],
                    "session_date": session_date.isoformat(),
                    "signal_timestamp": position["signal_timestamp"],
                    "symbol": position["selected"]["symbol"],
                    "mark_status": "missing_exit",
                })
                continue
            series = _option_rows(store, str(position["index"]), session_date).get(
                str(position["selected"]["symbol"]),
                [],
            )
            exit_row = _next_valid_option(
                series,
                datetime.combine(session_date, SQUARE_OFF),
                max_delay_minutes=5,
            )
            if exit_row is not None:
                trade = _build_trade(
                    store,
                    config,
                    position,
                    exit_row,
                    "SQUARE_OFF",
                )
                trade["scope"] = scope
                trade["equity_at_entry_inr"] = equity
                equity += float(trade["net_pnl_inr"])
                trade["equity_after_exit_inr"] = equity
                trades.append(trade)
            else:
                rejects.append({
                    "setup": "newtrial",
                    "configuration": config.config_id,
                    "scope": scope,
                    "index": str(position["index"]),
                    "session_date": session_date.isoformat(),
                    "signal_timestamp": position["signal_timestamp"],
                    "reject_reason": "missing_squareoff_option_price",
                })
    return trades, marks, rejects


def _build_trade(
    store: NewTrialStore,
    config: Config,
    position: Mapping[str, object],
    exit_row: Mapping[str, str],
    exit_reason: str,
) -> dict[str, object]:
    index = str(position["index"])
    session_date = position["session_date"]
    selected = position["selected"]
    entry_row = position["entry_row"]
    raw_entry = float(entry_row["open"])
    raw_exit = float(exit_row["open"])
    entry_price = _execution_price(raw_entry, config.slippage_rate, True)
    exit_price = _execution_price(raw_exit, config.slippage_rate, False)
    lot_size = int(float(selected["lot_size"]))
    quantity = lot_size * LOTS
    entry_fee = option_order_charges(
        index=index,
        premium=entry_price,
        quantity=quantity,
        is_buy=True,
    )["total_charges_inr"]
    exit_fee = option_order_charges(
        index=index,
        premium=exit_price,
        quantity=quantity,
        is_buy=False,
    )["total_charges_inr"]
    gross = (exit_price - entry_price) * quantity
    entry_time = datetime.fromisoformat(str(entry_row["timestamp"]))
    exit_time = datetime.fromisoformat(str(exit_row["timestamp"]))
    series = _option_rows(store, index, session_date).get(
        str(selected["symbol"]),
        [],
    )
    held = [
        row for row in series
        if entry_time <= datetime.fromisoformat(row["timestamp"]) <= exit_time
        and _valid_option_bar(row)
    ]
    if held:
        high_row = max(held, key=lambda row: float(row["high"]))
        low_row = min(held, key=lambda row: float(row["low"]))
        mfe_pct = float(high_row["high"]) / raw_entry - 1
        mae_pct = float(low_row["low"]) / raw_entry - 1
        mfe_time = datetime.fromisoformat(str(high_row["timestamp"]))
        mae_time = datetime.fromisoformat(str(low_row["timestamp"]))
    else:
        mfe_pct = 0.0
        mae_pct = 0.0
        mfe_time = entry_time
        mae_time = entry_time
    expiry = date.fromisoformat(str(selected["expiry"])[:10])
    return {
        "setup": "newtrial",
        "configuration": config.config_id,
        "index": index,
        "session_date": session_date.isoformat(),
        "period": "november_development" if session_date.month == 11 else "december_comparative",
        "signal_timestamp": position["signal_timestamp"],
        "side": position["side"],
        "option_symbol": selected["symbol"],
        "option_expiry": expiry.isoformat(),
        "expiry_day": expiry == session_date,
        "minutes_to_expiry": (expiry - session_date).days,
        "strike": position["strike"],
        "moneyness": config.strike_selection,
        "option_entry_raw": raw_entry,
        "option_entry": entry_price,
        "option_exit_raw": raw_exit,
        "option_exit": exit_price,
        "entry_timestamp": entry_time.isoformat(sep=" "),
        "exit_timestamp": exit_time.isoformat(sep=" "),
        "exit_reason": exit_reason,
        "holding_minutes": (exit_time - entry_time).total_seconds() / 60,
        "lots": LOTS,
        "lot_size": lot_size,
        "capital_deployed_inr": entry_price * quantity + entry_fee,
        "underlying_entry": position["entry_spot"],
        "underlying_stop": position["stop"],
        "initial_risk_points": position["risk"],
        "target_r": config.target_r,
        "gross_pnl_inr": gross,
        "fees_inr": entry_fee + exit_fee,
        "net_pnl_inr": gross - entry_fee - exit_fee,
        "slippage_rate_per_side": config.slippage_rate,
        "premium_mfe_pct": mfe_pct,
        "premium_mae_pct": mae_pct,
        "time_to_mfe_minutes": (mfe_time - entry_time).total_seconds() / 60,
        "time_to_mae_minutes": (mae_time - entry_time).total_seconds() / 60,
    }


def _group_summary(
    trades: Sequence[Mapping[str, object]],
    config: Config,
) -> list[dict[str, object]]:
    dimensions = (
        ("index", ("NIFTY", "SENSEX")),
        ("side", ("CE", "PE")),
        ("period", ("november_development", "december_comparative")),
        ("expiry_type", ("expiry", "non_expiry")),
        ("time_bucket", ("before_10", "after_10")),
    )
    output: list[dict[str, object]] = []
    for dimension, values in dimensions:
        for value in values:
            subset = [
                row for row in trades
                if (
                    row["index"] == value
                    if dimension == "index"
                    else row["side"] == value
                    if dimension == "side"
                    else row["period"] == value
                    if dimension == "period"
                    else ("expiry" if row["expiry_day"] else "non_expiry") == value
                    if dimension == "expiry_type"
                    else ("before_10" if datetime.fromisoformat(row["signal_timestamp"]).time() < time(10, 0) else "after_10") == value
                )
            ]
            metrics = _metric_rows(subset)
            output.append({
                "configuration": config.config_id,
                "group_type": dimension,
                "group_value": value,
                **metrics,
            })
    return output


def run_research(
    *,
    candle_dir: Path = DEFAULT_CANDLE_DIR,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    instrument_master: Path = DEFAULT_INSTRUMENT_MASTER,
    start_date: date = DEFAULT_START_DATE,
    end_date: date = DEFAULT_END_DATE,
    capital_inr: float = CAPITAL_INR,
) -> dict[str, Path]:
    data = load_replay_data(
        candle_dir=candle_dir,
        instrument_master=instrument_master,
        start_date=start_date,
        end_date=end_date,
    )
    configurations = (
        Config(),
        replace(Config(), config_id="slippage_0pct", slippage_rate=0.0),
        replace(Config(), config_id="slippage_0_10pct", slippage_rate=0.001),
        replace(Config(), config_id="slippage_0_50pct", slippage_rate=0.005),
        replace(Config(), config_id="slippage_1pct", slippage_rate=0.01),
        replace(Config(), config_id="hold_15m", hold_minutes=15),
        replace(Config(), config_id="hold_30m", hold_minutes=30),
        replace(Config(), config_id="hold_45m", hold_minutes=45),
        replace(Config(), config_id="target_1_5R", target_r=1.5),
        replace(Config(), config_id="target_3R", target_r=3.0),
        replace(Config(), config_id="stop_0_75ATR", stop_atr=0.75),
        replace(Config(), config_id="stop_1_5ATR", stop_atr=1.5),
    )

    trade_log: list[dict[str, object]] = []
    rejection_log: list[dict[str, object]] = []
    open_marks: list[dict[str, object]] = []
    summaries: list[dict[str, object]] = []
    groups: list[dict[str, object]] = []
    signal_features: dict[tuple[str, date], list[dict[str, object]]] = {}
    store_cache: dict[
        tuple[object, ...],
        NewTrialStore,
    ] = {}

    for config in configurations:
        indicator_key = (
            config.fast_ema,
            config.slow_ema,
            config.mean_ema,
            config.htf_minutes,
            config.rsi_length,
            config.macd_fast,
            config.macd_slow,
            config.macd_signal,
            config.atr_length,
            config.atr_baseline,
            config.adx_length,
            config.adx_smooth,
            config.trend_adx_threshold,
            config.range_adx_threshold,
            config.bb_length,
            config.bb_multiplier,
            config.bb_baseline,
            config.compression_multiplier,
            config.expansion_multiplier,
            config.min_ema_separation_atr,
            config.structure_separation_atr,
            config.volume_length,
            config.volume_multiplier,
            config.signal_volume_multiplier,
            config.minimum_signal_score,
            config.minimum_score_advantage,
            config.trend_reset_bars,
            config.structure_pivot,
            config.structure_break_buffer_atr,
            config.require_htf,
            config.require_volume,
            config.require_structure,
            config.require_adx,
        )
        store = store_cache.get(indicator_key)
        if store is None:
            store = _build_features(data, config)
            store_cache[indicator_key] = store
        trades, marks, rejects = _run_backtest(
            store,
            config,
            initial_capital=capital_inr,
        )
        for row in trades:
            row["experiment_type"] = "combined_portfolio"
        for row in rejects:
            row["experiment_type"] = "combined_portfolio"
        trade_log.extend(trades)
        rejection_log.extend(rejects)
        open_marks.extend(marks)
        metrics = _metric_rows(trades)
        summaries.append({
            "strategy": "newtrial",
            "configuration": config.config_id,
            "scope": "COMBINED",
            "tested_sessions": len(store.sessions),
            "rejected_signals": len(rejects),
            "open_positions": len(marks),
            "capital_inr": CAPITAL_INR,
            "slippage_rate_per_side": config.slippage_rate,
            "stop_atr": config.stop_atr,
            "target_r": config.target_r,
            "hold_minutes": config.hold_minutes or "squareoff",
            "minimum_signal_score": config.minimum_signal_score,
            "minimum_score_advantage": config.minimum_score_advantage,
            "require_htf": config.require_htf,
            "require_volume": config.require_volume,
            "require_structure": config.require_structure,
            "require_adx": config.require_adx,
            **metrics,
        })
        groups.extend(_group_summary(trades, config))
        if config.config_id == "baseline":
            signal_features = store.features

    signal_rows: list[dict[str, object]] = []
    for (index, session_date), features in sorted(signal_features.items()):
        for feature in features:
            if feature["new_signal"]:
                signal_rows.append({
                    "index": index,
                    "session_date": session_date.isoformat(),
                    "timestamp": feature["timestamp"].isoformat(sep=" "),
                    "side": feature["new_signal"],
                    "bull_score": feature["bull_score"],
                    "bear_score": feature["bear_score"],
                    "score_difference": feature["score_difference"],
                    "htf_bull": feature["htf_bull"],
                    "htf_bear": feature["htf_bear"],
                    "external_structure": feature["external_structure"],
                    "range_bound": feature["range_bound"],
                    "compression": feature["compression"],
                    "directional_regime": feature["directional_regime"],
                })

    assumptions = [
        {"assumption": "source", "value": "Pasted AMIE/Adaptive Market Intelligence Engine Pine indicator implementation, adapted as a separate Python replay."},
        {"assumption": "entries", "value": "Completed 1-minute index bars only. One new AMIE confirmed-trend signal; entry at next valid option open within one minute."},
        {"assumption": "filters", "value": "EMA21/50, session VWAP/EMA20 location, RSI>52 or <48, MACD histogram sign, 4-hour HTF proxy, ADX22/DMI, 20-volume participation, external structure, 86 score and 25 score advantage."},
        {"assumption": "structure", "value": "Major highs/lows use 8-bar pivots on completed 1-minute bars. External structure is bullish/bearish after confirmed close beyond the prior major swing level plus 0.05 ATR."},
        {"assumption": "exits", "value": "Baseline stop 1 ATR, target 2R, stop wins if both are crossed in one underlying candle, and 15:20 session square-off. Hold-time variants use time exits."},
        {"assumption": "execution", "value": "Nearest-expiry ATM CE/PE, two lots, 0.25% adverse per-side baseline slippage, existing Zerodha fee schedule, 40,000 INR starting equity, one open position in the combined replay."},
        {"assumption": "htf", "value": "The Pine 240-minute timeframe is approximated by completed 240-minute aggregate index bars across the replay. It is not a broker-provided higher-timeframe feed."},
        {"assumption": "validation", "value": "November and December are development/comparative data only. No claim of live or out-of-sample edge."},
    ]
    coverage = []
    for session_date, (source_file, complete) in sorted(
        {session_date: (path.name, complete) for session_date, path, complete in data.sessions}.items()
    ):
        coverage.append({
            "session_date": session_date.isoformat(),
            "source_file": source_file,
            "session_complete": complete,
        })

    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        "summary": output_dir / "configuration_summary.csv",
        "trades": output_dir / "trade_log.csv",
        "rejections": output_dir / "rejections.csv",
        "open_marks": output_dir / "open_marks.csv",
        "groups": output_dir / "group_summary.csv",
        "signals": output_dir / "signal_log.csv",
        "coverage": output_dir / "coverage.csv",
        "assumptions": output_dir / "assumptions.csv",
    }
    _write_csv(outputs["summary"], summaries)
    _write_csv(outputs["trades"], trade_log)
    _write_csv(outputs["rejections"], rejection_log)
    _write_csv(outputs["open_marks"], open_marks)
    _write_csv(outputs["groups"], groups)
    _write_csv(outputs["signals"], signal_rows)
    _write_csv(outputs["coverage"], coverage)
    _write_csv(outputs["assumptions"], assumptions)
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the isolated AMIE Pine-derived newtrial replay."
    )
    parser.add_argument("--candle-dir", type=Path, default=DEFAULT_CANDLE_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--instrument-master", type=Path, default=DEFAULT_INSTRUMENT_MASTER)
    parser.add_argument("--start-date", type=date.fromisoformat, default=DEFAULT_START_DATE)
    parser.add_argument("--end-date", type=date.fromisoformat, default=DEFAULT_END_DATE)
    parser.add_argument("--capital-inr", type=float, default=CAPITAL_INR)
    args = parser.parse_args()
    outputs = run_research(
        candle_dir=args.candle_dir,
        output_dir=args.output_dir,
        instrument_master=args.instrument_master,
        start_date=args.start_date,
        end_date=args.end_date,
        capital_inr=args.capital_inr,
    )
    for name, path in outputs.items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
