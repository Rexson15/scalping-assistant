"""Isolated paper-only research runner for NEWKING V3 candidates."""

import argparse
import csv
import json
import math
import random
import statistics
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Mapping, Sequence

import kingmaker_momentum_scalper as phase1
import kingmaker_strategy as km
import phase2_strategy_optimization as p2
from backtest_rexjesusstratergy import DEFAULT_INSTRUMENT_MASTER
from strategy_variant_common import (
    DEFAULT_CANDLE_DIR,
    DEFAULT_END_DATE,
    DEFAULT_START_DATE,
    ReplayData,
    load_replay_data,
)


WORKSPACE = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = WORKSPACE / "data" / "newking_v3_research"
PREVIOUS_RESEARCH_DIR = WORKSPACE / "data" / "newking_research"
V2_DIR = WORKSPACE / "data" / "newking_v2"
ENTRY_START = time(10, 0)
ENTRY_END = time(14, 30)
FORCE_EXIT_TIME = time(15, 20)
INITIAL_CAPITAL = 40_000.0
SLIPPAGE_RATES = (0.0025, 0.005, 0.01)
TIME_BINS = (
    ("10:00-10:30", time(10, 0), time(10, 30)),
    ("10:30-11:00", time(10, 30), time(11, 0)),
    ("11:00-11:30", time(11, 0), time(11, 30)),
    ("11:30-12:00", time(11, 30), time(12, 0)),
    ("12:00-12:30", time(12, 0), time(12, 30)),
    ("12:30-13:00", time(12, 30), time(13, 0)),
    ("13:00-13:30", time(13, 0), time(13, 30)),
    ("13:30-14:00", time(13, 30), time(14, 0)),
    ("14:00-14:30", time(14, 0), time(14, 30)),
)
MONEYNESS = (
    ("ATM", 0),
    ("one_step_ITM", 1),
    ("one_step_OTM", -1),
    ("two_step_OTM", -2),
)


@dataclass(frozen=True)
class ResearchConfig:
    config_id: str
    setup: str = "breakout"
    lookback: int = 3
    use_5m_supertrend: bool = True
    moneyness: str = "ATM"
    stop_mode: str = "confirmed_swing"
    target_r: float = 2.0
    max_hold_minutes: int = 15
    lots: int = 1
    slippage_rate: float = 0.0025
    entry_filter: str = ""
    option_confirmation: str = ""
    exit_variant: str = "bracket"
    risk_controlled: bool = False


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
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


def _float(row: Mapping[str, object], key: str) -> float | None:
    try:
        value = row.get(key)
        if value in (None, ""):
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _stamp(value: object) -> datetime:
    return datetime.fromisoformat(str(value))


def _entry_time_allowed(value: datetime) -> bool:
    return ENTRY_START <= value.time() <= ENTRY_END


def _bar_exit_reason(
    side: str,
    *,
    high: float,
    low: float,
    stop: float,
    target: float,
) -> str | None:
    stop_hit = low <= stop if side == "CE" else high >= stop
    target_hit = high >= target if side == "CE" else low <= target
    if stop_hit:
        return "STOP_LOSS"
    if target_hit:
        return "TARGET"
    return None


def _truth(value: object) -> bool:
    return value is True or str(value).strip().lower() in ("true", "1", "yes")


def _rolling_mean(values: Sequence[float | None], length: int) -> list[float | None]:
    result: list[float | None] = [None] * len(values)
    for index in range(length - 1, len(values)):
        window = values[index - length + 1:index + 1]
        if all(value is not None for value in window):
            result[index] = statistics.mean(float(value) for value in window)
    return result


def _dmi(
    bars: Sequence[Mapping[str, object]],
    length: int = 14,
) -> tuple[list[float | None], list[float | None]]:
    plus = [0.0] * len(bars)
    minus = [0.0] * len(bars)
    true_range = [0.0] * len(bars)
    for index in range(1, len(bars)):
        current, previous = bars[index], bars[index - 1]
        high, low = float(current["high"]), float(current["low"])
        previous_high, previous_low = float(previous["high"]), float(previous["low"])
        previous_close = float(previous["close"])
        up_move = high - previous_high
        down_move = previous_low - low
        plus[index] = up_move if up_move > down_move and up_move > 0 else 0.0
        minus[index] = down_move if down_move > up_move and down_move > 0 else 0.0
        true_range[index] = max(
            high - low, abs(high - previous_close), abs(low - previous_close),
        )
    plus_di: list[float | None] = [None] * len(bars)
    minus_di: list[float | None] = [None] * len(bars)
    if len(bars) <= length:
        return plus_di, minus_di
    smooth_tr = sum(true_range[1:length + 1])
    smooth_plus = sum(plus[1:length + 1])
    smooth_minus = sum(minus[1:length + 1])
    for index in range(length, len(bars)):
        if index > length:
            smooth_tr += true_range[index] - smooth_tr / length
            smooth_plus += plus[index] - smooth_plus / length
            smooth_minus += minus[index] - smooth_minus / length
        if smooth_tr > 0:
            plus_di[index] = 100 * smooth_plus / smooth_tr
            minus_di[index] = 100 * smooth_minus / smooth_tr
    return plus_di, minus_di


def _macd_histogram(closes: Sequence[float]) -> list[float | None]:
    fast = p2._ema(closes, 12)
    slow = p2._ema(closes, 26)
    line = [
        float(fast[index]) - float(slow[index])
        if fast[index] is not None and slow[index] is not None else None
        for index in range(len(closes))
    ]
    valid_start = next((i for i, value in enumerate(line) if value is not None), None)
    result: list[float | None] = [None] * len(closes)
    if valid_start is None:
        return result
    macd_values = [float(value) for value in line[valid_start:]]
    signal = p2._ema(macd_values, 9)
    for offset, signal_value in enumerate(signal):
        position = valid_start + offset
        if signal_value is not None and line[position] is not None:
            result[position] = float(line[position]) - signal_value
    return result


def _valid_option(
    row: Mapping[str, str],
    *,
    require_volume: bool,
) -> bool:
    try:
        open_price, high, low, close = (
            float(row.get(name) or 0)
            for name in ("open", "high", "low", "close")
        )
        volume = float(row.get("volume") or 0)
        partial = int(row.get("partial") or 0)
    except (TypeError, ValueError):
        return False
    return (
        min(open_price, high, low, close) > 0
        and high >= low
        and volume >= 0
        and (not require_volume or volume > 0)
        and partial == 0
    )


def _build_option_series(
    data: ReplayData,
) -> tuple[
    dict[tuple[str, str, date], list[dict[str, str]]],
    dict[tuple[str, str, date], list[datetime]],
    dict[tuple[str, str, date], bool],
]:
    grouped: dict[tuple[str, str, date], list[dict[str, str]]] = defaultdict(list)
    for (index, symbol), rows in data.rows_by_symbol.items():
        for row in rows:
            if row.get("option_type") not in ("CE", "PE"):
                continue
            stamp = _stamp(row["timestamp"])
            grouped[index, symbol, stamp.date()].append(row)
    series: dict[tuple[str, str, date], list[dict[str, str]]] = {}
    times: dict[tuple[str, str, date], list[datetime]] = {}
    volume_reliable: dict[tuple[str, str, date], bool] = {}
    for key, rows in grouped.items():
        ordered = sorted(rows, key=lambda row: row["timestamp"])
        deduplicated: list[dict[str, str]] = []
        for row in ordered:
            if deduplicated and row["timestamp"] == deduplicated[-1]["timestamp"]:
                if float(row.get("volume") or 0) > float(deduplicated[-1].get("volume") or 0):
                    deduplicated[-1] = row
            else:
                deduplicated.append(row)
        series[key] = deduplicated
        times[key] = [_stamp(row["timestamp"]) for row in deduplicated]
        volume_reliable[key] = any(float(row.get("volume") or 0) > 0 for row in deduplicated)
    return series, times, volume_reliable


def _confirmed_swings(
    bars: Sequence[Mapping[str, object]],
    length: int,
) -> tuple[list[float | None], list[float | None]]:
    latest_low: list[float | None] = [None] * len(bars)
    latest_high: list[float | None] = [None] * len(bars)
    low_value: float | None = None
    high_value: float | None = None
    for index in range(len(bars)):
        center = index - length
        if center >= length:
            window = bars[center - length:center + length + 1]
            pivot_low = float(bars[center]["low"])
            pivot_high = float(bars[center]["high"])
            if pivot_low <= min(float(row["low"]) for row in window):
                low_value = pivot_low
            if pivot_high >= max(float(row["high"]) for row in window):
                high_value = pivot_high
        latest_low[index] = low_value
        latest_high[index] = high_value
    return latest_low, latest_high


def _build_continuous_features(
    data: ReplayData,
) -> tuple[
    dict[tuple[str, date], list[dict[str, object]]],
    dict[tuple[str, str, date], list[dict[str, object]]],
]:
    """Calculate indicator series across sessions; structure lookbacks reset daily."""
    features_by_day: dict[tuple[str, date], list[dict[str, object]]] = {}
    five_minute_direction: dict[str, list[tuple[datetime, int | None]]] = {}
    for index in ("NIFTY", "SENSEX"):
        all_five: list[dict[str, object]] = []
        for session_date in sorted({day for name, day in data.index_bars if name == index}):
            bars = sorted(
                (dict(row) for row in data.index_bars[index, session_date]
                 if not int(row.get("partial") or 0)),
                key=lambda row: row["timestamp"],
            )
            all_five.extend(km.aggregate_bars(bars, 5))
        five_indicators = km.calculate_indicators(all_five)
        five_minute_direction[index] = [
            (item.timestamp, item.supertrend_direction) for item in five_indicators
        ]

    for index in ("NIFTY", "SENSEX"):
        day_bars: dict[date, list[dict[str, str]]] = {}
        ordered: list[dict[str, str]] = []
        for session_date in sorted({day for name, day in data.index_bars if name == index}):
            rows = sorted(
                (dict(row) for row in data.index_bars[index, session_date]
                 if not int(row.get("partial") or 0)),
                key=lambda row: row["timestamp"],
            )
            if len({row["timestamp"] for row in rows}) != len(rows):
                raise ValueError(f"Duplicate underlying minute bars: {index} {session_date}")
            day_bars[session_date] = rows
            ordered.extend(rows)
        if not ordered:
            continue
        closes = [float(row["close"]) for row in ordered]
        ema9, ema21, ema50 = (p2._ema(closes, length) for length in (9, 21, 50))
        atr14 = p2._atr(ordered, 14)
        adx14 = p2._adx(ordered, 14)
        plus_di, minus_di = _dmi(ordered, 14)
        macd = _macd_histogram(closes)
        indicators = km.calculate_indicators(ordered)
        widths: list[float | None] = []
        for indicator in indicators:
            middle = (indicator.bollinger_upper + indicator.bollinger_lower) / 2 \
                if indicator.bollinger_upper is not None and indicator.bollinger_lower is not None else None
            widths.append(
                (indicator.bollinger_upper - indicator.bollinger_lower) / middle
                if middle is not None and middle > 0 else None
            )
        atr_baseline = _rolling_mean(atr14, 50)
        width_baseline = _rolling_mean(widths, 50)
        daily_offsets: dict[date, tuple[int, int]] = {}
        offset = 0
        for session_date, bars in day_bars.items():
            daily_offsets[session_date] = (offset, offset + len(bars))
            offset += len(bars)
        for session_date, (lo, _) in daily_offsets.items():
            local = day_bars[session_date]
            local_swings = {
                3: _confirmed_swings(local, 3),
                8: _confirmed_swings(local, 8),
            }
            output: list[dict[str, object]] = []
            st_ends = five_minute_direction[index]
            st_times = [item[0] for item in st_ends]
            for local_index, row in enumerate(local):
                position = lo + local_index
                stamp = _stamp(row["timestamp"])
                decision_time = stamp + timedelta(minutes=1)
                st_index = bisect_right(st_times, decision_time) - 1
                st_direction = st_ends[st_index][1] if st_index >= 0 else None
                width, width_avg = widths[position], width_baseline[position]
                atr_value, atr_avg = atr14[position], atr_baseline[position]
                range_value = float(row["high"]) - float(row["low"])
                body = abs(float(row["close"]) - float(row["open"]))
                close_position = (
                    (float(row["close"]) - float(row["low"])) / range_value
                    if range_value > 0 else None
                )
                previous = local[max(0, local_index - 10):local_index]
                previous3 = previous[-3:] if local_index >= 3 else []
                previous5 = previous[-5:] if local_index >= 5 else []
                previous10 = previous[-10:] if local_index >= 10 else []
                bar_history = local[max(0, local_index - 2):local_index + 1]
                bullish_strong = [
                    float(item["close"]) > float(item["open"])
                    and (
                        float(item["close"]) - float(item["open"])
                    ) / max(float(item["high"]) - float(item["low"]), 1e-12) >= 0.55
                    and (float(item["close"]) - float(item["low"]))
                    / max(float(item["high"]) - float(item["low"]), 1e-12) >= 0.55
                    for item in bar_history
                ]
                bearish_strong = [
                    float(item["close"]) < float(item["open"])
                    and (
                        float(item["open"]) - float(item["close"])
                    ) / max(float(item["high"]) - float(item["low"]), 1e-12) >= 0.55
                    and (float(item["high"]) - float(item["close"]))
                    / max(float(item["high"]) - float(item["low"]), 1e-12) >= 0.55
                    for item in bar_history
                ]
                directional_streak = 0
                bullish = float(row["close"]) > float(row["open"])
                for prior_bar in reversed(local[:local_index + 1]):
                    prior_range = float(prior_bar["high"]) - float(prior_bar["low"])
                    prior_body = abs(float(prior_bar["close"]) - float(prior_bar["open"]))
                    prior_close_position = (
                        (float(prior_bar["close"]) - float(prior_bar["low"])) / prior_range
                        if prior_range else 0.0
                    )
                    strong = (
                        prior_body / max(prior_range, 1e-12) >= 0.55
                        and (
                            prior_close_position >= 0.55 if bullish
                            else prior_close_position <= 0.45
                        )
                    )
                    same_direction = (
                        float(prior_bar["close"]) > float(prior_bar["open"])
                        if bullish else float(prior_bar["close"]) < float(prior_bar["open"])
                    )
                    if not strong or not same_direction:
                        break
                    directional_streak += 1
                latest3_low, latest3_high = local_swings[3]
                latest8_low, latest8_high = local_swings[8]
                output.append({
                    "index": index,
                    "session_date": session_date,
                    "timestamp": stamp,
                    "decision_time": decision_time,
                    "open": float(row["open"]),
                    "high": float(row["high"]),
                    "low": float(row["low"]),
                    "close": float(row["close"]),
                    "ema9": ema9[position],
                    "ema21": ema21[position],
                    "ema50": ema50[position],
                    "ema9_prior": ema9[position - 1] if position > 0 else None,
                    "rsi14": indicators[position].rsi,
                    "macd_histogram": macd[position],
                    "macd_histogram_prior": macd[position - 1] if position > 0 else None,
                    "adx14": adx14[position],
                    "adx14_prior3": adx14[position - 3] if position >= 3 else None,
                    "plus_di": plus_di[position],
                    "minus_di": minus_di[position],
                    "atr14": atr_value,
                    "atr14_prior": atr14[position - 1] if position > 0 else None,
                    "atr_baseline_sma50": atr_avg,
                    "atr_expansion_ratio": atr_value / atr_avg if atr_value is not None and atr_avg else None,
                    "atr_expansion": (
                        range_value / atr14[position - 1]
                        if position > 0 and atr14[position - 1] else None
                    ),
                    "bb_upper": indicators[position].bollinger_upper,
                    "bb_lower": indicators[position].bollinger_lower,
                    "bb_width": width,
                    "bb_width_baseline_sma50": width_avg,
                    "bb_compressed": (
                        width < 0.75 * width_avg
                        if width is not None and width_avg is not None else None
                    ),
                    "bb_expanding": (
                        width > widths[position - 1]
                        if width is not None and position > 0 and widths[position - 1] is not None
                        else False
                    ),
                    "bb_squeeze_recent": any(
                        widths[prior] is not None
                        and width_baseline[prior] is not None
                        and widths[prior] <= width_baseline[prior] * 0.75
                        for prior in range(max(0, position - 5), position)
                    ),
                    "supertrend_5m_direction": st_direction,
                    "range": range_value,
                    "body_ratio": body / range_value if range_value else 0.0,
                    "close_position": close_position,
                    "roc3": (
                        float(row["close"]) / float(local[local_index - 3]["close"]) - 1
                        if local_index >= 3 and float(local[local_index - 3]["close"]) else None
                    ),
                    "roc1": (
                        float(row["close"]) / float(local[local_index - 1]["close"]) - 1
                        if local_index >= 1 and float(local[local_index - 1]["close"]) else None
                    ),
                    "roc5": (
                        float(row["close"]) / float(local[local_index - 5]["close"]) - 1
                        if local_index >= 5 and float(local[local_index - 5]["close"]) else None
                    ),
                    "previous_high": {
                        n: max(float(item["high"]) for item in prior)
                        if len(prior) == n else None
                        for n, prior in ((3, previous3), (5, previous5), (10, previous10))
                    },
                    "previous_low": {
                        n: min(float(item["low"]) for item in prior)
                        if len(prior) == n else None
                        for n, prior in ((3, previous3), (5, previous5), (10, previous10))
                    },
                    "internal_swing_low": latest3_low[local_index],
                    "internal_swing_high": latest3_high[local_index],
                    "major_swing_low": latest8_low[local_index],
                    "major_swing_high": latest8_high[local_index],
                    "three_strong_bullish": len(bullish_strong) == 3 and all(bullish_strong),
                    "three_strong_bearish": len(bearish_strong) == 3 and all(bearish_strong),
                    "consecutive_directional_candles": directional_streak,
                    "session_complete": data.complete_dates.get(session_date, False),
                })
            features_by_day[index, session_date] = output
    return features_by_day, {}


class OptionFeatureEngine:
    def __init__(
        self,
        data: ReplayData,
        underlying_closes: Mapping[tuple[str, datetime], float],
    ) -> None:
        self.data = data
        self.underlying_closes = underlying_closes
        self.contracts: dict[
            tuple[str, str],
            tuple[
                list[Mapping[str, str]], list[datetime],
                list[float | None], list[float | None],
            ],
        ] = {}

    def at(
        self,
        index: str,
        symbol: str,
        stamp: datetime,
    ) -> dict[str, object]:
        contract = (index, symbol)
        if contract not in self.contracts:
            rows = sorted(
                self.data.rows_by_symbol.get(contract, ()),
                key=lambda row: row["timestamp"],
            )
            valid = [row for row in rows if _valid_option(row, require_volume=False)]
            closes = [float(row["close"]) for row in valid]
            self.contracts[contract] = (
                valid,
                [_stamp(row["timestamp"]) for row in valid],
                p2._ema(closes, 9),
                p2._ema(closes, 21),
            )
        rows, times, ema9, ema21 = self.contracts[contract]
        position = bisect_left(times, stamp)
        if position >= len(rows) or times[position] != stamp:
            return {}
        row = rows[position]

        def contiguous_bars(length: int) -> bool:
            return position >= length and all(
                times[position - lag] == stamp - timedelta(minutes=lag)
                for lag in range(1, length + 1)
            )

        prior1 = float(rows[position - 1]["close"]) if contiguous_bars(1) else None
        prior3 = float(rows[position - 3]["close"]) if contiguous_bars(3) else None
        prior5 = float(rows[position - 5]["close"]) if contiguous_bars(5) else None
        prior3_high = (
            max(float(rows[position - lag]["high"]) for lag in (1, 2, 3))
            if contiguous_bars(3) else None
        )
        relative_volume = None
        if (
            contiguous_bars(20)
            and float(row.get("volume") or 0) > 0
            and all(float(rows[position - lag].get("volume") or 0) > 0 for lag in range(1, 21))
        ):
            prior_average = statistics.mean(
                float(rows[position - lag]["volume"]) for lag in range(1, 21)
            )
            if prior_average > 0:
                relative_volume = float(row["volume"]) / prior_average
        sensitivity = None
        if contiguous_bars(19):
            paired = [
                (
                    self.underlying_closes.get((index, times[position - lag])),
                    float(rows[position - lag]["close"]),
                )
                for lag in range(20)
            ]
            if all(spot is not None for spot, _ in paired):
                spots = [float(spot) for spot, _ in paired if spot is not None]
                premiums = [premium for _, premium in paired]
                mean_spot, mean_premium = statistics.mean(spots), statistics.mean(premiums)
                variance = sum((spot - mean_spot) ** 2 for spot in spots)
                if variance > 0:
                    sensitivity = abs(sum(
                        (spot - mean_spot) * (premium - mean_premium)
                        for spot, premium in zip(spots, premiums)
                    ) / variance)
        price_range = float(row["high"]) - float(row["low"])
        current_close = float(row["close"])
        current_roc1 = current_close / prior1 - 1 if prior1 else None
        prior_roc1 = (
            float(rows[position - 1]["close"]) / float(rows[position - 2]["close"]) - 1
            if contiguous_bars(2) and float(rows[position - 2]["close"]) else None
        )
        return {
            "option_ema9": ema9[position],
            "option_ema21": ema21[position],
            "option_roc1": current_roc1,
            "option_roc3": current_close / prior3 - 1 if prior3 else None,
            "option_roc5": current_close / prior5 - 1 if prior5 else None,
            "option_relative_volume": relative_volume,
            "option_volume": _float(row, "volume"),
            "option_premium_breakout_3": (
                current_close > prior3_high if prior3_high is not None else None
            ),
            "option_body_ratio": (
                abs(current_close - float(row["open"])) / price_range
                if price_range else None
            ),
            "option_price_acceleration": (
                current_roc1 - prior_roc1
                if current_roc1 is not None and prior_roc1 is not None else None
            ),
            "empirical_option_sensitivity_per_index_point": sensitivity,
        }


def build_configs() -> tuple[ResearchConfig, ...]:
    configs = [
        ResearchConfig("baseline"),
        ResearchConfig("breakout_5", lookback=5),
        ResearchConfig("breakout_10", lookback=10),
        ResearchConfig("first_ema_pullback", setup="first_pullback"),
        ResearchConfig(
            "original_pullback", setup="original_pullback",
            stop_mode="setup", max_hold_minutes=10, exit_variant="original",
        ),
        ResearchConfig("supertrend_disabled", use_5m_supertrend=False),
        ResearchConfig("stop_1atr", stop_mode="atr_1"),
        ResearchConfig("stop_1_5atr", stop_mode="atr_1_5"),
        ResearchConfig("stop_2atr", stop_mode="atr_2"),
        ResearchConfig("target_1_5r", target_r=1.5),
        ResearchConfig("target_2_5r", target_r=2.5),
        ResearchConfig("hold_5m", max_hold_minutes=5),
        ResearchConfig("hold_10m", max_hold_minutes=10),
        ResearchConfig("strike_one_step_itm", moneyness="one_step_ITM"),
        ResearchConfig("strike_one_step_otm", moneyness="one_step_OTM"),
        ResearchConfig("strike_two_step_otm", moneyness="two_step_OTM"),
        ResearchConfig("reject_premium_10pct_5m", entry_filter="premium_10"),
        ResearchConfig("reject_premium_15pct_5m", entry_filter="premium_15"),
        ResearchConfig("reject_distance_ema21_1_5atr", entry_filter="ema21_1_5atr"),
        ResearchConfig("reject_range_over_2atr", entry_filter="range_2atr"),
        ResearchConfig("reject_after_3_strong_candles", entry_filter="three_strong"),
        ResearchConfig("option_confirmation_roc3", option_confirmation="roc3_positive"),
        ResearchConfig("option_confirmation_rvol_1_2", option_confirmation="relative_volume_1_2"),
        ResearchConfig("option_confirmation_ema9_21", option_confirmation="ema9_above_21"),
        ResearchConfig("option_confirmation_premium_breakout", option_confirmation="premium_breakout_3"),
        ResearchConfig("two_lots", lots=2),
        ResearchConfig("slippage_0_50pct", slippage_rate=0.005),
        ResearchConfig("slippage_1pct", slippage_rate=0.01),
        ResearchConfig("risk_controlled", risk_controlled=True),
        ResearchConfig("exit_breakeven_1r", exit_variant="breakeven_1r"),
        ResearchConfig("exit_trail_ema9", exit_variant="trail_ema9"),
        ResearchConfig("exit_trail_swing", exit_variant="trail_swing"),
        ResearchConfig("exit_supertrend_reversal", exit_variant="supertrend_reversal"),
        ResearchConfig("exit_no_progress_3m", exit_variant="no_progress_3m"),
    ]
    return tuple(configs)


def _mandatory_side(
    feature: Mapping[str, object],
    *,
    use_5m_supertrend: bool,
) -> str | None:
    if feature["bb_compressed"] is not False:
        return None
    close, ema9, ema21 = (
        _float(feature, key) for key in ("close", "ema9", "ema21")
    )
    ema9_prior = _float(feature, "ema9_prior")
    adx = _float(feature, "adx14")
    plus_di, minus_di = _float(feature, "plus_di"), _float(feature, "minus_di")
    if (
        close is None or ema9 is None or ema21 is None or ema9_prior is None
        or adx is None or plus_di is None or minus_di is None
    ):
        return None
    if (
        ema9 > ema21 and close > ema9 and ema9 > ema9_prior
        and plus_di > minus_di and adx >= 20
        and (not use_5m_supertrend or feature["supertrend_5m_direction"] == 1)
    ):
        return "CE"
    if (
        ema9 < ema21 and close < ema9 and ema9 < ema9_prior
        and minus_di > plus_di and adx >= 20
        and (not use_5m_supertrend or feature["supertrend_5m_direction"] == -1)
    ):
        return "PE"
    return None


def _breakout_signals(
    features: Sequence[Mapping[str, object]],
    config: ResearchConfig,
) -> dict[int, tuple[str, float | None]]:
    signals: dict[int, tuple[str, float | None]] = {}
    for index, feature in enumerate(features):
        side = _mandatory_side(feature, use_5m_supertrend=config.use_5m_supertrend)
        atr = _float(feature, "atr14")
        previous = feature["previous_high"]
        if side is None or atr is None or atr <= 0:
            continue
        body = _float(feature, "body_ratio") or 0.0
        close_position = _float(feature, "close_position")
        if body < 0.55 or close_position is None:
            continue
        if side == "CE":
            level = _float({"value": previous[config.lookback]}, "value")
            correct_body = (
                float(feature["close"]) > float(feature["open"])
                and close_position >= 0.55
            )
            breakout = (
                level is not None
                and float(feature["close"]) > level + 0.05 * atr
            )
            stop = _float(feature, "internal_swing_low")
        else:
            level = _float({"value": feature["previous_low"][config.lookback]}, "value")
            correct_body = (
                float(feature["close"]) < float(feature["open"])
                and close_position <= 0.45
            )
            breakout = (
                level is not None
                and float(feature["close"]) < level - 0.05 * atr
            )
            stop = _float(feature, "internal_swing_high")
        if correct_body and breakout:
            signals[index] = (side, stop)
    return signals


def _first_pullback_signals(
    features: Sequence[Mapping[str, object]],
    *,
    use_5m_supertrend: bool,
) -> dict[int, tuple[str, float | None]]:
    signals: dict[int, tuple[str, float | None]] = {}
    active_side: str | None = None
    pullback_used = False
    awaiting_confirmation = False
    pullback_in_progress = False
    rejection_high: float | None = None
    rejection_low: float | None = None
    pullback_stop: float | None = None
    for index, feature in enumerate(features):
        ema9, ema21 = _float(feature, "ema9"), _float(feature, "ema21")
        atr = _float(feature, "atr14")
        if ema9 is None or ema21 is None or atr is None or atr <= 0:
            continue
        aligned_side = "CE" if ema9 > ema21 else "PE" if ema9 < ema21 else None
        if aligned_side != active_side:
            active_side = aligned_side
            pullback_used = False
            awaiting_confirmation = False
            pullback_in_progress = False
            rejection_high = rejection_low = pullback_stop = None
        if active_side is None:
            continue
        if awaiting_confirmation:
            close = float(feature["close"])
            if (
                active_side == "CE" and close < ema21
                or active_side == "PE" and close > ema21
            ):
                awaiting_confirmation = False
                rejection_high = rejection_low = pullback_stop = None
                pullback_in_progress = False
                continue
            mandatory_side = _mandatory_side(
                feature, use_5m_supertrend=use_5m_supertrend,
            )
            if mandatory_side != active_side:
                continue
            if active_side == "CE" and rejection_high is not None and close > rejection_high:
                signals[index] = ("CE", pullback_stop)
                awaiting_confirmation = False
            elif active_side == "PE" and rejection_low is not None and close < rejection_low:
                signals[index] = ("PE", pullback_stop)
                awaiting_confirmation = False
            continue
        if pullback_used:
            continue
        close, open_price = float(feature["close"]), float(feature["open"])
        if active_side == "CE":
            held_ema21 = close >= ema21
            touches = min(abs(float(feature["low"]) - ema9), abs(float(feature["low"]) - ema21)) <= 0.20 * atr
            rejection = close > open_price and _float(feature, "close_position") is not None \
                and float(feature["close_position"]) >= 0.60
            if not held_ema21:
                pullback_in_progress = False
                continue
            if touches:
                pullback_in_progress = True
            if rejection and pullback_in_progress:
                rejection_high = float(feature["high"])
                rejection_low = float(feature["low"])
                pullback_stop = _float(feature, "internal_swing_low")
                pullback_used = True
                awaiting_confirmation = True
        else:
            held_ema21 = close <= ema21
            touches = min(abs(float(feature["high"]) - ema9), abs(float(feature["high"]) - ema21)) <= 0.20 * atr
            rejection = close < open_price and _float(feature, "close_position") is not None \
                and float(feature["close_position"]) <= 0.40
            if not held_ema21:
                pullback_in_progress = False
                continue
            if touches:
                pullback_in_progress = True
            if rejection and pullback_in_progress:
                rejection_high = float(feature["high"])
                rejection_low = float(feature["low"])
                pullback_stop = _float(feature, "internal_swing_high")
                pullback_used = True
                awaiting_confirmation = True
    return signals


def _setup_signals(
    feature_map: Mapping[tuple[str, date], Sequence[Mapping[str, object]]],
    config: ResearchConfig,
) -> dict[tuple[str, date], dict[int, tuple[str, float | None]]]:
    result: dict[tuple[str, date], dict[int, tuple[str, float | None]]] = {}
    for key, features in feature_map.items():
        if config.setup == "breakout":
            signals = _breakout_signals(features, config)
        elif config.setup == "first_pullback":
            signals = _first_pullback_signals(
                features, use_5m_supertrend=config.use_5m_supertrend,
            )
        elif config.setup == "original_pullback":
            original_config = phase1._base_config("C_pullback_continuation")
            original, _ = phase1._make_signals(
                "C_pullback_continuation", features, original_config,
            )
            signals = {
                position: (side, stop)
                for position, (side, stop, _) in original.items()
            }
        else:
            raise ValueError(f"Unknown setup {config.setup}")
        result[key] = signals
    return result


def _ema_distance_atr(feature: Mapping[str, object], key: str) -> float | None:
    close, ema, atr = (
        _float(feature, name) for name in ("close", key, "atr14")
    )
    return abs(close - ema) / atr if close is not None and ema is not None and atr else None


def _apply_entry_filters(
    config: ResearchConfig,
    feature: Mapping[str, object],
    option_feature: Mapping[str, object],
    side: str,
) -> str | None:
    premium_roc5 = _float(option_feature, "option_roc5")
    if config.entry_filter == "premium_10":
        if premium_roc5 is None:
            return "option_roc5_unavailable_for_filter"
        return "premium_up_10pct_in_prior_5m" if premium_roc5 >= 0.10 else None
    if config.entry_filter == "premium_15":
        if premium_roc5 is None:
            return "option_roc5_unavailable_for_filter"
        return "premium_up_15pct_in_prior_5m" if premium_roc5 >= 0.15 else None
    if config.entry_filter == "ema21_1_5atr":
        distance = _ema_distance_atr(feature, "ema21")
        if distance is None:
            return "ema21_distance_unavailable"
        return "distance_from_ema21_over_1_5atr" if distance is not None and distance > 1.5 else None
    if config.entry_filter == "range_2atr":
        atr = _float(feature, "atr14")
        if not atr:
            return "ATR_unavailable_for_range_filter"
        return "signal_range_over_2atr" if atr and float(feature["range"]) > 2 * atr else None
    if config.entry_filter == "three_strong":
        strong = feature["three_strong_bullish"] if side == "CE" else feature["three_strong_bearish"]
        return "three_consecutive_strong_directional_candles" if strong else None
    checks = {
        "roc3_positive": _float(option_feature, "option_roc3") is not None
        and float(option_feature["option_roc3"]) > 0,
        "relative_volume_1_2": _float(option_feature, "option_relative_volume") is not None
        and float(option_feature["option_relative_volume"]) >= 1.2,
        "ema9_above_21": (
            _float(option_feature, "option_ema9") is not None
            and _float(option_feature, "option_ema21") is not None
            and float(option_feature["option_ema9"]) > float(option_feature["option_ema21"])
        ),
        "premium_breakout_3": option_feature.get("option_premium_breakout_3") is True,
    }
    if config.option_confirmation:
        if not checks.get(config.option_confirmation, False):
            return f"option_confirmation_failed:{config.option_confirmation}"
    return None


def _audit_data_quality(
    data: ReplayData,
    feature_map: Mapping[tuple[str, date], Sequence[Mapping[str, object]]],
    option_series: Mapping[tuple[str, str, date], Sequence[Mapping[str, str]]],
) -> list[dict[str, object]]:
    audit: list[dict[str, object]] = []

    def add(check: str, severity: str, observed: object, handling: str) -> None:
        audit.append({
            "check": check,
            "severity": severity,
            "observed": observed,
            "handling": handling,
        })

    add(
        "archive_sessions",
        "info",
        f"{len(data.sessions)} sessions; {sum(complete for _, _, complete in data.sessions)} complete",
        "Incomplete sessions are flagged and trades are still restricted to valid observed bars.",
    )
    index_gaps = 0
    for rows in data.index_bars.values():
        timestamps = sorted(
            _stamp(row["timestamp"]) for row in rows
            if not int(row.get("partial") or 0)
        )
        index_gaps += sum(
            max(0, int((current - previous).total_seconds() // 60) - 1)
            for previous, current in zip(timestamps, timestamps[1:])
        )
    add(
        "missing_underlying_minutes",
        "warning" if index_gaps else "info",
        index_gaps,
        "Observed missing minutes are excluded from execution; indicators remain causal and no candles are synthesized.",
    )
    index_bars = [row for rows in data.index_bars.values() for row in rows]
    positive_index_volume = sum(float(row.get("volume") or 0) > 0 for row in index_bars)
    add(
        "index_volume_and_vwap",
        "warning" if positive_index_volume == 0 else "info",
        f"{positive_index_volume}/{len(index_bars)} index bars have positive volume",
        "No index VWAP or index relative volume is computed when source volume is absent; no synthetic volume or EMA proxy is used.",
    )
    option_bars = [row for rows in option_series.values() for row in rows]
    positive_option_volume = sum(float(row.get("volume") or 0) > 0 for row in option_bars)
    add(
        "option_volume_coverage",
        "info",
        f"{positive_option_volume}/{len(option_bars)} option bars have positive volume",
        "Option relative volume uses only actual contract volume and is missing when its contiguous 20-bar baseline is unavailable.",
    )
    raw_option_times: dict[tuple[str, str, date], list[datetime]] = defaultdict(list)
    for (index, symbol), rows in data.rows_by_symbol.items():
        for row in rows:
            if row.get("option_type") in ("CE", "PE"):
                stamp = _stamp(row["timestamp"])
                raw_option_times[index, symbol, stamp.date()].append(stamp)
    option_duplicate_timestamps = sum(
        len(stamps) - len(set(stamps)) for stamps in raw_option_times.values()
    )
    add(
        "duplicate_option_minutes",
        "warning" if option_duplicate_timestamps else "info",
        option_duplicate_timestamps,
        "Duplicate source timestamps are counted before per-contract de-duplication; duplicate bars are resolved by retaining the highest-volume observation.",
    )
    day_first_features = [
        rows[0] for rows in feature_map.values() if rows
    ]
    warmed = sum(
        row.get("ema50") is not None
        and row.get("adx14") is not None
        and row.get("atr14") is not None
        for row in day_first_features
    )
    add(
        "cross_session_indicator_warmup",
        "info",
        f"{warmed}/{len(day_first_features)} session starts have EMA50, ADX14 and ATR14 ready",
        "V3 indicator arrays are computed chronologically across archived sessions; intraday breakout/swing lookbacks reset each session.",
    )
    eligible_features = [
        row for rows in feature_map.values() for row in rows
        if _entry_time_allowed(row["decision_time"])
    ]
    adx_values = [row for row in eligible_features if row.get("adx14_prior3") is not None and row.get("adx14") is not None]
    adx_rising = sum(float(row["adx14"]) > float(row["adx14_prior3"]) for row in adx_values)
    atr_values = [row for row in eligible_features if row.get("atr_expansion_ratio") is not None]
    atr_expanding = sum(float(row["atr_expansion_ratio"]) >= 1.1 for row in atr_values)
    add(
        "adx_rising_feature",
        "info",
        f"{adx_rising}/{len(adx_values)} eligible bars have ADX rising over 3 minutes",
        "Use the corrected continuous ADX series; missing warm-up values are excluded, not coerced to false.",
    )
    add(
        "atr_expansion_feature",
        "info",
        f"{atr_expanding}/{len(atr_values)} eligible bars have ATR14/SMA50(ATR14) >= 1.1",
        "Expansion is defined as current Wilder ATR14 divided by its trailing 50-valid-bar mean; range/ATR is logged separately.",
    )

    event_metrics = _read_csv(PREVIOUS_RESEARCH_DIR / "feature_predictive_metrics.csv")
    for predictor in ("adx_rising", "atr_expansion_ge_1_1"):
        row = next(
            (item for item in event_metrics
             if item.get("predictor") == predictor and item.get("label") == "10pct_5m"),
            None,
        )
        if row:
            add(
                f"prior_{predictor}_constant_test",
                "warning",
                f"true_n={row.get('condition_true_n')}; false_n={row.get('condition_false_n')}; p={row.get('p_value')}; q={row.get('q_value_bh')}",
                "The prior predictor was constant and its normal-approximation p-value is invalid; V3 emits no p-value for constant features.",
            )
    prior_rejections = _read_csv(PREVIOUS_RESEARCH_DIR / "exit_research_rejections.csv")
    swing_rows = [
        row for row in prior_rejections
        if row.get("scenario") == "confirmed_swing_target_2.0_hold_15m_slip_0.0025"
    ]
    swing_reasons = Counter(row.get("reason", "") for row in swing_rows)
    if swing_rows:
        add(
            "prior_swing_replay_skips",
            "info",
            f"{len(swing_rows)} skipped: {dict(swing_reasons)}",
            "These are portfolio replay overlaps (not invalid swing levels); V3 logs stop-validation failures separately from portfolio constraints.",
        )
    prior_summary = _read_csv(PREVIOUS_RESEARCH_DIR / "strategy_summary.csv")
    prior_trades = _read_csv(PREVIOUS_RESEARCH_DIR / "strategy_trade_log.csv")
    reconciliation_rows = []
    for summary in prior_summary:
        scenario = summary.get("scenario", "")
        population = [
            row for row in prior_trades
            if row.get("research_scenario") == scenario
        ]
        if population:
            actual_net = sum(float(row.get("net_pnl_inr") or 0) for row in population)
            reconciliation_rows.append(
                f"{scenario}: n={len(population)}/{summary.get('trades')}, "
                f"net={actual_net:.2f}/{float(summary.get('net_pnl_inr') or 0):.2f}"
            )
    add(
        "prior_pnl_population_reconciliation",
        "info",
        "; ".join(reconciliation_rows[:5]) if reconciliation_rows else "prior trade ledger unavailable",
        "V3 summaries are recomputed from one immutable trade population per configuration and reconciled to its trade log.",
    )
    old_v2_trades = _read_csv(V2_DIR / "trade_log.csv")
    old_snapshots = _read_csv(V2_DIR / "indicator_snapshot.csv")
    snapshot_keys = {
        (
            row.get("index"), row.get("session_date"), row.get("timestamp"), row.get("side")
        )
        for row in old_snapshots
    }
    matched = 0
    available = 0
    for trade in old_v2_trades:
        stamp = trade.get("signal_timestamp") or trade.get("entry_timestamp")
        if not stamp:
            continue
        available += 1
        key = (
            trade.get("index"), trade.get("session_date"), stamp, trade.get("side")
        )
        matched += key in snapshot_keys
    add(
        "prior_indicator_snapshot_trade_match",
        "info",
        f"{matched}/{available} prior V2 trade rows match snapshots on index/date/signal-time/side",
        "V3 snapshots are generated from the same feature object and signal timestamp used to create each order candidate.",
    )
    volume_matches = 0
    volume_available = 0
    series_by_contract = {
        (index, symbol, session_date): rows
        for (index, symbol, session_date), rows in option_series.items()
    }
    for trade in old_v2_trades:
        key = (
            trade.get("index"), trade.get("option_symbol"),
            date.fromisoformat(trade["session_date"]) if trade.get("session_date") else None,
        )
        stamp = trade.get("entry_timestamp")
        rows = series_by_contract.get(key, [])
        row = next((item for item in rows if item.get("timestamp") == stamp), None)
        if row is not None:
            volume_available += 1
            volume_matches += float(row.get("volume") or 0) > 0
    add(
        "prior_v2_trade_option_volume",
        "info",
        f"{volume_matches}/{volume_available} matched executed V2 entry bars contain actual positive option volume",
        "V3 option participation features are read from contract-specific volume; missing bars are rejected or marked unavailable.",
    )
    return audit


def _select_contract(
    data: ReplayData,
    option_series: Mapping[tuple[str, str, date], Sequence[Mapping[str, str]]],
    option_times: Mapping[tuple[str, str, date], Sequence[datetime]],
    volume_reliable: Mapping[tuple[str, str, date], bool],
    *,
    index: str,
    side: str,
    session_date: date,
    signal_time: datetime,
    spot_close: float,
    moneyness: str,
) -> tuple[dict[str, object] | None, str]:
    chain = data.options_by_time.get(
        (index, side, signal_time.strftime("%Y-%m-%d %H:%M:%S")), [],
    )
    valid: dict[float, dict[str, str]] = {}
    for row in chain:
        try:
            expiry = date.fromisoformat(str(row.get("expiry") or "")[:10])
            strike = float(row.get("strike") or 0)
        except (TypeError, ValueError):
            continue
        key = (index, str(row.get("symbol") or ""), session_date)
        if (
            row.get("option_type") == side and expiry >= session_date and strike > 0
            and _valid_option(
                row, require_volume=volume_reliable.get(key, False),
            )
        ):
            previous = valid.get(strike)
            if previous is None or float(row.get("volume") or 0) > float(previous.get("volume") or 0):
                valid[strike] = row
    if not valid:
        return None, "no_valid_nearest_expiry_chain_at_signal"
    nearest_expiry = min(date.fromisoformat(str(row["expiry"])[:10]) for row in valid.values())
    valid = {
        strike: row for strike, row in valid.items()
        if date.fromisoformat(str(row["expiry"])[:10]) == nearest_expiry
    }
    strikes = sorted(valid)
    atm_position = min(
        range(len(strikes)),
        key=lambda position: (abs(strikes[position] - spot_close), strikes[position]),
    )
    offset = dict(MONEYNESS).get(moneyness)
    if offset is None:
        raise ValueError(f"Unknown moneyness selection: {moneyness}")
    if side == "CE":
        offset *= -1
    target_position = atm_position + offset
    if not 0 <= target_position < len(strikes):
        return None, "requested_moneyness_strike_unavailable"
    quote = valid[strikes[target_position]]
    symbol = str(quote["symbol"])
    key = (index, symbol, session_date)
    quote_stamp = signal_time
    rows = option_series.get(key, ())
    times = option_times.get(key, ())
    quote_position = bisect_left(times, quote_stamp)
    if (
        quote_position >= len(rows) or times[quote_position] != quote_stamp
        or not _valid_option(rows[quote_position], require_volume=volume_reliable.get(key, False))
    ):
        return None, "no_valid_option_signal_close"
    if float(rows[quote_position]["close"]) < 20:
        return None, "signal_premium_below_20"
    fill_time = signal_time + timedelta(minutes=1)
    fill_position = bisect_left(times, fill_time)
    if fill_position >= len(rows) or times[fill_position] != fill_time:
        return None, "missing_next_option_entry_candle"
    entry_row = rows[fill_position]
    if not _valid_option(entry_row, require_volume=volume_reliable.get(key, False)):
        return None, "invalid_next_option_entry_candle"
    if float(entry_row["open"]) < 20:
        return None, "next_option_open_below_20"
    try:
        lot_size = int(float(quote.get("lot_size") or 0))
    except (TypeError, ValueError):
        lot_size = 0
    if lot_size <= 0:
        return None, "missing_contract_lot_size"
    selected: dict[str, object] = dict(quote)
    selected.update({
        "symbol": symbol,
        "strike": strikes[target_position],
        "expiry_date": nearest_expiry,
        "moneyness": moneyness,
        "signal_option_row": rows[quote_position],
        "entry_option_row": entry_row,
        "entry_timestamp": fill_time,
        "lot_size": lot_size,
    })
    return selected, ""


def _candidate_snapshot(
    feature: Mapping[str, object],
    side: str,
    selected: Mapping[str, object],
    option_feature: Mapping[str, object],
    breakout_level: float | None,
) -> dict[str, object]:
    atr = _float(feature, "atr14")
    close = _float(feature, "close")
    option_close = _float(selected["signal_option_row"], "close")
    option_open = _float(selected["entry_option_row"], "open")
    return {
        "index": feature["index"],
        "session_date": feature["session_date"].isoformat(),
        "side": side,
        "signal_timestamp": feature["timestamp"].isoformat(sep=" "),
        "decision_timestamp": feature["decision_time"].isoformat(sep=" "),
        "option_symbol": selected["symbol"],
        "option_expiry": selected["expiry_date"].isoformat(),
        "days_to_expiry": (selected["expiry_date"] - feature["session_date"]).days,
        "strike": selected["strike"],
        "moneyness": selected["moneyness"],
        "underlying_close": close,
        "underlying_roc1": _float(feature, "roc1"),
        "underlying_roc3": _float(feature, "roc3"),
        "underlying_roc5": _float(feature, "roc5"),
        "ema9": _float(feature, "ema9"),
        "ema9_prior": _float(feature, "ema9_prior"),
        "ema21": _float(feature, "ema21"),
        "ema50": _float(feature, "ema50"),
        "distance_from_ema9_atr": (
            (close - _float(feature, "ema9")) / atr
            if close is not None and _float(feature, "ema9") is not None and atr else None
        ),
        "distance_from_ema21_atr": (
            (close - _float(feature, "ema21")) / atr
            if close is not None and _float(feature, "ema21") is not None and atr else None
        ),
        "signal_range_atr": float(feature["range"]) / atr if atr else None,
        "breakout_level": breakout_level,
        "distance_from_breakout_level_atr": (
            abs(close - breakout_level) / atr
            if close is not None and breakout_level is not None and atr else None
        ),
        "consecutive_directional_candles": feature["consecutive_directional_candles"],
        "adx14": feature["adx14"],
        "adx_rising_3": (
            _float(feature, "adx14") > _float(feature, "adx14_prior3")
            if _float(feature, "adx14") is not None and _float(feature, "adx14_prior3") is not None
            else None
        ),
        "plus_di": feature["plus_di"],
        "minus_di": feature["minus_di"],
        "atr14": feature["atr14"],
        "atr_expansion_ratio": feature["atr_expansion_ratio"],
        "bb_width": feature["bb_width"],
        "bb_width_sma50": feature["bb_width_baseline_sma50"],
        "bb_compressed": feature["bb_compressed"],
        "supertrend_5m_direction": feature["supertrend_5m_direction"],
        "rsi14": feature["rsi14"],
        "macd_histogram": feature["macd_histogram"],
        "option_premium_at_signal": option_close,
        "option_entry_open": option_open,
        "option_roc1": option_feature.get("option_roc1"),
        "option_roc3": option_feature.get("option_roc3"),
        "option_roc5": option_feature.get("option_roc5"),
        "option_relative_volume": option_feature.get("option_relative_volume"),
        "option_ema9": option_feature.get("option_ema9"),
        "option_ema21": option_feature.get("option_ema21"),
        "option_premium_breakout_3": option_feature.get("option_premium_breakout_3"),
        "option_body_ratio": option_feature.get("option_body_ratio"),
        "option_price_acceleration": option_feature.get("option_price_acceleration"),
        "option_volume": option_feature.get("option_volume"),
        "internal_swing_low": feature.get("internal_swing_low"),
        "internal_swing_high": feature.get("internal_swing_high"),
        "major_swing_low": feature.get("major_swing_low"),
        "major_swing_high": feature.get("major_swing_high"),
    }


def _stop_for_entry(
    config: ResearchConfig,
    feature: Mapping[str, object],
    side: str,
    entry_spot: float,
    signal_stop: float | None,
) -> tuple[float | None, str]:
    atr = _float(feature, "atr14")
    if config.stop_mode == "setup":
        stop = signal_stop
        note = "original_setup_stop"
    elif config.stop_mode == "confirmed_swing":
        swing = _float(
            feature, "internal_swing_low" if side == "CE" else "internal_swing_high",
        )
        if swing is None or atr is None:
            return None, "no_confirmed_internal_swing"
        stop = swing - 0.10 * atr if side == "CE" else swing + 0.10 * atr
        note = "confirmed_internal_swing_3_plus_0.10_ATR"
    elif config.stop_mode.startswith("atr_"):
        multiple = float(config.stop_mode.removeprefix("atr_").replace("_", "."))
        if atr is None or atr <= 0:
            return None, "missing_ATR_for_stop"
        stop = entry_spot - multiple * atr if side == "CE" else entry_spot + multiple * atr
        note = f"{multiple:g}_ATR"
    else:
        raise ValueError(f"Unknown stop mode: {config.stop_mode}")
    if stop is None:
        return None, "missing_stop_level"
    if (side == "CE" and stop >= entry_spot) or (side == "PE" and stop <= entry_spot):
        return None, "stop_on_wrong_side_of_entry"
    return float(stop), note


def _charge(
    index: str,
    premium: float,
    quantity: int,
    is_buy: bool,
) -> float:
    return float(phase1.option_order_charges(
        index=index, premium=premium, quantity=quantity, is_buy=is_buy,
    )["total_charges_inr"])


def _break_even_move_pct(
    index: str,
    entry_raw: float,
    quantity: int,
    slippage: float,
) -> float:
    entry_fill = entry_raw * (1 + slippage)
    buy_fee = _charge(index, entry_fill, quantity, True)
    low, high = 0.0, entry_raw * 10
    for _ in range(60):
        exit_raw = (low + high) / 2
        exit_fill = exit_raw * (1 - slippage)
        net = (exit_fill - entry_fill) * quantity - buy_fee - _charge(
            index, exit_fill, quantity, False,
        )
        if net >= 0:
            high = exit_raw
        else:
            low = exit_raw
    return (high / entry_raw - 1) * 100


def _option_bars_held_until_exit(
    rows: Sequence[Mapping[str, str]],
    times: Sequence[datetime],
    entry_time: datetime,
    exit_time: datetime,
) -> list[Mapping[str, str]]:
    start = bisect_left(times, entry_time)
    end = bisect_left(times, exit_time)
    return [
        row for row in rows[start:end]
        if _valid_option(row, require_volume=False)
    ]


def _realize_trade(
    config: ResearchConfig,
    position: Mapping[str, object],
    exit_row: Mapping[str, str],
    reason: str,
    option_series: Mapping[tuple[str, str, date], Sequence[Mapping[str, str]]],
    option_times: Mapping[tuple[str, str, date], Sequence[datetime]],
) -> dict[str, object]:
    index = str(position["index"])
    side = str(position["side"])
    session_date = position["session_date"]
    symbol = str(position["option_symbol"])
    entry_row = position["entry_option_row"]
    entry_raw, exit_raw = float(entry_row["open"]), float(exit_row["open"])
    quantity = int(position["lot_size"]) * int(position["lots"])
    entry_fill = entry_raw * (1 + config.slippage_rate)
    exit_fill = exit_raw * (1 - config.slippage_rate)
    gross = (exit_raw - entry_raw) * quantity
    slippage_cost = (entry_raw + exit_raw) * quantity * config.slippage_rate
    buy_fee = _charge(index, entry_fill, quantity, True)
    sell_fee = _charge(index, exit_fill, quantity, False)
    entry_time, exit_time = _stamp(entry_row["timestamp"]), _stamp(exit_row["timestamp"])
    key = (index, symbol, session_date)
    rows = option_series.get(key, ())
    times = option_times.get(key, ())
    held = _option_bars_held_until_exit(rows, times, entry_time, exit_time)
    max_high = max((float(row["high"]) for row in held), default=entry_raw)
    min_low = min((float(row["low"]) for row in held), default=entry_raw)
    max_row = max(held, key=lambda row: float(row["high"])) if held else entry_row
    min_row = min(held, key=lambda row: float(row["low"])) if held else entry_row
    horizon_mfe: dict[int, float | None] = {}
    for horizon in (3, 5, 10, 15):
        horizon_times = [
            entry_time + timedelta(minutes=offset)
            for offset in range(horizon)
        ]
        horizon_rows: list[Mapping[str, str]] = []
        complete = True
        for horizon_time in horizon_times:
            position_index = bisect_left(times, horizon_time)
            if position_index >= len(rows) or times[position_index] != horizon_time:
                complete = False
                break
            horizon_row = rows[position_index]
            if not _valid_option(horizon_row, require_volume=False):
                complete = False
                break
            horizon_rows.append(horizon_row)
        horizon_mfe[horizon] = (
            (max(float(row["high"]) for row in horizon_rows) / entry_raw - 1) * 100
            if complete and entry_raw else None
        )
    net = gross - slippage_cost - buy_fee - sell_fee
    return {
        "configuration": config.config_id,
        "setup": config.setup,
        "index": index,
        "session_date": session_date.isoformat(),
        "side": side,
        "option_symbol": symbol,
        "option_expiry": position["option_expiry"],
        "days_to_expiry": position["days_to_expiry"],
        "expiry_category": (
            "0DTE" if int(position["days_to_expiry"]) == 0
            else "1DTE" if int(position["days_to_expiry"]) == 1
            else "2plus_DTE"
        ),
        "strike": position["strike"],
        "moneyness": config.moneyness,
        "signal_timestamp": position["signal_timestamp"].isoformat(sep=" "),
        "entry_timestamp": entry_time.isoformat(sep=" "),
        "exit_timestamp": exit_time.isoformat(sep=" "),
        "exit_reason": reason,
        "holding_minutes": (exit_time - entry_time).total_seconds() / 60,
        "option_entry_raw": entry_raw,
        "option_entry_fill": entry_fill,
        "option_exit_raw": exit_raw,
        "option_exit_fill": exit_fill,
        "underlying_entry": position["entry_spot"],
        "underlying_stop_initial": position["stop"],
        "underlying_stop_final": position["current_stop"],
        "underlying_target": position["target"],
        "initial_risk_points": position["risk_points"],
        "target_r": config.target_r,
        "lots": position["lots"],
        "lot_size": position["lot_size"],
        "quantity": quantity,
        "gross_pnl_inr": gross,
        "slippage_cost_inr": slippage_cost,
        "brokerage_taxes_charges_inr": buy_fee + sell_fee,
        "buy_charges_inr": buy_fee,
        "sell_charges_inr": sell_fee,
        "net_pnl_inr": net,
        "execution_cost_pct_of_gross_winning_pnl": (
            100 * (slippage_cost + buy_fee + sell_fee) / gross if gross > 0 else None
        ),
        "break_even_premium_move_pct": _break_even_move_pct(
            index, entry_raw, quantity, config.slippage_rate,
        ),
        "capital_deployed_inr": entry_fill * quantity + buy_fee,
        "premium_mfe_pct": (max_high / entry_raw - 1) * 100 if entry_raw else None,
        "premium_mae_pct": (min_low / entry_raw - 1) * 100 if entry_raw else None,
        "premium_mfe_within_3m_pct": horizon_mfe[3],
        "premium_mfe_within_5m_pct": horizon_mfe[5],
        "premium_mfe_within_10m_pct": horizon_mfe[10],
        "premium_mfe_within_15m_pct": horizon_mfe[15],
        "time_to_mfe_minutes": (
            _stamp(max_row["timestamp"]) - entry_time
        ).total_seconds() / 60,
        "time_to_mae_minutes": (
            _stamp(min_row["timestamp"]) - entry_time
        ).total_seconds() / 60,
        "option_volume_at_entry": position["option_volume"],
        "option_relative_volume_at_entry": position["option_relative_volume"],
        "signal_adx14": position["signal_snapshot"]["adx14"],
        "signal_atr_expansion_ratio": position["signal_snapshot"]["atr_expansion_ratio"],
        "distance_from_ema9_atr": position["signal_snapshot"]["distance_from_ema9_atr"],
        "distance_from_ema21_atr": position["signal_snapshot"]["distance_from_ema21_atr"],
        "signal_range_atr": position["signal_snapshot"]["signal_range_atr"],
        "breakout_level": position["signal_snapshot"]["breakout_level"],
        "risk_size_method": position["risk_size_method"],
    }


def _backtest_config(
    data: ReplayData,
    feature_map: Mapping[tuple[str, date], Sequence[Mapping[str, object]]],
    option_series: Mapping[tuple[str, str, date], Sequence[Mapping[str, str]]],
    option_times: Mapping[tuple[str, str, date], Sequence[datetime]],
    volume_reliable: Mapping[tuple[str, str, date], bool],
    option_features: OptionFeatureEngine,
    config: ResearchConfig,
    start_date: date,
    end_date: date,
) -> tuple[list[dict[str, object]], list[dict[str, object]], list[dict[str, object]], list[dict[str, object]]]:
    signal_maps = _setup_signals(feature_map, config)
    trades: list[dict[str, object]] = []
    rejects: list[dict[str, object]] = []
    snapshots: list[dict[str, object]] = []
    equity_rows: list[dict[str, object]] = []
    equity = INITIAL_CAPITAL
    for session_date in sorted({
        day for _, day in feature_map if start_date <= day <= end_date
    }):
        day_keys = [key for key in feature_map if key[1] == session_date]
        day_features = {index: feature_map[index, session_date] for index, _ in day_keys}
        timestamps_by_index = {
            index: [row["timestamp"] for row in rows]
            for index, rows in day_features.items()
        }
        position_by_index = {
            index: {stamp: offset for offset, stamp in enumerate(stamps)}
            for index, stamps in timestamps_by_index.items()
        }
        timeline = sorted({
            stamp for stamps in timestamps_by_index.values() for stamp in stamps
        })
        underlying_by_time = {
            index: {
                _stamp(row["timestamp"]): row
                for row in data.index_bars.get((index, session_date), ())
                if not int(row.get("partial") or 0)
            }
            for index in ("NIFTY", "SENSEX")
        }
        position: dict[str, object] | None = None
        skip_timestamp: datetime | None = None
        daily_start_equity = equity
        daily_pnl = 0.0
        daily_trade_count = 0
        consecutive_losses = 0
        cooldown_until: datetime | None = None

        for stamp in timeline:
            if position is not None and position.get("pending_exit_row") is not None:
                exit_row = position["pending_exit_row"]
                if _stamp(exit_row["timestamp"]) <= stamp:
                    trade = _realize_trade(
                        config, position, exit_row,
                        str(position["pending_exit_reason"]),
                        option_series, option_times,
                    )
                    trades.append(trade)
                    equity += float(trade["net_pnl_inr"])
                    daily_pnl += float(trade["net_pnl_inr"])
                    if float(trade["net_pnl_inr"]) < 0:
                        consecutive_losses += 1
                    else:
                        consecutive_losses = 0
                    if trade["exit_reason"] in ("STOP_LOSS", "STOP"):
                        cooldown_until = _stamp(trade["exit_timestamp"]) + timedelta(minutes=5)
                    equity_rows.append({
                        "configuration": config.config_id,
                        "timestamp": trade["exit_timestamp"],
                        "session_date": session_date.isoformat(),
                        "equity_inr": round(equity, 2),
                        "trade_pnl_inr": trade["net_pnl_inr"],
                    })
                    position = None
                    skip_timestamp = stamp

            if position is not None and position.get("pending_exit_row") is None:
                index = str(position["index"])
                feature_index = position_by_index[index].get(stamp)
                if (
                    feature_index is not None
                    and stamp >= position["entry_timestamp"]
                ):
                    feature = day_features[index][feature_index]
                    side = str(position["side"])
                    entry_spot = float(position["entry_spot"])
                    risk_points = float(position["risk_points"])
                    high, low = float(feature["high"]), float(feature["low"])
                    current_stop = float(position["current_stop"])
                    reason = _bar_exit_reason(
                        side,
                        high=high,
                        low=low,
                        stop=current_stop,
                        target=float(position["target"]),
                    ) or ""
                    favorable = (
                        high - entry_spot if side == "CE" else entry_spot - low
                    )
                    position["best_favorable_points"] = max(
                        float(position["best_favorable_points"]), favorable,
                    )
                    bar_end = stamp + timedelta(minutes=1)
                    elapsed = (bar_end - position["entry_timestamp"]).total_seconds() / 60
                    if not reason and config.exit_variant == "original":
                        ema21 = _float(feature, "ema21")
                        if ema21 is not None and (
                            float(feature["close"]) < ema21 if side == "CE"
                            else float(feature["close"]) > ema21
                        ):
                            reason = "EMA21_REVERSAL"
                    if not reason and config.exit_variant == "supertrend_reversal":
                        direction = feature["supertrend_5m_direction"]
                        if direction == (-1 if side == "CE" else 1):
                            reason = "SUPERTREND_5M_REVERSAL"
                    if not reason and config.exit_variant == "no_progress_3m" and elapsed >= 3:
                        if float(position["best_favorable_points"]) < 0.25 * risk_points:
                            reason = "NO_PROGRESS_3M"
                    if not reason and elapsed >= config.max_hold_minutes:
                        reason = "TIME_EXIT"
                    if not reason and bar_end.time() >= FORCE_EXIT_TIME:
                        reason = "SESSION_SQUARE_OFF"
                    if not reason and config.risk_controlled:
                        option_key = (
                            index, str(position["option_symbol"]), session_date,
                        )
                        option_rows = option_series.get(option_key, ())
                        option_timestamps = option_times.get(option_key, ())
                        option_position = bisect_left(option_timestamps, stamp)
                        if (
                            option_position < len(option_rows)
                            and option_timestamps[option_position] == stamp
                            and _valid_option(
                                option_rows[option_position],
                                require_volume=volume_reliable.get(option_key, False),
                            )
                        ):
                            mark_fill = float(option_rows[option_position]["close"]) * (
                                1 - config.slippage_rate
                            )
                            quantity = int(position["quantity"])
                            entry_fill = float(position["entry_fill"])
                            unrealized = (
                                (mark_fill - entry_fill) * quantity
                                - _charge(index, entry_fill, quantity, True)
                                - _charge(index, mark_fill, quantity, False)
                            )
                            if daily_pnl + unrealized <= -0.03 * daily_start_equity:
                                reason = "DAILY_LOSS_LIMIT"

                    if not reason and config.exit_variant == "breakeven_1r":
                        if float(position["best_favorable_points"]) >= risk_points:
                            if side == "CE":
                                position["current_stop"] = max(current_stop, entry_spot)
                            else:
                                position["current_stop"] = min(current_stop, entry_spot)
                    elif not reason and config.exit_variant == "trail_ema9":
                        ema9, atr = _float(feature, "ema9"), _float(feature, "atr14")
                        if ema9 is not None and atr is not None:
                            trailing = ema9 - 0.10 * atr if side == "CE" else ema9 + 0.10 * atr
                            position["current_stop"] = (
                                max(current_stop, trailing) if side == "CE"
                                else min(current_stop, trailing)
                            )
                    elif not reason and config.exit_variant == "trail_swing":
                        swing = _float(
                            feature, "internal_swing_low" if side == "CE" else "internal_swing_high",
                        )
                        atr = _float(feature, "atr14")
                        if swing is not None and atr is not None:
                            trailing = swing - 0.10 * atr if side == "CE" else swing + 0.10 * atr
                            position["current_stop"] = (
                                max(current_stop, trailing) if side == "CE"
                                else min(current_stop, trailing)
                            )
                    if reason:
                        key = (index, str(position["option_symbol"]), session_date)
                        rows = option_series.get(key, ())
                        times = option_times.get(key, ())
                        exit_time = stamp + timedelta(minutes=1)
                        exit_position = bisect_left(times, exit_time)
                        if (
                            exit_position < len(rows)
                            and times[exit_position] == exit_time
                            and _valid_option(
                                rows[exit_position],
                                require_volume=volume_reliable.get(key, False),
                            )
                        ):
                            position["pending_exit_row"] = rows[exit_position]
                            position["pending_exit_reason"] = reason
                        else:
                            rejects.append({
                                "configuration": config.config_id,
                                "index": index,
                                "session_date": session_date.isoformat(),
                                "signal_timestamp": position["signal_timestamp"].isoformat(sep=" "),
                                "option_symbol": position["option_symbol"],
                                "reject_reason": "unexecutable_exit_missing_or_invalid_next_option_candle",
                                "exit_trigger": reason,
                                "expected_exit_timestamp": exit_time.isoformat(sep=" "),
                            })
                            position = None

            if position is not None:
                for index in sorted(day_features):
                    feature_index = position_by_index[index].get(stamp)
                    if feature_index is None:
                        continue
                    signal = signal_maps.get((index, session_date), {}).get(feature_index)
                    if signal and _entry_time_allowed(stamp + timedelta(minutes=1)):
                        rejects.append({
                            "configuration": config.config_id,
                            "index": index,
                            "session_date": session_date.isoformat(),
                            "signal_timestamp": stamp.isoformat(sep=" "),
                            "side": signal[0],
                            "reject_reason": "blocked_by_open_position",
                        })
                continue
            if skip_timestamp == stamp:
                continue
            for index in sorted(day_features):
                feature_index = position_by_index[index].get(stamp)
                if feature_index is None:
                    continue
                signal = signal_maps.get((index, session_date), {}).get(feature_index)
                if signal is None:
                    continue
                feature = day_features[index][feature_index]
                side, signal_stop = signal
                decision_time = feature["decision_time"]
                if not _entry_time_allowed(decision_time):
                    continue
                selected, selection_error = _select_contract(
                    data, option_series, option_times, volume_reliable,
                    index=index, side=side, session_date=session_date,
                    signal_time=stamp, spot_close=float(feature["close"]),
                    moneyness=config.moneyness,
                )
                if selected is None:
                    rejects.append({
                        "configuration": config.config_id,
                        "setup": config.setup,
                        "index": index,
                        "session_date": session_date.isoformat(),
                        "signal_timestamp": stamp.isoformat(sep=" "),
                        "side": side,
                        "reject_reason": selection_error,
                    })
                    continue
                symbol = str(selected["symbol"])
                option_feature = option_features.at(index, symbol, stamp)
                snapshot = _candidate_snapshot(
                    feature, side, selected, option_feature,
                    _float({"value": feature["previous_high"][config.lookback]}, "value")
                    if config.setup == "breakout" and side == "CE"
                    else _float({"value": feature["previous_low"][config.lookback]}, "value")
                    if config.setup == "breakout" else None,
                )
                snapshot["configuration"] = config.config_id
                snapshots.append(snapshot)
                filter_rejection = _apply_entry_filters(
                    config, feature, option_feature, side,
                )
                if filter_rejection:
                    rejects.append({
                        "configuration": config.config_id,
                        "setup": config.setup,
                        "index": index,
                        "session_date": session_date.isoformat(),
                        "signal_timestamp": stamp.isoformat(sep=" "),
                        "side": side,
                        "option_symbol": symbol,
                        "reject_reason": filter_rejection,
                    })
                    continue
                fill_time = selected["entry_timestamp"]
                underlying_entry_row = underlying_by_time[index].get(fill_time)
                if underlying_entry_row is None:
                    rejects.append({
                        "configuration": config.config_id,
                        "index": index,
                        "session_date": session_date.isoformat(),
                        "signal_timestamp": stamp.isoformat(sep=" "),
                        "side": side,
                        "option_symbol": symbol,
                        "reject_reason": "missing_underlying_entry_candle",
                    })
                    continue
                entry_spot = float(underlying_entry_row["open"])
                stop, stop_note = _stop_for_entry(
                    config, feature, side, entry_spot, signal_stop,
                )
                if stop is None:
                    rejects.append({
                        "configuration": config.config_id,
                        "index": index,
                        "session_date": session_date.isoformat(),
                        "signal_timestamp": stamp.isoformat(sep=" "),
                        "side": side,
                        "option_symbol": symbol,
                        "reject_reason": stop_note,
                    })
                    continue
                risk_points = entry_spot - stop if side == "CE" else stop - entry_spot
                if risk_points <= 0:
                    rejects.append({
                        "configuration": config.config_id,
                        "index": index,
                        "session_date": session_date.isoformat(),
                        "signal_timestamp": stamp.isoformat(sep=" "),
                        "side": side,
                        "option_symbol": symbol,
                        "reject_reason": "nonpositive_initial_risk",
                    })
                    continue
                target = entry_spot + (
                    config.target_r * risk_points if side == "CE"
                    else -config.target_r * risk_points
                )
                entry_row = selected["entry_option_row"]
                entry_raw = float(entry_row["open"])
                entry_fill = entry_raw * (1 + config.slippage_rate)
                lot_size = int(selected["lot_size"])
                lots = config.lots
                risk_size_method = "fixed_lots"
                if config.risk_controlled:
                    sensitivity = _float(
                        option_feature, "empirical_option_sensitivity_per_index_point",
                    )
                    estimated_loss_per_share = min(
                        entry_raw,
                        sensitivity * risk_points * 1.25
                        if sensitivity is not None and sensitivity > 0 else entry_raw,
                    )
                    estimated_exit_price = max(0.01, entry_raw - estimated_loss_per_share)
                    lot_risk = (
                        estimated_loss_per_share * lot_size
                        + _charge(index, entry_fill, lot_size, True)
                        + _charge(
                            index,
                            estimated_exit_price * (1 - config.slippage_rate),
                            lot_size,
                            False,
                        )
                        + entry_raw * lot_size * config.slippage_rate
                        + estimated_exit_price * lot_size * config.slippage_rate
                    )
                    allowed_risk = equity * 0.01
                    lots = int(allowed_risk // lot_risk) if lot_risk > 0 else 0
                    risk_size_method = "20_bar_observed_option_sensitivity_125pct_buffer; full_premium_if_unavailable"
                    if lots < 1:
                        rejects.append({
                            "configuration": config.config_id,
                            "index": index,
                            "session_date": session_date.isoformat(),
                            "signal_timestamp": stamp.isoformat(sep=" "),
                            "side": side,
                            "option_symbol": symbol,
                            "reject_reason": "minimum_lot_exceeds_1pct_equity_risk_budget",
                            "estimated_minimum_lot_risk_inr": round(lot_risk, 2),
                            "risk_budget_inr": round(allowed_risk, 2),
                            "risk_size_method": risk_size_method,
                        })
                        continue
                quantity = lot_size * lots
                capital_required = entry_fill * quantity + _charge(index, entry_fill, quantity, True)
                if capital_required > equity:
                    rejects.append({
                        "configuration": config.config_id,
                        "index": index,
                        "session_date": session_date.isoformat(),
                        "signal_timestamp": stamp.isoformat(sep=" "),
                        "side": side,
                        "option_symbol": symbol,
                        "reject_reason": "insufficient_available_equity",
                        "capital_required_inr": round(capital_required, 2),
                        "available_equity_inr": round(equity, 2),
                    })
                    continue
                if config.risk_controlled:
                    daily_loss_limit = daily_start_equity * 0.03
                    if daily_pnl <= -daily_loss_limit:
                        rejects.append({
                            "configuration": config.config_id,
                            "index": index,
                            "session_date": session_date.isoformat(),
                            "signal_timestamp": stamp.isoformat(sep=" "),
                            "side": side,
                            "option_symbol": symbol,
                            "reject_reason": "daily_loss_budget_exhausted",
                        })
                        continue
                    if daily_trade_count >= 3:
                        rejects.append({
                            "configuration": config.config_id,
                            "index": index,
                            "session_date": session_date.isoformat(),
                            "signal_timestamp": stamp.isoformat(sep=" "),
                            "side": side,
                            "option_symbol": symbol,
                            "reject_reason": "maximum_three_trades_per_day",
                        })
                        continue
                    if consecutive_losses >= 2:
                        rejects.append({
                            "configuration": config.config_id,
                            "index": index,
                            "session_date": session_date.isoformat(),
                            "signal_timestamp": stamp.isoformat(sep=" "),
                            "side": side,
                            "option_symbol": symbol,
                            "reject_reason": "two_consecutive_losses",
                        })
                        continue
                    if cooldown_until is not None and fill_time < cooldown_until:
                        rejects.append({
                            "configuration": config.config_id,
                            "index": index,
                            "session_date": session_date.isoformat(),
                            "signal_timestamp": stamp.isoformat(sep=" "),
                            "side": side,
                            "option_symbol": symbol,
                            "reject_reason": "five_minute_post_stop_cooldown",
                        })
                        continue
                target_position = position_by_index[index].get(fill_time)
                if target_position is None:
                    rejects.append({
                        "configuration": config.config_id,
                        "index": index,
                        "session_date": session_date.isoformat(),
                        "signal_timestamp": stamp.isoformat(sep=" "),
                        "side": side,
                        "option_symbol": symbol,
                        "reject_reason": "missing_underlying_entry_minute",
                    })
                    continue
                position = {
                    "index": index,
                    "side": side,
                    "session_date": session_date,
                    "option_symbol": symbol,
                    "option_expiry": selected["expiry_date"].isoformat(),
                    "days_to_expiry": (selected["expiry_date"] - session_date).days,
                    "strike": selected["strike"],
                    "signal_timestamp": stamp,
                    "entry_timestamp": fill_time,
                    "entry_option_row": entry_row,
                    "entry_spot": entry_spot,
                    "stop": stop,
                    "current_stop": stop,
                    "stop_note": stop_note,
                    "risk_points": risk_points,
                    "target": target,
                    "lot_size": lot_size,
                    "lots": lots,
                    "capital_required": capital_required,
                    "option_volume": option_feature.get("option_volume"),
                    "option_relative_volume": option_feature.get("option_relative_volume"),
                    "signal_snapshot": snapshot,
                    "risk_size_method": risk_size_method,
                    "best_favorable_points": 0.0,
                    "pending_exit_row": None,
                    "pending_exit_reason": "",
                }
                daily_trade_count += 1
                break

        if position is not None:
            rejects.append({
                "configuration": config.config_id,
                "index": position["index"],
                "session_date": session_date.isoformat(),
                "signal_timestamp": position["signal_timestamp"].isoformat(sep=" "),
                "option_symbol": position["option_symbol"],
                "reject_reason": "position_not_exited_before_session_end",
                "entry_timestamp": position["entry_timestamp"].isoformat(sep=" "),
            })
    return trades, rejects, snapshots, equity_rows


EVENT_LABELS = (
    ("5pct_3m", 0.05, 3),
    ("10pct_5m", 0.10, 5),
    ("15pct_5m", 0.15, 5),
    ("20pct_10m", 0.20, 10),
    ("30pct_15m", 0.30, 15),
)


def _event_outcome(
    rows: Sequence[Mapping[str, str]],
    times: Sequence[datetime],
    entry_time: datetime,
    horizon: int,
    slippage: float,
    require_volume: bool,
) -> dict[str, object] | None:
    start = bisect_left(times, entry_time)
    if start >= len(rows) or times[start] != entry_time:
        return None
    expected_times = [
        entry_time + timedelta(minutes=offset)
        for offset in range(horizon)
    ]
    positions = [bisect_left(times, timestamp) for timestamp in expected_times]
    if any(
        position >= len(rows) or times[position] != expected_times[offset]
        or not _valid_option(rows[position], require_volume=require_volume)
        for offset, position in enumerate(positions)
    ):
        return None
    entry_raw = float(rows[start]["open"])
    if entry_raw < 20:
        return None
    entry_fill = entry_raw * (1 + slippage)
    future = [rows[position] for position in positions]
    best = max(future, key=lambda row: float(row["close"]))
    best_raw = float(best["close"])
    best_net_return = best_raw * (1 - slippage) / entry_fill - 1
    raw_return = best_raw / entry_raw - 1
    hit_times: dict[str, str] = {}
    for threshold in (0.05, 0.10, 0.15, 0.20, 0.30):
        for row in future:
            net_return = (
                float(row["close"]) * (1 - slippage) / entry_fill - 1
            )
            if net_return >= threshold:
                hit_times[f"{int(threshold * 100)}pct"] = row["timestamp"]
                break
    return {
        "net_return": best_net_return,
        "raw_return": raw_return,
        "best_close": best_raw,
        "best_close_timestamp": best["timestamp"],
        "hit_times": hit_times,
    }


def _event_opportunities(
    data: ReplayData,
    feature_map: Mapping[tuple[str, date], Sequence[Mapping[str, object]]],
    option_series: Mapping[tuple[str, str, date], Sequence[Mapping[str, str]]],
    option_times: Mapping[tuple[str, str, date], Sequence[datetime]],
    volume_reliable: Mapping[tuple[str, str, date], bool],
    start_date: date,
    end_date: date,
) -> list[dict[str, object]]:
    output: list[dict[str, object]] = []
    for (index, session_date), features in sorted(feature_map.items()):
        if not start_date <= session_date <= end_date:
            continue
        for feature in features:
            if not _entry_time_allowed(feature["decision_time"]):
                continue
            stamp = feature["timestamp"]
            for side in ("CE", "PE"):
                for moneyness, _ in MONEYNESS:
                    selected, _ = _select_contract(
                        data, option_series, option_times, volume_reliable,
                        index=index, side=side, session_date=session_date,
                        signal_time=stamp, spot_close=float(feature["close"]),
                        moneyness=moneyness,
                    )
                    if selected is None:
                        continue
                    symbol = str(selected["symbol"])
                    key = (index, symbol, session_date)
                    rows = option_series[key]
                    times = option_times[key]
                    entry_time = selected["entry_timestamp"]
                    outcomes = {
                        horizon: _event_outcome(
                            rows, times, entry_time, horizon, 0.0025,
                            volume_reliable.get(key, False),
                        )
                        for horizon in (3, 5, 10, 15)
                    }
                    expiry_days = (selected["expiry_date"] - session_date).days
                    row: dict[str, object] = {
                        "index": index,
                        "side": side,
                        "session_date": session_date.isoformat(),
                        "signal_timestamp": stamp.isoformat(sep=" "),
                        "entry_timestamp": entry_time.isoformat(sep=" "),
                        "option_symbol": symbol,
                        "expiry": selected["expiry_date"].isoformat(),
                        "days_to_expiry": expiry_days,
                        "expiry_category": (
                            "0DTE" if expiry_days == 0
                            else "1DTE" if expiry_days == 1
                            else "2plus_DTE"
                        ),
                        "moneyness": moneyness,
                        "entry_premium": float(selected["entry_option_row"]["open"]),
                    }
                    for label, threshold, horizon in EVENT_LABELS:
                        outcome = outcomes[horizon]
                        row[f"return_{label}_pct"] = (
                            outcome["net_return"] * 100 if outcome else None
                        )
                        row[f"event_{label}"] = (
                            bool(outcome and outcome["net_return"] >= threshold)
                            if outcome else None
                        )
                        row[f"first_hit_{label}"] = (
                            outcome["hit_times"].get(f"{int(threshold * 100)}pct", "")
                            if outcome else ""
                        )
                    output.append(row)
    return output


def _deduplicate_events(
    rows: Sequence[Mapping[str, object]],
    label: str,
    horizon: int,
    group_fields: Sequence[str],
) -> list[dict[str, object]]:
    positives = [row for row in rows if _truth(row.get(f"event_{label}"))]
    groups: dict[tuple[object, ...], list[Mapping[str, object]]] = defaultdict(list)
    for row in positives:
        groups[tuple(row.get(field) for field in group_fields)].append(row)
    deduplicated: list[dict[str, object]] = []
    for _, group in groups.items():
        ordered = sorted(group, key=lambda row: str(row["signal_timestamp"]))
        cluster: list[Mapping[str, object]] = []
        cluster_end: datetime | None = None
        for row in ordered:
            start = _stamp(row["signal_timestamp"])
            if cluster and cluster_end is not None and start > cluster_end:
                representative = dict(cluster[0])
                representative["deduplicated_cluster_size"] = len(cluster)
                deduplicated.append(representative)
                cluster = []
            if not cluster:
                cluster_end = start + timedelta(minutes=horizon)
            elif cluster_end is not None:
                cluster_end = max(cluster_end, start + timedelta(minutes=horizon))
            cluster.append(row)
        if cluster:
            representative = dict(cluster[0])
            representative["deduplicated_cluster_size"] = len(cluster)
            deduplicated.append(representative)
    return deduplicated


def _event_summary(
    opportunities: Sequence[Mapping[str, object]],
) -> list[dict[str, object]]:
    output: list[dict[str, object]] = []
    breakdowns = (
        ("ALL", None),
        ("index", "index"),
        ("side", "side"),
        ("moneyness", "moneyness"),
        ("expiry_category", "expiry_category"),
    )
    for label, threshold, horizon in EVENT_LABELS:
        contract_events = _deduplicate_events(
            opportunities, label, horizon,
            ("index", "side", "session_date", "option_symbol"),
        )
        underlying_events = _deduplicate_events(
            opportunities, label, horizon,
            ("index", "side", "session_date"),
        )
        for dimension, field in breakdowns:
            values = [None] if field is None else sorted({
                row[field] for row in opportunities if row.get(field) is not None
            })
            for value in values:
                subset = [
                    row for row in opportunities
                    if (field is None or row.get(field) == value)
                    and row.get(f"event_{label}") is not None
                ]
                positive_count = sum(_truth(row.get(f"event_{label}")) for row in subset)
                contract_subset = [
                    row for row in contract_events
                    if field is None or row.get(field) == value
                ]
                underlying_subset = [
                    row for row in underlying_events
                    if field is None or row.get(field) == value
                ]
                output.append({
                    "label": label,
                    "threshold_pct": 100 * threshold,
                    "horizon_minutes": horizon,
                    "breakdown_dimension": dimension,
                    "breakdown_value": value or "ALL",
                    "eligible_opportunities": len(subset),
                    "contract_event_samples": positive_count,
                    "base_event_probability_pct": (
                        round(100 * positive_count / len(subset), 4) if subset else None
                    ),
                    "deduplicated_contract_events": len(contract_subset),
                    "deduplicated_underlying_events": len(underlying_subset),
                })
    return output


def _event_capture(
    opportunities: Sequence[Mapping[str, object]],
    trade_map: Mapping[str, Sequence[Mapping[str, object]]],
) -> list[dict[str, object]]:
    output: list[dict[str, object]] = []
    for label, _, horizon in EVENT_LABELS:
        events = _deduplicate_events(
            opportunities, label, horizon,
            ("index", "side", "session_date"),
        )
        eligible_with_hit = [
            row for row in events if row.get(f"first_hit_{label}")
        ]
        for config_id, trades in trade_map.items():
            same_contract = 0
            movement_fractions: list[float] = []
            for event in eligible_with_hit:
                hit_time = _stamp(event[f"first_hit_{label}"])
                match = next(
                    (
                        trade for trade in trades
                        if trade.get("index") == event["index"]
                        and trade.get("side") == event["side"]
                        and trade.get("session_date") == event["session_date"]
                        and trade.get("option_symbol") == event["option_symbol"]
                        and _stamp(trade["entry_timestamp"]) <= hit_time
                        <= _stamp(trade["exit_timestamp"])
                    ),
                    None,
                )
                if match is None:
                    continue
                same_contract += 1
                event_return = _float(event, f"return_{label}_pct")
                entry = _float(match, "option_entry_raw")
                exit_price = _float(match, "option_exit_raw")
                if event_return and entry and exit_price is not None:
                    movement_fractions.append(
                        100 * (exit_price / entry - 1) / event_return
                    )
            trades_with_label = [
                trade for trade in trades
                if _float(trade, f"premium_mfe_within_{horizon}m_pct") is not None
            ]
            achieved = sum(
                (_float(trade, f"premium_mfe_within_{horizon}m_pct") or 0)
                >= 100 * dict((name, threshold) for name, threshold, _ in EVENT_LABELS)[label]
                for trade in trades_with_label
            )
            output.append({
                "configuration": config_id,
                "label": label,
                "deduplicated_underlying_events": len(events),
                "underlying_events_with_observed_hit_time": len(eligible_with_hit),
                "same_contract_events_captured": same_contract,
                "same_contract_capture_rate_pct": (
                    round(100 * same_contract / len(eligible_with_hit), 4)
                    if eligible_with_hit else None
                ),
                "trades_with_complete_mfe_window": len(trades_with_label),
                "trades_achieving_threshold_before_exit": achieved,
                "trade_threshold_hit_rate_pct": (
                    round(100 * achieved / len(trades_with_label), 4)
                    if trades_with_label else None
                ),
                "false_positive_rate_pct": (
                    round(100 * (len(trades_with_label) - achieved) / len(trades_with_label), 4)
                    if trades_with_label else None
                ),
                "average_event_movement_captured_pct": (
                    round(statistics.mean(movement_fractions), 4)
                    if movement_fractions else None
                ),
            })
    return output


def _daily_values(
    trades: Sequence[Mapping[str, object]],
    session_dates: Sequence[date],
) -> dict[str, float]:
    totals: dict[str, float] = defaultdict(float)
    for trade in trades:
        totals[str(trade["session_date"])] += float(trade.get("net_pnl_inr") or 0)
    return {
        day.isoformat(): totals.get(day.isoformat(), 0.0)
        for day in session_dates
    }


def _bootstrap_ci(values: Sequence[float], *, seed: int = 20261222) -> tuple[float | None, float | None]:
    if not values:
        return None, None
    rng = random.Random(seed)
    samples = sorted(
        statistics.mean(rng.choices(values, k=len(values)))
        for _ in range(1200)
    )
    return samples[int(0.025 * (len(samples) - 1))], samples[int(0.975 * (len(samples) - 1))]


def _metrics(
    trades: Sequence[Mapping[str, object]],
    session_dates: Sequence[date],
) -> dict[str, object]:
    ordered = sorted(trades, key=lambda row: str(row["exit_timestamp"]))
    net = [float(row.get("net_pnl_inr") or 0) for row in ordered]
    gross = [float(row.get("gross_pnl_inr") or 0) for row in ordered]
    winners = [value for value in net if value > 0]
    losers = [value for value in net if value < 0]
    daily = _daily_values(ordered, session_dates)
    daily_values = list(daily.values())
    ci_low, ci_high = _bootstrap_ci(daily_values)
    running, peak, max_drawdown = INITIAL_CAPITAL, INITIAL_CAPITAL, 0.0
    consecutive, max_consecutive = 0, 0
    for value in net:
        running += value
        peak = max(peak, running)
        max_drawdown = max(max_drawdown, peak - running)
        consecutive = consecutive + 1 if value < 0 else 0
        max_consecutive = max(max_consecutive, consecutive)
    top_sorted = sorted(winners, reverse=True)
    daily_best = max(daily.items(), key=lambda item: item[1])[0] if daily else ""
    month_totals = defaultdict(float)
    for day, value in daily.items():
        month_totals[day[:7]] += value
    gross_winning = sum(max(0.0, value) for value in gross)
    costs = sum(
        float(row.get("slippage_cost_inr") or 0)
        + float(row.get("brokerage_taxes_charges_inr") or 0)
        for row in ordered
    )
    holds = [float(row["holding_minutes"]) for row in ordered]
    return {
        "trades": len(ordered),
        "winning_trades": len(winners),
        "losing_trades": len(losers),
        "win_rate_pct": round(100 * len(winners) / len(ordered), 4) if ordered else 0.0,
        "gross_pnl_inr": round(sum(gross), 2),
        "slippage_cost_inr": round(sum(float(row.get("slippage_cost_inr") or 0) for row in ordered), 2),
        "brokerage_taxes_charges_inr": round(sum(float(row.get("brokerage_taxes_charges_inr") or 0) for row in ordered), 2),
        "total_execution_cost_inr": round(costs, 2),
        "execution_cost_pct_of_gross_winning_pnl": (
            round(100 * costs / gross_winning, 4) if gross_winning > 0 else None
        ),
        "net_pnl_inr": round(sum(net), 2),
        "profit_factor": (
            round(sum(winners) / abs(sum(losers)), 6)
            if losers else (math.inf if winners else 0.0)
        ),
        "maximum_drawdown_inr": round(max_drawdown, 2),
        "average_winner_inr": round(statistics.mean(winners), 2) if winners else None,
        "average_loser_inr": round(statistics.mean(losers), 2) if losers else None,
        "expectancy_inr": round(statistics.mean(net), 2) if net else 0.0,
        "average_holding_minutes": round(statistics.mean(holds), 3) if holds else None,
        "maximum_consecutive_losses": max_consecutive,
        "profitable_days": sum(value > 0 for value in daily_values),
        "losing_days": sum(value < 0 for value in daily_values),
        "zero_trade_days": sum(not any(
            trade["session_date"] == day for trade in ordered
        ) for day in daily),
        "daily_pnl_ci95_low_mean_inr": round(ci_low, 2) if ci_low is not None else None,
        "daily_pnl_ci95_high_mean_inr": round(ci_high, 2) if ci_high is not None else None,
        "net_excluding_largest_winner_inr": round(sum(net) - (top_sorted[0] if top_sorted else 0), 2),
        "net_excluding_two_largest_winners_inr": round(sum(net) - sum(top_sorted[:2]), 2),
        "net_excluding_best_day_inr": round(sum(net) - daily.get(daily_best, 0.0), 2),
        "best_day": daily_best,
        "november_pnl_inr": round(month_totals.get("2026-11", 0.0), 2),
        "december_pnl_inr": round(month_totals.get("2026-12", 0.0), 2),
        "peak_capital_utilization_inr": round(
            max((float(row.get("capital_deployed_inr") or 0) for row in ordered), default=0.0),
            2,
        ),
    }


def _strategy_summaries(
    configs: Sequence[ResearchConfig],
    trades_by_config: Mapping[str, Sequence[Mapping[str, object]]],
    rejects_by_config: Mapping[str, Sequence[Mapping[str, object]]],
    session_dates: Sequence[date],
) -> list[dict[str, object]]:
    output = []
    for config in configs:
        trades = trades_by_config.get(config.config_id, ())
        output.append({
            "configuration": config.config_id,
            "setup": config.setup,
            "breakout_lookback": config.lookback if config.setup == "breakout" else "",
            "5m_supertrend_enabled": config.use_5m_supertrend,
            "moneyness": config.moneyness,
            "stop_mode": config.stop_mode,
            "target_r": config.target_r,
            "maximum_hold_minutes": config.max_hold_minutes,
            "lots": config.lots if not config.risk_controlled else "risk_controlled",
            "slippage_per_side_pct": 100 * config.slippage_rate,
            "entry_filter": config.entry_filter or "none",
            "option_confirmation": config.option_confirmation or "none",
            "exit_variant": config.exit_variant,
            "risk_controlled": config.risk_controlled,
            "rejected_signal_count": len(rejects_by_config.get(config.config_id, ())),
            "entry_window_violations": sum(
                not _entry_time_allowed(_stamp(trade["entry_timestamp"]))
                for trade in trades
            ),
            **_metrics(trades, session_dates),
        })
    return output


def _equity_and_daily(
    configs: Sequence[ResearchConfig],
    trades_by_config: Mapping[str, Sequence[Mapping[str, object]]],
    session_dates: Sequence[date],
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    daily_rows: list[dict[str, object]] = []
    curve: list[dict[str, object]] = []
    for config in configs:
        trades = sorted(
            trades_by_config.get(config.config_id, ()),
            key=lambda row: str(row["exit_timestamp"]),
        )
        daily = _daily_values(trades, session_dates)
        equity = INITIAL_CAPITAL
        high_water = INITIAL_CAPITAL
        for session_date in session_dates:
            day = session_date.isoformat()
            day_trades = [row for row in trades if row["session_date"] == day]
            start_equity = equity
            for trade in day_trades:
                equity += float(trade.get("net_pnl_inr") or 0)
                high_water = max(high_water, equity)
                curve.append({
                    "configuration": config.config_id,
                    "timestamp": trade["exit_timestamp"],
                    "session_date": day,
                    "equity_inr": round(equity, 2),
                    "drawdown_inr": round(high_water - equity, 2),
                    "trade_pnl_inr": trade["net_pnl_inr"],
                })
            daily_rows.append({
                "configuration": config.config_id,
                "session_date": day,
                "starting_equity_inr": round(start_equity, 2),
                "trade_count": len(day_trades),
                "daily_net_pnl_inr": round(daily[day], 2),
                "ending_equity_inr": round(equity, 2),
            })
    return daily_rows, curve


def _cost_analysis(
    configs: Sequence[ResearchConfig],
    trades_by_config: Mapping[str, Sequence[Mapping[str, object]]],
) -> list[dict[str, object]]:
    output: list[dict[str, object]] = []
    for config in configs:
        trades = trades_by_config.get(config.config_id, ())
        gross_wins = sum(
            max(0.0, float(row.get("gross_pnl_inr") or 0)) for row in trades
        )
        costs = sum(
            float(row.get("slippage_cost_inr") or 0)
            + float(row.get("brokerage_taxes_charges_inr") or 0)
            for row in trades
        )
        break_even = [
            float(row["break_even_premium_move_pct"])
            for row in trades if row.get("break_even_premium_move_pct") is not None
        ]
        output.append({
            "configuration": config.config_id,
            "trades": len(trades),
            "gross_winning_pnl_inr": round(gross_wins, 2),
            "total_slippage_inr": round(sum(float(row.get("slippage_cost_inr") or 0) for row in trades), 2),
            "total_brokerage_taxes_inr": round(sum(float(row.get("brokerage_taxes_charges_inr") or 0) for row in trades), 2),
            "total_cost_inr": round(costs, 2),
            "execution_cost_pct_of_gross_winning_pnl": round(100 * costs / gross_wins, 4) if gross_wins else None,
            "average_break_even_premium_move_pct": round(statistics.mean(break_even), 4) if break_even else None,
            "slippage_per_side_pct": round(config.slippage_rate * 100, 4),
        })
    return output


def _time_of_day_rows(
    configs: Sequence[ResearchConfig],
    trades_by_config: Mapping[str, Sequence[Mapping[str, object]]],
) -> list[dict[str, object]]:
    output = []
    for config in configs:
        trades = trades_by_config.get(config.config_id, ())
        for label, start, end in TIME_BINS:
            subset = [
                row for row in trades
                if start <= _stamp(row["entry_timestamp"]).time() < end
            ]
            summary = _metrics(subset, [])
            output.append({
                "configuration": config.config_id,
                "time_bin": label,
                "trades": summary["trades"],
                "win_rate_pct": summary["win_rate_pct"],
                "gross_pnl_inr": summary["gross_pnl_inr"],
                "slippage_cost_inr": summary["slippage_cost_inr"],
                "brokerage_taxes_charges_inr": summary["brokerage_taxes_charges_inr"],
                "net_pnl_inr": summary["net_pnl_inr"],
                "profit_factor": summary["profit_factor"],
                "maximum_drawdown_inr": summary["maximum_drawdown_inr"],
                "expectancy_inr": summary["expectancy_inr"],
                "average_holding_minutes": summary["average_holding_minutes"],
            })
    return output


def _two_proportion_p(first: Sequence[bool], second: Sequence[bool]) -> float | None:
    if not first or not second:
        return None
    pooled = (sum(first) + sum(second)) / (len(first) + len(second))
    variance = pooled * (1 - pooled) * (1 / len(first) + 1 / len(second))
    if variance <= 0:
        return None
    z = abs(statistics.mean(first) - statistics.mean(second)) / math.sqrt(variance)
    return math.erfc(z / math.sqrt(2))


def _indicator_comparison(
    trades: Sequence[Mapping[str, object]],
    snapshots: Sequence[Mapping[str, object]],
) -> list[dict[str, object]]:
    snapshot_map = {
        (
            row.get("configuration"), row.get("index"), row.get("session_date"),
            row.get("signal_timestamp"), row.get("side"),
        ): row
        for row in snapshots
    }
    definitions = (
        ("ema9_21_aligned", lambda row, side: (_float(row, "ema9") or 0) > (_float(row, "ema21") or 0) if side == "CE" else (_float(row, "ema9") or 0) < (_float(row, "ema21") or 0)),
        ("close_on_correct_side_ema9", lambda row, side: float(row["underlying_close"]) > float(row["ema9"]) if side == "CE" else float(row["underlying_close"]) < float(row["ema9"])),
        ("ema9_rising_directionally", lambda row, side: (_float(row, "ema9") or 0) > (_float(row, "ema9_prior") or 0) if side == "CE" else (_float(row, "ema9") or 0) < (_float(row, "ema9_prior") or 0)),
        ("di_directional", lambda row, side: (_float(row, "plus_di") or 0) > (_float(row, "minus_di") or 0) if side == "CE" else (_float(row, "minus_di") or 0) > (_float(row, "plus_di") or 0)),
        ("adx_ge_20", lambda row, _side: _float(row, "adx14") is not None and float(row["adx14"]) >= 20),
        ("adx_rising_3m", lambda row, _side: _float(row, "adx_rising_3") is not None and _truth(row["adx_rising_3"])),
        ("atr_expansion_ge_1_1", lambda row, _side: _float(row, "atr_expansion_ratio") is not None and float(row["atr_expansion_ratio"]) >= 1.1),
        ("bb_uncompressed", lambda row, _side: row.get("bb_compressed") is False),
        ("supertrend_5m_aligned", lambda row, side: row.get("supertrend_5m_direction") == (1 if side == "CE" else -1)),
        ("ema50_aligned", lambda row, side: (_float(row, "ema21") or 0) > (_float(row, "ema50") or 0) if side == "CE" else (_float(row, "ema21") or 0) < (_float(row, "ema50") or 0)),
        ("rsi_directional", lambda row, side: _float(row, "rsi14") is not None and (float(row["rsi14"]) > 50 if side == "CE" else float(row["rsi14"]) < 50)),
        ("macd_histogram_directional", lambda row, side: _float(row, "macd_histogram") is not None and (float(row["macd_histogram"]) > 0 if side == "CE" else float(row["macd_histogram"]) < 0)),
        ("option_relative_volume_ge_1_2", lambda row, _side: _float(row, "option_relative_volume") is not None and float(row["option_relative_volume"]) >= 1.2),
    )
    observations: list[tuple[str, bool, bool, float]] = []
    matched_count = 0
    baseline_trades = [trade for trade in trades if trade.get("configuration") == "baseline"]
    for trade in baseline_trades:
        key = (
            trade.get("configuration"), trade.get("index"), trade.get("session_date"),
            trade.get("signal_timestamp"), trade.get("side"),
        )
        snapshot = snapshot_map.get(key)
        if snapshot is None:
            continue
        matched_count += 1
        for name, predicate in definitions:
            try:
                state = predicate(snapshot, str(trade["side"]))
            except (KeyError, TypeError, ValueError):
                continue
            observations.append((
                name, bool(state), float(trade["net_pnl_inr"]) > 0,
                float(trade["net_pnl_inr"]),
            ))
    output: list[dict[str, object]] = []
    for name, _ in definitions:
        rows = [item for item in observations if item[0] == name]
        true_rows = [item for item in rows if item[1]]
        false_rows = [item for item in rows if not item[1]]
        p_value = _two_proportion_p(
            [item[2] for item in true_rows],
            [item[2] for item in false_rows],
        )
        constant = not true_rows or not false_rows
        for state_name, group in (("true", true_rows), ("false", false_rows)):
            pnls = [item[3] for item in group]
            winners = [value for value in pnls if value > 0]
            losers = [value for value in pnls if value < 0]
            output.append({
                "configuration": "baseline",
                "indicator": name,
                "condition_state": state_name,
                "trades": len(group),
                "win_rate_pct": round(100 * len(winners) / len(group), 4) if group else None,
                "net_pnl_inr": round(sum(pnls), 2),
                "profit_factor": (
                    round(sum(winners) / abs(sum(losers)), 6)
                    if losers else None
                ),
                "average_net_pnl_inr": round(statistics.mean(pnls), 2) if pnls else None,
                "p_value_win_rate_difference": None if constant else p_value,
                "p_value_note": (
                    "undefined: feature is constant or one group is empty"
                    if constant else "uncorrected two-proportion approximation; exploratory only"
                ),
                "snapshot_trade_match_count": matched_count,
            })
    variable = [
        row for row in output
        if row["condition_state"] == "true"
        and row.get("p_value_win_rate_difference") is not None
    ]
    variable.sort(key=lambda row: float(row["p_value_win_rate_difference"]))
    running = 1.0
    count = len(variable)
    q_values: dict[str, float] = {}
    for rank in range(count, 0, -1):
        row = variable[rank - 1]
        running = min(
            running,
            float(row["p_value_win_rate_difference"]) * count / rank,
        )
        q_values[str(row["indicator"])] = min(1.0, running)
    for row in output:
        row["q_value_bh"] = q_values.get(str(row["indicator"]))
    return output


def _dimension_comparisons(
    trades_by_config: Mapping[str, Sequence[Mapping[str, object]]],
    event_opportunities: Sequence[Mapping[str, object]],
    session_dates: Sequence[date],
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    strike_rows: list[dict[str, object]] = []
    for config_id in (
        "baseline", "strike_one_step_itm", "strike_one_step_otm",
        "strike_two_step_otm",
    ):
        trades = list(trades_by_config.get(config_id, ()))
        strike_rows.append({
            "configuration": config_id,
            "moneyness": trades[0]["moneyness"] if trades else (
                "ATM" if config_id == "baseline" else config_id.replace("strike_", "")
            ),
            **_metrics(trades, session_dates),
        })
    for moneyness, _ in MONEYNESS:
        subset = [row for row in event_opportunities if row.get("moneyness") == moneyness]
        for label, _, _ in EVENT_LABELS:
            valid = [row for row in subset if row.get(f"event_{label}") is not None]
            hits = sum(_truth(row.get(f"event_{label}")) for row in valid)
            strike_rows.append({
                "configuration": "event_opportunity_study",
                "moneyness": moneyness,
                "label": label,
                "eligible_opportunities": len(valid),
                "events": hits,
                "event_probability_pct": round(100 * hits / len(valid), 4) if valid else None,
            })
    expiry_rows: list[dict[str, object]] = []
    for config_id, trades in trades_by_config.items():
        for category in ("0DTE", "1DTE", "2plus_DTE"):
            subset = [row for row in trades if row.get("expiry_category") == category]
            if subset:
                expiry_rows.append({
                    "configuration": config_id,
                    "expiry_category": category,
                    **_metrics(subset, session_dates),
                })
    for category in ("0DTE", "1DTE", "2plus_DTE"):
        subset = [row for row in event_opportunities if row.get("expiry_category") == category]
        for label, _, _ in EVENT_LABELS:
            valid = [row for row in subset if row.get(f"event_{label}") is not None]
            hits = sum(_truth(row.get(f"event_{label}")) for row in valid)
            expiry_rows.append({
                "configuration": "event_opportunity_study",
                "expiry_category": category,
                "label": label,
                "eligible_opportunities": len(valid),
                "events": hits,
                "event_probability_pct": round(100 * hits / len(valid), 4) if valid else None,
            })
    return strike_rows, expiry_rows


def _write_drawdown_svg(
    path: Path,
    trades: Sequence[Mapping[str, object]],
) -> None:
    ordered = sorted(trades, key=lambda row: str(row["exit_timestamp"]))
    equity = INITIAL_CAPITAL
    high_water = equity
    values = [(0, equity)]
    for position, trade in enumerate(ordered, 1):
        equity += float(trade.get("net_pnl_inr") or 0)
        high_water = max(high_water, equity)
        values.append((position, high_water - equity))
    width, height, margin = 900, 320, 32
    maximum = max((value for _, value in values), default=0.0)
    maximum = max(maximum, 1.0)
    points = []
    for position, drawdown in values:
        x = margin + (width - 2 * margin) * position / max(1, len(values) - 1)
        y = height - margin - (height - 2 * margin) * drawdown / maximum
        points.append(f"{x:.1f},{y:.1f}")
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">'
        '<rect width="100%" height="100%" fill="white"/>'
        f'<text x="{margin}" y="20" font-family="sans-serif" font-size="14">Baseline drawdown (₹); max ₹{maximum:,.2f}</text>'
        f'<polyline fill="none" stroke="#b42318" stroke-width="2" points="{" ".join(points)}"/>'
        f'<line x1="{margin}" y1="{height-margin}" x2="{width-margin}" y2="{height-margin}" stroke="#777"/>'
        '</svg>'
    )
    path.write_text(svg, encoding="utf-8")


def _md_table(
    rows: Sequence[Mapping[str, object]],
    columns: Sequence[tuple[str, str]],
    limit: int | None = None,
) -> str:
    selected = list(rows[:limit] if limit is not None else rows)
    if not selected:
        return "_No rows._"
    head = "| " + " | ".join(label for label, _ in columns) + " |"
    divider = "| " + " | ".join("---" for _ in columns) + " |"
    body = []
    for row in selected:
        cells = []
        for _, key in columns:
            value = row.get(key)
            if value is None or value == "":
                cells.append("—")
            elif isinstance(value, float):
                cells.append(f"{value:.4f}".rstrip("0").rstrip("."))
            else:
                cells.append(str(value).replace("|", "\\|").replace("\n", " "))
        body.append("| " + " | ".join(cells) + " |")
    return "\n".join((head, divider, *body))


def _report_markdown(
    *,
    start_date: date,
    end_date: date,
    session_dates: Sequence[date],
    configs: Sequence[ResearchConfig],
    summaries: Sequence[Mapping[str, object]],
    audit: Sequence[Mapping[str, object]],
    indicator_rows: Sequence[Mapping[str, object]],
    event_summary: Sequence[Mapping[str, object]],
    event_capture: Sequence[Mapping[str, object]],
    strike_rows: Sequence[Mapping[str, object]],
    expiry_rows: Sequence[Mapping[str, object]],
    exit_rows: Sequence[Mapping[str, object]],
    time_rows: Sequence[Mapping[str, object]],
    risk_rejections: Sequence[Mapping[str, object]],
) -> str:
    by_config = {str(row["configuration"]): row for row in summaries}
    primary_names = (
        "baseline", "breakout_5", "breakout_10", "first_ema_pullback",
        "original_pullback", "supertrend_disabled",
    )
    primary = [by_config[name] for name in primary_names if name in by_config]
    high_count = sum(
        int(row.get("trades") or 0) >= 20
        and float(row.get("net_pnl_inr") or 0) > 0
        and float(row.get("profit_factor") or 0) > 1
        and float(row.get("november_pnl_inr") or 0) > 0
        and float(row.get("december_pnl_inr") or 0) > 0
        and (
            _float(row, "daily_pnl_ci95_low_mean_inr") is not None
            and float(row["daily_pnl_ci95_low_mean_inr"]) > 0
        )
        for row in summaries
    )
    primary_baseline = by_config.get("baseline", {})
    sensitivity_names = ("baseline", "slippage_0_50pct", "slippage_1pct")
    sensitivity = [by_config[name] for name in sensitivity_names if name in by_config]
    window_violations = sum(
        int(row.get("entry_window_violations") or 0) for row in summaries
    )
    report = [
        "# NEWKING V3 Paper-Only Research",
        "",
        f"- Simulation dates: {start_date.isoformat()} through {end_date.isoformat()}",
        f"- Archived sessions with index data in the requested period: {len(session_dates)}.",
        "- Instruments: NIFTY and SENSEX options; historical contract lot sizes.",
        "- Development data only: November and December 2026 were previously examined. No genuinely unseen out-of-sample sessions are available.",
        "- Strict entry window: 10:00–14:30 IST. Open positions are exited by 15:20; no overnight trades.",
        f"- Entry-window invariant: {window_violations} trade(s) across all configurations entered outside 10:00–14:30.",
        "- Execution: actual option candle open at the next minute, with 0.25%, 0.50% or 1.00% adverse slippage per side and the existing brokerage/tax schedule. Historical bid/ask quotes are unavailable, so fills remain approximations.",
        "- The runner is research-only; no broker/live orders are submitted and no existing strategy, market data or prior result is modified.",
        "",
        "## Executive conclusion",
        "",
        (
            "No configuration meets the conservative in-sample screen (at least 20 trades, positive net P&L and PF above 1, positive November and December P&L, and a positive lower bound of the daily-session bootstrap interval). "
            if high_count == 0 else
            f"{high_count} configuration(s) meet the conservative in-sample screen, but this is exploratory development evidence, not validation. "
        ) + "The results cannot establish an edge; any apparently favorable row remains exposed to small samples, multiple comparisons, correlated trades, execution uncertainty and the lack of unseen validation.",
        (
            f"The predefined 3-candle baseline recorded {primary_baseline.get('trades', 0)} trades and net P&L ₹{float(primary_baseline.get('net_pnl_inr') or 0):,.2f} "
            f"(PF {primary_baseline.get('profit_factor', 0)}). The test ran {len(configs)} predeclared configurations, changing one parameter at a time; it did not run an exhaustive parameter search."
        ),
        "",
        "## 1. Data-quality audit and corrected anomalies",
        "",
        _md_table(audit, (
            ("Check", "check"),
            ("Severity", "severity"),
            ("Observed", "observed"),
            ("Handling", "handling"),
        )),
        "",
        "Index candles in this archive have no usable volume; index VWAP and index relative volume are therefore unavailable and are not replaced with EMA20 or fabricated volume. Option participation uses only actual contract volume. The continuous V3 indicator series is computed chronologically across available sessions, while intraday structure and breakout lookbacks reset at each session.",
        "The prior event metrics reported ADX-rising and ATR-expansion as constant-false with zero p-values. Those p-values are invalid for constant predictors. V3 computes rising ADX and ATR14/SMA50 directly; its indicator comparison leaves p-values undefined whenever either comparison group is empty or the test variance is zero, then applies BH adjustment to the remaining exploratory comparisons.",
        "The prior 41 skips in the confirmed-swing 2R/15m replay were all `previous_replayed_position_still_open`, not missing swing stops. V3 separates portfolio blocks, invalid stops, missing candles and risk-limit skips.",
        "Trade P&L is aggregated from a single trade ledger for each configuration. V3 indicator snapshots are emitted from the same feature object and exact signal timestamp used to create each order candidate; the audit records the achieved trade/snapshot join count.",
        "",
        "## 2. Predefined baseline and independent setups",
        "",
        "The baseline uses EMA9/21, ADX14 ≥20, directional DI, no BB compression, a completed 1-minute candle, 3-candle breakout with a 0.05 ATR buffer and a ≥55% directional body, ATM, 2R, 15 minutes, confirmed swing stop and one lot. EMA50, RSI, MACD and major swings are logged but are not mandatory baseline filters. Five-minute SuperTrend is enabled in the baseline and disabled in a separate configuration.",
        _md_table(primary, (
            ("Configuration", "configuration"),
            ("N", "trades"),
            ("Win %", "win_rate_pct"),
            ("Gross ₹", "gross_pnl_inr"),
            ("Slippage ₹", "slippage_cost_inr"),
            ("Charges ₹", "brokerage_taxes_charges_inr"),
            ("Net ₹", "net_pnl_inr"),
            ("PF", "profit_factor"),
            ("Max DD ₹", "maximum_drawdown_inr"),
            ("Avg hold", "average_holding_minutes"),
            ("Nov ₹", "november_pnl_inr"),
            ("Dec ₹", "december_pnl_inr"),
        )),
        "",
        "Three-, five- and ten-candle breakouts, first EMA pullback and the original standalone pullback are evaluated separately. The original pullback keeps its archived setup/stop/EMA21 exit logic; only the common time window, historical next-open execution, costs and one-lot comparison are applied.",
        "",
        "## 3. Indicators, filters and late-entry checks",
        "",
        "Filter tests reject only the stated condition and are compared independently against the unrestricted baseline. Option confirmation tests are also independent; the underlying-only baseline does not require option momentum. Filter effects are descriptive in the executed baseline sample, not causal proof.",
        _md_table(
            [
                row for row in indicator_rows
                if row.get("condition_state") == "true"
            ],
            (
                ("Indicator", "indicator"),
                ("N", "trades"),
                ("Win %", "win_rate_pct"),
                ("Net ₹", "net_pnl_inr"),
                ("PF", "profit_factor"),
                ("p", "p_value_win_rate_difference"),
                ("BH q", "q_value_bh"),
                ("Note", "p_value_note"),
            ),
            limit=20,
        ),
        "",
        "Each order-candidate snapshot records option premium returns over 1/3/5 minutes, underlying ROC over 1/3/5 minutes, EMA distances in ATR units, candle range/ATR, breakout distance and directional candle streak. A filter may not improve net results; no candidate is selected by its best in-sample row.",
        "",
        "## 4. Historical momentum events and option selection",
        "",
        "Momentum labels use only future option closes for research outcomes; features and strike choice are fixed using information available at signal time. Entries are considered only when the next-minute option open is executable and premium is at least ₹20. The closest available expiry is selected, then ATM/ITM/OTM moneyness is resolved from the signal-time chain.",
        _md_table(
            [
                row for row in event_summary
                if row.get("breakdown_dimension") == "ALL"
            ],
            (
                ("Label", "label"),
                ("Eligible", "eligible_opportunities"),
                ("Events", "contract_event_samples"),
                ("Base %", "base_event_probability_pct"),
                ("Dedup contracts", "deduplicated_contract_events"),
                ("Underlying events", "deduplicated_underlying_events"),
            ),
        ),
        "",
        "Expiry-day, one-day-before-expiry, 2+ DTE and all-day categories, plus ATM/one-step ITM/one-step OTM/two-step OTM results, are exported separately. Event clusters are deduplicated by contract and by underlying index/side; overlapping timestamps and correlated strikes are not counted as independent events.",
        _md_table(
            [
                row for row in strike_rows
                if row.get("configuration") != "event_opportunity_study"
            ],
            (
                ("Configuration", "configuration"),
                ("Moneyness", "moneyness"),
                ("N", "trades"),
                ("Net ₹", "net_pnl_inr"),
                ("PF", "profit_factor"),
            ),
        ),
        "",
        _md_table(
            [
                row for row in strike_rows
                if row.get("configuration") == "event_opportunity_study"
                and row.get("label") == "10pct_5m"
            ],
            (
                ("Moneyness", "moneyness"),
                ("Eligible", "eligible_opportunities"),
                ("Events", "events"),
                ("Probability %", "event_probability_pct"),
            ),
        ),
        "",
        _md_table(
            [
                row for row in expiry_rows
                if row.get("configuration") == "event_opportunity_study"
                and row.get("label") == "10pct_5m"
            ],
            (
                ("Expiry", "expiry_category"),
                ("Eligible", "eligible_opportunities"),
                ("Events", "events"),
                ("Probability %", "event_probability_pct"),
            ),
        ),
        _md_table(
            [
                row for row in event_capture
                if row.get("configuration") == "baseline"
            ],
            (
                ("Label", "label"),
                ("Events", "underlying_events_with_observed_hit_time"),
                ("Captured", "same_contract_events_captured"),
                ("Capture %", "same_contract_capture_rate_pct"),
                ("Trade hit %", "trade_threshold_hit_rate_pct"),
                ("False-positive %", "false_positive_rate_pct"),
                ("Movement captured %", "average_event_movement_captured_pct"),
            ),
        ),
        "",
        "## 5. Stops, targets, exits and risk controls",
        "",
        "Stop/target levels are based on the underlying index. Confirmed swing stops use the latest causal 3-bar pivot with a 0.10 ATR buffer; a pivot is not available until its right-side confirmation candles have closed. Stop wins when a 1-minute candle touches both stop and target. Exits fill at the next exact valid option candle open. Missing/invalid entry or exit candles and stops on the wrong side of entry are logged, not silently priced.",
        _md_table(
            [
                row for row in exit_rows
                if row.get("configuration") in {
                    "baseline", "stop_1atr", "stop_1_5atr", "stop_2atr",
                    "target_1_5r", "target_2_5r", "hold_5m", "hold_10m",
                    "exit_breakeven_1r", "exit_trail_ema9", "exit_trail_swing",
                    "exit_supertrend_reversal", "exit_no_progress_3m",
                }
            ],
            (
                ("Configuration", "configuration"),
                ("N", "trades"),
                ("Net ₹", "net_pnl_inr"),
                ("PF", "profit_factor"),
                ("Max DD ₹", "maximum_drawdown_inr"),
                ("Rejected", "rejected_signal_count"),
            ),
        ),
        "",
        f"The separate risk-controlled portfolio had {sum(row.get('configuration') == 'risk_controlled' and 'minimum_lot_exceeds_1pct_equity_risk_budget' in str(row.get('reject_reason')) for row in risk_rejections)} minimum-lot risk-budget skips. It allows one position across both indices, at most three trades/day, two consecutive losses/day, a 3% daily loss limit, 1% planned risk/trade and a 5-minute post-stop cooldown. Risk uses a rolling 20-bar option/underlying empirical sensitivity with a 25% buffer (full-premium downside when unavailable); this sizing estimate is not a fixed delta and does not synthesize exit prices.",
        "",
        "## 6. Execution costs, time of day and consistency",
        "",
        _md_table(sensitivity, (
            ("Configuration", "configuration"),
            ("N", "trades"),
            ("Gross ₹", "gross_pnl_inr"),
            ("Slippage ₹", "slippage_cost_inr"),
            ("Charges ₹", "brokerage_taxes_charges_inr"),
            ("Net ₹", "net_pnl_inr"),
            ("Cost / gross winners %", "execution_cost_pct_of_gross_winning_pnl"),
            ("Daily mean CI low", "daily_pnl_ci95_low_mean_inr"),
            ("Daily mean CI high", "daily_pnl_ci95_high_mean_inr"),
        )),
        "",
        "Per-configuration monthly results, daily profitable/losing counts, daily bootstrap uncertainty, best-day/top-winner sensitivity, capital utilization, and equity curve are in the CSV outputs. Time-of-day results use the nine predefined 30-minute bins; no interval is automatically selected as best.",
        _md_table(
            [
                row for row in time_rows
                if row.get("configuration") == "baseline"
            ],
            (
                ("Time", "time_bin"),
                ("N", "trades"),
                ("Win %", "win_rate_pct"),
                ("Net ₹", "net_pnl_inr"),
                ("PF", "profit_factor"),
                ("Avg hold", "average_holding_minutes"),
            ),
        ),
        "",
        "## 7. Limitations and conclusion",
        "",
        "The option candles are historical OHLCV, not bid/ask quotes. The archive is sparse and one December session is incomplete. Slippage is an adverse fixed percentage per side; queue position, spread, market impact and option execution during intrabar stop touches cannot be reconstructed. Underlying bar stop/target ordering is conservative (stop first), but the realized option price is the next valid minute open.",
        "No strategy should be promoted to live use from these results. Preserve the rules and evaluate them paper-forward on genuinely unseen sessions before making any development claim. A lack of trades outside the 10:00–14:30 window is intentional.",
        "",
        "Generated outputs include `data_quality_audit.csv`, `strategy_comparison.csv`, `indicator_comparison.csv`, `strike_comparison.csv`, `expiry_comparison.csv`, `exit_comparison.csv`, `momentum_capture.csv`, `time_of_day_analysis.csv`, `trade_log.csv`, `rejected_signals.csv`, `daily_pnl.csv`, `cost_analysis.csv`, `equity_curve.csv`, `drawdown_chart.svg`, and the same-time `indicator_snapshots.csv`.",
    ]
    return "\n".join(report) + "\n"


def run_research(
    *,
    candle_dir: Path = DEFAULT_CANDLE_DIR,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    instrument_master: Path = DEFAULT_INSTRUMENT_MASTER,
    start_date: date = DEFAULT_START_DATE,
    end_date: date = DEFAULT_END_DATE,
) -> dict[str, Path]:
    if end_date < start_date:
        raise ValueError("end_date must be on or after start_date")
    output_resolved = output_dir.resolve()
    protected = {
        PREVIOUS_RESEARCH_DIR.resolve(),
        (WORKSPACE / "data" / "newking").resolve(),
        (WORKSPACE / "data" / "newking_v2").resolve(),
        (WORKSPACE / "data" / "kingmaker_momentum_scalper_phase2").resolve(),
    }
    if output_resolved in protected:
        raise ValueError(f"Refusing to overwrite an existing strategy/research output: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    warmup_start = max(date.min, start_date - timedelta(days=14))
    data = load_replay_data(
        candle_dir=candle_dir,
        instrument_master=instrument_master,
        start_date=warmup_start,
        end_date=end_date,
    )
    feature_map, _ = _build_continuous_features(data)
    option_series, option_times, volume_reliable = _build_option_series(data)
    underlying_closes = {
        (index, row["timestamp"]): float(row["close"])
        for (index, _), features in feature_map.items()
        for row in features
    }
    option_feature_engine = OptionFeatureEngine(data, underlying_closes)
    session_dates = sorted({
        session_date for _, session_date in feature_map
        if start_date <= session_date <= end_date
    })
    if not session_dates:
        raise ValueError("No complete underlying feature sessions fall inside the requested dates.")

    audit = _audit_data_quality(data, feature_map, option_series)
    paths = {
        "audit": output_dir / "data_quality_audit.csv",
        "strategy": output_dir / "strategy_comparison.csv",
        "indicator": output_dir / "indicator_comparison.csv",
        "strike": output_dir / "strike_comparison.csv",
        "expiry": output_dir / "expiry_comparison.csv",
        "exit": output_dir / "exit_comparison.csv",
        "capture": output_dir / "momentum_capture.csv",
        "time": output_dir / "time_of_day_analysis.csv",
        "trades": output_dir / "trade_log.csv",
        "rejects": output_dir / "rejected_signals.csv",
        "daily": output_dir / "daily_pnl.csv",
        "cost": output_dir / "cost_analysis.csv",
        "equity": output_dir / "equity_curve.csv",
        "drawdown": output_dir / "drawdown_chart.svg",
        "snapshots": output_dir / "indicator_snapshots.csv",
        "events": output_dir / "momentum_events.csv",
        "event_summary": output_dir / "event_summary.csv",
        "manifest": output_dir / "run_manifest.json",
        "report": output_dir / "research_report.md",
    }
    _write_csv(paths["audit"], audit)

    opportunities = _event_opportunities(
        data, feature_map, option_series, option_times, volume_reliable,
        start_date, end_date,
    )
    event_summary = _event_summary(opportunities)
    deduplicated_events = [
        {
            "label": label,
            "event_unit": unit,
            **event,
        }
        for label, _, horizon in EVENT_LABELS
        for unit, group_fields in (
            ("contract", ("index", "side", "session_date", "option_symbol")),
            ("underlying", ("index", "side", "session_date")),
        )
        for event in _deduplicate_events(
            opportunities, label, horizon, group_fields,
        )
    ]
    configs = build_configs()
    trades_by_config: dict[str, list[dict[str, object]]] = {}
    rejects_by_config: dict[str, list[dict[str, object]]] = {}
    snapshots: list[dict[str, object]] = []
    equity_rows: list[dict[str, object]] = []
    for config in configs:
        trades, rejects, config_snapshots, config_equity = _backtest_config(
            data, feature_map, option_series, option_times, volume_reliable,
            option_feature_engine, config, start_date, end_date,
        )
        trades_by_config[config.config_id] = trades
        rejects_by_config[config.config_id] = rejects
        snapshots.extend(config_snapshots)
        equity_rows.extend(config_equity)
    all_trades = [
        trade for config in configs
        for trade in trades_by_config[config.config_id]
    ]
    all_rejects = [
        rejection for config in configs
        for rejection in rejects_by_config[config.config_id]
    ]
    summaries = _strategy_summaries(
        configs, trades_by_config, rejects_by_config, session_dates,
    )
    summary_by_config = {
        str(row["configuration"]): row for row in summaries
    }
    for config in configs:
        config_trades = trades_by_config[config.config_id]
        summary = summary_by_config[config.config_id]
        if int(summary["entry_window_violations"]) != 0:
            raise RuntimeError(
                f"Entry-window invariant violated in {config.config_id} trade log."
            )
        if int(summary["trades"]) != len(config_trades) or round(
            float(summary["net_pnl_inr"]), 2
        ) != round(sum(float(row["net_pnl_inr"]) for row in config_trades), 2):
            raise RuntimeError(
                f"{config.config_id} summary does not reconcile to its trade ledger."
            )
    daily_rows, equity_curve = _equity_and_daily(
        configs, trades_by_config, session_dates,
    )
    cost_rows = _cost_analysis(configs, trades_by_config)
    time_rows = _time_of_day_rows(configs, trades_by_config)
    baseline_indicators = _indicator_comparison(
        all_trades, snapshots,
    )
    strike_rows, expiry_rows = _dimension_comparisons(
        trades_by_config, opportunities, session_dates,
    )
    event_capture = _event_capture(opportunities, trades_by_config)
    exit_config_ids = {
        "baseline", "stop_1atr", "stop_1_5atr", "stop_2atr",
        "target_1_5r", "target_2_5r", "hold_5m", "hold_10m",
        "exit_breakeven_1r", "exit_trail_ema9", "exit_trail_swing",
        "exit_supertrend_reversal", "exit_no_progress_3m", "original_pullback",
    }
    exit_rows = [
        row for row in summaries if row.get("configuration") in exit_config_ids
    ]
    baseline_snapshot_keys = {
        (
            row.get("configuration"), row.get("index"), row.get("session_date"),
            row.get("signal_timestamp"), row.get("side"),
        )
        for row in snapshots
    }
    baseline_trade_rows = trades_by_config.get("baseline", [])
    matched_trade_snapshots = sum(
        (
            "baseline", row["index"], row["session_date"],
            row["signal_timestamp"], row["side"],
        ) in baseline_snapshot_keys
        for row in baseline_trade_rows
    )
    audit.append({
        "check": "v3_indicator_snapshot_trade_match",
        "severity": "info",
        "observed": f"{matched_trade_snapshots}/{len(baseline_trade_rows)} baseline trades joined to signal snapshots on index/date/time/side/configuration",
        "handling": "Trade-time features and indicator comparisons use these exact matches; unmatched trades are not imputed.",
    })
    _write_csv(paths["audit"], audit)
    _write_csv(paths["strategy"], summaries)
    _write_csv(paths["indicator"], baseline_indicators)
    _write_csv(paths["strike"], strike_rows)
    _write_csv(paths["expiry"], expiry_rows)
    _write_csv(paths["exit"], exit_rows)
    _write_csv(paths["capture"], event_capture)
    _write_csv(paths["time"], time_rows)
    _write_csv(paths["trades"], all_trades)
    _write_csv(paths["rejects"], all_rejects)
    _write_csv(paths["daily"], daily_rows)
    _write_csv(paths["cost"], cost_rows)
    _write_csv(paths["equity"], equity_curve)
    _write_csv(paths["snapshots"], snapshots)
    _write_csv(paths["events"], deduplicated_events)
    _write_csv(paths["event_summary"], event_summary)
    _write_drawdown_svg(paths["drawdown"], trades_by_config.get("baseline", ()))
    paths["report"].write_text(
        _report_markdown(
            start_date=start_date,
            end_date=end_date,
            session_dates=session_dates,
            configs=configs,
            summaries=summaries,
            audit=audit,
            indicator_rows=baseline_indicators,
            event_summary=event_summary,
            event_capture=event_capture,
            strike_rows=strike_rows,
            expiry_rows=expiry_rows,
            exit_rows=exit_rows,
            time_rows=time_rows,
            risk_rejections=rejects_by_config.get("risk_controlled", ()),
        ),
        encoding="utf-8",
    )
    manifest = {
        "data_window": [start_date.isoformat(), end_date.isoformat()],
        "indicator_warmup_start": warmup_start.isoformat(),
        "session_count_loaded": len(data.sessions),
        "session_count_simulated": len(session_dates),
        "complete_loaded_sessions": sum(complete for _, _, complete in data.sessions),
        "incomplete_session_dates": [
            session_date.isoformat()
            for session_date, _, complete in data.sessions if not complete
        ],
        "configuration_count": len(configs),
        "trade_count_by_configuration": {
            config_id: len(rows) for config_id, rows in trades_by_config.items()
        },
        "signal_rejection_count_by_configuration": {
            config_id: len(rows) for config_id, rows in rejects_by_config.items()
        },
        "entry_window_ist": [ENTRY_START.isoformat(), ENTRY_END.isoformat()],
        "output_files": {name: path.name for name, path in paths.items()},
        "paper_only": True,
        "out_of_sample_validated": False,
    }
    paths["manifest"].write_text(
        json.dumps(manifest, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run isolated, paper-only NEWKING V3 historical research."
    )
    parser.add_argument("--candle-dir", type=Path, default=DEFAULT_CANDLE_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--instrument-master", type=Path, default=DEFAULT_INSTRUMENT_MASTER)
    parser.add_argument("--start-date", type=date.fromisoformat, default=DEFAULT_START_DATE)
    parser.add_argument("--end-date", type=date.fromisoformat, default=DEFAULT_END_DATE)
    args = parser.parse_args()
    outputs = run_research(
        candle_dir=args.candle_dir,
        output_dir=args.output_dir,
        instrument_master=args.instrument_master,
        start_date=args.start_date,
        end_date=args.end_date,
    )
    for name, path in outputs.items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
