"""Isolated research replay for NEWKING V2; never submits broker orders."""

import argparse
import csv
import json
import math
import statistics
from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Mapping, Sequence

import kingmaker_momentum_scalper as phase1
import kingmaker_momentum_scalper_phase2 as phase2
import kingmaker_strategy as kingmaker
import newtrial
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
DEFAULT_CONFIG = Path(__file__).resolve().with_name("newking_v2_config.json")
DEFAULT_OUTPUT_DIR = WORKSPACE / "data" / "newking_v2"
ENTRY_START = time(10, 30)
ENTRY_END = time(14, 30)
SQUARE_OFF = time(15, 20)
SETUPS = (
    "breakout_continuation",
    "breakout_retest",
    "ema_pullback_continuation",
    "choch_reversal",
)
BASELINE_V1 = WORKSPACE / "data" / "newking"
INDICATOR_FIELDS = (
    "close", "fast_ema", "slow_ema", "mean_line", "mean_line_source",
    "rsi", "macd_histogram", "adx", "plus_di", "minus_di", "atr",
    "atr_baseline", "atr_expansion", "bb_width", "bb_width_baseline",
    "relative_volume", "roc_3", "body_ratio", "close_position",
    "ema_separation_atr", "compression", "range_bound",
    "directional_regime", "structure_direction", "last_major_high",
    "last_major_low", "last_major_high_index", "last_major_low_index",
    "last_internal_high", "last_internal_low", "last_internal_high_index",
    "last_internal_low_index",
    "kingmaker_supertrend_direction", "kingmaker_rsi",
    "kingmaker_bollinger_upper", "kingmaker_bollinger_lower",
)


@dataclass(frozen=True)
class Scenario:
    scenario_id: str
    model: str
    setup: str = "combined"
    exit_variant: str = "A"
    hold_minutes: int = 10
    lots: int = 2
    strike_selection: str = "ATM"
    slippage_rate: float = 0.0025
    allow_pullback_reentry: bool = False
    risk_controlled: bool = False
    parameter_overrides: Mapping[str, object] = field(default_factory=dict)


@dataclass
class V2Store:
    data: ReplayData
    features: dict[tuple[str, date], list[dict[str, object]]]
    sessions: dict[date, tuple[str, bool]]
    option_series: dict[tuple[str, date, str], list[dict[str, str]]]


def _read_config(path: Path) -> dict[str, object]:
    with path.open(encoding="utf-8") as file:
        config = json.load(file)
    if config.get("strategy_name") != "NEWKING V2":
        raise ValueError(f"Unexpected strategy_name in {path}")
    return config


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


def _latest_completed_indicator(
    indicators: Sequence[kingmaker.IndicatorBar],
    timestamps: Sequence[datetime],
    available_at: datetime,
) -> kingmaker.IndicatorBar | None:
    position = bisect_right(timestamps, available_at) - 1
    return indicators[position] if position >= 0 else None


def _price_exit_reason(
    side: str,
    high: float,
    low: float,
    stop: float,
    target: float | None,
) -> str | None:
    stop_hit = low <= stop if side == "CE" else high >= stop
    if stop_hit:
        return "STOP_LOSS"
    if target is None:
        return None
    target_hit = high >= target if side == "CE" else low <= target
    return "TARGET" if target_hit else None


def _confirmed_structure(
    features: Sequence[dict[str, object]],
    *,
    swing_length: int,
    buffer_atr: float,
) -> None:
    last_high: float | None = None
    last_low: float | None = None
    last_high_index: int | None = None
    last_low_index: int | None = None
    high_broken = False
    low_broken = False
    direction = 0
    for i, feature in enumerate(features):
        if i >= swing_length * 2:
            center = i - swing_length
            before = features[center - swing_length:center]
            after = features[center + 1:i + 1]
            high = float(features[center]["high"])
            low = float(features[center]["low"])
            if high > max(float(row["high"]) for row in before) and high >= max(
                float(row["high"]) for row in after
            ):
                last_high = high
                last_high_index = center
                high_broken = False
                feature["major_swing_high_confirmed"] = True
            else:
                feature["major_swing_high_confirmed"] = False
            if low < min(float(row["low"]) for row in before) and low <= min(
                float(row["low"]) for row in after
            ):
                last_low = low
                last_low_index = center
                low_broken = False
                feature["major_swing_low_confirmed"] = True
            else:
                feature["major_swing_low_confirmed"] = False
        else:
            feature["major_swing_high_confirmed"] = False
            feature["major_swing_low_confirmed"] = False

        atr = feature["atr"]
        close = float(feature["close"])
        previous_close = (
            float(features[i - 1]["close"]) if i else close
        )
        up_break = False
        down_break = False
        if atr is not None and float(atr) > 0:
            if last_high is not None and not high_broken:
                level = last_high + float(atr) * buffer_atr
                up_break = previous_close <= level < close
                if close > level:
                    high_broken = True
            if last_low is not None and not low_broken:
                level = last_low - float(atr) * buffer_atr
                down_break = previous_close >= level > close
                if close < level:
                    low_broken = True
        previous_direction = direction
        if up_break:
            direction = 1
        elif down_break:
            direction = -1
        feature["last_major_high"] = last_high
        feature["last_major_low"] = last_low
        feature["last_major_high_index"] = last_high_index
        feature["last_major_low_index"] = last_low_index
        feature["structure_bull_break"] = up_break
        feature["structure_bear_break"] = down_break
        feature["choch_bull"] = up_break and previous_direction == -1
        feature["choch_bear"] = down_break and previous_direction == 1
        feature["structure_direction"] = direction

    internal_high: float | None = None
    internal_low: float | None = None
    internal_high_index: int | None = None
    internal_low_index: int | None = None
    length = 3
    for i, feature in enumerate(features):
        if i >= length * 2:
            center = i - length
            before = features[center - length:center]
            after = features[center + 1:i + 1]
            high = float(features[center]["high"])
            low = float(features[center]["low"])
            if high > max(float(row["high"]) for row in before) and high >= max(
                float(row["high"]) for row in after
            ):
                internal_high = high
                internal_high_index = center
            if low < min(float(row["low"]) for row in before) and low <= min(
                float(row["low"]) for row in after
            ):
                internal_low = low
                internal_low_index = center
        feature["last_internal_high"] = internal_high
        feature["last_internal_low"] = internal_low
        feature["last_internal_high_index"] = internal_high_index
        feature["last_internal_low_index"] = internal_low_index
        feature["external_structure"] = feature["structure_direction"]


def _build_store(
    data: ReplayData,
    config: Mapping[str, object],
    *,
    ema_pair: tuple[int, int] = (21, 50),
    major_swing_length: int = 8,
    adx_threshold: float = 22.0,
) -> V2Store:
    indicator_config = config["indicators"]
    assert isinstance(indicator_config, dict)
    feature_config = newtrial.Config(
        config_id="newking_v2",
        fast_ema=ema_pair[0],
        slow_ema=ema_pair[1],
        mean_ema=int(indicator_config["ema_fallback"]),
        require_htf=False,
        require_volume=False,
        require_structure=False,
        require_adx=False,
        trend_adx_threshold=adx_threshold,
        range_adx_threshold=float(indicator_config["range_adx_threshold"]),
        compression_multiplier=float(indicator_config["compression_multiplier"]),
        expansion_multiplier=float(indicator_config["atr_expansion_multiplier"]),
        min_ema_separation_atr=float(indicator_config["range_ema_separation_atr"]),
        structure_separation_atr=float(indicator_config["directional_ema_separation_atr"]),
        structure_pivot=major_swing_length,
        structure_break_buffer_atr=float(indicator_config["structure_break_buffer_atr"]),
        atr_baseline=int(indicator_config["atr_baseline"]),
        bb_baseline=int(indicator_config["bollinger_width_baseline"]),
        volume_length=int(indicator_config["relative_volume_length"]),
    )
    base = newtrial._build_features(data, feature_config)
    all_features: dict[tuple[str, date], list[dict[str, object]]] = {}
    for key, source_features in base.features.items():
        features = [dict(row) for row in source_features]
        bars = data.index_bars.get(key, [])
        by_timestamp = {row["timestamp"]: row for row in bars}
        volumes = [float(row.get("volume") or 0) for row in features]
        for i, feature in enumerate(features):
            raw_bar = by_timestamp.get(
                feature["timestamp"].strftime("%Y-%m-%d %H:%M:%S")
            )
            if raw_bar is None:
                raw_bar = by_timestamp.get(feature["timestamp"].isoformat(sep=" "))
            if raw_bar is None:
                raise ValueError(
                    f"Missing source index candle for {key} at {feature['timestamp']}"
                )
            high = float(raw_bar["high"])
            low = float(raw_bar["low"])
            open_price = float(raw_bar["open"])
            close = float(raw_bar["close"])
            candle_range = high - low
            feature["open"] = open_price
            feature["high"] = high
            feature["low"] = low
            feature["body_ratio"] = (
                abs(close - open_price) / candle_range if candle_range > 0 else 0.0
            )
            feature["close_position"] = (
                (close - low) / candle_range if candle_range > 0 else 0.5
            )
            previous_volumes = [
                value for value in volumes[max(0, i - 20):i]
            ]
            volume = float(raw_bar.get("volume") or 0)
            volume_available = (
                len(previous_volumes) == 20
                and all(value > 0 for value in previous_volumes)
                and volume > 0
            )
            feature["relative_volume"] = (
                volume / statistics.mean(previous_volumes)
                if volume_available else None
            )
            feature["volume_available"] = volume_available
            feature["mean_line_source"] = (
                "VWAP"
                if any(value > 0 for value in volumes[:i + 1])
                else "EMA20_FALLBACK"
            )
            closes = [
                float(row["close"])
                for row in features[max(0, i - 3):i]
            ]
            feature["roc_3"] = (
                close / closes[0] - 1
                if len(closes) == 3 and closes[0] else None
            )
            atr = feature["atr"]
            baseline = feature["atr_baseline"]
            feature["atr_expansion"] = (
                float(atr) > float(baseline) * float(indicator_config["atr_expansion_multiplier"])
                if atr is not None and baseline is not None else None
            )
            fast = feature["fast_ema"]
            slow = feature["slow_ema"]
            feature["ema_separation_atr"] = (
                abs(float(fast) - float(slow)) / float(atr)
                if fast is not None and slow is not None and atr is not None and float(atr) > 0
                else None
            )
        _confirmed_structure(
            features,
            swing_length=major_swing_length,
            buffer_atr=float(indicator_config["structure_break_buffer_atr"]),
        )

        five_minute = kingmaker.aggregate_bars(
            sorted(bars, key=lambda row: row["timestamp"]), 5
        )
        king_indicators = kingmaker.calculate_indicators(five_minute)
        king_times = [item.timestamp for item in king_indicators]
        for feature in features:
            completed_at = feature["timestamp"] + timedelta(minutes=1)
            indicator = _latest_completed_indicator(
                king_indicators, king_times, completed_at
            )
            feature["kingmaker_supertrend_direction"] = (
                indicator.supertrend_direction if indicator else None
            )
            feature["kingmaker_supertrend"] = (
                indicator.supertrend if indicator else None
            )
            feature["kingmaker_rsi"] = indicator.rsi if indicator else None
            feature["kingmaker_bollinger_upper"] = (
                indicator.bollinger_upper if indicator else None
            )
            feature["kingmaker_bollinger_lower"] = (
                indicator.bollinger_lower if indicator else None
            )
            feature["kingmaker_close"] = indicator.close if indicator else None
        all_features[key] = features

    sessions = {
        session_date: (path.name, complete)
        for session_date, path, complete in data.sessions
    }
    option_series: dict[tuple[str, date, str], list[dict[str, str]]] = defaultdict(list)
    for (index, symbol), rows in data.rows_by_symbol.items():
        if index not in ("NIFTY", "SENSEX"):
            continue
        for row in rows:
            option_series[
                (index, datetime.fromisoformat(row["timestamp"]).date(), symbol)
            ].append(row)
    for rows in option_series.values():
        rows.sort(key=lambda row: row["timestamp"])
    return V2Store(
        data=data,
        features=all_features,
        sessions=sessions,
        option_series=dict(option_series),
    )


def _ema(values: Sequence[float], length: int) -> list[float | None]:
    return newtrial._ema(values, length)


def _variant_features(
    source: Sequence[Mapping[str, object]],
    *,
    ema_pair: tuple[int, int],
    major_swing_length: int,
    config: Mapping[str, object],
) -> list[dict[str, object]]:
    features = [dict(row) for row in source]
    closes = [float(row["close"]) for row in features]
    fast = _ema(closes, ema_pair[0])
    slow = _ema(closes, ema_pair[1])
    indicators = config["indicators"]
    assert isinstance(indicators, dict)
    if ema_pair != (21, 50):
        for i, feature in enumerate(features):
            feature["fast_ema"] = fast[i]
            feature["slow_ema"] = slow[i]
            atr = feature["atr"]
            feature["ema_separation_atr"] = (
                abs(float(fast[i]) - float(slow[i])) / float(atr)
                if fast[i] is not None and slow[i] is not None
                and atr is not None and float(atr) > 0 else None
            )
            separation = feature["ema_separation_atr"]
            adx = feature["adx"]
            compression = bool(feature["compression"])
            feature["range_bound"] = compression or (
                adx is not None and separation is not None
                and float(adx) < float(indicators["range_adx_threshold"])
                and float(separation) < float(indicators["range_ema_separation_atr"])
            )
            feature["directional_regime"] = (
                not bool(feature["range_bound"])
                and (
                    (adx is not None and float(adx) >= float(indicators["trend_adx_threshold"]))
                    or (
                        separation is not None
                        and float(separation) >= float(indicators["directional_ema_separation_atr"])
                    )
                    or feature["atr_expansion"] is True
                )
            )
    if major_swing_length != 8:
        _confirmed_structure(
            features,
            swing_length=major_swing_length,
            buffer_atr=float(indicators["structure_break_buffer_atr"]),
        )
    return features


def _filter_result(
    feature: Mapping[str, object],
    side: str,
    *,
    adx_threshold: float,
    confirmations_required: int,
    dropped_filters: frozenset[str] = frozenset(),
) -> dict[str, object]:
    bullish = side == "CE"
    close = float(feature["close"])
    fast = feature["fast_ema"]
    slow = feature["slow_ema"]
    direction = 1 if bullish else -1
    st_direction = feature["kingmaker_supertrend_direction"]
    st_line = feature["kingmaker_supertrend"]
    st_close = feature["kingmaker_close"]
    mean_line = feature["mean_line"]
    adx = feature["adx"]
    plus_di = feature["plus_di"]
    minus_di = feature["minus_di"]
    structure = feature["structure_direction"]
    bb_width = feature["bb_width"]
    bb_baseline = feature["bb_width_baseline"]
    mandatory: dict[str, bool] = {
        "ema_trend": (
            fast is not None and slow is not None
            and (close > float(fast) > float(slow) if bullish
                 else close < float(fast) < float(slow))
        ),
        "five_minute_supertrend": (
            st_direction == direction and st_line is not None
            and st_close is not None
            and (float(st_close) > float(st_line) if bullish
                 else float(st_close) < float(st_line))
        ),
        "vwap_or_ema20": (
            mean_line is not None
            and (close > float(mean_line) if bullish else close < float(mean_line))
        ),
        "adx": adx is not None and float(adx) >= adx_threshold,
        "di_direction": (
            plus_di is not None and minus_di is not None
            and (float(plus_di) > float(minus_di) if bullish
                 else float(minus_di) > float(plus_di))
        ),
        "market_structure": structure == direction,
        "not_bollinger_compression": (
            bb_width is not None and bb_baseline is not None
            and not bool(feature["compression"])
        ),
        "directional_market": (
            bool(feature["directional_regime"])
            and not bool(feature["range_bound"])
        ),
        "completed_signal_candle": True,
    }
    confirmations: dict[str, bool | None] = {
        "rsi": (
            float(feature["rsi"]) > 52 if bullish else float(feature["rsi"]) < 48
        ) if feature["rsi"] is not None else None,
        "macd_histogram": (
            float(feature["macd_histogram"]) > 0 if bullish
            else float(feature["macd_histogram"]) < 0
        ) if feature["macd_histogram"] is not None else None,
        "relative_volume": (
            float(feature["relative_volume"]) >= 1.20
            if feature["relative_volume"] is not None else None
        ),
        "atr_expansion": (
            bool(feature["atr_expansion"])
            if feature["atr_expansion"] is not None else None
        ),
        "roc_3": (
            float(feature["roc_3"]) > 0 if bullish
            else float(feature["roc_3"]) < 0
        ) if feature["roc_3"] is not None else None,
        "directional_body": (
            float(feature["body_ratio"]) >= 0.55
            and (
                float(feature["close"]) > float(feature["open"])
                if bullish else float(feature["close"]) < float(feature["open"])
            )
        ),
    }
    for key in dropped_filters:
        if key in mandatory:
            mandatory[key] = True
    available = [value for value in confirmations.values() if value is not None]
    successes = sum(value is True for value in available)
    enough_confirmations = (
        len(available) >= confirmations_required
        and successes >= confirmations_required
    )
    failed = [key for key, passed in mandatory.items() if not passed]
    if not enough_confirmations:
        failed.append("supporting_confirmations")
    return {
        "mandatory": mandatory,
        "confirmations": confirmations,
        "confirmation_successes": successes,
        "confirmation_available": len(available),
        "confirmation_required": confirmations_required,
        "mandatory_pass": not failed,
        "failed_conditions": failed,
        "confirmation_pass": enough_confirmations,
        "fully_confirmed": not failed,
    }


def _bullish_pullback_rejection(
    features: Sequence[Mapping[str, object]],
    rejection_i: int,
    side: str,
    *,
    ema_proximity_atr: float = 0.20,
) -> bool:
    rejection = features[rejection_i]
    ema21 = rejection["fast_ema"]
    ema50 = rejection["slow_ema"]
    atr = rejection["atr"]
    if ema21 is None or ema50 is None or atr is None or float(atr) <= 0:
        return False
    bullish = side == "CE"
    probe = float(rejection["low"]) if bullish else float(rejection["high"])
    if abs(probe - float(ema21)) > ema_proximity_atr * float(atr):
        return False
    if not (
        float(rejection["close"]) > float(ema21)
        if bullish else float(rejection["close"]) < float(ema21)
    ):
        return False
    if not (
        float(rejection["close"]) > float(rejection["open"])
        if bullish else float(rejection["close"]) < float(rejection["open"])
    ):
        return False
    impulse_start = None
    for j in range(rejection_i - 1, max(-1, rejection_i - 19), -1):
        ema = features[j]["fast_ema"]
        bar_atr = features[j]["atr"]
        if ema is None or bar_atr is None:
            continue
        separated = (
            float(features[j]["low"]) > float(ema) + 0.20 * float(bar_atr)
            if bullish else float(features[j]["high"]) < float(ema) - 0.20 * float(bar_atr)
        )
        if separated:
            impulse_start = j
            break
    if impulse_start is None:
        return False
    for bar in features[impulse_start + 1:rejection_i + 1]:
        slow = bar["slow_ema"]
        if slow is None:
            return False
        if (
            float(bar["close"]) < float(slow) if bullish
            else float(bar["close"]) > float(slow)
        ):
            return False
    return True


def _raw_setup_candidates(
    features: Sequence[Mapping[str, object]],
    *,
    config: Mapping[str, object],
) -> dict[int, dict[str, tuple[str, float | None]]]:
    indicators = config["indicators"]
    assert isinstance(indicators, dict)
    output: dict[int, dict[str, tuple[str, float | None]]] = defaultdict(dict)
    pending: dict[str, tuple[int, float]] = {}
    retest_window = int(indicators["retest_window"])
    tolerance = float(indicators["retest_tolerance_atr"])
    penetration = float(indicators["max_retest_penetration_atr"])
    buffer_atr = float(indicators["structure_break_buffer_atr"])
    for i, feature in enumerate(features):
        atr = feature["atr"]
        if atr is None or float(atr) <= 0:
            continue
        atr_value = float(atr)
        close = float(feature["close"])
        prior = features[max(0, i - 3):i]
        if len(prior) == 3:
            prior_high = max(float(row["high"]) for row in prior)
            prior_low = min(float(row["low"]) for row in prior)
            body = float(feature["body_ratio"])
            green = close > float(feature["open"])
            red = close < float(feature["open"])
            if close > prior_high + buffer_atr * atr_value and green and body >= 0.55:
                output[i]["breakout_continuation"] = ("CE", float(feature["low"]))
            if close < prior_low - buffer_atr * atr_value and red and body >= 0.55:
                output[i]["breakout_continuation"] = ("PE", float(feature["high"]))

        if feature["structure_bull_break"]:
            level = feature["last_major_high"]
            if level is not None:
                pending["CE"] = (i, float(level))
                pending.pop("PE", None)
        elif feature["structure_bear_break"]:
            level = feature["last_major_low"]
            if level is not None:
                pending["PE"] = (i, float(level))
                pending.pop("CE", None)
        for side, (break_i, level) in list(pending.items()):
            if i - break_i > retest_window:
                del pending[side]
                continue
            if i <= break_i:
                continue
            bullish = side == "CE"
            if bullish:
                retested = (
                    float(feature["low"]) <= level + tolerance * atr_value
                    and float(feature["low"]) >= level - penetration * atr_value
                    and close > level
                    and close > float(feature["open"])
                )
            else:
                retested = (
                    float(feature["high"]) >= level - tolerance * atr_value
                    and float(feature["high"]) <= level + penetration * atr_value
                    and close < level
                    and close < float(feature["open"])
                )
            if retested:
                output[i]["breakout_retest"] = (side, level)
                del pending[side]

        if i > 0:
            rejection_i = i - 1
            rejection = features[rejection_i]
            rejection_high = float(rejection["high"])
            rejection_low = float(rejection["low"])
            if (
                _bullish_pullback_rejection(features, rejection_i, "CE")
                and close > rejection_high
            ):
                output[i]["ema_pullback_continuation"] = (
                    "CE", rejection_low
                )
            elif (
                _bullish_pullback_rejection(features, rejection_i, "PE")
                and close < rejection_low
            ):
                output[i]["ema_pullback_continuation"] = (
                    "PE", rejection_high
                )
            if rejection["choch_bull"] and close > rejection_high:
                output[i]["choch_reversal"] = ("CE", float(rejection_low))
            elif rejection["choch_bear"] and close < rejection_low:
                output[i]["choch_reversal"] = ("PE", float(rejection_high))
    return dict(output)


def _confirmed_trend_states(
    features: Sequence[dict[str, object]],
    *,
    adx_threshold: float,
    confirmations_required: int,
    trend_reset_bars: int,
    dropped_filters: frozenset[str],
) -> None:
    direction = 0
    trend_id = 0
    unhealthy = 0
    for feature in features:
        ce = _filter_result(
            feature, "CE", adx_threshold=adx_threshold,
            confirmations_required=confirmations_required,
            dropped_filters=dropped_filters,
        )
        pe = _filter_result(
            feature, "PE", adx_threshold=adx_threshold,
            confirmations_required=confirmations_required,
            dropped_filters=dropped_filters,
        )
        confirmed_side = (
            1 if ce["fully_confirmed"]
            else -1 if pe["fully_confirmed"]
            else 0
        )
        if confirmed_side:
            if confirmed_side != direction:
                direction = confirmed_side
                trend_id += 1
            unhealthy = 0
        elif direction:
            unhealthy += 1
            if unhealthy >= trend_reset_bars:
                direction = 0
                unhealthy = 0
        feature["confirmed_trend_direction"] = direction
        feature["confirmed_trend_id"] = trend_id if direction else 0
        feature["unhealthy_bar_count"] = unhealthy
        feature["ce_filter_snapshot"] = ce
        feature["pe_filter_snapshot"] = pe


def _generate_signals(
    store: V2Store,
    config: Mapping[str, object],
    *,
    setups: Sequence[str] = SETUPS,
    ema_pair: tuple[int, int] = (21, 50),
    major_swing_length: int = 8,
    adx_threshold: float = 22.0,
    confirmations_required: int = 3,
    trend_reset_bars: int = 6,
    dropped_filters: frozenset[str] = frozenset(),
    allow_pullback_reentry: bool = False,
) -> tuple[
    dict[str, list[dict[str, object]]],
    list[dict[str, object]],
    list[dict[str, object]],
]:
    by_setup: dict[str, list[dict[str, object]]] = {
        setup: [] for setup in setups
    }
    rejected: list[dict[str, object]] = []
    snapshots: list[dict[str, object]] = []
    for (index, session_date), source_features in sorted(store.features.items()):
        features = _variant_features(
            source_features,
            ema_pair=ema_pair,
            major_swing_length=major_swing_length,
            config=config,
        )
        _confirmed_trend_states(
            features,
            adx_threshold=adx_threshold,
            confirmations_required=confirmations_required,
            trend_reset_bars=trend_reset_bars,
            dropped_filters=dropped_filters,
        )
        candidates = _raw_setup_candidates(features, config=config)
        used_entries: dict[tuple[str, int], int] = defaultdict(int)
        for i, feature in enumerate(features):
            for side in ("CE", "PE"):
                result = _filter_result(
                    feature,
                    side,
                    adx_threshold=adx_threshold,
                    confirmations_required=confirmations_required,
                    dropped_filters=dropped_filters,
                )
                snapshots.append({
                    "index": index,
                    "session_date": session_date.isoformat(),
                    "timestamp": feature["timestamp"].isoformat(sep=" "),
                    "side": side,
                    **{field: feature.get(field) for field in INDICATOR_FIELDS},
                    "volume_available": feature["volume_available"],
                    "mean_line_source": feature["mean_line_source"],
                    "mandatory_pass": result["mandatory_pass"],
                    "failed_conditions": "|".join(result["failed_conditions"]),
                    "confirmation_successes": result["confirmation_successes"],
                    "confirmation_available": result["confirmation_available"],
                    "confirmation_required": confirmations_required,
                    "confirmations": json.dumps(result["confirmations"], sort_keys=True),
                    "confirmed_trend_direction": feature["confirmed_trend_direction"],
                    "confirmed_trend_id": feature["confirmed_trend_id"],
                    "unhealthy_bar_count": feature["unhealthy_bar_count"],
                })
            for setup, (side, invalidation) in candidates.get(i, {}).items():
                if setup not in by_setup:
                    continue
                result = _filter_result(
                    feature,
                    side,
                    adx_threshold=adx_threshold,
                    confirmations_required=confirmations_required,
                    dropped_filters=dropped_filters,
                )
                trend_direction = int(feature["confirmed_trend_direction"])
                trend_id = int(feature["confirmed_trend_id"])
                reason = ""
                if not result["fully_confirmed"]:
                    reason = "failed_filters"
                elif trend_direction != (1 if side == "CE" else -1):
                    reason = "outside_confirmed_trend"
                key = (setup, trend_id)
                entry_type = "initial"
                if not reason and used_entries[key] > 0:
                    if (
                        setup == "ema_pullback_continuation"
                        and allow_pullback_reentry
                        and used_entries[key] == 1
                    ):
                        entry_type = "pullback_reentry"
                    else:
                        reason = "one_entry_per_confirmed_trend"
                row = {
                    "strategy": "newking_v2",
                    "setup": setup,
                    "index": index,
                    "session_date": session_date.isoformat(),
                    "timestamp": feature["timestamp"].isoformat(sep=" "),
                    "side": side,
                    "entry_type": entry_type,
                    "trend_id": trend_id,
                    "spot_close": feature["close"],
                    "invalidation_level": invalidation,
                    "confluence_successes": result["confirmation_successes"],
                    "confluence_available": result["confirmation_available"],
                    "confirmation_required": confirmations_required,
                    "failed_conditions": "|".join(result["failed_conditions"]),
                    "acceleration_trigger": (
                        "breakout" if setup == "breakout_continuation"
                        else "structure_retest" if setup == "breakout_retest"
                        else "ema_rejection_confirmation" if setup == "ema_pullback_continuation"
                        else "choch_confirmation"
                    ),
                    **{field: feature.get(field) for field in INDICATOR_FIELDS},
                }
                if reason:
                    rejected.append({
                        **row,
                        "reject_reason": reason,
                    })
                    continue
                used_entries[key] += 1
                by_setup[setup].append(row)
    return by_setup, rejected, snapshots


def _combine_signals(
    by_setup: Mapping[str, Sequence[Mapping[str, object]]],
    *,
    allow_pullback_reentry: bool = False,
) -> list[dict[str, object]]:
    grouped: dict[tuple[str, str, int], list[dict[str, object]]] = defaultdict(list)
    for setup_rows in by_setup.values():
        for source in setup_rows:
            grouped[(
                str(source["index"]),
                str(source["session_date"]),
                int(source["trend_id"]),
            )].append(dict(source))
    combined: list[dict[str, object]] = []
    for rows in grouped.values():
        rows.sort(key=lambda row: (
            str(row["timestamp"]),
            SETUPS.index(str(row["setup"])),
        ))
        if not rows:
            continue
        initial = rows[0]
        initial["portfolio_entry_type"] = "initial"
        combined.append(initial)
        if allow_pullback_reentry:
            pullbacks = [
                row for row in rows
                if row["setup"] == "ema_pullback_continuation"
                and row["timestamp"] > initial["timestamp"]
            ]
            if pullbacks:
                extra = pullbacks[0]
                extra["portfolio_entry_type"] = "pullback_reentry"
                combined.append(extra)
    return sorted(
        combined,
        key=lambda row: (
            str(row["session_date"]),
            str(row["timestamp"]),
            str(row["index"]),
        ),
    )


def _valid_option(row: Mapping[str, str]) -> bool:
    try:
        opening, high, low, close = (
            float(row.get(key) or 0) for key in ("open", "high", "low", "close")
        )
        volume = float(row.get("volume") or 0)
    except (TypeError, ValueError):
        return False
    return (
        min(opening, high, low, close) > 0
        and high >= low
        and volume > 0
        and not int(row.get("partial") or 0)
    )


def _select_contract(
    store: V2Store,
    *,
    index: str,
    side: str,
    session_date: date,
    signal_time: datetime,
    spot_close: float,
    strike_selection: str,
    minimum_premium: float,
) -> tuple[dict[str, str], float] | None:
    quotes = store.data.options_by_time.get(
        (index, side, signal_time.strftime("%Y-%m-%d %H:%M:%S")),
        [],
    )
    eligible: list[tuple[date, float, dict[str, str]]] = []
    for row in quotes:
        if not _valid_option(row):
            continue
        try:
            expiry = date.fromisoformat(str(row.get("expiry", ""))[:10])
            strike = float(row.get("strike") or 0)
            premium = float(row.get("close") or 0)
        except (TypeError, ValueError):
            continue
        if expiry >= session_date and strike > 0 and premium >= minimum_premium:
            eligible.append((expiry, strike, row))
    if not eligible:
        return None
    nearest_expiry = min(item[0] for item in eligible)
    contracts = [item for item in eligible if item[0] == nearest_expiry]
    strikes = sorted({item[1] for item in contracts})
    atm = min(strikes, key=lambda value: abs(value - spot_close))
    if strike_selection == "ATM":
        chosen_strike = atm
    elif strike_selection == "one_step_ITM":
        atm_index = strikes.index(atm)
        itm_index = atm_index - 1 if side == "CE" else atm_index + 1
        if not 0 <= itm_index < len(strikes):
            return None
        chosen_strike = strikes[itm_index]
    else:
        raise ValueError(f"Unknown strike selection: {strike_selection}")
    selected = [
        row for _, strike, row in contracts if strike == chosen_strike
    ]
    if not selected:
        return None
    row = min(
        selected,
        key=lambda item: abs(float(item["close"]) - spot_close * 0.01),
    )
    return dict(row), chosen_strike


def _find_executable_option(
    rows: Sequence[Mapping[str, str]],
    timestamp: datetime,
    *,
    max_delay_minutes: int = 1,
) -> dict[str, str] | None:
    for row in rows:
        stamp = datetime.fromisoformat(str(row["timestamp"]))
        if stamp < timestamp:
            continue
        if stamp > timestamp + timedelta(minutes=max_delay_minutes):
            break
        if _valid_option(row):
            return dict(row)
    return None


def _entry_time_allowed(signal_time: datetime) -> bool:
    entry_time = (signal_time + timedelta(minutes=1)).time()
    return ENTRY_START <= entry_time <= ENTRY_END


def _make_trade(
    position: Mapping[str, object],
    exit_row: Mapping[str, str],
    reason: str,
    option_rows: Sequence[Mapping[str, str]],
    *,
    scenario: Scenario,
) -> dict[str, object]:
    selected = position["selected"]
    entry_row = position["entry_row"]
    raw_entry = float(entry_row["open"])
    raw_exit = float(exit_row["open"])
    slippage = scenario.slippage_rate
    entry_fill = raw_entry * (1 + slippage)
    exit_fill = raw_exit * (1 - slippage)
    lot_size = int(float(selected.get("lot_size") or 0))
    quantity = lot_size * scenario.lots
    raw_gross = (raw_exit - raw_entry) * quantity
    slippage_cost = (
        (entry_fill - raw_entry) + (raw_exit - exit_fill)
    ) * quantity
    entry_charges = option_order_charges(
        index=str(position["index"]),
        premium=entry_fill,
        quantity=quantity,
        is_buy=True,
    )
    exit_charges = option_order_charges(
        index=str(position["index"]),
        premium=exit_fill,
        quantity=quantity,
        is_buy=False,
    )
    fees = entry_charges["total_charges_inr"] + exit_charges["total_charges_inr"]
    fee_components = {
        key: entry_charges[key] + exit_charges[key]
        for key in entry_charges
        if key != "total_charges_inr"
    }
    gross_after_slippage = raw_gross - slippage_cost
    entry_time = datetime.fromisoformat(str(entry_row["timestamp"]))
    exit_time = datetime.fromisoformat(str(exit_row["timestamp"]))
    held = [
        row for row in option_rows
        if entry_time <= datetime.fromisoformat(str(row["timestamp"])) <= exit_time
        and _valid_option(row)
    ]
    if held:
        high_row = max(held, key=lambda row: float(row["high"]))
        low_row = min(held, key=lambda row: float(row["low"]))
        premium_mfe = float(high_row["high"]) / raw_entry - 1
        premium_mae = float(low_row["low"]) / raw_entry - 1
        mfe_time = datetime.fromisoformat(str(high_row["timestamp"]))
        mae_time = datetime.fromisoformat(str(low_row["timestamp"]))
    else:
        premium_mfe = premium_mae = 0.0
        mfe_time = mae_time = entry_time
    expiry = date.fromisoformat(str(selected.get("expiry") or "")[:10])
    session_date = position["session_date"]
    net = gross_after_slippage - fees
    return {
        "scenario": scenario.scenario_id,
        "model": scenario.model,
        "setup": position["setup"],
        "index": position["index"],
        "session_date": session_date.isoformat(),
        "period": (
            "november_development" if session_date.month == 11
            else "december_comparative" if session_date.month == 12
            else "other_archive"
        ),
        "signal_timestamp": position["signal_timestamp"],
        "entry_timestamp": entry_time.isoformat(sep=" "),
        "exit_timestamp": exit_time.isoformat(sep=" "),
        "side": position["side"],
        "entry_type": position["entry_type"],
        "trend_id": position["trend_id"],
        "option_symbol": selected["symbol"],
        "expiry": expiry.isoformat(),
        "expiry_day": expiry == session_date,
        "days_to_expiry": (expiry - session_date).days,
        "strike": position["strike"],
        "strike_selection": scenario.strike_selection,
        "premium_entry_raw": raw_entry,
        "premium_entry_fill": entry_fill,
        "premium_exit_raw": raw_exit,
        "premium_exit_fill": exit_fill,
        "lot_size": lot_size,
        "lots": scenario.lots,
        "quantity": quantity,
        "capital_deployed_inr": entry_fill * quantity,
        "underlying_entry": position["entry_spot"],
        "underlying_stop_initial": position["initial_stop"],
        "underlying_stop_final": position["stop"],
        "underlying_target": position["target"],
        "risk_points": position["risk"],
        "exit_reason": reason,
        "holding_minutes": (exit_time - entry_time).total_seconds() / 60,
        "gross_pnl_before_costs_inr": raw_gross,
        "slippage_cost_inr": slippage_cost,
        "brokerage_taxes_charges_inr": fees,
        **fee_components,
        "gross_pnl_after_slippage_inr": gross_after_slippage,
        "net_pnl_inr": net,
        "slippage_rate_per_side": slippage,
        "premium_mfe_pct": premium_mfe,
        "premium_mae_pct": premium_mae,
        "time_to_mfe_minutes": (mfe_time - entry_time).total_seconds() / 60,
        "time_to_mae_minutes": (mae_time - entry_time).total_seconds() / 60,
        "planned_risk_estimate_inr": position["planned_risk_estimate"],
        "risk_controlled": scenario.risk_controlled,
    }


def _exit_parameters(
    scenario: Scenario,
    signal: Mapping[str, object],
    entry_spot: float,
    entry_atr: float,
) -> tuple[float, float | None]:
    side = str(signal["side"])
    variant = scenario.exit_variant
    if variant == "A":
        distance = entry_atr
        target_r: float | None = 1.5
    elif variant == "B":
        distance = 1.5 * entry_atr
        target_r = 2.0
    elif variant == "C":
        buffer = 0.10 * entry_atr
        if side == "CE":
            invalidation = signal.get("invalidation_level")
            if invalidation is not None and float(invalidation) < entry_spot:
                level = float(invalidation)
            else:
                levels = [
                    (int(signal[index_key]), float(value))
                    for index_key, value in (
                        ("last_major_low_index", signal.get("last_major_low")),
                        ("last_internal_low_index", signal.get("last_internal_low")),
                    )
                    if value is not None
                    and signal.get(index_key) is not None
                    and float(value) < entry_spot
                ]
                level = max(levels)[1] if levels else entry_spot - entry_atr
            stop = level - buffer
            distance = entry_spot - stop
        else:
            invalidation = signal.get("invalidation_level")
            if invalidation is not None and float(invalidation) > entry_spot:
                level = float(invalidation)
            else:
                levels = [
                    (int(signal[index_key]), float(value))
                    for index_key, value in (
                        ("last_major_high_index", signal.get("last_major_high")),
                        ("last_internal_high_index", signal.get("last_internal_high")),
                    )
                    if value is not None
                    and signal.get(index_key) is not None
                    and float(value) > entry_spot
                ]
                level = max(levels)[1] if levels else entry_spot + entry_atr
            stop = level + buffer
            distance = stop - entry_spot
        target_r = 2.0
    elif variant == "D":
        distance = entry_atr
        target_r = None
    else:
        raise ValueError(f"Unknown exit variant: {variant}")
    return distance, target_r


def _run_scenario(
    store: V2Store,
    scenario: Scenario,
    signals: Sequence[Mapping[str, object]],
    config: Mapping[str, object],
    *,
    initial_capital: float = 40_000.0,
) -> tuple[list[dict[str, object]], list[dict[str, object]], list[dict[str, object]]]:
    signal_map: dict[tuple[str, date, datetime], list[Mapping[str, object]]] = defaultdict(list)
    for signal in signals:
        signal_map[(
            str(signal["index"]),
            date.fromisoformat(str(signal["session_date"])),
            datetime.fromisoformat(str(signal["timestamp"])),
        )].append(signal)
    option_by_symbol_date = store.option_series
    trades: list[dict[str, object]] = []
    rejects: list[dict[str, object]] = []
    marks: list[dict[str, object]] = []
    equity = initial_capital
    risk_config = config["risk_controls"]
    assert isinstance(risk_config, dict)

    for session_date in sorted(store.sessions):
        indices = ("NIFTY", "SENSEX")
        day_features = {
            index: store.features[(index, session_date)]
            for index in indices
            if (index, session_date) in store.features
        }
        by_time: dict[datetime, list[tuple[str, dict[str, object]]]] = defaultdict(list)
        feature_at: dict[str, dict[datetime, dict[str, object]]] = {}
        index_open: dict[str, dict[str, float]] = {}
        for index, features in day_features.items():
            feature_at[index] = {row["timestamp"]: row for row in features}
            index_open[index] = {
                row["timestamp"]: float(row["open"])
                for row in store.data.index_bars.get((index, session_date), [])
            }
            for feature in features:
                by_time[feature["timestamp"]].append((index, feature))
        position: dict[str, object] | None = None
        pending_exit: tuple[dict[str, str], str] | None = None
        skip_stamp: datetime | None = None
        daily_start = equity
        daily_pnl = 0.0
        daily_trades = 0
        consecutive_losses = 0
        for stamp in sorted(by_time):
            if position is not None and pending_exit is not None:
                exit_row, reason = pending_exit
                if datetime.fromisoformat(exit_row["timestamp"]) <= stamp:
                    option_rows = option_by_symbol_date.get((
                        str(position["index"]),
                        session_date,
                        str(position["selected"]["symbol"]),
                    ), [])
                    trade = _make_trade(
                        position, exit_row, reason, option_rows,
                        scenario=scenario,
                    )
                    trade["equity_at_entry_inr"] = equity
                    equity += float(trade["net_pnl_inr"])
                    trade["equity_after_exit_inr"] = equity
                    daily_pnl += float(trade["net_pnl_inr"])
                    daily_trades += 1
                    consecutive_losses = (
                        consecutive_losses + 1
                        if float(trade["net_pnl_inr"]) < 0 else 0
                    )
                    trades.append(trade)
                    position = None
                    pending_exit = None
                    skip_stamp = stamp

            if position is not None and pending_exit is None:
                index = str(position["index"])
                feature = feature_at[index].get(stamp)
                if feature is not None:
                    entry_time = datetime.fromisoformat(
                        str(position["entry_row"]["timestamp"])
                    )
                    if stamp > entry_time:
                        side = str(position["side"])
                        stop = float(position["stop"])
                        target = position["target"]
                        exit_reason = _price_exit_reason(
                            side,
                            float(feature["high"]),
                            float(feature["low"]),
                            stop,
                            float(target) if target is not None else None,
                        )
                        if exit_reason is None and scenario.exit_variant == "D":
                            favorable = (
                                float(feature["high"]) - float(position["entry_spot"])
                                if side == "CE"
                                else float(position["entry_spot"]) - float(feature["low"])
                            )
                            if favorable >= float(position["risk"]):
                                new_stops = [float(position["entry_spot"])]
                                trail = feature["fast_ema"]
                                if trail is not None:
                                    new_stops.append(float(trail))
                                swing = (
                                    feature["last_internal_low"] if side == "CE"
                                    else feature["last_internal_high"]
                                )
                                if swing is not None:
                                    new_stops.append(float(swing))
                                new_stop = (
                                    max(new_stops) if side == "CE"
                                    else min(new_stops)
                                )
                                if (
                                    new_stop < float(feature["close"])
                                    if side == "CE"
                                    else new_stop > float(feature["close"])
                                ):
                                    position["stop"] = (
                                        max(stop, new_stop) if side == "CE"
                                        else min(stop, new_stop)
                                    )
                        st_direction = feature["kingmaker_supertrend_direction"]
                        if exit_reason is None and st_direction == (
                            -1 if side == "CE" else 1
                        ):
                            exit_reason = "SUPERTREND_FLIP"
                        elapsed = stamp + timedelta(minutes=1) - entry_time
                        if exit_reason is None and elapsed >= timedelta(
                            minutes=scenario.hold_minutes
                        ):
                            exit_reason = "TIME_EXIT"
                        if exit_reason is None and (
                            stamp + timedelta(minutes=1)
                        ).time() >= SQUARE_OFF:
                            exit_reason = "SQUARE_OFF"
                        if exit_reason:
                            exit_row = _find_executable_option(
                                option_by_symbol_date.get((
                                    index, session_date,
                                    str(position["selected"]["symbol"]),
                                ), []),
                                stamp + timedelta(minutes=1),
                            )
                            if exit_row is None:
                                rejects.append({
                                    "scenario": scenario.scenario_id,
                                    "model": scenario.model,
                                    "index": index,
                                    "session_date": session_date.isoformat(),
                                    "signal_timestamp": position["signal_timestamp"],
                                    "reject_reason": "missing_exit_option_candle",
                                })
                                marks.append({
                                    "scenario": scenario.scenario_id,
                                    "index": index,
                                    "session_date": session_date.isoformat(),
                                    "signal_timestamp": position["signal_timestamp"],
                                    "mark_status": "missing_exit_price",
                                })
                                position = None
                            else:
                                pending_exit = (exit_row, exit_reason)

            if position is not None or skip_stamp == stamp:
                for index, feature in by_time[stamp]:
                    candidates_here = signal_map.get(
                        (index, session_date, stamp), []
                    )
                    for signal in candidates_here:
                        rejects.append({
                            "scenario": scenario.scenario_id,
                            "model": scenario.model,
                            "setup": signal["setup"],
                            "index": index,
                            "session_date": session_date.isoformat(),
                            "signal_timestamp": stamp.isoformat(sep=" "),
                            "reject_reason": (
                                "blocked_by_open_position" if position is not None
                                else "blocked_on_exit_timestamp"
                            ),
                        })
                continue

            reject_reason = ""
            if scenario.risk_controlled:
                if daily_pnl <= -daily_start * float(risk_config["daily_loss_fraction"]):
                    reject_reason = "daily_loss_limit"
                elif consecutive_losses >= int(risk_config["max_consecutive_losses"]):
                    reject_reason = "daily_consecutive_loss_limit"
                elif daily_trades >= int(risk_config["max_trades_per_day"]):
                    reject_reason = "daily_trade_limit"

            candidates = [
                signal
                for index, _ in by_time[stamp]
                for signal in signal_map.get((index, session_date, stamp), [])
                if _entry_time_allowed(stamp)
            ]
            for signal in candidates:
                index = str(signal["index"])
                side = str(signal["side"])
                if reject_reason:
                    rejects.append({
                        "scenario": scenario.scenario_id,
                        "model": scenario.model,
                        "setup": signal["setup"],
                        "index": index,
                        "session_date": session_date.isoformat(),
                        "signal_timestamp": stamp.isoformat(sep=" "),
                        "reject_reason": reject_reason,
                    })
                    continue
                selected_result = _select_contract(
                    store,
                    index=index,
                    side=side,
                    session_date=session_date,
                    signal_time=stamp,
                    spot_close=float(signal["spot_close"]),
                    strike_selection=scenario.strike_selection,
                    minimum_premium=float(config["minimum_option_premium_inr"]),
                )
                if selected_result is None:
                    rejects.append({
                        "scenario": scenario.scenario_id,
                        "model": scenario.model,
                        "setup": signal["setup"],
                        "index": index,
                        "session_date": session_date.isoformat(),
                        "signal_timestamp": stamp.isoformat(sep=" "),
                        "reject_reason": "missing_stale_illiquid_or_invalid_contract",
                    })
                    continue
                selected, strike = selected_result
                selected["strike"] = str(strike)
                option_rows = option_by_symbol_date.get(
                    (index, session_date, str(selected["symbol"])), []
                )
                entry_time = stamp + timedelta(minutes=1)
                entry_row = _find_executable_option(option_rows, entry_time)
                if entry_row is None:
                    rejects.append({
                        "scenario": scenario.scenario_id,
                        "model": scenario.model,
                        "setup": signal["setup"],
                        "index": index,
                        "session_date": session_date.isoformat(),
                        "signal_timestamp": stamp.isoformat(sep=" "),
                        "reject_reason": "missing_or_stale_entry_option_candle",
                    })
                    continue
                lot_size = int(float(selected.get("lot_size") or 0))
                if lot_size <= 0:
                    rejects.append({
                        "scenario": scenario.scenario_id,
                        "model": scenario.model,
                        "setup": signal["setup"],
                        "index": index,
                        "session_date": session_date.isoformat(),
                        "signal_timestamp": stamp.isoformat(sep=" "),
                        "reject_reason": "invalid_lot_size",
                    })
                    continue
                quantity = lot_size * scenario.lots
                entry_fill = float(entry_row["open"]) * (1 + scenario.slippage_rate)
                debit = entry_fill * quantity + option_order_charges(
                    index=index,
                    premium=entry_fill,
                    quantity=quantity,
                    is_buy=True,
                )["total_charges_inr"]
                if debit > equity:
                    rejects.append({
                        "scenario": scenario.scenario_id,
                        "model": scenario.model,
                        "setup": signal["setup"],
                        "index": index,
                        "session_date": session_date.isoformat(),
                        "signal_timestamp": stamp.isoformat(sep=" "),
                        "reject_reason": "insufficient_available_capital",
                    })
                    continue
                risk_estimate = entry_fill * quantity
                if (
                    scenario.risk_controlled
                    and risk_estimate > equity * float(risk_config["risk_per_trade_fraction"])
                ):
                    rejects.append({
                        "scenario": scenario.scenario_id,
                        "model": scenario.model,
                        "setup": signal["setup"],
                        "index": index,
                        "session_date": session_date.isoformat(),
                        "signal_timestamp": stamp.isoformat(sep=" "),
                        "reject_reason": "full_premium_risk_exceeds_1pct_equity_budget",
                        "risk_budget_inr": equity * float(risk_config["risk_per_trade_fraction"]),
                        "risk_estimate_inr": risk_estimate,
                    })
                    continue
                entry_spot = index_open.get(index, {}).get(
                    entry_row["timestamp"], float(signal["spot_close"])
                )
                atr = signal["atr"]
                if atr is None or float(atr) <= 0:
                    rejects.append({
                        "scenario": scenario.scenario_id,
                        "model": scenario.model,
                        "setup": signal["setup"],
                        "index": index,
                        "session_date": session_date.isoformat(),
                        "signal_timestamp": stamp.isoformat(sep=" "),
                        "reject_reason": "missing_entry_atr",
                    })
                    continue
                distance, target_r = _exit_parameters(
                    scenario, signal, entry_spot, float(atr)
                )
                stop = (
                    entry_spot - distance if side == "CE"
                    else entry_spot + distance
                )
                risk = abs(entry_spot - stop)
                if risk <= 0:
                    rejects.append({
                        "scenario": scenario.scenario_id,
                        "model": scenario.model,
                        "setup": signal["setup"],
                        "index": index,
                        "session_date": session_date.isoformat(),
                        "signal_timestamp": stamp.isoformat(sep=" "),
                        "reject_reason": "invalid_underlying_risk",
                    })
                    continue
                target = (
                    entry_spot + risk * target_r * (1 if side == "CE" else -1)
                    if target_r is not None else None
                )
                position = {
                    "index": index,
                    "session_date": session_date,
                    "side": side,
                    "setup": signal["setup"],
                    "entry_type": signal.get("portfolio_entry_type", signal["entry_type"]),
                    "trend_id": signal["trend_id"],
                    "signal_timestamp": stamp.isoformat(sep=" "),
                    "entry_row": entry_row,
                    "selected": selected,
                    "strike": strike,
                    "entry_spot": entry_spot,
                    "initial_stop": stop,
                    "stop": stop,
                    "risk": risk,
                    "target": target,
                    "planned_risk_estimate": risk_estimate,
                }
                break

        if position is not None:
            option_rows = option_by_symbol_date.get((
                str(position["index"]), session_date,
                str(position["selected"]["symbol"]),
            ), [])
            exit_row = _find_executable_option(
                option_rows,
                datetime.combine(session_date, SQUARE_OFF),
                max_delay_minutes=5,
            )
            if exit_row is None:
                rejects.append({
                    "scenario": scenario.scenario_id,
                    "index": position["index"],
                    "session_date": session_date.isoformat(),
                    "signal_timestamp": position["signal_timestamp"],
                    "reject_reason": "missing_squareoff_option_candle",
                })
                marks.append({
                    "scenario": scenario.scenario_id,
                    "index": position["index"],
                    "session_date": session_date.isoformat(),
                    "signal_timestamp": position["signal_timestamp"],
                    "mark_status": "missing_squareoff_price",
                })
            else:
                trade = _make_trade(
                    position,
                    exit_row,
                    "SQUARE_OFF",
                    option_rows,
                    scenario=scenario,
                )
                trade["equity_at_entry_inr"] = equity
                equity += float(trade["net_pnl_inr"])
                trade["equity_after_exit_inr"] = equity
                trades.append(trade)
    return trades, rejects, marks


def _metrics(
    trades: Sequence[Mapping[str, object]],
    starting_capital: float,
) -> dict[str, object]:
    pnl = [float(row["net_pnl_inr"]) for row in trades]
    winners = [value for value in pnl if value > 0]
    losers = [value for value in pnl if value < 0]
    gross = sum(float(row["gross_pnl_before_costs_inr"]) for row in trades)
    fees = sum(float(row["brokerage_taxes_charges_inr"]) for row in trades)
    slippage = sum(float(row["slippage_cost_inr"]) for row in trades)
    running = starting_capital
    peak = starting_capital
    max_drawdown = 0.0
    consecutive = 0
    max_consecutive = 0
    for value in pnl:
        running += value
        peak = max(peak, running)
        max_drawdown = max(max_drawdown, peak - running)
        consecutive = consecutive + 1 if value < 0 else 0
        max_consecutive = max(max_consecutive, consecutive)
    daily: dict[str, float] = defaultdict(float)
    for trade in trades:
        daily[str(trade["session_date"])] += float(trade["net_pnl_inr"])
    holds = [float(row["holding_minutes"]) for row in trades]
    mfe = [float(row["premium_mfe_pct"]) for row in trades]
    mae = [float(row["premium_mae_pct"]) for row in trades]
    net = sum(pnl)
    return {
        "trades": len(trades),
        "winning_trades": len(winners),
        "losing_trades": len(losers),
        "win_rate_pct": round(100 * len(winners) / len(trades), 2) if trades else 0.0,
        "gross_pnl_inr": round(gross, 2),
        "total_slippage_inr": round(slippage, 2),
        "total_charges_inr": round(fees, 2),
        "net_pnl_inr": round(net, 2),
        "profit_factor": (
            round(sum(winners) / abs(sum(losers)), 6)
            if losers else (math.inf if winners else 0.0)
        ),
        "max_drawdown_inr": round(max_drawdown, 2),
        "max_drawdown_pct": (
            round(100 * max_drawdown / peak, 2) if peak > 0 else 0.0
        ),
        "average_winner_inr": round(statistics.mean(winners), 2) if winners else 0.0,
        "average_loser_inr": round(statistics.mean(losers), 2) if losers else 0.0,
        "expectancy_inr": round(statistics.mean(pnl), 2) if pnl else 0.0,
        "average_holding_minutes": round(statistics.mean(holds), 2) if holds else 0.0,
        "max_consecutive_losses": max_consecutive,
        "profitable_days": sum(value > 0 for value in daily.values()),
        "losing_days": sum(value < 0 for value in daily.values()),
        "average_premium_mfe_pct": round(statistics.mean(mfe) * 100, 3) if mfe else 0.0,
        "average_premium_mae_pct": round(statistics.mean(mae) * 100, 3) if mae else 0.0,
        "return_on_starting_capital_pct": (
            round(100 * net / starting_capital, 2) if starting_capital else 0.0
        ),
    }


def _group_rows(
    trades: Sequence[Mapping[str, object]],
    *,
    scenario_id: str,
    starting_capital: float,
) -> list[dict[str, object]]:
    dimensions: dict[str, dict[str, object]] = defaultdict(dict)
    group_values: dict[str, list[str]] = defaultdict(list)

    def add(dimension: str, value: str, trade: Mapping[str, object]) -> None:
        key = f"{dimension}\x1f{value}"
        if key not in dimensions[dimension]:
            dimensions[dimension][key] = []
            group_values[dimension].append(key)
        dimensions[dimension][key].append(trade)

    for trade in trades:
        stamp = datetime.fromisoformat(str(trade["entry_timestamp"]))
        bucket_minute = (stamp.hour * 60 + stamp.minute) // 30 * 30
        time_label = f"{bucket_minute // 60:02d}:{bucket_minute % 60:02d}"
        add("index", str(trade["index"]), trade)
        add("side", str(trade["side"]), trade)
        add("month", str(trade["period"]), trade)
        add("expiry", "expiry" if trade["expiry_day"] else "non_expiry", trade)
        days = int(trade["days_to_expiry"])
        add(
            "days_to_expiry",
            "0-1" if days <= 1 else "2-7" if days <= 7 else "8+",
            trade,
        )
        add("time_30m", time_label, trade)
        add(
            "before_after_1030",
            "before_1030" if stamp.time() < time(10, 30) else "after_1030",
            trade,
        )
        add("setup", str(trade["setup"]), trade)
        add("exit_reason", str(trade["exit_reason"]), trade)
    rows = []
    for dimension, keys in dimensions.items():
        for key in group_values[dimension]:
            value = key.split("\x1f", 1)[1]
            subset = keys[key]
            rows.append({
                "scenario": scenario_id,
                "group_type": dimension,
                "group_value": value,
                **_metrics(subset, starting_capital),
            })
    return rows


def _baseline_diagnostics(
    data: ReplayData,
) -> tuple[
    list[dict[str, object]],
    list[dict[str, object]],
    list[dict[str, object]],
    list[dict[str, object]],
]:
    trade_path = BASELINE_V1 / "trade_log.csv"
    signal_path = BASELINE_V1 / "signal_log.csv"
    reject_path = BASELINE_V1 / "rejections.csv"
    for required in (trade_path, signal_path, reject_path):
        if not required.exists():
            raise FileNotFoundError(
                f"Required immutable NEWKING baseline output missing: {required}"
            )
    with trade_path.open(newline="", encoding="utf-8") as file:
        trades = [
            row for row in csv.DictReader(file)
            if row.get("configuration") == "hold_10m"
        ]
    with signal_path.open(newline="", encoding="utf-8") as file:
        signals = list(csv.DictReader(file))
    with reject_path.open(newline="", encoding="utf-8") as file:
        rejects = [
            row for row in csv.DictReader(file)
            if row.get("configuration") == "hold_10m"
        ]
    signal_lookup = {
        (
            row["index"],
            row["session_date"],
            row["timestamp"],
        ): row for row in signals
    }
    session_indices = {
        key: sorted(rows, key=lambda row: row["timestamp"])
        for key, rows in data.index_bars.items()
    }
    signal_occurrence: dict[tuple[str, str, int], int] = defaultdict(int)
    previous_signal_side: dict[tuple[str, str], str] = {}
    direction_segment: dict[tuple[str, str], int] = defaultdict(int)
    signal_rank: dict[tuple[str, str, str], int] = {}
    for candidate in sorted(
        signals,
        key=lambda row: (
            row["session_date"], row["timestamp"], row["index"]
        ),
    ):
        session_key = (candidate["index"], candidate["session_date"])
        side = candidate["side"]
        if previous_signal_side.get(session_key) != side:
            direction_segment[session_key] += 1
            previous_signal_side[session_key] = side
        segment_key = (
            candidate["index"],
            candidate["session_date"],
            direction_segment[session_key],
        )
        signal_occurrence[segment_key] += 1
        signal_rank[
            (candidate["index"], candidate["session_date"], candidate["timestamp"])
        ] = signal_occurrence[segment_key]
    enriched: list[dict[str, object]] = []
    target_follow: list[dict[str, object]] = []
    for source in sorted(
        trades,
        key=lambda row: (row["session_date"], row["entry_timestamp"], row["index"]),
    ):
        index = source["index"]
        session_date = source["session_date"]
        side = source["side"]
        signal_stamp = source["signal_timestamp"]
        signal = signal_lookup.get((index, session_date, signal_stamp), {})
        rank = signal_rank.get((index, session_date, signal_stamp), 1)
        raw_gross = (
            float(source["option_exit_raw"]) - float(source["option_entry_raw"])
        ) * int(source["lot_size"]) * int(source["lots"])
        adjusted_gross = float(source["gross_pnl_inr"])
        slippage_cost = raw_gross - adjusted_gross
        quantity = int(source["lot_size"]) * int(source["lots"])
        entry_charges = option_order_charges(
            index=index,
            premium=float(source["option_entry"]),
            quantity=quantity,
            is_buy=True,
        )
        exit_charges = option_order_charges(
            index=index,
            premium=float(source["option_exit"]),
            quantity=quantity,
            is_buy=False,
        )
        fee_components = {
            key: entry_charges[key] + exit_charges[key]
            for key in entry_charges if key != "total_charges_inr"
        }
        row: dict[str, object] = {
            **source,
            "baseline_model": "existing_newking_hold_10m",
            "gross_pnl_before_slippage_inr": round(raw_gross, 2),
            "slippage_cost_inr": round(slippage_cost, 2),
            "charges_inr": float(source["fees_inr"]),
            "entry_rank_in_direction_segment": rank,
            "first_or_repeated_entry": "first" if rank == 1 else "repeated",
            "confluence_score": signal.get("confluence_score", ""),
            "acceleration_trigger": signal.get("acceleration_trigger", ""),
            **fee_components,
        }
        for key, value in signal.items():
            if key.startswith(("amie_", "kingmaker_", "one_minute_", "roc_")):
                row[key] = value
        enriched.append(row)

        if source["exit_reason"] != "STOP_LOSS":
            continue
        entry_time = datetime.fromisoformat(source["entry_timestamp"])
        stop_exit = datetime.fromisoformat(source["exit_timestamp"])
        entry_spot = float(source["underlying_entry"])
        risk = float(source["initial_risk_points"])
        target_r = float(source["target_r"])
        target_price = entry_spot + (
            risk * target_r * (1 if side == "CE" else -1)
        )
        bars = session_indices.get((index, date.fromisoformat(session_date)), [])
        reach_row: dict[str, object] = {
            "index": index,
            "session_date": session_date,
            "signal_timestamp": signal_stamp,
            "side": side,
            "stop_exit_timestamp": source["exit_timestamp"],
            "original_target_underlying": target_price,
        }
        for horizon in (5, 10, 15):
            deadline = entry_time + timedelta(minutes=horizon)
            observed = [
                bar for bar in bars
                if stop_exit <= datetime.fromisoformat(bar["timestamp"]) <= deadline
            ]
            reached = any(
                float(bar["high"]) >= target_price if side == "CE"
                else float(bar["low"]) <= target_price
                for bar in observed
            )
            reach_row[f"target_reached_after_stop_within_{horizon}m"] = (
                reached if observed else None
            )
        reach_row["post_stop_data_available"] = any(
            reach_row[f"target_reached_after_stop_within_{horizon}m"] is not None
            for horizon in (5, 10, 15)
        )
        target_follow.append(reach_row)

    breakdowns: list[dict[str, object]] = []
    dimensions = (
        ("confluence_score", lambda row: str(row.get("confluence_score") or "unknown")),
        ("index", lambda row: str(row["index"])),
        ("side", lambda row: str(row["side"])),
        ("month", lambda row: str(row["period"])),
        ("expiry", lambda row: "expiry" if row["expiry_day"] == "True" else "non_expiry"),
        ("days_to_expiry", lambda row: (
            "0-1" if int(row["minutes_to_expiry"]) <= 1
            else "2-7" if int(row["minutes_to_expiry"]) <= 7 else "8+"
        )),
        ("time_30m", lambda row: (
            f"{datetime.fromisoformat(row['entry_timestamp']).hour:02d}:"
            f"{datetime.fromisoformat(row['entry_timestamp']).minute // 30 * 30:02d}"
        )),
        ("before_after_1030", lambda row: (
            "before_1030"
            if datetime.fromisoformat(row["entry_timestamp"]).time() < time(10, 30)
            else "after_1030"
        )),
        ("acceleration_trigger", lambda row: str(row.get("acceleration_trigger") or "unknown")),
        ("entry_repeat", lambda row: str(row["first_or_repeated_entry"])),
        ("exit_reason", lambda row: str(row["exit_reason"])),
    )
    for dimension, selector in dimensions:
        grouped: dict[str, list[Mapping[str, object]]] = defaultdict(list)
        for row in enriched:
            grouped[selector(row)].append(row)
        for value, group in grouped.items():
            breakdowns.append({
                "group_type": dimension,
                "group_value": value,
                "trades": len(group),
                "gross_before_slippage_inr": round(sum(float(row["gross_pnl_before_slippage_inr"]) for row in group), 2),
                "gross_after_slippage_inr": round(sum(float(row["gross_pnl_inr"]) for row in group), 2),
                "slippage_cost_inr": round(sum(float(row["slippage_cost_inr"]) for row in group), 2),
                "charges_inr": round(sum(float(row["charges_inr"]) for row in group), 2),
                **{
                    key: round(sum(float(row.get(key) or 0) for row in group), 2)
                    for key in (
                        "brokerage_inr", "stt_inr", "exchange_transaction_inr",
                        "sebi_inr", "ipft_inr", "gst_inr", "stamp_duty_inr",
                    )
                },
                "net_pnl_inr": round(sum(float(row["net_pnl_inr"]) for row in group), 2),
                "average_mfe_pct": round(statistics.mean(float(row["premium_mfe_pct"]) for row in group) * 100, 3),
                "average_mae_pct": round(statistics.mean(float(row["premium_mae_pct"]) for row in group) * 100, 3),
            })

    indicators = sorted({
        key for row in enriched for key in row
        if key.startswith(("amie_", "kingmaker_", "one_minute_", "roc_"))
    })
    for indicator in indicators:
        for value in ("True", "False", "unknown"):
            group = [
                row for row in enriched
                if str(row.get(indicator) or "unknown") == value
            ]
            if not group:
                continue
            breakdowns.append({
                "group_type": f"indicator:{indicator}",
                "group_value": value,
                "trades": len(group),
                "gross_before_slippage_inr": round(sum(float(row["gross_pnl_before_slippage_inr"]) for row in group), 2),
                "gross_after_slippage_inr": round(sum(float(row["gross_pnl_inr"]) for row in group), 2),
                "slippage_cost_inr": round(sum(float(row["slippage_cost_inr"]) for row in group), 2),
                "charges_inr": round(sum(float(row["charges_inr"]) for row in group), 2),
                **{
                    key: round(sum(float(row.get(key) or 0) for row in group), 2)
                    for key in (
                        "brokerage_inr", "stt_inr", "exchange_transaction_inr",
                        "sebi_inr", "ipft_inr", "gst_inr", "stamp_duty_inr",
                    )
                },
                "net_pnl_inr": round(sum(float(row["net_pnl_inr"]) for row in group), 2),
                "average_mfe_pct": round(statistics.mean(float(row["premium_mfe_pct"]) for row in group) * 100, 3),
                "average_mae_pct": round(statistics.mean(float(row["premium_mae_pct"]) for row in group) * 100, 3),
            })
    rejection_summary: list[dict[str, object]] = []
    rejected_groups: dict[str, list[Mapping[str, object]]] = defaultdict(list)
    for row in rejects:
        rejected_groups[str(row["reject_reason"])].append(row)
    for reason, group in rejected_groups.items():
        rejection_summary.append({
            "configuration": "hold_10m",
            "reject_reason": reason,
            "count": len(group),
        })
    return enriched, breakdowns, target_follow, rejection_summary


def _normalize_external_trade(
    source: Mapping[str, object],
    *,
    scenario: str,
    model: str,
    default_slippage: float = 0.0025,
) -> dict[str, object]:
    entry_raw = float(
        source.get("option_entry_raw", source.get("option_entry", 0)) or 0
    )
    exit_raw = float(
        source.get("option_exit_raw", source.get("option_exit", 0)) or 0
    )
    lots = int(float(source.get("lots", phase1.LOTS) or phase1.LOTS))
    lot_size = int(float(source.get("lot_size", 0) or 0))
    quantity = lots * lot_size
    raw_gross = (exit_raw - entry_raw) * quantity
    gross_after = float(source.get("gross_pnl_inr", raw_gross) or 0)
    fees = float(source.get("fees_inr", source.get("total_charges_inr", 0)) or 0)
    rate = float(source.get("slippage_rate_per_side", default_slippage) or 0)
    index = str(source.get("index", source.get("scope", "")))
    entry_fill = float(source.get("option_entry", entry_raw) or entry_raw)
    exit_fill = float(source.get("option_exit", exit_raw) or exit_raw)
    entry_charges = option_order_charges(
        index=index, premium=entry_fill, quantity=quantity, is_buy=True
    )
    exit_charges = option_order_charges(
        index=index, premium=exit_fill, quantity=quantity, is_buy=False
    )
    expiry_raw = source.get("option_expiry", source.get("expiry", ""))
    session_raw = str(source.get("session_date", ""))
    try:
        expiry = date.fromisoformat(str(expiry_raw)[:10])
        session_date = date.fromisoformat(session_raw)
        days_to_expiry = (expiry - session_date).days
        expiry_day = expiry == session_date
    except ValueError:
        expiry = session_date = None
        days_to_expiry = -1
        expiry_day = False
    return {
        "scenario": scenario,
        "model": model,
        "setup": source.get("setup", model),
        "index": source.get("index", source.get("scope", "")),
        "session_date": session_raw,
        "period": (
            "november_development" if session_date and session_date.month == 11
            else "december_comparative" if session_date and session_date.month == 12
            else "other_archive"
        ),
        "signal_timestamp": source.get("signal_timestamp", ""),
        "entry_timestamp": source.get("entry_timestamp", ""),
        "exit_timestamp": source.get("exit_timestamp", ""),
        "side": source.get("side", ""),
        "entry_type": "existing",
        "trend_id": "",
        "option_symbol": source.get("option_symbol", ""),
        "expiry": expiry.isoformat() if expiry else "",
        "expiry_day": expiry_day,
        "days_to_expiry": days_to_expiry,
        "strike": source.get("strike", ""),
        "strike_selection": source.get("moneyness", "ATM"),
        "premium_entry_raw": entry_raw,
        "premium_entry_fill": source.get("option_entry", entry_raw),
        "premium_exit_raw": exit_raw,
        "premium_exit_fill": source.get("option_exit", exit_raw),
        "lot_size": lot_size,
        "lots": lots,
        "quantity": quantity,
        "capital_deployed_inr": source.get("capital_deployed_inr", 0),
        "underlying_entry": source.get("underlying_entry", ""),
        "underlying_stop_initial": source.get("underlying_stop", ""),
        "underlying_stop_final": source.get("underlying_stop", ""),
        "underlying_target": "",
        "risk_points": source.get("initial_risk_points", ""),
        "exit_reason": source.get("exit_reason", ""),
        "holding_minutes": source.get("holding_minutes", 0),
        "gross_pnl_before_costs_inr": raw_gross,
        "slippage_cost_inr": raw_gross - gross_after,
        "brokerage_taxes_charges_inr": fees,
        **{
            key: entry_charges[key] + exit_charges[key]
            for key in entry_charges if key != "total_charges_inr"
        },
        "gross_pnl_after_slippage_inr": gross_after,
        "net_pnl_inr": source.get("net_pnl_inr", gross_after - fees),
        "slippage_rate_per_side": rate,
        "premium_mfe_pct": source.get(
            "premium_mfe_pct",
            source.get("premium_mfe_pct_10m", 0),
        ),
        "premium_mae_pct": source.get("premium_mae_pct", 0),
        "time_to_mfe_minutes": source.get("time_to_mfe_minutes", 0),
        "time_to_mae_minutes": source.get("time_to_mae_minutes", 0),
        "planned_risk_estimate_inr": "",
        "risk_controlled": False,
    }


def _run_comparison_models(
    data: ReplayData,
    *,
    capital_inr: float,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    normalized: list[dict[str, object]] = []
    summary: list[dict[str, object]] = []
    baseline_trades_path = BASELINE_V1 / "trade_log.csv"
    with baseline_trades_path.open(newline="", encoding="utf-8") as file:
        rows = [
            row for row in csv.DictReader(file)
            if row.get("configuration") == "hold_10m"
        ]
    for row in rows:
        normalized.append(_normalize_external_trade(
            row,
            scenario="existing_newking_hold_10m",
            model="existing_NEWKING_baseline",
        ))
    summary.append({
        "scenario": "existing_newking_hold_10m",
        "model": "existing_NEWKING_baseline",
        **_metrics(
            [row for row in normalized if row["scenario"] == "existing_newking_hold_10m"],
            capital_inr,
        ),
    })

    amie_config = newtrial.Config(
        config_id="original_amie_with_5m_htf_substitution",
        htf_minutes=5,
        require_htf=True,
        hold_minutes=10,
        target_r=1.5,
        stop_atr=1.0,
    )
    amie_store = newtrial._build_features(data, amie_config)
    amie_trades, _, amie_rejects = newtrial._run_backtest(
        amie_store,
        amie_config,
        initial_capital=capital_inr,
    )
    normalized_amie = [
        _normalize_external_trade(
            row,
            scenario="original_amie_5m_htf_substitution",
            model="original_AMIE_5m_HTF_substitution",
        )
        for row in amie_trades
    ]
    normalized.extend(normalized_amie)
    summary.append({
        "scenario": "original_amie_5m_htf_substitution",
        "model": "original_AMIE_5m_HTF_substitution",
        "candidate_rejections": len(amie_rejects),
        **_metrics(normalized_amie, capital_inr),
    })

    phase1_store = phase1._build_store(data)
    pullback_config = phase2.BASE_PULLBACK_CONFIG
    pullback_store = phase2._variant_store(
        phase1_store,
        pullback_config,
        legacy_baseline=True,
    )
    pullback_signals = {
        key: day.signals[pullback_config.setup]
        for key, day in pullback_store.days.items()
    }
    pullback_trades, _, _ = phase2._run_variant(
        pullback_store,
        pullback_config,
        pullback_signals,
        initial_capital=capital_inr,
    )
    normalized_pullback = [
        _normalize_external_trade(
            row,
            scenario="standalone_phase1_pullback_benchmark",
            model="standalone_pullback_continuation",
        )
        for row in pullback_trades
    ]
    normalized.extend(normalized_pullback)
    summary.append({
        "scenario": "standalone_phase1_pullback_benchmark",
        "model": "standalone_pullback_continuation",
        **_metrics(normalized_pullback, capital_inr),
    })
    return summary, normalized


def _daily_summary(
    trades: Sequence[Mapping[str, object]],
    starting_capital: float,
) -> list[dict[str, object]]:
    grouped: dict[tuple[str, str], list[Mapping[str, object]]] = defaultdict(list)
    for trade in trades:
        grouped[(str(trade["scenario"]), str(trade["session_date"]))].append(trade)
    rows = []
    for (scenario, session), group in sorted(grouped.items()):
        rows.append({
            "scenario": scenario,
            "session_date": session,
            "trades": len(group),
            "gross_pnl_inr": round(sum(float(row["gross_pnl_before_costs_inr"]) for row in group), 2),
            "slippage_inr": round(sum(float(row["slippage_cost_inr"]) for row in group), 2),
            "charges_inr": round(sum(float(row["brokerage_taxes_charges_inr"]) for row in group), 2),
            "net_pnl_inr": round(sum(float(row["net_pnl_inr"]) for row in group), 2),
            "profitable_day": sum(float(row["net_pnl_inr"]) for row in group) > 0,
            "starting_capital_inr": starting_capital,
        })
    return rows


def _monthly_summary(
    trades: Sequence[Mapping[str, object]],
    starting_capital: float,
) -> list[dict[str, object]]:
    grouped: dict[tuple[str, str], list[Mapping[str, object]]] = defaultdict(list)
    for trade in trades:
        grouped[(str(trade["scenario"]), str(trade["period"]))].append(trade)
    return [
        {
            "scenario": scenario,
            "period": period,
            **_metrics(group, starting_capital),
        }
        for (scenario, period), group in sorted(grouped.items())
    ]


def _equity_rows(
    trades: Sequence[Mapping[str, object]],
    scenario_id: str,
    starting_capital: float,
) -> list[dict[str, object]]:
    selected = sorted(
        (row for row in trades if row["scenario"] == scenario_id),
        key=lambda row: (str(row["exit_timestamp"]), str(row["index"])),
    )
    equity = starting_capital
    peak = starting_capital
    rows = [{
        "scenario": scenario_id,
        "timestamp": "",
        "net_pnl_inr": 0.0,
        "equity_inr": equity,
        "peak_equity_inr": peak,
        "drawdown_inr": 0.0,
    }]
    for trade in selected:
        equity += float(trade["net_pnl_inr"])
        peak = max(peak, equity)
        rows.append({
            "scenario": scenario_id,
            "timestamp": trade["exit_timestamp"],
            "net_pnl_inr": trade["net_pnl_inr"],
            "equity_inr": round(equity, 2),
            "peak_equity_inr": round(peak, 2),
            "drawdown_inr": round(peak - equity, 2),
        })
    return rows


def _drawdown_svg(rows: Sequence[Mapping[str, object]], path: Path) -> None:
    width, height, margin = 960, 320, 36
    values = [float(row["drawdown_inr"]) for row in rows]
    maximum = max(values, default=0.0)
    points = []
    for i, value in enumerate(values):
        x = margin + (width - 2 * margin) * i / max(1, len(values) - 1)
        y = height - margin - (
            (height - 2 * margin) * value / maximum if maximum else 0
        )
        points.append(f"{x:.1f},{y:.1f}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" width="960" height="320" viewBox="0 0 960 320">'
        '<rect width="100%" height="100%" fill="white"/>'
        '<text x="36" y="22" font-family="sans-serif" font-size="16">NEWKING V2 combined baseline drawdown (INR)</text>'
        f'<polyline fill="none" stroke="#b42318" stroke-width="2" points="{" ".join(points)}"/>'
        f'<text x="36" y="306" font-family="sans-serif" font-size="12">0</text>'
        f'<text x="860" y="306" font-family="sans-serif" font-size="12">max {maximum:,.0f}</text>'
        '</svg>',
        encoding="utf-8",
    )


def _scenario_set() -> list[Scenario]:
    scenarios = [
        Scenario(
            scenario_id=f"setup_{setup}_A_10m",
            model="v2_setup",
            setup=setup,
        )
        for setup in SETUPS
    ]
    for exit_variant in ("A", "B", "C", "D"):
        for hold in (5, 10, 15):
            scenarios.append(Scenario(
                scenario_id=f"combined_{exit_variant}_hold_{hold}m",
                model="v2_exit_comparison",
                exit_variant=exit_variant,
                hold_minutes=hold,
            ))
    scenarios.extend((
        Scenario(
            scenario_id="combined_A_10m_1lot",
            model="v2_position_size",
            lots=1,
        ),
        Scenario(
            scenario_id="combined_A_10m_one_step_ITM",
            model="v2_strike_selection",
            strike_selection="one_step_ITM",
        ),
        Scenario(
            scenario_id="combined_A_10m_pullback_reentry",
            model="v2_overtrading_control",
            allow_pullback_reentry=True,
        ),
        Scenario(
            scenario_id="combined_A_10m_risk_controlled_1lot",
            model="v2_risk_controlled",
            lots=1,
            risk_controlled=True,
        ),
        Scenario(
            scenario_id="combined_A_10m_slippage_0_50pct",
            model="v2_slippage_sensitivity",
            slippage_rate=0.005,
        ),
        Scenario(
            scenario_id="combined_A_10m_slippage_1pct",
            model="v2_slippage_sensitivity",
            slippage_rate=0.01,
        ),
    ))
    for dropped in (
        "ema_trend",
        "five_minute_supertrend",
        "vwap_or_ema20",
        "adx",
        "di_direction",
        "market_structure",
        "not_bollinger_compression",
        "directional_market",
    ):
        scenarios.append(Scenario(
            scenario_id=f"ablation_drop_{dropped}",
            model="v2_filter_ablation",
            parameter_overrides={"dropped_filter": dropped},
        ))
    scenarios.extend((
        Scenario(
            scenario_id="ablation_adx20",
            model="v2_parameter_ablation",
            parameter_overrides={"adx_threshold": 20.0},
        ),
        Scenario(
            scenario_id="ablation_ema9_21",
            model="v2_parameter_ablation",
            parameter_overrides={"ema_pair": (9, 21)},
        ),
        Scenario(
            scenario_id="ablation_major_swing3",
            model="v2_parameter_ablation",
            parameter_overrides={"major_swing_length": 3},
        ),
        Scenario(
            scenario_id="ablation_major_swing5",
            model="v2_parameter_ablation",
            parameter_overrides={"major_swing_length": 5},
        ),
        Scenario(
            scenario_id="ablation_confirmations4",
            model="v2_parameter_ablation",
            parameter_overrides={"confirmations_required": 4},
        ),
        Scenario(
            scenario_id="ablation_trend_reset3",
            model="v2_parameter_ablation",
            parameter_overrides={"trend_reset_bars": 3},
        ),
    ))
    return scenarios


def _scenario_signals(
    store: V2Store,
    config: Mapping[str, object],
    scenario: Scenario,
    base_signals: Mapping[str, Sequence[Mapping[str, object]]],
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    overrides = scenario.parameter_overrides
    if not overrides:
        selected = (
            list(base_signals.get(scenario.setup, ()))
            if scenario.setup != "combined"
            else _combine_signals(
                base_signals,
                allow_pullback_reentry=scenario.allow_pullback_reentry,
            )
        )
        return selected, []
    dropped = frozenset(
        (str(overrides["dropped_filter"]),)
        if "dropped_filter" in overrides else ()
    )
    ema_pair = overrides.get("ema_pair", (21, 50))
    if not isinstance(ema_pair, tuple):
        ema_pair = tuple(ema_pair)
    major_swing = int(overrides.get("major_swing_length", 8))
    adx_threshold = float(overrides.get("adx_threshold", 22.0))
    confirmations = int(overrides.get("confirmations_required", 3))
    reset = int(overrides.get("trend_reset_bars", 6))
    by_setup, rejected, _ = _generate_signals(
        store,
        config,
        setups=SETUPS,
        ema_pair=(int(ema_pair[0]), int(ema_pair[1])),
        major_swing_length=major_swing,
        adx_threshold=adx_threshold,
        confirmations_required=confirmations,
        trend_reset_bars=reset,
        dropped_filters=dropped,
        allow_pullback_reentry=scenario.allow_pullback_reentry,
    )
    selected = (
        list(by_setup.get(scenario.setup, ()))
        if scenario.setup != "combined"
        else _combine_signals(
            by_setup,
            allow_pullback_reentry=scenario.allow_pullback_reentry,
        )
    )
    return selected, rejected


def _comparison_scenarios(
    by_setup: Mapping[str, Sequence[Mapping[str, object]]],
    *,
    reentry_by_setup: Mapping[str, Sequence[Mapping[str, object]]],
    data: ReplayData,
    store: V2Store,
    config: Mapping[str, object],
    capital_inr: float,
) -> tuple[
    list[dict[str, object]],
    list[dict[str, object]],
    list[dict[str, object]],
    list[dict[str, object]],
]:
    scenarios = _scenario_set()
    all_trades: list[dict[str, object]] = []
    all_rejects: list[dict[str, object]] = []
    all_marks: list[dict[str, object]] = []
    summaries: list[dict[str, object]] = []
    baseline_summary, baseline_trades = _run_comparison_models(
        data, capital_inr=capital_inr
    )
    all_trades.extend(baseline_trades)
    summaries.extend(baseline_summary)

    for scenario in scenarios:
        if scenario.allow_pullback_reentry:
            candidate_signals = _combine_signals(
                reentry_by_setup,
                allow_pullback_reentry=True,
            )
            signal_rejections: list[dict[str, object]] = []
        else:
            candidate_signals, signal_rejections = _scenario_signals(
                store, config, scenario, by_setup
            )
        trades, rejects, marks = _run_scenario(
            store,
            scenario,
            candidate_signals,
            config,
            initial_capital=capital_inr,
        )
        for reject in signal_rejections:
            all_rejects.append({
                "scenario": scenario.scenario_id,
                **reject,
            })
        for reject in rejects:
            all_rejects.append(reject)
        for mark in marks:
            all_marks.append(mark)
        all_trades.extend(trades)
        summaries.append({
            "scenario": scenario.scenario_id,
            "model": scenario.model,
            "setup": scenario.setup,
            "exit_variant": scenario.exit_variant,
            "max_hold_minutes": scenario.hold_minutes,
            "lots": scenario.lots,
            "strike_selection": scenario.strike_selection,
            "slippage_rate_per_side": scenario.slippage_rate,
            "allow_pullback_reentry": scenario.allow_pullback_reentry,
            "risk_controlled": scenario.risk_controlled,
            "signal_candidates": len(candidate_signals),
            "rejected_signals_or_entries": len(signal_rejections) + len(rejects),
            "starting_capital_inr": capital_inr,
            "parameters": json.dumps(dict(scenario.parameter_overrides), sort_keys=True),
            **_metrics(trades, capital_inr),
        })

    return summaries, all_trades, all_rejects, all_marks


def _write_research_report(
    output_path: Path,
    *,
    config: Mapping[str, object],
    sessions: Sequence[tuple[date, Path, bool]],
    summaries: Sequence[Mapping[str, object]],
    baseline_breakdowns: Sequence[Mapping[str, object]],
    target_follow: Sequence[Mapping[str, object]],
) -> None:
    primary = next(
        (row for row in summaries if row.get("scenario") == "combined_A_hold_10m"),
        {},
    )
    v1 = next(
        (row for row in summaries if row.get("scenario") == "existing_newking_hold_10m"),
        {},
    )
    pullback = next(
        (row for row in summaries if row.get("scenario") == "standalone_phase1_pullback_benchmark"),
        {},
    )
    negative_variants = sum(
        str(row.get("model", "")).startswith("v2_")
        and float(row.get("net_pnl_inr", 0) or 0) < 0
        for row in summaries
    )
    target_counts = {
        horizon: sum(
            row.get(f"target_reached_after_stop_within_{horizon}m") is True
            or str(row.get(f"target_reached_after_stop_within_{horizon}m")) == "True"
            for row in target_follow
        )
        for horizon in (5, 10, 15)
    }
    target_tested = sum(bool(row.get("post_stop_data_available")) for row in target_follow)
    diagnostic_groups = [
        row for row in baseline_breakdowns
        if row.get("group_type") in ("index", "side", "exit_reason", "acceleration_trigger")
        and int(row.get("trades", 0) or 0) >= 5
    ]
    worst_baseline_group = min(
        diagnostic_groups,
        key=lambda row: float(row.get("net_pnl_inr", 0) or 0),
        default={},
    )
    indicator_config = config.get("indicators", {})
    table_rows = [
        row for row in summaries
        if row.get("scenario") in (
            "existing_newking_hold_10m",
            "original_amie_5m_htf_substitution",
            "standalone_phase1_pullback_benchmark",
            "setup_breakout_continuation_A_10m",
            "setup_breakout_retest_A_10m",
            "setup_ema_pullback_continuation_A_10m",
            "setup_choch_reversal_A_10m",
            "combined_A_hold_10m",
        )
    ]
    lines = [
        "# NEWKING V2 Research Report",
        "",
        "## Scope and safeguards",
        "",
        "This is an isolated, paper-only replay. It does not submit orders and does not modify `newking.py`, Kingmaker Phase 2, prior outputs, or archived candles. "
        "Timestamps in the archive are treated as IST (Asia/Kolkata); only completed underlying bars are used. "
        f"New V2 entries are restricted to {ENTRY_START.strftime('%H:%M')}–{ENTRY_END.strftime('%H:%M')} IST. "
        "November and December 2026 are previously examined development data, not out-of-sample validation.",
        "",
        f"Archive sessions loaded: **{len(sessions)}**; complete files: **{sum(bool(item[2]) for item in sessions)}**; partial files: **{sum(not bool(item[2]) for item in sessions)}**.",
        "",
        f"Primary parameters: EMA {indicator_config.get('ema_fast')}/{indicator_config.get('ema_slow')}, ADX {indicator_config.get('trend_adx_threshold')}, swing length {indicator_config.get('major_swing_length')}, {indicator_config.get('supporting_confirmations')} supporting confirmations.",
        "",
        "The archive includes OHLCV option candles but no historical bid/ask fields. Entries and exits therefore use the next executable option candle open with adverse per-side slippage; quote spread is not separately charged or double-counted. Option candles with nonpositive volume, invalid prices, stale timestamps, or missing next-minute execution are rejected. The nearest listed expiry is used as the weekly-expiry proxy; the archive does not provide an explicit weekly/monthly flag.",
        "",
        "Risk-controlled sizing uses full option debit as a conservative maximum-loss estimate because historical Greeks are unavailable. This is intentionally conservative and may reject every minimum-lot trade under the 1% equity cap.",
        "",
        "## Comparison results",
        "",
        "| Variant | Trades | Net P&L | PF | Max DD | Win rate | Avg hold |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in table_rows:
        variant = (
            row.get("setup")
            if row.get("model") == "v2_setup"
            else row.get("scenario", row.get("model"))
        )
        lines.append(
            f"| {variant} | {row.get('trades', 0)} | "
            f"₹{float(row.get('net_pnl_inr', 0) or 0):,.2f} | "
            f"{float(row.get('profit_factor', 0) or 0):.2f} | "
            f"₹{float(row.get('max_drawdown_inr', 0) or 0):,.2f} | "
            f"{float(row.get('win_rate_pct', 0) or 0):.1f}% | "
            f"{float(row.get('average_holding_minutes', 0) or 0):.2f}m |"
        )
    lines.extend([
        "",
        f"The combined A/10-minute V2 baseline result is **₹{float(primary.get('net_pnl_inr', 0) or 0):,.2f}**, PF {float(primary.get('profit_factor', 0) or 0):.2f}, across {primary.get('trades', 0)} trades. "
        f"The existing NEWKING baseline is **₹{float(v1.get('net_pnl_inr', 0) or 0):,.2f}**. "
        f"The standalone Phase 1 pullback benchmark is **₹{float(pullback.get('net_pnl_inr', 0) or 0):,.2f}**. "
        f"{negative_variants} V2 configurations have negative net P&L; a positive historical result, if present, is not selected as a production rule.",
        "",
        (
            f"Largest measured existing-NEWKING loss group with at least five trades: "
            f"{worst_baseline_group.get('group_type', 'not available')}="
            f"{worst_baseline_group.get('group_value', 'not available')}, "
            f"{worst_baseline_group.get('trades', 0)} trades, net "
            f"₹{float(worst_baseline_group.get('net_pnl_inr', 0) or 0):,.2f}."
        ),
        "",
        "## Existing NEWKING stopped-trade follow-through",
        "",
        f"Stopped trades with available post-exit index candles: **{target_tested}**. Of these, the original underlying target was reached after the stop and within the original entry horizon in {target_counts[5]} cases by 5 minutes, {target_counts[10]} by 10 minutes, and {target_counts[15]} by 15 minutes. The horizon is measured from the original option entry; candles after the actual stop exit are required.",
        "",
        "## Interpretation",
        "",
        "Inspect `existing_newking_breakdowns.csv` for confluence-score and individual-indicator splits, repeated-direction entries, time-of-day, expiry, setup trigger, exit reason, gross/net P&L, charges, and slippage. `existing_newking_trade_diagnostics.csv` retains MFE/MAE for each prior trade. "
        "The V2 trade ledger records premium MFE/MAE, planned risk, fees, slippage, and exit reason. `filter_ablation.csv` changes one mandatory filter at a time; parameter variants should be treated as sensitivity checks, not optimized selections.",
        "",
        "No strategy should be considered validated from these same previously inspected sessions. Reserve genuinely unseen future sessions for chronological out-of-sample testing before any live decision.",
        "",
        "## Artifacts",
        "",
        "See `configuration_summary.csv`, `setup_comparison.csv`, `exit_comparison.csv`, `filter_ablation.csv`, `monthly_performance.csv`, `daily_pnl.csv`, `time_of_day_analysis.csv`, `indicator_snapshot.csv`, `trade_log.csv`, `rejected_signal.csv`, `equity_curve.csv`, and `drawdown_chart.svg` in this output directory.",
    ])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_research(
    *,
    candle_dir: Path = DEFAULT_CANDLE_DIR,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    instrument_master: Path = DEFAULT_INSTRUMENT_MASTER,
    start_date: date = DEFAULT_START_DATE,
    end_date: date = DEFAULT_END_DATE,
    capital_inr: float = 40_000.0,
    config_path: Path = DEFAULT_CONFIG,
) -> dict[str, Path]:
    config = _read_config(config_path)
    data = load_replay_data(
        candle_dir=candle_dir,
        instrument_master=instrument_master,
        start_date=start_date,
        end_date=end_date,
    )
    baseline_diag, baseline_breakdowns, target_follow, baseline_rejects = (
        _baseline_diagnostics(data)
    )
    store = _build_store(data, config)
    by_setup, v2_rejections, snapshots = _generate_signals(
        store, config, setups=SETUPS
    )
    reentry_by_setup, reentry_rejections, _ = _generate_signals(
        store,
        config,
        setups=SETUPS,
        allow_pullback_reentry=True,
    )
    summaries, trades, execution_rejects, marks = _comparison_scenarios(
        by_setup=by_setup,
        reentry_by_setup=reentry_by_setup,
        data=data,
        store=store,
        config=config,
        capital_inr=capital_inr,
    )
    execution_rejects.extend({
        "scenario": "combined_A_10m_pullback_reentry",
        **row,
    } for row in reentry_rejections)
    execution_rejects.extend({
        "scenario": "combined_A_hold_10m",
        **row,
    } for row in v2_rejections)
    all_trades = trades
    all_rejects = execution_rejects
    comparison = summaries
    setup_summary = [
        row for row in comparison
        if row.get("model") in (
            "v2_setup",
            "existing_NEWKING_baseline",
            "original_AMIE_5m_HTF_substitution",
            "standalone_pullback_continuation",
        ) or row.get("scenario") == "combined_A_hold_10m"
    ]
    exit_summary = [
        row for row in comparison
        if row.get("model") == "v2_exit_comparison"
    ]
    ablation_summary = [
        row for row in comparison
        if row.get("model") in ("v2_filter_ablation", "v2_parameter_ablation")
    ]
    group_rows: list[dict[str, object]] = []
    for scenario_id in {str(row["scenario"]) for row in all_trades}:
        group_rows.extend(_group_rows(
            [row for row in all_trades if row["scenario"] == scenario_id],
            scenario_id=scenario_id,
            starting_capital=capital_inr,
        ))
    daily = _daily_summary(all_trades, capital_inr)
    monthly = _monthly_summary(all_trades, capital_inr)
    equity = _equity_rows(
        all_trades, "combined_A_hold_10m", capital_inr
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "configuration": output_dir / "configuration.json",
        "summary": output_dir / "configuration_summary.csv",
        "trades": output_dir / "trade_log.csv",
        "rejections": output_dir / "rejected_signal.csv",
        "snapshots": output_dir / "indicator_snapshot.csv",
        "daily": output_dir / "daily_pnl.csv",
        "monthly": output_dir / "monthly_performance.csv",
        "setup_comparison": output_dir / "setup_comparison.csv",
        "exit_comparison": output_dir / "exit_comparison.csv",
        "ablation": output_dir / "filter_ablation.csv",
        "time_of_day": output_dir / "time_of_day_analysis.csv",
        "equity": output_dir / "equity_curve.csv",
        "drawdown": output_dir / "drawdown_chart.svg",
        "baseline_diagnostics": output_dir / "existing_newking_trade_diagnostics.csv",
        "baseline_breakdowns": output_dir / "existing_newking_breakdowns.csv",
        "target_followthrough": output_dir / "post_stop_target_reach.csv",
        "baseline_rejections": output_dir / "baseline_rejection_summary.csv",
        "group_summary": output_dir / "group_summary.csv",
        "open_marks": output_dir / "open_marks.csv",
        "coverage": output_dir / "coverage.csv",
        "assumptions": output_dir / "assumptions.csv",
        "report": output_dir / "research_report.md",
    }
    paths["configuration"].write_text(
        json.dumps(config, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    for key, rows in (
        ("summary", summaries),
        ("trades", all_trades),
        ("rejections", all_rejects),
        ("snapshots", snapshots),
        ("daily", daily),
        ("monthly", monthly),
        ("setup_comparison", setup_summary),
        ("exit_comparison", exit_summary),
        ("ablation", ablation_summary),
        ("time_of_day", [
            row for row in group_rows
            if row["group_type"] in ("time_30m", "before_after_1030")
        ]),
        ("equity", equity),
        ("baseline_diagnostics", baseline_diag),
        ("baseline_breakdowns", baseline_breakdowns),
        ("target_followthrough", target_follow),
        ("baseline_rejections", baseline_rejects),
        ("group_summary", group_rows),
        ("open_marks", marks),
        ("coverage", [
            {
                "session_date": session_date.isoformat(),
                "source_file": source.name,
                "session_complete": complete,
            }
            for session_date, source, complete in data.sessions
        ]),
        ("assumptions", [
            {"assumption": "timezone", "value": "Naive archive timestamps are treated as IST (Asia/Kolkata)."},
            {"assumption": "bid_ask", "value": "The source CSV header has no bid/ask fields. The next valid option candle open is used, with adverse slippage; spread is not added separately."},
            {"assumption": "option_liquidity", "value": "Only positive-volume, non-partial, valid option candles and premium >= ₹20 are eligible. Entry/exit execution must be available within one minute."},
            {"assumption": "expiry", "value": "Nearest listed expiry is used as nearest weekly because the archive does not expose a weekly/monthly label."},
            {"assumption": "higher_timeframe", "value": "Only completed 5-minute SuperTrend confirmation is used. No 4-hour EMA gate is introduced."},
            {"assumption": "costs", "value": "Existing option_order_charges model; adverse per-side slippage is applied once to option candle open fills."},
            {"assumption": "risk", "value": "Risk-controlled comparison uses the full option debit as a conservative maximum-loss estimate; no historical option Greeks are present."},
            {"assumption": "validation", "value": "November and December 2026 were previously examined. Results are development comparisons, not out-of-sample validation."},
            {"assumption": "sessions", "value": f"{len(data.sessions)} archived sessions; partial sessions are flagged in coverage.csv."},
            {"assumption": "baseline", "value": "Existing NEWKING trade logs and scripts are read-only inputs. This run writes only to data/newking_v2."},
        ]),
    ):
        _write_csv(paths[key], rows)
    _drawdown_svg(equity, paths["drawdown"])
    _write_research_report(
        paths["report"],
        config=config,
        sessions=data.sessions,
        summaries=summaries,
        baseline_breakdowns=baseline_breakdowns,
        target_follow=target_follow,
    )
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the isolated, paper-only NEWKING V2 archive research."
    )
    parser.add_argument("--candle-dir", type=Path, default=DEFAULT_CANDLE_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--instrument-master", type=Path, default=DEFAULT_INSTRUMENT_MASTER
    )
    parser.add_argument("--start-date", type=date.fromisoformat, default=DEFAULT_START_DATE)
    parser.add_argument("--end-date", type=date.fromisoformat, default=DEFAULT_END_DATE)
    parser.add_argument("--capital-inr", type=float, default=40_000.0)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    outputs = run_research(
        candle_dir=args.candle_dir,
        output_dir=args.output_dir,
        instrument_master=args.instrument_master,
        start_date=args.start_date,
        end_date=args.end_date,
        capital_inr=args.capital_inr,
        config_path=args.config,
    )
    for name, path in outputs.items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()



