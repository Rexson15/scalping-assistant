"""Isolated one-minute momentum event study and option replay.

This is a research runner. It does not modify or invoke the live Kingmaker
strategy. November and December 2026 are development data, not a holdout.
"""

import argparse
import csv
import math
import statistics
from bisect import bisect_left, bisect_right
from collections import defaultdict
from dataclasses import dataclass, replace
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Mapping, Sequence

import kingmaker_strategy as km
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
DEFAULT_OUTPUT_DIR = WORKSPACE / "data" / "kingmaker_momentum_scalper"
ENTRY_START = time(9, 20)
ENTRY_END = time(14, 45)
SQUARE_OFF = time(15, 20)
LOTS = 2
CAPITAL_INR = 40_000.0
SLIPPAGE_RATES = (0.0, 0.001, 0.0025, 0.005, 0.01)
STRIKES = ("ATM", "one_strike_ITM", "one_strike_OTM")
EVENT_THRESHOLDS = (0.10, 0.20, 0.30, 0.50)


@dataclass(frozen=True)
class Config:
    setup: str
    config_id: str = "baseline"
    hold_minutes: int = 10
    target_r: float = 2.0
    atr_expansion: float = 1.5
    body_ratio: float = 0.65
    breakout_lookback: int = 10
    adx_threshold: float = 20.0
    use_5m_supertrend: bool = True
    strike_selection: str = "ATM"
    min_premium: float = 20.0
    slippage_rate: float = 0.0025
    max_stop_atr: float | None = None
    breakeven_at_1r: bool = False
    trailing_bars: int | None = None
    no_follow_through: bool = False
    min_relative_volume: float | None = None


@dataclass
class DayData:
    index: str
    session_date: date
    bars: list[dict[str, str]]
    features: list[dict[str, object]]
    signals: dict[str, dict[int, tuple[str, float, float | None]]]
    failed_breakout_indices: set[int]
    pivot_r1: float | None
    pivot_s1: float | None
    complete: bool


@dataclass
class ReplayStore:
    data: ReplayData
    days: dict[tuple[str, date], DayData]
    option_series: dict[tuple[str, str, date], list[dict[str, str]]]
    option_times: dict[tuple[str, str, date], list[datetime]]
    volume_reliable: dict[tuple[str, str, date], bool]
    sessions: dict[date, tuple[str, bool]]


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


def _quantile(values: Sequence[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def _build_features(
    bars: list[dict[str, str]],
    pivot: tuple[float, float, date] | None,
) -> list[dict[str, object]]:
    indicators = km.calculate_indicators(bars)
    ema9 = p2._ema([float(row["close"]) for row in bars], 9)
    ema21 = p2._ema([float(row["close"]) for row in bars], 21)
    atr = p2._atr(bars, 14)
    adx = p2._adx(bars, 14)
    five_bars = km.aggregate_bars(bars, 5)
    five_indicators = km.calculate_indicators(five_bars)
    five_ends = [
        indicator.timestamp
        for indicator in five_indicators
        if indicator.supertrend_direction is not None
    ]
    five_directions = [
        indicator.supertrend_direction
        for indicator in five_indicators
        if indicator.supertrend_direction is not None
    ]
    widths: list[float | None] = []
    for indicator in indicators:
        if indicator.bollinger_upper is None or indicator.bollinger_lower is None:
            widths.append(None)
        else:
            middle = (indicator.bollinger_upper + indicator.bollinger_lower) / 2
            widths.append(
                (indicator.bollinger_upper - indicator.bollinger_lower) / middle
                if middle > 0 else None
            )

    opening_bars = [
        row for row in bars
        if time(9, 15) <= datetime.fromisoformat(row["timestamp"]).time() < time(9, 30)
    ]
    opening_high = max((float(row["high"]) for row in opening_bars), default=None)
    opening_low = min((float(row["low"]) for row in opening_bars), default=None)
    output: list[dict[str, object]] = []
    for i, (bar, indicator) in enumerate(zip(bars, indicators)):
        stamp = datetime.fromisoformat(bar["timestamp"])
        end_time = stamp + timedelta(minutes=1)
        candle_range = float(bar["high"]) - float(bar["low"])
        body = abs(float(bar["close"]) - float(bar["open"]))
        close_position = (
            (float(bar["close"]) - float(bar["low"])) / candle_range
            if candle_range > 0 else None
        )
        low_bandwidth = False
        history = [value for value in widths[max(0, i - 50):i] if value is not None]
        threshold = _quantile(history, 0.20) if len(history) >= 50 else None
        if threshold is not None and widths[i] is not None:
            low_bandwidth = widths[i] <= threshold
        squeeze_recent = any(
            (cutoff := _quantile(
                [value for value in widths[max(0, j - 50):j] if value is not None],
                0.20,
            )) is not None
            and widths[j] is not None
            and widths[j] <= cutoff
            for j in range(max(50, i - 5), i)
        )
        direction_index = bisect_right(five_ends, end_time) - 1
        st_direction = (
            five_directions[direction_index]
            if direction_index >= 0 else None
        )
        previous_high = {
            n: max(float(item["high"]) for item in bars[max(0, i - n):i])
            if i >= n else None
            for n in (3, 5, 10)
        }
        previous_low = {
            n: min(float(item["low"]) for item in bars[max(0, i - n):i])
            if i >= n else None
            for n in (3, 5, 10)
        }
        roc = {
            n: (
                float(bar["close"]) / float(bars[i - n]["close"]) - 1
                if i >= n and float(bars[i - n]["close"]) > 0 else None
            )
            for n in (3, 5)
        }
        atr_prior = atr[i - 1] if i > 0 else None
        adx_prior3 = adx[i - 3] if i >= 3 else None
        r1 = pivot[0] if pivot else None
        s1 = pivot[1] if pivot else None
        orb_available = end_time.time() >= time(9, 30)
        output.append({
            "timestamp": stamp,
            "end_time": end_time,
            "open": float(bar["open"]),
            "high": float(bar["high"]),
            "low": float(bar["low"]),
            "close": float(bar["close"]),
            "range": candle_range,
            "body_ratio": body / candle_range if candle_range > 0 else 0.0,
            "close_position": close_position,
            "ema9": ema9[i],
            "ema21": ema21[i],
            "atr14": atr[i],
            "atr14_prior": atr_prior,
            "atr_expansion": (
                candle_range / atr_prior if atr_prior and atr_prior > 0 else None
            ),
            "adx14": adx[i],
            "adx_slope3": (
                adx[i] - adx_prior3
                if adx[i] is not None and adx_prior3 is not None else None
            ),
            "supertrend_direction": indicator.supertrend_direction,
            "supertrend_5m_direction": st_direction,
            "bb_upper": indicator.bollinger_upper,
            "bb_lower": indicator.bollinger_lower,
            "bb_width": widths[i],
            "bb_expanding": (
                widths[i] is not None
                and i > 0
                and widths[i - 1] is not None
                and widths[i] > widths[i - 1]
            ),
            "bb_squeeze_recent": squeeze_recent,
            "bb_squeeze_now": low_bandwidth,
            "rsi14": indicator.rsi,
            "roc3": roc[3],
            "roc5": roc[5],
            "previous_high": previous_high,
            "previous_low": previous_low,
            "pivot_r1": r1,
            "pivot_s1": s1,
            "distance_r1": (
                (float(bar["close"]) - r1) / r1 if r1 else None
            ),
            "distance_s1": (
                (float(bar["close"]) - s1) / s1 if s1 else None
            ),
            "orb_high": opening_high if orb_available else None,
            "orb_low": opening_low if orb_available else None,
            "orb_breakout": (
                (opening_high is not None and float(bar["close"]) > opening_high)
                or (opening_low is not None and float(bar["close"]) < opening_low)
            ) if orb_available else False,
            "index": i,
        })
    return output


def _strong_candle(
    feature: Mapping[str, object],
    side: str,
    threshold: float,
    close_edge: float = 0.20,
) -> bool:
    body_ratio = float(feature["body_ratio"])
    close_pos = feature["close_position"]
    if close_pos is None or body_ratio < threshold:
        return False
    if side == "CE":
        return (
            float(feature["close"]) > float(feature["open"])
            and float(close_pos) >= 1 - close_edge
        )
    return (
        float(feature["close"]) < float(feature["open"])
        and float(close_pos) <= close_edge
    )


def _directional_body(
    feature: Mapping[str, object],
    side: str,
    minimum_ratio: float,
) -> bool:
    if float(feature["body_ratio"]) < minimum_ratio:
        return False
    return (
        float(feature["close"]) > float(feature["open"])
        if side == "CE"
        else float(feature["close"]) < float(feature["open"])
    )


def _base_config(setup: str) -> Config:
    if setup == "D_failed_breakout":
        return Config(setup=setup, atr_expansion=1.2, body_ratio=0.60)
    if setup == "C_pullback_continuation":
        return Config(setup=setup, body_ratio=0.60, breakout_lookback=3)
    return Config(setup=setup)


def _make_signals(
    setup: str,
    features: Sequence[Mapping[str, object]],
    config: Config,
) -> tuple[dict[int, tuple[str, float, float | None]], set[int]]:
    signals: dict[int, tuple[str, float, float | None]] = {}
    failed: set[int] = set()
    for i, f in enumerate(features):
        hi = f["previous_high"]
        lo = f["previous_low"]
        ema9, ema21 = f["ema9"], f["ema21"]
        atr_ratio = f["atr_expansion"]
        adx = f["adx14"]
        rsi = f["rsi14"]
        if setup == "A_bollinger_squeeze":
            if not f["bb_squeeze_recent"] or not f["bb_expanding"]:
                continue
            if atr_ratio is None or float(atr_ratio) < config.atr_expansion:
                continue
            if _strong_candle(f, "CE", config.body_ratio):
                if (
                    f["bb_upper"] is not None
                    and hi[config.breakout_lookback] is not None
                    and float(f["close"]) > float(f["bb_upper"])
                    and float(f["close"]) > hi[config.breakout_lookback]
                    and ema9 is not None and ema21 is not None and ema9 > ema21
                ):
                    signals[i] = ("CE", float(f["low"]), float(hi[config.breakout_lookback]))
            elif _strong_candle(f, "PE", config.body_ratio):
                if (
                    f["bb_lower"] is not None
                    and lo[config.breakout_lookback] is not None
                    and float(f["close"]) < float(f["bb_lower"])
                    and float(f["close"]) < lo[config.breakout_lookback]
                    and ema9 is not None and ema21 is not None and ema9 < ema21
                ):
                    signals[i] = ("PE", float(f["high"]), float(lo[config.breakout_lookback]))
        elif setup == "B_pivot_momentum":
            if (
                atr_ratio is None or float(atr_ratio) < config.atr_expansion
                or adx is None or float(adx) <= config.adx_threshold
                or f["adx_slope3"] is None or float(f["adx_slope3"]) <= 0
            ):
                continue
            prev_close = float(features[i - 1]["close"]) if i else None
            r1, s1 = f["pivot_r1"], f["pivot_s1"]
            if r1 is None or s1 is None or prev_close is None:
                continue
            if (
                prev_close <= float(r1) < float(f["close"])
                and f["bb_upper"] is not None
                and float(f["close"]) > float(f["bb_upper"])
                and ema9 is not None and ema21 is not None and ema9 > ema21
                and _strong_candle(f, "CE", config.body_ratio)
            ):
                signals[i] = ("CE", float(f["low"]), float(r1))
            elif (
                prev_close >= float(s1) > float(f["close"])
                and f["bb_lower"] is not None
                and float(f["close"]) < float(f["bb_lower"])
                and ema9 is not None and ema21 is not None and ema9 < ema21
                and _strong_candle(f, "PE", config.body_ratio)
            ):
                signals[i] = ("PE", float(f["high"]), float(s1))
        elif setup == "C_pullback_continuation":
            if (
                adx is None or float(adx) <= config.adx_threshold
                or ema9 is None or ema21 is None
            ):
                continue
            for side in ("CE", "PE"):
                bullish = side == "CE"
                trend = f["supertrend_5m_direction"]
                if config.use_5m_supertrend and trend != (1 if bullish else -1):
                    continue
                if (ema9 > ema21) != bullish:
                    continue
                breakout = (
                    hi[config.breakout_lookback]
                    if bullish
                    else lo[config.breakout_lookback]
                )
                if breakout is None or not _directional_body(f, side, config.body_ratio):
                    continue
                if not (
                    float(f["close"]) > float(breakout)
                    if bullish else float(f["close"]) < float(breakout)
                ):
                    continue
                found = False
                for impulse_i in range(max(14, i - 10), i - 1):
                    impulse = features[impulse_i]
                    if not _directional_body(impulse, side, 0.65):
                        continue
                    impulse_atr = impulse["atr14_prior"]
                    if (
                        impulse_atr is None or float(impulse_atr) <= 0
                        or float(impulse["range"]) < config.atr_expansion * float(impulse_atr)
                    ):
                        continue
                    distance = i - impulse_i
                    if not 2 <= distance <= 5:
                        continue
                    pullback = features[impulse_i + 1:i]
                    if len(pullback) < 1:
                        continue
                    touched = any(
                        float(item["low"]) <= float(item["ema9"])
                        if bullish and item["ema9"] is not None
                        else float(item["high"]) >= float(item["ema9"])
                        if item["ema9"] is not None else False
                        for item in pullback
                    )
                    held_ema21 = all(
                        float(item["close"]) >= float(item["ema21"])
                        if bullish and item["ema21"] is not None
                        else float(item["close"]) <= float(item["ema21"])
                        if item["ema21"] is not None else False
                        for item in pullback
                    )
                    if touched and held_ema21:
                        stop = (
                            min(float(item["low"]) for item in pullback)
                            if bullish else max(float(item["high"]) for item in pullback)
                        )
                        signals[i] = (side, stop, None)
                        found = True
                        break
                if found:
                    break
        elif setup == "D_failed_breakout":
            if rsi is None or i == 0 or features[i - 1]["rsi14"] is None:
                continue
            for breakout_i in range(max(config.breakout_lookback, i - 3), i):
                prior = features[breakout_i - config.breakout_lookback:breakout_i]
                if len(prior) != config.breakout_lookback:
                    continue
                resistance = max(float(item["high"]) for item in prior)
                support = min(float(item["low"]) for item in prior)
                prior_atr = features[breakout_i]["atr14_prior"]
                if prior_atr is None or float(prior_atr) <= 0:
                    continue
                age = i - breakout_i
                if age < 1 or age > 3:
                    continue
                if (
                    float(features[breakout_i]["high"]) > resistance
                    and float(f["close"]) < resistance
                    and _strong_candle(f, "PE", config.body_ratio, 0.25)
                    and atr_ratio is not None
                    and float(atr_ratio) >= config.atr_expansion
                    and float(rsi) < float(features[i - 1]["rsi14"])
                ):
                    failed.add(i)
                    stop = max(
                        float(item["high"])
                        for item in features[breakout_i:i + 1]
                    )
                    signals[i] = ("PE", stop, resistance)
                    break
                if (
                    float(features[breakout_i]["low"]) < support
                    and float(f["close"]) > support
                    and _strong_candle(f, "CE", config.body_ratio, 0.25)
                    and atr_ratio is not None
                    and float(atr_ratio) >= config.atr_expansion
                    and float(rsi) > float(features[i - 1]["rsi14"])
                ):
                    failed.add(i)
                    stop = min(
                        float(item["low"])
                        for item in features[breakout_i:i + 1]
                    )
                    signals[i] = ("CE", stop, support)
                    break
        else:
            raise ValueError(f"Unknown setup: {setup}")
    return signals, failed


def _build_store(data: ReplayData) -> ReplayStore:
    session_info = {
        session_date: (path.name, complete)
        for session_date, path, complete in data.sessions
    }
    days: dict[tuple[str, date], DayData] = {}
    setups = (
        "A_bollinger_squeeze",
        "B_pivot_momentum",
        "C_pullback_continuation",
        "D_failed_breakout",
    )
    for (index, session_date), raw_bars in data.index_bars.items():
        bars = sorted(
            [row for row in raw_bars if not int(row.get("partial") or 0)],
            key=lambda row: row["timestamp"],
        )
        pivot = data.pivots.get((index, session_date))
        features = _build_features(bars, pivot)
        all_signals: dict[str, dict[int, tuple[str, float, float | None]]] = {}
        failed: set[int] = set()
        for setup in setups:
            default = _base_config(setup)
            signals, setup_failed = _make_signals(setup, features, default)
            all_signals[setup] = signals
            if setup == "D_failed_breakout":
                failed = setup_failed
        days[(index, session_date)] = DayData(
            index=index,
            session_date=session_date,
            bars=bars,
            features=features,
            signals=all_signals,
            failed_breakout_indices=failed,
            pivot_r1=pivot[0] if pivot else None,
            pivot_s1=pivot[1] if pivot else None,
            complete=session_info.get(session_date, ("", False))[1],
        )

    option_series: dict[tuple[str, str, date], list[dict[str, str]]] = defaultdict(list)
    for (index, symbol), rows in data.rows_by_symbol.items():
        for row in rows:
            session_date = datetime.fromisoformat(row["timestamp"]).date()
            option_series[(index, symbol, session_date)].append(row)
    option_times = {
        key: [datetime.fromisoformat(row["timestamp"]) for row in rows]
        for key, rows in option_series.items()
    }
    volume_reliable = {
        key: any(float(row.get("volume") or 0) > 0 for row in rows)
        for key, rows in option_series.items()
    }
    return ReplayStore(
        data=data,
        days=days,
        option_series=dict(option_series),
        option_times=option_times,
        volume_reliable=volume_reliable,
        sessions=session_info,
    )


def _valid_option_bar(
    row: Mapping[str, str],
    *,
    require_volume: bool,
) -> bool:
    try:
        prices = [float(row.get(key) or 0) for key in ("open", "high", "low", "close")]
        volume = float(row.get("volume") or 0)
    except (TypeError, ValueError):
        return False
    return (
        all(price > 0 for price in prices)
        and float(row["high"]) >= float(row["low"])
        and (not require_volume or volume > 0)
        and not int(row.get("partial") or 0)
    )


def _find_option_row(
    store: ReplayStore,
    *,
    index: str,
    symbol: str,
    session_date: date,
    timestamp: datetime,
    max_delay_minutes: int = 1,
) -> dict[str, str] | None:
    key = (index, symbol, session_date)
    rows = store.option_series.get(key, [])
    times = store.option_times.get(key, [])
    pos = bisect_left(times, timestamp)
    reliable = store.volume_reliable.get(key, False)
    for candidate_index in range(pos, len(rows)):
        candidate = rows[candidate_index]
        candidate_time = datetime.fromisoformat(candidate["timestamp"])
        if candidate_time > timestamp + timedelta(minutes=max_delay_minutes):
            break
        if _valid_option_bar(candidate, require_volume=reliable):
            return candidate
    return None


def _select_contract(
    store: ReplayStore,
    *,
    index: str,
    side: str,
    session_date: date,
    signal_time: datetime,
    spot_close: float,
    strike_selection: str,
    min_premium: float,
    relative_volume: float | None = None,
) -> tuple[dict[str, str], float] | None:
    quotes = store.data.options_by_time.get(
        (index, side, signal_time.strftime("%Y-%m-%d %H:%M:%S")),
        [],
    )
    eligible: list[dict[str, str]] = []
    for row in quotes:
        try:
            expiry = date.fromisoformat(row.get("expiry", "")[:10])
            strike = float(row.get("strike") or 0)
        except (TypeError, ValueError):
            continue
        key = (index, row["symbol"], session_date)
        if (
            expiry >= session_date and strike > 0
            and _valid_option_bar(
                row,
                require_volume=store.volume_reliable.get(key, False),
            )
        ):
            eligible.append(row)
    if not eligible:
        return None
    nearest_expiry = min(date.fromisoformat(row["expiry"][:10]) for row in eligible)
    eligible = [
        row for row in eligible
        if date.fromisoformat(row["expiry"][:10]) == nearest_expiry
    ]
    strikes = sorted({float(row["strike"]) for row in eligible})
    atm = min(range(len(strikes)), key=lambda n: (abs(strikes[n] - spot_close), strikes[n]))
    offsets = {
        "ATM": 0,
        "one_strike_ITM": -1 if side == "CE" else 1,
        "one_strike_OTM": 1 if side == "CE" else -1,
    }
    if strike_selection not in offsets:
        raise ValueError(f"Unknown strike selection: {strike_selection}")
    strike_index = atm + offsets[strike_selection]
    if not 0 <= strike_index < len(strikes):
        return None
    target = strikes[strike_index]
    matching = [
        row for row in eligible
        if math.isclose(float(row["strike"]), target, abs_tol=1e-8)
        and float(row["close"]) >= min_premium
    ]
    if relative_volume is not None:
        matching = [
            row for row in matching
            if (_relative_volume(store, index, row, session_date) or 0)
            >= relative_volume
        ]
    if not matching:
        return None
    return min(matching, key=lambda row: (abs(float(row["close"]) - spot_close * 0.01), row["symbol"])), target


def _relative_volume(
    store: ReplayStore,
    index: str,
    row: Mapping[str, str],
    session_date: date,
) -> float | None:
    key = (index, row["symbol"], session_date)
    series = store.option_series.get(key, [])
    times = store.option_times.get(key, [])
    stamp = datetime.fromisoformat(row["timestamp"])
    pos = bisect_left(times, stamp)
    if pos < 5:
        return None
    prior = series[pos - 5:pos]
    if any(
        datetime.fromisoformat(item["timestamp"]) != stamp - timedelta(minutes=n)
        for n, item in enumerate(reversed(prior), 1)
    ):
        return None
    volumes = [float(item.get("volume") or 0) for item in prior]
    average = statistics.mean(volumes)
    return float(row.get("volume") or 0) / average if average > 0 else None


def _signal_for_config(
    day: DayData,
    config: Config,
) -> dict[int, tuple[str, float, float | None]]:
    signals, _ = _make_signals(config.setup, day.features, config)
    return signals


def _option_execution_price(raw: float, slippage: float, is_buy: bool) -> float:
    return raw * (1 + slippage) if is_buy else raw * (1 - slippage)


def _price_exit_reason(
    side: str,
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


def _metric_rows(trades: Sequence[Mapping[str, object]]) -> dict[str, object]:
    ordered = sorted(trades, key=lambda row: str(row.get("exit_timestamp", "")))
    net = [float(row.get("net_pnl_inr") or 0) for row in ordered]
    gross = [float(row.get("gross_pnl_inr") or 0) for row in ordered]
    winners = [value for value in net if value > 0]
    losers = [value for value in net if value < 0]
    gross_wins = sum(max(0.0, value) for value in gross)
    gross_losses = abs(sum(min(0.0, value) for value in gross))
    running = peak = max_dd = 0.0
    for value in net:
        running += value
        peak = max(peak, running)
        max_dd = max(max_dd, peak - running)
    losing_streak = max_streak = 0
    for value in net:
        losing_streak = losing_streak + 1 if value < 0 else 0
        max_streak = max(max_streak, losing_streak)
    holds = [float(row["holding_minutes"]) for row in ordered]
    return {
        "trades": len(ordered),
        "wins": len(winners),
        "losses": len(losers),
        "gross_pnl_inr": round(sum(gross), 2),
        "net_pnl_inr": round(sum(net), 2),
        "gross_profit_factor": (
            round(gross_wins / gross_losses, 6)
            if gross_losses else (math.inf if gross_wins else 0.0)
        ),
        "profit_factor": round(sum(winners) / abs(sum(losers)), 6) if losers else math.inf,
        "max_drawdown_inr": round(max_dd, 2),
        "expectancy_inr": round(statistics.mean(net), 2) if net else 0.0,
        "win_rate_pct": round(100 * len(winners) / len(net), 2) if net else 0.0,
        "average_winner_inr": round(statistics.mean(winners), 2) if winners else 0.0,
        "average_loser_inr": round(statistics.mean(losers), 2) if losers else 0.0,
        "average_holding_minutes": round(statistics.mean(holds), 2) if holds else 0.0,
        "median_holding_minutes": round(statistics.median(holds), 2) if holds else 0.0,
        "maximum_consecutive_losses": max_streak,
        "top_trade_share_pct": (
            round(max(net) / sum(net) * 100, 2) if net and sum(net) > 0 else 0.0
        ),
        "top_5_share_pct": (
            round(sum(sorted(net, reverse=True)[:5]) / sum(net) * 100, 2)
            if net and sum(net) > 0 else 0.0
        ),
        "peak_capital_deployed_inr": max(
            (float(row.get("capital_deployed_inr") or 0) for row in ordered),
            default=0.0,
        ),
        "achieved_10pct_within_10m_pct": _share(ordered, "premium_mfe_pct_10m", 0.10),
        "achieved_20pct_within_10m_pct": _share(ordered, "premium_mfe_pct_10m", 0.20),
        "achieved_30pct_within_10m_pct": _share(ordered, "premium_mfe_pct_10m", 0.30),
        "achieved_50pct_within_10m_pct": _share(ordered, "premium_mfe_pct_10m", 0.50),
        "average_time_to_mfe_minutes": _mean_field(ordered, "time_to_mfe_minutes"),
        "average_time_to_mae_minutes": _mean_field(ordered, "time_to_mae_minutes"),
    }


def _mean_field(rows: Sequence[Mapping[str, object]], field: str) -> float:
    values = [float(row[field]) for row in rows if row.get(field) not in (None, "")]
    return round(statistics.mean(values), 2) if values else 0.0


def _share(rows: Sequence[Mapping[str, object]], field: str, threshold: float) -> float:
    values = [float(row[field]) for row in rows if row.get(field) not in (None, "")]
    return round(100 * sum(value >= threshold for value in values) / len(values), 2) if values else 0.0


def _build_trade(
    store: ReplayStore,
    config: Config,
    day: DayData,
    signal_i: int,
    side: str,
    stop: float,
    exit_level: float | None,
    selected: Mapping[str, str],
    entry_row: Mapping[str, str],
    entry_spot: float,
    initial_risk: float,
    exit_row: Mapping[str, str],
    exit_reason: str,
) -> dict[str, object]:
    index = day.index
    session_date = day.session_date
    symbol = str(selected["symbol"])
    lot_size = int(float(selected.get("lot_size") or 0))
    if lot_size <= 0:
        raise ValueError(f"Invalid option lot size for {symbol}")
    entry_raw = float(entry_row["open"])
    exit_raw = float(exit_row["open"])
    entry_price = _option_execution_price(entry_raw, config.slippage_rate, True)
    exit_price = _option_execution_price(exit_raw, config.slippage_rate, False)
    quantity = lot_size * LOTS
    entry_fee = option_order_charges(
        index=index, premium=entry_price, quantity=quantity, is_buy=True,
    )["total_charges_inr"]
    exit_fee = option_order_charges(
        index=index, premium=exit_price, quantity=quantity, is_buy=False,
    )["total_charges_inr"]
    gross = (exit_price - entry_price) * quantity
    entry_time = datetime.fromisoformat(str(entry_row["timestamp"]))
    exit_time = datetime.fromisoformat(str(exit_row["timestamp"]))
    key = (index, symbol, session_date)
    series = store.option_series.get(key, [])
    bars_held = [
        row for row in series
        if entry_time <= datetime.fromisoformat(row["timestamp"]) <= exit_time
        and _valid_option_bar(
            row,
            require_volume=store.volume_reliable.get(key, False),
        )
    ]
    ten_min = [
        row for row in bars_held
        if datetime.fromisoformat(row["timestamp"]) <= entry_time + timedelta(minutes=9)
    ]
    high_row = max(ten_min or bars_held, key=lambda row: float(row["high"]))
    low_row = min(bars_held, key=lambda row: float(row["low"]))
    mfe_pct = float(high_row["high"]) / entry_raw - 1
    mae_pct = float(low_row["low"]) / entry_raw - 1
    high_time = datetime.fromisoformat(high_row["timestamp"])
    low_time = datetime.fromisoformat(low_row["timestamp"])
    expiry = date.fromisoformat(str(selected["expiry"])[:10])
    signal_time = datetime.fromisoformat(str(day.bars[signal_i]["timestamp"]))
    return {
        "setup": config.setup,
        "configuration": config.config_id,
        "scope": index,
        "index": index,
        "session_date": session_date.isoformat(),
        "period": "november_development" if session_date.month == 11 else "december_comparative",
        "signal_timestamp": signal_time.isoformat(sep=" "),
        "side": side,
        "option_symbol": symbol,
        "option_expiry": expiry.isoformat(),
        "expiry_day": expiry == session_date,
        "minutes_to_expiry": (expiry - session_date).days,
        "strike": selected["strike"],
        "moneyness": config.strike_selection,
        "option_entry_raw": entry_raw,
        "option_entry": entry_price,
        "option_exit_raw": exit_raw,
        "option_exit": exit_price,
        "entry_timestamp": entry_time.isoformat(sep=" "),
        "exit_timestamp": exit_time.isoformat(sep=" "),
        "exit_reason": exit_reason,
        "holding_minutes": (exit_time - entry_time).total_seconds() / 60,
        "lots": LOTS,
        "lot_size": lot_size,
        "capital_deployed_inr": entry_price * quantity + entry_fee,
        "underlying_entry": entry_spot,
        "underlying_stop": stop,
        "setup_exit_level": exit_level if exit_level is not None else "",
        "initial_risk_points": initial_risk,
        "target_r": config.target_r,
        "gross_pnl_inr": gross,
        "fees_inr": entry_fee + exit_fee,
        "net_pnl_inr": gross - entry_fee - exit_fee,
        "slippage_rate_per_side": config.slippage_rate,
        "premium_mfe_pct_10m": mfe_pct,
        "premium_mae_pct": mae_pct,
        "time_to_mfe_minutes": (high_time - entry_time).total_seconds() / 60,
        "time_to_mae_minutes": (low_time - entry_time).total_seconds() / 60,
        "signal_close": day.features[signal_i]["close"],
        "atr14_at_signal": day.features[signal_i]["atr14"],
        "entry_time_bucket": "before_10" if signal_time.time() < time(10, 0) else "after_10",
        "session_complete": day.complete,
    }


def _run_backtest(
    store: ReplayStore,
    config: Config,
    scope: str,
    capital_inr: float = CAPITAL_INR,
) -> tuple[list[dict[str, object]], list[dict[str, object]], list[dict[str, object]]]:
    if scope not in ("NIFTY", "SENSEX", "COMBINED"):
        raise ValueError(f"Unknown replay scope: {scope}")
    indices = ("NIFTY", "SENSEX") if scope == "COMBINED" else (scope,)
    trades: list[dict[str, object]] = []
    marks: list[dict[str, object]] = []
    rejects: list[dict[str, object]] = []
    equity_inr = capital_inr
    for session_date in sorted(store.sessions):
        day_map = {
            index: store.days[(index, session_date)]
            for index in indices
            if (index, session_date) in store.days
        }
        timeline = sorted({
            feature["timestamp"]
            for day in day_map.values()
            for feature in day.features
        })
        day_times = {
            index: [feature["timestamp"] for feature in day.features]
            for index, day in day_map.items()
        }
        day_positions = {
            index: {stamp: i for i, stamp in enumerate(stamps)}
            for index, stamps in day_times.items()
        }
        signals = {
            index: _signal_for_config(day, config)
            for index, day in day_map.items()
        }
        position: dict[str, object] | None = None
        pending_exit: tuple[dict[str, str], str] | None = None
        skip_timestamp: datetime | None = None
        for stamp in timeline:
            if position is not None and pending_exit is not None:
                exit_row, reason = pending_exit
                if datetime.fromisoformat(exit_row["timestamp"]) <= stamp:
                    trade = _build_trade(
                        store,
                        config,
                        day_map[str(position["index"])],
                        int(position["signal_i"]),
                        str(position["side"]),
                        float(position["stop"]),
                        position["exit_level"],
                        position["selected"],
                        position["entry_row"],
                        float(position["entry_spot"]),
                        float(position["risk"]),
                        exit_row,
                        reason,
                    )
                    trade["scope"] = scope
                    trade["initial_capital_inr"] = capital_inr
                    trade["equity_at_entry_inr"] = equity_inr
                    equity_inr += float(trade["net_pnl_inr"])
                    trade["equity_after_exit_inr"] = equity_inr
                    trades.append(trade)
                    position = None
                    pending_exit = None
                    skip_timestamp = stamp
            if position is not None and pending_exit is None:
                index = str(position["index"])
                day = day_map[index]
                bar_i = bisect_left(day_times[index], stamp)
                if bar_i < len(day.features) and day.features[bar_i]["timestamp"] == stamp:
                    feature = day.features[bar_i]
                    entry_time = datetime.fromisoformat(str(position["entry_row"]["timestamp"]))
                    if stamp > entry_time:
                        side = str(position["side"])
                        spot_entry = float(position["entry_spot"])
                        risk = float(position["risk"])
                        favorable = (
                            float(feature["high"]) - spot_entry
                            if side == "CE"
                            else spot_entry - float(feature["low"])
                        )
                        position["best_favorable_r"] = max(
                            float(position["best_favorable_r"]),
                            favorable / risk,
                        )
                        target = spot_entry + config.target_r * risk * (1 if side == "CE" else -1)
                        reason: str | None = _price_exit_reason(
                            side,
                            float(feature["high"]),
                            float(feature["low"]),
                            float(position["stop"]),
                            target,
                        )
                        if reason is None and config.no_follow_through and (
                            (stamp + timedelta(minutes=1) - entry_time) >= timedelta(minutes=3)
                            and float(position["best_favorable_r"]) < 0.5
                        ):
                            reason = "NO_FOLLOW_THROUGH"
                        elif reason is None and (
                            config.setup == "A_bollinger_squeeze"
                            and (
                                float(feature["close"]) <= float(position["exit_level"])
                                if side == "CE"
                                else float(feature["close"]) >= float(position["exit_level"])
                            )
                        ):
                            reason = "BACK_INSIDE_RANGE"
                        elif reason is None and (
                            config.setup == "B_pivot_momentum"
                            and (
                                float(feature["close"]) <= float(position["exit_level"])
                                if side == "CE"
                                else float(feature["close"]) >= float(position["exit_level"])
                            )
                        ):
                            reason = "PIVOT_RECLAIM"
                        elif reason is None and (
                            config.setup == "C_pullback_continuation"
                            and feature["ema21"] is not None
                            and (
                                float(feature["close"]) < float(feature["ema21"])
                                if side == "CE"
                                else float(feature["close"]) > float(feature["ema21"])
                            )
                        ):
                            reason = "EMA21_REVERSAL"
                        elif reason is None and (
                            config.setup == "D_failed_breakout"
                            and (
                                float(feature["close"]) > float(position["stop"])
                                if side == "PE"
                                else float(feature["close"]) < float(position["stop"])
                            )
                        ):
                            reason = "FAILED_BREAKOUT_EXTREME"
                        elif reason is None and stamp + timedelta(minutes=1) >= entry_time + timedelta(minutes=config.hold_minutes):
                            reason = "TIME_EXIT"
                        if reason:
                            trigger = stamp + timedelta(minutes=1)
                            exit_row = _find_option_row(
                                store,
                                index=index,
                                symbol=str(position["selected"]["symbol"]),
                                session_date=session_date,
                                timestamp=trigger,
                                max_delay_minutes=1,
                            )
                            if exit_row is None:
                                position["missing_exit"] = True
                                rejects.append({
                                    "setup": config.setup,
                                    "configuration": config.config_id,
                                    "scope": scope,
                                    "index": index,
                                    "session_date": session_date.isoformat(),
                                    "signal_timestamp": str(position["signal_timestamp"]),
                                    "reject_reason": "missing_exit_option_price",
                                })
                            else:
                                pending_exit = (exit_row, reason)
                        else:
                            if (
                                config.breakeven_at_1r
                                and float(position["best_favorable_r"]) >= 1.0
                            ):
                                position["stop"] = (
                                    max(float(position["stop"]), spot_entry)
                                    if side == "CE"
                                    else min(float(position["stop"]), spot_entry)
                                )
                            if config.trailing_bars is not None:
                                entry_bar_i = int(position["entry_bar_i"])
                                prior_start = max(
                                    entry_bar_i + 1,
                                    bar_i - config.trailing_bars,
                                )
                                previous = day.features[prior_start:bar_i]
                                if len(previous) == config.trailing_bars:
                                    trail = (
                                        min(float(item["low"]) for item in previous)
                                        if side == "CE"
                                        else max(float(item["high"]) for item in previous)
                                    )
                                    position["stop"] = (
                                        max(float(position["stop"]), trail)
                                        if side == "CE"
                                        else min(float(position["stop"]), trail)
                                    )
            if position is not None:
                continue
            if skip_timestamp == stamp:
                continue
            candidates: list[tuple[str, DayData, int, tuple[str, float, float | None]]] = []
            for index, day in day_map.items():
                i = day_positions[index].get(stamp)
                if i is None:
                    continue
                signal = signals[index].get(i)
                if signal and ENTRY_START <= (stamp + timedelta(minutes=1)).time() <= ENTRY_END:
                    candidates.append((index, day, i, signal))
            for index, day, i, (side, stop, exit_level) in sorted(candidates):
                feature = day.features[i]
                selected_result = _select_contract(
                    store,
                    index=index,
                    side=side,
                    session_date=session_date,
                    signal_time=stamp,
                    spot_close=float(feature["close"]),
                    strike_selection=config.strike_selection,
                    min_premium=config.min_premium,
                    relative_volume=config.min_relative_volume,
                )
                if selected_result is None:
                    rejects.append({
                        "setup": config.setup,
                        "configuration": config.config_id,
                        "scope": scope,
                        "index": index,
                        "session_date": session_date.isoformat(),
                        "signal_timestamp": stamp.isoformat(sep=" "),
                        "reject_reason": "missing_contract_or_premium_liquidity_filter",
                    })
                    continue
                selected, strike = selected_result
                selected = dict(selected)
                selected["strike"] = strike
                confirmation_time = stamp + timedelta(minutes=1)
                entry_row = _find_option_row(
                    store,
                    index=index,
                    symbol=str(selected["symbol"]),
                    session_date=session_date,
                    timestamp=confirmation_time,
                    max_delay_minutes=1,
                )
                if entry_row is None:
                    rejects.append({
                        "setup": config.setup,
                        "configuration": config.config_id,
                        "scope": scope,
                        "index": index,
                        "session_date": session_date.isoformat(),
                        "signal_timestamp": stamp.isoformat(sep=" "),
                        "reject_reason": "missing_entry_option_price",
                    })
                    continue
                if float(entry_row["open"]) < config.min_premium:
                    rejects.append({
                        "setup": config.setup,
                        "configuration": config.config_id,
                        "scope": scope,
                        "index": index,
                        "session_date": session_date.isoformat(),
                        "signal_timestamp": stamp.isoformat(sep=" "),
                        "reject_reason": "entry_below_minimum_premium",
                    })
                    continue
                quantity = int(float(selected.get("lot_size") or 0)) * LOTS
                capital = (
                    _option_execution_price(
                        float(entry_row["open"]), config.slippage_rate, True,
                    ) * quantity
                    + option_order_charges(
                        index=index,
                        premium=_option_execution_price(
                            float(entry_row["open"]), config.slippage_rate, True,
                        ),
                        quantity=quantity,
                        is_buy=True,
                    )["total_charges_inr"]
                )
                if capital > equity_inr:
                    rejects.append({
                        "setup": config.setup,
                        "configuration": config.config_id,
                        "scope": scope,
                        "index": index,
                        "session_date": session_date.isoformat(),
                        "signal_timestamp": stamp.isoformat(sep=" "),
                        "reject_reason": "insufficient_available_equity",
                    })
                    continue
                spot_fill = next(
                    (
                        float(row["open"]) for row in day.bars
                        if row["timestamp"] == entry_row["timestamp"]
                    ),
                    float(feature["close"]),
                )
                risk = (
                    spot_fill - stop if side == "CE" else stop - spot_fill
                )
                atr_prior = feature["atr14_prior"]
                if risk <= 0:
                    reject_reason = "invalid_initial_risk"
                elif (
                    config.max_stop_atr is not None
                    and (atr_prior is None or risk > config.max_stop_atr * float(atr_prior))
                ):
                    reject_reason = "initial_stop_too_wide"
                else:
                    reject_reason = ""
                if reject_reason:
                    rejects.append({
                        "setup": config.setup,
                        "configuration": config.config_id,
                        "scope": scope,
                        "index": index,
                        "session_date": session_date.isoformat(),
                        "signal_timestamp": stamp.isoformat(sep=" "),
                        "reject_reason": reject_reason,
                    })
                    continue
                position = {
                    "index": index,
                    "signal_i": i,
                    "entry_bar_i": bisect_left(
                        day_times[index],
                        datetime.fromisoformat(entry_row["timestamp"]),
                    ),
                    "side": side,
                    "stop": stop,
                    "exit_level": exit_level,
                    "selected": selected,
                    "entry_row": entry_row,
                    "entry_spot": spot_fill,
                    "risk": risk,
                    "best_favorable_r": 0.0,
                    "signal_timestamp": stamp.isoformat(sep=" "),
                    "missing_exit": False,
                }
                break

        if position is not None:
            day = day_map[str(position["index"])]
            if day.complete and not position["missing_exit"]:
                exit_row = _find_option_row(
                    store,
                    index=str(position["index"]),
                    symbol=str(position["selected"]["symbol"]),
                    session_date=session_date,
                    timestamp=datetime.combine(session_date, SQUARE_OFF),
                    max_delay_minutes=5,
                )
                if exit_row is not None:
                    trade = _build_trade(
                        store, config, day, int(position["signal_i"]),
                        str(position["side"]), float(position["stop"]),
                        position["exit_level"], position["selected"],
                        position["entry_row"], float(position["entry_spot"]),
                        float(position["risk"]), exit_row, "SQUARE_OFF",
                    )
                    trade["scope"] = scope
                    trade["initial_capital_inr"] = capital_inr
                    trade["equity_at_entry_inr"] = equity_inr
                    equity_inr += float(trade["net_pnl_inr"])
                    trade["equity_after_exit_inr"] = equity_inr
                    trades.append(trade)
                else:
                    rejects.append({
                        "setup": config.setup,
                        "configuration": config.config_id,
                        "scope": scope,
                        "index": str(position["index"]),
                        "session_date": session_date.isoformat(),
                        "signal_timestamp": str(position["signal_timestamp"]),
                        "reject_reason": "missing_squareoff_option_price",
                    })
            else:
                marks.append({
                    "setup": config.setup,
                    "configuration": config.config_id,
                    "scope": scope,
                    "index": str(position["index"]),
                    "session_date": session_date.isoformat(),
                    "signal_timestamp": str(position["signal_timestamp"]),
                    "symbol": str(position["selected"]["symbol"]),
                    "mark_status": "partial_session_or_missing_exit",
                })
    return trades, marks, rejects


def _config_variants(setup: str) -> list[Config]:
    base = _base_config(setup)
    variants = [base]
    def add(label: str, **kwargs: object) -> None:
        variants.append(replace(base, config_id=label, **kwargs))

    for value in (3, 5, 10, 15):
        add(f"hold_{value}m", hold_minutes=value)
    for value in (1.0, 1.5, 2.0, 3.0):
        add(f"target_{value:g}R", target_r=value)
    for value in (1.2, 1.5, 2.0):
        add(f"atr_expansion_{value:g}", atr_expansion=value)
    for value in (0.55, 0.65, 0.70):
        add(f"body_{int(value * 100)}", body_ratio=value)
    if setup in (
        "A_bollinger_squeeze",
        "C_pullback_continuation",
        "D_failed_breakout",
    ):
        for value in (3, 5, 10):
            add(f"lookback_{value}", breakout_lookback=value)
    if setup in ("B_pivot_momentum", "C_pullback_continuation"):
        for value in (15, 20, 25):
            add(f"adx_{value}", adx_threshold=float(value))
    if setup == "C_pullback_continuation":
        add("supertrend_disabled", use_5m_supertrend=False)
    add("no_follow_through_on", no_follow_through=True)
    for value in (10.0, 30.0, 50.0):
        add(f"minimum_premium_{int(value)}", min_premium=value)
    for value in (1.5, 2.0):
        add(f"max_stop_{value:g}ATR", max_stop_atr=value)
    add("breakeven_1R", breakeven_at_1r=True)
    for value in (2, 3):
        add(f"trail_{value}_bars", trailing_bars=value)
    for value in (1.5, 2.0):
        add(f"relative_volume_{value:g}", min_relative_volume=value)
    return variants





def _event_return(
    store: ReplayStore,
    index: str,
    session_date: date,
    symbol: str,
    start_time: datetime,
    horizon: int,
    slippage: float,
    minimum_premium: float = 20.0,
) -> tuple[float, float, str, float] | None:
    entry = _find_option_row(
        store, index=index, symbol=symbol, session_date=session_date,
        timestamp=start_time + timedelta(minutes=1), max_delay_minutes=1,
    )
    if entry is None:
        return None
    entry_time = datetime.fromisoformat(entry["timestamp"])
    raw_entry = float(entry["open"])
    if raw_entry < minimum_premium:
        return None
    buy = _option_execution_price(raw_entry, slippage, True)
    series = store.option_series[(index, symbol, session_date)]
    times = store.option_times[(index, symbol, session_date)]
    start = bisect_left(times, entry_time)
    last = entry_time + timedelta(minutes=horizon - 1)
    window = []
    for row in series[start:]:
        stamp = datetime.fromisoformat(row["timestamp"])
        if stamp > last:
            break
        if not _valid_option_bar(
            row,
            require_volume=store.volume_reliable.get((index, symbol, session_date), False),
        ):
            return None
        window.append(row)
    if not window or datetime.fromisoformat(window[0]["timestamp"]) != entry_time:
        return None
    for left, right in zip(window, window[1:]):
        if datetime.fromisoformat(right["timestamp"]) - datetime.fromisoformat(left["timestamp"]) != timedelta(minutes=1):
            return None
    best = max(window, key=lambda row: float(row["close"]))
    sell = _option_execution_price(float(best["close"]), slippage, False)
    return sell / buy - 1, float(best["close"]) / raw_entry - 1, best["timestamp"], raw_entry


def _deduplicate_events(candidates: Sequence[Mapping[str, object]]) -> list[dict[str, object]]:
    groups: dict[tuple[str, str, str], list[Mapping[str, object]]] = defaultdict(list)
    for event in candidates:
        groups[(str(event["index"]), str(event["side"]), str(event["session_date"]))].append(event)
    output: list[dict[str, object]] = []
    for _, rows in groups.items():
        ordered = sorted(rows, key=lambda row: str(row["event_start"]))
        cluster: list[Mapping[str, object]] = []
        cluster_end: datetime | None = None
        for row in ordered:
            start = datetime.fromisoformat(str(row["event_start"]))
            if cluster and cluster_end is not None and start >= cluster_end:
                output.append(dict(max(
                    cluster,
                    key=lambda item: (
                        max(
                            float(item["max_net_return_5m_pct"]),
                            float(item["max_net_return_10m_pct"]),
                        ),
                        float(item["entry_premium"]),
                    ),
                )))
                cluster = []
                cluster_end = None
            if not cluster:
                cluster_end = start + timedelta(minutes=10)
            cluster.append(row)
        if cluster:
            output.append(dict(max(
                cluster,
                key=lambda item: (
                    max(
                        float(item["max_net_return_5m_pct"]),
                        float(item["max_net_return_10m_pct"]),
                    ),
                    float(item["entry_premium"]),
                ),
            )))
    return output


def _discover_events(
    store: ReplayStore,
) -> tuple[list[dict[str, object]], list[dict[str, object]], list[dict[str, object]]]:
    candidates: list[dict[str, object]] = []
    feature_times = {
        key: [feature["timestamp"] for feature in day.features]
        for key, day in store.days.items()
    }
    for (index, symbol, session_date), series in store.option_series.items():
        option_type = next((row.get("option_type") for row in series), "")
        if option_type not in ("CE", "PE"):
            continue
        times = store.option_times[(index, symbol, session_date)]
        reliable = store.volume_reliable.get((index, symbol, session_date), False)
        for i, row in enumerate(series):
            stamp = times[i]
            if not time(9, 20) <= stamp.time() <= time(14, 45):
                continue
            if not _valid_option_bar(row, require_volume=reliable):
                continue
            entry = _find_option_row(
                store, index=index, symbol=symbol, session_date=session_date,
                timestamp=stamp + timedelta(minutes=1), max_delay_minutes=1,
            )
            if entry is None or float(entry["open"]) < 10:
                continue
            day = store.days.get((index, session_date))
            if day is None:
                continue
            signal_i = bisect_left(feature_times[(index, session_date)], stamp)
            if signal_i >= len(day.features):
                continue
            eligible: dict[str, tuple[float, float, str]] = {}
            for horizon in (5, 10):
                outcome = _event_return(
                    store, index, session_date, symbol, stamp, horizon, 0.0025,
                    minimum_premium=10,
                )
                if outcome is None:
                    continue
                net_return, raw_return, max_time, _ = outcome
                eligible[f"net_return_{horizon}m"] = (
                    net_return, raw_return, max_time,
                )
                for threshold in EVENT_THRESHOLDS:
                    if net_return >= threshold:
                        key = f"{int(threshold * 100)}pct_{horizon}m"
                        eligible[key] = (net_return, raw_return, max_time)
            found = [
                key for key in eligible
                if key.endswith("5m") or key.endswith("10m")
            ]
            threshold_keys = [
                key for key in found
                if key in {
                    f"{int(threshold * 100)}pct_{horizon}m"
                    for threshold in EVENT_THRESHOLDS for horizon in (5, 10)
                }
            ]
            if not threshold_keys:
                continue
            feature = day.features[signal_i]
            option_lag_values: dict[str, object] = {}
            for lag in (1, 3, 5, 10):
                prior = series[i - lag] if i >= lag else None
                if (
                    prior is not None
                    and times[i] - times[i - lag] == timedelta(minutes=lag)
                ):
                    option_lag_values[f"option_premium_close_lag{lag}"] = prior["close"]
                    option_lag_values[f"option_volume_lag{lag}"] = prior.get("volume")
                else:
                    option_lag_values[f"option_premium_close_lag{lag}"] = None
                    option_lag_values[f"option_volume_lag{lag}"] = None
            candidates.append({
                "index": index,
                "side": option_type,
                "session_date": session_date.isoformat(),
                "period": "november_development" if session_date.month == 11 else "december_comparative",
                "symbol": symbol,
                "expiry": row.get("expiry", ""),
                "strike": row.get("strike", ""),
                "event_start": stamp.isoformat(sep=" "),
                "entry_timestamp": entry["timestamp"],
                "entry_premium": float(entry["open"]),
                "max_net_return_10m_pct": 100 * eligible.get("net_return_10m", (0.0,))[0],
                "max_net_return_5m_pct": 100 * eligible.get("net_return_5m", (0.0,))[0],
                "max_raw_return_10m_pct": 100 * eligible.get("net_return_10m", (0.0, 0.0))[1],
                "event_thresholds": ";".join(sorted(threshold_keys)),
                "event_time_10m": eligible.get("net_return_10m", (None, None, ""))[2],
                "underlying_close": feature["close"],
                "supertrend_direction": feature["supertrend_direction"],
                "supertrend_5m_direction": feature["supertrend_5m_direction"],
                "ema9": feature["ema9"],
                "ema21": feature["ema21"],
                "ema_separation_pct": (
                    (float(feature["ema9"]) - float(feature["ema21"]))
                    / float(feature["close"])
                    if feature["ema9"] is not None and feature["ema21"] is not None
                    else None
                ),
                "rsi14": feature["rsi14"],
                "adx14": feature["adx14"],
                "adx_slope3": feature["adx_slope3"],
                "bb_width": feature["bb_width"],
                "bb_expanding": feature["bb_expanding"],
                "atr14": feature["atr14"],
                "atr_expansion": feature["atr_expansion"],
                "body_ratio": feature["body_ratio"],
                "close_position": feature["close_position"],
                "roc3": feature["roc3"],
                "roc5": feature["roc5"],
                "previous_5bar_high": feature["previous_high"][5],
                "previous_5bar_low": feature["previous_low"][5],
                "previous_10bar_high": feature["previous_high"][10],
                "previous_10bar_low": feature["previous_low"][10],
                "distance_r1": feature["distance_r1"],
                "distance_s1": feature["distance_s1"],
                "orb_breakout": feature["orb_breakout"],
                "option_volume": entry.get("volume"),
                "option_relative_volume": _relative_volume(store, index, entry, session_date),
                "moneyness_spot_minus_strike": (
                    float(feature["close"]) - float(row["strike"])
                    if row.get("strike") else None
                ),
                "minutes_to_expiry": (
                    date.fromisoformat(row["expiry"][:10]) - session_date
                ).days if row.get("expiry") else None,
                "time_of_day": stamp.time().isoformat(),
                **{
                    f"{name}_lag{lag}": (
                        day.features[signal_i - lag].get(name)
                        if signal_i >= lag else None
                    )
                    for name in (
                        "supertrend_direction", "supertrend_5m_direction",
                        "ema9", "ema21", "rsi14",
                        "adx14", "adx_slope3", "bb_width", "atr14",
                        "atr_expansion", "body_ratio", "close_position",
                        "roc3", "roc5", "distance_r1", "distance_s1",
                    )
                    for lag in (1, 3, 5, 10)
                },
                **option_lag_values,
            })
    baseline_events = _deduplicate_events([
        row for row in candidates if float(row["entry_premium"]) >= 20
    ])
    sensitivity: list[dict[str, object]] = []
    for minimum in (10, 20, 30, 50):
        subset = _deduplicate_events([
            row for row in candidates
            if float(row["entry_premium"]) >= minimum
        ])
        for threshold in EVENT_THRESHOLDS:
            for horizon in (5, 10):
                label = f"{int(threshold * 100)}pct_{horizon}m"
                matched = [row for row in subset if label in str(row["event_thresholds"]).split(";")]
                sensitivity.append({
                    "minimum_entry_premium": minimum,
                    "label": label,
                    "deduplicated_event_count": len(matched),
                    "november_count": sum(row["period"] == "november_development" for row in matched),
                    "december_count": sum(row["period"] == "december_comparative" for row in matched),
                    "nifty_count": sum(row["index"] == "NIFTY" for row in matched),
                    "sensex_count": sum(row["index"] == "SENSEX" for row in matched),
                })
    return candidates, baseline_events, sensitivity


def _event_controls(
    store: ReplayStore,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    samples: list[dict[str, object]] = []
    failed_keys: set[tuple[str, date, str]] = set()
    for day in store.days.values():
        for i in day.failed_breakout_indices:
            failed_keys.add((day.index, day.session_date, day.features[i]["timestamp"].isoformat(sep=" ")))
    for (index, session_date), day in store.days.items():
        for i, feature in enumerate(day.features):
            stamp = feature["timestamp"]
            if not time(9, 20) <= stamp.time() <= time(14, 45):
                continue
            if i % 5:
                continue
            for side in ("CE", "PE"):
                selection = _select_contract(
                    store, index=index, side=side, session_date=session_date,
                    signal_time=stamp, spot_close=float(feature["close"]),
                    strike_selection="ATM", min_premium=20,
                )
                if selection is None:
                    continue
                row, _ = selection
                outcomes = {
                    horizon: _event_return(
                        store, index, session_date, row["symbol"], stamp,
                        horizon, 0.0025,
                    )
                    for horizon in (5, 10)
                }
                if outcomes[5] is None or outcomes[10] is None:
                    continue
                ret5 = outcomes[5][0]
                ret10 = outcomes[10][0]
                sample = {
                    "index": index,
                    "side": side,
                    "session_date": session_date.isoformat(),
                    "period": "november_development" if session_date.month == 11 else "december_comparative",
                    "timestamp": stamp.isoformat(sep=" "),
                    "symbol": row["symbol"],
                    "return_5m": ret5,
                    "return_10m": ret10,
                    "failed_breakout": (
                        index, session_date, stamp.isoformat(sep=" ")
                    ) in failed_keys,
                    "ema_aligned": (
                        feature["ema9"] is not None
                        and feature["ema21"] is not None
                        and (
                            float(feature["ema9"]) > float(feature["ema21"])
                            if side == "CE"
                            else float(feature["ema9"]) < float(feature["ema21"])
                        )
                    ),
                    "supertrend_aligned": feature["supertrend_5m_direction"] == (1 if side == "CE" else -1),
                    "adx_gt_20": feature["adx14"] is not None and float(feature["adx14"]) > 20,
                    "adx_rising": feature["adx_slope3"] is not None and float(feature["adx_slope3"]) > 0,
                    "bb_expanding": feature["bb_expanding"],
                    "atr_expansion_ge_1_5": feature["atr_expansion"] is not None and float(feature["atr_expansion"]) >= 1.5,
                    "body_ge_65": float(feature["body_ratio"]) >= 0.65,
                    "close_at_edge": (
                        float(feature["close_position"]) >= 0.8
                        if side == "CE"
                        else float(feature["close_position"]) <= 0.2
                    ) if feature["close_position"] is not None else False,
                    "roc3_aligned": (
                        feature["roc3"] is not None
                        and (float(feature["roc3"]) > 0 if side == "CE" else float(feature["roc3"]) < 0)
                    ),
                    "breakout_5": (
                        float(feature["close"]) > float(feature["previous_high"][5])
                        if side == "CE" and feature["previous_high"][5] is not None
                        else float(feature["close"]) < float(feature["previous_low"][5])
                        if feature["previous_low"][5] is not None else False
                    ),
                    "orb_breakout": feature["orb_breakout"],
                    "option_relative_volume": _relative_volume(store, index, row, session_date),
                }
                for threshold in EVENT_THRESHOLDS:
                    sample[f"event_{int(threshold * 100)}pct_5m"] = ret5 >= threshold
                    sample[f"event_{int(threshold * 100)}pct_10m"] = ret10 >= threshold
                samples.append(sample)

    predictors = (
        "ema_aligned", "supertrend_aligned", "adx_gt_20", "adx_rising",
        "bb_expanding", "atr_expansion_ge_1_5", "body_ge_65",
        "close_at_edge", "roc3_aligned", "breakout_5", "orb_breakout",
    )
    for row in samples:
        relative = row["option_relative_volume"]
        row["relative_volume_ge_1_5"] = relative is not None and float(relative) >= 1.5
        row["relative_volume_ge_2"] = relative is not None and float(relative) >= 2.0
    predictors += ("relative_volume_ge_1_5", "relative_volume_ge_2")
    comparisons: list[dict[str, object]] = []
    for index in ("NIFTY", "SENSEX", "COMBINED"):
        for side in ("CE", "PE", "ALL"):
            for period in (
                "november_development",
                "december_comparative",
                "ALL",
            ):
                group = [
                    row for row in samples
                    if (index == "COMBINED" or row["index"] == index)
                    and (side == "ALL" or row["side"] == side)
                    and (period == "ALL" or row["period"] == period)
                ]
                for label in (
                    "event_10pct_5m", "event_20pct_10m",
                    "event_30pct_10m", "event_50pct_10m",
                ):
                    labels = [bool(row[label]) for row in group]
                    positives = sum(labels)
                    for predictor in predictors:
                        predicted = [bool(row[predictor]) for row in group]
                        tp = sum(a and b for a, b in zip(predicted, labels))
                        fp = sum(a and not b for a, b in zip(predicted, labels))
                        fn = sum(not a and b for a, b in zip(predicted, labels))
                        tn = sum(not a and not b for a, b in zip(predicted, labels))
                        comparisons.append({
                            "index": index,
                            "side": side,
                            "period": period,
                            "label": label,
                            "feature": predictor,
                            "sample_count": len(group),
                            "positive_events": positives,
                            "feature_frequency_pct": round(100 * sum(predicted) / len(group), 2) if group else 0,
                            "precision_pct": round(100 * tp / (tp + fp), 2) if tp + fp else 0,
                            "recall_pct": round(100 * tp / (tp + fn), 2) if tp + fn else 0,
                            "false_positive_rate_pct": round(100 * fp / (fp + tn), 2) if fp + tn else 0,
                        })
    return samples, comparisons


def _coverage_rows(store: ReplayStore) -> list[dict[str, object]]:
    output: list[dict[str, object]] = []
    for session_date, (source_file, complete) in sorted(store.sessions.items()):
        for index in ("NIFTY", "SENSEX"):
            day = store.days.get((index, session_date))
            bars = day.bars if day else []
            observed = {
                datetime.fromisoformat(row["timestamp"])
                for row in bars
                if time(9, 15) <= datetime.fromisoformat(row["timestamp"]).time() <= time(15, 29)
            }
            expected = {
                datetime.combine(session_date, time(9, 15)) + timedelta(minutes=n)
                for n in range(375)
            }
            output.append({
                "session_date": session_date.isoformat(),
                "period": "november_development" if session_date.month == 11 else "december_comparative",
                "index": index,
                "source_file": source_file,
                "session_complete": complete,
                "one_minute_bars": len(bars),
                "missing_minutes_0915_1529": len(expected - observed),
                "status": "NO_INDEX_DATA" if not bars else ("COMPLETE" if complete else "PARTIAL"),
            })
    return output


def _group_summary(
    trades: Sequence[Mapping[str, object]],
    scope: str,
    config: Config,
    tested_days: Mapping[str, int],
) -> list[dict[str, object]]:
    output: list[dict[str, object]] = []
    dimensions = (
        ("index", ("NIFTY", "SENSEX")),
        ("side", ("CE", "PE")),
        ("period", ("november_development", "december_comparative")),
        ("expiry_type", ("expiry", "non_expiry")),
        ("time_bucket", ("before_10", "after_10")),
    )
    for dimension, values in dimensions:
        for value in values:
            subset = [
                row for row in trades
                if (
                    row["index"] == value if dimension == "index"
                    else row["side"] == value if dimension == "side"
                    else row["period"] == value if dimension == "period"
                    else ("expiry" if row["expiry_day"] else "non_expiry") == value
                    if dimension == "expiry_type"
                    else row["entry_time_bucket"] == value
                )
            ]
            metrics = _metric_rows(subset)
            day_count = tested_days.get(value, tested_days.get(scope, 1))
            output.append({
                "setup": config.setup,
                "configuration": config.config_id,
                "scope": scope,
                "group_type": dimension,
                "group_value": value,
                "tested_days": day_count,
                "trades_per_test_day": round(int(metrics["trades"]) / max(1, day_count), 4),
                **metrics,
            })
    return output


def _event_population_summary(
    samples: Sequence[Mapping[str, object]],
) -> list[dict[str, object]]:
    output: list[dict[str, object]] = []
    features = (
        "ema_aligned", "supertrend_aligned", "adx_gt_20", "adx_rising",
        "bb_expanding", "atr_expansion_ge_1_5", "body_ge_65",
        "close_at_edge", "roc3_aligned", "breakout_5", "orb_breakout",
        "relative_volume_ge_1_5", "relative_volume_ge_2",
    )
    for label in (
        "event_10pct_5m", "event_20pct_10m",
        "event_30pct_10m", "event_50pct_10m",
    ):
        categories = {
            "explosive": [
                row for row in samples if row[label]
            ],
            "failed_breakout": [
                row for row in samples if row["failed_breakout"] and not row[label]
            ],
            "ordinary": [
                row for row in samples if not row[label] and not row["failed_breakout"]
            ],
        }
        for category, rows in categories.items():
            for feature in features:
                frequency = sum(bool(row[feature]) for row in rows)
                output.append({
                    "label": label,
                    "population": category,
                    "feature": feature,
                    "sample_count": len(rows),
                    "feature_frequency_pct": round(
                        100 * frequency / len(rows), 2,
                    ) if rows else 0.0,
                })
    return output


def _config_record(config: Config) -> dict[str, object]:
    return {
        "setup": config.setup,
        "configuration": config.config_id,
        "hold_minutes": config.hold_minutes,
        "target_r": config.target_r,
        "atr_expansion": config.atr_expansion,
        "body_ratio": config.body_ratio,
        "breakout_lookback": config.breakout_lookback,
        "adx_threshold": config.adx_threshold,
        "use_5m_supertrend": config.use_5m_supertrend,
        "strike_selection": config.strike_selection,
        "minimum_option_premium": config.min_premium,
        "slippage_rate_per_side": config.slippage_rate,
        "maximum_stop_atr": config.max_stop_atr,
        "breakeven_at_1r": config.breakeven_at_1r,
        "trailing_bars": config.trailing_bars or "",
        "no_follow_through": config.no_follow_through,
        "minimum_relative_volume": config.min_relative_volume or "",
    }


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
    store = _build_store(data)
    raw_events, deduped_events, event_premium_sensitivity = _discover_events(store)
    control_samples, feature_metrics = _event_controls(store)
    population_summary = _event_population_summary(control_samples)
    coverage = _coverage_rows(store)

    setups = (
        "A_bollinger_squeeze",
        "B_pivot_momentum",
        "C_pullback_continuation",
        "D_failed_breakout",
    )
    summary: list[dict[str, object]] = []
    group_rows: list[dict[str, object]] = []
    trade_log: list[dict[str, object]] = []
    rejects: list[dict[str, object]] = []
    open_marks: list[dict[str, object]] = []
    configs_run: list[dict[str, object]] = []
    tested_days = {
        "november_development": sum(d.month == 11 for d in store.sessions),
        "december_comparative": sum(d.month == 12 for d in store.sessions),
        "before_10": len(store.sessions),
        "after_10": len(store.sessions),
        "expiry": len(store.sessions),
        "non_expiry": len(store.sessions),
        "NIFTY": len(store.sessions),
        "SENSEX": len(store.sessions),
    }

    def run_one(config: Config, scope: str, experiment_type: str) -> None:
        trades, marks, run_rejects = _run_backtest(
            store, config, scope, capital_inr,
        )
        for row in trades:
            row["experiment_type"] = experiment_type
        for row in run_rejects:
            row["experiment_type"] = experiment_type
        for row in marks:
            row["experiment_type"] = experiment_type
        metrics = _metric_rows(trades)
        summary.append({
            **_config_record(config),
            "scope": scope,
            "experiment_type": experiment_type,
            "tested_sessions": len(store.sessions),
            "trades_per_session": round(
                int(metrics["trades"]) / max(1, len(store.sessions)), 4,
            ),
            "rejected_signals": len(run_rejects),
            "open_positions": len(marks),
            **metrics,
        })
        if experiment_type == "baseline_matrix":
            group_rows.extend(_group_summary(trades, scope, config, tested_days))
        trade_log.extend(trades)
        rejects.extend(run_rejects)
        open_marks.extend(marks)
        configs_run.append({**_config_record(config), "scope": scope, "experiment_type": experiment_type})

    for setup in setups:
        base = _base_config(setup)
        for strike in STRIKES:
            for slip in SLIPPAGE_RATES:
                config = replace(
                    base,
                    strike_selection=strike,
                    slippage_rate=slip,
                    config_id="baseline",
                )
                for scope in ("NIFTY", "SENSEX", "COMBINED"):
                    run_one(config, scope, "baseline_matrix")

        for config in _config_variants(setup)[1:]:
            config = replace(
                config,
                strike_selection="ATM",
                slippage_rate=0.0025,
            )
            run_one(config, "COMBINED", "one_factor_sensitivity")

    reference = [{
        "strategy": "Kingmaker Phase 2 reference",
        "net_pnl_inr": 108164.10,
        "trades": 26,
        "profit_factor": 3.802,
        "max_drawdown_inr": 19938.78,
        "average_holding_minutes": 200.6,
        "note": "Reference only; different strategy, timeframe and execution rules.",
    }]
    assumptions = [
        {"assumption": "data", "value": "All available Nov-Dec 2026 one-minute index and option bars; partial sessions flagged and not force-closed."},
        {"assumption": "signal_and_fill", "value": "Signals use completed underlying 1-minute bars; contract selected from contemporaneous option chain; entry is next valid option open within one minute after confirmation."},
        {"assumption": "position_limits", "value": f"One open position per replay scope; {LOTS} lots; initial equity INR {capital_inr:.2f}, updated by realized net P&L; option debit plus entry fee must fit available equity."},
        {"assumption": "fees", "value": "Existing Zerodha fee schedule from strategy_variant_common applied per option order."},
        {"assumption": "slippage", "value": "Both entry and exit option prices receive adverse per-side slippage; baseline sensitivity uses 0%, 0.10%, 0.25%, 0.50%, 1.00%."},
        {"assumption": "liquidity", "value": "Positive OHLC required; if a contract-session has any positive volume, zero-volume bars are rejected as stale. No bid/ask data assumed."},
        {"assumption": "option_exit", "value": "Stop/target levels are underlying prices; trigger at completed index-bar close or OHLC threshold and fill at next available option open; same-bar stop and target assumes stop first."},
        {"assumption": "missing_exit", "value": "No forward-filled exit prices. Missing exits are listed in rejects/open_marks and excluded from realized trade metrics."},
        {"assumption": "event_labels", "value": "Explosive labels use next-minute executable option open and subsequent contiguous option closes; after 0.25% per-side slippage, minimum entry premium INR 20 for primary event list. Labels are outcomes only, never entry features."},
        {"assumption": "control_sampling", "value": "Ordinary and failed-breakout feature comparison samples ATM nearest-expiry options every fifth minute, minimum premium INR 20; predictor metrics are descriptive and not causal."},
        {"assumption": "session_timing", "value": "Completed 1-minute signal candles with close times 09:20 through 14:45 inclusive; 5-minute SuperTrend uses only completed groups."},
        {"assumption": "sensitivity", "value": "One parameter changed at a time around the setup baseline; sensitivity runs use COMBINED scope, ATM strike, 0.25% per-side slippage."},
        {"assumption": "validation", "value": "November and December are development/comparative data only; no out-of-sample claim."},
    ]
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        "summary": output_dir / "configuration_summary.csv",
        "groups": output_dir / "baseline_group_summary.csv",
        "trades": output_dir / "trade_log.csv",
        "rejections": output_dir / "rejections.csv",
        "open_marks": output_dir / "open_marks.csv",
        "coverage": output_dir / "coverage.csv",
        "event_candidates": output_dir / "explosive_event_candidates.csv",
        "events": output_dir / "explosive_events_deduplicated.csv",
        "event_sensitivity": output_dir / "event_premium_sensitivity.csv",
        "control_samples": output_dir / "event_control_samples.csv",
        "feature_metrics": output_dir / "event_feature_metrics.csv",
        "population_comparison": output_dir / "event_population_comparison.csv",
        "configurations": output_dir / "configurations.csv",
        "reference": output_dir / "phase2_reference.csv",
        "assumptions": output_dir / "assumptions.csv",
    }
    _write_csv(outputs["summary"], summary)
    _write_csv(outputs["groups"], group_rows)
    _write_csv(outputs["trades"], trade_log)
    _write_csv(outputs["rejections"], rejects)
    _write_csv(outputs["open_marks"], open_marks)
    _write_csv(outputs["coverage"], coverage)
    _write_csv(outputs["event_candidates"], raw_events)
    _write_csv(outputs["events"], deduped_events)
    _write_csv(outputs["event_sensitivity"], event_premium_sensitivity)
    _write_csv(outputs["control_samples"], control_samples)
    _write_csv(outputs["feature_metrics"], feature_metrics)
    _write_csv(outputs["population_comparison"], population_summary)
    _write_csv(outputs["configurations"], configs_run)
    _write_csv(outputs["reference"], reference)
    _write_csv(outputs["assumptions"], assumptions)
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run isolated Kingmaker Momentum Scalper event research."
    )
    parser.add_argument("--candle-dir", type=Path, default=DEFAULT_CANDLE_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--instrument-master",
        type=Path,
        default=DEFAULT_INSTRUMENT_MASTER,
    )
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
    for label, path in outputs.items():
        print(f"{label}: {path}")


if __name__ == "__main__":
    main()
