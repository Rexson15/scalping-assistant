"""Standalone paper-only research for historical NEWKING and option data."""

import argparse
import csv
import json
import math
import random
import statistics
from dataclasses import replace
from bisect import bisect_left
from collections import defaultdict
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Mapping, Sequence

import kingmaker_momentum_scalper as phase1
import kingmaker_momentum_scalper_phase2 as phase2
import newking
import newking_v2 as v2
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
V2_DIR = WORKSPACE / "data" / "newking_v2"
V1_DIR = WORKSPACE / "data" / "newking"
PULLBACK_DIR = WORKSPACE / "data" / "kingmaker_momentum_scalper_phase2"
EVENT_DIR = WORKSPACE / "data" / "kingmaker_momentum_scalper"
DEFAULT_OUTPUT_DIR = WORKSPACE / "data" / "newking_research"
EVENT_LABELS = (
    ("5pct_3m", 0.05, 3),
    ("10pct_5m", 0.10, 5),
    ("15pct_5m", 0.15, 5),
    ("20pct_10m", 0.20, 10),
    ("30pct_15m", 0.30, 15),
)
TIME_BINS = (
    ("09:15-09:30", time(9, 15), time(9, 30)),
    ("09:30-10:00", time(9, 30), time(10, 0)),
    ("10:00-10:30", time(10, 0), time(10, 30)),
    ("10:30-11:30", time(10, 30), time(11, 30)),
    ("11:30-12:30", time(11, 30), time(12, 30)),
    ("12:30-13:30", time(12, 30), time(13, 30)),
    ("13:30-14:30", time(13, 30), time(14, 30)),
    ("14:30-15:15", time(14, 30), time(15, 15)),
)
SLIPPAGE_RATES = (0.0025, 0.005, 0.01)
INITIAL_CAPITAL = 40_000.0
LOTS = 2
SQUARE_OFF = time(15, 20)
REPORT_VERSION = "2026-12-21"


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Required research input missing: {path}")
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
        if value is None or value == "":
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _stamp(value: object) -> datetime:
    return datetime.fromisoformat(str(value))


def _truth(value: object) -> bool:
    return value is True or str(value).strip().lower() in ("true", "1", "yes")


def _summarize(
    rows: Sequence[Mapping[str, object]],
    pnl_key: str = "net_pnl_inr",
) -> dict[str, object]:
    pnls = [
        float(value)
        for row in rows
        if (value := _float(row, pnl_key)) is not None
    ]
    winners = [value for value in pnls if value > 0]
    losers = [value for value in pnls if value < 0]
    gross_profit = sum(winners)
    gross_loss = abs(sum(losers))
    equity = 0.0
    peak = 0.0
    max_drawdown = 0.0
    for value in pnls:
        equity += value
        peak = max(peak, equity)
        max_drawdown = max(max_drawdown, peak - equity)
    return {
        "trades": len(pnls),
        "winning_trades": len(winners),
        "losing_trades": len(losers),
        "win_rate_pct": round(100 * len(winners) / len(pnls), 2) if pnls else 0,
        "net_pnl_inr": round(sum(pnls), 2),
        "profit_factor": round(gross_profit / gross_loss, 4) if gross_loss else 0,
        "average_net_pnl_inr": round(statistics.mean(pnls), 2) if pnls else 0,
        "average_winner_inr": round(statistics.mean(winners), 2) if winners else 0,
        "average_loser_inr": round(statistics.mean(losers), 2) if losers else 0,
        "max_drawdown_inr": round(max_drawdown, 2),
    }


def _wilson(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    if total <= 0:
        return 0.0, 0.0
    rate = successes / total
    denominator = 1 + z * z / total
    center = (rate + z * z / (2 * total)) / denominator
    margin = (
        z
        * math.sqrt(rate * (1 - rate) / total + z * z / (4 * total * total))
        / denominator
    )
    return max(0.0, center - margin), min(1.0, center + margin)


def _day_bootstrap_mean(
    rows: Sequence[Mapping[str, object]],
    *,
    pnl_key: str = "net_pnl_inr",
    iterations: int = 1500,
    seed: int = 20261221,
    session_dates: Sequence[str] = (),
) -> tuple[float | None, float | None, int]:
    daily: dict[str, float] = defaultdict(float)
    for row in rows:
        value = _float(row, pnl_key)
        day = str(row.get("session_date") or "")
        if value is not None and day:
            daily[day] += value
    values = [daily.get(day, 0.0) for day in session_dates] if session_dates else list(daily.values())
    if not values:
        return None, None, 0
    rng = random.Random(seed)
    means = [
        statistics.mean(rng.choices(values, k=len(values)))
        for _ in range(iterations)
    ]
    means.sort()
    return means[int(0.025 * (iterations - 1))], means[int(0.975 * (iterations - 1))], len(values)


def _read_inputs() -> dict[str, list[dict[str, str]]]:
    paths = {
        "filter_ablation": V2_DIR / "filter_ablation.csv",
        "configuration_summary": V2_DIR / "configuration_summary.csv",
        "existing_breakdowns": V2_DIR / "existing_newking_breakdowns.csv",
        "existing_diagnostics": V2_DIR / "existing_newking_trade_diagnostics.csv",
        "exit_comparison": V2_DIR / "exit_comparison.csv",
        "v2_trades": V2_DIR / "trade_log.csv",
        "indicator_snapshot": V2_DIR / "indicator_snapshot.csv",
        "rejected_signal": V2_DIR / "rejected_signal.csv",
        "time_of_day": V2_DIR / "time_of_day_analysis.csv",
        "v1_trades": V1_DIR / "trade_log.csv",
        "v1_signals": V1_DIR / "signal_log.csv",
        "pullback_trades": PULLBACK_DIR / "pullback_trade_log.csv",
        "pullback_summary": PULLBACK_DIR / "pullback_configuration_summary.csv",
        "pullback_verification": PULLBACK_DIR / "pullback_baseline_verification.csv",
        "legacy_deduplicated_events": EVENT_DIR / "explosive_events_deduplicated.csv",
        "legacy_event_counts": PULLBACK_DIR / "event_counts.csv",
    }
    return {name: _read_csv(path) for name, path in paths.items()}


def _indicator_status(snapshot: Mapping[str, object], side: str) -> dict[str, bool | None]:
    failed = set(str(snapshot.get("failed_conditions") or "").split("|"))
    try:
        confirmations = json.loads(str(snapshot.get("confirmations") or "{}"))
    except json.JSONDecodeError:
        confirmations = {}
    mandatory_names = (
        "ema_trend", "five_minute_supertrend", "vwap_or_ema20", "adx",
        "di_direction", "market_structure", "not_bollinger_compression",
        "directional_market",
    )
    result: dict[str, bool | None] = {
        name: name not in failed for name in mandatory_names
    }
    for name in (
        "rsi", "macd_histogram", "relative_volume", "atr_expansion",
        "roc_3", "directional_body",
    ):
        value = confirmations.get(name)
        result[name] = value if isinstance(value, bool) else None

    direction = 1 if side == "CE" else -1
    fast = _float(snapshot, "fast_ema")
    slow = _float(snapshot, "slow_ema")
    close = _float(snapshot, "close")
    roc = _float(snapshot, "roc_3")
    rsi = _float(snapshot, "rsi")
    result["ema21_50_aligned"] = (
        close > fast > slow if side == "CE" and fast is not None and slow is not None and close is not None
        else close < fast < slow if side == "PE" and fast is not None and slow is not None and close is not None
        else None
    )
    result["roc3_aligned"] = (
        roc > 0 if side == "CE" and roc is not None
        else roc < 0 if side == "PE" and roc is not None
        else None
    )
    result["rsi_directional"] = (
        rsi > 50 if side == "CE" and rsi is not None
        else rsi < 50 if side == "PE" and rsi is not None
        else None
    )
    result["direction"] = direction > 0
    return result


def _filter_research(
    inputs: Mapping[str, Sequence[Mapping[str, str]]],
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    snapshots = {
        (
            row["index"],
            row["session_date"],
            row["timestamp"],
            row["side"],
        ): row
        for row in inputs["indicator_snapshot"]
    }
    summaries = {
        row["scenario"]: row for row in inputs["configuration_summary"]
    }
    base = summaries.get("combined_A_hold_10m", {})
    base_net = _float(base, "net_pnl_inr") or 0.0
    base_trades = int(_float(base, "trades") or 0)
    ablation_rows: list[dict[str, object]] = []
    performance_rows: list[dict[str, object]] = []
    mappings = {
        "ema_trend": ("ablation_drop_ema_trend", "ema_trend"),
        "five_minute_supertrend": (
            "ablation_drop_five_minute_supertrend",
            "five_minute_supertrend",
        ),
        "vwap_or_ema20": ("ablation_drop_vwap_or_ema20", "vwap_or_ema20"),
        "adx": ("ablation_drop_adx", "adx"),
        "di_direction": ("ablation_drop_di_direction", "di_direction"),
        "market_structure": (
            "ablation_drop_market_structure",
            "market_structure",
        ),
        "not_bollinger_compression": (
            "ablation_drop_not_bollinger_compression",
            "not_bollinger_compression",
        ),
        "directional_market": (
            "ablation_drop_directional_market",
            "directional_market",
        ),
    }
    for name, (scenario, _) in mappings.items():
        row = summaries.get(scenario, {})
        net = _float(row, "net_pnl_inr") or 0.0
        trades = int(_float(row, "trades") or 0)
        delta = net - base_net
        ablation_rows.append({
            "filter": name,
            "scenario_without_filter": scenario,
            "baseline_trades": base_trades,
            "ablation_trades": trades,
            "trade_delta": trades - base_trades,
            "baseline_net_pnl_inr": round(base_net, 2),
            "ablation_net_pnl_inr": round(net, 2),
            "net_delta_vs_baseline_inr": round(delta, 2),
            "ablation_profit_factor": _float(row, "profit_factor"),
            "ablation_win_rate_pct": _float(row, "win_rate_pct"),
            "interpretation": (
                "removal improved this in-sample result"
                if delta > 0.01
                else "removal reduced this in-sample result"
                if delta < -0.01
                else "no measured change in this sample"
            ),
        })

    v2_trades = [
        row for row in inputs["v2_trades"]
        if row.get("scenario") == "combined_A_hold_10m"
    ]
    for name, (scenario, condition) in mappings.items():
        scenario_trades = [
            row for row in inputs["v2_trades"]
            if row.get("scenario") == scenario
        ]
        if not scenario_trades:
            scenario_trades = v2_trades
        _condition_performance(
            scenario_trades, snapshots, condition, name, scenario,
            performance_rows,
        )

    for name in (
        "rsi", "macd_histogram", "relative_volume", "atr_expansion", "roc_3",
        "directional_body", "ema21_50_aligned", "roc3_aligned",
        "rsi_directional",
    ):
        _condition_performance(
            v2_trades, snapshots, name, name, "combined_A_hold_10m",
            performance_rows,
        )

    return ablation_rows, performance_rows


def _condition_performance(
    trades: Sequence[Mapping[str, object]],
    snapshots: Mapping[tuple[str, str, str, str], Mapping[str, object]],
    condition: str,
    label: str,
    source_scenario: str,
    output: list[dict[str, object]],
) -> None:
    groups: dict[str, list[Mapping[str, object]]] = defaultdict(list)
    for trade in trades:
        key = (
            str(trade.get("index")),
            str(trade.get("session_date")),
            str(trade.get("signal_timestamp")),
            str(trade.get("side")),
        )
        snapshot = snapshots.get(key)
        if snapshot is None:
            continue
        status = _indicator_status(snapshot, str(trade.get("side"))).get(condition)
        groups["condition_true" if status is True else "condition_false" if status is False else "unavailable"].append(trade)
    for status in ("condition_true", "condition_false", "unavailable"):
        subset = groups[status]
        if not subset:
            continue
        metrics = _summarize(subset)
        output.append({
            "indicator_condition": label,
            "condition_status": status,
            "source_scenario": source_scenario,
            **metrics,
        })


def _legacy_event_reproduction(
    inputs: Mapping[str, Sequence[Mapping[str, str]]],
) -> list[dict[str, object]]:
    events = inputs["legacy_deduplicated_events"]
    old_counts = inputs["legacy_event_counts"]
    labels = sorted({
        label
        for row in events
        for label in str(row.get("event_thresholds") or "").split(";")
        if label
    })
    output: list[dict[str, object]] = []
    for label in labels:
        output.append({
            "source": "preserved_phase1_underlying_deduplicated",
            "label": label,
            "event_count": sum(
                label in str(row.get("event_thresholds") or "").split(";")
                for row in events
            ),
            "preserved_source": "explosive_events_deduplicated.csv",
        })
    for row in old_counts:
        if (
            row.get("index") == "ALL"
            and row.get("side") == "ALL"
            and row.get("period") == "ALL"
        ):
            output.append({
                "source": "preserved_phase2_event_count",
                "event_unit": row.get("event_unit"),
                "label": row.get("label"),
                "event_count": row.get("event_count"),
                "preserved_source": "event_counts.csv",
            })
    return output


def _event_features(
    index: str,
    side: str,
    session_date: date,
    feature_index: int,
    phase_day: phase1.DayData,
    option_rows: Sequence[Mapping[str, str]],
    option_times: Sequence[datetime],
    option_index: int,
    v2_by_timestamp: Mapping[datetime, Mapping[str, object]],
    spot: float,
    strike: float,
    expiry: date,
    moneyness: str,
    prior_day_high: float | None,
    prior_day_low: float | None,
) -> dict[str, object]:
    f = phase_day.features[feature_index]
    timestamp = f["timestamp"]
    tech = v2_by_timestamp.get(timestamp, {})
    option = option_rows[option_index]
    candle_range = float(f["high"]) - float(f["low"])
    body = abs(float(f["close"]) - float(f["open"]))
    upper_wick = float(f["high"]) - max(float(f["open"]), float(f["close"]))
    lower_wick = min(float(f["open"]), float(f["close"])) - float(f["low"])
    prior_intraday = phase_day.features[:feature_index + 1]
    intraday_high = max(float(row["high"]) for row in prior_intraday)
    intraday_low = min(float(row["low"]) for row in prior_intraday)
    prior_5 = phase_day.features[max(0, feature_index - 5):feature_index]
    opening_range = [
        row for row in phase_day.features[:feature_index]
        if time(9, 15) <= row["timestamp"].time() < time(9, 30)
    ]
    opening_range_complete = (
        len(opening_range) == 15
        and opening_range[0]["timestamp"].time() == time(9, 15)
        and opening_range[-1]["timestamp"].time() == time(9, 29)
        and all(
            opening_range[i]["timestamp"] - opening_range[i - 1]["timestamp"]
            == timedelta(minutes=1)
            for i in range(1, len(opening_range))
        )
    )
    close = float(f["close"])
    prior_tech_1m = v2_by_timestamp.get(timestamp - timedelta(minutes=1), {})

    def at_lag(lag: int) -> tuple[Mapping[str, object] | None, Mapping[str, object] | None]:
        i = feature_index - lag
        if i < 0 or phase_day.features[i]["timestamp"] != timestamp - timedelta(minutes=lag):
            return None, None
        prior = phase_day.features[i]
        prior_tech = v2_by_timestamp.get(prior["timestamp"], {})
        return prior, prior_tech

    def roc_at(position: int, lag: int) -> float | None:
        prior_position = position - lag
        if prior_position < 0:
            return None
        current_row = phase_day.features[position]
        prior_row = phase_day.features[prior_position]
        if current_row["timestamp"] - prior_row["timestamp"] != timedelta(minutes=lag):
            return None
        prior_close = float(prior_row["close"])
        return (
            float(current_row["close"]) / prior_close - 1
            if prior_close else None
        )

    prior_feature_1m, _ = at_lag(1)

    result: dict[str, object] = {
        "index": index,
        "side": side,
        "session_date": session_date.isoformat(),
        "feature_timestamp": timestamp.isoformat(sep=" "),
        "moneyness": moneyness,
        "spot_minus_strike": spot - strike,
        "days_to_expiry": (expiry - session_date).days,
        "time_of_day": timestamp.time().isoformat(),
        "underlying_close": close,
        "ema9": f.get("ema9"),
        "ema21": f.get("ema21"),
        "ema50": tech.get("slow_ema"),
        "ema9_slope_1m_pct": _pct_change(
            _float({"value": f.get("ema9")}, "value"),
            _float({"value": prior_feature_1m.get("ema9")}, "value") if prior_feature_1m else None,
        ),
        "ema21_slope_1m_pct": _pct_change(
            _float({"value": f.get("ema21")}, "value"),
            _float({"value": prior_feature_1m.get("ema21")}, "value") if prior_feature_1m else None,
        ),
        "ema50_slope_1m_pct": _pct_change(
            _float(tech, "slow_ema"), _float(prior_tech_1m, "slow_ema")
        ),
        "ema9_21_separation_pct": (
            (float(f["ema9"]) - float(f["ema21"])) / close
            if f.get("ema9") is not None and f.get("ema21") is not None and close else None
        ),
        "ema21_50_separation_atr": (
            (float(f["ema21"]) - float(tech["slow_ema"])) / float(tech["atr"])
            if f.get("ema21") is not None and tech.get("slow_ema") is not None
            and tech.get("atr") not in (None, 0) else None
        ),
        "rsi14": f.get("rsi14"),
        "macd_histogram": tech.get("macd_histogram"),
        "adx14": tech.get("adx"),
        "plus_di": tech.get("plus_di"),
        "minus_di": tech.get("minus_di"),
        "atr14": f.get("atr14"),
        "atr_expansion": tech.get("atr_expansion"),
        "candle_range_atr_expansion": f.get("atr_expansion"),
        "bollinger_bandwidth": f.get("bb_width"),
        "bollinger_compression": f.get("bb_squeeze_now"),
        "vwap_distance_pct": (
            (close - float(tech["mean_line"])) / float(tech["mean_line"])
            if tech.get("mean_line_source") == "VWAP"
            and tech.get("mean_line") not in (None, 0) else None
        ),
        "vwap_source": tech.get("mean_line_source"),
        "index_relative_volume": tech.get("relative_volume"),
        "roc1": roc_at(feature_index, 1),
        "roc3": roc_at(feature_index, 3),
        "roc5": roc_at(feature_index, 5),
        "supertrend_direction": f.get("supertrend_direction"),
        "supertrend_5m_direction": f.get("supertrend_5m_direction"),
        "market_structure_direction": tech.get("structure_direction"),
        "previous_high_1": phase_day.features[feature_index - 1]["high"] if feature_index >= 1 else None,
        "previous_low_1": phase_day.features[feature_index - 1]["low"] if feature_index >= 1 else None,
        "previous_high_3": f["previous_high"].get(3),
        "previous_low_3": f["previous_low"].get(3),
        "previous_5bar_high": f["previous_high"].get(5),
        "previous_5bar_low": f["previous_low"].get(5),
        "previous_10bar_high": f["previous_high"].get(10),
        "previous_10bar_low": f["previous_low"].get(10),
        "candle_body_pct": body / candle_range if candle_range else None,
        "close_position": f.get("close_position"),
        "upper_wick_pct": upper_wick / candle_range if candle_range else None,
        "lower_wick_pct": lower_wick / candle_range if candle_range else None,
        "underlying_intraday_high": intraday_high,
        "underlying_intraday_low": intraday_low,
        "distance_from_intraday_high_pct": (close - intraday_high) / close if close else None,
        "distance_from_intraday_low_pct": (close - intraday_low) / close if close else None,
        "previous_day_high": prior_day_high,
        "previous_day_low": prior_day_low,
        "distance_from_previous_day_high_pct": (close - prior_day_high) / close if prior_day_high and close else None,
        "distance_from_previous_day_low_pct": (close - prior_day_low) / close if prior_day_low and close else None,
        "option_premium_close": float(option["close"]),
        "option_volume": _float(option, "volume"),
        "opening_range_high": max(
            (float(row["high"]) for row in opening_range), default=None
        ),
        "opening_range_low": min(
            (float(row["low"]) for row in opening_range), default=None
        ),
        "opening_range_breakout_directional": (
            close > max(float(row["high"]) for row in opening_range)
            if side == "CE" and opening_range_complete
            else close < min(float(row["low"]) for row in opening_range)
            if side == "PE" and opening_range_complete else None
        ),
        "pivot_r1": phase_day.pivot_r1,
        "pivot_s1": phase_day.pivot_s1,
        "distance_from_r1_atr": (
            (close - phase_day.pivot_r1) / float(f["atr14"])
            if phase_day.pivot_r1 is not None and f.get("atr14") else None
        ),
        "distance_from_s1_atr": (
            (close - phase_day.pivot_s1) / float(f["atr14"])
            if phase_day.pivot_s1 is not None and f.get("atr14") else None
        ),
        "pullback_depth_atr": (
            (max(float(row["high"]) for row in prior_5) - close) / float(f["atr14"])
            if side == "CE" and prior_5 and f.get("atr14")
            else (close - min(float(row["low"]) for row in prior_5)) / float(f["atr14"])
            if side == "PE" and prior_5 and f.get("atr14")
            else None
        ),
    }
    volumes = [
        _float(option_rows[j], "volume")
        for j in range(max(0, option_index - 20), option_index)
    ]
    valid_volumes = [value for value in volumes if value is not None and value > 0]
    current_volume = _float(option, "volume")
    prior20_start = option_index - 20
    continuous_volume = (
        prior20_start >= 0
        and len(valid_volumes) == 20
        and option_times[option_index] - option_times[prior20_start]
        == timedelta(minutes=20)
    )
    result["option_relative_volume_20"] = (
        current_volume / statistics.mean(valid_volumes)
        if current_volume and continuous_volume else None
    )
    for lag in (1, 3, 5, 10):
        prior, prior_tech = at_lag(lag)
        prior_tech = prior_tech or {}
        result[f"lag{lag}_timestamp"] = (
            prior["timestamp"].isoformat(sep=" ") if prior is not None else ""
        )
        for field, key in (
            ("ema9", "ema9"), ("ema21", "ema21"), ("rsi14", "rsi14"),
            ("adx14", "adx"), ("plus_di", "plus_di"), ("minus_di", "minus_di"),
            ("atr14", "atr14"), ("bollinger_bandwidth", "bb_width"),
            ("roc3", "roc3"), ("roc5", "roc5"),
        ):
            result[f"{field}_lag{lag}"] = (
                prior.get(key) if prior is not None else None
            )
        result[f"macd_histogram_lag{lag}"] = prior_tech.get("macd_histogram")
        result[f"ema50_lag{lag}"] = prior_tech.get("slow_ema")
        result[f"supertrend_5m_direction_lag{lag}"] = (
            prior.get("supertrend_5m_direction") if prior is not None else None
        )
        for ema_name, current_value, prior_value in (
            ("ema9", f.get("ema9"), prior.get("ema9") if prior else None),
            ("ema21", f.get("ema21"), prior.get("ema21") if prior else None),
            ("ema50", tech.get("slow_ema"), prior_tech.get("slow_ema")),
        ):
            result[f"{ema_name}_slope_{lag}m_pct"] = _pct_change(
                _float({"value": current_value}, "value"),
                _float({"value": prior_value}, "value"),
            )
        result[f"rsi_change_lag{lag}"] = (
            float(f["rsi14"]) - float(prior["rsi14"])
            if prior is not None and f.get("rsi14") is not None
            and prior.get("rsi14") is not None else None
        )
        result[f"macd_histogram_change_lag{lag}"] = (
            float(tech["macd_histogram"]) - float(prior_tech["macd_histogram"])
            if tech.get("macd_histogram") is not None
            and prior_tech.get("macd_histogram") is not None else None
        )
        result[f"adx_change_{lag}"] = (
            float(tech["adx"]) - float(prior_tech["adx"])
            if tech.get("adx") is not None and prior_tech.get("adx") is not None
            else None
        )
        for roc_length in (1, 3, 5):
            result[f"roc{roc_length}_lag{lag}"] = (
                roc_at(feature_index - lag, roc_length)
                if prior is not None and feature_index - lag >= 0 else None
            )
        option_prior_index = option_index - lag
        has_option_lag = (
            option_prior_index >= 0
            and option_times[option_prior_index] == option_times[option_index] - timedelta(minutes=lag)
        )
        prior_option = option_rows[option_prior_index] if has_option_lag else None
        result[f"option_premium_close_lag{lag}"] = (
            _float(prior_option, "close") if prior_option else None
        )
        result[f"option_volume_lag{lag}"] = (
            _float(prior_option, "volume") if prior_option else None
        )
        result[f"option_premium_change_{lag}m_pct"] = _pct_change(
            _float(option, "close"),
            _float(prior_option, "close") if prior_option else None,
        )
        result[f"option_volume_change_{lag}m"] = (
            current_volume - _float(prior_option, "volume")
            if current_volume is not None and prior_option is not None
            and _float(prior_option, "volume") is not None else None
        )
    if (
        option_index > 0
        and option_times[option_index - 1]
        == option_times[option_index] - timedelta(minutes=1)
    ):
        prior_option_1m = option_rows[option_index - 1]
        current_premium_change = _pct_change(
            _float(option, "close"), _float(prior_option_1m, "close")
        )
        prior_volume = _float(prior_option_1m, "volume")
        current_volume_change = (
            current_volume - prior_volume
            if current_volume is not None and prior_volume is not None
            else None
        )
        result["option_premium_change_1m_pct"] = (
            100 * current_premium_change if current_premium_change is not None else None
        )
        result["option_volume_change_1m"] = current_volume_change
        if (
            option_index >= 2
            and option_times[option_index - 2]
            == option_times[option_index] - timedelta(minutes=2)
        ):
            prior_option_2m = option_rows[option_index - 2]
            prior_premium_change = _pct_change(
                _float(prior_option_1m, "close"),
                _float(prior_option_2m, "close"),
            )
            prior_volume_2m = _float(prior_option_2m, "volume")
            prior_volume_change = (
                prior_volume - prior_volume_2m
                if prior_volume is not None and prior_volume_2m is not None
                else None
            )
            result["option_premium_acceleration_1m"] = (
                (current_premium_change - prior_premium_change) * 100
                if current_premium_change is not None and prior_premium_change is not None
                else None
            )
            result["option_volume_acceleration_1m"] = (
                current_volume_change - prior_volume_change
                if current_volume_change is not None and prior_volume_change is not None
                else None
            )
        else:
            result["option_premium_acceleration_1m"] = None
            result["option_volume_acceleration_1m"] = None
    else:
        result["option_premium_change_1m_pct"] = None
        result["option_volume_change_1m"] = None
        result["option_premium_acceleration_1m"] = None
        result["option_volume_acceleration_1m"] = None
    for lag in (1, 3, 5, 10):
        prior, _ = at_lag(lag)
        result[f"underlying_roc_lag{lag}"] = (
            roc_at(feature_index - lag, 1)
            if prior is not None else None
        )
    current_roc1 = roc_at(feature_index, 1)
    prior_roc1 = roc_at(feature_index - 1, 1) if prior_feature_1m else None
    result["underlying_roc1_acceleration"] = (
        current_roc1 - prior_roc1
        if current_roc1 is not None and prior_roc1 is not None else None
    )
    result["previous_candle_high"] = result["previous_high_1"]
    result["previous_candle_low"] = result["previous_low_1"]
    return result


def _pct_change(current: float | None, prior: float | None) -> float | None:
    return current / prior - 1 if current is not None and prior not in (None, 0) else None


def _index_roc(
    rows: Sequence[Mapping[str, object]],
    index: int,
    lag: int,
) -> float | None:
    if index < lag:
        return None
    current = _float(rows[index], "close")
    prior = _float(rows[index - lag], "close")
    return _pct_change(current, prior)


def _event_condition_flags(row: Mapping[str, object], side: str) -> dict[str, bool | None]:
    bullish = side == "CE"
    direction = 1 if bullish else -1
    premium_acceleration = _float(row, "option_premium_acceleration_1m")
    volume_acceleration = _float(row, "option_volume_acceleration_1m")
    underlying_acceleration = _float(row, "underlying_roc1_acceleration")
    pullback_depth = _float(row, "pullback_depth_atr")
    days_to_expiry = _float(row, "days_to_expiry")
    pivot_distances = [
        abs(value) for value in (
            _float(row, "distance_from_r1_atr"),
            _float(row, "distance_from_s1_atr"),
        ) if value is not None
    ]
    try:
        feature_time = time.fromisoformat(str(row["time_of_day"]))
    except (KeyError, ValueError):
        feature_time = None
    ema9, ema21, ema50 = (
        _float(row, "ema9"), _float(row, "ema21"), _float(row, "ema50")
    )
    close = _float(row, "underlying_close")
    rsi = _float(row, "rsi14")
    macd = _float(row, "macd_histogram")
    adx = _float(row, "adx14")
    plus_di, minus_di = _float(row, "plus_di"), _float(row, "minus_di")
    roc1, roc3, roc5 = (
        _float(row, "roc1"), _float(row, "roc3"), _float(row, "roc5")
    )
    close_position = _float(row, "close_position")
    body = _float(row, "candle_body_pct")
    structure = _float(row, "market_structure_direction")
    atr_expansion = _float(row, "atr_expansion")
    bandwidth = _float(row, "bollinger_bandwidth")
    prior_bandwidth = _float(row, "bollinger_bandwidth_lag1")
    vwap_distance = _float(row, "vwap_distance_pct")
    volume_ratio = _float(row, "option_relative_volume_20")

    def aligned(value: float | None) -> bool | None:
        return value is not None and (value > 0 if bullish else value < 0)

    result: dict[str, bool | None] = {
        "ema9_21_aligned": (
            ema9 > ema21 if bullish and ema9 is not None and ema21 is not None
            else ema9 < ema21 if not bullish and ema9 is not None and ema21 is not None
            else None
        ),
        "ema21_50_aligned": (
            ema21 > ema50 if bullish and ema21 is not None and ema50 is not None
            else ema21 < ema50 if not bullish and ema21 is not None and ema50 is not None
            else None
        ),
        "rsi_directional": aligned(rsi - 50 if rsi is not None else None),
        "rsi_rising_directionally": aligned(_float(row, "rsi_change_lag3")),
        "macd_histogram_directional": aligned(macd),
        "macd_histogram_rising_directionally": aligned(_float(row, "macd_histogram_change_lag3")),
        "adx_gt_20": adx is not None and adx > 20,
        "adx_rising": (
            _float(row, "adx14") is not None
            and _float(row, "adx14_lag3") is not None
            and float(row["adx14"]) > float(row["adx14_lag3"])
        ),
        "di_directional": (
            plus_di > minus_di if bullish and plus_di is not None and minus_di is not None
            else minus_di > plus_di if not bullish and plus_di is not None and minus_di is not None
            else None
        ),
        "atr_expansion_ge_1_1": atr_expansion is not None and atr_expansion >= 1.1,
        "bollinger_expanding": (
            bandwidth > prior_bandwidth
            if bandwidth is not None and prior_bandwidth is not None else None
        ),
        "not_bollinger_compressed": (
            not _truth(row.get("bollinger_compression"))
            if row.get("bollinger_compression") not in (None, "") else None
        ),
        "vwap_directional": (
            vwap_distance > 0 if bullish and vwap_distance is not None
            else vwap_distance < 0 if not bullish and vwap_distance is not None
            else None
        ),
        "option_relative_volume_ge_1_5": (
            volume_ratio >= 1.5 if volume_ratio is not None else None
        ),
        "roc1_directional": aligned(roc1),
        "roc3_directional": aligned(roc3),
        "roc5_directional": aligned(roc5),
        "directional_body_ge_0_55": (
            body is not None and body >= 0.55 and close_position is not None
            and (close_position >= 0.55 if bullish else close_position <= 0.45)
        ),
        "close_near_directional_edge": (
            close_position >= 0.8 if bullish and close_position is not None
            else close_position <= 0.2 if not bullish and close_position is not None
            else None
        ),
        "structure_directional": structure == direction if structure is not None else None,
        "breakout_3_directional": (
            close > _float(row, "previous_high_3") if bullish and close is not None and _float(row, "previous_high_3") is not None
            else close < _float(row, "previous_low_3") if not bullish and close is not None and _float(row, "previous_low_3") is not None
            else None
        ),
        "breakout_5_directional": (
            close > _float(row, "previous_5bar_high") if bullish and close is not None and _float(row, "previous_5bar_high") is not None
            else close < _float(row, "previous_5bar_low") if not bullish and close is not None and _float(row, "previous_5bar_low") is not None
            else None
        ),
        "breakout_10_directional": (
            close > _float(row, "previous_10bar_high") if bullish and close is not None and _float(row, "previous_10bar_high") is not None
            else close < _float(row, "previous_10bar_low") if not bullish and close is not None and _float(row, "previous_10bar_low") is not None
            else None
        ),
        "opening_range_breakout_directional": (
            _truth(row.get("opening_range_breakout_directional"))
            if row.get("opening_range_breakout_directional") not in (None, "")
            else None
        ),
        "option_premium_accelerating": (
            premium_acceleration > 0 if premium_acceleration is not None else None
        ),
        "option_volume_accelerating": (
            volume_acceleration is not None and volume_acceleration > 0
            if volume_acceleration is not None else None
        ),
        "underlying_acceleration_directional": (
            underlying_acceleration * direction > 0
            if underlying_acceleration is not None else None
        ),
        "pullback_depth_le_0_5_atr": (
            0 <= pullback_depth <= 0.5 if pullback_depth is not None else None
        ),
        "pullback_depth_le_1_atr": (
            0 <= pullback_depth <= 1.0 if pullback_depth is not None else None
        ),
        "near_pivot_within_0_25_atr": (
            min(pivot_distances) <= 0.25 if pivot_distances else None
        ),
        "expiry_within_1d": (
            days_to_expiry <= 1 if days_to_expiry is not None else None
        ),
        "expiry_2_7d": (
            2 <= days_to_expiry <= 7 if days_to_expiry is not None else None
        ),
        "before_10am": (
            feature_time < time(10, 0) if feature_time is not None else None
        ),
        "after_1430": (
            feature_time >= time(14, 30) if feature_time is not None else None
        ),
    }
    return result


def _event_outcome(
    rows: Sequence[Mapping[str, str]],
    times: Sequence[datetime],
    entry_index: int,
    horizon: int,
    slippage: float = 0.0025,
) -> tuple[float, float, str] | None:
    if entry_index + horizon > len(rows):
        return None
    window = rows[entry_index:entry_index + horizon]
    start = times[entry_index]
    if start + timedelta(minutes=horizon - 1) > datetime.combine(start.date(), time(15, 15)):
        return None
    if len(window) != horizon:
        return None
    for offset, row in enumerate(window):
        if (
            times[entry_index + offset] != start + timedelta(minutes=offset)
            or not phase1._valid_option_bar(row, require_volume=True)
        ):
            return None
    raw_entry = float(window[0]["open"])
    best = max(window, key=lambda row: float(row["close"]))
    best_close = float(best["close"])
    buy_fill = raw_entry * (1 + slippage)
    sell_fill = best_close * (1 - slippage)
    return (
        sell_fill / buy_fill - 1,
        best_close / raw_entry - 1,
        str(best["timestamp"]),
    )


def _moneyness_specs(side: str) -> tuple[tuple[str, int], ...]:
    if side == "CE":
        return (
            ("ATM", 0), ("one_step_ITM", -1),
            ("one_step_OTM", 1), ("two_step_OTM", 2),
        )
    return (
        ("ATM", 0), ("one_step_ITM", 1),
        ("one_step_OTM", -1), ("two_step_OTM", -2),
    )


def _prior_day_levels(
    data: ReplayData,
    sessions: Mapping[date, tuple[str, bool]],
) -> dict[tuple[str, date], tuple[float | None, float | None]]:
    complete_dates = sorted(
        day for day, (_, complete) in sessions.items() if complete
    )
    result: dict[tuple[str, date], tuple[float | None, float | None]] = {}
    for index in ("NIFTY", "SENSEX"):
        for day in sorted({session_date for _, session_date in data.index_bars}):
            previous = [
                prior for prior in complete_dates
                if prior < day and (index, prior) in data.index_bars
            ]
            if not previous:
                result[index, day] = (None, None)
                continue
            bars = data.index_bars[index, previous[-1]]
            result[index, day] = (
                max(float(row["high"]) for row in bars),
                min(float(row["low"]) for row in bars),
            )
    return result


def _build_opportunity_panel(
    data: ReplayData,
    p1_store: phase1.ReplayStore,
    v2_store: v2.V2Store,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    opportunities: list[dict[str, object]] = []
    coverage: list[dict[str, object]] = []
    prior_levels = _prior_day_levels(data, p1_store.sessions)
    v2_day = {
        key: {row["timestamp"]: row for row in rows}
        for key, rows in v2_store.features.items()
    }
    for (index, session_date), day in sorted(p1_store.days.items()):
        by_timestamp = v2_day.get((index, session_date), {})
        prior_high, prior_low = prior_levels.get((index, session_date), (None, None))
        date_opportunities = 0
        date_missing_moneyness = 0
        for feature_index, feature in enumerate(day.features):
            stamp = feature["timestamp"]
            if not time(9, 15) <= stamp.time() <= time(15, 15):
                continue
            spot = float(feature["close"])
            stamp_key = stamp.strftime("%Y-%m-%d %H:%M:%S")
            for side in ("CE", "PE"):
                quotes = data.options_by_time.get((index, side, stamp_key), [])
                valid_quotes: list[dict[str, str]] = []
                for row in quotes:
                    try:
                        expiry = date.fromisoformat(str(row.get("expiry", ""))[:10])
                        strike = float(row.get("strike") or 0)
                    except (TypeError, ValueError):
                        continue
                    if (
                        expiry >= session_date
                        and strike > 0
                        and phase1._valid_option_bar(row, require_volume=True)
                    ):
                        valid_quotes.append(row)
                if not valid_quotes:
                    continue
                nearest_expiry = min(
                    date.fromisoformat(str(row["expiry"])[:10])
                    for row in valid_quotes
                )
                chain = [
                    row for row in valid_quotes
                    if date.fromisoformat(str(row["expiry"])[:10]) == nearest_expiry
                ]
                by_strike: dict[float, dict[str, str]] = {}
                for row in chain:
                    strike = float(row["strike"])
                    current = by_strike.get(strike)
                    if current is None or float(row.get("volume") or 0) > float(current.get("volume") or 0):
                        by_strike[strike] = row
                strikes = sorted(by_strike)
                atm_index = min(
                    range(len(strikes)),
                    key=lambda position: (abs(strikes[position] - spot), strikes[position]),
                )
                for moneyness, offset in _moneyness_specs(side):
                    target_index = atm_index + offset
                    if not 0 <= target_index < len(strikes):
                        date_missing_moneyness += 1
                        continue
                    strike = strikes[target_index]
                    quote = by_strike[strike]
                    symbol = str(quote["symbol"])
                    option_key = (index, symbol, session_date)
                    option_rows = p1_store.option_series.get(option_key, [])
                    option_times = p1_store.option_times.get(option_key, [])
                    quote_index = bisect_left(option_times, stamp)
                    if (
                        quote_index >= len(option_rows)
                        or option_times[quote_index] != stamp
                        or not phase1._valid_option_bar(
                            option_rows[quote_index], require_volume=True
                        )
                    ):
                        continue
                    entry_target = stamp + timedelta(minutes=1)
                    entry_index = bisect_left(option_times, entry_target)
                    if (
                        entry_index >= len(option_rows)
                        or option_times[entry_index] > entry_target + timedelta(minutes=1)
                    ):
                        continue
                    entry_row = option_rows[entry_index]
                    if (
                        not phase1._valid_option_bar(entry_row, require_volume=True)
                        or float(entry_row["open"]) < 20.0
                    ):
                        continue
                    outcomes = {
                        minutes: _event_outcome(
                            option_rows, option_times, entry_index, minutes
                        )
                        for minutes in (3, 5, 10, 15)
                    }
                    snapshot = _event_features(
                        index,
                        side,
                        session_date,
                        feature_index,
                        day,
                        option_rows,
                        option_times,
                        quote_index,
                        by_timestamp,
                        spot,
                        strike,
                        nearest_expiry,
                        moneyness,
                        prior_high,
                        prior_low,
                    )
                    for horizon, outcome in outcomes.items():
                        if outcome is None:
                            snapshot[f"net_return_{horizon}m_pct"] = None
                            snapshot[f"raw_return_{horizon}m_pct"] = None
                            snapshot[f"best_close_time_{horizon}m"] = ""
                        else:
                            snapshot[f"net_return_{horizon}m_pct"] = outcome[0] * 100
                            snapshot[f"raw_return_{horizon}m_pct"] = outcome[1] * 100
                            snapshot[f"best_close_time_{horizon}m"] = outcome[2]
                    for label, threshold, horizon in EVENT_LABELS:
                        outcome = outcomes[horizon]
                        snapshot[f"event_{label}"] = (
                            outcome is not None and outcome[0] >= threshold
                        )
                    snapshot.update({
                        "event_start": stamp.isoformat(sep=" "),
                        "entry_timestamp": option_times[entry_index].isoformat(sep=" "),
                        "entry_premium_raw": float(entry_row["open"]),
                        "option_symbol": symbol,
                        "option_expiry": nearest_expiry.isoformat(),
                        "expiry_category": (
                            "expiry" if nearest_expiry == session_date
                            else "non_expiry"
                        ),
                        "expiry_bucket": _expiry_bucket((nearest_expiry - session_date).days),
                        "premium_bucket": _premium_bucket(float(entry_row["open"])),
                        "time_bucket_30m": _time_bucket(stamp.time()),
                        "period": (
                            "november_development" if session_date.month == 11
                            else "december_comparative" if session_date.month == 12
                            else "other_archive"
                        ),
                        "session_complete": p1_store.sessions[session_date][1],
                        "lot_size": int(float(entry_row.get("lot_size") or 0)),
                    })
                    snapshot.update(_event_condition_flags(snapshot, side))
                    opportunities.append(snapshot)
                    date_opportunities += 1
        coverage.append({
            "index": index,
            "session_date": session_date.isoformat(),
            "session_complete": p1_store.sessions[session_date][1],
            "eligible_opportunities": date_opportunities,
            "missing_moneyness_slots": date_missing_moneyness,
        })
    return opportunities, coverage


def _expiry_bucket(days: int) -> str:
    return "0-1d" if days <= 1 else "2-7d" if days <= 7 else "8d_plus"


def _premium_bucket(premium: float) -> str:
    if premium < 50:
        return "20-49"
    if premium < 100:
        return "50-99"
    if premium < 200:
        return "100-199"
    return "200_plus"


def _time_bucket(value: time) -> str:
    for label, start, end in TIME_BINS:
        if start <= value < end:
            return label
    return "outside_reported_session"


def _deduplicate_labeled_events(
    opportunities: Sequence[Mapping[str, object]],
    label: str,
    *,
    unit: str,
) -> list[dict[str, object]]:
    threshold_row = next(item for item in EVENT_LABELS if item[0] == label)
    horizon = threshold_row[2]
    grouped: dict[tuple[str, ...], list[Mapping[str, object]]] = defaultdict(list)
    for row in opportunities:
        if not _truth(row.get(f"event_{label}")):
            continue
        if unit == "contract":
            group_key = (
                str(row["index"]), str(row["side"]), str(row["session_date"]),
                str(row["option_symbol"]),
            )
        else:
            group_key = (
                str(row["index"]), str(row["side"]), str(row["session_date"]),
            )
        grouped[group_key].append(row)
    output: list[dict[str, object]] = []
    for key, samples in grouped.items():
        ordered = sorted(samples, key=lambda row: str(row["event_start"]))
        cluster: list[Mapping[str, object]] = []
        cluster_end: datetime | None = None
        for sample in ordered:
            start = _stamp(sample["event_start"])
            if cluster and cluster_end is not None and start >= cluster_end:
                output.append(_event_cluster_row(cluster, key, label, unit))
                cluster = []
                cluster_end = None
            if not cluster:
                cluster_end = start + timedelta(minutes=horizon)
            cluster.append(sample)
        if cluster:
            output.append(_event_cluster_row(cluster, key, label, unit))
    return output


def _event_cluster_row(
    samples: Sequence[Mapping[str, object]],
    key: tuple[str, ...],
    label: str,
    unit: str,
) -> dict[str, object]:
    # Keep the first causal opportunity in a correlated event cluster, not its
    # most profitable strike or timestamp.
    first = dict(min(samples, key=lambda row: str(row["event_start"])))
    first.update({
        "event_label": label,
        "event_unit": unit,
        "dedup_cluster_size": len(samples),
        "dedup_cluster_key": "|".join(key),
        "dedup_representative_rule": "earliest qualifying opportunity",
    })
    return first


def _normal_two_sided_p(z: float) -> float:
    return math.erfc(abs(z) / math.sqrt(2))


def _session_bootstrap_risk_difference(
    rows: Sequence[Mapping[str, object]],
    predictor: str,
    label_field: str,
    *,
    iterations: int = 500,
) -> tuple[float | None, float | None]:
    daily: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0, 0])
    for row in rows:
        if not isinstance(row.get(predictor), bool):
            continue
        counts = daily[str(row["session_date"])]
        event = _truth(row.get(label_field))
        if _truth(row.get(predictor)):
            counts[0] += int(event)
            counts[1] += 1
        else:
            counts[2] += int(event)
            counts[3] += 1
    values = list(daily.values())
    if not values:
        return None, None
    rng = random.Random(sum(ord(char) for char in predictor + label_field))
    differences: list[float] = []
    for _ in range(iterations):
        sample = rng.choices(values, k=len(values))
        true_events = sum(item[0] for item in sample)
        true_total = sum(item[1] for item in sample)
        false_events = sum(item[2] for item in sample)
        false_total = sum(item[3] for item in sample)
        if true_total and false_total:
            differences.append(
                true_events / true_total - false_events / false_total
            )
    if not differences:
        return None, None
    differences.sort()
    return differences[int(0.025 * (len(differences) - 1))], differences[
        int(0.975 * (len(differences) - 1))
    ]


def _bh_adjust(rows: Sequence[dict[str, object]], p_key: str = "p_value") -> None:
    indexed = [
        (i, _float(row, p_key))
        for i, row in enumerate(rows)
        if _float(row, p_key) is not None
    ]
    indexed.sort(key=lambda item: float(item[1]))
    count = len(indexed)
    adjusted: list[tuple[int, float]] = []
    running = 1.0
    for rank in range(count, 0, -1):
        source_index, p_value = indexed[rank - 1]
        assert p_value is not None
        running = min(running, p_value * count / rank)
        adjusted.append((source_index, min(1.0, running)))
    for index, q_value in adjusted:
        rows[index]["q_value_bh"] = q_value


def _predictive_metrics(
    opportunities: Sequence[Mapping[str, object]],
) -> tuple[list[dict[str, object]], list[dict[str, object]], list[dict[str, object]]]:
    predictors = (
        "ema9_21_aligned", "ema21_50_aligned", "rsi_directional",
        "rsi_rising_directionally", "macd_histogram_directional",
        "macd_histogram_rising_directionally", "adx_gt_20", "adx_rising",
        "di_directional", "atr_expansion_ge_1_1", "bollinger_expanding",
        "not_bollinger_compressed", "vwap_directional",
        "option_relative_volume_ge_1_5", "roc1_directional",
        "roc3_directional", "roc5_directional", "directional_body_ge_0_55",
        "close_near_directional_edge", "structure_directional",
        "breakout_3_directional", "breakout_5_directional",
        "breakout_10_directional",
        "opening_range_breakout_directional",
        "option_premium_accelerating", "option_volume_accelerating",
        "underlying_acceleration_directional", "pullback_depth_le_0_5_atr",
        "pullback_depth_le_1_atr", "near_pivot_within_0_25_atr",
        "expiry_within_1d", "expiry_2_7d", "before_10am", "after_1430",
    )
    results: list[dict[str, object]] = []
    matched: list[dict[str, object]] = []
    populations: list[dict[str, object]] = []
    strata_keys = (
        "index", "side", "period", "moneyness", "expiry_bucket",
        "time_bucket_30m", "premium_bucket",
    )
    for label, threshold, horizon in EVENT_LABELS:
        field = f"event_{label}"
        complete = [
            row for row in opportunities
            if _float(row, f"net_return_{horizon}m_pct") is not None
        ]
        positives = [row for row in complete if _truth(row.get(field))]
        negative_rows = [row for row in complete if not _truth(row.get(field))]
        near_miss = [
            row for row in negative_rows
            if threshold * 80
            <= (_float(row, f"net_return_{horizon}m_pct") or 0)
            < threshold * 100
        ]
        ordinary = [
            row for row in negative_rows
            if (_float(row, f"net_return_{horizon}m_pct") or 0)
            < threshold * 80
        ]
        for population, rows in (
            ("successful_event", positives),
            ("unsuccessful_near_miss", near_miss),
            ("ordinary", ordinary),
        ):
            populations.append({
                "label": label,
                "population": population,
                "opportunity_count": len(rows),
                "mean_max_net_return_pct": round(
                    statistics.mean(
                        float(row[f"net_return_{horizon}m_pct"]) for row in rows
                    ),
                    4,
                ) if rows else None,
                "moneyness": "ALL",
            })
            for moneyness in ("ATM", "one_step_ITM", "one_step_OTM", "two_step_OTM"):
                subset = [row for row in rows if row["moneyness"] == moneyness]
                populations.append({
                    "label": label,
                    "population": population,
                    "opportunity_count": len(subset),
                    "mean_max_net_return_pct": round(
                        statistics.mean(
                            float(row[f"net_return_{horizon}m_pct"]) for row in subset
                        ),
                        4,
                    ) if subset else None,
                    "moneyness": moneyness,
                })

        by_stratum: dict[tuple[str, ...], list[Mapping[str, object]]] = defaultdict(list)
        for row in complete:
            by_stratum[tuple(str(row.get(key) or "") for key in strata_keys)].append(row)
        control_keys = {
            "unsuccessful_near_miss": {
                (str(row["index"]), str(row["session_date"]), str(row["event_start"]))
                for row in near_miss
            },
            "ordinary_opportunity": {
                (str(row["index"]), str(row["session_date"]), str(row["event_start"]))
                for row in ordinary
            },
        }
        for predictor in predictors:
            values = [
                row for row in complete
                if isinstance(row.get(predictor), bool)
            ]
            true_rows = [row for row in values if _truth(row.get(predictor))]
            false_rows = [row for row in values if not _truth(row.get(predictor))]
            tp = sum(_truth(row.get(field)) for row in true_rows)
            fp = len(true_rows) - tp
            fn = sum(_truth(row.get(field)) for row in false_rows)
            tn = len(false_rows) - fn
            base_rate = len(positives) / len(complete) if complete else 0.0
            true_rate = tp / len(true_rows) if true_rows else 0.0
            false_rate = fn / len(false_rows) if false_rows else 0.0
            pooled = len(true_rows) + len(false_rows)
            p1 = true_rate
            p0 = false_rate
            pooled_rate = (tp + fn) / pooled if pooled else 0.0
            variance = pooled_rate * (1 - pooled_rate) * (
                (1 / len(true_rows) if true_rows else 0)
                + (1 / len(false_rows) if false_rows else 0)
            )
            z_value = (p1 - p0) / math.sqrt(variance) if variance > 0 else 0.0
            cluster_low, cluster_high = _session_bootstrap_risk_difference(
                values, predictor, field
            )
            metric = {
                "label": label,
                "predictor": predictor,
                "opportunities": len(values),
                "events": len(positives),
                "condition_true_n": len(true_rows),
                "condition_false_n": len(false_rows),
                "true_positive": tp,
                "false_positive": fp,
                "false_negative": fn,
                "true_negative": tn,
                "base_event_probability_pct": round(100 * base_rate, 4),
                "event_probability_when_true_pct": round(100 * true_rate, 4),
                "event_probability_when_false_pct": round(100 * false_rate, 4),
                "precision_pct": round(100 * tp / (tp + fp), 4) if tp + fp else 0,
                "recall_pct": round(100 * tp / (tp + fn), 4) if tp + fn else 0,
                "false_positive_rate_pct": round(100 * fp / (fp + tn), 4) if fp + tn else 0,
                "lift_when_true": round(true_rate / base_rate, 4) if base_rate else None,
                "risk_difference_pct_points": round(100 * (true_rate - false_rate), 4),
                "session_bootstrap_risk_difference_95ci_low_pct_points": (
                    round(100 * cluster_low, 4) if cluster_low is not None else None
                ),
                "session_bootstrap_risk_difference_95ci_high_pct_points": (
                    round(100 * cluster_high, 4) if cluster_high is not None else None
                ),
                "p_value": _normal_two_sided_p(z_value),
                "p_value_note": "two-proportion normal approximation; observations clustered by option/time, interpret with session bootstrap CI",
            }
            results.append(metric)

            for control_class in (
                "unsuccessful_near_miss",
                "ordinary_opportunity",
            ):
                matched_event_count = 0
                matched_control_equivalent = 0
                event_feature_true = 0
                weighted_control_true = 0.0
                matched_strata_count = 0
                for stratum_rows in by_stratum.values():
                    stratum_events = [
                        row for row in stratum_rows
                        if _truth(row.get(field))
                        and isinstance(row.get(predictor), bool)
                    ]
                    class_keys = control_keys[control_class]
                    stratum_controls = [
                        row for row in stratum_rows
                        if (
                            str(row["index"]), str(row["session_date"]),
                            str(row["event_start"]),
                        ) in class_keys
                        and isinstance(row.get(predictor), bool)
                    ]
                    if not stratum_events or not stratum_controls:
                        continue
                    matched_strata_count += 1
                    event_count = len(stratum_events)
                    matched_event_count += event_count
                    matched_control_equivalent += event_count
                    event_feature_true += sum(
                        _truth(row.get(predictor)) for row in stratum_events
                    )
                    control_rate = sum(
                        _truth(row.get(predictor)) for row in stratum_controls
                    ) / len(stratum_controls)
                    weighted_control_true += control_rate * event_count
                event_feature_rate = (
                    event_feature_true / matched_event_count
                    if matched_event_count else None
                )
                matched_control_rate = (
                    weighted_control_true / matched_control_equivalent
                    if matched_control_equivalent else None
                )
                matched.append({
                    "label": label,
                    "predictor": predictor,
                    "control_population": control_class,
                    "matched_strata": matched_strata_count,
                    "matched_events": matched_event_count,
                    "matched_control_equivalent": matched_control_equivalent,
                    "event_condition_frequency_pct": (
                        round(100 * event_feature_rate, 4)
                        if event_feature_rate is not None else None
                    ),
                    "matched_control_condition_frequency_pct": (
                        round(100 * matched_control_rate, 4)
                        if matched_control_rate is not None else None
                    ),
                    "matched_prevalence_lift": (
                        round(event_feature_rate / matched_control_rate, 4)
                        if event_feature_rate is not None and matched_control_rate else None
                    ),
                })
    _bh_adjust(results)
    return results, matched, populations


def _event_summary_rows(
    opportunities: Sequence[Mapping[str, object]],
    contract_events: Sequence[Mapping[str, object]],
    underlying_events: Sequence[Mapping[str, object]],
) -> list[dict[str, object]]:
    output: list[dict[str, object]] = []
    group_specs: list[tuple[str, str, str | None]] = [("ALL", "ALL", None)]
    for field, values in (
        ("index", ("NIFTY", "SENSEX")),
        ("side", ("CE", "PE")),
        ("index_side", ("NIFTY_CE", "NIFTY_PE", "SENSEX_CE", "SENSEX_PE")),
        ("moneyness", ("ATM", "one_step_ITM", "one_step_OTM", "two_step_OTM")),
        ("period", ("november_development", "december_comparative")),
        ("expiry_category", ("expiry", "non_expiry")),
        ("expiry_bucket", ("0-1d", "2-7d", "8d_plus")),
    ):
        group_specs.extend((field, value, field) for value in values)
    for label, threshold, horizon in EVENT_LABELS:
        label_field = f"event_{label}"
        horizon_field = f"net_return_{horizon}m_pct"
        for dimension, value, field in group_specs:
            rows = [
                row for row in opportunities
                if _float(row, horizon_field) is not None
                and (
                    dimension == "ALL"
                    or (
                        f"{row['index']}_{row['side']}" == value
                        if dimension == "index_side"
                        else str(row.get(field)) == value
                    )
                )
            ]
            events = sum(_truth(row.get(label_field)) for row in rows)
            ci_low, ci_high = _wilson(events, len(rows))
            daily_rates: dict[str, tuple[int, int]] = {}
            for row in rows:
                day = str(row["session_date"])
                count, total = daily_rates.get(day, (0, 0))
                daily_rates[day] = (
                    count + int(_truth(row.get(label_field))), total + 1
                )
            seed = sum(ord(char) for char in "|".join(
                (label, dimension, value, REPORT_VERSION)
            ))
            rng = random.Random(seed)
            rates = [
                statistics.mean(
                    rng.choices(
                        [count / total for count, total in daily_rates.values()],
                        k=max(1, len(daily_rates)),
                    )
                )
                for _ in range(500)
            ] if daily_rates else []
            rates.sort()
            lo = rates[12] if rates else None
            hi = rates[487] if rates else None
            contract_count = sum(
                row["event_label"] == label
                and (
                    dimension == "ALL"
                    or (
                        f"{row['index']}_{row['side']}" == value
                        if dimension == "index_side"
                        else str(row.get(field)) == value
                    )
                )
                for row in contract_events
            )
            underlying_count = sum(
                row["event_label"] == label
                and (
                    dimension == "ALL"
                    or (
                        f"{row['index']}_{row['side']}" == value
                        if dimension == "index_side"
                        else str(row.get(field)) == value
                    )
                )
                for row in underlying_events
            )
            output.append({
                "label": label,
                "threshold_pct": threshold * 100,
                "horizon_minutes": horizon,
                "breakdown_dimension": dimension,
                "breakdown_value": value,
                "index": value if dimension == "index" else "ALL",
                "side": value if dimension == "side" else "ALL",
                "index_side": value if dimension == "index_side" else "ALL",
                "moneyness": value if dimension == "moneyness" else "ALL",
                "expiry_category": value if dimension == "expiry_category" else "ALL",
                "expiry_bucket": value if dimension == "expiry_bucket" else "ALL",
                "period": value if dimension == "period" else "ALL",
                "opportunities": len(rows),
                "successful_opportunities": events,
                "base_probability_pct": round(100 * events / len(rows), 4) if rows else None,
                "wilson_95_low_pct": round(100 * ci_low, 4) if rows else None,
                "wilson_95_high_pct": round(100 * ci_high, 4) if rows else None,
                "session_bootstrap_probability_95_low_pct": round(100 * lo, 4) if lo is not None else None,
                "session_bootstrap_probability_95_high_pct": round(100 * hi, 4) if hi is not None else None,
                "deduplicated_contract_event_count": contract_count,
                "deduplicated_underlying_event_count": underlying_count,
            })
    return output


def _event_research(
    data: ReplayData,
    p1_store: phase1.ReplayStore,
    v2_store: v2.V2Store,
    inputs: Mapping[str, Sequence[Mapping[str, str]]],
) -> dict[str, list[dict[str, object]]]:
    opportunities, coverage = _build_opportunity_panel(data, p1_store, v2_store)
    _add_first_event_crossings(opportunities, p1_store)
    contract_events = [
        event
        for label, _, _ in EVENT_LABELS
        for event in _deduplicate_labeled_events(
            opportunities, label, unit="contract"
        )
    ]
    underlying_events = [
        event
        for label, _, _ in EVENT_LABELS
        for event in _deduplicate_labeled_events(
            opportunities, label, unit="underlying"
        )
    ]
    predictor_metrics, matched_comparison, populations = _predictive_metrics(opportunities)
    return {
        "opportunity_panel": opportunities,
        "event_coverage": coverage,
        "contract_events": contract_events,
        "underlying_events": underlying_events,
        "event_summary": _event_summary_rows(
            opportunities, contract_events, underlying_events
        ),
        "predictor_metrics": predictor_metrics,
        "matched_comparison": matched_comparison,
        "event_populations": populations,
        "legacy_event_reproduction": _legacy_event_reproduction(inputs),
    }


def _add_first_event_crossings(
    opportunities: Sequence[dict[str, object]],
    p1_store: phase1.ReplayStore,
) -> None:
    for row in opportunities:
        index = str(row["index"])
        symbol = str(row["option_symbol"])
        session_date = date.fromisoformat(str(row["session_date"]))
        option_key = (index, symbol, session_date)
        option_rows = p1_store.option_series.get(option_key, [])
        option_times = p1_store.option_times.get(option_key, [])
        entry_time = _stamp(row["entry_timestamp"])
        entry_index = bisect_left(option_times, entry_time)
        entry_price = _float(row, "entry_premium_raw")
        if (
            entry_index >= len(option_rows)
            or option_times[entry_index] != entry_time
            or entry_price is None
        ):
            continue
        for label, threshold, horizon in EVENT_LABELS:
            hit_time = ""
            if _truth(row.get(f"event_{label}")):
                for offset in range(horizon):
                    position = entry_index + offset
                    if position >= len(option_rows):
                        break
                    candidate = option_rows[position]
                    expected_time = entry_time + timedelta(minutes=offset)
                    if (
                        option_times[position] != expected_time
                        or not phase1._valid_option_bar(candidate, require_volume=True)
                        or expected_time.time() > time(15, 15)
                    ):
                        break
                    executable_return = (
                        float(candidate["close"]) * (1 - 0.0025)
                        / (entry_price * (1 + 0.0025)) - 1
                    )
                    if executable_return >= threshold:
                        hit_time = expected_time.isoformat(sep=" ")
                        break
            row[f"first_hit_time_{label}"] = hit_time


def _explosive_move_capture(
    events: Sequence[Mapping[str, object]],
    trades: Sequence[Mapping[str, object]],
) -> list[dict[str, object]]:
    scenarios = sorted({
        str(row.get("research_scenario") or "")
        for row in trades
        if abs((_float(row, "slippage_rate_per_side") or 0) - 0.0025) < 1e-8
    })
    output: list[dict[str, object]] = []
    for scenario in scenarios:
        scenario_trades = [
            row for row in trades
            if row.get("research_scenario") == scenario
            and abs((_float(row, "slippage_rate_per_side") or 0) - 0.0025) < 1e-8
        ]
        for label, _, _ in EVENT_LABELS:
            for event_unit in ("contract", "underlying"):
                event_rows = [
                    row for row in events
                    if row.get("event_label") == label
                    and row.get("event_unit") == event_unit
                    and row.get(f"first_hit_time_{label}")
                ]
                same_contract = 0
                any_contract = 0
                for event in event_rows:
                    crossing = _stamp(event[f"first_hit_time_{label}"])
                    matches = [
                        trade for trade in scenario_trades
                        if trade.get("index") == event.get("index")
                        and trade.get("session_date") == event.get("session_date")
                        and trade.get("side") == event.get("side")
                        and _stamp(trade["entry_timestamp"]) <= crossing
                        and _stamp(trade["exit_timestamp"]) >= crossing
                    ]
                    if matches:
                        any_contract += 1
                        if any(
                            str(trade.get("option_symbol")) == str(event.get("option_symbol"))
                            for trade in matches
                        ):
                            same_contract += 1
                output.append({
                    "scenario": scenario,
                    "label": label,
                    "event_unit": event_unit,
                    "deduplicated_events_with_observed_hit_time": len(event_rows),
                    "captured_same_option_contract": same_contract,
                    "capture_rate_same_contract_pct": round(
                        100 * same_contract / len(event_rows), 4
                    ) if event_rows else None,
                    "captured_same_index_side_any_contract": any_contract,
                    "capture_rate_any_contract_pct": round(
                        100 * any_contract / len(event_rows), 4
                    ) if event_rows else None,
                    "capture_definition": "position open at first executable-slippage-adjusted threshold-crossing candle close; entry must precede/equal crossing; same instrument and side; underlying-event results also require same option symbol for the same-contract metric",
                })
    return output


def _early_breakout_signals(
    store: v2.V2Store,
    config: Mapping[str, object],
) -> list[dict[str, object]]:
    indicator_config = config["indicators"]
    assert isinstance(indicator_config, dict)
    adx_threshold = float(indicator_config["trend_adx_threshold"])
    confirmations = int(indicator_config["supporting_confirmations"])
    output: list[dict[str, object]] = []
    for (index, session_date), features in sorted(store.features.items()):
        used_trends: set[int] = set()
        for i in range(3, len(features)):
            feature = features[i]
            atr = _float(feature, "atr")
            trend_id = int(feature.get("confirmed_trend_id") or 0)
            trend_direction = int(feature.get("confirmed_trend_direction") or 0)
            if atr is None or atr <= 0 or trend_id <= 0 or trend_id in used_trends:
                continue
            prior = features[i - 3:i]
            high = max(float(row["high"]) for row in prior)
            low = min(float(row["low"]) for row in prior)
            close = float(feature["close"])
            open_price = float(feature["open"])
            side = "CE" if trend_direction > 0 else "PE"
            level = high if side == "CE" else low
            gap = level - close if side == "CE" else close - level
            is_prebreakout = (
                0 <= gap <= 0.20 * atr
                and (
                    close > open_price if side == "CE"
                    else close < open_price
                )
            )
            if not is_prebreakout:
                continue
            result = v2._filter_result(
                feature,
                side,
                adx_threshold=adx_threshold,
                confirmations_required=confirmations,
            )
            if not result["fully_confirmed"]:
                continue
            output.append({
                "strategy": "newking_research",
                "setup": "early_breakout_proximity",
                "index": index,
                "session_date": session_date.isoformat(),
                "timestamp": feature["timestamp"].isoformat(sep=" "),
                "side": side,
                "entry_type": "initial",
                "trend_id": trend_id,
                "spot_close": close,
                "invalidation_level": (
                    float(feature["low"]) if side == "CE"
                    else float(feature["high"])
                ),
                "confluence_successes": result["confirmation_successes"],
                "confluence_available": result["confirmation_available"],
                "confirmation_required": confirmations,
                "failed_conditions": "",
                "acceleration_trigger": "causal_prebreakout_proximity",
                **{
                    key: feature.get(key)
                    for key in v2.INDICATOR_FIELDS
                },
            })
            used_trends.add(trend_id)
    return output


def _all_day_research(
    data: ReplayData,
    p1_store: phase1.ReplayStore,
    v2_store: v2.V2Store,
    by_setup: Mapping[str, Sequence[Mapping[str, object]]],
    config: Mapping[str, object],
    inputs: Mapping[str, Sequence[Mapping[str, str]]],
) -> tuple[list[dict[str, object]], list[dict[str, object]], list[dict[str, object]], list[dict[str, object]]]:
    old_v1_window = (newking.ENTRY_START, newking.ENTRY_END)
    old_v2_window = (v2.ENTRY_START, v2.ENTRY_END)
    old_p2_window = (phase2.ENTRY_START, phase2.ENTRY_END)
    full_start, full_end = time(9, 15), time(15, 15)
    trade_rows: list[dict[str, object]] = []
    summary_rows: list[dict[str, object]] = []
    reject_rows: list[dict[str, object]] = []
    verification_rows: list[dict[str, object]] = []
    session_dates = sorted({session_date.isoformat() for _, session_date in data.index_bars})
    try:
        # Reproduce current restricted baselines before lifting the window.
        v1_store_restricted, _ = newking._build_signals(data)
        restricted_v1, _, _ = newking._execute(
            v1_store_restricted,
            newking._build_option_series(data),
            hold_minutes=10,
            target_r=1.5,
            stop_atr=1.0,
            slippage_rate=0.0025,
            initial_capital=INITIAL_CAPITAL,
            configuration="reproduced_restricted_hold_10m",
        )
        source_v1 = [
            row for row in inputs["v1_trades"]
            if row.get("configuration") == "hold_10m"
        ]
        verification_rows.append({
            "model": "existing_NEWKING_restricted_reproduction",
            "source_trades": len(source_v1),
            "replayed_trades": len(restricted_v1),
            "source_net_pnl_inr": round(sum(float(row["net_pnl_inr"]) for row in source_v1), 2),
            "replayed_net_pnl_inr": round(sum(float(row["net_pnl_inr"]) for row in restricted_v1), 2),
            "trade_count_match": len(source_v1) == len(restricted_v1),
            "net_pnl_match": abs(
                sum(float(row["net_pnl_inr"]) for row in source_v1)
                - sum(float(row["net_pnl_inr"]) for row in restricted_v1)
            ) < 0.02,
        })
        restricted_scenario = v2.Scenario(
            scenario_id="reproduced_restricted_combined_A10",
            model="v2_combined",
            setup="combined",
            exit_variant="A",
            hold_minutes=10,
            lots=2,
            slippage_rate=0.0025,
        )
        restricted_signals = v2._combine_signals(by_setup)
        restricted_v2, _, _ = v2._run_scenario(
            store=v2_store,
            scenario=restricted_scenario,
            signals=restricted_signals,
            config=config,
            initial_capital=INITIAL_CAPITAL,
        )
        source_v2 = [
            row for row in inputs["v2_trades"]
            if row.get("scenario") == "combined_A_hold_10m"
        ]
        verification_rows.append({
            "model": "NEWKING_V2_restricted_reproduction",
            "source_trades": len(source_v2),
            "replayed_trades": len(restricted_v2),
            "source_net_pnl_inr": round(sum(float(row["net_pnl_inr"]) for row in source_v2), 2),
            "replayed_net_pnl_inr": round(sum(float(row["net_pnl_inr"]) for row in restricted_v2), 2),
            "trade_count_match": len(source_v2) == len(restricted_v2),
            "net_pnl_match": abs(
                sum(float(row["net_pnl_inr"]) for row in source_v2)
                - sum(float(row["net_pnl_inr"]) for row in restricted_v2)
            ) < 0.02,
        })

        # The research window spans the available session; signal indicators
        # still have their original warm-up and all exits square off as before.
        newking.ENTRY_START = full_start
        newking.ENTRY_END = full_end
        v2.ENTRY_START = full_start
        v2.ENTRY_END = full_end
        phase2.ENTRY_START = full_start
        phase2.ENTRY_END = full_end

        v1_store, _ = newking._build_signals(data)
        v1_options = newking._build_option_series(data)
        for slippage in SLIPPAGE_RATES:
            config_id = f"newking_full_session_{slippage * 100:.2f}pct_slippage"
            trades, rejects, marks = newking._execute(
                v1_store,
                v1_options,
                hold_minutes=10,
                target_r=1.5,
                stop_atr=1.0,
                slippage_rate=slippage,
                initial_capital=INITIAL_CAPITAL,
                configuration=config_id,
            )
            _append_scenario(
                "existing_NEWKING_full_session", "existing_NEWKING",
                slippage, trades, summary_rows, trade_rows, session_dates,
            )
            reject_rows.extend({
                "scenario": config_id, **row
            } for row in rejects)
            reject_rows.extend({
                "scenario": config_id, **row
            } for row in marks)

        pullback_config = phase2.BASE_PULLBACK_CONFIG
        pullback_store = phase2._variant_store(
            p1_store,
            pullback_config,
            legacy_baseline=True,
        )
        pullback_signals = {
            key: day.signals[pullback_config.setup]
            for key, day in pullback_store.days.items()
        }
        # Verify the original 9:20-14:45 baseline before expanding the day.
        phase2.ENTRY_START, phase2.ENTRY_END = time(9, 20), time(14, 45)
        reference_trades, _, _ = phase2._run_variant(
            pullback_store,
            pullback_config,
            pullback_signals,
            initial_capital=INITIAL_CAPITAL,
        )
        reference = [
            row for row in inputs["pullback_trades"]
            if row.get("configuration") == "baseline"
            and row.get("experiment_type") == "pullback_one_factor_sweep"
            and abs((_float(row, "slippage_rate_per_side") or 0) - 0.0025) < 1e-8
        ]
        verification_rows.append({
            "model": "standalone_pullback_restricted_reproduction",
            "source_trades": len(reference),
            "replayed_trades": len(reference_trades),
            "source_net_pnl_inr": round(sum(float(row["net_pnl_inr"]) for row in reference), 2),
            "replayed_net_pnl_inr": round(sum(float(row["net_pnl_inr"]) for row in reference_trades), 2),
            "trade_count_match": len(reference) == len(reference_trades),
            "net_pnl_match": abs(
                sum(float(row["net_pnl_inr"]) for row in reference)
                - sum(float(row["net_pnl_inr"]) for row in reference_trades)
            ) < 0.02,
        })
        phase2.ENTRY_START, phase2.ENTRY_END = full_start, full_end
        for slippage in SLIPPAGE_RATES:
            pullback_slip_config = replace(
                pullback_config,
                config_id=f"pullback_full_session_{slippage * 100:.2f}pct_slippage",
                slippage_rate=slippage,
            )
            trades, marks, rejects = phase2._run_variant(
                pullback_store,
                pullback_slip_config,
                pullback_signals,
                initial_capital=INITIAL_CAPITAL,
            )
            _append_scenario(
                "standalone_pullback_full_session", "standalone_pullback",
                slippage, trades, summary_rows, trade_rows, session_dates,
            )
            reject_rows.extend({
                "scenario": pullback_slip_config.config_id, **row
            } for row in rejects)
            reject_rows.extend({
                "scenario": pullback_slip_config.config_id, **row
            } for row in marks)

        combined = v2._combine_signals(by_setup)
        early_signals = _early_breakout_signals(v2_store, config)
        signal_sets = (
            ("v2_combined_full_session", "v2_combined", combined, "ATM"),
            (
                "v2_breakout_full_session",
                "v2_breakout",
                list(by_setup.get("breakout_continuation", ())),
                "ATM",
            ),
            (
                "v2_first_pullback_full_session",
                "v2_first_pullback",
                list(by_setup.get("ema_pullback_continuation", ())),
                "ATM",
            ),
            ("v2_causal_early_entry", "v2_early_entry", early_signals, "ATM"),
            (
                "v2_combined_one_step_itm",
                "v2_combined_one_step_itm",
                combined,
                "one_step_ITM",
            ),
        )
        for scenario_name, model, signals, strike_selection in signal_sets:
            for slippage in SLIPPAGE_RATES:
                scenario = v2.Scenario(
                    scenario_id=f"{scenario_name}_{slippage * 100:.2f}pct_slippage",
                    model=model,
                    setup=(
                        "combined" if model == "v2_combined"
                        else "breakout_continuation" if model == "v2_breakout"
                        else "ema_pullback_continuation" if model == "v2_first_pullback"
                        else "early_breakout_proximity"
                    ),
                    exit_variant="A",
                    hold_minutes=10,
                    lots=2,
                    strike_selection=strike_selection,
                    slippage_rate=slippage,
                )
                trades, rejects, marks = v2._run_scenario(
                    store=v2_store,
                    scenario=scenario,
                    signals=signals,
                    config=config,
                    initial_capital=INITIAL_CAPITAL,
                )
                _append_scenario(
                    scenario_name, model, slippage, trades,
                    summary_rows, trade_rows, session_dates,
                )
                reject_rows.extend({
                    "scenario": scenario.scenario_id, **row
                } for row in rejects)
                reject_rows.extend({
                    "scenario": scenario.scenario_id, **row
                } for row in marks)
    finally:
        newking.ENTRY_START, newking.ENTRY_END = old_v1_window
        v2.ENTRY_START, v2.ENTRY_END = old_v2_window
        phase2.ENTRY_START, phase2.ENTRY_END = old_p2_window
    return trade_rows, summary_rows, reject_rows, verification_rows


def _append_scenario(
    scenario: str,
    model: str,
    slippage: float,
    trades: Sequence[Mapping[str, object]],
    summaries: list[dict[str, object]],
    all_trades: list[dict[str, object]],
    session_dates: Sequence[str],
) -> None:
    scenario_key = f"{scenario}_{slippage * 100:.2f}pct_slippage"
    normalized = []
    for trade in trades:
        row = dict(trade)
        row["research_scenario"] = scenario_key
        row["research_model"] = model
        row["slippage_rate_per_side"] = slippage
        normalized.append(row)
        all_trades.append(row)
    day_low, day_high, day_count = _day_bootstrap_mean(
        normalized, session_dates=session_dates
    )
    summaries.append({
        "scenario": scenario_key,
        "model": model,
        "slippage_rate_per_side": slippage,
        "starting_capital_inr": INITIAL_CAPITAL,
        "session_count_in_replay": day_count,
        "session_count_with_trades": len({
            str(row["session_date"]) for row in normalized
        }),
        "zero_trade_session_count": max(0, day_count - len({
            str(row["session_date"]) for row in normalized
        })),
        "mean_daily_pnl_95ci_low_inr": round(day_low, 2) if day_low is not None else None,
        "mean_daily_pnl_95ci_high_inr": round(day_high, 2) if day_high is not None else None,
        **_summarize(normalized),
    })


def _baseline_pullback_trades(
    inputs: Mapping[str, Sequence[Mapping[str, str]]],
) -> list[dict[str, str]]:
    return [
        row for row in inputs["pullback_trades"]
        if row.get("configuration") == "baseline"
        and row.get("experiment_type") == "pullback_one_factor_sweep"
        and abs((_float(row, "slippage_rate_per_side") or 0) - 0.0025) < 1e-8
    ]


def _nearest_signal(
    reference: Mapping[str, object],
    candidates: Sequence[Mapping[str, object]],
    *,
    max_minutes: int = 5,
) -> Mapping[str, object] | None:
    reference_time = _stamp(reference["signal_timestamp"])
    matched = [
        row for row in candidates
        if row.get("index") == reference.get("index")
        and row.get("session_date") == reference.get("session_date")
        and row.get("side") == reference.get("side")
    ]
    if not matched:
        return None
    nearest = min(
        matched,
        key=lambda row: abs(
            (_stamp(row["signal_timestamp"]) - reference_time).total_seconds()
        ),
    )
    return nearest if abs(
        (_stamp(nearest["signal_timestamp"]) - reference_time).total_seconds()
    ) <= max_minutes * 60 else None


def _pullback_comparison(
    inputs: Mapping[str, Sequence[Mapping[str, str]]],
    full_trades: Sequence[Mapping[str, object]],
    signal_rejections: Sequence[Mapping[str, object]],
) -> tuple[list[dict[str, object]], list[dict[str, object]], list[dict[str, object]]]:
    original = _baseline_pullback_trades(inputs)
    v2_pullbacks = [
        row for row in full_trades
        if row.get("research_model") == "v2_first_pullback"
        and abs((_float(row, "slippage_rate_per_side") or 0) - 0.0025) < 1e-8
    ]
    v2_rejections = [
        row for row in signal_rejections
        if row.get("setup") == "ema_pullback_continuation"
    ]
    comparisons: list[dict[str, object]] = []
    matched_v2_keys: set[tuple[str, str, str]] = set()
    for trade in original:
        candidate = _nearest_signal(trade, v2_pullbacks)
        if candidate is None:
            rejection_candidates = [
                row for row in v2_rejections
                if row.get("index") == trade["index"]
                and row.get("session_date") == trade["session_date"]
                and row.get("side") == trade["side"]
            ]
            rejection = None
            if rejection_candidates:
                nearest = min(
                    rejection_candidates,
                    key=lambda row: abs(
                        (_stamp(row["timestamp"]) - _stamp(trade["signal_timestamp"])).total_seconds()
                    ),
                )
                if abs(
                    (_stamp(nearest["timestamp"]) - _stamp(trade["signal_timestamp"])).total_seconds()
                ) <= 5 * 60:
                    rejection = nearest
            entry_time = _stamp(trade["entry_timestamp"])
            if rejection:
                status = "V2_candidate_rejected"
                reason = rejection.get("failed_conditions") or rejection.get("reject_reason", "")
            elif not time(10, 30) <= entry_time.time() <= time(14, 30):
                status = "outside_prior_V2_time_window"
                reason = "entry time outside 10:30-14:30"
            else:
                status = "no_V2_pullback_signal_within_5m"
                reason = ""
            comparisons.append({
                "comparison_type": "original_opportunity",
                "index": trade["index"],
                "session_date": trade["session_date"],
                "side": trade["side"],
                "original_signal_timestamp": trade["signal_timestamp"],
                "original_entry_timestamp": trade["entry_timestamp"],
                "original_net_pnl_inr": _float(trade, "net_pnl_inr"),
                "original_exit_reason": trade.get("exit_reason"),
                "v2_match_status": status,
                "v2_rejection_reason": reason,
                "original_outcome": "winner" if (_float(trade, "net_pnl_inr") or 0) > 0 else "loser",
            })
            continue
        v2_key = (
            str(candidate["index"]), str(candidate["session_date"]),
            str(candidate["signal_timestamp"]),
        )
        matched_v2_keys.add(v2_key)
        original_time = _stamp(trade["signal_timestamp"])
        v2_time = _stamp(candidate["signal_timestamp"])
        comparisons.append({
            "comparison_type": "original_opportunity",
            "index": trade["index"],
            "session_date": trade["session_date"],
            "side": trade["side"],
            "original_signal_timestamp": trade["signal_timestamp"],
            "original_entry_timestamp": trade["entry_timestamp"],
            "original_net_pnl_inr": _float(trade, "net_pnl_inr"),
            "original_exit_reason": trade.get("exit_reason"),
            "v2_match_status": "approximate_match_within_5m",
            "v2_signal_timestamp": candidate["signal_timestamp"],
            "v2_entry_timestamp": candidate.get("entry_timestamp"),
            "entry_delay_from_original_signal_minutes": round(
                (v2_time - original_time).total_seconds() / 60, 2
            ),
            "v2_net_pnl_inr": _float(candidate, "net_pnl_inr"),
            "v2_exit_reason": candidate.get("exit_reason"),
            "net_pnl_difference_inr": round(
                (_float(candidate, "net_pnl_inr") or 0)
                - (_float(trade, "net_pnl_inr") or 0),
                2,
            ),
            "original_outcome": "winner" if (_float(trade, "net_pnl_inr") or 0) > 0 else "loser",
        })
    for trade in v2_pullbacks:
        key = (
            str(trade["index"]), str(trade["session_date"]),
            str(trade["signal_timestamp"]),
        )
        if key in matched_v2_keys:
            continue
        comparison = _nearest_signal(trade, original)
        comparisons.append({
            "comparison_type": "additional_v2_trade",
            "index": trade["index"],
            "session_date": trade["session_date"],
            "side": trade["side"],
            "v2_signal_timestamp": trade["signal_timestamp"],
            "v2_entry_timestamp": trade.get("entry_timestamp"),
            "v2_net_pnl_inr": _float(trade, "net_pnl_inr"),
            "v2_exit_reason": trade.get("exit_reason"),
            "nearest_original_signal_timestamp": (
                comparison.get("signal_timestamp") if comparison else ""
            ),
            "v2_match_status": "additional_V2_trade",
        })

    baseline_summary = _summarize(original)
    pnl_desc = sorted(
        (float(row["net_pnl_inr"]) for row in original),
        reverse=True,
    )
    sensitivity: list[dict[str, object]] = []
    for removed_count in (0, 1, 2):
        remaining = pnl_desc[removed_count:]
        gross_win = sum(value for value in remaining if value > 0)
        gross_loss = abs(sum(value for value in remaining if value < 0))
        sensitivity.append({
            "removed_largest_winners": removed_count,
            "remaining_trades": len(remaining),
            "net_pnl_inr": round(sum(remaining), 2),
            "profit_factor": round(gross_win / gross_loss, 4) if gross_loss else 0,
            "win_rate_pct": round(
                100 * sum(value > 0 for value in remaining) / len(remaining), 2
            ) if remaining else 0,
            "largest_winner_net_pnl_inr": round(pnl_desc[0], 2) if pnl_desc else None,
            "share_of_total_net_pct": (
                round(100 * pnl_desc[0] / float(baseline_summary["net_pnl_inr"]), 2)
                if pnl_desc and float(baseline_summary["net_pnl_inr"]) else None
            ),
        })
    logic = [
        {
            "strategy": "Original C_pullback_continuation",
            "phase": "entry",
            "rule": "ADX(14)>20; EMA9/EMA21 aligned; completed 5m SuperTrend aligned; directional signal candle body >=0.60; close breaks prior 3-bar high/low.",
            "source": "kingmaker_momentum_scalper.py:_make_signals and kingmaker_momentum_scalper_phase2.py:BASE_PULLBACK_CONFIG",
        },
        {
            "strategy": "Original C_pullback_continuation",
            "phase": "pullback",
            "rule": "Find a directional impulse 2-5 bars earlier with body >=0.65 and range >=1.5x prior ATR; interim pullback touches EMA9 and closes on the EMA21 trend side.",
            "source": "kingmaker_momentum_scalper.py:_make_signals",
        },
        {
            "strategy": "Original C_pullback_continuation",
            "phase": "exit",
            "rule": "Stop at pullback extreme; 2R target; EMA21 reversal, 10-minute maximum hold, and session square-off.",
            "source": "kingmaker_momentum_scalper_phase2.py:_run_variant",
        },
        {
            "strategy": "NEWKING V2 EMA pullback",
            "phase": "entry",
            "rule": "Confirmed EMA21/50 and 5m SuperTrend, mean-line, ADX/DMI, structure, non-compression, directional regime and 3-of-6 confirmations; previous candle rejection near EMA21 followed by confirmation close.",
            "source": "newking_v2.py:_bullish_pullback_rejection and _generate_signals",
        },
        {
            "strategy": "NEWKING V2 EMA pullback",
            "phase": "research_window",
            "rule": "Prior V2 replay restricted entries to 10:30-14:30; this research reruns 09:15-15:15 with indicator warm-up and 15:20 square-off.",
            "source": "newking_v2.py entry window, overridden in memory by newking_research.py",
        },
    ]
    return comparisons, sensitivity, logic


def _prior_option_close(
    store: phase1.ReplayStore,
    index: str,
    symbol: str,
    session_date: date,
    timestamp: datetime,
    lag: int,
) -> float | None:
    key = (index, symbol, session_date)
    times = store.option_times.get(key, [])
    rows = store.option_series.get(key, [])
    pos = bisect_left(times, timestamp)
    target = timestamp - timedelta(minutes=lag)
    prior = bisect_left(times, target)
    if (
        pos >= len(times) or prior >= len(times)
        or times[pos] != timestamp or times[prior] != target
        or pos - prior != lag
        or not phase1._valid_option_bar(rows[prior], require_volume=True)
    ):
        return None
    return float(rows[prior]["close"])


def _breakout_trade_diagnostics(
    trades: Sequence[Mapping[str, object]],
    p1_store: phase1.ReplayStore,
    v2_store: v2.V2Store,
) -> list[dict[str, object]]:
    output: list[dict[str, object]] = []
    for trade in trades:
        if trade.get("setup") != "breakout_continuation":
            continue
        index = str(trade["index"])
        session_date = date.fromisoformat(str(trade["session_date"]))
        signal_time = _stamp(trade["signal_timestamp"])
        entry_time = _stamp(trade["entry_timestamp"])
        day = p1_store.days.get((index, session_date))
        v2_rows = v2_store.features.get((index, session_date), [])
        if day is None:
            continue
        times = [feature["timestamp"] for feature in day.features]
        position = bisect_left(times, signal_time)
        if position >= len(times) or times[position] != signal_time:
            continue
        v2_feature_map = {
            row["timestamp"]: row for row in v2_rows
        }
        feature = v2_feature_map.get(signal_time, {})
        side = str(trade["side"])
        spot_entry = _float(trade, "underlying_entry")
        ema21 = _float(feature, "fast_ema")
        mean = _float(feature, "mean_line")
        atr = _float(feature, "atr")
        prior3 = day.features[max(0, position - 3):position]
        breakout_level = (
            max(float(row["high"]) for row in prior3)
            if side == "CE" and len(prior3) == 3
            else min(float(row["low"]) for row in prior3)
            if side == "PE" and len(prior3) == 3
            else None
        )
        option_symbol = str(trade["option_symbol"])
        entry_raw = (
            _float(trade, "option_entry_raw")
            or _float(trade, "premium_entry_raw")
        )
        prior_premiums = {
            lag: _prior_option_close(
                p1_store, index, option_symbol, session_date, entry_time, lag
            )
            for lag in (1, 3, 5, 10)
        }
        underlying_lag = {
            lag: _index_roc(day.features, position, lag)
            for lag in (1, 3, 5, 10)
        }
        exit_time = _stamp(trade["exit_timestamp"])
        future_bars = [
            row for row in day.bars
            if entry_time < datetime.fromisoformat(row["timestamp"]) <= exit_time
        ]
        if side == "CE":
            underlying_mfe = (
                max(float(row["high"]) for row in future_bars) - (spot_entry or 0)
                if future_bars else None
            )
            underlying_mae = (
                (spot_entry or 0) - min(float(row["low"]) for row in future_bars)
                if future_bars else None
            )
        else:
            underlying_mfe = (
                (spot_entry or 0) - min(float(row["low"]) for row in future_bars)
                if future_bars else None
            )
            underlying_mae = (
                max(float(row["high"]) for row in future_bars) - (spot_entry or 0)
                if future_bars else None
            )
        reclaim_time = ""
        if breakout_level is not None:
            for bar in future_bars:
                close = float(bar["close"])
                if close <= breakout_level if side == "CE" else close >= breakout_level:
                    stamp = datetime.fromisoformat(bar["timestamp"])
                    if stamp <= entry_time + timedelta(minutes=3):
                        reclaim_time = stamp.isoformat(sep=" ")
                        break
        output.append({
            "scenario": trade.get("research_scenario", trade.get("scenario", "")),
            "index": index,
            "session_date": session_date.isoformat(),
            "side": side,
            "option_symbol": option_symbol,
            "signal_timestamp": signal_time.isoformat(sep=" "),
            "entry_timestamp": entry_time.isoformat(sep=" "),
            "entry_delay_minutes": (entry_time - signal_time).total_seconds() / 60,
            "net_pnl_inr": _float(trade, "net_pnl_inr"),
            "gross_pnl_before_costs_inr": _float(trade, "gross_pnl_before_costs_inr"),
            "slippage_cost_inr": _float(trade, "slippage_cost_inr"),
            "brokerage_taxes_charges_inr": _float(trade, "brokerage_taxes_charges_inr"),
            "exit_reason": trade.get("exit_reason"),
            "holding_minutes": _float(trade, "holding_minutes"),
            "premium_mfe_pct": (
                100 * _float(trade, "premium_mfe_pct")
                if _float(trade, "premium_mfe_pct") is not None else None
            ),
            "premium_mae_pct": (
                100 * _float(trade, "premium_mae_pct")
                if _float(trade, "premium_mae_pct") is not None else None
            ),
            "underlying_mfe_points": underlying_mfe,
            "underlying_mae_points": underlying_mae,
            "entry_distance_from_ema21_points": (
                spot_entry - ema21 if spot_entry is not None and ema21 is not None else None
            ),
            "entry_distance_from_ema21_atr": (
                (spot_entry - ema21) / atr
                if spot_entry is not None and ema21 is not None and atr else None
            ),
            "entry_distance_from_mean_line_pct": (
                (spot_entry - mean) / mean
                if spot_entry is not None and mean not in (None, 0) else None
            ),
            "mean_line_source": feature.get("mean_line_source"),
            "vwap_available": feature.get("mean_line_source") == "VWAP",
            "breakout_level": breakout_level,
            "breakout_distance_at_entry_atr": (
                (spot_entry - breakout_level) / atr * (1 if side == "CE" else -1)
                if spot_entry is not None and breakout_level is not None and atr else None
            ),
            "breakout_reclaimed_within_3m": bool(reclaim_time),
            "breakout_reclaim_timestamp": reclaim_time,
            "premium_return_before_entry_1m_pct": (
                (entry_raw / prior_premiums[1] - 1) * 100
                if entry_raw is not None and prior_premiums[1] else None
            ),
            "premium_return_before_entry_3m_pct": (
                (entry_raw / prior_premiums[3] - 1) * 100
                if entry_raw is not None and prior_premiums[3] else None
            ),
            "premium_return_before_entry_5m_pct": (
                (entry_raw / prior_premiums[5] - 1) * 100
                if entry_raw is not None and prior_premiums[5] else None
            ),
            "premium_return_before_entry_10m_pct": (
                (entry_raw / prior_premiums[10] - 1) * 100
                if entry_raw is not None and prior_premiums[10] else None
            ),
            "underlying_roc_1m_before_entry_pct": (
                underlying_lag[1] * 100 if underlying_lag[1] is not None else None
            ),
            "underlying_roc_3m_before_entry_pct": (
                underlying_lag[3] * 100 if underlying_lag[3] is not None else None
            ),
            "underlying_roc_5m_before_entry_pct": (
                underlying_lag[5] * 100 if underlying_lag[5] is not None else None
            ),
            "already_up_10pct_in_prior_5m": (
                entry_raw / prior_premiums[5] - 1 >= 0.10
                if entry_raw is not None and prior_premiums[5] else None
            ),
            "stopped_within_5m": (
                str(trade.get("exit_reason")) == "STOP_LOSS"
                and (_float(trade, "holding_minutes") or 0) <= 5
            ),
        })
    return output


def _time_of_day_analysis(
    full_trades: Sequence[Mapping[str, object]],
    restricted_trades: Sequence[Mapping[str, str]],
) -> list[dict[str, object]]:
    rows = [dict(row) for row in full_trades]
    for trade in restricted_trades:
        if trade.get("scenario") not in (
            "combined_A_hold_10m", "setup_breakout_continuation_A_10m",
            "setup_ema_pullback_continuation_A_10m",
        ):
            continue
        row = dict(trade)
        row["research_model"] = f"prior_window_{trade.get('scenario')}"
        row["research_scenario"] = f"prior_window_{trade.get('scenario')}"
        rows.append(row)
    models = sorted({
        str(row.get("research_scenario") or row.get("scenario") or "")
        for row in rows
    })
    output: list[dict[str, object]] = []
    for model in models:
        model_rows = [
            row for row in rows
            if str(row.get("research_scenario") or row.get("scenario") or "") == model
        ]
        for label, start, end in TIME_BINS:
            for index in ("ALL", "NIFTY", "SENSEX"):
                for expiry in ("ALL", "expiry", "non_expiry"):
                    subset = []
                    for row in model_rows:
                        try:
                            entry_time = _stamp(row["entry_timestamp"]).time()
                        except (KeyError, ValueError):
                            continue
                        row_expiry = (
                            "expiry" if _truth(row.get("expiry_day"))
                            else "non_expiry"
                        )
                        if (
                            start <= entry_time < end
                            and (index == "ALL" or row.get("index") == index)
                            and (expiry == "ALL" or row_expiry == expiry)
                        ):
                            subset.append(row)
                    output.append({
                        "scenario": model,
                        "time_bin": label,
                        "index": index,
                        "expiry_category": expiry,
                        **_summarize(subset),
                        "average_holding_minutes": round(
                            statistics.mean(
                                value for row in subset
                                if (value := _float(row, "holding_minutes")) is not None
                            ),
                            3,
                        ) if any(_float(row, "holding_minutes") is not None for row in subset) else None,
                        "average_time_to_mfe_minutes": round(
                            statistics.mean(
                                value for row in subset
                                if (value := _float(row, "time_to_mfe_minutes")) is not None
                            ),
                            3,
                        ) if any(_float(row, "time_to_mfe_minutes") is not None for row in subset) else None,
                    })
    return output


def _swing_stop(
    p1_store: phase1.ReplayStore,
    trade: Mapping[str, object],
    risk: float,
) -> tuple[float | None, str]:
    index = str(trade["index"])
    session_date = date.fromisoformat(str(trade["session_date"]))
    signal_time = _stamp(trade["signal_timestamp"])
    day = p1_store.days.get((index, session_date))
    if day is None:
        return None, "missing_index_day"
    times = [datetime.fromisoformat(row["timestamp"]) for row in day.bars]
    position = bisect_left(times, signal_time)
    if position >= len(times) or times[position] != signal_time or position < 4:
        return None, "insufficient_pre_signal_bars"
    entry = _float(trade, "underlying_entry")
    if entry is None:
        return None, "missing_underlying_entry"
    candidates = []
    for center in range(max(2, position - 20), position - 1):
        pivot = day.bars[center]
        neighbors = day.bars[center - 2:center + 3]
        if len(neighbors) != 5:
            continue
        if trade["side"] == "CE":
            pivot_low = float(pivot["low"])
            if pivot_low <= min(float(row["low"]) for row in neighbors):
                candidates.append(pivot_low)
        else:
            pivot_high = float(pivot["high"])
            if pivot_high >= max(float(row["high"]) for row in neighbors):
                candidates.append(pivot_high)
    if not candidates:
        return None, "no_two_bar_confirmed_swing_in_20_bar_lookback"
    swing = candidates[-1]
    stop = swing - 0.1 * risk if trade["side"] == "CE" else swing + 0.1 * risk
    distance = entry - stop if trade["side"] == "CE" else stop - entry
    if distance <= 0:
        return None, "swing_level_invalid"
    return stop, "two_bar_confirmed_swing_pivot"


def _signal_atr(
    p1_store: phase1.ReplayStore,
    trade: Mapping[str, object],
) -> float | None:
    key = (
        str(trade["index"]),
        date.fromisoformat(str(trade["session_date"])),
    )
    day = p1_store.days.get(key)
    if day is None:
        return None
    signal_time = _stamp(trade["signal_timestamp"])
    times = [feature["timestamp"] for feature in day.features]
    position = bisect_left(times, signal_time)
    if position >= len(times) or times[position] != signal_time:
        return None
    return _float(day.features[position], "atr14")


def _simulate_exit_configuration(
    source_trades: Sequence[Mapping[str, object]],
    p1_store: phase1.ReplayStore,
    *,
    stop_mode: str,
    target_r: float | None,
    max_hold_minutes: int,
    slippage: float,
    trailing: bool = False,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    ordered = sorted(source_trades, key=lambda row: _stamp(row["entry_timestamp"]))
    output: list[dict[str, object]] = []
    rejects: list[dict[str, object]] = []
    equity = INITIAL_CAPITAL
    available_after: datetime | None = None
    for source in ordered:
        entry_time = _stamp(source["entry_timestamp"])
        if available_after is not None and entry_time < available_after:
            rejects.append({
                "source_trade_id": source.get("trade_id"),
                "reason": "previous_replayed_position_still_open",
                "entry_timestamp": entry_time.isoformat(sep=" "),
            })
            continue
        index = str(source["index"])
        session_date = date.fromisoformat(str(source["session_date"]))
        side = str(source["side"])
        entry_spot = _float(source, "underlying_entry")
        entry_premium = _float(source, "option_entry_raw")
        lot_size = int(_float(source, "lot_size") or 0)
        lots = int(_float(source, "lots") or LOTS)
        quantity = lot_size * lots
        atr = _signal_atr(p1_store, source)
        if atr is None or atr <= 0:
            original_stop = (
                _float(source, "underlying_stop_initial")
                or _float(source, "underlying_stop")
            )
            atr = (
                abs(entry_spot - original_stop)
                if entry_spot is not None and original_stop is not None
                else None
            )
        if (
            entry_spot is None or entry_premium is None or atr is None
            or atr <= 0 or quantity <= 0
        ):
            rejects.append({
                "source_trade_id": source.get("trade_id"),
                "reason": "missing_entry_or_risk_data",
                "entry_timestamp": entry_time.isoformat(sep=" "),
            })
            continue
        if stop_mode == "confirmed_swing":
            initial_stop, stop_note = _swing_stop(p1_store, source, atr)
            if initial_stop is None:
                rejects.append({
                    "source_trade_id": source.get("trade_id"),
                    "reason": stop_note,
                    "entry_timestamp": entry_time.isoformat(sep=" "),
                })
                continue
            risk_distance = (
                entry_spot - initial_stop if side == "CE"
                else initial_stop - entry_spot
            )
        elif stop_mode.startswith("atr_"):
            factor = float(stop_mode.removeprefix("atr_"))
            risk_distance = atr * factor
            initial_stop = (
                entry_spot - risk_distance if side == "CE"
                else entry_spot + risk_distance
            )
            stop_note = f"{factor:g}_ATR"
        elif stop_mode == "trailing_1atr":
            risk_distance = atr
            initial_stop = (
                entry_spot - risk_distance if side == "CE"
                else entry_spot + risk_distance
            )
            stop_note = "1_ATR_trailing_stop"
        else:
            raise ValueError(f"Unknown stop mode: {stop_mode}")
        if risk_distance <= 0:
            rejects.append({
                "source_trade_id": source.get("trade_id"),
                "reason": "invalid_stop_distance",
                "entry_timestamp": entry_time.isoformat(sep=" "),
            })
            continue
        target = (
            entry_spot + risk_distance * target_r
            if side == "CE" and target_r is not None
            else entry_spot - risk_distance * target_r
            if target_r is not None
            else None
        )
        day = p1_store.days.get((index, session_date))
        if day is None:
            rejects.append({
                "source_trade_id": source.get("trade_id"),
                "reason": "missing_index_day",
                "entry_timestamp": entry_time.isoformat(sep=" "),
            })
            continue
        stop = initial_stop
        best_spot = entry_spot
        trigger_time: datetime | None = None
        exit_reason = ""
        for bar in day.bars:
            stamp = datetime.fromisoformat(bar["timestamp"])
            if stamp <= entry_time:
                continue
            if stamp.time() >= SQUARE_OFF:
                trigger_time = datetime.combine(session_date, SQUARE_OFF)
                exit_reason = "SESSION_SQUARE_OFF"
                break
            high, low = float(bar["high"]), float(bar["low"])
            stop_hit = low <= stop if side == "CE" else high >= stop
            target_hit = (
                high >= target if side == "CE" and target is not None
                else low <= target if target is not None
                else False
            )
            if stop_hit:
                trigger_time = stamp + timedelta(minutes=1)
                exit_reason = "TRAILING_STOP" if trailing else "STOP_LOSS"
                break
            if target_hit:
                trigger_time = stamp + timedelta(minutes=1)
                exit_reason = "TARGET"
                break
            if trailing:
                if side == "CE":
                    best_spot = max(best_spot, high)
                    stop = max(stop, best_spot - risk_distance)
                else:
                    best_spot = min(best_spot, low)
                    stop = min(stop, best_spot + risk_distance)
            elapsed = (stamp + timedelta(minutes=1) - entry_time).total_seconds() / 60
            if elapsed >= max_hold_minutes:
                trigger_time = stamp + timedelta(minutes=1)
                exit_reason = "TIME_EXIT"
                break
        if trigger_time is None:
            trigger_time = datetime.combine(session_date, SQUARE_OFF)
            exit_reason = "SESSION_SQUARE_OFF"
        symbol = str(source["option_symbol"])
        exit_row = phase1._find_option_row(
            p1_store,
            index=index,
            symbol=symbol,
            session_date=session_date,
            timestamp=trigger_time,
            max_delay_minutes=5,
        )
        if exit_row is None:
            rejects.append({
                "source_trade_id": source.get("trade_id"),
                "reason": "missing_executable_exit_quote",
                "exit_trigger_timestamp": trigger_time.isoformat(sep=" "),
            })
            continue
        raw_exit = float(exit_row["open"])
        entry_fill = entry_premium * (1 + slippage)
        exit_fill = raw_exit * (1 - slippage)
        gross = (raw_exit - entry_premium) * quantity
        slippage_cost = (entry_premium + raw_exit) * quantity * slippage
        entry_charges = option_order_charges(
            index=index, premium=entry_fill, quantity=quantity, is_buy=True,
        )["total_charges_inr"]
        exit_charges = option_order_charges(
            index=index, premium=exit_fill, quantity=quantity, is_buy=False,
        )["total_charges_inr"]
        net = (exit_fill - entry_fill) * quantity - entry_charges - exit_charges
        capital_required = entry_fill * quantity + entry_charges
        if capital_required > equity:
            rejects.append({
                "source_trade_id": source.get("trade_id"),
                "reason": "insufficient_capital_for_fixed_two_lot_position",
                "capital_required_inr": round(capital_required, 2),
                "available_equity_inr": round(equity, 2),
            })
            continue
        key = (index, symbol, session_date)
        option_rows = p1_store.option_series.get(key, [])
        option_times = p1_store.option_times.get(key, [])
        entry_position = bisect_left(option_times, entry_time)
        exit_time = datetime.fromisoformat(exit_row["timestamp"])
        exit_position = bisect_left(option_times, exit_time)
        option_path = [
            row for row in option_rows[entry_position:exit_position + 1]
            if phase1._valid_option_bar(row, require_volume=True)
        ]
        if option_path:
            maximum_bar = max(option_path, key=lambda row: float(row["high"]))
            max_premium = float(maximum_bar["high"])
            min_premium = min(float(row["low"]) for row in option_path)
            time_to_mfe = (
                datetime.fromisoformat(maximum_bar["timestamp"]) - entry_time
            ).total_seconds() / 60
            mfe_pct = (max_premium / entry_premium - 1) * 100
            mae_pct = (min_premium / entry_premium - 1) * 100
        else:
            time_to_mfe = mfe_pct = mae_pct = None
        holding = (exit_time - entry_time).total_seconds() / 60
        output.append({
            "source_trade_id": source.get("trade_id"),
            "index": index,
            "session_date": session_date.isoformat(),
            "side": side,
            "option_symbol": symbol,
            "expiry_day": source.get("expiry_day"),
            "stop_mode": stop_mode,
            "stop_note": stop_note,
            "stop_distance_points": round(risk_distance, 4),
            "target_r": target_r,
            "max_hold_minutes": max_hold_minutes,
            "trailing_stop": trailing,
            "entry_timestamp": entry_time.isoformat(sep=" "),
            "exit_timestamp": exit_time.isoformat(sep=" "),
            "exit_reason": exit_reason,
            "holding_minutes": round(holding, 3),
            "underlying_entry": entry_spot,
            "atr14_at_signal": atr,
            "underlying_stop_initial": initial_stop,
            "underlying_stop_final": stop,
            "underlying_target": target,
            "option_entry_raw": entry_premium,
            "option_exit_raw": raw_exit,
            "lot_size": lot_size,
            "lots": lots,
            "quantity": quantity,
            "capital_required_inr": round(capital_required, 2),
            "gross_pnl_before_costs_inr": round(gross, 2),
            "slippage_cost_inr": round(slippage_cost, 2),
            "brokerage_taxes_charges_inr": round(entry_charges + exit_charges, 2),
            "net_pnl_inr": round(net, 2),
            "premium_mfe_pct": round(mfe_pct, 4) if mfe_pct is not None else None,
            "premium_mae_pct": round(mae_pct, 4) if mae_pct is not None else None,
            "time_to_mfe_minutes": round(time_to_mfe, 3) if time_to_mfe is not None else None,
            "slippage_rate_per_side": slippage,
            "execution_quote_assumption": "next valid option candle open; quote approximates execution without bid/ask",
        })
        equity += net
        available_after = exit_time
    return output, rejects


def _stop_and_exit_research(
    p1_store: phase1.ReplayStore,
    source_trades: Sequence[Mapping[str, object]],
) -> dict[str, list[dict[str, object]]]:
    source = sorted(source_trades, key=lambda row: _stamp(row["entry_timestamp"]))
    configurations: list[tuple[str, float | None, int, float, bool]] = []
    for mode in ("atr_0.75", "atr_1", "atr_1.25", "atr_1.5", "atr_2", "confirmed_swing"):
        for target in (1.0, 1.5, 2.0):
            for hold in (3, 5, 10, 15):
                configurations.append((mode, target, hold, 0.0025, False))
    for hold in (3, 5, 10, 15):
        configurations.append(("trailing_1atr", None, hold, 0.0025, True))
    for mode in ("atr_1", "confirmed_swing"):
        for slippage in (0.005, 0.01):
            configurations.append((mode, 1.5, 10, slippage, False))

    all_trades: list[dict[str, object]] = []
    rejected: list[dict[str, object]] = []
    summaries: list[dict[str, object]] = []
    for mode, target, hold, slippage, trailing in configurations:
        trades, rejects = _simulate_exit_configuration(
            source, p1_store,
            stop_mode=mode,
            target_r=target,
            max_hold_minutes=hold,
            slippage=slippage,
            trailing=trailing,
        )
        scenario = f"{mode}_target_{target}_hold_{hold}m_slip_{slippage:.4f}"
        for row in trades:
            row["scenario"] = scenario
        for row in rejects:
            row["scenario"] = scenario
        all_trades.extend(trades)
        rejected.extend(rejects)
        session_count = len({str(row["session_date"]) for row in trades})
        session_dates = sorted({
            session_date.isoformat() for session_date in p1_store.sessions
        })
        day_low, day_high, total_sessions = _day_bootstrap_mean(
            trades, session_dates=session_dates
        )
        summaries.append({
            "scenario": scenario,
            "stop_mode": mode,
            "target_r": target,
            "max_hold_minutes": hold,
            "trailing_stop": trailing,
            "slippage_rate_per_side": slippage,
            "starting_capital_inr": INITIAL_CAPITAL,
            "session_count_in_replay": total_sessions,
            "session_count_with_trades": session_count,
            "zero_trade_session_count": max(0, total_sessions - session_count),
            "mean_daily_pnl_95ci_low_inr": round(day_low, 2) if day_low is not None else None,
            "mean_daily_pnl_95ci_high_inr": round(day_high, 2) if day_high is not None else None,
            **_summarize(trades),
            "rejected_trade_count": len(rejects),
            "capital_requirement_peak_inr": round(
                max((_float(row, "capital_required_inr") or 0 for row in trades), default=0), 2
            ),
        })
    recovery, survival = _stopped_trade_recovery(p1_store, source)
    return {
        "exit_research_trades": all_trades,
        "exit_research_summary": summaries,
        "exit_research_rejections": rejected,
        "stopped_trade_recovery": recovery,
        "stop_survival_sensitivity": survival,
    }


def _pivot_rejection_analysis(
    signal_rejections: Sequence[Mapping[str, object]],
    available_setups: Sequence[str],
) -> list[dict[str, object]]:
    candidates = [
        row for row in signal_rejections
        if row.get("setup") == "pivot_momentum"
    ]
    counts: dict[str, int] = defaultdict(int)
    for row in candidates:
        reasons = str(row.get("failed_conditions") or row.get("reject_reason") or "")
        for reason in {item.strip() for item in reasons.replace(",", "|").split("|") if item.strip()}:
            counts[reason] += 1
    result = [
        {
            "setup": "pivot_momentum",
            "setup_defined_in_v2": "pivot_momentum" in available_setups,
            "candidate_count": len(candidates),
            "rejection_condition": reason,
            "rejected_candidate_count": count,
            "share_of_pivot_candidates_pct": round(
                100 * count / len(candidates), 2
            ) if candidates else 0,
            "trades_executed": 0,
        }
        for reason, count in sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    ]
    if not result:
        reason = (
            "pivot_momentum_not_defined_in_v2_setups; no conditions were evaluated"
            if "pivot_momentum" not in available_setups
            else "no_raw_pivot_candidates_in_preserved_or_rebuilt_signal_log"
        )
        result.append({
            "setup": "pivot_momentum",
            "setup_defined_in_v2": "pivot_momentum" in available_setups,
            "candidate_count": 0,
            "rejection_condition": reason,
            "rejected_candidate_count": 0,
            "share_of_pivot_candidates_pct": None,
            "trades_executed": 0,
        })
    return result


def _dimension_breakdowns(
    trades: Sequence[Mapping[str, object]],
) -> list[dict[str, object]]:
    scenarios = sorted({str(row.get("research_scenario") or "") for row in trades})
    dimensions: list[dict[str, object]] = []
    for scenario in scenarios:
        subset = [row for row in trades if row.get("research_scenario") == scenario]
        for dimension, values in (
            ("index", ("NIFTY", "SENSEX")),
            ("side", ("CE", "PE")),
            ("expiry", ("expiry", "non_expiry")),
            ("period", ("november_development", "december_comparative", "other_archive")),
            ("moneyness", ("ATM", "ITM", "OTM", "one_step_ITM", "one_step_OTM", "two_step_OTM")),
        ):
            for value in values:
                group = [
                    row for row in subset
                    if (
                        str(row.get("index")) == value if dimension == "index"
                        else str(row.get("side")) == value if dimension == "side"
                        else ("expiry" if _truth(row.get("expiry_day")) else "non_expiry") == value
                        if dimension == "expiry"
                        else str(row.get("period")) == value if dimension == "period"
                        else str(row.get("moneyness") or row.get("strike_selection")) == value
                    )
                ]
                if group:
                    dimensions.append({
                        "scenario": scenario,
                        "dimension": dimension,
                        "value": value,
                        **_summarize(group),
                        "average_holding_minutes": round(
                            statistics.mean(
                                value for row in group
                                if (value := _float(row, "holding_minutes")) is not None
                            ), 3
                        ) if any(_float(row, "holding_minutes") is not None for row in group) else None,
                        "average_time_to_mfe_minutes": round(
                            statistics.mean(
                                value for row in group
                                if (value := _float(row, "time_to_mfe_minutes")) is not None
                            ), 3
                        ) if any(_float(row, "time_to_mfe_minutes") is not None for row in group) else None,
                    })
    return dimensions


def _preserved_output_review(
    inputs: Mapping[str, Sequence[Mapping[str, str]]],
) -> tuple[list[dict[str, object]], list[dict[str, object]], list[dict[str, object]]]:
    sources = (
        ("filter_ablation.csv", "filter_ablation"),
        ("configuration_summary.csv", "configuration_summary"),
        ("existing_newking_breakdowns.csv", "existing_breakdowns"),
        ("existing_newking_trade_diagnostics.csv", "existing_diagnostics"),
        ("exit_comparison.csv", "exit_comparison"),
        ("trade_log.csv", "v2_trades"),
        ("indicator_snapshot.csv", "indicator_snapshot"),
        ("rejected_signal.csv", "rejected_signal"),
        ("time_of_day_analysis.csv", "time_of_day"),
    )
    inventory: list[dict[str, object]] = []
    output_metrics: list[dict[str, object]] = []
    snapshot_conditions: list[dict[str, object]] = []
    for filename, key in sources:
        rows = list(inputs[key])
        columns = sorted({column for row in rows for column in row})
        inventory.append({
            "source_file": filename,
            "row_count": len(rows),
            "column_count": len(columns),
            "columns": "|".join(columns),
        })
        if key in ("configuration_summary", "filter_ablation", "exit_comparison", "time_of_day"):
            output_metrics.extend({
                "source_file": filename,
                **row,
            } for row in rows)
        elif key == "existing_breakdowns":
            output_metrics.extend({
                "source_file": filename,
                **row,
            } for row in rows)
        elif key in ("existing_diagnostics", "v2_trades"):
            group_key = (
                "configuration" if key == "existing_diagnostics"
                else "scenario"
            )
            groups: dict[str, list[Mapping[str, object]]] = defaultdict(list)
            for row in rows:
                groups[str(row.get(group_key) or "ALL")].append(row)
            for group_name, group_rows in groups.items():
                output_metrics.append({
                    "source_file": filename,
                    "group_by": group_key,
                    "group": group_name,
                    "row_count": len(group_rows),
                    **_summarize(group_rows),
                })
        elif key == "indicator_snapshot":
            conditions: dict[str, int] = defaultdict(int)
            for row in rows:
                for item in str(row.get("failed_conditions") or "").split("|"):
                    if item:
                        conditions[f"failed:{item}"] += 1
                if _truth(row.get("mandatory_pass")):
                    conditions["mandatory_pass"] += 1
            for condition, count in sorted(conditions.items()):
                snapshot_conditions.append({
                    "source_file": filename,
                    "condition": condition,
                    "snapshot_count": count,
                    "total_snapshots": len(rows),
                    "frequency_pct": round(100 * count / len(rows), 4) if rows else None,
                })
        elif key == "rejected_signal":
            grouped: dict[tuple[str, str], int] = defaultdict(int)
            for row in rows:
                grouped[(str(row.get("setup") or ""), str(row.get("reject_reason") or ""))] += 1
            for (setup, reason), count in grouped.items():
                output_metrics.append({
                    "source_file": filename,
                    "setup": setup,
                    "reject_reason": reason,
                    "rejected_count": count,
                })
    return inventory, output_metrics, snapshot_conditions


def _scenario_diagnostics(
    trades: Sequence[Mapping[str, object]],
) -> list[dict[str, object]]:
    output: list[dict[str, object]] = []
    for scenario in sorted({str(row.get("research_scenario") or "") for row in trades}):
        subset = [
            row for row in trades
            if row.get("research_scenario") == scenario
        ]
        summary = _summarize(subset)
        total_gross = 0.0
        slippage = 0.0
        for row in subset:
            gross = _float(row, "gross_pnl_before_costs_inr")
            if gross is None:
                gross = _float(row, "raw_pnl_before_costs_inr")
            if gross is None:
                raw_entry = _float(row, "option_entry_raw") or _float(row, "premium_entry_raw")
                raw_exit = _float(row, "option_exit_raw") or _float(row, "premium_exit_raw")
                quantity = _float(row, "quantity")
                if quantity is None:
                    quantity = (_float(row, "lot_size") or 0) * (_float(row, "lots") or LOTS)
                gross = (
                    (raw_exit - raw_entry) * quantity
                    if raw_entry is not None and raw_exit is not None else 0
                )
            total_gross += gross
            trade_slippage = _float(row, "slippage_cost_inr")
            if trade_slippage is None:
                raw_entry = _float(row, "option_entry_raw") or _float(row, "premium_entry_raw")
                raw_exit = _float(row, "option_exit_raw") or _float(row, "premium_exit_raw")
                quantity = _float(row, "quantity")
                if quantity is None:
                    quantity = (_float(row, "lot_size") or 0) * (_float(row, "lots") or LOTS)
                slip_rate = _float(row, "slippage_rate_per_side") or 0
                trade_slippage = (
                    (raw_entry + raw_exit) * quantity * slip_rate
                    if raw_entry is not None and raw_exit is not None else 0
                )
            slippage += trade_slippage
        fees = sum(
            _float(row, "brokerage_taxes_charges_inr")
            or _float(row, "total_charges_inr")
            or _float(row, "fees_inr")
            or 0
            for row in subset
        )
        holding = [
            value for row in subset
            if (value := _float(row, "holding_minutes")) is not None
        ]
        time_to_mfe = [
            value for row in subset
            if (value := _float(row, "time_to_mfe_minutes")) is not None
        ]
        mfe = [
            value for row in subset
            if (value := _float(row, "premium_mfe_pct")) is not None
        ]
        mae = [
            value for row in subset
            if (value := _float(row, "premium_mae_pct")) is not None
        ]
        capital = [
            value for row in subset
            if (value := _float(row, "capital_deployed_inr")) is not None
        ]
        output.append({
            "scenario": scenario,
            **summary,
            "gross_pnl_before_costs_inr": round(total_gross, 2),
            "slippage_cost_inr": round(slippage, 2),
            "brokerage_taxes_charges_inr": round(fees, 2),
            "expectancy_inr": round(statistics.mean(
                _float(row, "net_pnl_inr") or 0 for row in subset
            ), 2) if subset else 0,
            "average_holding_minutes": round(statistics.mean(holding), 3) if holding else None,
            "average_time_to_mfe_minutes": round(statistics.mean(time_to_mfe), 3) if time_to_mfe else None,
            "average_premium_mfe_pct": round(100 * statistics.mean(mfe), 4) if mfe else None,
            "average_premium_mae_pct": round(100 * statistics.mean(mae), 4) if mae else None,
            "peak_fixed_lot_capital_deployed_inr": round(max(capital), 2) if capital else None,
            "quote_execution_note": "Historical next-candle option opens; no bid/ask quotes; price fills are approximations.",
        })
    return output


def _md_table(
    rows: Sequence[Mapping[str, object]],
    columns: Sequence[tuple[str, str]],
    *,
    limit: int | None = None,
) -> str:
    selected = list(rows[:limit] if limit is not None else rows)
    if not selected:
        return "_No rows available._"
    header = "| " + " | ".join(label for label, _ in columns) + " |"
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
    return "\n".join((header, divider, *body))


def _report_markdown(
    *,
    inputs: Mapping[str, Sequence[Mapping[str, str]]],
    event_results: Mapping[str, Sequence[Mapping[str, object]]],
    all_day_summary: Sequence[Mapping[str, object]],
    all_day_trades: Sequence[Mapping[str, object]],
    verification: Sequence[Mapping[str, object]],
    filter_ablation: Sequence[Mapping[str, object]],
    filter_performance: Sequence[Mapping[str, object]],
    pullback_comparison: Sequence[Mapping[str, object]],
    pullback_outliers: Sequence[Mapping[str, object]],
    breakout_diagnostics: Sequence[Mapping[str, object]],
    event_capture: Sequence[Mapping[str, object]],
    stop_results: Mapping[str, Sequence[Mapping[str, object]]],
    time_analysis: Sequence[Mapping[str, object]],
    dimension_rows: Sequence[Mapping[str, object]],
    predictor_metrics: Sequence[Mapping[str, object]],
    matched_rows: Sequence[Mapping[str, object]],
    event_panel_stats: Mapping[str, int],
    start_date: date,
    end_date: date,
) -> str:
    def summary_for(name: str) -> Mapping[str, object] | None:
        return next((row for row in all_day_summary if row.get("scenario") == name), None)

    all_events = next(
        (
            row for row in event_results["event_summary"]
            if row.get("label") == "10pct_5m"
            and row.get("breakdown_dimension") == "ALL"
        ),
        {},
    )
    rank = sorted(
        (
            row for row in predictor_metrics
            if row.get("label") == "10pct_5m"
        ),
        key=lambda row: (
            float(row.get("q_value_bh") or 1),
            -float(row.get("lift_when_true") or 0),
        ),
    )
    robust_rank = [
        row for row in rank
        if (_float(row, "q_value_bh") or 1) < 0.05
        and (_float(row, "lift_when_true") or 0) > 1
        and (_float(row, "session_bootstrap_risk_difference_95ci_low_pct_points") or 0) > 0
    ]
    filter_hurts = sorted(
        filter_ablation,
        key=lambda row: float(row.get("net_delta_vs_baseline_inr") or 0),
        reverse=True,
    )
    primary_scenarios = [
        "existing_NEWKING_full_session_0.25pct_slippage",
        "standalone_pullback_full_session_0.25pct_slippage",
        "v2_combined_full_session_0.25pct_slippage",
        "v2_breakout_full_session_0.25pct_slippage",
        "v2_first_pullback_full_session_0.25pct_slippage",
        "v2_causal_early_entry_0.25pct_slippage",
        "v2_combined_one_step_itm_0.25pct_slippage",
    ]
    strategy_rows = [
        row for name in primary_scenarios
        if (row := summary_for(name)) is not None
    ]
    primary_breakout_diagnostics = [
        row for row in breakout_diagnostics
        if row.get("scenario") == "v2_breakout_full_session_0.25pct_slippage"
    ]
    breakout_late = sum(
        _truth(row.get("already_up_10pct_in_prior_5m"))
        for row in primary_breakout_diagnostics
    )
    breakout_valid = sum(
        row.get("already_up_10pct_in_prior_5m") is not None
        and str(row.get("already_up_10pct_in_prior_5m")).strip() != ""
        for row in primary_breakout_diagnostics
    )
    breakout_reclaimed = sum(
        _truth(row.get("breakout_reclaimed_within_3m"))
        for row in primary_breakout_diagnostics
    )
    stopped = stop_results.get("stopped_trade_recovery", ())
    recovered = sum(
        _truth(row.get("original_target_reached_within_15m_after_stop"))
        for row in stopped
    )
    time_scenario = "v2_combined_full_session_0.25pct_slippage"
    time_rows = [
        row for row in time_analysis
        if row.get("scenario") == time_scenario
        and row.get("index") == "ALL"
        and row.get("expiry_category") == "ALL"
    ]
    key_time_rows = sorted(
        time_rows,
        key=lambda row: next(
            (i for i, (label, _, _) in enumerate(TIME_BINS) if label == row.get("time_bin")),
            999,
        ),
    )
    all_v2_research = [
        row for row in all_day_trades
        if row.get("research_model") == "v2_combined"
        and (_float(row, "slippage_rate_per_side") or 0) == 0.0025
    ]
    capital_peak = max(
        (_float(row, "capital_deployed_inr") or 0 for row in all_v2_research),
        default=0,
    )
    legacy_10_5 = [
        row for row in event_results["legacy_event_reproduction"]
        if row.get("label") in ("10% within 5 minutes", "10pct_5m")
        or (
            row.get("event_unit") in ("underlying", "underlying_event")
            and row.get("label") in ("10pct_5m", "10% within 5 minutes")
        )
    ]
    comparison_types = defaultdict(int)
    for row in pullback_comparison:
        comparison_types[str(row.get("v2_match_status") or row.get("comparison_type"))] += 1
    winner_removal = {
        int(row["removed_largest_winners"]): row for row in pullback_outliers
    }

    report = [
        "# NEWKING Historical Research Report",
        "",
        f"- Archive window: {start_date.isoformat()} through {end_date.isoformat()}",
        "- Instruments: NIFTY and SENSEX options; paper-only historical analysis.",
        "- Data split: November–December are development/comparative data; no unseen out-of-sample period was available.",
        "- Execution: next valid option candle open, historical contract lot size, existing transaction-cost conventions, and adverse slippage applied per side. No historical bid/ask quotes exist, so fills are approximations.",
        "- Starting capital: ₹40,000; all strategy changes are in-memory research simulations only. No live orders or strategy files modified.",
        "",
        "## Executive conclusion",
        "",
        "This archive does not establish a statistically validated edge. It is finite development data with correlated minute/strike observations, multiple tested features and configurations, and no genuinely unseen validation period. Do not treat the best in-sample row as proof of profitability or build NEWKING V3 from these results alone.",
        (
            f"For the freshly reconstructed 10%/5m event definition there were {all_events.get('successful_opportunities', 0)} qualifying opportunity labels from {all_events.get('opportunities', 0)} eligible samples "
            f"({all_events.get('base_probability_pct', 'n/a')}% base rate); the underlying-event deduplicated count is {all_events.get('deduplicated_underlying_event_count', 0)}. "
            f"The preserved prior study count is reported separately ({legacy_10_5[0].get('event_count') if legacy_10_5 else 'not found'}), not forced to match."
        ),
        "",
        "## 1. Preserved NEWKING V2 outputs and filters",
        "",
        "All requested preserved CSVs were read and inventoried in `preserved_output_inventory.csv`; their summary rows are retained in `preserved_output_review.csv`. `filter_condition_performance.csv` compares realized trades where observable conditions agreed/disagreed. Mandatory filters that reject a signal cannot have a realized P&L for the rejected observation; `filter_ablation.csv` therefore reports the closest available counterfactual, with its added/removed trade count.",
        "Pivot-momentum could not be diagnosed gate-by-gate: the preserved NEWKING V2 implementation does not define `pivot_momentum` in its configured setups. `pivot_rejection_analysis.csv` records this explicitly; zero trades are not evidence that a defined setup failed its filters.",
        "",
        _md_table(
            filter_hurts,
            (
                ("Filter removed", "filter"),
                ("Trades", "ablation_trades"),
                ("Net P&L after removal", "ablation_net_pnl_inr"),
                ("Change vs baseline", "net_delta_vs_baseline_inr"),
                ("Interpretation", "interpretation"),
            ),
        ),
        "",
        "Realized trade performance by indicator state (unavailable conditions are not coerced to false):",
        "",
        _md_table(
            sorted(
                filter_performance,
                key=lambda row: float(row.get("trades") or 0),
                reverse=True,
            ),
            (
                ("Indicator", "indicator_condition"),
                ("State", "condition_status"),
                ("N", "trades"),
                ("Net P&L", "net_pnl_inr"),
                ("PF", "profit_factor"),
                ("Win %", "win_rate_pct"),
            ),
            limit=16,
        ),
        "",
        "## 2. Option-momentum event study",
        "",
        f"The opportunity panel contains {event_panel_stats['opportunity_count']} eligible signal-time/contract observations. The first entry is the next valid option candle open at premium ≥₹20; stale, partial, missing, invalid, and zero-volume bars are excluded. Event labels use subsequent option closes net of the configured one-side slippage assumption; those future values are labels only and never enter feature construction.",
        "",
        "The table below gives the overall event denominator and deduplicated counts. Full instrument, CE/PE, moneyness, expiry, November/December breakdowns and uncertainty bounds are in `event_summary.csv`.",
        "",
        _md_table(
            [
                row for row in event_results["event_summary"]
                if row.get("breakdown_dimension") == "ALL"
            ],
            (
                ("Label", "label"),
                ("Opportunities", "opportunities"),
                ("Events", "successful_opportunities"),
                ("Base %", "base_probability_pct"),
                ("95% session CI low", "session_bootstrap_probability_95_low_pct"),
                ("95% session CI high", "session_bootstrap_probability_95_high_pct"),
                ("Contract events", "deduplicated_contract_event_count"),
                ("Underlying events", "deduplicated_underlying_event_count"),
            ),
        ),
        "",
        "Top 10%/5m feature associations are ranked by Benjamini–Hochberg adjusted p-value and lift. The risk-difference interval is resampled by session; p-values are approximate two-proportion tests and may still overstate evidence because minutes and strikes within a session are correlated.",
        "",
        _md_table(
            rank,
            (
                ("Feature", "predictor"),
                ("N", "opportunities"),
                ("Base %", "base_event_probability_pct"),
                ("Feature true event %", "event_probability_when_true_pct"),
                ("Feature false event %", "event_probability_when_false_pct"),
                ("Lift", "lift_when_true"),
                ("Recall %", "recall_pct"),
                ("FPR %", "false_positive_rate_pct"),
                ("BH q", "q_value_bh"),
            ),
            limit=15,
        ),
        "",
        (
            "Features that passed the conservative screen (q<0.05, lift>1, and positive lower session-bootstrap risk-difference bound): "
            + (", ".join(str(row["predictor"]) for row in robust_rank) if robust_rank else "none")
            + "."
        ),
        "Matched feature prevalence against unsuccessful near-misses and ordinary opportunities is exported to `matched_event_comparison.csv`; exact matching strata are index, side, period, moneyness, expiry proximity, half-hour bucket and premium bucket. `event_population_comparison.csv` separates success, near-miss and ordinary observations.",
        "",
        _md_table(
            sorted(
                [
                    row for row in matched_rows
                    if row.get("label") == "10pct_5m"
                    and row.get("control_population") == "ordinary_opportunity"
                    and row.get("matched_events", 0)
                ],
                key=lambda row: float(row.get("matched_prevalence_lift") or 0),
                reverse=True,
            ),
            (
                ("Feature", "predictor"),
                ("Matched strata", "matched_strata"),
                ("Events", "matched_events"),
                ("Event frequency %", "event_condition_frequency_pct"),
                ("Control frequency %", "matched_control_condition_frequency_pct"),
                ("Matched lift", "matched_prevalence_lift"),
            ),
            limit=10,
        ),
        "",
        "Explosive-move capture rates use only events with a recorded first threshold-crossing close and count a capture when the corresponding trade was already open and remained open through that crossing. Same-contract and same-index/side any-contract rates are separate; full details are in `explosive_move_capture.csv`.",
        "",
        _md_table(
            [
                row for row in event_capture
                if row.get("label") == "10pct_5m"
                and row.get("event_unit") == "underlying"
            ],
            (
                ("Scenario", "scenario"),
                ("Events", "deduplicated_events_with_observed_hit_time"),
                ("Captured same contract", "captured_same_option_contract"),
                ("Same-contract %", "capture_rate_same_contract_pct"),
                ("Captured any contract", "captured_same_index_side_any_contract"),
                ("Any-contract %", "capture_rate_any_contract_pct"),
            ),
        ),
        "",
        "## 3. Original pullback versus NEWKING V2",
        "",
        "The original 14-trade pullback is reconstructed using its archived exact configuration and compared with full-session V2 EMA pullback trades. Matches within five signal minutes are approximate observational matches, not proof that the two entries are identical. Reasons for rejected matches and extra V2 trades are in `pullback_opportunity_comparison.csv`.",
        "",
        _md_table(
            [
                {"removed_largest_winners": count, **row}
                for count, row in winner_removal.items()
            ],
            (
                ("Removed top winners", "removed_largest_winners"),
                ("Remaining trades", "remaining_trades"),
                ("Net P&L", "net_pnl_inr"),
                ("PF", "profit_factor"),
                ("Win rate %", "win_rate_pct"),
            ),
        ),
        (
            f"Outlier sensitivity: after excluding the largest two original pullback winners, the remaining net P&L is ₹{winner_removal.get(2, {}).get('net_pnl_inr', 'n/a')}; the positive baseline is therefore not robust to its two best trades."
        ),
        "",
        _md_table(
            [
                row for row in all_day_summary
                if row.get("scenario") in (
                    "standalone_pullback_full_session_0.25pct_slippage",
                    "v2_first_pullback_full_session_0.25pct_slippage",
                )
            ],
            (
                ("Scenario", "scenario"),
                ("Trades", "trades"),
                ("Net P&L", "net_pnl_inr"),
                ("PF", "profit_factor"),
                ("Max DD", "max_drawdown_inr"),
                ("Win %", "win_rate_pct"),
                ("Mean hold (min)", "average_holding_minutes"),
            ),
        ),
        "",
        "The complete reconstructed entry/exit rules and the reasons that matched opportunities differ are in `pullback_logic.csv` and `pullback_opportunity_comparison.csv`. The reproduction checks in `baseline_reproduction.csv` disclose whether original counts and P&L were exactly recovered before the session window was expanded.",
        "",
        _md_table(
            verification,
            (
                ("Replay", "model"),
                ("Source N", "source_trades"),
                ("Replayed N", "replayed_trades"),
                ("Source net", "source_net_pnl_inr"),
                ("Replay net", "replayed_net_pnl_inr"),
                ("Count match", "trade_count_match"),
                ("P&L match", "net_pnl_match"),
            ),
        ),
        "",
        "## 4. Breakout continuation and entry timing",
        "",
        f"In the breakout trade diagnostics, {breakout_late} of {breakout_valid} trades ({100 * breakout_late / breakout_valid if breakout_valid else 0:.1f}%) had already gained at least 10% premium in the prior five minutes at entry; {breakout_reclaimed} were reclaimed through the prior breakout level within three minutes. These are descriptive diagnostics of the executed sample. Full gross P&L, cost, MFE/MAE, EMA/VWAP distance, prior premium return and time-to-MFE fields are in `breakout_trade_diagnostics.csv`.",
        "",
        _md_table(
            [
                row for row in all_day_summary
                if row.get("scenario") in (
                    "v2_breakout_full_session_0.25pct_slippage",
                    "v2_causal_early_entry_0.25pct_slippage",
                    "v2_first_pullback_full_session_0.25pct_slippage",
                )
            ],
            (
                ("Scenario", "scenario"),
                ("Trades", "trades"),
                ("Gross P&L", "gross_pnl_before_costs_inr"),
                ("Slippage", "slippage_cost_inr"),
                ("Charges", "brokerage_taxes_charges_inr"),
                ("Net P&L", "net_pnl_inr"),
                ("PF", "profit_factor"),
                ("Average MFE %", "average_premium_mfe_pct"),
                ("Average MAE %", "average_premium_mae_pct"),
                ("Avg time to MFE", "average_time_to_mfe_minutes"),
            ),
        ),
        "",
        "The causal early-entry candidate uses only the completed bar and its previously known 3-bar level. It is a research comparator, not an automatically adopted strategy.",
        "The pre-breakout-proximity rule generated zero candidate entries after applying its independent trend, confirmation, directional-candle and proximity conditions. This is a low-frequency/overly restrictive result, not evidence that no early-momentum opportunity exists.",
        "",
        "## 5. Stops, recovery and exits",
        "",
        f"The original V1 `hold_10m` log contains {len([row for row in inputs['v1_trades'] if row.get('configuration') == 'hold_10m'])} trades; {len(stopped)} were stopped and {recovered} reached their original underlying target within 15 minutes of entry under the replayed path. Recovery prices and maximum adverse extension are in `stopped_trade_recovery.csv`. Expanded-stop survival is candle-range based and can overstate survivability if a bar crossed both stop and recovery levels.",
        "",
        "All trades, not only stop-outs, were replayed across 0.75/1/1.25/1.5/2 ATR stops, confirmed swing stops, 1R/1.5R/2R targets, 3/5/10/15-minute time exits, and trailing stops. Lot size and two-lot quantity are fixed to keep option notional comparable; because underlying stop distances vary, monetary risk is not exactly equal. Results and skipped executions are in `exit_research_summary.csv` and `exit_research_rejections.csv`.",
        "",
        _md_table(
            sorted(
                stop_results.get("exit_research_summary", ()),
                key=lambda row: float(row.get("net_pnl_inr") or 0),
                reverse=True,
            ),
            (
                ("Scenario", "scenario"),
                ("N", "trades"),
                ("Net P&L", "net_pnl_inr"),
                ("PF", "profit_factor"),
                ("Max DD", "max_drawdown_inr"),
                ("Stop", "stop_mode"),
                ("Target R", "target_r"),
                ("Hold min", "max_hold_minutes"),
                ("Skipped", "rejected_trade_count"),
            ),
            limit=8,
        ),
        "",
        "## 6. Full-session, expiry and time-of-day results",
        "",
        _md_table(
            strategy_rows,
            (
                ("Scenario", "scenario"),
                ("N", "trades"),
                ("Net P&L", "net_pnl_inr"),
                ("PF", "profit_factor"),
                ("Max DD", "max_drawdown_inr"),
                ("Win %", "win_rate_pct"),
                ("Expectancy", "expectancy_inr"),
                ("Avg hold", "average_holding_minutes"),
                ("Avg time to MFE", "average_time_to_mfe_minutes"),
                ("Daily P&L CI low", "mean_daily_pnl_95ci_low_inr"),
                ("Daily P&L CI high", "mean_daily_pnl_95ci_high_inr"),
            ),
        ),
        "",
        _md_table(
            key_time_rows,
            (
                ("Entry time", "time_bin"),
                ("N", "trades"),
                ("Net P&L", "net_pnl_inr"),
                ("PF", "profit_factor"),
                ("Win %", "win_rate_pct"),
                ("Avg hold", "average_holding_minutes"),
                ("Avg time to MFE", "average_time_to_mfe_minutes"),
            ),
        ),
        "",
        f"Instrument, CE/PE, expiry/non-expiry and November/December splits are available in {len(dimension_rows)} dimension rows in `strategy_dimension_breakdowns.csv`. Time-of-day summaries include expiry and non-expiry separately in `time_of_day_analysis.csv`. NIFTY and SENSEX do not share an assumed identical lot size; each trade uses its contract row's lot size.",
        "",
        "## 7. Execution, costs and capital",
        "",
        f"For the full-session V2 ATM combined replay at 0.25% adverse slippage per side, maximum observed two-lot premium capital deployed was ₹{capital_peak:,.2f} before consideration of quote spread. The report includes 0.25%, 0.50% and 1.00% adverse slippage sensitivity. Because no bid/ask data are present, neither spread nor queue/market impact is directly simulated; displayed next-candle-open fills remain approximations.",
        f"VWAP was available for {event_panel_stats['vwap_available_count']} of {event_panel_stats['opportunity_count']} event opportunities; option relative volume was computable for {event_panel_stats['relative_volume_available_count']}. Missing values are retained as missing, not filled with favorable defaults.",
        "",
        "## 8. Answers to the requested research questions",
        "",
        "1. **Indicators that improve results:** use the measured ablation and matched event tables; only features passing the session-bootstrap/FDR screen are candidates, not proven edges.",
        "2. **Indicators to remove:** filters whose removal improves the archived V2 result are listed in the ablation table. No blanket removal is justified without a fresh validation period.",
        "3. **Conditions preceding large moves:** see top feature rankings and event/control prevalence; categories without enough reliable data remain unavailable.",
        "4. **Predictive versus ordinary opportunities:** matched comparisons are reported separately for ordinary and near-miss controls, with base rates and sample counts.",
        "5. **Late entries:** breakout diagnostics quantify premium appreciation before entry and proximity to the previous breakout level; the causal early-entry comparator is shown separately.",
        "6. **Stops:** stopped-trade recovery and all-trade stop replay tables show how often wider stops survive and the cost of their larger excursions.",
        "7. **Transaction costs:** gross, adverse slippage and brokerage/taxes are separate in strategy summaries. Costs materially change outcomes whenever the reported net differs from gross.",
        "8. **Best hours:** no hour is selected solely by its highest P&L; sample size, expiry split, and session consistency must be considered together.",
        "9. **Strike selection:** event outcomes are split across ATM/one-step ITM/one-step OTM/two-step OTM. Full strategy replays compare ATM and one-step ITM (the untouched V2 execution selector supports these); OTM full-strategy fills are not claimed.",
        "10. **Why original pullback differed:** exact logic, entry time, matches, V2 rejected candidates, exit differences and window impact are exported in the pullback comparison files.",
        "11. **Setup for forward testing:** no setup is recommended as validated. If any candidate has positive matched lift and stable session results, it merits paper forward observation only after pre-registering rules.",
        "12. **NEWKING V3:** evidence is insufficient to implement V3. November–December are development data and cannot serve as unseen out-of-sample validation.",
        "",
        "## Reproducibility and caveats",
        "",
        "- Source files are read-only; outputs are written only under the selected research output directory.",
        "- Missing candles and stale/invalid option bars are rejected; indicators are not synthesized where source fields are missing.",
        "- Feature construction is causal at the signal timestamp. Outcome prices are used only for labels or post-entry trade replay.",
        "- Exploratory feature tests use BH adjustment and session-cluster bootstrap intervals, but the small number of sessions and correlated contracts limit inferential strength.",
        "- A partial/incomplete final session is retained only where valid bars exist and is flagged in `event_coverage.csv`.",
        "- The full feature panel, event-level contracts, underlying clusters, trade logs, rejection logs and configs are available as CSVs alongside this report.",
        "",
    ]
    return "\n".join(report)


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
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(
            f"Research output directory is not empty: {output_dir}. "
            "Choose a new --output-dir to preserve prior results."
        )
    output_dir.mkdir(parents=True, exist_ok=True)

    inputs = _read_inputs()
    data = load_replay_data(
        candle_dir=candle_dir,
        instrument_master=instrument_master,
        start_date=start_date,
        end_date=end_date,
    )
    p1_store = phase1._build_store(data)
    config = v2._read_config(v2.DEFAULT_CONFIG)
    v2_store = v2._build_store(data, config)
    by_setup, v2_signal_rejections, v2_snapshots = v2._generate_signals(
        v2_store, config
    )

    filter_ablation, filter_performance = _filter_research(inputs)
    event_results = _event_research(data, p1_store, v2_store, inputs)
    event_panel_stats = {
        "opportunity_count": len(event_results["opportunity_panel"]),
        "vwap_available_count": sum(
            row.get("vwap_source") == "VWAP"
            for row in event_results["opportunity_panel"]
        ),
        "relative_volume_available_count": sum(
            _float(row, "option_relative_volume_20") is not None
            for row in event_results["opportunity_panel"]
        ),
    }
    trade_rows, scenario_rows, execution_rows, verification_rows = _all_day_research(
        data,
        p1_store,
        v2_store,
        by_setup,
        config,
        inputs,
    )
    replay_rejections = [
        {"source": "signal_generation", **row}
        for row in v2_signal_rejections
    ] + [
        {"source": "paper_replay", **row}
        for row in execution_rows
    ]
    pullback_comparison, pullback_outliers, pullback_logic = _pullback_comparison(
        inputs, trade_rows, replay_rejections
    )
    breakout_diagnostics = _breakout_trade_diagnostics(
        trade_rows, p1_store, v2_store
    )
    breakout_diagnostics.extend(
        _breakout_trade_diagnostics(
            [
                row for row in inputs["v2_trades"]
                if row.get("scenario") == "setup_breakout_continuation_A_10m"
            ],
            p1_store,
            v2_store,
        )
    )
    v1_source_trades = [
        row for row in inputs["v1_trades"]
        if row.get("configuration") == "hold_10m"
    ]
    stop_results = _stop_and_exit_research(p1_store, v1_source_trades)
    event_capture = _explosive_move_capture(
        event_results["underlying_events"] + event_results["contract_events"],
        trade_rows,
    )
    time_analysis = _time_of_day_analysis(
        trade_rows, inputs["v2_trades"]
    )
    dimensions = _dimension_breakdowns(trade_rows)
    scenario_diagnostics = _scenario_diagnostics(trade_rows)
    diagnostic_by_scenario = {
        str(row["scenario"]): row for row in scenario_diagnostics
    }
    scenario_diagnostics = [
        {
            **diagnostic_by_scenario.get(str(row["scenario"]), {}),
            **row,
        }
        for row in scenario_rows
    ]
    pivot_rejections = _pivot_rejection_analysis(
        v2_signal_rejections, v2.SETUPS
    )
    inventory, preserved_review, snapshot_conditions = _preserved_output_review(inputs)

    paths = {
        "report": output_dir / "research_report.md",
        "opportunity_panel": output_dir / "event_opportunity_panel.csv",
        "event_coverage": output_dir / "event_coverage.csv",
        "contract_events": output_dir / "event_level_contracts.csv",
        "underlying_events": output_dir / "underlying_event_clusters.csv",
        "event_summary": output_dir / "event_summary.csv",
        "predictor_metrics": output_dir / "feature_predictive_metrics.csv",
        "matched_comparison": output_dir / "matched_event_comparison.csv",
        "event_populations": output_dir / "event_population_comparison.csv",
        "event_capture": output_dir / "explosive_move_capture.csv",
        "legacy_reproduction": output_dir / "legacy_event_count_reproduction.csv",
        "filter_ablation": output_dir / "filter_ablation_analysis.csv",
        "filter_performance": output_dir / "filter_condition_performance.csv",
        "preserved_inventory": output_dir / "preserved_output_inventory.csv",
        "preserved_review": output_dir / "preserved_output_review.csv",
        "snapshot_conditions": output_dir / "indicator_snapshot_frequency.csv",
        "baseline_reproduction": output_dir / "baseline_reproduction.csv",
        "strategy_summary": output_dir / "strategy_summary.csv",
        "strategy_trades": output_dir / "strategy_trade_log.csv",
        "strategy_rejections": output_dir / "strategy_rejection_log.csv",
        "strategy_dimensions": output_dir / "strategy_dimension_breakdowns.csv",
        "time_of_day": output_dir / "time_of_day_analysis.csv",
        "pullback_comparison": output_dir / "pullback_opportunity_comparison.csv",
        "pullback_outliers": output_dir / "pullback_outlier_sensitivity.csv",
        "pullback_logic": output_dir / "pullback_logic.csv",
        "breakout_diagnostics": output_dir / "breakout_trade_diagnostics.csv",
        "pivot_rejections": output_dir / "pivot_rejection_analysis.csv",
        "exit_summary": output_dir / "exit_research_summary.csv",
        "exit_trades": output_dir / "exit_research_trades.csv",
        "exit_rejections": output_dir / "exit_research_rejections.csv",
        "stopped_recovery": output_dir / "stopped_trade_recovery.csv",
        "stop_survival": output_dir / "stop_survival_sensitivity.csv",
        "assumptions": output_dir / "assumptions.csv",
        "manifest": output_dir / "run_manifest.json",
    }

    output_tables: dict[str, Sequence[Mapping[str, object]]] = {
        "opportunity_panel": event_results["opportunity_panel"],
        "event_coverage": event_results["event_coverage"],
        "contract_events": event_results["contract_events"],
        "underlying_events": event_results["underlying_events"],
        "event_summary": event_results["event_summary"],
        "predictor_metrics": event_results["predictor_metrics"],
        "matched_comparison": event_results["matched_comparison"],
        "event_populations": event_results["event_populations"],
        "event_capture": event_capture,
        "legacy_reproduction": event_results["legacy_event_reproduction"],
        "filter_ablation": filter_ablation,
        "filter_performance": filter_performance,
        "preserved_inventory": inventory,
        "preserved_review": preserved_review,
        "snapshot_conditions": snapshot_conditions,
        "baseline_reproduction": verification_rows,
        "strategy_summary": scenario_diagnostics,
        "strategy_trades": trade_rows,
        "strategy_rejections": replay_rejections,
        "strategy_dimensions": dimensions,
        "time_of_day": time_analysis,
        "pullback_comparison": pullback_comparison,
        "pullback_outliers": pullback_outliers,
        "pullback_logic": pullback_logic,
        "breakout_diagnostics": breakout_diagnostics,
        "pivot_rejections": pivot_rejections,
        "exit_summary": stop_results["exit_research_summary"],
        "exit_trades": stop_results["exit_research_trades"],
        "exit_rejections": stop_results["exit_research_rejections"],
        "stopped_recovery": stop_results["stopped_trade_recovery"],
        "stop_survival": stop_results["stop_survival_sensitivity"],
    }
    for name, rows in output_tables.items():
        _write_csv(paths[name], rows)

    assumptions = [
        {"assumption": "execution", "value": "Buy/sell using the next valid option candle open after signal/exit trigger; no bid/ask history, so approximate."},
        {"assumption": "minimum_premium", "value": "₹20 option open for event labels; established strategies retain their source minimum-premium rules."},
        {"assumption": "lot_sizing", "value": "Two historical contract lots, using archived contract-specific lot size."},
        {"assumption": "capital", "value": f"₹{INITIAL_CAPITAL:.2f} starting capital."},
        {"assumption": "slippage", "value": "Adverse 0.25%, 0.50%, 1.00% per side for the strategy replays; event labels use 0.25% per side."},
        {"assumption": "fees", "value": "Existing option_order_charges model; buy and sell legs charged separately."},
        {"assumption": "event_labels", "value": "Future maximum close return over 3/5/10/15 minutes; labels are never used as entry features."},
        {"assumption": "event_deduplication", "value": "Earliest qualifying opportunity per overlapping horizon cluster; contract-level clusters by option symbol, underlying clusters by index/side/session."},
        {"assumption": "data_split", "value": "November and December are development/comparative data; no unseen out-of-sample validation."},
        {"assumption": "missing_quotes", "value": "Reject missing, stale/non-contiguous, partial, invalid, zero-volume option candles; no success-shaped fallback."},
        {"assumption": "multiple_comparisons", "value": "BH adjustment across measured feature tests; session-resampled confidence intervals are also reported."},
    ]
    _write_csv(paths["assumptions"], assumptions)

    report_text = _report_markdown(
        inputs=inputs,
        event_results=event_results,
        all_day_summary=scenario_diagnostics,
        all_day_trades=trade_rows,
        verification=verification_rows,
        filter_ablation=filter_ablation,
        filter_performance=filter_performance,
        pullback_comparison=pullback_comparison,
        pullback_outliers=pullback_outliers,
        breakout_diagnostics=breakout_diagnostics,
        event_capture=event_capture,
        stop_results=stop_results,
        time_analysis=time_analysis,
        dimension_rows=dimensions,
        predictor_metrics=event_results["predictor_metrics"],
        matched_rows=event_results["matched_comparison"],
        event_panel_stats=event_panel_stats,
        start_date=start_date,
        end_date=end_date,
    )
    paths["report"].write_text(report_text, encoding="utf-8")
    manifest = {
        "report_version": REPORT_VERSION,
        "date_range": [start_date.isoformat(), end_date.isoformat()],
        "candle_dir": str(candle_dir),
        "instrument_master": str(instrument_master),
        "session_count": len(data.sessions),
        "complete_session_count": sum(complete for _, _, complete in data.sessions),
        "incomplete_session_dates": [
            session_date.isoformat()
            for session_date, _, complete in data.sessions if not complete
        ],
        "opportunity_count": event_panel_stats["opportunity_count"],
        "v2_signal_snapshot_count": len(v2_snapshots),
        "outputs": {name: path.name for name, path in paths.items()},
    }
    paths["manifest"].write_text(
        json.dumps(manifest, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run isolated, paper-only NEWKING historical research."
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


def _stopped_trade_recovery(
    p1_store: phase1.ReplayStore,
    source_trades: Sequence[Mapping[str, object]],
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    stopped = [
        trade for trade in source_trades
        if str(trade.get("exit_reason", "")).upper() in ("STOP_LOSS", "STOP")
    ]
    recovery_rows: list[dict[str, object]] = []
    survival_rows: list[dict[str, object]] = []
    for trade in stopped:
        index = str(trade["index"])
        session_date = date.fromisoformat(str(trade["session_date"]))
        side = str(trade["side"])
        entry_time = _stamp(trade["entry_timestamp"])
        stop_exit_time = _stamp(trade["exit_timestamp"])
        entry_spot = _float(trade, "underlying_entry")
        stop = (
            _float(trade, "underlying_stop_initial")
            or _float(trade, "underlying_stop")
        )
        entry_premium = _float(trade, "option_entry_raw")
        stop_premium = _float(trade, "option_exit_raw")
        base_risk = _signal_atr(p1_store, trade)
        if base_risk is None:
            initial_risk = _float(trade, "initial_risk_points")
            base_risk = initial_risk
        original_target = _float(trade, "underlying_target")
        if (
            original_target is None
            and entry_spot is not None
            and base_risk is not None
            and _float(trade, "target_r") is not None
        ):
            target_distance = (
                _float(trade, "initial_risk_points") or base_risk
            ) * float(_float(trade, "target_r") or 0)
            original_target = (
                entry_spot + target_distance if side == "CE"
                else entry_spot - target_distance
            )
        deadline = entry_time + timedelta(minutes=15)
        day = p1_store.days.get((index, session_date))
        bars = day.bars if day else []
        post_stop_bars = [
            row for row in bars
            if stop_exit_time <= datetime.fromisoformat(row["timestamp"]) <= deadline
        ]
        adverse_points = favorable_points = None
        be_recovery_time = target_recovery_time = ""
        first_target_minutes = None
        if entry_spot is not None and post_stop_bars:
            if side == "CE":
                adverse_points = max(
                    0.0, entry_spot - min(float(row["low"]) for row in post_stop_bars),
                )
                favorable_points = max(
                    0.0, max(float(row["high"]) for row in post_stop_bars) - entry_spot,
                )
            else:
                adverse_points = max(
                    0.0, max(float(row["high"]) for row in post_stop_bars) - entry_spot,
                )
                favorable_points = max(
                    0.0, entry_spot - min(float(row["low"]) for row in post_stop_bars),
                )
            for bar in post_stop_bars:
                stamp = datetime.fromisoformat(bar["timestamp"])
                close = float(bar["close"])
                if not be_recovery_time and (
                    close >= entry_spot if side == "CE" else close <= entry_spot
                ):
                    be_recovery_time = stamp.isoformat(sep=" ")
                target = original_target
                if target is not None and not target_recovery_time and (
                    float(bar["high"]) >= target if side == "CE"
                    else float(bar["low"]) <= target
                ):
                    target_recovery_time = stamp.isoformat(sep=" ")
                    first_target_minutes = (
                        stamp - stop_exit_time
                    ).total_seconds() / 60
        option_key = (index, str(trade["option_symbol"]), session_date)
        option_rows = p1_store.option_series.get(option_key, [])
        option_times = p1_store.option_times.get(option_key, [])
        first_be_premium = ""
        max_recovery_premium = None
        if stop_exit_time <= deadline:
            lo = bisect_left(option_times, stop_exit_time)
            hi = bisect_left(option_times, deadline)
            option_path = [
                row for row in option_rows[lo:hi + 1]
                if phase1._valid_option_bar(row, require_volume=True)
            ]
            if option_path:
                best = max(option_path, key=lambda row: float(row["close"]))
                max_recovery_premium = float(best["close"])
                for row in option_path:
                    if entry_premium is not None and float(row["close"]) >= entry_premium:
                        first_be_premium = row["timestamp"]
                        break
        recovery_rows.append({
            "trade_id": trade.get("trade_id"),
            "index": index,
            "session_date": session_date.isoformat(),
            "side": side,
            "option_symbol": trade.get("option_symbol"),
            "entry_timestamp": entry_time.isoformat(sep=" "),
            "original_stop_exit_timestamp": stop_exit_time.isoformat(sep=" "),
            "original_stop_exit_reason": trade.get("exit_reason"),
            "underlying_entry": entry_spot,
            "underlying_stop": stop,
            "original_target": original_target,
            "option_entry_premium": entry_premium,
            "option_stop_exit_premium": stop_premium,
            "max_additional_adverse_points_after_stop": round(adverse_points, 4) if adverse_points is not None else None,
            "max_favorable_recovery_points_after_stop": round(favorable_points, 4) if favorable_points is not None else None,
            "underlying_breakeven_recovery_timestamp": be_recovery_time,
            "original_target_reached_within_15m_after_stop": bool(target_recovery_time),
            "target_recovery_timestamp": target_recovery_time,
            "minutes_to_original_target_after_stop": round(first_target_minutes, 3) if first_target_minutes is not None else None,
            "max_option_premium_after_stop_within_15m": max_recovery_premium,
            "option_premium_change_after_stop_pct": (
                round((max_recovery_premium / stop_premium - 1) * 100, 4)
                if max_recovery_premium is not None and stop_premium else None
            ),
            "option_premium_breakeven_recovery_timestamp": first_be_premium,
            "observation_window_minutes": 15,
        })
        for factor in (0.75, 1.0, 1.25, 1.5, 2.0):
            stop_distance = base_risk * factor if base_risk is not None else None
            if entry_spot is None or stop is None or stop_distance is None:
                survives = None
            else:
                expanded_stop = (
                    entry_spot - stop_distance if side == "CE"
                    else entry_spot + stop_distance
                )
                pre_exit_bars = [
                    row for row in bars
                    if entry_time < datetime.fromisoformat(row["timestamp"]) <= stop_exit_time
                ]
                survives = bool(pre_exit_bars) and all(
                    float(row["low"]) > expanded_stop if side == "CE"
                    else float(row["high"]) < expanded_stop
                    for row in pre_exit_bars
                )
            survival_rows.append({
                "trade_id": trade.get("trade_id"),
                "index": index,
                "session_date": session_date.isoformat(),
                "side": side,
                "atr14_at_signal": base_risk,
                "expanded_stop_atr_multiple": factor,
                "expanded_stop_distance_points": stop_distance,
                "would_survive_until_original_stop_exit": survives,
                "eventual_original_target_reached_within_15m": bool(target_recovery_time),
            })
    return recovery_rows, survival_rows


if __name__ == "__main__":
    main()
