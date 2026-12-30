"""Phase 2 event study and pullback research for Kingmaker Momentum Scalper.

All outputs are written to a new directory. The Phase 1 runner and its results
are read-only inputs; this module does not modify broker or strategy scripts.
"""

import argparse
import csv
import math
import statistics
from bisect import bisect_left, bisect_right
from collections import defaultdict
from dataclasses import replace
from datetime import date, datetime, time, timedelta
from itertools import product
from pathlib import Path
from typing import Mapping, Sequence

import kingmaker_momentum_scalper as phase1
import phase2_strategy_optimization as p2
from strategy_variant_common import (
    DEFAULT_CANDLE_DIR,
    DEFAULT_END_DATE,
    DEFAULT_START_DATE,
    load_replay_data,
)


WORKSPACE = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = WORKSPACE / "data" / "kingmaker_momentum_scalper_phase2"
PHASE1_OUTPUT_DIR = WORKSPACE / "data" / "kingmaker_momentum_scalper"
ENTRY_START = phase1.ENTRY_START
ENTRY_END = phase1.ENTRY_END
SQUARE_OFF = phase1.SQUARE_OFF
CAPITAL_INR = phase1.CAPITAL_INR
SLIPPAGE_RATES = phase1.SLIPPAGE_RATES
TARGET_LABELS = tuple(
    f"{int(threshold * 100)}pct_{horizon}m"
    for threshold in phase1.EVENT_THRESHOLDS
    for horizon in (5, 10)
)
BASE_PULLBACK_CONFIG = phase1._base_config("C_pullback_continuation")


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


def _minute_bucket(stamp: datetime) -> int:
    return (stamp.hour * 60 + stamp.minute) // 30


def _expiry_bucket(days: int | None) -> str:
    if days is None:
        return "unknown"
    if days <= 1:
        return "0-1d"
    if days <= 7:
        return "2-7d"
    return "8d_plus"


def _premium_bucket(premium: float | None) -> str:
    if premium is None:
        return "unknown"
    if premium < 50:
        return "20-49"
    if premium < 100:
        return "50-99"
    if premium < 200:
        return "100-199"
    return "200_plus"


def _valid_contiguous(
    times: Sequence[datetime],
    current: int,
    count: int,
) -> bool:
    return (
        current >= count
        and times[current] - times[current - count] == timedelta(minutes=count)
    )


def _feature_snapshot(
    store: phase1.ReplayStore,
    *,
    index: str,
    session_date: date,
    side: str,
    event_start: datetime,
    symbol: str,
    strike: float | None,
    expiry: date | None,
) -> dict[str, object] | None:
    day = store.days.get((index, session_date))
    if day is None:
        return None
    feature_times = [item["timestamp"] for item in day.features]
    pre_stamp = event_start - timedelta(minutes=1)
    feature_i = bisect_right(feature_times, pre_stamp) - 1
    if (
        feature_i < 0
        or pre_stamp - feature_times[feature_i] > timedelta(minutes=1)
    ):
        return None
    feature = day.features[feature_i]
    def prior_close(offset: int) -> float | None:
        prior_i = feature_i - offset
        if prior_i < 0:
            return None
        if feature_times[feature_i] - feature_times[prior_i] != timedelta(minutes=offset):
            return None
        return float(day.features[prior_i]["close"])

    close = float(feature["close"])
    roc_values: dict[int, float | None] = {}
    for period in (1, 3, 5):
        baseline = prior_close(period)
        roc_values[period] = close / baseline - 1 if baseline and baseline > 0 else None

    previous_high = feature["previous_high"]
    previous_low = feature["previous_low"]
    aligned_up = side == "CE"
    directional = 1 if aligned_up else -1
    ema9 = feature["ema9"]
    ema21 = feature["ema21"]
    rsi = feature["rsi14"]
    adx = feature["adx14"]
    bb_width = feature["bb_width"]
    bb_width_3 = (
        day.features[feature_i - 3]["bb_width"] if feature_i >= 3 else None
    )
    bb_slope = (
        (float(bb_width) - float(bb_width_3)) / 3
        if bb_width is not None and bb_width_3 is not None else None
    )
    rsi_3 = day.features[feature_i - 3]["rsi14"] if feature_i >= 3 else None
    rsi_slope = (
        float(rsi) - float(rsi_3)
        if rsi is not None and rsi_3 is not None else None
    )
    adx_3 = day.features[feature_i - 3]["adx14"] if feature_i >= 3 else None
    adx_slope_3 = (
        float(adx) - float(adx_3)
        if adx is not None and adx_3 is not None else None
    )

    market_structure = "mixed"
    if feature_i >= 3:
        prior3 = day.features[feature_i - 3:feature_i + 1]
        highs = [float(item["high"]) for item in prior3]
        lows = [float(item["low"]) for item in prior3]
        if highs[-1] > highs[0] and lows[-1] > lows[0]:
            market_structure = "higher_high_higher_low"
        elif highs[-1] < highs[0] and lows[-1] < lows[0]:
            market_structure = "lower_high_lower_low"

    range_high = max(float(item["high"]) for item in day.features[max(0, feature_i - 4):feature_i + 1])
    range_low = min(float(item["low"]) for item in day.features[max(0, feature_i - 4):feature_i + 1])
    range_width = range_high - range_low
    pullback_depth = (
        (range_high - close) / range_width
        if aligned_up and range_width > 0
        else (close - range_low) / range_width
        if not aligned_up and range_width > 0
        else None
    )

    pivot_level = feature["pivot_r1"] if aligned_up else feature["pivot_s1"]
    pivot_distance = (
        abs(close - float(pivot_level)) / abs(float(pivot_level))
        if pivot_level not in (None, 0) else None
    )
    opening_range_high = feature["orb_high"]
    opening_range_low = feature["orb_low"]
    orb_directional_breakout = (
        close > float(opening_range_high)
        if aligned_up and opening_range_high is not None
        else close < float(opening_range_low)
        if not aligned_up and opening_range_low is not None
        else False
    )

    series_key = (index, symbol, session_date)
    option_rows = store.option_series.get(series_key, [])
    option_times = store.option_times.get(series_key, [])
    option_i = bisect_left(option_times, pre_stamp)
    if option_i >= len(option_rows) or option_times[option_i] != pre_stamp:
        return None
    option_row = option_rows[option_i]
    if not phase1._valid_option_bar(
        option_row,
        require_volume=store.volume_reliable.get(series_key, False),
    ):
        return None

    option_momentum: dict[int, float | None] = {}
    for period in (1, 3, 5):
        prior_i = option_i - period
        option_momentum[period] = None
        if (
            prior_i >= 0
            and _valid_contiguous(option_times, option_i, period)
            and float(option_rows[prior_i]["close"]) > 0
        ):
            option_momentum[period] = (
                float(option_row["close"]) / float(option_rows[prior_i]["close"]) - 1
            )
    option_volume = float(option_row.get("volume") or 0)
    relative_volume = None
    if store.volume_reliable.get(series_key, False) and option_i >= 5:
        if _valid_contiguous(option_times, option_i, 5):
            prior_volumes = [
                float(item.get("volume") or 0)
                for item in option_rows[option_i - 5:option_i]
            ]
            average = statistics.mean(prior_volumes)
            if average > 0:
                relative_volume = option_volume / average

    days_to_expiry = (expiry - session_date).days if expiry else None
    ema_separation = (
        (float(ema9) - float(ema21)) / close
        if ema9 is not None and ema21 is not None and close else None
    )
    close_position = feature["close_position"]
    body_ratio = float(feature["body_ratio"])
    breakout_flags: dict[str, bool] = {}
    for period in (3, 5, 10):
        prior_h = previous_high.get(period)
        prior_l = previous_low.get(period)
        breakout_flags[f"breakout_{period}"] = (
            close > float(prior_h)
            if aligned_up and prior_h is not None
            else close < float(prior_l)
            if not aligned_up and prior_l is not None
            else False
        )
    structure_aligned = (
        market_structure == "higher_high_higher_low"
        if aligned_up else market_structure == "lower_high_lower_low"
    )
    snapshot: dict[str, object] = {
        "index": index,
        "side": side,
        "session_date": session_date.isoformat(),
        "period": (
            "november_development"
            if session_date.month == 11
            else "december_comparative"
        ),
        "timestamp": event_start.isoformat(sep=" "),
        "feature_timestamp": pre_stamp.isoformat(sep=" "),
        "symbol": symbol,
        "strike": strike if strike is not None else "",
        "expiry": expiry.isoformat() if expiry else "",
        "time_of_day": event_start.time().isoformat(),
        "time_bucket_30m": _minute_bucket(event_start),
        "underlying_close_pre": close,
        "atr_expansion": feature["atr_expansion"],
        "bb_width": bb_width,
        "bb_width_slope_3": bb_slope,
        "bb_expanding": bb_slope is not None and bb_slope > 0,
        "adx14": adx,
        "adx_slope3": adx_slope_3,
        "rsi14": rsi,
        "rsi_slope3": rsi_slope,
        "ema9": ema9,
        "ema21": ema21,
        "ema_separation_pct": ema_separation,
        "roc1": roc_values[1],
        "roc3": roc_values[3],
        "roc5": roc_values[5],
        "body_ratio": body_ratio,
        "close_position": close_position,
        "market_structure": market_structure,
        "structure_aligned": structure_aligned,
        "breakout_3": breakout_flags["breakout_3"],
        "breakout_5": breakout_flags["breakout_5"],
        "breakout_10": breakout_flags["breakout_10"],
        "opening_range_high": opening_range_high,
        "opening_range_low": opening_range_low,
        "orb_breakout": orb_directional_breakout,
        "pivot_level": pivot_level,
        "pivot_distance_pct": pivot_distance,
        "pullback_depth_5": pullback_depth,
        "option_premium_pre": float(option_row["close"]),
        "option_momentum_1": option_momentum[1],
        "option_momentum_3": option_momentum[3],
        "option_momentum_5": option_momentum[5],
        "option_volume_pre": option_volume,
        "option_relative_volume_pre": relative_volume,
        "moneyness_pct": (
            (close - strike) / close if strike is not None and close else None
        ),
        "minutes_to_expiry": days_to_expiry,
        "expiry_bucket": _expiry_bucket(days_to_expiry),
        "premium_bucket": _premium_bucket(float(option_row["close"])),
        "ema_aligned": (
            float(ema9) > float(ema21)
            if aligned_up and ema9 is not None and ema21 is not None
            else float(ema9) < float(ema21)
            if not aligned_up and ema9 is not None and ema21 is not None
            else False
        ),
        "adx_gt_20": adx is not None and float(adx) > 20,
        "atr_expansion_ge_1_5": (
            feature["atr_expansion"] is not None
            and float(feature["atr_expansion"]) >= 1.5
        ),
        "adx_rising": adx_slope_3 is not None and float(adx_slope_3) > 0,
        "rsi_momentum_aligned": (
            rsi_slope is not None and rsi_slope * directional > 0
        ),
        "roc1_aligned": (
            roc_values[1] is not None and roc_values[1] * directional > 0
        ),
        "roc3_aligned": (
            roc_values[3] is not None and roc_values[3] * directional > 0
        ),
        "roc5_aligned": (
            roc_values[5] is not None and roc_values[5] * directional > 0
        ),
        "body_ge_65": body_ratio >= 0.65,
        "close_at_edge": (
            float(close_position) >= 0.8
            if aligned_up and close_position is not None
            else float(close_position) <= 0.2
            if close_position is not None else False
        ),
        "pivot_within_025pct": pivot_distance is not None and pivot_distance <= 0.0025,
        "pullback_depth_le_50pct": pullback_depth is not None and 0 <= pullback_depth <= 0.5,
        "option_momentum_1_aligned": (
            option_momentum[1] is not None and option_momentum[1] > 0
        ),
        "option_momentum_5_under_10pct": (
            option_momentum[5] is not None and option_momentum[5] < 0.10
        ),
        "option_relative_volume_ge_15": (
            relative_volume is not None and relative_volume >= 1.5
        ),
        "moneyness_near_atm": (
            abs((close - strike) / close) <= 0.01
            if strike is not None and close else False
        ),
        "expiry_within_7d": days_to_expiry is not None and 0 <= days_to_expiry <= 7,
    }
    snapshot.update(breakout_flags)
    if feature_i in day.failed_breakout_indices:
        snapshot["failed_breakout"] = True
    else:
        snapshot["failed_breakout"] = any(
            feature_i - offset in day.failed_breakout_indices
            for offset in range(1, 4)
        )
    return snapshot


def _cluster_events(
    candidates: Sequence[Mapping[str, object]],
    *,
    contract_level: bool,
    store: phase1.ReplayStore,
) -> list[dict[str, object]]:
    groups: dict[tuple[str, str, str, str], list[Mapping[str, object]]] = defaultdict(list)
    for candidate in candidates:
        if float(candidate.get("entry_premium") or 0) < 20:
            continue
        key = (
            str(candidate["index"]),
            str(candidate["side"]),
            str(candidate["session_date"]),
            str(candidate["symbol"]) if contract_level else "",
        )
        groups[key].append(candidate)

    output: list[dict[str, object]] = []
    for key, rows in groups.items():
        ordered = sorted(rows, key=lambda row: str(row["event_start"]))
        clusters: list[list[Mapping[str, object]]] = []
        current: list[Mapping[str, object]] = []
        anchor: datetime | None = None
        for row in ordered:
            stamp = datetime.fromisoformat(str(row["event_start"]))
            if current and anchor is not None and stamp >= anchor + timedelta(minutes=10):
                clusters.append(current)
                current = []
                anchor = None
            if not current:
                anchor = stamp
            current.append(row)
        if current:
            clusters.append(current)

        for sequence, cluster in enumerate(clusters, 1):
            index = key[0]
            side = key[1]
            session_date = date.fromisoformat(key[2])
            winner = max(
                cluster,
                key=lambda row: (
                    max(
                        float(row["max_net_return_5m_pct"]),
                        float(row["max_net_return_10m_pct"]),
                    ),
                    float(row.get("entry_premium") or 0),
                ),
            )
            event_start = datetime.fromisoformat(str(winner["event_start"]))
            day = store.days.get((index, session_date))
            pre_close = None
            if day is not None:
                times = [feature["timestamp"] for feature in day.features]
                pre_i = bisect_left(times, event_start)
                if pre_i < len(times) and times[pre_i] == event_start:
                    pre_close = float(day.features[pre_i]["close"])
            representative: Mapping[str, object] = winner
            if not contract_level and pre_close is not None:
                pre_selection = phase1._select_contract(
                    store,
                    index=index,
                    side=side,
                    session_date=session_date,
                    signal_time=event_start,
                    spot_close=pre_close,
                    strike_selection="ATM",
                    min_premium=20,
                )
                if pre_selection is not None:
                    pre_contract, pre_strike = pre_selection
                    representative = {
                        **winner,
                        "symbol": pre_contract["symbol"],
                        "strike": pre_strike,
                        "expiry": pre_contract["expiry"],
                    }
            labels = sorted(
                label for label in str(winner.get("event_thresholds") or "").split(";")
                if label
            )
            expiry = None
            try:
                expiry = date.fromisoformat(str(representative.get("expiry", ""))[:10])
            except ValueError:
                pass
            try:
                strike = float(representative.get("strike") or 0) or None
            except (TypeError, ValueError):
                strike = None
            snapshot = _feature_snapshot(
                store,
                index=index,
                session_date=session_date,
                side=side,
                event_start=event_start + timedelta(minutes=1),
                symbol=str(representative["symbol"]),
                strike=strike,
                expiry=expiry,
            )
            if (
                snapshot is None
                and not contract_level
                and representative["symbol"] != winner["symbol"]
            ):
                try:
                    fallback_expiry = date.fromisoformat(
                        str(winner.get("expiry", ""))[:10]
                    )
                except ValueError:
                    fallback_expiry = None
                try:
                    fallback_strike = float(winner.get("strike") or 0) or None
                except (TypeError, ValueError):
                    fallback_strike = None
                representative = winner
                snapshot = _feature_snapshot(
                    store,
                    index=index,
                    session_date=session_date,
                    side=side,
                    event_start=event_start + timedelta(minutes=1),
                    symbol=str(winner["symbol"]),
                    strike=fallback_strike,
                    expiry=fallback_expiry,
                )
            if snapshot is None:
                continue
            event_id = (
                f"{'contract' if contract_level else 'underlying'}_"
                f"{index}_{session_date.isoformat()}_{side}_{sequence:04d}"
                f"{'_' + str(winner['symbol']) if contract_level else ''}"
            )
            snapshot.update({
                "event_id": event_id,
                "event_unit": "contract" if contract_level else "underlying",
                "event_start": (event_start + timedelta(minutes=1)).isoformat(sep=" "),
                "label_window_start": event_start.isoformat(sep=" "),
                "source_contract_count": len({str(row["symbol"]) for row in cluster}),
                "overlap_candidate_count": len(cluster),
                "label_source_contract": winner["symbol"],
                "event_thresholds": ";".join(labels),
                **{f"label_{label}": label in labels for label in TARGET_LABELS},
            })
            output.append(snapshot)
    return output


def _read_phase1_event_candidates() -> list[dict[str, object]]:
    path = PHASE1_OUTPUT_DIR / "explosive_event_candidates.csv"
    if not path.is_file():
        raise FileNotFoundError(
            f"Preserved Phase 1 event candidates not found: {path}"
        )
    fields = (
        "index",
        "side",
        "session_date",
        "period",
        "symbol",
        "expiry",
        "strike",
        "event_start",
        "entry_premium",
        "max_net_return_5m_pct",
        "max_net_return_10m_pct",
        "event_thresholds",
    )
    rows: list[dict[str, object]] = []
    with path.open(newline="", encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            try:
                premium = float(row["entry_premium"])
                float(row["max_net_return_5m_pct"])
                float(row["max_net_return_10m_pct"])
            except (TypeError, ValueError):
                continue
            if premium < 20:
                continue
            rows.append({name: row.get(name, "") for name in fields})
    return rows


def _phase1_underlying_events(
    candidates: Sequence[Mapping[str, object]],
    store: phase1.ReplayStore,
) -> list[dict[str, object]]:
    return _cluster_events(
        candidates,
        contract_level=False,
        store=store,
    )


def _event_count_rows(events: Sequence[Mapping[str, object]]) -> list[dict[str, object]]:
    output: list[dict[str, object]] = []
    group_values = list(product(
        ("ALL", "NIFTY", "SENSEX"),
        ("ALL", "CE", "PE"),
        ("ALL", "november_development", "december_comparative"),
    ))
    for unit in ("contract", "underlying"):
        unit_events = [row for row in events if row["event_unit"] == unit]
        for index, side, period in group_values:
            group = [
                row for row in unit_events
                if (index == "ALL" or row["index"] == index)
                and (side == "ALL" or row["side"] == side)
                and (period == "ALL" or row["period"] == period)
            ]
            for label in TARGET_LABELS:
                output.append({
                    "event_unit": unit,
                    "index": index,
                    "side": side,
                    "period": period,
                    "label": label,
                    "event_count": sum(bool(row[f"label_{label}"]) for row in group),
                })
    return output


PREDICTOR_COLUMNS = (
    "atr_expansion_ge_1_5",
    "bb_expanding",
    "adx_gt_20",
    "adx_rising",
    "rsi_momentum_aligned",
    "ema_aligned",
    "roc1_aligned",
    "roc3_aligned",
    "roc5_aligned",
    "body_ge_65",
    "close_at_edge",
    "structure_aligned",
    "breakout_3",
    "breakout_5",
    "breakout_10",
    "orb_breakout",
    "pivot_within_025pct",
    "pullback_depth_le_50pct",
    "option_momentum_1_aligned",
    "option_momentum_5_under_10pct",
    "option_relative_volume_ge_15",
    "moneyness_near_atm",
    "expiry_within_7d",
)


def _control_samples(store: phase1.ReplayStore) -> list[dict[str, object]]:
    samples: list[dict[str, object]] = []
    for (index, session_date), day in store.days.items():
        for i, feature in enumerate(day.features):
            stamp = feature["timestamp"]
            if i == 0 or i % 5 or not time(9, 20) <= stamp.time() <= time(14, 45):
                continue
            pre_i = i - 1
            pre = day.features[pre_i]
            pre_stamp = pre["timestamp"]
            for side in ("CE", "PE"):
                selection = phase1._select_contract(
                    store,
                    index=index,
                    side=side,
                    session_date=session_date,
                    signal_time=pre_stamp,
                    spot_close=float(pre["close"]),
                    strike_selection="ATM",
                    min_premium=20,
                )
                if selection is None:
                    continue
                contract, strike = selection
                try:
                    expiry = date.fromisoformat(str(contract["expiry"])[:10])
                except ValueError:
                    continue
                snapshot = _feature_snapshot(
                    store,
                    index=index,
                    session_date=session_date,
                    side=side,
                    event_start=stamp,
                    symbol=str(contract["symbol"]),
                    strike=float(strike),
                    expiry=expiry,
                )
                if snapshot is None:
                    continue
                outcomes = {
                    horizon: phase1._event_return(
                        store,
                        index,
                        session_date,
                        str(contract["symbol"]),
                        stamp,
                        horizon,
                        0.0025,
                        minimum_premium=20,
                    )
                    for horizon in (5, 10)
                }
                if outcomes[5] is None or outcomes[10] is None:
                    continue
                snapshot.update({
                    "sample_id": (
                        f"{index}_{session_date.isoformat()}_"
                        f"{stamp.strftime('%H%M')}_{side}"
                    ),
                    "sample_type": (
                        "failed_breakout"
                        if snapshot["failed_breakout"]
                        else "ordinary"
                    ),
                    "return_5m_net": outcomes[5][0],
                    "return_10m_net": outcomes[10][0],
                })
                for threshold in phase1.EVENT_THRESHOLDS:
                    for horizon in (5, 10):
                        outcome = outcomes[horizon]
                        assert outcome is not None
                        label = f"{int(threshold * 100)}pct_{horizon}m"
                        snapshot[f"label_{label}"] = outcome[0] >= threshold
                samples.append(snapshot)
    return samples


def _feature_rankings(samples: Sequence[Mapping[str, object]]) -> list[dict[str, object]]:
    output: list[dict[str, object]] = []
    filters = (
        ("ALL", "ALL", "ALL"),
        ("NIFTY", "ALL", "ALL"),
        ("SENSEX", "ALL", "ALL"),
        ("ALL", "CE", "ALL"),
        ("ALL", "PE", "ALL"),
        ("ALL", "ALL", "november_development"),
        ("ALL", "ALL", "december_comparative"),
        ("NIFTY", "CE", "ALL"),
        ("NIFTY", "PE", "ALL"),
        ("SENSEX", "CE", "ALL"),
        ("SENSEX", "PE", "ALL"),
    )
    for index, side, period in filters:
        group = [
            row for row in samples
            if (index == "ALL" or row["index"] == index)
            and (side == "ALL" or row["side"] == side)
            and (period == "ALL" or row["period"] == period)
        ]
        for label in TARGET_LABELS:
            outcomes = [bool(row.get(f"label_{label}")) for row in group]
            positives = sum(outcomes)
            base_rate = positives / len(group) if group else 0.0
            for predictor in PREDICTOR_COLUMNS:
                predictions = [bool(row.get(predictor)) for row in group]
                tp = sum(p and y for p, y in zip(predictions, outcomes))
                fp = sum(p and not y for p, y in zip(predictions, outcomes))
                fn = sum(not p and y for p, y in zip(predictions, outcomes))
                tn = sum(not p and not y for p, y in zip(predictions, outcomes))
                event_rate_when_true = tp / (tp + fp) if tp + fp else 0.0
                event_rate_when_false = fn / (fn + tn) if fn + tn else 0.0
                output.append({
                    "index": index,
                    "side": side,
                    "period": period,
                    "label": label,
                    "feature": predictor,
                    "sample_count": len(group),
                    "positive_events": positives,
                    "base_event_rate_pct": round(base_rate * 100, 4),
                    "feature_frequency_pct": round(
                        100 * sum(predictions) / len(group), 4
                    ) if group else 0.0,
                    "precision_pct": round(100 * event_rate_when_true, 4),
                    "recall_pct": round(
                        100 * tp / positives, 4
                    ) if positives else 0.0,
                    "false_positive_rate_pct": round(
                        100 * fp / (fp + tn), 4
                    ) if fp + tn else 0.0,
                    "event_rate_when_feature_false_pct": round(
                        100 * event_rate_when_false, 4
                    ),
                    "predictive_lift": round(
                        event_rate_when_true / base_rate, 4
                    ) if base_rate else 0.0,
                    "conditional_rate_lift": round(
                        event_rate_when_true / event_rate_when_false, 4
                    ) if event_rate_when_false else math.inf if event_rate_when_true else 0.0,
                    "true_positive": tp,
                    "false_positive": fp,
                    "false_negative": fn,
                    "true_negative": tn,
                })
    return output


def _match_controls(
    events: Sequence[Mapping[str, object]],
    samples: Sequence[Mapping[str, object]],
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    underlying_events = [row for row in events if row["event_unit"] == "underlying"]
    sample_groups: dict[tuple[str, str, str], list[Mapping[str, object]]] = defaultdict(list)
    for sample in samples:
        sample_groups[
            (str(sample["index"]), str(sample["side"]), str(sample["session_date"]))
        ].append(sample)

    pairs: list[dict[str, object]] = []
    paired_features: list[dict[str, object]] = []
    for event in underlying_events:
        group_key = (
            str(event["index"]),
            str(event["side"]),
            str(event["session_date"]),
        )
        stamp = datetime.fromisoformat(str(event["event_start"]))
        event_bucket = int(event["time_bucket_30m"])
        event_days = int(event["minutes_to_expiry"]) if event["minutes_to_expiry"] not in (None, "") else None
        event_expiry_bucket = str(event["expiry_bucket"])
        event_premium_bucket = str(event["premium_bucket"])
        pool = sample_groups.get(group_key, [])
        for label in TARGET_LABELS:
            if not event.get(f"label_{label}"):
                continue
            eligible = [
                row for row in pool
                if not bool(row.get(f"label_{label}"))
            ]
            for control_type in ("ordinary", "failed_breakout"):
                candidates = [
                    row for row in eligible
                    if (str(row["sample_type"]) == "failed_breakout")
                    == (control_type == "failed_breakout")
                ]
                def distance(row: Mapping[str, object]) -> tuple[int, int, int, int, float]:
                    control_stamp = datetime.fromisoformat(str(row["timestamp"]))
                    control_days = (
                        int(row["minutes_to_expiry"])
                        if row["minutes_to_expiry"] not in (None, "") else None
                    )
                    return (
                        abs(int(row["time_bucket_30m"]) - event_bucket),
                        0 if row["expiry_bucket"] == event_expiry_bucket else 1,
                        0 if row["premium_bucket"] == event_premium_bucket else 1,
                        int(abs((control_stamp - stamp).total_seconds()) / 60),
                        abs((control_days or 0) - (event_days or 0)),
                    )
                matched = min(candidates, key=distance) if candidates else None
                pairs.append({
                    "event_id": event["event_id"],
                    "label": label,
                    "control_type": control_type,
                    "matched_sample_id": matched["sample_id"] if matched else "",
                    "matched_timestamp": matched["timestamp"] if matched else "",
                    "same_30m_bucket": (
                        bool(matched)
                        and int(matched["time_bucket_30m"]) == event_bucket
                    ),
                    "same_expiry_bucket": (
                        bool(matched)
                        and matched["expiry_bucket"] == event_expiry_bucket
                    ),
                    "same_premium_bucket": (
                        bool(matched)
                        and matched["premium_bucket"] == event_premium_bucket
                    ),
                    "event_index": event["index"],
                    "event_side": event["side"],
                    "event_session_date": event["session_date"],
                    "event_timestamp": event["event_start"],
                })
                if matched is None:
                    continue
                for predictor in PREDICTOR_COLUMNS:
                    paired_features.append({
                        "event_id": event["event_id"],
                        "label": label,
                        "control_type": control_type,
                        "feature": predictor,
                        "event_feature": bool(event.get(predictor)),
                        "control_feature": bool(matched.get(predictor)),
                        "feature_difference": (
                            int(bool(event.get(predictor)))
                            - int(bool(matched.get(predictor)))
                        ),
                        "index": event["index"],
                        "side": event["side"],
                        "period": event["period"],
                    })
    return pairs, paired_features


def _matched_feature_summary(
    paired_features: Sequence[Mapping[str, object]],
) -> list[dict[str, object]]:
    groups: dict[tuple[str, str, str], list[Mapping[str, object]]] = defaultdict(list)
    for row in paired_features:
        groups[(str(row["label"]), str(row["control_type"]), str(row["feature"]))].append(row)
    output: list[dict[str, object]] = []
    for (label, control_type, feature), rows in groups.items():
        event_positive = sum(bool(row["event_feature"]) for row in rows)
        control_positive = sum(bool(row["control_feature"]) for row in rows)
        output.append({
            "label": label,
            "control_type": control_type,
            "feature": feature,
            "matched_pairs": len(rows),
            "event_feature_frequency_pct": round(100 * event_positive / len(rows), 4) if rows else 0.0,
            "control_feature_frequency_pct": round(100 * control_positive / len(rows), 4) if rows else 0.0,
            "matched_difference_percentage_points": round(
                100 * (event_positive - control_positive) / len(rows), 4
            ) if rows else 0.0,
        })
    return output


def _pivot_rejections(
    store: phase1.ReplayStore,
) -> list[dict[str, object]]:
    conditions = (
        "pivot_cross",
        "atr_expansion_ge_1_5",
        "adx_gt_20",
        "adx_rising",
        "bollinger_breakout",
        "ema_aligned",
        "strong_directional_candle",
    )
    buckets: dict[tuple[str, str, str], list[dict[str, bool]]] = defaultdict(list)
    for (index, session_date), day in store.days.items():
        period = (
            "november_development"
            if session_date.month == 11
            else "december_comparative"
        )
        for side in ("CE", "PE"):
            for i, feature in enumerate(day.features):
                signal_close = feature["timestamp"] + timedelta(minutes=1)
                if not ENTRY_START <= signal_close.time() <= ENTRY_END or i == 0:
                    continue
                previous_close = float(day.features[i - 1]["close"])
                current_close = float(feature["close"])
                r1, s1 = feature["pivot_r1"], feature["pivot_s1"]
                if r1 is None or s1 is None:
                    continue
                bullish = side == "CE"
                pivot_cross = (
                    previous_close <= float(r1) < current_close
                    if bullish
                    else previous_close >= float(s1) > current_close
                )
                bb_breakout = (
                    feature["bb_upper"] is not None
                    and current_close > float(feature["bb_upper"])
                    if bullish
                    else feature["bb_lower"] is not None
                    and current_close < float(feature["bb_lower"])
                )
                ema_aligned = (
                    feature["ema9"] is not None
                    and feature["ema21"] is not None
                    and (
                        float(feature["ema9"]) > float(feature["ema21"])
                        if bullish
                        else float(feature["ema9"]) < float(feature["ema21"])
                    )
                )
                conditions_for_bar = {
                    "pivot_cross": pivot_cross,
                    "atr_expansion_ge_1_5": (
                        feature["atr_expansion"] is not None
                        and float(feature["atr_expansion"]) >= 1.5
                    ),
                    "adx_gt_20": (
                        feature["adx14"] is not None
                        and float(feature["adx14"]) > 20
                    ),
                    "adx_rising": (
                        feature["adx_slope3"] is not None
                        and float(feature["adx_slope3"]) > 0
                    ),
                    "bollinger_breakout": bb_breakout,
                    "ema_aligned": ema_aligned,
                    "strong_directional_candle": phase1._strong_candle(
                        feature,
                        side,
                        phase1._base_config("B_pivot_momentum").body_ratio,
                    ),
                }
                buckets[(index, side, period)].append(conditions_for_bar)

    output: list[dict[str, object]] = []
    for (index, side, period), bars in buckets.items():
        all_pass = sum(all(row[name] for name in conditions) for row in bars)
        candidate_bars = sum(row["pivot_cross"] for row in bars)
        for condition in conditions:
            passed = sum(row[condition] for row in bars)
            other_pass = sum(
                all(row[name] for name in conditions if name != condition)
                for row in bars
            )
            blocked = sum(
                not row[condition]
                and all(row[name] for name in conditions if name != condition)
                for row in bars
            )
            pivot_passed = sum(
                row["pivot_cross"] and row[condition]
                for row in bars
            )
            pivot_blocked = sum(
                row["pivot_cross"]
                and not row[condition]
                and all(row[name] for name in conditions if name != condition)
                for row in bars
            )
            output.append({
                "index": index,
                "side": side,
                "period": period,
                "condition": condition,
                "eligible_completed_candles": len(bars),
                "condition_pass_independently": passed,
                "condition_fail_independently": len(bars) - passed,
                "pass_rate_pct": round(100 * passed / len(bars), 4) if bars else 0.0,
                "pivot_cross_candidates": candidate_bars,
                "condition_pass_on_pivot_cross_candidates": pivot_passed,
                "condition_fail_on_pivot_cross_candidates": candidate_bars - pivot_passed,
                "all_conditions_pass": all_pass,
                "blocked_when_other_conditions_pass": blocked,
                "other_conditions_pass_count": other_pass,
                "pivot_cross_candidates_blocked_by_condition": pivot_blocked,
            })
    return output


def _load_phase1_baseline() -> list[dict[str, str]]:
    path = PHASE1_OUTPUT_DIR / "trade_log.csv"
    if not path.is_file():
        raise FileNotFoundError(
            f"Preserved Phase 1 trade log not found: {path}"
        )
    with path.open(newline="", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    return [
        row for row in rows
        if row.get("configuration") == "baseline"
        and row.get("scope") == "COMBINED"
        and row.get("moneyness") == "ATM"
        and row.get("slippage_rate_per_side") == "0.0025"
        and row.get("setup") in (
            "A_bollinger_squeeze",
            "C_pullback_continuation",
            "D_failed_breakout",
        )
    ]


def _prior_option_close(
    store: phase1.ReplayStore,
    trade: Mapping[str, str],
    minutes: int,
) -> float | None:
    key = (
        trade["index"],
        trade["option_symbol"],
        date.fromisoformat(trade["session_date"]),
    )
    times = store.option_times.get(key, [])
    rows = store.option_series.get(key, [])
    entry_time = datetime.fromisoformat(trade["entry_timestamp"])
    target = entry_time - timedelta(minutes=minutes)
    pos = bisect_left(times, target)
    entry_pos = bisect_left(times, entry_time)
    if (
        pos >= len(times)
        or entry_pos >= len(times)
        or times[pos] != target
        or times[entry_pos] != entry_time
        or entry_pos - pos != minutes
        or any(
            times[i] - times[i - 1] != timedelta(minutes=1)
            for i in range(pos + 1, entry_pos + 1)
        )
        or not phase1._valid_option_bar(
            rows[pos],
            require_volume=store.volume_reliable.get(key, False),
        )
    ):
        return None
    return float(rows[pos]["close"])


def _diagnose_trade(
    store: phase1.ReplayStore,
    trade: Mapping[str, str],
) -> dict[str, object]:
    enriched: dict[str, object] = dict(trade)
    index = trade["index"]
    session_date = date.fromisoformat(trade["session_date"])
    day = store.days.get((index, session_date))
    entry_time = datetime.fromisoformat(trade["entry_timestamp"])
    exit_time = datetime.fromisoformat(trade["exit_timestamp"])
    entry_spot = float(trade["underlying_entry"])
    risk = float(trade["initial_risk_points"])
    side = trade["side"]
    held_features = (
        [
            feature for feature in day.features
            if entry_time < feature["timestamp"] < exit_time
        ]
        if day else []
    )
    if held_features and risk > 0:
        favorable = max(
            (
                float(item["high"]) - entry_spot
                if side == "CE"
                else entry_spot - float(item["low"])
            )
            for item in held_features
        )
        adverse = max(
            (
                entry_spot - float(item["low"])
                if side == "CE"
                else float(item["high"]) - entry_spot
            )
            for item in held_features
        )
        mfe_r = favorable / risk
        mae_r = adverse / risk
    else:
        mfe_r = 0.0
        mae_r = 0.0
    raw_entry = float(trade["option_entry_raw"])
    raw_exit = float(trade["option_exit_raw"])
    qty = int(trade["lots"]) * int(trade["lot_size"])
    entry_actual = float(trade["option_entry"])
    exit_actual = float(trade["option_exit"])
    slippage_cost = (
        (entry_actual - raw_entry) + (raw_exit - exit_actual)
    ) * qty
    fees = float(trade["fees_inr"])
    raw_gross = (raw_exit - raw_entry) * qty
    prior_close = _prior_option_close(store, trade, 5)
    pre_entry_return = (
        raw_entry / prior_close - 1
        if prior_close is not None and prior_close > 0 else None
    )
    after_entry_mfe = float(trade["premium_mfe_pct_10m"])
    stopped_before_target = (
        trade["exit_reason"] == "STOP_LOSS"
        and mfe_r < float(trade["target_r"])
    )
    enriched.update({
        "underlying_mfe_r": mfe_r,
        "underlying_mae_r": mae_r,
        "premium_change_before_entry_5m_pct": (
            100 * pre_entry_return if pre_entry_return is not None else ""
        ),
        "premium_mfe_after_entry_pct": 100 * after_entry_mfe,
        "premium_change_at_exit_pct": (
            100 * (raw_exit / raw_entry - 1) if raw_entry else 0.0
        ),
        "late_entry_premium_already_up_10pct": (
            pre_entry_return is not None and pre_entry_return >= 0.10
        ),
        "late_entry_more_move_before_than_after": (
            pre_entry_return is not None
            and pre_entry_return >= 0.10
            and pre_entry_return > max(0.0, after_entry_mfe)
        ),
        "stopped_before_target": stopped_before_target,
        "slippage_cost_inr": round(slippage_cost, 2),
        "fees_inr": round(fees, 2),
        "total_transaction_cost_inr": round(slippage_cost + fees, 2),
        "raw_pnl_before_costs_inr": round(raw_gross, 2),
        "costs_exceeded_raw_profit": raw_gross > 0 and slippage_cost + fees >= raw_gross,
    })
    return enriched


def _setup_diagnostic_summary(
    trades: Sequence[Mapping[str, object]],
) -> list[dict[str, object]]:
    output: list[dict[str, object]] = []
    for setup in ("A_bollinger_squeeze", "D_failed_breakout"):
        group = [row for row in trades if row["setup"] == setup]
        stopped = sum(bool(row["stopped_before_target"]) for row in group)
        late = sum(bool(row["late_entry_premium_already_up_10pct"]) for row in group)
        prior_gains = [
            float(row["premium_change_before_entry_5m_pct"])
            for row in group
            if row["premium_change_before_entry_5m_pct"] != ""
        ]
        after_mfe = [float(row["premium_mfe_after_entry_pct"]) for row in group]
        time_to_mfe = [
            float(row["time_to_mfe_minutes"])
            for row in group
            if row.get("time_to_mfe_minutes") not in (None, "")
        ]
        output.append({
            "setup": setup,
            "trade_count": len(group),
            "stop_loss_count": sum(row["exit_reason"] == "STOP_LOSS" for row in group),
            "stopped_before_target_count": stopped,
            "stopped_before_target_pct": round(100 * stopped / len(group), 2) if group else 0.0,
            "late_entry_10pct_prior_count": late,
            "late_entry_10pct_prior_pct": round(100 * late / len(group), 2) if group else 0.0,
            "average_pre_entry_premium_change_5m_pct": (
                round(statistics.mean(prior_gains), 4) if prior_gains else 0.0
            ),
            "average_premium_mfe_after_entry_pct": (
                round(statistics.mean(after_mfe), 4) if after_mfe else 0.0
            ),
            "average_underlying_mfe_r": round(
                statistics.mean(float(row["underlying_mfe_r"]) for row in group),
                4,
            ) if group else 0.0,
            "average_underlying_mae_r": round(
                statistics.mean(float(row["underlying_mae_r"]) for row in group),
                4,
            ) if group else 0.0,
            "average_time_to_mfe_minutes": (
                round(statistics.mean(time_to_mfe), 2) if time_to_mfe else 0.0
            ),
            "average_premium_mae_pct": round(
                statistics.mean(float(row["premium_mae_pct"]) for row in group) * 100,
                4,
            ) if group else 0.0,
            "average_holding_minutes": (
                round(statistics.mean(float(row["holding_minutes"]) for row in group), 2)
                if group else 0.0
            ),
            "total_slippage_cost_inr": round(
                sum(float(row["slippage_cost_inr"]) for row in group), 2
            ),
            "total_fees_inr": round(
                sum(float(row["fees_inr"]) for row in group), 2
            ),
            "total_transaction_cost_inr": round(
                sum(float(row["total_transaction_cost_inr"]) for row in group), 2
            ),
            "costs_erased_gross_winners": sum(
                bool(row["costs_exceeded_raw_profit"]) for row in group
            ),
        })
    return output


def _ema_pair_features(
    day: phase1.DayData,
    fast: int,
    slow: int,
) -> list[dict[str, object]]:
    closes = [float(row["close"]) for row in day.bars]
    fast_values = p2._ema(closes, fast)
    slow_values = p2._ema(closes, slow)
    features: list[dict[str, object]] = []
    for i, original in enumerate(day.features):
        feature = dict(original)
        feature["ema9"] = fast_values[i]
        feature["ema21"] = slow_values[i]
        features.append(feature)
    return features


def _pullback_signals(
    features: Sequence[Mapping[str, object]],
    config: phase1.Config,
    *,
    pullback_bars: tuple[int, int] | None = None,
    legacy_baseline: bool = False,
) -> dict[int, tuple[str, float, float | None]]:
    if legacy_baseline:
        signals, _ = phase1._make_signals(
            "C_pullback_continuation", features, config,
        )
        return signals
    if pullback_bars is None:
        raise ValueError("A pullback candle range is required outside the baseline.")
    minimum_bars, maximum_bars = pullback_bars
    signals: dict[int, tuple[str, float, float | None]] = {}
    for i, feature in enumerate(features):
        adx = feature["adx14"]
        ema_fast = feature["ema9"]
        ema_slow = feature["ema21"]
        if (
            adx is None
            or float(adx) <= config.adx_threshold
            or ema_fast is None
            or ema_slow is None
        ):
            continue
        for side in ("CE", "PE"):
            bullish = side == "CE"
            trend = feature["supertrend_5m_direction"]
            if config.use_5m_supertrend and trend != (1 if bullish else -1):
                continue
            if (float(ema_fast) > float(ema_slow)) != bullish:
                continue
            if not phase1._directional_body(feature, side, config.body_ratio):
                continue
            if i < config.breakout_lookback:
                continue
            prior = features[i - config.breakout_lookback:i]
            breakout = (
                max(float(row["high"]) for row in prior)
                if bullish
                else min(float(row["low"]) for row in prior)
            )
            crossed = (
                float(feature["close"]) > breakout
                if bullish
                else float(feature["close"]) < breakout
            )
            if not crossed:
                continue
            for impulse_i in range(max(14, i - 10), i - 1):
                impulse = features[impulse_i]
                pullback_length = i - impulse_i - 1
                if not minimum_bars <= pullback_length <= maximum_bars:
                    continue
                if not phase1._directional_body(impulse, side, 0.65):
                    continue
                impulse_atr = impulse["atr14_prior"]
                if (
                    impulse_atr is None
                    or float(impulse_atr) <= 0
                    or float(impulse["range"])
                    < config.atr_expansion * float(impulse_atr)
                ):
                    continue
                pullback = features[impulse_i + 1:i]
                touched_fast = any(
                    (
                        float(item["low"]) <= float(item["ema9"])
                        if bullish
                        else float(item["high"]) >= float(item["ema9"])
                    )
                    for item in pullback
                    if item["ema9"] is not None
                )
                held_slow = all(
                    (
                        float(item["close"]) >= float(item["ema21"])
                        if bullish
                        else float(item["close"]) <= float(item["ema21"])
                    )
                    for item in pullback
                    if item["ema21"] is not None
                )
                if not touched_fast or not held_slow:
                    continue
                stop = (
                    min(float(item["low"]) for item in pullback)
                    if bullish
                    else max(float(item["high"]) for item in pullback)
                )
                signals[i] = (side, stop, None)
                break
            if i in signals:
                break
    return signals


def _variant_store(
    store: phase1.ReplayStore,
    config: phase1.Config,
    *,
    ema_pair: tuple[int, int] = (9, 21),
    pullback_bars: tuple[int, int] | None = None,
    legacy_baseline: bool = False,
) -> phase1.ReplayStore:
    days: dict[tuple[str, date], phase1.DayData] = {}
    for key, day in store.days.items():
        features = _ema_pair_features(day, *ema_pair)
        signals = _pullback_signals(
            features,
            config,
            pullback_bars=pullback_bars,
            legacy_baseline=legacy_baseline,
        )
        new_signals = dict(day.signals)
        new_signals[config.setup] = signals
        days[key] = replace(day, features=features, signals=new_signals)
    return replace(store, days=days)


def _realize_position(
    store: phase1.ReplayStore,
    config: phase1.Config,
    scope: str,
    position: Mapping[str, object],
    exit_row: Mapping[str, str],
    reason: str,
    equity: float,
    initial_capital: float,
) -> tuple[dict[str, object], float]:
    day = store.days[str(position["index"]), position["session_date"]]
    trade = phase1._build_trade(
        store,
        config,
        day,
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
    trade["initial_capital_inr"] = initial_capital
    trade["equity_at_entry_inr"] = equity
    equity += float(trade["net_pnl_inr"])
    trade["equity_after_exit_inr"] = equity
    return trade, equity


def _run_variant(
    store: phase1.ReplayStore,
    config: phase1.Config,
    signals_by_day: Mapping[tuple[str, date], Mapping[int, tuple[str, float, float | None]]],
    *,
    scope: str = "COMBINED",
    no_follow_through_minutes: int | None = None,
    exit_on_ema_reversal: bool = True,
    initial_capital: float = CAPITAL_INR,
) -> tuple[list[dict[str, object]], list[dict[str, object]], list[dict[str, object]]]:
    indices = ("NIFTY", "SENSEX") if scope == "COMBINED" else (scope,)
    if scope not in ("NIFTY", "SENSEX", "COMBINED"):
        raise ValueError(f"Unknown scope: {scope}")
    trades: list[dict[str, object]] = []
    marks: list[dict[str, object]] = []
    rejects: list[dict[str, object]] = []
    equity = initial_capital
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
        positions_by_time = {
            index: {stamp: i for i, stamp in enumerate(stamps)}
            for index, stamps in day_times.items()
        }
        position: dict[str, object] | None = None
        pending_exit: tuple[dict[str, str], str] | None = None
        skip_timestamp: datetime | None = None

        for stamp in timeline:
            if position is not None and pending_exit is not None:
                exit_row, reason = pending_exit
                if datetime.fromisoformat(exit_row["timestamp"]) <= stamp:
                    trade, equity = _realize_position(
                        store, config, scope, position, exit_row, reason,
                        equity, initial_capital,
                    )
                    trades.append(trade)
                    position = None
                    pending_exit = None
                    skip_timestamp = stamp

            if position is not None and pending_exit is None:
                index = str(position["index"])
                day = day_map[index]
                feature_i = positions_by_time[index].get(stamp)
                if feature_i is not None:
                    feature = day.features[feature_i]
                    entry_time = datetime.fromisoformat(
                        str(position["entry_row"]["timestamp"])
                    )
                    if stamp > entry_time:
                        side = str(position["side"])
                        entry_spot = float(position["entry_spot"])
                        risk = float(position["risk"])
                        favorable = (
                            float(feature["high"]) - entry_spot
                            if side == "CE"
                            else entry_spot - float(feature["low"])
                        )
                        position["best_favorable_r"] = max(
                            float(position["best_favorable_r"]),
                            favorable / risk,
                        )
                        target = entry_spot + (
                            config.target_r * risk * (1 if side == "CE" else -1)
                        )
                        reason = phase1._price_exit_reason(
                            side,
                            float(feature["high"]),
                            float(feature["low"]),
                            float(position["stop"]),
                            target,
                        )
                        elapsed = stamp + timedelta(minutes=1) - entry_time
                        if (
                            reason is None
                            and no_follow_through_minutes is not None
                            and elapsed >= timedelta(minutes=no_follow_through_minutes)
                            and float(position["best_favorable_r"]) < 0.5
                        ):
                            reason = "NO_FOLLOW_THROUGH"
                        elif reason is None and exit_on_ema_reversal:
                            slow_ema = feature["ema21"]
                            if slow_ema is not None and (
                                float(feature["close"]) < float(slow_ema)
                                if side == "CE"
                                else float(feature["close"]) > float(slow_ema)
                            ):
                                reason = "EMA21_REVERSAL"
                        if reason is None and elapsed >= timedelta(minutes=config.hold_minutes):
                            reason = "TIME_EXIT"
                        if reason:
                            exit_row = phase1._find_option_row(
                                store,
                                index=index,
                                symbol=str(position["selected"]["symbol"]),
                                session_date=session_date,
                                timestamp=stamp + timedelta(minutes=1),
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
                                    "signal_timestamp": position["signal_timestamp"],
                                    "reject_reason": "missing_exit_option_price",
                                })
                            else:
                                pending_exit = (exit_row, reason)

            if position is not None:
                continue
            if skip_timestamp == stamp:
                continue

            candidates: list[
                tuple[str, phase1.DayData, int, tuple[str, float, float | None]]
            ] = []
            for index, day in day_map.items():
                i = positions_by_time[index].get(stamp)
                if i is None:
                    continue
                signal = signals_by_day.get((index, session_date), {}).get(i)
                if signal and ENTRY_START <= (stamp + timedelta(minutes=1)).time() <= ENTRY_END:
                    candidates.append((index, day, i, signal))
            for index, day, i, (side, stop, exit_level) in sorted(candidates):
                feature = day.features[i]
                selected_result = phase1._select_contract(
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
                entry_row = phase1._find_option_row(
                    store,
                    index=index,
                    symbol=str(selected["symbol"]),
                    session_date=session_date,
                    timestamp=stamp + timedelta(minutes=1),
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
                quantity = int(float(selected.get("lot_size") or 0)) * phase1.LOTS
                entry_exec = phase1._option_execution_price(
                    float(entry_row["open"]), config.slippage_rate, True,
                )
                cost = entry_exec * quantity + phase1.option_order_charges(
                    index=index,
                    premium=entry_exec,
                    quantity=quantity,
                    is_buy=True,
                )["total_charges_inr"]
                if cost > equity:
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
                        float(row["open"])
                        for row in day.bars
                        if row["timestamp"] == entry_row["timestamp"]
                    ),
                    float(feature["close"]),
                )
                risk = (
                    spot_fill - stop if side == "CE" else stop - spot_fill
                )
                if risk <= 0:
                    rejects.append({
                        "setup": config.setup,
                        "configuration": config.config_id,
                        "scope": scope,
                        "index": index,
                        "session_date": session_date.isoformat(),
                        "signal_timestamp": stamp.isoformat(sep=" "),
                        "reject_reason": "invalid_initial_risk",
                    })
                    continue
                position = {
                    "index": index,
                    "session_date": session_date,
                    "signal_i": i,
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
                exit_row = phase1._find_option_row(
                    store,
                    index=str(position["index"]),
                    symbol=str(position["selected"]["symbol"]),
                    session_date=session_date,
                    timestamp=datetime.combine(session_date, SQUARE_OFF),
                    max_delay_minutes=5,
                )
                if exit_row is not None:
                    trade, equity = _realize_position(
                        store,
                        config,
                        scope,
                        position,
                        exit_row,
                        "SQUARE_OFF",
                        equity,
                        initial_capital,
                    )
                    trades.append(trade)
                else:
                    rejects.append({
                        "setup": config.setup,
                        "configuration": config.config_id,
                        "scope": scope,
                        "index": str(position["index"]),
                        "session_date": session_date.isoformat(),
                        "signal_timestamp": position["signal_timestamp"],
                        "reject_reason": "missing_squareoff_option_price",
                    })
            else:
                marks.append({
                    "setup": config.setup,
                    "configuration": config.config_id,
                    "scope": scope,
                    "index": str(position["index"]),
                    "session_date": session_date.isoformat(),
                    "signal_timestamp": position["signal_timestamp"],
                    "symbol": str(position["selected"]["symbol"]),
                    "mark_status": "partial_session_or_missing_exit",
                })
    return trades, marks, rejects


def _pullback_sweep_specs() -> list[dict[str, object]]:
    specs: list[dict[str, object]] = [{
        "configuration": "baseline",
        "factor": "baseline",
        "value": "legacy baseline",
        "pullback_bars": None,
        "ema_pair": (9, 21),
        "config": BASE_PULLBACK_CONFIG,
        "legacy_baseline": True,
        "no_follow_through_minutes": None,
    }]
    variants: list[tuple[str, object, dict[str, object]]] = []
    variants += [
        ("pullback_length", pair, {"pullback_bars": pair})
        for pair in ((1, 3), (2, 4), (2, 5))
    ]
    variants += [
        ("breakout_lookback", length, {"breakout_lookback": length})
        for length in (2, 3, 5)
    ]
    variants += [
        ("adx_threshold", threshold, {"adx_threshold": float(threshold)})
        for threshold in (15, 20, 25)
    ]
    variants += [
        ("ema_pair", pair, {"ema_pair": pair})
        for pair in ((5, 13), (8, 21), (9, 21))
    ]
    variants += [
        ("maximum_holding_minutes", minutes, {"hold_minutes": minutes})
        for minutes in (5, 10, 15)
    ]
    variants += [
        ("target_r", target, {"target_r": target})
        for target in (1.5, 2.0, 3.0)
    ]
    variants += [
        ("strike_selection", selection, {"strike_selection": selection})
        for selection in ("ATM", "one_strike_ITM", "one_strike_OTM")
    ]
    for minutes in (2, 3):
        variants.append((
            "no_follow_through_minutes",
            minutes,
            {"no_follow_through_minutes": minutes},
        ))

    for factor, value, changes in variants:
        if factor == "ema_pair":
            config_changes = {}
            ema_pair = value
            pullback_bars = (1, 4)
        elif factor == "pullback_length":
            config_changes = {}
            ema_pair = (9, 21)
            pullback_bars = value
        elif factor == "no_follow_through_minutes":
            config_changes = {}
            ema_pair = (9, 21)
            pullback_bars = (1, 4)
        else:
            config_changes = changes
            ema_pair = (9, 21)
            pullback_bars = (1, 4)
        config = replace(
            BASE_PULLBACK_CONFIG,
            config_id=f"{factor}_{str(value).replace(' ', '')}",
            **config_changes,
        )
        specs.append({
            "configuration": config.config_id,
            "factor": factor,
            "value": value,
            "pullback_bars": pullback_bars,
            "ema_pair": ema_pair,
            "config": config,
            "legacy_baseline": False,
            "no_follow_through_minutes": (
                int(value) if factor == "no_follow_through_minutes" else None
            ),
        })
    return specs


EVENT_RULE_POOL = (
    "ema_aligned",
    "roc1_aligned",
    "roc3_aligned",
    "breakout_3",
    "breakout_5",
    "bb_expanding",
    "atr_expansion_ge_1_5",
    "adx_rising",
    "structure_aligned",
    "option_momentum_1_aligned",
    "option_relative_volume_ge_15",
)


def _select_event_rule(
    rankings: Sequence[Mapping[str, object]],
) -> tuple[list[str], list[dict[str, object]]]:
    target_rows = {
        str(row["feature"]): row
        for row in rankings
        if row["label"] == "10pct_5m"
        and row["index"] == "ALL"
        and row["side"] == "ALL"
        and row["period"] == "ALL"
    }
    eligible = [
        row for feature, row in target_rows.items()
        if feature in EVENT_RULE_POOL
        and float(row["predictive_lift"]) >= 1.10
        and float(row["recall_pct"]) >= 5.0
        and 1.0 <= float(row["feature_frequency_pct"]) <= 90.0
        and float(row["precision_pct"]) > float(row["base_event_rate_pct"])
    ]
    eligible.sort(
        key=lambda row: (
            float(row["predictive_lift"]),
            float(row["recall_pct"]),
            float(row["precision_pct"]),
        ),
        reverse=True,
    )
    selected: list[str] = []
    selected_rows: list[dict[str, object]] = []
    breakout_candidates = [
        row for row in eligible
        if row["feature"] in ("breakout_3", "breakout_5")
    ]
    if breakout_candidates:
        selected_rows.append(breakout_candidates[0])
        selected.append(str(breakout_candidates[0]["feature"]))
    for row in eligible:
        feature = str(row["feature"])
        if feature in selected:
            continue
        selected.append(feature)
        selected_rows.append(row)
        if len(selected) == 3:
            break
    return selected, selected_rows


def _event_signal_maps(
    store: phase1.ReplayStore,
    rule_features: Sequence[str],
) -> dict[tuple[str, date], dict[int, tuple[str, float, float | None]]]:
    if not rule_features:
        return {}
    signals_by_day: dict[
        tuple[str, date], dict[int, tuple[str, float, float | None]]
    ] = {}
    for (index, session_date), day in store.days.items():
        day_signals: dict[int, tuple[str, float, float | None]] = {}
        for i, feature in enumerate(day.features):
            stamp = feature["timestamp"]
            if not ENTRY_START <= (stamp + timedelta(minutes=1)).time() <= ENTRY_END:
                continue
            for side in ("CE", "PE"):
                selected = phase1._select_contract(
                    store,
                    index=index,
                    side=side,
                    session_date=session_date,
                    signal_time=stamp,
                    spot_close=float(feature["close"]),
                    strike_selection="ATM",
                    min_premium=20,
                )
                if selected is None:
                    continue
                contract, strike = selected
                try:
                    expiry = date.fromisoformat(str(contract["expiry"])[:10])
                except ValueError:
                    continue
                snapshot = _feature_snapshot(
                    store,
                    index=index,
                    session_date=session_date,
                    side=side,
                    event_start=stamp + timedelta(minutes=1),
                    symbol=str(contract["symbol"]),
                    strike=float(strike),
                    expiry=expiry,
                )
                if snapshot is None:
                    continue
                if not all(bool(snapshot.get(name)) for name in rule_features):
                    continue
                if not bool(snapshot["option_momentum_5_under_10pct"]):
                    continue
                stop = float(feature["low"]) if side == "CE" else float(feature["high"])
                day_signals[i] = (side, stop, None)
                break
        signals_by_day[(index, session_date)] = day_signals
    return signals_by_day


def _combined_rule_metrics(
    samples: Sequence[Mapping[str, object]],
    rule_features: Sequence[str],
) -> list[dict[str, object]]:
    output: list[dict[str, object]] = []
    filters = (
        ("ALL", "ALL", "ALL"),
        ("NIFTY", "ALL", "ALL"),
        ("SENSEX", "ALL", "ALL"),
        ("ALL", "CE", "ALL"),
        ("ALL", "PE", "ALL"),
        ("ALL", "ALL", "november_development"),
        ("ALL", "ALL", "december_comparative"),
        ("NIFTY", "CE", "ALL"),
        ("NIFTY", "PE", "ALL"),
        ("SENSEX", "CE", "ALL"),
        ("SENSEX", "PE", "ALL"),
    )
    for index, side, period in filters:
        group = [
            row for row in samples
            if (index == "ALL" or row["index"] == index)
            and (side == "ALL" or row["side"] == side)
            and (period == "ALL" or row["period"] == period)
        ]
        predictions = [
            bool(rule_features)
            and all(bool(row.get(name)) for name in rule_features)
            and bool(row.get("option_momentum_5_under_10pct"))
            for row in group
        ]
        for label in TARGET_LABELS:
            actual = [bool(row.get(f"label_{label}")) for row in group]
            tp = sum(p and y for p, y in zip(predictions, actual))
            fp = sum(p and not y for p, y in zip(predictions, actual))
            fn = sum(not p and y for p, y in zip(predictions, actual))
            tn = sum(not p and not y for p, y in zip(predictions, actual))
            positives = tp + fn
            base_rate = positives / len(group) if group else 0
            precision = tp / (tp + fp) if tp + fp else 0
            output.append({
                "index": index,
                "side": side,
                "period": period,
                "label": label,
                "rule_features": ";".join(rule_features),
                "rule_gate": "option_momentum_5_under_10pct",
                "sample_count": len(group),
                "signals": sum(predictions),
                "positive_events": positives,
                "precision_pct": round(100 * precision, 4),
                "recall_pct": round(100 * tp / positives, 4) if positives else 0.0,
                "false_positive_rate_pct": round(
                    100 * fp / (fp + tn), 4
                ) if fp + tn else 0.0,
                "base_event_rate_pct": round(100 * base_rate, 4),
                "predictive_lift": round(precision / base_rate, 4) if base_rate else 0.0,
                "true_positive": tp,
                "false_positive": fp,
                "false_negative": fn,
                "true_negative": tn,
            })
    return output


def _trade_summary(
    trades: Sequence[Mapping[str, object]],
    *,
    config: phase1.Config,
    experiment_type: str,
    factor: str,
    value: object,
    tested_sessions: int,
    rejects: Sequence[Mapping[str, object]],
    marks: Sequence[Mapping[str, object]],
) -> dict[str, object]:
    metrics = phase1._metric_rows(trades)
    timed = [
        float(row["time_to_mfe_minutes"])
        for row in trades
        if row.get("time_to_mfe_minutes") not in (None, "")
    ]
    return {
        "setup": config.setup,
        "configuration": config.config_id,
        "experiment_type": experiment_type,
        "factor": factor,
        "value": value,
        "scope": "COMBINED",
        "strike_selection": config.strike_selection,
        "slippage_rate_per_side": config.slippage_rate,
        "target_r": config.target_r,
        "maximum_holding_minutes": config.hold_minutes,
        "initial_capital_inr": CAPITAL_INR,
        "tested_sessions": tested_sessions,
        "rejected_signals": len(rejects),
        "open_positions": len(marks),
        "average_time_to_mfe_minutes": (
            round(statistics.mean(timed), 2) if timed else 0.0
        ),
        "average_premium_mfe_pct_10m": round(
            statistics.mean(
                float(row["premium_mfe_pct_10m"]) for row in trades
            ) * 100, 4,
        ) if trades else 0.0,
        "average_underlying_mfe_r": round(
            statistics.mean(
                float(row["underlying_mfe_r"])
                for row in trades if "underlying_mfe_r" in row
            ), 4,
        ) if trades else 0.0,
        "peak_capital_required_inr": metrics["peak_capital_deployed_inr"],
        **metrics,
    }


def _group_trade_summary(
    trades: Sequence[Mapping[str, object]],
    *,
    setup: str,
    configuration: str,
) -> list[dict[str, object]]:
    dimensions: tuple[tuple[str, tuple[str, ...]], ...] = (
        ("index", ("NIFTY", "SENSEX")),
        ("side", ("CE", "PE")),
        ("period", ("november_development", "december_comparative")),
        ("time_bucket", ("before_10", "after_10")),
        ("expiry_type", ("expiry", "non_expiry")),
    )
    output: list[dict[str, object]] = []
    for dimension, values in dimensions:
        for value in values:
            group = [
                row for row in trades
                if (
                    row["index"] == value if dimension == "index"
                    else row["side"] == value if dimension == "side"
                    else row["period"] == value if dimension == "period"
                    else row["entry_time_bucket"] == value
                    if dimension == "time_bucket"
                    else ("expiry" if row["expiry_day"] else "non_expiry") == value
                )
            ]
            metrics = phase1._metric_rows(group)
            output.append({
                "setup": setup,
                "configuration": configuration,
                "group_type": dimension,
                "group_value": value,
                "trades": metrics["trades"],
                "net_pnl_inr": metrics["net_pnl_inr"],
                "profit_factor": metrics["profit_factor"],
                "max_drawdown_inr": metrics["max_drawdown_inr"],
                "expectancy_inr": metrics["expectancy_inr"],
                "win_rate_pct": metrics["win_rate_pct"],
                "average_holding_minutes": metrics["average_holding_minutes"],
                "average_time_to_mfe_minutes": round(
                    statistics.mean(
                        float(row["time_to_mfe_minutes"]) for row in group
                    ), 2,
                ) if group else 0.0,
                "peak_capital_required_inr": metrics["peak_capital_deployed_inr"],
            })
    return output


def _capture_summary(
    events: Sequence[Mapping[str, object]],
    trades: Sequence[Mapping[str, object]],
    *,
    setup: str,
    configuration: str,
) -> list[dict[str, object]]:
    underlying_events = [row for row in events if row["event_unit"] == "underlying"]
    output: list[dict[str, object]] = []
    for label in TARGET_LABELS:
        targets = [row for row in underlying_events if row.get(f"label_{label}")]
        captured = 0
        for event in targets:
            event_time = datetime.fromisoformat(str(event["event_start"])) + timedelta(minutes=1)
            matched = any(
                row["index"] == event["index"]
                and row["side"] == event["side"]
                and row["session_date"] == event["session_date"]
                and datetime.fromisoformat(str(row["entry_timestamp"])) <= event_time
                and datetime.fromisoformat(str(row["exit_timestamp"])) > event_time
                for row in trades
            )
            captured += int(matched)
        output.append({
            "setup": setup,
            "configuration": configuration,
            "label": label,
            "underlying_events": len(targets),
            "captured_events": captured,
            "capture_pct": round(100 * captured / len(targets), 4) if targets else 0.0,
        })
    return output


def _phase1_setup_baselines(
    trades: Sequence[Mapping[str, str]],
) -> list[dict[str, object]]:
    output: list[dict[str, object]] = []
    for setup in (
        "A_bollinger_squeeze",
        "B_pivot_momentum",
        "C_pullback_continuation",
        "D_failed_breakout",
    ):
        group = [row for row in trades if row["setup"] == setup]
        output.append({
            "setup": setup,
            "configuration": "baseline",
            "scope": "COMBINED",
            "strike_selection": "ATM",
            "slippage_rate_per_side": 0.0025,
            "reference_trade_count": len(group),
            **phase1._metric_rows(group),
        })
    return output


def _run_research(
    *,
    candle_dir: Path,
    output_dir: Path,
    start_date: date,
    end_date: date,
    capital_inr: float = CAPITAL_INR,
) -> dict[str, Path]:
    data = load_replay_data(
        candle_dir=candle_dir,
        start_date=start_date,
        end_date=end_date,
    )
    store = phase1._build_store(data)
    candidates = _read_phase1_event_candidates()
    contract_events = _cluster_events(
        candidates, contract_level=True, store=store,
    )
    underlying_events = _phase1_underlying_events(candidates, store)
    event_rows = contract_events + underlying_events
    event_counts = _event_count_rows(event_rows)

    controls = _control_samples(store)
    feature_rankings = _feature_rankings(controls)
    matched_pairs, paired_features = _match_controls(event_rows, controls)
    matched_summary = _matched_feature_summary(paired_features)

    phase1_trades = _load_phase1_baseline()
    diagnostics = [
        _diagnose_trade(store, row)
        for row in phase1_trades
        if row["setup"] in ("A_bollinger_squeeze", "D_failed_breakout")
    ]
    diagnostic_summary = _setup_diagnostic_summary(diagnostics)
    pivot_rows = _pivot_rejections(store)

    summaries: list[dict[str, object]] = []
    pullback_summaries: list[dict[str, object]] = []
    pullback_groups: list[dict[str, object]] = []
    pullback_trades: list[dict[str, object]] = []
    pullback_rejects: list[dict[str, object]] = []
    pullback_marks: list[dict[str, object]] = []
    captured_events: list[dict[str, object]] = []
    pullback_baseline_trades: list[dict[str, object]] = []
    base_signals_store: phase1.ReplayStore | None = None
    base_signals: Mapping[
        tuple[str, date], Mapping[int, tuple[str, float, float | None]]
    ] = {}

    tested_sessions = len(store.sessions)
    for spec in _pullback_sweep_specs():
        config = spec["config"]
        assert isinstance(config, phase1.Config)
        variant_store = _variant_store(
            store,
            config,
            ema_pair=spec["ema_pair"],
            pullback_bars=spec["pullback_bars"],
            legacy_baseline=bool(spec["legacy_baseline"]),
        )
        signals = {
            key: day.signals[config.setup]
            for key, day in variant_store.days.items()
        }
        trades, marks, rejects = _run_variant(
            variant_store,
            config,
            signals,
            no_follow_through_minutes=spec["no_follow_through_minutes"],
            initial_capital=capital_inr,
        )
        enriched = [
            _diagnose_trade(variant_store, row)
            for row in trades
        ]
        summary = _trade_summary(
            enriched,
            config=config,
            experiment_type="pullback_one_factor_sweep",
            factor=str(spec["factor"]),
            value=spec["value"],
            tested_sessions=tested_sessions,
            rejects=rejects,
            marks=marks,
        )
        summary.update({
            "pullback_candle_range": (
                f"{spec['pullback_bars'][0]}-{spec['pullback_bars'][1]}"
                if spec["pullback_bars"] else "legacy impulse distance 2-5"
            ),
            "ema_pair": f"{spec['ema_pair'][0]}/{spec['ema_pair'][1]}",
            "no_follow_through_minutes": (
                spec["no_follow_through_minutes"] or ""
            ),
        })
        pullback_summaries.append(summary)
        summaries.append(summary)
        pullback_groups.extend(_group_trade_summary(
            enriched,
            setup=config.setup,
            configuration=config.config_id,
        ))
        for row in enriched:
            row.update({
                "experiment_type": "pullback_one_factor_sweep",
                "factor": spec["factor"],
                "factor_value": spec["value"],
                "pullback_candle_range": summary["pullback_candle_range"],
                "ema_pair": summary["ema_pair"],
                "no_follow_through_minutes": summary["no_follow_through_minutes"],
            })
        pullback_trades.extend(enriched)
        pullback_rejects.extend(rejects)
        pullback_marks.extend(marks)
        captured_events.extend(_capture_summary(
            underlying_events,
            enriched,
            setup=config.setup,
            configuration=config.config_id,
        ))
        if spec["configuration"] == "baseline":
            pullback_baseline_trades = enriched
            base_signals_store = variant_store
            base_signals = signals

    if base_signals_store is None:
        raise RuntimeError("The baseline pullback configuration was not run.")

    baseline_summary = phase1._metric_rows(pullback_baseline_trades)
    reference_trades = [
        row for row in phase1_trades
        if row["setup"] == "C_pullback_continuation"
    ]
    reference_metrics = phase1._metric_rows(reference_trades)
    baseline_verification = [{
        "phase1_reference_trades": reference_metrics["trades"],
        "phase2_runner_trades": baseline_summary["trades"],
        "phase1_reference_net_pnl_inr": reference_metrics["net_pnl_inr"],
        "phase2_runner_net_pnl_inr": baseline_summary["net_pnl_inr"],
        "phase1_reference_profit_factor": reference_metrics["profit_factor"],
        "phase2_runner_profit_factor": baseline_summary["profit_factor"],
        "phase1_reference_max_drawdown_inr": reference_metrics["max_drawdown_inr"],
        "phase2_runner_max_drawdown_inr": baseline_summary["max_drawdown_inr"],
        "baseline_parity": (
            reference_metrics["trades"] == baseline_summary["trades"]
            and abs(
                float(reference_metrics["net_pnl_inr"])
                - float(baseline_summary["net_pnl_inr"])
            ) < 0.01
            and abs(
                float(reference_metrics["profit_factor"])
                - float(baseline_summary["profit_factor"])
            ) < 0.000001
            and abs(
                float(reference_metrics["max_drawdown_inr"])
                - float(baseline_summary["max_drawdown_inr"])
            ) < 0.01
        ),
    }]
    if not baseline_verification[0]["baseline_parity"]:
        raise RuntimeError(
            "Phase 2 baseline does not reproduce the preserved Phase 1 pullback result."
        )

    pullback_slippage_rows: list[dict[str, object]] = []
    for rate in SLIPPAGE_RATES:
        config = replace(
            BASE_PULLBACK_CONFIG,
            config_id=f"slippage_{rate:.4f}",
            slippage_rate=rate,
        )
        trades, marks, rejects = _run_variant(
            base_signals_store,
            config,
            base_signals,
            initial_capital=capital_inr,
        )
        enriched = [_diagnose_trade(base_signals_store, row) for row in trades]
        summary = _trade_summary(
            enriched,
            config=config,
            experiment_type="pullback_slippage_sensitivity",
            factor="slippage_rate_per_side",
            value=rate,
            tested_sessions=tested_sessions,
            rejects=rejects,
            marks=marks,
        )
        pullback_slippage_rows.append(summary)
        summaries.append(summary)
        pullback_groups.extend(_group_trade_summary(
            enriched,
            setup=config.setup,
            configuration=config.config_id,
        ))
        for row in enriched:
            row.update({
                "experiment_type": "pullback_slippage_sensitivity",
                "factor": "slippage_rate_per_side",
                "factor_value": rate,
            })
        pullback_trades.extend(enriched)
        pullback_rejects.extend(rejects)
        pullback_marks.extend(marks)
        captured_events.extend(_capture_summary(
            underlying_events,
            enriched,
            setup=config.setup,
            configuration=config.config_id,
        ))

    rule_features, selected_rule_rows = _select_event_rule(feature_rankings)
    rule_metrics = _combined_rule_metrics(controls, rule_features)
    event_rule_rows: list[dict[str, object]] = []
    if rule_features:
        for feature in rule_features:
            rank = next(
                (
                    row for row in selected_rule_rows
                    if row["feature"] == feature
                ),
                {},
            )
            event_rule_rows.append({
                "rule_type": "confirmation",
                "feature": feature,
                "minimum_lift": 1.10,
                "minimum_recall_pct": 5.0,
                "feature_frequency_limit_pct": "1-90",
                **rank,
            })
        event_rule_rows.append({
            "rule_type": "anti_late_entry_gate",
            "feature": "option_momentum_5_under_10pct",
            "rule": "Prior five-minute option premium appreciation must be below 10%.",
            "note": "Applied as an early-entry guard; all inputs are available before the next option-open fill.",
        })
    else:
        event_rule_rows.append({
            "rule_type": "rejected",
            "feature": "",
            "rule": "No event-driven entry candidate passed the minimum predictive-lift and recall screen.",
            "minimum_lift": 1.10,
            "minimum_recall_pct": 5.0,
        })

    event_summaries: list[dict[str, object]] = []
    event_groups: list[dict[str, object]] = []
    event_trades: list[dict[str, object]] = []
    event_rejects: list[dict[str, object]] = []
    event_marks: list[dict[str, object]] = []
    event_capture_rows: list[dict[str, object]] = []
    event_signals = _event_signal_maps(store, rule_features)
    event_base_config = phase1.Config(
        setup="E_event_driven",
        config_id="event_rule_baseline",
        hold_minutes=10,
        target_r=2.0,
        atr_expansion=1.5,
        body_ratio=0.60,
        breakout_lookback=3,
        adx_threshold=20.0,
        use_5m_supertrend=True,
        strike_selection="ATM",
        min_premium=20.0,
        slippage_rate=0.0025,
    )
    for rate in SLIPPAGE_RATES:
        config = replace(
            event_base_config,
            config_id=f"event_rule_slippage_{rate:.4f}",
            slippage_rate=rate,
        )
        trades, marks, rejects = _run_variant(
            store,
            config,
            event_signals,
            exit_on_ema_reversal=False,
            initial_capital=capital_inr,
        )
        enriched = [_diagnose_trade(store, row) for row in trades]
        summary = _trade_summary(
            enriched,
            config=config,
            experiment_type="event_strategy_slippage_sensitivity",
            factor="slippage_rate_per_side",
            value=rate,
            tested_sessions=tested_sessions,
            rejects=rejects,
            marks=marks,
        )
        summary["rule_features"] = ";".join(rule_features)
        summary["rule_gate"] = "option_momentum_5_under_10pct"
        summary["candidate_status"] = "rejected_development_sample"
        event_summaries.append(summary)
        summaries.append(summary)
        event_groups.extend(_group_trade_summary(
            enriched,
            setup=config.setup,
            configuration=config.config_id,
        ))
        for row in enriched:
            row.update({
                "experiment_type": "event_strategy_slippage_sensitivity",
                "rule_features": ";".join(rule_features),
                "rule_gate": "option_momentum_5_under_10pct",
            })
        event_trades.extend(enriched)
        event_rejects.extend(rejects)
        event_marks.extend(marks)
        event_capture_rows.extend(_capture_summary(
            underlying_events,
            enriched,
            setup=config.setup,
            configuration=config.config_id,
        ))

    diagnostic_result = next(
        (
            row for row in event_summaries
            if float(row["value"]) == 0.0025
        ),
        None,
    )
    signal_quality = next(
        (
            row for row in rule_metrics
            if row["index"] == "ALL"
            and row["side"] == "ALL"
            and row["period"] == "ALL"
            and row["label"] == "10pct_5m"
        ),
        None,
    )
    if diagnostic_result is not None:
        event_rule_rows.append({
            "rule_type": "development_decision",
            "candidate_status": "REJECTED_FOR_FURTHER_OPTIMIZATION",
            "feature": ";".join(rule_features),
            "rule": "Diagnostic candidate only; do not treat as a strategy.",
            "net_pnl_inr_at_0_25pct_slippage": diagnostic_result["net_pnl_inr"],
            "profit_factor_at_0_25pct_slippage": diagnostic_result["profit_factor"],
            "max_drawdown_inr_at_0_25pct_slippage": diagnostic_result["max_drawdown_inr"],
            "trade_count_at_0_25pct_slippage": diagnostic_result["trades"],
            "signal_precision_10pct_5m_pct": (
                signal_quality["precision_pct"] if signal_quality else ""
            ),
            "signal_recall_10pct_5m_pct": (
                signal_quality["recall_pct"] if signal_quality else ""
            ),
            "signal_base_event_rate_10pct_5m_pct": (
                signal_quality["base_event_rate_pct"] if signal_quality else ""
            ),
            "reason": "The univariate lift was weak and the combined signal plus anti-late-entry gate underperformed the sampled base event rate and produced negative development P&L after fees and slippage.",
        })

    phase1_baselines = _phase1_setup_baselines(phase1_trades)
    assumptions = [
        {"assumption": "source_preservation", "value": "Phase 1 strategy module, Phase 1 CSV outputs, and original strategy scripts are read-only inputs; all Phase 2 outputs use a separate directory."},
        {"assumption": "event_causality", "value": "Event features use the last fully completed 1-minute underlying and option bars before event_start. Subsequent option prices are used only as labels."},
        {"assumption": "event_deduplication", "value": "Contract events cluster overlapping 10-minute windows within one symbol; underlying events additionally cluster across strikes and expiries by index, side, and session. The strongest observed contract return represents each 10-minute cluster, matching Phase 1 event-label conventions."},
        {"assumption": "event_minimum_premium", "value": "Primary event analysis excludes option premiums below INR 20; returns use 0.25% adverse slippage per side."},
        {"assumption": "controls", "value": "Control sample uses nearest-expiry ATM options at 5-minute intervals, matched by index, side, session date, 30-minute time bucket, expiry proximity, and premium range when available."},
        {"assumption": "predictive_metrics", "value": "Precision, recall, false-positive rate, base event rate, and lift are descriptive on the sampled Nov-Dec development data and are not out-of-sample estimates."},
        {"assumption": "setup_diagnostics", "value": "Existing Bollinger and failed-breakout trades are read from the preserved Phase 1 combined/ATM/0.25%-slippage trade log. Late-entry indicator compares the prior five-minute option gain with post-entry MFE."},
        {"assumption": "pivot_diagnostics", "value": "Pivot counts use completed 1-minute candles with the Phase 1 entry window and the original pivot-momentum conditions."},
        {"assumption": "pullback_sweeps", "value": "Each sweep changes one factor at a time around the preserved legacy baseline; fees, capital, one-position rule, entry/exit execution, and 0.25% baseline slippage remain unchanged."},
        {"assumption": "pullback_lengths", "value": "The preserved Phase 1 legacy impulse distance 2-5 corresponds to 1-4 intervening pullback candles. Requested 1-3, 2-4, and 2-5 ranges are tested as actual intervening candle counts."},
        {"assumption": "event_strategy_selection", "value": "Up to three confirmation features are selected from 10%/5m sample rankings if lift >=1.10, recall >=5%, frequency 1-90%, and precision exceeds the base rate. A separate anti-late-entry gate requires prior 5-minute premium appreciation below 10%."},
        {"assumption": "execution_and_capital", "value": f"Existing option selection, 2-lot size, fee model, next-option-open fills, stop-first ambiguity, one open position per scope, and INR {capital_inr:.2f} starting equity are retained."},
        {"assumption": "validation", "value": "November and December are development data only. Freeze candidate rules before fresh chronological out-of-sample validation."},
    ]

    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        "event_counts": output_dir / "event_counts.csv",
        "contract_events": output_dir / "contract_event_analysis.csv",
        "underlying_events": output_dir / "underlying_event_analysis.csv",
        "control_samples": output_dir / "feature_control_samples.csv",
        "feature_rankings": output_dir / "feature_rankings.csv",
        "matched_pairs": output_dir / "matched_control_pairs.csv",
        "matched_feature_summary": output_dir / "matched_feature_summary.csv",
        "setup_diagnostics": output_dir / "existing_setup_trade_diagnostics.csv",
        "setup_diagnostic_summary": output_dir / "existing_setup_diagnostic_summary.csv",
        "pivot_rejections": output_dir / "pivot_momentum_rejections.csv",
        "phase1_baselines": output_dir / "phase1_setup_baselines.csv",
        "baseline_verification": output_dir / "pullback_baseline_verification.csv",
        "pullback_summary": output_dir / "pullback_configuration_summary.csv",
        "pullback_slippage": output_dir / "pullback_slippage_sensitivity.csv",
        "pullback_groups": output_dir / "pullback_group_summary.csv",
        "pullback_trades": output_dir / "pullback_trade_log.csv",
        "pullback_rejections": output_dir / "pullback_rejections.csv",
        "pullback_marks": output_dir / "pullback_open_marks.csv",
        "pullback_capture": output_dir / "pullback_explosive_event_capture.csv",
        "rule": output_dir / "event_strategy_rule.csv",
        "rule_metrics": output_dir / "event_strategy_signal_metrics.csv",
        "event_summary": output_dir / "event_strategy_configuration_summary.csv",
        "event_groups": output_dir / "event_strategy_group_summary.csv",
        "event_trades": output_dir / "event_strategy_trade_log.csv",
        "event_rejections": output_dir / "event_strategy_rejections.csv",
        "event_marks": output_dir / "event_strategy_open_marks.csv",
        "event_capture": output_dir / "event_strategy_explosive_event_capture.csv",
        "all_summary": output_dir / "configuration_summary.csv",
        "coverage": output_dir / "coverage.csv",
        "assumptions": output_dir / "assumptions.csv",
    }
    _write_csv(outputs["event_counts"], event_counts)
    _write_csv(
        outputs["contract_events"],
        contract_events,
        empty_fields=("event_id", "event_unit", "event_thresholds"),
    )
    _write_csv(
        outputs["underlying_events"],
        underlying_events,
        empty_fields=("event_id", "event_unit", "event_thresholds"),
    )
    _write_csv(outputs["control_samples"], controls)
    _write_csv(outputs["feature_rankings"], feature_rankings)
    _write_csv(outputs["matched_pairs"], matched_pairs)
    _write_csv(outputs["matched_feature_summary"], matched_summary)
    _write_csv(outputs["setup_diagnostics"], diagnostics)
    _write_csv(outputs["setup_diagnostic_summary"], diagnostic_summary)
    _write_csv(outputs["pivot_rejections"], pivot_rows)
    _write_csv(outputs["phase1_baselines"], phase1_baselines)
    _write_csv(outputs["baseline_verification"], baseline_verification)
    _write_csv(outputs["pullback_summary"], pullback_summaries)
    _write_csv(outputs["pullback_slippage"], pullback_slippage_rows)
    _write_csv(outputs["pullback_groups"], pullback_groups)
    _write_csv(outputs["pullback_trades"], pullback_trades)
    _write_csv(outputs["pullback_rejections"], pullback_rejects)
    _write_csv(outputs["pullback_marks"], pullback_marks)
    _write_csv(outputs["pullback_capture"], captured_events)
    _write_csv(outputs["rule"], event_rule_rows)
    _write_csv(outputs["rule_metrics"], rule_metrics)
    _write_csv(outputs["event_summary"], event_summaries)
    _write_csv(outputs["event_groups"], event_groups)
    _write_csv(outputs["event_trades"], event_trades)
    _write_csv(outputs["event_rejections"], event_rejects)
    _write_csv(outputs["event_marks"], event_marks)
    _write_csv(outputs["event_capture"], event_capture_rows)
    _write_csv(outputs["all_summary"], summaries)
    _write_csv(outputs["coverage"], phase1._coverage_rows(store))
    _write_csv(outputs["assumptions"], assumptions)
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run isolated Kingmaker Momentum Scalper Phase 2 research."
    )
    parser.add_argument("--candle-dir", type=Path, default=DEFAULT_CANDLE_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--start-date", type=date.fromisoformat, default=DEFAULT_START_DATE)
    parser.add_argument("--end-date", type=date.fromisoformat, default=DEFAULT_END_DATE)
    parser.add_argument("--capital-inr", type=float, default=CAPITAL_INR)
    args = parser.parse_args()
    outputs = _run_research(
        candle_dir=args.candle_dir,
        output_dir=args.output_dir,
        start_date=args.start_date,
        end_date=args.end_date,
        capital_inr=args.capital_inr,
    )
    for name, path in outputs.items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
