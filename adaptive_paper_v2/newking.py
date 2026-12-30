"""Isolated AMIE + Kingmaker short-hold options replay."""

import argparse
import statistics
from bisect import bisect_right
from collections import defaultdict
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Mapping, Sequence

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
DEFAULT_OUTPUT_DIR = WORKSPACE / "data" / "newking"
ENTRY_START = time(10, 30)
ENTRY_END = time(14, 30)
SQUARE_OFF = time(15, 20)
LOTS = 2
CAPITAL_INR = 40_000.0
MINIMUM_CONFLUENCES = 4


def _latest_completed_indicator(
    indicators: Sequence[kingmaker.IndicatorBar],
    timestamps: Sequence[datetime],
    confirmation_time: datetime,
) -> kingmaker.IndicatorBar | None:
    position = bisect_right(timestamps, confirmation_time) - 1
    return indicators[position] if position >= 0 else None


def _new_candidate_edge(
    side: str | None,
    previous_side: str | None,
) -> tuple[str | None, str | None]:
    if side is None:
        return None, None
    if side == previous_side:
        return None, previous_side
    return side, side


def _directional_score(
    feature: Mapping[str, object],
    king_bar: kingmaker.IndicatorBar,
    *,
    pivot: float | None,
    resistance_1: float | None,
    support_1: float | None,
    previous_features: Sequence[Mapping[str, object]],
) -> tuple[str | None, dict[str, object]]:
    close = float(feature["close"])
    fast = feature["fast_ema"]
    slow = feature["slow_ema"]
    side: str | None = None
    if fast is not None and slow is not None:
        if close > float(fast) and float(fast) > float(slow):
            side = "CE"
        elif close < float(fast) and float(fast) < float(slow):
            side = "PE"
    if side is None:
        return None, {"rejection": "no_amie_ema_trend"}

    bullish = side == "CE"
    st_aligned = (
        king_bar.supertrend is not None
        and king_bar.supertrend_direction == (1 if bullish else -1)
        and (
            king_bar.close > king_bar.supertrend
            if bullish else king_bar.close < king_bar.supertrend
        )
    )
    if not st_aligned:
        return None, {"rejection": "kingmaker_supertrend_misaligned"}

    prior = list(previous_features[-3:])
    prior_high = max(float(row["high"]) for row in prior) if len(prior) == 3 else None
    prior_low = min(float(row["low"]) for row in prior) if len(prior) == 3 else None
    breakout_3 = (
        close > prior_high if bullish and prior_high is not None
        else close < prior_low if prior_low is not None
        else False
    )
    atr = feature["atr"]
    atr_baseline = feature["atr_baseline"]
    atr_expansion = (
        atr is not None
        and atr_baseline is not None
        and float(atr) > float(atr_baseline) * 1.10
    )
    bb_breakout = (
        king_bar.bollinger_upper is not None
        and king_bar.bollinger_lower is not None
        and (
            king_bar.close > king_bar.bollinger_upper
            if bullish else king_bar.close < king_bar.bollinger_lower
        )
    )
    if not (breakout_3 or atr_expansion or bb_breakout):
        return None, {"rejection": "no_acceleration_trigger"}

    rsi = feature["rsi"]
    macd = feature["macd_histogram"]
    adx = feature["adx"]
    plus_di = feature["plus_di"]
    minus_di = feature["minus_di"]
    mean_line = feature["mean_line"]
    prior_volumes = [
        float(row["volume"]) for row in previous_features[-20:]
        if float(row.get("volume") or 0) > 0
    ]
    current_volume = float(feature.get("volume") or 0)
    volume_expansion = (
        bool(prior_volumes)
        and current_volume >= statistics.mean(prior_volumes) * 1.05
        and (
            float(feature["close"]) > float(feature["open"])
            if bullish else float(feature["close"]) < float(feature["open"])
        )
    )
    current_width = feature["bb_width"]
    previous_width = previous_features[-1].get("bb_width") if previous_features else None
    bb_width_expansion = (
        current_width is not None
        and previous_width is not None
        and float(current_width) > float(previous_width)
    )
    roc_3 = (
        close / float(previous_features[-3]["close"]) - 1
        if len(previous_features) >= 3 and float(previous_features[-3]["close"]) != 0
        else None
    )
    roc_aligned = roc_3 is not None and (roc_3 > 0 if bullish else roc_3 < 0)

    conditions = {
        "amie_rsi": rsi is not None and (float(rsi) > 52 if bullish else float(rsi) < 48),
        "amie_macd": macd is not None and (float(macd) > 0 if bullish else float(macd) < 0),
        "amie_vwap_mean": mean_line is not None and (close > float(mean_line) if bullish else close < float(mean_line)),
        "amie_adx_dmi": (
            adx is not None and plus_di is not None and minus_di is not None
            and float(adx) >= 20
            and (float(plus_di) > float(minus_di) if bullish else float(minus_di) > float(plus_di))
        ),
        "amie_volume": volume_expansion,
        "amie_structure": feature["external_structure"] == (1 if bullish else -1),
        "amie_atr_expansion": atr_expansion,
        "amie_bb_width_expansion": bb_width_expansion,
        "kingmaker_rsi_extreme": (
            king_bar.rsi is not None
            and (king_bar.rsi > 70 if bullish else king_bar.rsi < 30)
        ),
        "kingmaker_pivot_break": (
            resistance_1 is not None and close > resistance_1
            if bullish else support_1 is not None and close < support_1
        ),
        "kingmaker_bb_breakout": bb_breakout,
        "one_minute_three_bar_breakout": breakout_3,
        "roc_3_aligned": roc_aligned,
    }
    score = sum(bool(value) for value in conditions.values())
    details: dict[str, object] = {
        "side": side,
        "confluence_score": score,
        "minimum_confluences": MINIMUM_CONFLUENCES,
        "acceleration_trigger": (
            "three_bar_breakout" if breakout_3
            else "atr_expansion" if atr_expansion
            else "five_minute_bollinger_breakout"
        ),
        "pivot": pivot,
        "kingmaker_supertrend_direction": king_bar.supertrend_direction,
        "kingmaker_rsi": king_bar.rsi,
        **conditions,
    }
    if score < MINIMUM_CONFLUENCES:
        details["rejection"] = "insufficient_confluence"
        return None, details
    return side, details


def _build_signals(
    data: ReplayData,
) -> tuple[newtrial.NewTrialStore, list[dict[str, object]]]:
    feature_config = newtrial.Config(
        config_id="newking",
        require_htf=False,
        require_volume=False,
        require_structure=False,
        require_adx=False,
    )
    store = newtrial._build_features(data, feature_config)
    complete_dates = {
        session_date
        for session_date, _, complete in data.sessions
        if complete
    }
    signals: list[dict[str, object]] = []
    for (index, session_date), features in store.features.items():
        session_bars = sorted(
            (
                row for row in data.index_bars.get((index, session_date), [])
                if not int(row.get("partial") or 0)
            ),
            key=lambda row: row["timestamp"],
        )
        five_minute_bars = kingmaker.aggregate_bars(session_bars, 5)
        indicators = kingmaker.calculate_indicators(five_minute_bars)
        indicator_timestamps = [bar.timestamp for bar in indicators]

        prior_dates = sorted(
            day for day in complete_dates
            if day < session_date and (index, day) in data.index_bars
        )
        pivot = resistance_1 = support_1 = None
        if prior_dates:
            previous_bars = data.index_bars[(index, prior_dates[-1])]
            pivot, resistance_1, support_1 = kingmaker.traditional_pivots(
                previous_bars
            )

        previous_candidate_side: str | None = None
        for position, feature in enumerate(features):
            stamp = feature["timestamp"]
            confirmation_time = stamp + timedelta(minutes=1)
            king_bar = _latest_completed_indicator(
                indicators,
                indicator_timestamps,
                confirmation_time,
            )
            if king_bar is None:
                details = {"rejection": "kingmaker_indicators_unavailable"}
                side = None
            else:
                feature["kingmaker_supertrend_direction"] = (
                    king_bar.supertrend_direction
                )
                previous = features[max(0, position - 20):position]
                side, details = _directional_score(
                    feature,
                    king_bar,
                    pivot=pivot,
                    resistance_1=resistance_1,
                    support_1=support_1,
                    previous_features=previous,
                )
            in_entry_window = (
                ENTRY_START <= confirmation_time.time() <= ENTRY_END
            )
            if not in_entry_window:
                side = None
                previous_candidate_side = None
            else:
                side, previous_candidate_side = _new_candidate_edge(
                    side, previous_candidate_side
                )
            feature["new_signal"] = side
            feature["newking_details"] = details
            if side is not None:
                signals.append({
                    "index": index,
                    "session_date": session_date.isoformat(),
                    "timestamp": stamp.isoformat(sep=" "),
                    "confirmation_time": confirmation_time.isoformat(sep=" "),
                    "side": side,
                    "spot_close": feature["close"],
                    "confluence_score": details["confluence_score"],
                    "acceleration_trigger": details["acceleration_trigger"],
                    **{
                        key: value for key, value in details.items()
                        if key.startswith(("amie_", "kingmaker_", "one_minute_", "roc_"))
                    },
                })
    return store, signals


def _build_option_series(
    data: ReplayData,
) -> dict[tuple[str, date], dict[str, list[dict[str, str]]]]:
    grouped: dict[tuple[str, date], dict[str, list[dict[str, str]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for (index, symbol), rows in data.rows_by_symbol.items():
        if index not in ("NIFTY", "SENSEX"):
            continue
        for row in rows:
            session_date = datetime.fromisoformat(row["timestamp"]).date()
            grouped[(index, session_date)][symbol].append(row)
    for symbols in grouped.values():
        for rows in symbols.values():
            rows.sort(key=lambda row: row["timestamp"])
    return grouped


def _build_trade(
    position: Mapping[str, object],
    exit_row: Mapping[str, str],
    exit_reason: str,
    option_series: Sequence[Mapping[str, str]],
    *,
    configuration: str,
    target_r: float,
    slippage_rate: float,
) -> dict[str, object]:
    index = str(position["index"])
    session_date = position["session_date"]
    selected = position["selected"]
    entry_row = position["entry_row"]
    raw_entry = float(entry_row["open"])
    raw_exit = float(exit_row["open"])
    entry_price = newtrial._execution_price(raw_entry, slippage_rate, True)
    exit_price = newtrial._execution_price(raw_exit, slippage_rate, False)
    lot_size = int(float(selected["lot_size"]))
    quantity = lot_size * LOTS
    entry_fee = option_order_charges(
        index=index, premium=entry_price, quantity=quantity, is_buy=True
    )["total_charges_inr"]
    exit_fee = option_order_charges(
        index=index, premium=exit_price, quantity=quantity, is_buy=False
    )["total_charges_inr"]
    gross = (exit_price - entry_price) * quantity
    entry_time = datetime.fromisoformat(str(entry_row["timestamp"]))
    exit_time = datetime.fromisoformat(str(exit_row["timestamp"]))
    held = [
        row for row in option_series
        if entry_time <= datetime.fromisoformat(row["timestamp"]) <= exit_time
        and newtrial._valid_option_bar(row)
    ]
    if held:
        high_row = max(held, key=lambda row: float(row["high"]))
        low_row = min(held, key=lambda row: float(row["low"]))
        mfe_pct = float(high_row["high"]) / raw_entry - 1
        mae_pct = float(low_row["low"]) / raw_entry - 1
        mfe_time = datetime.fromisoformat(high_row["timestamp"])
        mae_time = datetime.fromisoformat(low_row["timestamp"])
    else:
        mfe_pct = mae_pct = 0.0
        mfe_time = mae_time = entry_time
    expiry = date.fromisoformat(str(selected["expiry"])[:10])
    return {
        "setup": "newking",
        "configuration": configuration,
        "index": index,
        "session_date": session_date.isoformat(),
        "period": (
            "november_development"
            if session_date.month == 11 else "december_comparative"
        ),
        "signal_timestamp": position["signal_timestamp"],
        "side": position["side"],
        "option_symbol": selected["symbol"],
        "option_expiry": expiry.isoformat(),
        "expiry_day": expiry == session_date,
        "minutes_to_expiry": (expiry - session_date).days,
        "strike": position["strike"],
        "moneyness": "ATM",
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
        "target_r": target_r,
        "gross_pnl_inr": gross,
        "fees_inr": entry_fee + exit_fee,
        "net_pnl_inr": gross - entry_fee - exit_fee,
        "slippage_rate_per_side": slippage_rate,
        "premium_mfe_pct": mfe_pct,
        "premium_mae_pct": mae_pct,
        "time_to_mfe_minutes": (mfe_time - entry_time).total_seconds() / 60,
        "time_to_mae_minutes": (mae_time - entry_time).total_seconds() / 60,
    }


def _execute(
    store: newtrial.NewTrialStore,
    option_series_by_day: Mapping[
        tuple[str, date], Mapping[str, Sequence[Mapping[str, str]]]
    ],
    *,
    hold_minutes: int,
    target_r: float,
    stop_atr: float,
    slippage_rate: float,
    initial_capital: float,
    configuration: str,
) -> tuple[list[dict[str, object]], list[dict[str, object]], list[dict[str, object]]]:
    indices = ("NIFTY", "SENSEX")
    trades: list[dict[str, object]] = []
    rejects: list[dict[str, object]] = []
    marks: list[dict[str, object]] = []
    equity = initial_capital

    for session_date in sorted(store.sessions):
        day_features = {
            index: store.features[(index, session_date)]
            for index in indices
            if (index, session_date) in store.features
        }
        option_rows = {
            index: option_series_by_day.get((index, session_date), {})
            for index in day_features
        }
        feature_at_time = {
            index: {row["timestamp"]: row for row in features}
            for index, features in day_features.items()
        }
        index_open_by_time = {
            index: {
                row["timestamp"]: float(row["open"])
                for row in store.data.index_bars.get((index, session_date), [])
            }
            for index in day_features
        }
        by_time: dict[datetime, list[tuple[str, dict[str, object]]]] = defaultdict(list)
        for index, features in day_features.items():
            for feature in features:
                by_time[feature["timestamp"]].append((index, feature))

        position: dict[str, object] | None = None
        pending_exit: tuple[dict[str, str], str] | None = None
        skip_timestamp: datetime | None = None
        for stamp in sorted(by_time):
            if position is not None and pending_exit is not None:
                exit_row, reason = pending_exit
                if datetime.fromisoformat(exit_row["timestamp"]) <= stamp:
                    trade = _build_trade(
                        position,
                        exit_row,
                        reason,
                        option_rows[str(position["index"])].get(
                            str(position["selected"]["symbol"]), []
                        ),
                        configuration=configuration,
                        target_r=target_r,
                        slippage_rate=slippage_rate,
                    )
                    trade["setup"] = "newking"
                    trade["configuration"] = configuration
                    trade["equity_at_entry_inr"] = equity
                    equity += float(trade["net_pnl_inr"])
                    trade["equity_after_exit_inr"] = equity
                    trades.append(trade)
                    position = None
                    pending_exit = None
                    skip_timestamp = stamp

            if position is not None and pending_exit is None:
                index = str(position["index"])
                feature = feature_at_time[index].get(stamp)
                if feature is not None:
                    entry_time = datetime.fromisoformat(
                        str(position["entry_row"]["timestamp"])
                    )
                    if stamp > entry_time:
                        side = str(position["side"])
                        stop_hit = (
                            float(feature["low"]) <= float(position["stop"])
                            if side == "CE"
                            else float(feature["high"]) >= float(position["stop"])
                        )
                        risk = float(position["risk"])
                        target = float(position["entry_spot"]) + (
                            target_r * risk * (1 if side == "CE" else -1)
                        )
                        target_hit = (
                            float(feature["high"]) >= target
                            if side == "CE"
                            else float(feature["low"]) <= target
                        )
                        st_direction = feature.get(
                            "kingmaker_supertrend_direction"
                        )
                        st_flip = (
                            st_direction == (-1 if side == "CE" else 1)
                        )
                        elapsed = stamp + timedelta(minutes=1) - entry_time
                        reason = (
                            "STOP_LOSS" if stop_hit
                            else "TARGET" if target_hit
                            else "SUPERTREND_FLIP" if st_flip
                            else "TIME_EXIT" if elapsed >= timedelta(minutes=hold_minutes)
                            else None
                        )
                        if reason:
                            exit_time = stamp + timedelta(minutes=1)
                            series = option_rows[index].get(
                                str(position["selected"]["symbol"]), []
                            )
                            exit_row = newtrial._next_valid_option(
                                series, exit_time
                            )
                            if exit_row is None:
                                rejects.append({
                                    "setup": "newking",
                                    "configuration": configuration,
                                    "index": index,
                                    "session_date": session_date.isoformat(),
                                    "signal_timestamp": position["signal_timestamp"],
                                    "reject_reason": "missing_exit_option_price",
                                })
                                marks.append({
                                    "setup": "newking",
                                    "configuration": configuration,
                                    "index": index,
                                    "session_date": session_date.isoformat(),
                                    "signal_timestamp": position["signal_timestamp"],
                                    "mark_status": "missing_exit_price",
                                })
                                position = None
                            else:
                                pending_exit = (exit_row, reason)

            if position is not None or skip_timestamp == stamp:
                reason = (
                    "blocked_by_open_position"
                    if position is not None
                    else "blocked_on_exit_timestamp"
                )
                for index, feature in by_time[stamp]:
                    if feature["new_signal"]:
                        rejects.append({
                            "setup": "newking",
                            "configuration": configuration,
                            "index": index,
                            "session_date": session_date.isoformat(),
                            "signal_timestamp": stamp.isoformat(sep=" "),
                            "reject_reason": reason,
                        })
                continue
            candidates = [
                (index, feature)
                for index, feature in by_time[stamp]
                if feature["new_signal"]
                and ENTRY_START <= (stamp + timedelta(minutes=1)).time() <= ENTRY_END
            ]
            for candidate_index, (index, feature) in enumerate(candidates):
                side = str(feature["new_signal"])
                selected_result = newtrial._select_contract(
                    store, index, side, session_date, stamp,
                    float(feature["close"]),
                    newtrial.Config(config_id=configuration),
                )
                if selected_result is None:
                    rejects.append({
                        "setup": "newking",
                        "configuration": configuration,
                        "index": index,
                        "session_date": session_date.isoformat(),
                        "signal_timestamp": stamp.isoformat(sep=" "),
                        "reject_reason": "missing_contract_or_minimum_premium",
                    })
                    continue
                selected, strike = selected_result
                entry_time = stamp + timedelta(minutes=1)
                series = option_rows[index].get(str(selected["symbol"]), [])
                entry_row = newtrial._next_valid_option(series, entry_time)
                if entry_row is None:
                    rejects.append({
                        "setup": "newking",
                        "configuration": configuration,
                        "index": index,
                        "session_date": session_date.isoformat(),
                        "signal_timestamp": stamp.isoformat(sep=" "),
                        "reject_reason": "missing_entry_option_price",
                    })
                    continue
                entry_price = newtrial._execution_price(
                    float(entry_row["open"]), slippage_rate, True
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
                        "setup": "newking",
                        "configuration": configuration,
                        "index": index,
                        "session_date": session_date.isoformat(),
                        "signal_timestamp": stamp.isoformat(sep=" "),
                        "reject_reason": "lot_size_or_insufficient_available_equity",
                    })
                    continue
                entry_spot = index_open_by_time[index].get(
                    entry_row["timestamp"], float(feature["close"])
                )
                atr = feature["atr"]
                if atr is None or float(atr) <= 0:
                    rejects.append({
                        "setup": "newking",
                        "configuration": configuration,
                        "index": index,
                        "session_date": session_date.isoformat(),
                        "signal_timestamp": stamp.isoformat(sep=" "),
                        "reject_reason": "missing_atr",
                    })
                    continue
                risk = float(atr) * stop_atr
                position = {
                    "index": index,
                    "session_date": session_date,
                    "side": side,
                    "stop": entry_spot - risk if side == "CE" else entry_spot + risk,
                    "selected": selected,
                    "strike": strike,
                    "entry_row": entry_row,
                    "entry_spot": entry_spot,
                    "risk": risk,
                    "signal_timestamp": stamp.isoformat(sep=" "),
                    "missing_exit": False,
                }
                for skipped_index, _ in candidates[candidate_index + 1:]:
                    rejects.append({
                        "setup": "newking",
                        "configuration": configuration,
                        "index": skipped_index,
                        "session_date": session_date.isoformat(),
                        "signal_timestamp": stamp.isoformat(sep=" "),
                        "reject_reason": "blocked_by_same_time_entry",
                    })
                break

        if position is not None:
            series = option_rows[str(position["index"])].get(
                str(position["selected"]["symbol"]), []
            )
            exit_row = newtrial._next_valid_option(
                series, datetime.combine(session_date, SQUARE_OFF),
                max_delay_minutes=5,
            )
            if exit_row is None:
                rejects.append({
                    "setup": "newking",
                    "configuration": configuration,
                    "index": position["index"],
                    "session_date": session_date.isoformat(),
                    "signal_timestamp": position["signal_timestamp"],
                    "reject_reason": "missing_squareoff_option_price",
                })
            else:
                trade = _build_trade(
                    position,
                    exit_row,
                    "SQUARE_OFF",
                    option_rows[str(position["index"])].get(
                        str(position["selected"]["symbol"]), []
                    ),
                    configuration=configuration,
                    target_r=target_r,
                    slippage_rate=slippage_rate,
                )
                trade["setup"] = "newking"
                trade["configuration"] = configuration
                trade["equity_at_entry_inr"] = equity
                equity += float(trade["net_pnl_inr"])
                trade["equity_after_exit_inr"] = equity
                trades.append(trade)
    return trades, rejects, marks


def _summary_by(
    trades: Sequence[Mapping[str, object]],
    configuration: str,
) -> list[dict[str, object]]:
    dimensions = {
        "index": ("NIFTY", "SENSEX"),
        "side": ("CE", "PE"),
        "period": ("november_development", "december_comparative"),
        "expiry_type": ("expiry", "non_expiry"),
        "time_bucket": ("before_10", "after_10"),
    }
    rows = [{
        "configuration": configuration,
        "group_type": "overall",
        "group_value": "all",
        **newtrial._metric_rows(trades),
    }]
    for dimension, values in dimensions.items():
        for value in values:
            subset = [
                trade for trade in trades
                if (
                    trade["index"] == value if dimension == "index"
                    else trade["side"] == value if dimension == "side"
                    else trade["period"] == value if dimension == "period"
                    else ("expiry" if trade["expiry_day"] else "non_expiry") == value
                    if dimension == "expiry_type"
                    else (
                        "before_10"
                        if datetime.fromisoformat(str(trade["signal_timestamp"])).time() < time(10, 0)
                        else "after_10"
                    ) == value
                )
            ]
            rows.append({
                "configuration": configuration,
                "group_type": dimension,
                "group_value": value,
                **newtrial._metric_rows(subset),
            })
    return rows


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
    store, signals = _build_signals(data)
    option_series_by_day = _build_option_series(data)
    scenarios = (
        ("hold_5m", 5, 1.5, 1.0, 0.0025),
        ("hold_10m", 10, 1.5, 1.0, 0.0025),
        ("hold_15m", 15, 1.5, 1.0, 0.0025),
        ("hold_10m_slippage_0pct", 10, 1.5, 1.0, 0.0),
        ("hold_10m_slippage_0_10pct", 10, 1.5, 1.0, 0.001),
        ("hold_10m_slippage_0_50pct", 10, 1.5, 1.0, 0.005),
    )
    all_trades: list[dict[str, object]] = []
    all_rejects: list[dict[str, object]] = []
    all_marks: list[dict[str, object]] = []
    summaries: list[dict[str, object]] = []
    groups: list[dict[str, object]] = []
    for name, hold, target, stop, slippage in scenarios:
        trades, rejects, marks = _execute(
            store,
            option_series_by_day,
            hold_minutes=hold,
            target_r=target,
            stop_atr=stop,
            slippage_rate=slippage,
            initial_capital=capital_inr,
            configuration=name,
        )
        all_trades.extend(trades)
        all_rejects.extend(rejects)
        all_marks.extend(marks)
        metrics = newtrial._metric_rows(trades)
        summaries.append({
            "strategy": "newking",
            "configuration": name,
            "signals": len(signals),
            "rejected_entries_or_exits": len(rejects),
            "capital_inr": capital_inr,
            "lots": LOTS,
            "stop_atr": stop,
            "target_r": target,
            "maximum_hold_minutes": hold,
            "slippage_rate_per_side": slippage,
            "minimum_confluences": MINIMUM_CONFLUENCES,
            **metrics,
        })
        groups.extend(_summary_by(trades, name))

    coverage = [
        {
            "session_date": session_date.isoformat(),
            "source_file": source.name,
            "session_complete": complete,
        }
        for session_date, source, complete in sorted(data.sessions)
    ]
    assumptions = [
        {"assumption": "strategy", "value": "Separate AMIE + Kingmaker options-buying research replay; original strategy files/results are not modified."},
        {"assumption": "entry", "value": "Completed 1-minute EMA21/50 trend and completed Kingmaker 5-minute SuperTrend alignment, plus at least one acceleration trigger and four of thirteen AMIE/Kingmaker confluences."},
        {"assumption": "indicators", "value": "AMIE RSI/MACD/VWAP/EMA/ADX-DI/volume/structure/ATR/Bollinger and Kingmaker 5-minute SuperTrend/RSI/Bollinger/prior-session pivots are included as confluences."},
        {"assumption": "higher_timeframe", "value": "The AMIE 240-minute EMA50 gate is omitted because the archived sessions do not provide its required warm-up; it is not substituted with a different timeframe."},
        {"assumption": "execution", "value": "Nearest-expiry ATM option, minimum premium ₹20, two lots, actual archived option candles, next available option open, existing fee schedule, ₹40,000 initial capital, and adverse slippage per side."},
        {"assumption": "exits", "value": "Underlying-index stop 1 ATR, target 1.5R, Kingmaker 5-minute SuperTrend flip, or 5/10/15-minute maximum hold; stop assumed first if stop and target cross in one index candle."},
        {"assumption": "limitations", "value": "Archived candles lack quote-level bid/ask execution; option fills approximate executable prices using candle opens plus slippage. Results are research-only."},
        {"assumption": "validation", "value": "November and December are development/comparative periods only; no out-of-sample or profitability claim."},
    ]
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
    for path, rows in (
        (outputs["summary"], summaries),
        (outputs["trades"], all_trades),
        (outputs["rejections"], all_rejects),
        (outputs["open_marks"], all_marks),
        (outputs["groups"], groups),
        (outputs["signals"], signals),
        (outputs["coverage"], coverage),
        (outputs["assumptions"], assumptions),
    ):
        newtrial._write_csv(path, rows)
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the isolated AMIE + Kingmaker short-hold replay."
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
