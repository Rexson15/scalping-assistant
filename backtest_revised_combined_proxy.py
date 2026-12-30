import argparse
import csv
from collections import defaultdict
from datetime import date, datetime, time, timedelta
from pathlib import Path
from statistics import mean

from option_selection import is_within_spot_range
from signal_engine import analyze_frames


BASE_DIR = Path(__file__).resolve().parent
CANDLE_DIR = BASE_DIR / "data" / "candles"
ENTRY_START = time(9, 30)
ENTRY_END = time(14, 59)
VOLUME_THRESHOLD = 1.5
ADX_THRESHOLD = 20.0
MIN_DTE = 7
MAX_DTE = 30
TIME_STOP_MINUTES = 30
PREMIUM_STOP_FRACTION = 0.25


def _timestamp(row):
    return datetime.fromisoformat(row["timestamp"])


def _ema(values, period):
    result = [None] * len(values)
    if len(values) < period:
        return result

    current = mean(values[:period])
    result[period - 1] = current
    alpha = 2.0 / (period + 1)
    for index in range(period, len(values)):
        current = values[index] * alpha + current * (1 - alpha)
        result[index] = current
    return result


def _adx(bars, period=14):
    result = [None] * len(bars)
    if len(bars) <= period:
        return result

    true_ranges = [0.0] * len(bars)
    plus_dm = [0.0] * len(bars)
    minus_dm = [0.0] * len(bars)
    for index in range(1, len(bars)):
        high = float(bars[index]["high"])
        low = float(bars[index]["low"])
        previous_high = float(bars[index - 1]["high"])
        previous_low = float(bars[index - 1]["low"])
        previous_close = float(bars[index - 1]["close"])
        true_ranges[index] = max(
            high - low,
            abs(high - previous_close),
            abs(low - previous_close),
        )
        up_move = high - previous_high
        down_move = previous_low - low
        if up_move > down_move and up_move > 0:
            plus_dm[index] = up_move
        elif down_move > up_move and down_move > 0:
            minus_dm[index] = down_move

    smooth_tr = sum(true_ranges[1:period + 1])
    smooth_plus = sum(plus_dm[1:period + 1])
    smooth_minus = sum(minus_dm[1:period + 1])
    dx_values = {}
    for index in range(period, len(bars)):
        if index > period:
            smooth_tr += true_ranges[index] - smooth_tr / period
            smooth_plus += plus_dm[index] - smooth_plus / period
            smooth_minus += minus_dm[index] - smooth_minus / period
        if smooth_tr == 0:
            continue
        plus_di = 100 * smooth_plus / smooth_tr
        minus_di = 100 * smooth_minus / smooth_tr
        denominator = plus_di + minus_di
        dx_values[index] = (
            100 * abs(plus_di - minus_di) / denominator
            if denominator
            else 0.0
        )

    first_adx_index = period * 2 - 1
    initial_dx = [
        dx_values[index]
        for index in range(period, first_adx_index + 1)
        if index in dx_values
    ]
    if len(initial_dx) != period:
        return result
    current_adx = mean(initial_dx)
    result[first_adx_index] = current_adx
    for index in range(first_adx_index + 1, len(bars)):
        current_adx = (
            current_adx * (period - 1) + dx_values[index]
        ) / period
        result[index] = current_adx
    return result


def _squeeze_breakout(widths, index):
    if index < 21 or widths[index] is None or widths[index - 1] is None:
        return False
    previous_widths = widths[index - 20:index]
    if any(width is None for width in previous_widths):
        return False
    return (
        widths[index] > widths[index - 1]
        and widths[index - 1] <= min(previous_widths) * 1.05
    )


def _strike_choices(strikes, spot, option_type):
    atm = min(strikes, key=lambda strike: (abs(strike - spot), strike))
    if option_type == "CE":
        in_money = [strike for strike in strikes if strike < spot]
        itm = max(in_money) if in_money else None
        if itm == atm:
            lower = [strike for strike in strikes if strike < atm]
            itm = max(lower) if lower else None
        out_money = [strike for strike in strikes if strike > spot]
        otm = min(out_money) if out_money else None
        if otm == atm:
            higher = [strike for strike in strikes if strike > atm]
            otm = min(higher) if higher else None
    else:
        in_money = [strike for strike in strikes if strike > spot]
        itm = min(in_money) if in_money else None
        if itm == atm:
            higher = [strike for strike in strikes if strike > atm]
            itm = min(higher) if higher else None
        out_money = [strike for strike in strikes if strike < spot]
        otm = max(out_money) if out_money else None
        if otm == atm:
            lower = [strike for strike in strikes if strike < atm]
            otm = max(lower) if lower else None
    return atm, itm, otm


def _load_session(path):
    with path.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    index_bars = defaultdict(list)
    option_bars = defaultdict(list)
    metadata = {}
    strikes_by_expiry = defaultdict(set)
    for row in rows:
        if row["option_type"] == "INDEX":
            index_bars[row["index"]].append(row)
            continue
        key = (row["index"], row["instrument_token"])
        option_bars[key].append(row)
        metadata[key] = row
        strikes_by_expiry[(row["index"], row["expiry"])].add(
            float(row["strike"])
        )

    for bars in index_bars.values():
        bars.sort(key=_timestamp)
    for bars in option_bars.values():
        bars.sort(key=_timestamp)
    return index_bars, option_bars, metadata, strikes_by_expiry


def _index_features(index_bars):
    features = {}
    for name, bars in index_bars.items():
        analyses = analyze_frames(bars, "1m")
        closes = [float(row["close"]) for row in bars]
        ema20 = _ema(closes, 20)
        adx_values = _adx(bars)
        widths = [
            (
                frame.bollinger_upper - frame.bollinger_lower
                if frame.bollinger_upper is not None
                and frame.bollinger_lower is not None
                else None
            )
            for frame in analyses
        ]
        features[name] = {}
        for index, (bar, frame) in enumerate(zip(bars, analyses)):
            features[name][_timestamp(bar)] = {
                "close": closes[index],
                "ema20": ema20[index],
                "adx": adx_values[index],
                "frame": frame,
                "squeeze_breakout": _squeeze_breakout(widths, index),
            }
    return features


def _option_features(option_bars):
    features = {}
    histories = {}
    for key, bars in option_bars.items():
        analyses = analyze_frames(bars, "1m")
        closes = [float(row["close"]) for row in bars]
        ema9 = _ema(closes, 9)
        cumulative_notional = 0.0
        cumulative_volume = 0.0
        by_time = {}
        for index, (bar, frame) in enumerate(zip(bars, analyses)):
            volume = float(bar["volume"])
            typical = (
                float(bar["high"])
                + float(bar["low"])
                + float(bar["close"])
            ) / 3
            cumulative_notional += typical * volume
            cumulative_volume += volume
            by_time[_timestamp(bar)] = {
                "frame": frame,
                "vwap": (
                    cumulative_notional / cumulative_volume
                    if cumulative_volume > 0
                    else None
                ),
                "ema9": ema9[index],
            }
        features[key] = by_time
        histories[key] = {
            _timestamp(bar): (bar, ema9[index])
            for index, bar in enumerate(bars)
        }
    return features, histories


def _entry_candidates(path):
    index_bars, option_bars, metadata, strikes_by_expiry = _load_session(path)
    index_features = _index_features(index_bars)
    option_features, histories = _option_features(option_bars)
    candidates = []
    trade_date = date.fromisoformat(path.stem.rsplit("_", 1)[-1])
    strike_cache = {}
    previous_by_variant = {}
    variant_names = (
        "base",
        "base_plus_macd",
        "base_plus_rsi",
        "base_plus_squeeze",
        "full_stack",
    )

    for key, bars in option_bars.items():
        index_name, _ = key
        contract = metadata[key]
        option_type = contract["option_type"]
        desired = "bullish" if option_type == "CE" else "bearish"
        expiry_text = contract["expiry"]
        if not expiry_text:
            continue
        expiry = date.fromisoformat(expiry_text)
        dte = (expiry - trade_date).days
        if not MIN_DTE <= dte <= MAX_DTE:
            continue
        strikes = sorted(strikes_by_expiry[(index_name, expiry_text)])
        for index, bar in enumerate(bars):
            timestamp = _timestamp(bar)
            if timestamp.time() < ENTRY_START or timestamp.time() > ENTRY_END:
                for variant in variant_names:
                    previous_by_variant[(key, variant)] = False
                continue
            index_state = index_features.get(index_name, {}).get(timestamp)
            option_state = option_features[key].get(timestamp)
            if index_state is None or option_state is None:
                for variant in variant_names:
                    previous_by_variant[(key, variant)] = False
                continue

            strike = float(contract["strike"])
            if not is_within_spot_range(strike, index_state["close"]):
                for variant in variant_names:
                    previous_by_variant[(key, variant)] = False
                continue

            cache_key = (
                index_name,
                expiry_text,
                timestamp,
                option_type,
            )
            if cache_key not in strike_cache:
                strike_cache[cache_key] = _strike_choices(
                    strikes,
                    index_state["close"],
                    option_type,
                )
            atm_strike, itm_strike, otm_strike = strike_cache[cache_key]
            if strike == atm_strike:
                moneyness = "ATM"
            elif itm_strike is not None and strike == itm_strike:
                moneyness = "ITM"
            elif otm_strike is not None and strike == otm_strike:
                moneyness = "OTM"
            else:
                for variant in variant_names:
                    previous_by_variant[(key, variant)] = False
                continue

            index_frame = index_state["frame"]
            option_frame = option_state["frame"]
            ema_aligned = (
                index_state["ema20"] is not None
                and (
                    index_state["close"] > index_state["ema20"]
                    if desired == "bullish"
                    else index_state["close"] < index_state["ema20"]
                )
            )
            trend_confirmed = (
                index_state["adx"] is not None
                and index_state["adx"] > ADX_THRESHOLD
                and index_frame.market_state == "trend"
                and index_frame.always_in_direction == desired
                and index_frame.setup_grade >= 4
            )
            setup_name = (
                "Bullish breakout"
                if desired == "bullish"
                else "Bearish breakout"
            )
            price_action_confirmed = (
                index_frame.setup == setup_name
                and index_frame.setup_direction == desired
                and index_frame.setup_triggered
            )
            rsi_ok = (
                option_frame.rsi is not None
                and (
                    50 <= option_frame.rsi <= 65
                    if option_type == "CE"
                    else 35 <= option_frame.rsi <= 50
                )
            )
            previous_histogram = (
                option_features[key][
                    _timestamp(bars[index - 1])
                ]["frame"].macd_histogram
                if index > 0
                else None
            )
            macd_rising = (
                option_frame.macd_histogram is not None
                and previous_histogram is not None
                and option_frame.macd_histogram > previous_histogram
            )
            volume_ok = (
                option_frame.volume_ratio is not None
                and option_frame.volume_ratio >= VOLUME_THRESHOLD
            )
            option_vwap = option_state["vwap"]
            vwap_ok = (
                option_vwap is not None
                and float(bar["close"]) > option_vwap
            )
            base_qualified = all((
                ema_aligned,
                trend_confirmed,
                price_action_confirmed,
                volume_ok,
                vwap_ok,
            ))
            variants = {
                "base": base_qualified,
                "base_plus_macd": base_qualified and macd_rising,
                "base_plus_rsi": base_qualified and rsi_ok,
                "base_plus_squeeze": (
                    base_qualified and index_state["squeeze_breakout"]
                ),
                "full_stack": all((
                    base_qualified,
                    macd_rising,
                    rsi_ok,
                    index_state["squeeze_breakout"],
                )),
            }
            for variant, qualified in variants.items():
                previous = previous_by_variant.get((key, variant), False)
                if qualified and not previous:
                    candidates.append({
                        "variant": variant,
                        "trigger_timestamp": timestamp,
                        "trade_date": trade_date,
                        "index": index_name,
                        "symbol": contract["symbol"],
                        "expiry": expiry_text,
                        "dte": dte,
                        "option_type": option_type,
                        "moneyness": moneyness,
                        "strike": strike,
                        "spot": index_state["close"],
                        "option_entry": float(bar["close"]),
                        "option_vwap": option_vwap,
                        "relative_volume": option_frame.volume_ratio,
                        "rsi": option_frame.rsi,
                        "macd_histogram": option_frame.macd_histogram,
                        "adx": index_state["adx"],
                        "setup_grade": index_frame.setup_grade,
                        "setup": index_frame.setup,
                        "_key": key,
                    })
                previous_by_variant[(key, variant)] = qualified

    by_bucket = {}
    for candidate in candidates:
        bucket_key = (
            candidate["variant"],
            candidate["trigger_timestamp"],
            candidate["index"],
            candidate["option_type"],
            candidate["moneyness"],
        )
        previous = by_bucket.get(bucket_key)
        rank = (
            candidate["relative_volume"],
            candidate["dte"],
            candidate["symbol"],
        )
        if previous is None or rank[:2] > (
            previous["relative_volume"],
            previous["dte"],
        ) or (
            rank[:2] == (
                previous["relative_volume"],
                previous["dte"],
            )
            and rank[2] < previous["symbol"]
        ):
            by_bucket[bucket_key] = candidate
    return list(by_bucket.values()), histories


def _simulate(candidate, history):
    entry_time = candidate["trigger_timestamp"]
    entry = candidate["option_entry"]
    if entry <= 0:
        return {"complete": False, "reason": "invalid_entry"}
    risk = entry * PREMIUM_STOP_FRACTION
    initial_stop = entry - risk
    target_1 = entry + risk
    target_2 = entry + 2 * risk
    realized_r = 0.0
    partial_taken = False
    trailing_stop = initial_stop
    max_favorable = 0.0
    max_adverse = 0.0

    for minute in range(1, TIME_STOP_MINUTES + 1):
        timestamp = entry_time + timedelta(minutes=minute)
        item = history.get(timestamp)
        if item is None:
            return {"complete": False, "reason": "missing_minute"}
        bar, previous_ema = item
        open_price = float(bar["open"])
        high = float(bar["high"])
        low = float(bar["low"])
        close = float(bar["close"])
        max_favorable = max(max_favorable, high - entry)
        max_adverse = max(max_adverse, entry - low)

        stop_level = initial_stop
        if partial_taken:
            if previous_ema is not None:
                trailing_stop = max(trailing_stop, previous_ema)
            stop_level = max(initial_stop, trailing_stop)
        if open_price <= stop_level or low <= stop_level:
            exit_price = open_price if open_price <= stop_level else stop_level
            net_r = realized_r
            if partial_taken:
                net_r += 0.5 * (exit_price - entry) / risk
            else:
                net_r = (exit_price - entry) / risk
            return {
                "complete": True,
                "exit_timestamp": timestamp,
                "exit_price": exit_price,
                "exit_reason": "trailing_stop" if partial_taken else "premium_stop",
                "partial_taken": partial_taken,
                "net_points": (exit_price - entry) if not partial_taken else (
                    0.5 * risk + 0.5 * (exit_price - entry)
                ),
                "net_r": net_r,
                "mfe_r": max_favorable / risk,
                "mae_r": max_adverse / risk,
            }

        if partial_taken:
            if high >= target_2:
                return {
                    "complete": True,
                    "exit_timestamp": timestamp,
                    "exit_price": target_2,
                    "exit_reason": "2r_target",
                    "partial_taken": True,
                    "net_points": 1.5 * risk,
                    "net_r": 1.5,
                    "mfe_r": max_favorable / risk,
                    "mae_r": max_adverse / risk,
                }
        elif high >= target_1:
            realized_r = 0.5
            partial_taken = True

        if minute == TIME_STOP_MINUTES:
            net_r = (
                realized_r + 0.5 * (close - entry) / risk
                if partial_taken
                else (close - entry) / risk
            )
            return {
                "complete": True,
                "exit_timestamp": timestamp,
                "exit_price": close,
                "exit_reason": "time_stop",
                "partial_taken": partial_taken,
                "net_points": net_r * risk,
                "net_r": net_r,
                "mfe_r": max_favorable / risk,
                "mae_r": max_adverse / risk,
            }
    raise RuntimeError("Trade simulation exceeded its time stop")


def _format_candidate(candidate, outcome, status):
    row = {
        "variant": candidate["variant"],
        "trade_date": candidate["trade_date"].isoformat(),
        "trigger_timestamp": candidate["trigger_timestamp"].strftime(
            "%Y-%m-%d %H:%M:%S"
        ),
        "index": candidate["index"],
        "symbol": candidate["symbol"],
        "expiry": candidate["expiry"],
        "dte": candidate["dte"],
        "option_type": candidate["option_type"],
        "moneyness": candidate["moneyness"],
        "strike": f"{candidate['strike']:.2f}",
        "spot": f"{candidate['spot']:.2f}",
        "entry_premium": f"{candidate['option_entry']:.2f}",
        "option_vwap": f"{candidate['option_vwap']:.2f}",
        "relative_volume": f"{candidate['relative_volume']:.4f}",
        "option_rsi": f"{candidate['rsi']:.2f}",
        "option_macd_histogram": f"{candidate['macd_histogram']:.6f}",
        "index_adx14": f"{candidate['adx']:.2f}",
        "albrooks_setup": candidate["setup"],
        "albrooks_grade": candidate["setup_grade"],
        "status": status,
        "exit_timestamp": "",
        "exit_reason": outcome.get("reason", ""),
        "exit_premium": "",
        "partial_at_1r": "",
        "net_points": "",
        "net_r": "",
        "mfe_r": "",
        "mae_r": "",
    }
    if outcome.get("complete"):
        row.update({
            "exit_timestamp": outcome["exit_timestamp"].strftime(
                "%Y-%m-%d %H:%M:%S"
            ),
            "exit_reason": outcome["exit_reason"],
            "exit_premium": f"{outcome['exit_price']:.2f}",
            "partial_at_1r": outcome["partial_taken"],
            "net_points": f"{outcome['net_points']:.2f}",
            "net_r": f"{outcome['net_r']:.4f}",
            "mfe_r": f"{outcome['mfe_r']:.4f}",
            "mae_r": f"{outcome['mae_r']:.4f}",
        })
    return row


def _max_drawdown(trades):
    equity = 0.0
    peak = 0.0
    max_drawdown = 0.0
    for trade in sorted(
        trades,
        key=lambda item: (
            item["exit_timestamp"],
            item["trigger_timestamp"],
        ),
    ):
        equity += trade["net_r"]
        peak = max(peak, equity)
        max_drawdown = max(max_drawdown, peak - equity)
    return max_drawdown


def _summary_row(label, category, candidates, executed, incomplete, overlap):
    values = [row["net_r"] for row in executed]
    wins = [value for value in values if value > 0]
    losses = [value for value in values if value < 0]
    return {
        "window": label,
        "moneyness": category,
        "selected_signals": candidates,
        "completed_trades": len(values),
        "incomplete_outcomes": incomplete,
        "skipped_overlaps": overlap,
        "win_rate_pct": (
            round(100 * len(wins) / len(values), 2) if values else 0.0
        ),
        "avg_win_r": round(mean(wins), 4) if wins else 0.0,
        "avg_loss_r": round(mean(losses), 4) if losses else 0.0,
        "expectancy_r": round(mean(values), 4) if values else 0.0,
        "max_drawdown_r": round(_max_drawdown(executed), 4),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start-date", type=date.fromisoformat)
    parser.add_argument("--end-date", type=date.fromisoformat)
    args = parser.parse_args()
    if args.start_date and args.end_date and args.start_date > args.end_date:
        raise ValueError("start-date must not be after end-date")
    report_tag = (
        f"{args.start_date:%Y%m%d}_{args.end_date:%Y%m%d}"
        if args.start_date and args.end_date
        else f"from_{args.start_date:%Y%m%d}"
        if args.start_date
        else f"through_{args.end_date:%Y%m%d}"
        if args.end_date
        else "all_sessions"
    )
    trade_output = CANDLE_DIR / (
        f"revised_combined_proxy_trades_{report_tag}.csv"
    )
    summary_output = CANDLE_DIR / (
        f"revised_combined_proxy_summary_{report_tag}.csv"
    )
    if trade_output.exists() or summary_output.exists():
        raise FileExistsError("Refusing to overwrite an existing report")

    session_files = sorted(
        list(CANDLE_DIR.glob("option_proxy_1minute_202610*.csv"))
        + list(CANDLE_DIR.glob("market_day_1minute_2026*.csv")),
        key=lambda path: path.stem.rsplit("_", 1)[-1],
    )
    if args.start_date:
        session_files = [
            path for path in session_files
            if date.fromisoformat(path.stem.rsplit("_", 1)[-1]) >= args.start_date
        ]
    if args.end_date:
        session_files = [
            path for path in session_files
            if date.fromisoformat(path.stem.rsplit("_", 1)[-1]) <= args.end_date
        ]
    all_rows = []
    selected_by_date = defaultdict(
        lambda: defaultdict(lambda: defaultdict(int))
    )
    completed_by_date = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list))
    )
    incomplete_by_date = defaultdict(
        lambda: defaultdict(lambda: defaultdict(int))
    )
    overlap_by_date = defaultdict(
        lambda: defaultdict(lambda: defaultdict(int))
    )
    unavailable_dte_dates = []
    busy_until = {}

    for path in session_files:
        candidates, histories = _entry_candidates(path)
        for candidate in candidates:
            selected_by_date[candidate["trade_date"]][
                candidate["variant"]
            ][candidate["moneyness"]] += 1
        if not candidates:
            unavailable_dte_dates.append(path.stem.rsplit("_", 1)[-1])
            continue

        candidates.sort(
            key=lambda row: (
                row["trigger_timestamp"],
                row["variant"],
                row["index"],
                row["option_type"],
                row["moneyness"],
            )
        )
        for candidate in candidates:
            variant = candidate["variant"]
            category = candidate["moneyness"]
            busy_key = (variant, category)
            if (
                busy_until.get(busy_key) is not None
                and candidate["trigger_timestamp"] <= busy_until[busy_key]
            ):
                overlap_by_date[candidate["trade_date"]][
                    variant
                ][category] += 1
                all_rows.append(_format_candidate(
                    candidate,
                    {"reason": "overlapping_position"},
                    "SKIPPED_OVERLAP",
                ))
                continue
            outcome = _simulate(candidate, histories[candidate["_key"]])
            if not outcome["complete"]:
                incomplete_by_date[candidate["trade_date"]][
                    variant
                ][category] += 1
                busy_until[busy_key] = (
                    candidate["trigger_timestamp"]
                    + timedelta(minutes=TIME_STOP_MINUTES)
                )
                all_rows.append(_format_candidate(
                    candidate,
                    outcome,
                    "INCOMPLETE",
                ))
                continue
            candidate.update(outcome)
            busy_until[busy_key] = outcome["exit_timestamp"]
            completed_by_date[candidate["trade_date"]][
                variant
            ][category].append(candidate)
            all_rows.append(_format_candidate(candidate, outcome, "TRADED"))

    trade_fields = list(all_rows[0]) if all_rows else [
        "variant", "trade_date", "trigger_timestamp", "index", "symbol", "expiry",
        "dte", "option_type", "moneyness", "strike", "spot",
        "entry_premium", "option_vwap", "relative_volume", "option_rsi",
        "option_macd_histogram", "index_adx14", "albrooks_setup",
        "albrooks_grade", "status", "exit_timestamp", "exit_reason",
        "exit_premium", "partial_at_1r", "net_points", "net_r", "mfe_r",
        "mae_r",
    ]
    with trade_output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=trade_fields)
        writer.writeheader()
        writer.writerows(all_rows)

    summary_rows = []
    variants = (
        "base",
        "base_plus_macd",
        "base_plus_rsi",
        "base_plus_squeeze",
        "full_stack",
    )
    for variant in variants:
        for category in ("ATM", "ITM", "OTM"):
            total_selected = sum(
                selected_by_date[trade_date][variant][category]
                for trade_date in selected_by_date
            )
            total_completed = [
                trade
                for rows in completed_by_date.values()
                for trade in rows[variant][category]
            ]
            total_incomplete = sum(
                values[variant][category]
                for values in incomplete_by_date.values()
            )
            total_overlap = sum(
                values[variant][category]
                for values in overlap_by_date.values()
            )
            summary_rows.append(_summary_row(
                f"all_available_sessions:{variant}",
                category,
                total_selected,
                total_completed,
                total_incomplete,
                total_overlap,
            ))
            for trade_date in sorted(selected_by_date):
                summary_rows.append(_summary_row(
                    f"{trade_date.isoformat()}:{variant}",
                    category,
                    selected_by_date[trade_date][variant][category],
                    completed_by_date[trade_date][variant][category],
                    incomplete_by_date[trade_date][variant][category],
                    overlap_by_date[trade_date][variant][category],
                ))

    with summary_output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(summary_rows[0]))
        writer.writeheader()
        writer.writerows(summary_rows)

    print("Sessions:", len(session_files))
    print("Signals selected:", sum(
        count
        for variants_by_date in selected_by_date.values()
        for categories in variants_by_date.values()
        for count in categories.values()
    ))
    print("Trades completed:", sum(
        len(rows[variant][category])
        for rows in completed_by_date.values()
        for variant in variants
        for category in ("ATM", "ITM", "OTM")
    ))
    print("No selected signals on dates:", ", ".join(unavailable_dte_dates) or "none")
    print("Trade report:", trade_output)
    print("Summary report:", summary_output)
    for row in summary_rows:
        if row["window"].startswith("all_available_sessions:"):
            print(
                row["window"].split(":", 1)[1],
                row["moneyness"],
                "signals", row["selected_signals"],
                "trades", row["completed_trades"],
                "win rate", f"{row['win_rate_pct']:.2f}%",
                "avg win R", row["avg_win_r"],
                "avg loss R", row["avg_loss_r"],
                "expectancy R", row["expectancy_r"],
                "max DD R", row["max_drawdown_r"],
            )


if __name__ == "__main__":
    main()
