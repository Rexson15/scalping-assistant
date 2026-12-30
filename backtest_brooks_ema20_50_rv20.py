"""Replay Brooks 5m EMA20/50 + option RV20 1.5x (1m/T1), offline only."""

import csv
from collections import defaultdict
from dataclasses import replace
from datetime import date, datetime, timedelta
from pathlib import Path

from albrooks_strategy import is_albrooks_setup_qualified
from adaptive_paper import LOT_SIZES, _completed_five_minute_bars
from backtest_albrooks_session import resolve_outcome_t1_protect
from option_selection import is_within_spot_range
from signal_engine import Opportunity, analyze_frames


BASE_DIR = Path(__file__).resolve().parent
CANDLE_DIR = BASE_DIR / "data" / "candles"
REPORT_DIR = BASE_DIR / "data" / "reports"
RV20_THRESHOLD = 1.5
LOTS = 2
STRATEGY_NAME = "Brooks 5m EMA20/50 + Option RV20 1.5x (1m/T1)"
SLIPPAGE_POINTS_PER_FILL = 0.05
BROKERAGE_PER_ORDER_INR = 20.0
STT_SELL_RATE = 0.0015
EXCHANGE_RATE = {"NIFTY": 0.0003553, "SENSEX": 0.000325}
SEBI_RATE = 0.000001
STAMP_DUTY_BUY_RATE = 0.00003
GST_RATE = 0.18

TRADE_OUTPUT = REPORT_DIR / (
    "brooks_ema20_50_5m_option_rv20_1_5_1m_t1_2lot_trades.csv"
)
SUMMARY_OUTPUT = REPORT_DIR / (
    "brooks_ema20_50_5m_option_rv20_1_5_1m_t1_2lot_summary.csv"
)


def _five_minute_option_relative_volume_by_timestamp(
    bars: list[dict[str, str]],
) -> dict[datetime, float]:
    if not bars:
        return {}

    last_timestamp = datetime.fromisoformat(bars[-1]["timestamp"])
    completed = _completed_five_minute_bars(
        bars,
        last_timestamp + timedelta(minutes=1),
    )
    volumes = [float(bar["volume"]) for bar in completed]
    relative_volume_at = {}
    for current_index in range(20, len(completed)):
        baseline = sum(volumes[current_index - 20:current_index]) / 20
        if baseline <= 0:
            continue
        available_at = datetime.fromisoformat(
            str(completed[current_index]["timestamp"])
        )
        relative_volume_at[available_at] = (
            volumes[current_index] / baseline
        )

    relative_volumes = {}
    available_times = sorted(relative_volume_at)
    available_index = 0
    latest_relative_volume = None
    for bar in bars:
        timestamp = datetime.fromisoformat(bar["timestamp"])
        while (
            available_index < len(available_times)
            and available_times[available_index] <= timestamp
        ):
            latest_relative_volume = relative_volume_at[
                available_times[available_index]
            ]
            available_index += 1
        if latest_relative_volume is not None:
            relative_volumes[timestamp] = latest_relative_volume
    return relative_volumes


def _read_market_data(
    data_file: Path,
) -> tuple[
    dict[str, list[dict[str, str]]],
    dict[tuple[str, str], list[dict[str, str]]],
    dict[tuple[str, str], dict[str, str]],
]:
    with data_file.open("r", newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    index_bars: dict[str, list[dict[str, str]]] = defaultdict(list)
    option_bars: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    metadata = {}
    for row in rows:
        if row.get("option_type") == "INDEX":
            index_bars[row["index"]].append(row)
        else:
            key = (row["index"], row["instrument_token"])
            option_bars[key].append(row)
            metadata[key] = row
    for bars in index_bars.values():
        bars.sort(key=lambda bar: bar["timestamp"])
    for bars in option_bars.values():
        bars.sort(key=lambda bar: bar["timestamp"])
    return index_bars, option_bars, metadata


def _available_november_sessions() -> dict[date, Path]:
    sources: dict[date, Path] = {}
    for pattern in (
        "historical_1minute_202611*.csv",
        "market_day_1minute_202611*.csv",
    ):
        for path in CANDLE_DIR.glob(pattern):
            session_date = datetime.strptime(path.stem[-8:], "%Y%m%d").date()
            if pattern.startswith("market_day") or session_date not in sources:
                sources[session_date] = path
    return dict(sorted(sources.items()))


def _read_index_history(
    files: list[Path],
) -> dict[str, list[dict[str, str]]]:
    index_bars: dict[str, list[dict[str, str]]] = defaultdict(list)
    for path in files:
        with path.open("r", newline="", encoding="utf-8") as file:
            for row in csv.DictReader(file):
                if row.get("option_type") == "INDEX":
                    index_bars[row["index"]].append(row)
    for bars in index_bars.values():
        bars.sort(key=lambda bar: bar["timestamp"])
    return index_bars


def _five_minute_index_frames(
    session_index_bars: dict[str, list[dict[str, str]]],
    index_history: dict[str, list[dict[str, str]]],
    session_date: date,
) -> dict[str, dict[datetime, object]]:
    frames_by_index = {}
    for index_name, current_bars in session_index_bars.items():
        history = [
            bar
            for bar in index_history.get(index_name, [])
            if datetime.fromisoformat(bar["timestamp"]).date() < session_date
        ]
        by_date: dict[date, list[dict[str, str]]] = defaultdict(list)
        for bar in history + current_bars:
            by_date[datetime.fromisoformat(bar["timestamp"]).date()].append(bar)

        completed_bars = []
        for daily_bars in by_date.values():
            daily_bars.sort(key=lambda bar: bar["timestamp"])
            last_timestamp = datetime.fromisoformat(
                daily_bars[-1]["timestamp"]
            )
            completed_bars.extend(_completed_five_minute_bars(
                daily_bars,
                last_timestamp + timedelta(minutes=1),
            ))
        completed_bars.sort(key=lambda bar: str(bar["timestamp"]))
        frames = analyze_frames(completed_bars, "5m")
        frame_times = [
            datetime.fromisoformat(str(bar["timestamp"]))
            for bar in completed_bars
        ]

        frame_map = {}
        frame_index = 0
        latest_frame = None
        for bar in current_bars:
            timestamp = datetime.fromisoformat(bar["timestamp"])
            while (
                frame_index < len(frames)
                and frame_times[frame_index] <= timestamp
            ):
                latest_frame = frames[frame_index]
                frame_index += 1
            if latest_frame is not None:
                frame_map[timestamp] = replace(
                    latest_frame,
                    close=float(bar["close"]),
                )
        frames_by_index[index_name] = frame_map
    return frames_by_index


def _estimate_trade_costs(
    index_name: str,
    entry_premium: float,
    exit_premium: float,
    quantity: int,
) -> tuple[float, float]:
    entry_fill = entry_premium + SLIPPAGE_POINTS_PER_FILL
    exit_fill = max(0.0, exit_premium - SLIPPAGE_POINTS_PER_FILL)
    slippage = 2 * SLIPPAGE_POINTS_PER_FILL * quantity
    turnover = (entry_fill + exit_fill) * quantity
    brokerage = 2 * BROKERAGE_PER_ORDER_INR
    stt = exit_fill * quantity * STT_SELL_RATE
    exchange = turnover * EXCHANGE_RATE[index_name]
    sebi = turnover * SEBI_RATE
    stamp_duty = entry_fill * quantity * STAMP_DUTY_BUY_RATE
    gst = GST_RATE * (brokerage + exchange + sebi)
    return round(slippage + brokerage + stt + exchange + sebi + stamp_duty + gst, 2), round(
        entry_fill, 2
    )


def _trade_record(
    row: dict[str, object],
    session_date: date,
    running_net: float,
) -> tuple[dict[str, object], float]:
    index_name = str(row["index"])
    lot_size = LOT_SIZES[index_name]
    quantity = LOTS * lot_size
    entry = float(row["entry"])
    points = float(row["points_captured"])
    exit_price = entry + points
    gross = points * quantity
    costs, entry_fill = _estimate_trade_costs(
        index_name,
        entry,
        exit_price,
        quantity,
    )
    estimated_net = round(gross - costs, 2)
    running_net = round(running_net + estimated_net, 2)
    return {
        "Strategy": STRATEGY_NAME,
        "Date": session_date.isoformat(),
        "Index": index_name,
        "Contract": row["symbol"],
        "OptionType": row["option_type"],
        "EntryTime": row["trigger_timestamp"],
        "ExitTime": row["exit_timestamp"],
        "Lots": LOTS,
        "LotSize": lot_size,
        "Quantity": quantity,
        "ContextTimeframe": "5m completed",
        "OptionVolumeRV20": row["relative_volume"],
        "Setup": row["index_setup"],
        "Regime": row["market_regime"],
        "EntryPremium": f"{entry:.2f}",
        "EstimatedEntryFill": f"{entry_fill:.2f}",
        "StopPremium": row["stop"],
        "Target1Premium": row["target_1"],
        "Target2Premium": row["target_2"],
        "ExitReason": row["exit_reason"],
        "ExitPremium": f"{exit_price:.2f}",
        "PointsCaptured": f"{points:.2f}",
        "Target1Hit": row["target_1_hit"],
        "Target2Hit": row["target_2_hit"],
        "GrossINR": f"{gross:.2f}",
        "EstimatedCostsINR": f"{costs:.2f}",
        "EstimatedNetINR": f"{estimated_net:.2f}",
        "RunningNetINR": f"{running_net:.2f}",
    }, running_net


def _summary_row(
    session_label: str,
    rows: list[dict[str, object]],
    candidate_signals: int | str,
    skipped: int | str,
) -> dict[str, object]:
    pnl = [float(row["EstimatedNetINR"]) for row in rows]
    gross = sum(float(row["GrossINR"]) for row in rows)
    costs = sum(float(row["EstimatedCostsINR"]) for row in rows)
    wins = [value for value in pnl if value > 0]
    losses = [value for value in pnl if value < 0]
    gross_profit = sum(wins)
    gross_loss = abs(sum(losses))
    equity = peak = max_drawdown = 0.0
    for value in pnl:
        equity += value
        peak = max(peak, equity)
        max_drawdown = max(max_drawdown, peak - equity)
    return {
        "Strategy": STRATEGY_NAME,
        "Date": session_label,
        "CandidateSignals": candidate_signals,
        "Trades": len(rows),
        "Winners": len(wins),
        "Losers": len(losses),
        "WinRatePct": (
            f"{100 * len(wins) / len(rows):.2f}" if rows else "0.00"
        ),
        "SkippedWhileOpen": skipped,
        "GrossINR": f"{gross:.2f}",
        "EstimatedCostsINR": f"{costs:.2f}",
        "EstimatedNetINR": f"{gross - costs:.2f}",
        "ProfitFactorNet": (
            f"{gross_profit / gross_loss:.3f}" if gross_loss else ""
        ),
        "MaxDrawdownNetINR": f"{max_drawdown:.2f}",
    }


def _build_option_entry(
    index_frame,
    option_frame,
    option_type: str,
) -> dict[str, object] | None:
    desired_direction = {"CE": "bullish", "PE": "bearish"}[option_type]
    if (
        not index_frame.setup_triggered
        or index_frame.setup_direction != desired_direction
        or not option_frame.setup_triggered
        or option_frame.setup_direction != "bullish"
        or option_frame.close is None
        or option_frame.entry_trigger is None
        or option_frame.stop_loss is None
        or option_frame.close < option_frame.entry_trigger
        or option_frame.entry_trigger <= option_frame.stop_loss
    ):
        return None

    entry = option_frame.entry_trigger
    stop = option_frame.stop_loss
    risk = entry - stop
    opportunity = Opportunity(
        option_type=option_type,
        score=0,
        maximum_score=0,
        qualifies=False,
        status=None,
        setup=index_frame.setup,
        entry_trigger=entry,
        stop_loss=stop,
        target_1=entry + risk,
        target_2=entry + 2 * risk,
        confirmations=(),
        missing_confirmations=(),
    )
    if not is_albrooks_setup_qualified(
        opportunity,
        index_frame,
        option_type,
    ):
        return None
    return {
        "entry": entry,
        "stop": stop,
        "target_1": entry + risk,
        "target_2": entry + 2 * risk,
        "setup": index_frame.setup or "unknown",
        "regime": index_frame.market_state,
    }


def run_november_replay() -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    sessions = _available_november_sessions()
    if not sessions:
        raise FileNotFoundError("No November 2026 candle sessions were found")

    history_files = (
        list(CANDLE_DIR.glob("index_only_1minute_*.csv"))
        + list(sessions.values())
    )
    index_history = _read_index_history(history_files)
    trade_rows: list[dict[str, object]] = []
    summary_rows: list[dict[str, object]] = []
    running_net = 0.0
    for session_date, data_file in sessions.items():
        index_bars, option_bars, metadata = _read_market_data(data_file)
        index_frames = _five_minute_index_frames(
            index_bars,
            index_history,
            session_date,
        )
        selected_signals = {}
        for key, bars in option_bars.items():
            row_metadata = metadata[key]
            index_name = row_metadata["index"]
            strike = float(row_metadata.get("strike") or 0)
            option_type = row_metadata["option_type"]
            option_frames = {
                datetime.fromisoformat(bar["timestamp"]): frame
                for frame, bar in zip(analyze_frames(bars, "1m"), bars)
            }
            relative_volumes = _five_minute_option_relative_volume_by_timestamp(
                bars
            )
            previous_candidate = False

            for position, bar in enumerate(bars):
                timestamp = datetime.fromisoformat(bar["timestamp"])
                if timestamp.date() != session_date:
                    continue
                if position < 60:
                    continue
                index_frame = index_frames[index_name].get(timestamp)
                option_frame = option_frames.get(timestamp)
                if (
                    index_frame is None
                    or option_frame is None
                    or index_frame.close is None
                    or not is_within_spot_range(strike, index_frame.close)
                ):
                    previous_candidate = False
                    continue

                relative_volume = relative_volumes.get(timestamp)
                entry = _build_option_entry(
                    index_frame,
                    option_frame,
                    option_type,
                )
                if (
                    entry is None
                    or relative_volume is None
                    or relative_volume < RV20_THRESHOLD
                ):
                    previous_candidate = False
                    continue
                if previous_candidate:
                    continue
                previous_candidate = True

                previous_close = float(bars[position - 1]["close"])
                premium_momentum = (
                    (option_frame.close - previous_close) / previous_close
                    if previous_close > 0
                    else float("-inf")
                )
                distance_from_atm = abs(strike - index_frame.close)
                signal_key = (timestamp, index_name, option_type)
                selected = selected_signals.get(signal_key)
                rank = (
                    -distance_from_atm,
                    premium_momentum,
                    relative_volume,
                )
                if (
                    selected is None
                    or rank > selected["rank"]
                    or (
                        rank == selected["rank"]
                        and row_metadata["symbol"] < selected["metadata"]["symbol"]
                    )
                ):
                    selected_signals[signal_key] = {
                        "timestamp": timestamp,
                        "bars": bars,
                        "entry": entry,
                        "metadata": row_metadata,
                        "index_frame": index_frame,
                        "relative_volume": relative_volume,
                        "rank": rank,
                    }

        per_index_minute = defaultdict(list)
        for selected in selected_signals.values():
            per_index_minute[
                (selected["timestamp"], selected["metadata"]["index"])
            ].append(selected)
        one_per_minute = [
            min(
                candidates,
                key=lambda row: (
                    -row["rank"][0],
                    -row["rank"][1],
                    -row["rank"][2],
                    row["metadata"]["symbol"],
                ),
            )
            for candidates in per_index_minute.values()
        ]
        per_timestamp = defaultdict(list)
        for selected in one_per_minute:
            per_timestamp[selected["timestamp"]].append(selected)
        one_global_per_minute = [
            min(
                candidates,
                key=lambda row: (
                    -row["rank"][0],
                    -row["rank"][1],
                    -row["rank"][2],
                    row["metadata"]["symbol"],
                ),
            )
            for candidates in per_timestamp.values()
        ]

        session_rows = []
        next_available = None
        skipped = 0
        for selected in sorted(
            one_global_per_minute,
            key=lambda row: row["timestamp"],
        ):
            timestamp = selected["timestamp"]
            if next_available is not None and timestamp <= next_available:
                skipped += 1
                continue
            entry = selected["entry"]
            outcome = resolve_outcome_t1_protect(
                timestamp,
                entry["entry"],
                entry["stop"],
                entry["target_1"],
                entry["target_2"],
                selected["bars"],
            )
            exit_reason, points, t1, t2, exit_timestamp = outcome
            next_available = exit_timestamp
            index_frame = selected["index_frame"]
            record, running_net = _trade_record({
                "index": selected["metadata"]["index"],
                "symbol": selected["metadata"]["symbol"],
                "option_type": selected["metadata"]["option_type"],
                "trigger_timestamp": timestamp.strftime("%Y-%m-%d %H:%M:%S"),
                "exit_timestamp": exit_timestamp.strftime("%Y-%m-%d %H:%M:%S"),
                "entry": f"{entry['entry']:.2f}",
                "stop": f"{entry['stop']:.2f}",
                "target_1": f"{entry['target_1']:.2f}",
                "target_2": f"{entry['target_2']:.2f}",
                "relative_volume": f"{selected['relative_volume']:.4f}",
                "index_setup": entry["setup"],
                "market_regime": entry["regime"],
                "exit_reason": exit_reason,
                "points_captured": f"{points:.2f}",
                "target_1_hit": t1,
                "target_2_hit": t2,
            }, session_date, running_net)
            trade_rows.append(record)
            session_rows.append(record)
        summary_rows.append(_summary_row(
            session_date.isoformat(),
            session_rows,
            len(selected_signals),
            skipped,
        ))
        print(
            f"{session_date}: {len(session_rows)} trades, "
            f"estimated net INR "
            f"{sum(float(row['EstimatedNetINR']) for row in session_rows):.2f}",
            flush=True,
        )

    summary_rows.append(_summary_row(
        "ALL",
        trade_rows,
        "",
        "",
    ))
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    if trade_rows:
        with TRADE_OUTPUT.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(trade_rows[0]))
            writer.writeheader()
            writer.writerows(trade_rows)
    else:
        raise ValueError("No trades qualified; no trade report was written")
    with SUMMARY_OUTPUT.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(summary_rows[0]))
        writer.writeheader()
        writer.writerows(summary_rows)
    return trade_rows, summary_rows


if __name__ == "__main__":
    trades, summaries = run_november_replay()
    overall = summaries[-1]
    print(f"Strategy: {STRATEGY_NAME}")
    print(
        f"Sessions: {len(summaries) - 1}; trades: {len(trades)}; "
        f"gross INR {overall['GrossINR']}; "
        f"estimated costs INR {overall['EstimatedCostsINR']}; "
        f"estimated net INR {overall['EstimatedNetINR']}"
    )
    print(f"Trades: {TRADE_OUTPUT}")
    print(f"Summary: {SUMMARY_OUTPUT}")
