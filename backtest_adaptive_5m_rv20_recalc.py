"""Recalculate the one-lot Adaptive 5m context + option RV20 variant."""

import csv
from collections import defaultdict
from dataclasses import replace
from datetime import date, datetime, timedelta
from pathlib import Path

import backtest_adaptive_method as adaptive_backtest
from adaptive_paper import LOT_SIZES, _completed_five_minute_bars
from signal_engine import analyze_frames


BASE_DIR = Path(__file__).resolve().parent
CANDLE_DIR = BASE_DIR / "data" / "candles"
REPORT_DIR = BASE_DIR / "data" / "reports"
RV20_THRESHOLD = 1.5
LOTS = 1
STRATEGY_NAME = (
    "Adaptive 5m index context + option RV20 1.5x; 1 lot; T1; no 15m"
)
SLIPPAGE_POINTS_PER_FILL = 0.05
BROKERAGE_PER_ORDER_INR = 20.0
STT_SELL_RATE = 0.0015
EXCHANGE_RATE = {"NIFTY": 0.0003553, "SENSEX": 0.000325}
SEBI_RATE = 0.000001
STAMP_DUTY_BUY_RATE = 0.00003
GST_RATE = 0.18

TRADE_OUTPUT = REPORT_DIR / (
    "adaptive_5m_option_rv20_1_5_1lot_recalc_trades.csv"
)
SUMMARY_OUTPUT = REPORT_DIR / (
    "adaptive_5m_option_rv20_1_5_1lot_recalc_summary.csv"
)


def _available_sessions() -> dict[date, Path]:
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

        frame_map = {}
        for daily_date, daily_bars in sorted(by_date.items()):
            daily_bars.sort(key=lambda bar: bar["timestamp"])
            last_timestamp = datetime.fromisoformat(
                daily_bars[-1]["timestamp"]
            )
            completed_bars = _completed_five_minute_bars(
                daily_bars,
                last_timestamp + timedelta(minutes=1),
            )
            frames = analyze_frames(completed_bars, "5m")
            if daily_date != session_date:
                continue

            frame_times = [
                datetime.fromisoformat(str(bar["timestamp"]))
                for bar in completed_bars
            ]
            frame_index = 0
            latest_frame = None
            for bar in daily_bars:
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


def _estimate_costs(
    index_name: str,
    entry: float,
    exit_price: float,
    quantity: int,
) -> float:
    entry_fill = entry + SLIPPAGE_POINTS_PER_FILL
    exit_fill = max(0.0, exit_price - SLIPPAGE_POINTS_PER_FILL)
    slippage = 2 * SLIPPAGE_POINTS_PER_FILL * quantity
    turnover = (entry_fill + exit_fill) * quantity
    brokerage = 2 * BROKERAGE_PER_ORDER_INR
    stt = exit_fill * quantity * STT_SELL_RATE
    exchange = turnover * EXCHANGE_RATE[index_name]
    sebi = turnover * SEBI_RATE
    stamp_duty = entry_fill * quantity * STAMP_DUTY_BUY_RATE
    gst = GST_RATE * (brokerage + exchange + sebi)
    return round(
        slippage + brokerage + stt + exchange + sebi + stamp_duty + gst,
        2,
    )


def _summary_row(
    date_label: str,
    rows: list[dict[str, object]],
    candidate_signals: int | str,
    skipped: int | str,
) -> dict[str, object]:
    net_values = [float(row["EstimatedNetINR"]) for row in rows]
    gross = sum(float(row["GrossINR"]) for row in rows)
    costs = sum(float(row["EstimatedCostsAndSlippageINR"]) for row in rows)
    winners = [value for value in net_values if value > 0]
    losers = [value for value in net_values if value < 0]
    loss_total = abs(sum(losers))
    equity = peak = max_drawdown = 0.0
    for value in net_values:
        equity += value
        peak = max(peak, equity)
        max_drawdown = max(max_drawdown, peak - equity)
    return {
        "Strategy": STRATEGY_NAME,
        "Date": date_label,
        "CandidateSignals": candidate_signals,
        "Trades": len(rows),
        "WinnersNet": len(winners),
        "LosersNet": len(losers),
        "WinRateNetPct": (
            f"{100 * len(winners) / len(rows):.2f}" if rows else "0.00"
        ),
        "SkippedWhileOpen": skipped,
        "GrossINR": f"{gross:.2f}",
        "EstimatedCostsAndSlippageINR": f"{costs:.2f}",
        "EstimatedNetINR": f"{gross - costs:.2f}",
        "ProfitFactorNet": (
            f"{sum(winners) / loss_total:.3f}" if loss_total else ""
        ),
        "MaxDrawdownNetINR": f"{max_drawdown:.2f}",
    }


def run_recalculation() -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    sessions = _available_sessions()
    if not sessions:
        raise FileNotFoundError("No November 2026 candle sessions were found")
    history_files = (
        list(CANDLE_DIR.glob("index_only_1minute_*.csv"))
        + list(sessions.values())
    )
    index_history = _read_index_history(history_files)
    all_trades: list[dict[str, object]] = []
    summary_rows: list[dict[str, object]] = []
    original_index_frames = adaptive_backtest._index_frames

    try:
        for session_date, data_file in sessions.items():
            adaptive_backtest._index_frames = (
                lambda bars, current_date=session_date:
                _five_minute_index_frames(
                    bars,
                    index_history,
                    current_date,
                )
            )
            backtest_rows, candidate_count, skipped = (
                adaptive_backtest.run_backtest(
                    session_date,
                    protect_at_t1=True,
                    five_minute_option_volume_threshold=RV20_THRESHOLD,
                    data_file=data_file,
                )
            )
            session_trades = []
            for row in backtest_rows:
                index_name = str(row["index"])
                lot_size = LOT_SIZES[index_name]
                quantity = LOTS * lot_size
                entry = float(row["entry"])
                points = float(row["points_captured"])
                exit_price = entry + points
                gross = points * quantity
                costs = _estimate_costs(
                    index_name,
                    entry,
                    exit_price,
                    quantity,
                )
                session_trades.append({
                    "Strategy": STRATEGY_NAME,
                    "Date": session_date.isoformat(),
                    "Index": index_name,
                    "Contract": row["symbol"],
                    "OptionType": row["option_type"],
                    "EntryTime": row["trigger_timestamp"],
                    "ExitTime": row["exit_timestamp"],
                    "EntryPremium": row["entry"],
                    "ExitPremium": f"{exit_price:.2f}",
                    "StopPremium": row["stop"],
                    "Target1Premium": row["target_1"],
                    "Target2Premium": row["target_2"],
                    "OptionRV20_5m": row["relative_volume"],
                    "Regime": row["market_regime"],
                    "Setup": row["index_setup"],
                    "ExitReason": row["exit_reason"],
                    "PointsCaptured": row["points_captured"],
                    "Target1Hit": row["target_1_hit"],
                    "Target2Hit": row["target_2_hit"],
                    "Lots": LOTS,
                    "LotSize": lot_size,
                    "Quantity": quantity,
                    "GrossINR": f"{gross:.2f}",
                    "EstimatedCostsAndSlippageINR": f"{costs:.2f}",
                    "EstimatedNetINR": f"{gross - costs:.2f}",
                })
            session_trades.sort(
                key=lambda row: (
                    row["EntryTime"],
                    row["Index"],
                    row["Contract"],
                )
            )
            all_trades.extend(session_trades)
            summary_rows.append(_summary_row(
                session_date.isoformat(),
                session_trades,
                candidate_count,
                skipped,
            ))
            print(
                f"{session_date}: {len(session_trades)} trades; "
                f"net INR "
                f"{sum(float(row['EstimatedNetINR']) for row in session_trades):.2f}",
                flush=True,
            )
    finally:
        adaptive_backtest._index_frames = original_index_frames

    summary_rows.append(_summary_row("ALL", all_trades, "", ""))
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    if not all_trades:
        raise ValueError("No Adaptive trades qualified; no report was written")
    with TRADE_OUTPUT.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(all_trades[0]))
        writer.writeheader()
        writer.writerows(all_trades)
    with SUMMARY_OUTPUT.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(summary_rows[0]))
        writer.writeheader()
        writer.writerows(summary_rows)
    return all_trades, summary_rows


if __name__ == "__main__":
    trades, summaries = run_recalculation()
    overall = summaries[-1]
    print(
        f"Sessions: {len(summaries) - 1}; trades: {len(trades)}; "
        f"gross INR {overall['GrossINR']}; "
        f"estimated net INR {overall['EstimatedNetINR']}"
    )
    print(f"Trades: {TRADE_OUTPUT}")
    print(f"Summary: {SUMMARY_OUTPUT}")
