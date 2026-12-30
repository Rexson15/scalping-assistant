"""Compare November paper-style replays with a range-reversal RV20 exception."""

import csv
from datetime import date
from pathlib import Path

import backtest_adaptive_5m_rv20_recalc as rv20_recalc
import backtest_adaptive_method as adaptive_backtest
from adaptive_paper import LOT_SIZES


BASELINE_RV20_THRESHOLD = 1.5
RANGE_REVERSAL_RV20_THRESHOLD = 0.6
LOTS = 1
BASE_DIR = Path(__file__).resolve().parent
REPORT_DIR = BASE_DIR / "data" / "reports"


def _trade_rows(
    lane: str,
    session_date: date,
    backtest_rows: list[dict[str, object]],
) -> list[dict[str, object]]:
    trades = []
    for row in backtest_rows:
        index_name = str(row["index"])
        quantity = LOTS * LOT_SIZES[index_name]
        entry = float(row["entry"])
        points = float(row["points_captured"])
        exit_price = max(0.0, entry + points)
        gross = points * quantity
        costs = rv20_recalc._estimate_costs(
            index_name,
            entry,
            exit_price,
            quantity,
        )
        trades.append({
            "Lane": lane,
            "Date": session_date.isoformat(),
            "Index": index_name,
            "Contract": row["symbol"],
            "OptionType": row["option_type"],
            "EntryTime": row["trigger_timestamp"],
            "EntryPrice": f"{entry:.2f}",
            "ExitTime": row["exit_timestamp"],
            "ExitPrice": f"{exit_price:.2f}",
            "Regime": row["market_regime"],
            "RV20": row["relative_volume"],
            "ExitReason": row["exit_reason"],
            "PointsCaptured": f"{points:.2f}",
            "GrossINR": f"{gross:.2f}",
            "EstimatedCostsAndSlippageINR": f"{costs:.2f}",
            "EstimatedNetINR": f"{gross - costs:.2f}",
        })
    return trades


def _summary_row(
    lane: str,
    session_date: str,
    trades: list[dict[str, object]],
    candidate_signals: int,
    skipped_while_open: int,
) -> dict[str, object]:
    net_values = [float(row["EstimatedNetINR"]) for row in trades]
    return {
        "Lane": lane,
        "Date": session_date,
        "CandidateSignals": candidate_signals,
        "Trades": len(trades),
        "WinnersNet": sum(value > 0 for value in net_values),
        "LosersNet": sum(value < 0 for value in net_values),
        "SkippedWhileOpen": skipped_while_open,
        "GrossINR": f"{sum(float(row['GrossINR']) for row in trades):.2f}",
        "EstimatedCostsAndSlippageINR": (
            f"{sum(float(row['EstimatedCostsAndSlippageINR']) for row in trades):.2f}"
        ),
        "EstimatedNetINR": f"{sum(net_values):.2f}",
    }


def run_comparison() -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    sessions = rv20_recalc._available_sessions()
    if not sessions:
        raise FileNotFoundError("No November 2026 candle sessions were found")

    history_files = (
        list(rv20_recalc.CANDLE_DIR.glob("index_only_1minute_*.csv"))
        + list(sessions.values())
    )
    index_history = rv20_recalc._read_index_history(history_files)
    original_index_frames = adaptive_backtest._index_frames
    summary_rows: list[dict[str, object]] = []
    all_trades: list[dict[str, object]] = []

    try:
        for session_date, data_file in sessions.items():
            adaptive_backtest._index_frames = (
                lambda bars, current_date=session_date:
                rv20_recalc._five_minute_index_frames(
                    bars,
                    index_history,
                    current_date,
                )
            )
            for lane, range_threshold in (
                ("Baseline RV20 >= 1.5x", None),
                ("Range reversal RV20 >= 0.6x", RANGE_REVERSAL_RV20_THRESHOLD),
            ):
                backtest_rows, candidate_count, skipped = (
                    adaptive_backtest.run_backtest(
                        session_date,
                        protect_at_t1=False,
                        five_minute_option_volume_threshold=(
                            BASELINE_RV20_THRESHOLD
                        ),
                        range_reversal_five_minute_option_volume_threshold=(
                            range_threshold
                        ),
                        paper_entry_time_filter=True,
                        single_position_across_indices=True,
                        data_file=data_file,
                    )
                )
                trades = _trade_rows(lane, session_date, backtest_rows)
                all_trades.extend(trades)
                summary_rows.append(_summary_row(
                    lane,
                    session_date.isoformat(),
                    trades,
                    candidate_count,
                    skipped,
                ))
            print(f"Completed {session_date} ({data_file.name})", flush=True)
    finally:
        adaptive_backtest._index_frames = original_index_frames

    for lane in (
        "Baseline RV20 >= 1.5x",
        "Range reversal RV20 >= 0.6x",
    ):
        lane_rows = [row for row in summary_rows if row["Lane"] == lane]
        lane_trades = [row for row in all_trades if row["Lane"] == lane]
        summary_rows.append(_summary_row(
            lane,
            "ALL",
            lane_trades,
            sum(int(row["CandidateSignals"]) for row in lane_rows),
            sum(int(row["SkippedWhileOpen"]) for row in lane_rows),
        ))
    return summary_rows, all_trades


def _write_csv(
    path: Path,
    rows: list[dict[str, object]],
    fieldnames: list[str],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    summary_rows, trade_rows = run_comparison()
    summary_file = REPORT_DIR / "adaptive_range_reversal_rv20_nov2026_summary.csv"
    trades_file = REPORT_DIR / "adaptive_range_reversal_rv20_nov2026_trades.csv"
    _write_csv(
        summary_file,
        summary_rows,
        [
            "Lane",
            "Date",
            "CandidateSignals",
            "Trades",
            "WinnersNet",
            "LosersNet",
            "SkippedWhileOpen",
            "GrossINR",
            "EstimatedCostsAndSlippageINR",
            "EstimatedNetINR",
        ],
    )
    _write_csv(
        trades_file,
        trade_rows,
        [
            "Lane",
            "Date",
            "Index",
            "Contract",
            "OptionType",
            "EntryTime",
            "EntryPrice",
            "ExitTime",
            "ExitPrice",
            "Regime",
            "RV20",
            "ExitReason",
            "PointsCaptured",
            "GrossINR",
            "EstimatedCostsAndSlippageINR",
            "EstimatedNetINR",
        ],
    )

    print("Historical paper-style replay only; no broker orders were submitted.")
    print(f"Sessions: {len(rv20_recalc._available_sessions())}")
    print("Lots: 1; T1 protection: off; daily loss cap: off")
    print("Entry filter: block 09:30-10:29 and 14:45 onward")
    print("One open position across NIFTY/SENSEX; 5-minute index context")
    for lane in (
        "Baseline RV20 >= 1.5x",
        "Range reversal RV20 >= 0.6x",
    ):
        total = next(
            row for row in summary_rows
            if row["Lane"] == lane and row["Date"] == "ALL"
        )
        print(
            f"{lane}: {total['Trades']} trades, "
            f"{total['WinnersNet']} net wins, "
            f"{total['LosersNet']} net losses, "
            f"gross INR {total['GrossINR']}, "
            f"estimated net INR {total['EstimatedNetINR']}"
        )
    print(f"Daily/total summary: {summary_file}")
    print(f"Trade ledger: {trades_file}")


if __name__ == "__main__":
    main()
