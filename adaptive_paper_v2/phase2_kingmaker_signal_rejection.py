"""Signal rejection and one-indicator ablation diagnostics for Phase 2 Kingmaker."""

import argparse
import csv
import math
from collections import Counter, defaultdict
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Mapping, Sequence

import phase2_strategy_optimization as p2
from kingmaker_strategy import IndicatorBar


WORKSPACE = Path(__file__).resolve().parents[1]
DEFAULT_REPLAY_DIR = WORKSPACE / "data" / "dec17_full_replay_input"
DEFAULT_OUTPUT_DIR = WORKSPACE / "data" / "phase2_kingmaker_signal_rejection"
PHASE2_SUMMARY = WORKSPACE / "data" / "phase2_strategy_optimization" / "configuration_summary.csv"
SIGNAL_START = time(10, 0)
SIGNAL_END = time(14, 30)
SLIPPAGE_ID = "slip_0_25_pct"
SLIPPAGE_RATE = 0.0025
BASE_PARENT_ID = "rsi_55_45"
BASE_FILTER_ID = "filter_adx_25"
CONDITIONS = ("supertrend", "rsi", "pivot", "bollinger", "adx")
CONDITION_LABELS = {
    "supertrend": "SuperTrend (10,3) direction and close",
    "rsi": "RSI(14) > 55 / < 45",
    "pivot": "Close beyond prior-session R1 / S1",
    "bollinger": "Bollinger(20,2) breakout",
    "adx": "ADX(14) > 25",
}


def _period_for(day: date) -> str:
    if day.month == 11:
        return "november_development"
    if day.month == 12:
        return "december_comparative"
    return "other"


def _conditions_for_side(
    *,
    indicator: IndicatorBar,
    feature: Mapping[str, float | None],
    pivot: tuple[float, float, date] | None,
    parent: Mapping[str, object],
    side: str,
) -> dict[str, bool]:
    is_call = side == "CE"
    return {
        "supertrend": (
            indicator.supertrend is not None
            and indicator.supertrend_direction == (1 if is_call else -1)
            and (
                indicator.close > indicator.supertrend
                if is_call
                else indicator.close < indicator.supertrend
            )
        ),
        "rsi": (
            indicator.rsi is not None
            and (
                indicator.rsi > float(parent["rsi_upper"])
                if is_call
                else indicator.rsi < float(parent["rsi_lower"])
            )
        ),
        "pivot": (
            pivot is not None
            and (
                indicator.close > pivot[0]
                if is_call
                else indicator.close < pivot[1]
            )
        ),
        "bollinger": (
            indicator.bollinger_upper is not None
            and indicator.bollinger_lower is not None
            and (
                indicator.close > indicator.bollinger_upper
                if is_call
                else indicator.close < indicator.bollinger_lower
            )
        ),
        "adx": feature["adx14"] is not None and feature["adx14"] > 25,
    }


def _entry_side_without(
    ignored_condition: str,
):
    base_conditions = ("supertrend", "rsi", "pivot", "bollinger")

    def entry_side(
        indicator: IndicatorBar,
        *,
        resistance_1: float,
        support_1: float,
        config: Mapping[str, object],
    ) -> str | None:
        pivot = (resistance_1, support_1, date.min)
        feature = {"adx14": 26.0}
        conditions = {
            side: _conditions_for_side(
                indicator=indicator,
                feature=feature,
                pivot=pivot,
                parent=config,
                side=side,
            )
            for side in ("CE", "PE")
        }
        for side in ("CE", "PE"):
            if all(
                condition == ignored_condition
                or conditions[side][condition]
                for condition in base_conditions
            ):
                return side
        return None

    return entry_side


def _bucket_label(timestamp: datetime) -> str:
    minute = timestamp.hour * 60 + timestamp.minute
    offset = minute - (10 * 60)
    if offset < 0:
        raise ValueError(f"Signal precedes the analysis window: {timestamp}")
    bucket_start = 10 * 60 + (offset // 30) * 30
    if minute >= 14 * 60:
        bucket_start = 14 * 60
    start_hour, start_minute = divmod(bucket_start, 60)
    end_minute = min(bucket_start + 30, 14 * 60 + 30)
    end_hour, end_minute = divmod(end_minute, 60)
    return (
        f"{start_hour:02d}:{start_minute:02d}-"
        f"{end_hour:02d}:{end_minute:02d}"
    )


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


def _selected_parent() -> Mapping[str, object]:
    return next(
        parent for parent in p2.PARENT_CONFIGS
        if parent["strategy"] == "strategy1kingmaker"
        and parent["parent_config_id"] == BASE_PARENT_ID
    )


def _run_experiment(
    *,
    data: p2.ReplayData,
    markets: Mapping[str, p2.IndexMarket],
    sources: Mapping[date, tuple[str, bool]],
    experiment_id: str,
    removed_condition: str | None,
) -> tuple[list[dict[str, object]], list[dict[str, object]], list[dict[str, object]]]:
    parent = _selected_parent()
    variant = p2.Variant(
        "baseline" if removed_condition == "adx" else BASE_FILTER_ID,
        "baseline" if removed_condition == "adx" else "filter",
        "removed_condition",
        removed_condition or "none",
    )
    trades: list[dict[str, object]] = []
    marks: list[dict[str, object]] = []
    coverage: list[dict[str, object]] = []
    original_entry_side = p2.kingmaker_entry_side
    if removed_condition in ("supertrend", "rsi", "pivot", "bollinger"):
        p2.kingmaker_entry_side = _entry_side_without(removed_condition)
    try:
        for index in ("NIFTY", "SENSEX"):
            market = markets[index]
            for session_date in sorted(sources):
                source_file, complete = sources[session_date]
                session_trades, session_marks, session_coverage = p2._run_session(
                    data=data,
                    market=market,
                    parent=parent,
                    variant=variant,
                    scenario_id=SLIPPAGE_ID,
                    slippage_rate=SLIPPAGE_RATE,
                    session_date=session_date,
                    source_file=source_file,
                    session_complete=complete,
                )
                for row in session_trades:
                    row["diagnostic_variant"] = experiment_id
                    row["period"] = _period_for(session_date)
                for row in session_marks:
                    row["diagnostic_variant"] = experiment_id
                    row["period"] = _period_for(session_date)
                session_coverage["diagnostic_variant"] = experiment_id
                coverage.append(session_coverage)
                trades.extend(session_trades)
                marks.extend(session_marks)
    finally:
        p2.kingmaker_entry_side = original_entry_side
    return trades, marks, coverage


def _condition_audit(
    *,
    data: p2.ReplayData,
    markets: Mapping[str, p2.IndexMarket],
    baseline_trades: Sequence[Mapping[str, object]],
    baseline_marks: Sequence[Mapping[str, object]],
) -> tuple[
    list[dict[str, object]],
    list[dict[str, object]],
    list[dict[str, object]],
]:
    condition_counts: dict[tuple[str, str, str], Counter[str]] = defaultdict(Counter)
    rejection_counts: Counter[tuple[str, str, str, str]] = Counter()
    timing_counts: dict[tuple[str, str, str, str], int] = Counter()
    audit_rows: list[dict[str, object]] = []
    parent = _selected_parent()
    grouped_trades: dict[tuple[str, str], list[Mapping[str, object]]] = defaultdict(list)
    grouped_marks: dict[tuple[str, str], list[Mapping[str, object]]] = defaultdict(list)
    for trade in baseline_trades:
        grouped_trades[
            (str(trade["index"]), str(trade["session_date"]))
        ].append(trade)
    for mark in baseline_marks:
        grouped_marks[
            (str(mark["index"]), str(mark["session_date"]))
        ].append(mark)

    for index, market in markets.items():
        for session_date, bars in sorted(market.bars_by_date.items()):
            if session_date.month not in (11, 12):
                continue
            pivot = data.pivots.get((index, session_date))
            for local_index, bar in enumerate(bars):
                timestamp = datetime.fromisoformat(str(bar["timestamp"]))
                if not SIGNAL_START <= timestamp.time() <= SIGNAL_END:
                    continue
                absolute_index = market.offsets_by_date[session_date] + local_index
                indicator = market.indicators[absolute_index]
                feature = p2.feature_for(market, absolute_index)
                for side in ("CE", "PE"):
                    values = _conditions_for_side(
                        indicator=indicator,
                        feature=feature,
                        pivot=pivot,
                        parent=parent,
                        side=side,
                    )
                    passed = sum(values.values())
                    period = _period_for(session_date)
                    key = (period, index, side)
                    counts = condition_counts[key]
                    counts["completed_candles"] += 1
                    for condition, result in values.items():
                        counts[f"{condition}_pass"] += int(result)
                    counts[f"pass_{passed}_of_5"] += 1
                    missing_conditions = [
                        condition
                        for condition, result in values.items()
                        if not result
                    ]
                    missing_indicator = (
                        missing_conditions[0]
                        if passed == 4 and len(missing_conditions) == 1
                        else ""
                    )
                    if missing_indicator:
                        counts[f"sole_block_{missing_indicator}"] += 1

                    status = "NOT_ALL_CONDITIONS_MET"
                    selection_available = ""
                    entry_fill_available = ""
                    if passed == 5:
                        timestamp_text = timestamp.strftime("%Y-%m-%d %H:%M:%S")
                        actual_trade = next(
                            (
                                trade for trade in grouped_trades[(index, session_date.isoformat())]
                                if trade.get("side") == side
                                and str(trade.get("signal_timestamp")) == timestamp_text
                            ),
                            None,
                        )
                        if actual_trade:
                            status = "EXECUTED"
                        else:
                            date_trades = grouped_trades[
                                (index, session_date.isoformat())
                            ]
                            active = any(
                                datetime.fromisoformat(str(trade["signal_timestamp"]))
                                <= timestamp
                                < datetime.fromisoformat(str(trade["exit_timestamp"]))
                                for trade in date_trades
                            ) or any(
                                datetime.fromisoformat(str(mark["entry_timestamp"]))
                                <= timestamp
                                <= datetime.fromisoformat(str(mark["mark_timestamp"]))
                                for mark in grouped_marks[
                                    (index, session_date.isoformat())
                                ]
                            )
                            if active:
                                status = "BLOCKED_EXISTING_POSITION"
                            elif any(
                                str(trade.get("last_exit_decision_time") or "")
                                == timestamp_text
                                or (
                                    timestamp - timedelta(minutes=5)
                                    < datetime.fromisoformat(str(trade["exit_timestamp"]))
                                    <= timestamp
                                )
                                for trade in date_trades
                            ):
                                status = "BLOCKED_EXIT_BAR_NO_REENTRY"
                            else:
                                selection = p2.select_option_contract(
                                    index=index,
                                    side=side,
                                    signal_time=timestamp,
                                    spot_close=float(bar["close"]),
                                    options_by_time=data.options_by_time,
                                    selection_mode="kingmaker",
                                )
                                selection_available = "yes" if selection else "no"
                                if selection is None:
                                    status = "BLOCKED_MISSING_SELECTION_QUOTE"
                                else:
                                    selected, _ = selection
                                    fill = p2._entry_fill(
                                        data=data,
                                        index=index,
                                        symbol=str(selected["symbol"]),
                                        signal_time=timestamp,
                                    )
                                    entry_fill_available = "yes" if fill else "no"
                                    status = (
                                        "BLOCKED_MISSING_ENTRY_OPTION_BAR"
                                        if fill is None
                                        else "BLOCKED_OTHER_EXECUTION_RULE"
                                    )
                        timing_counts[
                            (period, index, side, _bucket_label(timestamp))
                        ] += 1
                        rejection_counts[
                            (period, index, side, status)
                        ] += 1

                    audit_rows.append({
                        "period": period,
                        "session_date": session_date.isoformat(),
                        "index": index,
                        "timestamp": timestamp_text
                        if passed == 5
                        else timestamp.strftime("%Y-%m-%d %H:%M:%S"),
                        "side": side,
                        "close": indicator.close,
                        "supertrend": indicator.supertrend,
                        "supertrend_direction": indicator.supertrend_direction,
                        "rsi14": indicator.rsi,
                        "pivot_r1": pivot[0] if pivot else "",
                        "pivot_s1": pivot[1] if pivot else "",
                        "bollinger_upper": indicator.bollinger_upper,
                        "bollinger_lower": indicator.bollinger_lower,
                        "adx14": feature["adx14"],
                        **{f"{name}_pass": values[name] for name in CONDITIONS},
                        "conditions_passed": passed,
                        "single_blocking_indicator": missing_indicator,
                        "all_five_pass": "yes" if passed == 5 else "no",
                        "execution_status": status,
                        "selection_quote_available": selection_available,
                        "entry_option_bar_available": entry_fill_available,
                        "time_bucket": _bucket_label(timestamp),
                    })

    condition_rows: list[dict[str, object]] = []
    for (period, index, side), counts in sorted(condition_counts.items()):
        total = counts["completed_candles"]
        row: dict[str, object] = {
            "period": period,
            "index": index,
            "side": side,
            "completed_signal_candles": total,
        }
        row.update({
            f"{condition}_pass_candles": counts[f"{condition}_pass"]
            for condition in CONDITIONS
        })
        row.update({
            f"pass_{number}_of_5_candles": counts[f"pass_{number}_of_5"]
            for number in range(6)
        })
        row.update({
            f"sole_block_{condition}_candles": counts[
                f"sole_block_{condition}"
            ]
            for condition in CONDITIONS
        })
        condition_rows.append(row)

    periods = ("november_development", "december_comparative")
    statuses = (
        "EXECUTED",
        "BLOCKED_EXISTING_POSITION",
        "BLOCKED_EXIT_BAR_NO_REENTRY",
        "BLOCKED_MISSING_SELECTION_QUOTE",
        "BLOCKED_MISSING_ENTRY_OPTION_BAR",
        "BLOCKED_OTHER_EXECUTION_RULE",
    )
    rejection_rows = [
        {
            "period": period,
            "index": index,
            "side": side,
            "execution_status": status,
            "valid_signal_candles": rejection_counts[
                (period, index, side, status)
            ],
        }
        for period in periods
        for index in ("NIFTY", "SENSEX")
        for side in ("CE", "PE")
        for status in statuses
    ]
    buckets = [
        _bucket_label(datetime(2026, 11, 5, 10, 0) + timedelta(minutes=30 * n))
        for n in range(9)
    ]
    timing_rows = [
        {
            "period": period,
            "index": index,
            "side": side,
            "time_bucket": bucket,
            "valid_signal_candles": timing_counts[
                (period, index, side, bucket)
            ],
        }
        for period in periods
        for index in ("NIFTY", "SENSEX")
        for side in ("CE", "PE")
        for bucket in buckets
    ]
    return audit_rows, condition_rows, rejection_rows + timing_rows


def _ablation_summary(
    runs: Mapping[str, Sequence[Mapping[str, object]]],
) -> list[dict[str, object]]:
    output: list[dict[str, object]] = []
    for experiment_id, trades in runs.items():
        for period in (
            "november_development",
            "december_comparative",
            "all_available_descriptive",
        ):
            selected = [
                trade for trade in trades
                if (
                    period == "all_available_descriptive"
                    or trade.get("period") == period
                )
            ]
            metrics = p2._metric_rows(selected, [])
            output.append({
                "diagnostic_variant": experiment_id,
                "removed_condition": (
                    "none" if experiment_id == "original_all_five"
                    else experiment_id.removeprefix("without_")
                ),
                "period": period,
                "closed_trades": metrics["closed_trades"],
                "wins": metrics["wins"],
                "losses": metrics["losses"],
                "win_rate_pct": metrics["win_rate_pct"],
                "net_pnl_inr": metrics["net_pnl_inr"],
                "profit_factor": metrics["profit_factor"],
                "maximum_drawdown_net_inr": metrics[
                    "maximum_drawdown_net_inr"
                ],
                "expectancy_net_inr": metrics["expectancy_net_inr"],
                "original_phase2_net_pnl_inr": 108164.10,
                "original_phase2_closed_trades": 26,
            })
    return output


def _read_original_summary(path: Path) -> dict[str, str]:
    if not path.is_file():
        raise FileNotFoundError(f"Original Phase 2 summary not found: {path}")
    with path.open(newline="", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    for row in rows:
        if (
            row.get("strategy") == "strategy1kingmaker"
            and row.get("parent_config_id") == BASE_PARENT_ID
            and row.get("variant_id") == BASE_FILTER_ID
            and row.get("slippage_scenario") == SLIPPAGE_ID
            and row.get("period") == "all_available_descriptive"
            and row.get("index") == "TOTAL"
        ):
            return row
    raise ValueError("Selected original Phase 2 Kingmaker summary row is missing.")


def run_diagnostics(
    *,
    candle_dir: Path = DEFAULT_REPLAY_DIR,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    instrument_master: Path = p2.DEFAULT_INSTRUMENT_MASTER,
    start_date: date = p2.DEFAULT_START_DATE,
    end_date: date = p2.DEFAULT_END_DATE,
    phase2_summary_path: Path = PHASE2_SUMMARY,
) -> dict[str, Path]:
    data = p2.load_replay_data(
        candle_dir=candle_dir,
        instrument_master=instrument_master,
        start_date=start_date,
        end_date=end_date,
    )
    markets = {
        index: p2.build_market_data(data, index)
        for index in ("NIFTY", "SENSEX")
    }
    sources = {
        session_date: (path.name, complete)
        for session_date, path, complete in data.sessions
    }
    experiment_specs: tuple[tuple[str, str | None], ...] = (
        ("original_all_five", None),
        ("without_supertrend", "supertrend"),
        ("without_rsi", "rsi"),
        ("without_pivot", "pivot"),
        ("without_bollinger", "bollinger"),
        ("without_adx", "adx"),
    )
    run_trades: dict[str, list[dict[str, object]]] = {}
    run_marks: dict[str, list[dict[str, object]]] = {}
    run_coverage: dict[str, list[dict[str, object]]] = {}
    for experiment_id, removed_condition in experiment_specs:
        trades, marks, coverage = _run_experiment(
            data=data,
            markets=markets,
            sources=sources,
            experiment_id=experiment_id,
            removed_condition=removed_condition,
        )
        run_trades[experiment_id] = trades
        run_marks[experiment_id] = marks
        run_coverage[experiment_id] = coverage

    original = _read_original_summary(phase2_summary_path)
    baseline_metrics = p2._metric_rows(run_trades["original_all_five"], [])
    if (
        baseline_metrics["closed_trades"] != int(original["closed_trades"])
        or not math.isclose(
            float(baseline_metrics["net_pnl_inr"]),
            float(original["net_pnl_inr"]),
            abs_tol=0.01,
            rel_tol=0,
        )
    ):
        raise RuntimeError(
            "Diagnostic baseline did not reproduce Phase 2: "
            f"{baseline_metrics['closed_trades']} trades, "
            f"₹{baseline_metrics['net_pnl_inr']} versus "
            f"{original['closed_trades']} trades, ₹{original['net_pnl_inr']}."
        )

    audit_rows, condition_rows, rejection_and_timing = _condition_audit(
        data=data,
        markets=markets,
        baseline_trades=run_trades["original_all_five"],
        baseline_marks=run_marks["original_all_five"],
    )
    rejection_rows = [
        row for row in rejection_and_timing
        if "execution_status" in row
    ]
    timing_rows = [
        row for row in rejection_and_timing
        if "time_bucket" in row
    ]
    ablation_rows = _ablation_summary(run_trades)
    ablation_trades = [
        trade
        for experiment_trades in run_trades.values()
        for trade in experiment_trades
    ]
    coverage_rows = [
        row
        for experiment_coverage in run_coverage.values()
        for row in experiment_coverage
    ]

    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "signal_candle_audit": output_dir / "signal_candle_audit.csv",
        "condition_counts": output_dir / "condition_counts.csv",
        "signal_rejections": output_dir / "signal_rejections.csv",
        "valid_signal_timing": output_dir / "valid_signal_timing.csv",
        "ablation_summary": output_dir / "indicator_ablation_summary.csv",
        "ablation_trades": output_dir / "indicator_ablation_trade_log.csv",
        "coverage": output_dir / "indicator_ablation_coverage.csv",
        "assumptions": output_dir / "assumptions.csv",
    }
    _write_csv(paths["signal_candle_audit"], audit_rows)
    _write_csv(paths["condition_counts"], condition_rows)
    _write_csv(
        paths["signal_rejections"],
        rejection_rows,
        (
            "period",
            "index",
            "side",
            "execution_status",
            "valid_signal_candles",
        ),
    )
    _write_csv(
        paths["valid_signal_timing"],
        timing_rows,
        ("period", "index", "side", "time_bucket", "valid_signal_candles"),
    )
    _write_csv(paths["ablation_summary"], ablation_rows)
    _write_csv(paths["ablation_trades"], ablation_trades)
    _write_csv(paths["coverage"], coverage_rows)
    _write_csv(paths["assumptions"], [
        {
            "assumption": "phase2_preservation",
            "value": "This diagnostic imports Phase 2 helpers but does not edit its source or output files.",
        },
        {
            "assumption": "five_conditions",
            "value": "SuperTrend(10,3) direction plus close position; RSI(14) 55/45; previous complete-session R1/S1; Bollinger(20,2) breakout; ADX(14)>25.",
        },
        {
            "assumption": "signal_window",
            "value": "Completed 5-minute candles timestamped from 10:00 through 14:30 inclusive; condition rejection counts are side-specific.",
        },
        {
            "assumption": "ablation_window",
            "value": "One-indicator-removal replays retain the original Phase 2 entry hours, two lots, option selection, actual option candles, fees, 0.25% per-side slippage, exits, and 15:20 square-off.",
        },
        {
            "assumption": "rejection_priority",
            "value": "Valid-signal classification prioritizes executed entry, then existing position, exit-bar no-reentry, missing selection quote, missing entry bar, then other execution rejection.",
        },
        {
            "assumption": "time_bucket",
            "value": "30-minute intervals use signal-bar timestamps; the 14:00 bucket includes the 14:30 bar.",
        },
        {
            "assumption": "data_status",
            "value": "November and December are development/comparative data; no out-of-sample validation is claimed.",
        },
    ])
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Audit Phase 2 Kingmaker signal rejections and indicator ablations."
    )
    parser.add_argument("--candle-dir", type=Path, default=DEFAULT_REPLAY_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--instrument-master",
        type=Path,
        default=p2.DEFAULT_INSTRUMENT_MASTER,
    )
    parser.add_argument("--start-date", type=date.fromisoformat, default=p2.DEFAULT_START_DATE)
    parser.add_argument("--end-date", type=date.fromisoformat, default=p2.DEFAULT_END_DATE)
    parser.add_argument("--phase2-summary", type=Path, default=PHASE2_SUMMARY)
    args = parser.parse_args()
    paths = run_diagnostics(
        candle_dir=args.candle_dir,
        output_dir=args.output_dir,
        instrument_master=args.instrument_master,
        start_date=args.start_date,
        end_date=args.end_date,
        phase2_summary_path=args.phase2_summary,
    )
    for label, path in paths.items():
        print(f"{label}: {path}")


if __name__ == "__main__":
    main()
