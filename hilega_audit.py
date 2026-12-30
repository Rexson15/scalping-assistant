"""Paper-only HM exit-profile, slippage, and shadow-outcome audit."""

import argparse
from dataclasses import replace
from datetime import date, datetime
from pathlib import Path
from typing import Mapping

from hilega_backtest import (
    REPORT_DIR,
    _parameter_name,
    _trade_rows,
    _write_rows,
    load_archived_sessions,
    run_paper_session_variants,
    summarize_shadow_trades,
    summarize_trades,
)
from hilega_milega import HMConfig


def _parse_yyyymmdd(value: str) -> date:
    try:
        return datetime.strptime(value, "%Y%m%d").date()
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "dates must use YYYYMMDD format"
        ) from error


def _trade_key(trade: Mapping[str, object]) -> tuple[str, str, str, str]:
    return (
        str(trade["entry_timestamp"]),
        str(trade["index"]),
        str(trade["rule_code"]),
        str(trade["symbol"]),
    )


def _build_variants(base: HMConfig) -> list[tuple[str, HMConfig]]:
    return [
        (
            "PDF_STRICT_0.05",
            replace(
                base,
                exit_profile="strict_sma5",
                slippage_points_per_fill=0.05,
            ),
        ),
        (
            "FIXED_2R_0.05",
            replace(
                base,
                exit_profile="fixed_2r",
                slippage_points_per_fill=0.05,
            ),
        ),
        (
            "PDF_STRICT_0.5",
            replace(
                base,
                exit_profile="strict_sma5",
                slippage_points_per_fill=0.5,
            ),
        ),
        (
            "PDF_STRICT_1.0",
            replace(
                base,
                exit_profile="strict_sma5",
                slippage_points_per_fill=1.0,
            ),
        ),
    ]


def run_audit(start_date: date, end_date: date) -> tuple[Path, Path, Path, Path]:
    if end_date < start_date:
        raise ValueError("end date must be on or after start date")
    sessions = load_archived_sessions()
    dates = [
        day for day in sessions
        if start_date <= day <= end_date
    ]
    if not dates:
        raise FileNotFoundError(
            f"No archived sessions between {start_date} and {end_date}"
        )
    base = HMConfig()
    variants = _build_variants(base)
    if dates[0] != start_date or dates[-1] != end_date:
        print(
            f"Requested {start_date}..{end_date}; available sessions are "
            f"{dates[0]}..{dates[-1]} ({len(dates)} sessions)."
        )

    all_events: list[dict[str, str]] = []
    summary_rows: list[dict[str, object]] = []
    coverage_rows: list[dict[str, object]] = []
    trades_by_scenario: dict[str, list[dict[str, object]]] = {
        label: [] for label, _ in variants
    }
    shadow_trades_by_scenario: dict[str, list[dict[str, object]]] = {
        label: [] for label, _ in variants
    }
    for session_date in dates:
        source, rows = sessions[session_date]
        prior_rows = [
            row
            for prior_date, (_, day_rows) in sessions.items()
            if prior_date < session_date
            for row in day_rows
            if row.get("option_type") in {"INDEX", "FUTURE"}
            or row.get("is_future") == "1"
        ]
        results = run_paper_session_variants(
            session_date,
            rows,
            prior_rows,
            base,
            [config for _, config in variants],
        )
        coverage_rows.append({
            "date": session_date.isoformat(),
            "source": source,
            "index_rows": sum(row.get("option_type") == "INDEX" for row in rows),
            "future_rows": sum(
                row.get("option_type") == "FUTURE"
                or row.get("is_future") == "1"
                for row in rows
            ),
            "future_zero_volume_rows": sum(
                (
                    row.get("option_type") == "FUTURE"
                    or row.get("is_future") == "1"
                )
                and float(row.get("volume") or 0) == 0
                for row in rows
            ),
            "option_rows": sum(
                row.get("option_type") in {"CE", "PE"} for row in rows
            ),
        })
        for (label, config), (events, _) in zip(variants, results):
            for event in events:
                event["scenario"] = label
            all_events.extend(events)
            actual_trades = _trade_rows(events)
            trades_by_scenario[label].extend(actual_trades)
            shadow_trades_by_scenario[label].extend(
                _trade_rows(events, shadow_only=True)
            )

    for label, config in variants:
        metrics = summarize_trades(trades_by_scenario[label], label)
        metrics.extend(
            summarize_shadow_trades(shadow_trades_by_scenario[label])
        )
        for metric in metrics:
            summary_rows.append({
                **metric,
                "scenario": label,
                "configured_slippage_points": config.slippage_points_per_fill,
                "sensex_slippage_multiplier": (
                    config.sensex_slippage_multiplier
                ),
            })

    baseline_label = variants[0][0]
    baseline_trades = {
        _trade_key(trade): trade
        for trade in trades_by_scenario[baseline_label]
    }
    entry_comparison: list[dict[str, object]] = []
    for label, _ in variants:
        scenario_trades = {
            _trade_key(trade): trade
            for trade in trades_by_scenario[label]
        }
        common = set(baseline_trades) & set(scenario_trades)
        entry_comparison.append({
            "entry_status": "SUMMARY",
            "scenario": label,
            "baseline_scenario": baseline_label,
            "baseline_entries": len(baseline_trades),
            "scenario_entries": len(scenario_trades),
            "same_entries": len(common),
            "baseline_only_entries": len(set(baseline_trades) - set(scenario_trades)),
            "scenario_only_entries": len(set(scenario_trades) - set(baseline_trades)),
        })
        if label == baseline_label:
            continue
        for key in sorted(common):
            baseline_trade = baseline_trades[key]
            scenario_trade = scenario_trades[key]
            entry_comparison.append({
                "entry_status": "MATCHED",
                "scenario": label,
                "baseline_scenario": baseline_label,
                "entry_timestamp": key[0],
                "index": key[1],
                "rule_code": key[2],
                "symbol": key[3],
                "baseline_net_pnl_inr": baseline_trade["net"],
                "scenario_net_pnl_inr": scenario_trade["net"],
                "net_pnl_difference_inr": (
                    float(scenario_trade["net"]) - float(baseline_trade["net"])
                ),
                "baseline_exit_reason": baseline_trade["exit_reason"],
                "scenario_exit_reason": scenario_trade["exit_reason"],
                "baseline_exit_timestamp": baseline_trade["timestamp"],
                "scenario_exit_timestamp": scenario_trade["timestamp"],
            })
        for key in sorted(set(baseline_trades) - set(scenario_trades)):
            trade = baseline_trades[key]
            entry_comparison.append({
                "entry_status": "BASELINE_ONLY",
                "scenario": label,
                "baseline_scenario": baseline_label,
                "entry_timestamp": key[0],
                "index": key[1],
                "rule_code": key[2],
                "symbol": key[3],
                "baseline_net_pnl_inr": trade["net"],
                "baseline_exit_reason": trade["exit_reason"],
                "baseline_exit_timestamp": trade["timestamp"],
            })
        for key in sorted(set(scenario_trades) - set(baseline_trades)):
            trade = scenario_trades[key]
            entry_comparison.append({
                "entry_status": "SCENARIO_ONLY",
                "scenario": label,
                "baseline_scenario": baseline_label,
                "entry_timestamp": key[0],
                "index": key[1],
                "rule_code": key[2],
                "symbol": key[3],
                "scenario_net_pnl_inr": trade["net"],
                "scenario_exit_reason": trade["exit_reason"],
                "scenario_exit_timestamp": trade["timestamp"],
            })

    name = _parameter_name(base, f"audit_{dates[0]:%Y%m%d}_{dates[-1]:%Y%m%d}")
    event_path = REPORT_DIR / f"{name}_events.csv"
    summary_path = REPORT_DIR / f"{name}_summary.csv"
    coverage_path = REPORT_DIR / f"{name}_coverage.csv"
    comparison_path = REPORT_DIR / f"{name}_entry_comparison.csv"
    _write_rows(event_path, all_events)
    _write_rows(summary_path, summary_rows)
    _write_rows(coverage_path, coverage_rows)
    _write_rows(comparison_path, entry_comparison)
    print(f"Events: {event_path}")
    print(f"Summary: {summary_path}")
    print(f"Coverage: {coverage_path}")
    print(f"Entry comparison: {comparison_path}")
    print(
        "SENSEX slippage scenarios use 2x the configured NIFTY points "
        "(0.10, 1.0, and 2.0 points per fill). This is a stress assumption, "
        "not an estimate from archived bid/ask data."
    )
    return event_path, summary_path, coverage_path, comparison_path


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start-date", type=_parse_yyyymmdd, default=date(2026, 11, 27))
    parser.add_argument("--end-date", type=_parse_yyyymmdd, default=date(2026, 12, 3))
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    run_audit(args.start_date, args.end_date)


if __name__ == "__main__":
    main()
