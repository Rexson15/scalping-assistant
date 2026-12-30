"""Chronological, paper-only Hilega Milega replay and walk-forward report."""

import argparse
import csv
from collections import defaultdict
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Iterable, Mapping, Sequence

from hilega_milega import (
    HMConfig,
    HMSignal,
    HilegaMilegaScanner,
    HilegaPaperTrader,
)


BASE_DIR = Path(__file__).resolve().parent
CANDLE_DIR = BASE_DIR / "data" / "candles"
REPORT_DIR = BASE_DIR / "data" / "reports"
RAW_PATTERNS = (
    "historical_1minute_*.csv",
    "today_1minute_*.csv",
    "one_minute_*.csv",
    "market_day_1minute_*.csv",
    "index_only_1minute_*.csv",
    "hm_futures_backfill_*.csv",
)
HM_FUTURES_BACKFILL_PATTERN = "hm_futures_backfill_*.csv"
RULE_CODES = (
    "TREND_LONG",
    "TREND_SHORT",
    "DIP_BUY",
    "FLAT_BREAKOUT_LONG",
    "SHORT_AT_SMA20",
    "BAND_BLAST_SHORT",
    "BAND_BLAST_LONG",
    "OPEN_LOW_LONG",
    "OPEN_HIGH_SHORT",
    "KILLER_WAVE_SHORT",
    "BB_TRAP_LONG",
    "UD_JAA",
    "GIR_JA",
)


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def _raw_files(candle_dir: Path = CANDLE_DIR) -> list[Path]:
    files = {
        path
        for pattern in RAW_PATTERNS
        for path in candle_dir.glob(pattern)
    }
    return sorted(files)


def load_archived_sessions(
    candle_dir: Path = CANDLE_DIR,
) -> dict[date, tuple[str, list[dict[str, str]]]]:
    """Choose one base source per date and merge dedicated HM future backfills."""
    candidates: dict[date, list[tuple[tuple[int, ...], Path, list[dict[str, str]]]]] = (
        defaultdict(list)
    )
    for path in _raw_files(candle_dir):
        by_day: dict[date, list[dict[str, str]]] = defaultdict(list)
        for row in _read_csv(path):
            if row.get("partial") == "1" or not row.get("timestamp"):
                continue
            try:
                timestamp = datetime.fromisoformat(row["timestamp"])
            except ValueError:
                continue
            if not time(9, 15) <= timestamp.time() < time(15, 30):
                continue
            by_day[timestamp.date()].append(row)
        for session_date, rows in by_day.items():
            index_minutes = {
                (row.get("index"), row.get("timestamp"))
                for row in rows
                if row.get("option_type") == "INDEX"
            }
            option_rows = sum(
                row.get("option_type") in {"CE", "PE"} for row in rows
            )
            future_rows = sum(
                row.get("option_type") == "FUTURE" or row.get("is_future") == "1"
                for row in rows
            )
            score = (
                len(index_minutes),
                option_rows,
                future_rows,
                len(rows),
                int("historical" in path.name),
            )
            candidates[session_date].append((score, path, rows))

    selected = {}
    for session_date, options in candidates.items():
        _, path, rows = max(options, key=lambda item: (item[0], item[1].name))
        backfill_rows = [
            row
            for _, candidate_path, candidate_rows in options
            if candidate_path.match(HM_FUTURES_BACKFILL_PATTERN)
            for row in candidate_rows
            if row.get("option_type") == "FUTURE" or row.get("is_future") == "1"
        ]
        deduplicated = {
            (row.get("instrument_token"), row.get("timestamp")): row
            for row in [*rows, *backfill_rows]
        }
        source = str(path)
        if backfill_rows:
            backfill_sources = sorted({
                str(candidate_path)
                for _, candidate_path, candidate_rows in options
                if candidate_path.match(HM_FUTURES_BACKFILL_PATTERN)
                and any(
                    row.get("option_type") == "FUTURE"
                    or row.get("is_future") == "1"
                    for row in candidate_rows
                )
            })
            source += "; HM futures=" + "|".join(backfill_sources)
        selected[session_date] = (
            source,
            sorted(deduplicated.values(), key=lambda row: row["timestamp"]),
        )
    return dict(sorted(selected.items()))


def _group_by_minute(
    rows: Sequence[Mapping[str, str]],
) -> list[tuple[datetime, list[Mapping[str, str]]]]:
    groups: dict[datetime, list[Mapping[str, str]]] = defaultdict(list)
    for row in rows:
        timestamp = datetime.fromisoformat(row["timestamp"])
        groups[timestamp].append(row)
    return sorted(groups.items())


def consolidate_suppressed_events(
    events: Sequence[Mapping[str, str]],
) -> list[dict[str, str]]:
    priorities = {
        "UD_JAA": 90,
        "GIR_JA": 90,
        "OPEN_LOW_LONG": 80,
        "OPEN_HIGH_SHORT": 80,
        "KILLER_WAVE_SHORT": 75,
        "BB_TRAP_LONG": 75,
        "BAND_BLAST_SHORT": 70,
        "BAND_BLAST_LONG": 70,
        "TREND_LONG": 60,
        "TREND_SHORT": 60,
        "FLAT_BREAKOUT_LONG": 50,
        "SHORT_AT_SMA20": 45,
        "DIP_BUY": 40,
    }
    grouped: dict[tuple[str, str, str, str], list[Mapping[str, str]]] = defaultdict(list)
    result = []
    for event in events:
        if (
            event.get("event_type") != "SIGNAL_SUPPRESSED"
            or not event.get("rule_code")
        ):
            result.append(dict(event))
            continue
        key = (
            event.get("timestamp", ""),
            event.get("index", ""),
            event.get("reason", ""),
            event.get("event_type", ""),
        )
        grouped[key].append(event)
    for key, group in sorted(grouped.items()):
        winner = max(
            group,
            key=lambda event: (
                priorities.get(event.get("rule_code", ""), 0),
                event.get("rule_code", ""),
            ),
        )
        rules = sorted({event.get("rule_code", "") for event in group})
        timeframes = sorted({
            event.get("timeframe", "")
            for event in group
            if event.get("timeframe")
        })
        merged = dict(winner)
        merged["timeframe"] = "|".join(timeframes)
        merged["other_rules"] = "|".join(
            rule for rule in rules if rule != winner.get("rule_code")
        )
        result.append(merged)
    return result


def run_paper_session(
    session_date: date,
    rows: Sequence[Mapping[str, str]],
    prior_rows: Sequence[Mapping[str, str]],
    config: HMConfig,
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Run one session with the same completed-bar scanner/trader used live."""
    return run_paper_session_variants(
        session_date,
        rows,
        prior_rows,
        config,
        [config],
    )[0]


def run_paper_session_variants(
    session_date: date,
    rows: Sequence[Mapping[str, str]],
    prior_rows: Sequence[Mapping[str, str]],
    scanner_config: HMConfig,
    trader_configs: Sequence[HMConfig],
) -> list[tuple[list[dict[str, str]], list[dict[str, str]]]]:
    """Replay one scanner stream through parallel, independent paper profiles."""
    if not trader_configs:
        raise ValueError("at least one trader config is required")
    scanner = HilegaMilegaScanner(scanner_config)
    scanner.seed(
        [
            row for row in prior_rows
            if row.get("option_type") in {"INDEX", "FUTURE"}
            or row.get("is_future") == "1"
        ],
        as_of=datetime.combine(session_date, time(9, 15)),
    )
    traders = [HilegaPaperTrader(config) for config in trader_configs]
    shadow_traders: list[list[HilegaPaperTrader]] = [
        [] for _ in trader_configs
    ]
    for minute, minute_rows in _group_by_minute(rows):
        if minute.date() != session_date:
            continue
        available_at = minute + timedelta(minutes=1)
        for trader in traders:
            for row in minute_rows:
                trader.process_bar(row)
        for shadow_group in shadow_traders:
            for shadow_trader in shadow_group:
                for row in minute_rows:
                    shadow_trader.process_bar(row)
        signal = scanner.scan(available_at, minute_rows)
        for trader in traders:
            if trader.position is None:
                continue
            active_signal = trader.position["signal"]
            frame = scanner.latest_frames.get(
                (active_signal.index, active_signal.timeframe)
            )
            option_bar = next(
                (
                    row for row in minute_rows
                    if row.get("symbol") == active_signal.option_symbol
                ),
                None,
            )
            if frame is not None:
                trader.process_underlying_frame(frame, option_bar)
        for index, shadow_group in enumerate(shadow_traders):
            for shadow_trader in shadow_group:
                if shadow_trader.position is None:
                    continue
                active_signal = shadow_trader.position["signal"]
                frame = scanner.latest_frames.get(
                    (active_signal.index, active_signal.timeframe)
                )
                option_bar = next(
                    (
                        row for row in minute_rows
                        if row.get("symbol") == active_signal.option_symbol
                    ),
                    None,
                )
                if frame is not None:
                    shadow_trader.process_underlying_frame(frame, option_bar)
        for index, trader in enumerate(traders):
            if signal is not None and not trader.open(signal) and trader.last_skip_reason:
                trader.record_entry_suppression(signal, trader.last_skip_reason)
                if trader.last_skip_reason == (
                    "existing paper entry-time filter blocked entry"
                ):
                    _open_shadow(
                        shadow_traders[index],
                        signal,
                        trader.last_skip_reason,
                        trader_configs[index],
                        trader,
                    )
            for shadow_signal, reason in scanner.shadow_candidates:
                _open_shadow(
                    shadow_traders[index],
                    shadow_signal,
                    reason,
                    trader_configs[index],
                    trader,
                )
            for event in consolidate_suppressed_events(
                scanner.suppressed_events
            ):
                trader.record_suppression(event)
            trader.close_at_deadline(available_at)
            for shadow_trader in shadow_traders[index]:
                shadow_trader.close_at_deadline(available_at)

    last_timestamp = datetime.combine(session_date, time(15, 30))
    for trader in traders:
        trader.close_at_session_end(last_timestamp)
    for shadow_group in shadow_traders:
        for shadow_trader in shadow_group:
            shadow_trader.close_at_session_end(last_timestamp)

    results = []
    for trader, shadow_group in zip(traders, shadow_traders):
        events = trader.drain_events()
        for shadow_trader in shadow_group:
            events.extend(shadow_trader.drain_events())
        events.sort(key=lambda event: (
            event["timestamp"],
            event["event"],
            event.get("position_id", ""),
        ))
        results.append((events, list(scanner.suppressed_events)))
    return results


def _open_shadow(
    shadow_traders: list[HilegaPaperTrader],
    signal: HMSignal,
    reason: str,
    config: HMConfig,
    event_trader: HilegaPaperTrader,
) -> None:
    shadow_trader = HilegaPaperTrader(config)
    if shadow_trader.open(signal, shadow=True, shadow_reason=reason):
        shadow_traders.append(shadow_trader)
        return
    event_trader.record_suppression({
        "timestamp": signal.timestamp.isoformat(sep=" "),
        "event_type": "SHADOW_SKIPPED",
        "index": signal.index,
        "rule_code": signal.rule_code,
        "reason": shadow_trader.last_skip_reason or "shadow entry unavailable",
        "shadow_reason": reason,
        "filters_passed": signal.filters_passed,
        "htf_state": signal.htf_state,
    })


def _trade_rows(
    events: Iterable[Mapping[str, str]],
    *,
    shadow_only: bool = False,
) -> list[dict[str, object]]:
    opened: dict[str, Mapping[str, str]] = {}
    trades = []
    for event in events:
        event_type = event.get("event")
        is_shadow = event_type in {"SHADOW_BUY", "SHADOW_SELL"}
        if is_shadow != shadow_only:
            continue
        if event_type not in {"PAPER_BUY", "PAPER_SELL", "SHADOW_BUY", "SHADOW_SELL"}:
            continue
        if is_shadow and event_type == "SHADOW_BUY":
            opened[event.get("position_id", "")] = event
        elif not is_shadow and event_type == "PAPER_BUY":
            opened[event.get("position_id", "")] = event
        elif event_type in {"PAPER_SELL", "SHADOW_SELL"}:
            active = opened.pop(event.get("position_id", ""), None)
            if active is None:
                continue
            trades.append({
                "timestamp": event["timestamp"],
                "entry_timestamp": active["timestamp"],
                "rule_code": event["rule_code"],
                "index": event["index"],
                "symbol": event["symbol"],
                "entry_price": float(active["price"]),
                "exit_price": float(event["price"]),
                "exit_reason": event["exit_reason"],
                "points": float(event["points_captured"]),
                "gross": float(event["gross_pnl_inr"]),
                "net": float(event["net_pnl_inr"]),
                "costs": float(event["costs_inr"]),
                "shadow_reason": event.get("shadow_reason", ""),
                "other_rules": event.get("other_rules", ""),
                "slippage_per_fill": float(event.get("slippage_per_fill") or 0),
                "is_shadow": is_shadow,
                "quantity": int(event["lots"]) * (
                    65 if event["index"] == "NIFTY" else 20
                ),
            })
    return trades


def summarize_shadow_trades(
    trades: Sequence[Mapping[str, object]],
) -> list[dict[str, object]]:
    grouped: dict[tuple[str, str], list[Mapping[str, object]]] = defaultdict(list)
    for trade in trades:
        reason = str(trade["shadow_reason"])
        if "confluence" in reason:
            category = "CONFLUENCE"
        elif "entry-time" in reason:
            category = "ENTRY_TIME"
        elif "HTF" in reason or "hourly" in reason:
            category = "HTF_HOURLY"
        else:
            category = "OTHER"
        grouped[(category, str(trade["rule_code"]))].append(trade)
    result = []
    for category, rule_code in sorted(grouped):
        result.append({
            "scope": f"SHADOW_{category}",
            "rule_code": rule_code,
            **_metrics(grouped[(category, rule_code)]),
            "inconclusive": True,
        })
    for category in sorted({key[0] for key in grouped}):
        category_trades = [
            trade for (group, _), values in grouped.items() if group == category
            for trade in values
        ]
        result.append({
            "scope": f"SHADOW_{category}",
            "rule_code": "COMBINED",
            **_metrics(category_trades),
            "inconclusive": True,
        })
    return result


def _metrics(trades: Sequence[Mapping[str, object]]) -> dict[str, object]:
    net_values = [float(trade["net"]) for trade in trades]
    gross_values = [float(trade["gross"]) for trade in trades]
    wins = [value for value in net_values if value > 0]
    losses = [value for value in net_values if value < 0]
    equity = peak = max_drawdown = 0.0
    for value in net_values:
        equity += value
        peak = max(peak, equity)
        max_drawdown = max(max_drawdown, peak - equity)
    return {
        "trade_count": len(trades),
        "win_rate": len(wins) / len(trades) if trades else None,
        "avg_points": (
            sum(float(trade["points"]) for trade in trades) / len(trades)
            if trades else None
        ),
        "gross_pnl_inr": sum(gross_values),
        "net_pnl_inr": sum(net_values),
        "max_drawdown_inr": max_drawdown,
        "profit_factor": (
            sum(wins) / abs(sum(losses))
            if losses else (float("inf") if wins else None)
        ),
        "inconclusive": len(trades) < 30,
    }


def summarize_trades(
    trades: Sequence[Mapping[str, object]],
    scope: str,
) -> list[dict[str, object]]:
    by_rule: dict[str, list[Mapping[str, object]]] = defaultdict(list)
    for trade in trades:
        by_rule[str(trade["rule_code"])].append(trade)
    result = []
    for rule in RULE_CODES:
        result.append({"scope": scope, "rule_code": rule, **_metrics(by_rule[rule])})
    result.append({"scope": scope, "rule_code": "COMBINED", **_metrics(trades)})
    return result


def _parameter_name(config: HMConfig, suffix: str) -> str:
    timeframes = "-".join(config.ltf_timeframes)
    return (
        f"hm_A-H_{timeframes}_{config.htf_timeframe}_gap"
        f"{config.gap_min:g}_conf{config.min_confluence}_"
        f"bb{config.bb_narrow_percentile:g}_flat"
        f"{config.flat_bars}x{config.flat_atr_mult:g}_"
        f"range{config.range_min_minutes}_touch{config.ud_jaa_touch_count}_"
        f"{config.underlying_volume_source}_{config.exit_profile}_{suffix}"
    )


def _write_rows(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(
        field for row in rows for field in row
    ))
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _run_dates(
    dates: Sequence[date],
    sessions: Mapping[date, tuple[str, list[dict[str, str]]]],
    config: HMConfig,
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    events: list[dict[str, str]] = []
    coverage = []
    for session_date in dates:
        source, rows = sessions[session_date]
        prior_rows = [
            prior_row
            for prior_date in sessions
            if prior_date < session_date
            for prior_row in sessions[prior_date][1]
            if prior_row.get("option_type") in {"INDEX", "FUTURE"}
            or prior_row.get("is_future") == "1"
        ]
        day_events, _ = run_paper_session(
            session_date,
            rows,
            prior_rows,
            config,
        )
        events.extend(day_events)
        coverage.append({
            "date": session_date.isoformat(),
            "source": str(source),
            "index_rows": str(sum(row.get("option_type") == "INDEX" for row in rows)),
            "future_rows": str(sum(
                row.get("option_type") == "FUTURE" or row.get("is_future") == "1"
                for row in rows
            )),
            "option_rows": str(sum(row.get("option_type") in {"CE", "PE"} for row in rows)),
        })
    return events, coverage


def _print_metrics(rows: Sequence[Mapping[str, object]]) -> None:
    for row in rows:
        win_rate = row["win_rate"]
        win = "n/a" if win_rate is None else f"{100 * float(win_rate):.1f}%"
        factor = row["profit_factor"]
        pf = "n/a" if factor is None else (
            "inf" if factor == float("inf") else f"{float(factor):.2f}"
        )
        print(
            f"{row['scope']} {row['rule_code']}: trades={row['trade_count']} "
            f"win={win} avg_pts={row['avg_points']} "
            f"gross={float(row['gross_pnl_inr']):.2f} "
            f"net={float(row['net_pnl_inr']):.2f} "
            f"maxDD={float(row['max_drawdown_inr']):.2f} PF={pf} "
            f"{'INCONCLUSIVE' if row['inconclusive'] else ''}"
        )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--holdout-fraction", type=float, default=0.25)
    parser.add_argument("--volume-source", choices=("future", "none"), default="future")
    parser.add_argument("--htf", choices=("75m", "125m"), default="75m")
    parser.add_argument(
        "--momentum-rule",
        choices=("rsi_below_ema3", "literal"),
        default="rsi_below_ema3",
    )
    parser.add_argument(
        "--hourly-rule",
        choices=("consistent", "literal"),
        default="consistent",
    )
    return parser


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()
    if not 0 < args.holdout_fraction < 0.5:
        parser.error("--holdout-fraction must be greater than 0 and below 0.5")
    sessions = load_archived_sessions()
    dates = list(sessions)
    if not dates:
        raise FileNotFoundError(f"No stored one-minute sessions found in {CANDLE_DIR}")
    base_config = HMConfig(
        underlying_volume_source=args.volume_source,
        htf_timeframe=args.htf,
        momentum_decay_rule=args.momentum_rule,
        hourly_bias_rule=args.hourly_rule,
    )
    print(
        f"HM config: volume_source={base_config.underlying_volume_source}, "
        f"HTF={base_config.htf_timeframe}, "
        f"exit_profile={base_config.exit_profile}, "
        f"momentum_rule={base_config.momentum_decay_rule}, "
        f"hourly_rule={base_config.hourly_bias_rule}"
    )
    if base_config.underlying_volume_source == "none":
        print("VWAP/AVWAP-dependent rules and confluence checks are disabled.")
    split = max(1, int(len(dates) * (1 - args.holdout_fraction)))
    train_dates = dates[:split]
    holdout_dates = dates[split:]
    print(
        f"Stored sessions={len(dates)}; train={len(train_dates)}; "
        f"held-out={len(holdout_dates)}; fixed data sources selected per day."
    )
    print(
        "The training grid selects gap_min and min_confluence using training "
        "sessions only; held-out metrics are calculated once after selection."
    )

    if not holdout_dates:
        events, coverage = _run_dates(dates, sessions, base_config)
        metrics = summarize_trades(_trade_rows(events), "ALL_NO_HOLDOUT")
        metrics.extend(
            summarize_shadow_trades(_trade_rows(events, shadow_only=True))
        )
        name = _parameter_name(base_config, "all")
        _write_rows(REPORT_DIR / f"{name}_events.csv", events)
        _write_rows(REPORT_DIR / f"{name}_summary.csv", metrics)
        _write_rows(REPORT_DIR / f"{name}_coverage.csv", coverage)
        _print_metrics(metrics)
        return

    candidates = [
        HMConfig(
            **{
                **base_config.__dict__,
                "gap_min": gap_min,
                "min_confluence": confluence,
            }
        )
        for gap_min, confluence in ((2.0, 3), (3.0, 3), (4.0, 3))
    ]
    training_results = []
    for config in candidates:
        events, _ = _run_dates(train_dates, sessions, config)
        metrics = summarize_trades(_trade_rows(events), "TRAIN")
        combined = next(row for row in metrics if row["rule_code"] == "COMBINED")
        training_results.append((
            float(combined["net_pnl_inr"]),
            int(combined["trade_count"]),
            config,
        ))
        print(
            f"Training candidate gap_min={config.gap_min:g}, "
            f"min_confluence={config.min_confluence}: "
            f"net={float(combined['net_pnl_inr']):.2f}, "
            f"trades={combined['trade_count']}"
        )
    if not any(count for _, count, _ in training_results):
        selected_config = base_config
        print(
            "Training produced no trades after warm-up; retaining specified "
            "defaults rather than claiming a fitted parameter choice."
        )
    else:
        selected_config = max(
            training_results,
            key=lambda item: (
                item[0],
                item[2].gap_min == base_config.gap_min,
            ),
        )[2]
    print(
        f"Selected using training only: gap_min={selected_config.gap_min:g}, "
        f"min_confluence={selected_config.min_confluence}"
    )
    heldout_events, heldout_coverage = _run_dates(
        holdout_dates,
        sessions,
        selected_config,
    )
    holdout_metrics = summarize_trades(
        _trade_rows(heldout_events),
        "HELDOUT",
    )
    holdout_metrics.extend(
        summarize_shadow_trades(
            _trade_rows(heldout_events, shadow_only=True)
        )
    )
    name = _parameter_name(selected_config, "holdout")
    _write_rows(REPORT_DIR / f"{name}_events.csv", heldout_events)
    _write_rows(REPORT_DIR / f"{name}_summary.csv", holdout_metrics)
    _write_rows(REPORT_DIR / f"{name}_coverage.csv", heldout_coverage)
    _print_metrics(holdout_metrics)
    if selected_config.underlying_volume_source == "future" and not any(
        int(row["future_rows"]) > 0 for row in heldout_coverage
    ):
        print(
            "WARNING: selected held-out sessions contain no futures bars; "
            "VWAP/AVWAP-dependent rules were unavailable."
        )


if __name__ == "__main__":
    main()
