"""Phase 3 controlled diagnostics and portfolio experiments.

This runner reads Phase 2 outputs but writes all new results to a separate
directory. November and December remain development data.
"""

import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Mapping, Sequence

import phase2_strategy_optimization as p2
from backtest_rexjesusstratergy import DEFAULT_INSTRUMENT_MASTER
from strategy_variant_common import (
    DEFAULT_CANDLE_DIR,
    DEFAULT_END_DATE,
    DEFAULT_START_DATE,
    ReplayData,
    load_replay_data,
)


LOTS_TO_TEST = (1, 2)
STRIKE_CHOICES = (
    "ATM",
    "one_strike_ITM",
    "two_strike_ITM",
    "one_strike_OTM",
    "two_strike_OTM",
)
EXIT_TIME = time(15, 20)
SESSION_OPEN = time(9, 15)
PHASE2_OUTPUT_DIR = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "phase2_strategy_optimization"
)

BASE_PARENTS = {
    str(parent["strategy"]): parent
    for parent in p2.PARENT_CONFIGS
    if parent["parent_config_id"] in (
        "rsi_55_45",
        "baseline_atr22_mult3_lb3_window0",
    )
}
BASELINE_EXIT = p2.Variant("baseline", "baseline", "none", "none")
ATR_STOP_2 = p2.Variant("atr_stop_2_0", "exit", "atr_stop_multiple", "2.0")
TARGET_2R = p2.Variant("target_2_0R", "exit", "target_R", "2.0")
KINGMAKER_FILTER = p2.Variant(
    "filter_adx_25",
    "filter",
    "minimum_ADX14",
    "25",
)
SUPERTREND_FILTER = p2.Variant(
    "filter_ema_15m_20_50",
    "filter",
    "15m_EMA_confirmation",
    "20/50",
)


@dataclass(frozen=True)
class Experiment:
    config_id: str
    strategy: str
    parent_config_id: str
    filter_id: str
    strike_selection: str
    stop_variant: p2.Variant = BASELINE_EXIT
    target_variant: p2.Variant = BASELINE_EXIT


def build_experiments() -> tuple[Experiment, ...]:
    experiments: list[Experiment] = []
    strategy_configs = (
        (
            "strategy1kingmaker",
            "kingmaker_adx25",
            KINGMAKER_FILTER.variant_id,
        ),
        (
            "strategy2supertrend3bar",
            "supertrend_ema20_50",
            SUPERTREND_FILTER.variant_id,
        ),
    )
    for strategy, prefix, filter_id in strategy_configs:
        parent_id = str(BASE_PARENTS[strategy]["parent_config_id"])
        for strike_selection in STRIKE_CHOICES:
            experiments.append(Experiment(
                config_id=f"{prefix}_{strike_selection}",
                strategy=strategy,
                parent_config_id=parent_id,
                filter_id=filter_id,
                strike_selection=strike_selection,
            ))

    supertrend_parent_id = str(
        BASE_PARENTS["strategy2supertrend3bar"]["parent_config_id"]
    )
    for config_id, stop, target in (
        ("supertrend_ema20_50_atr_stop_2_0", ATR_STOP_2, BASELINE_EXIT),
        ("supertrend_ema20_50_target_2_0R", BASELINE_EXIT, TARGET_2R),
        ("supertrend_ema20_50_atr2_and_target2R", ATR_STOP_2, TARGET_2R),
    ):
        experiments.append(Experiment(
            config_id=config_id,
            strategy="strategy2supertrend3bar",
            parent_config_id=supertrend_parent_id,
            filter_id=SUPERTREND_FILTER.variant_id,
            strike_selection="ATM",
            stop_variant=stop,
            target_variant=target,
        ))
    return tuple(experiments)


EXPERIMENTS = build_experiments()


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as file:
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


def _select_offset_contract(
    *,
    index: str,
    side: str,
    signal_time: datetime,
    spot_close: float,
    selection: str,
    options_by_time: Mapping[
        tuple[str, str, str],
        list[dict[str, str]],
    ],
) -> tuple[dict[str, str], int] | None:
    quote_time = signal_time.replace(second=0, microsecond=0) - timedelta(minutes=1)
    quotes = options_by_time.get(
        (index, side, quote_time.strftime("%Y-%m-%d %H:%M:%S")),
        [],
    )
    candidates: list[dict[str, str]] = []
    for row in quotes:
        try:
            expiry = date.fromisoformat(row.get("expiry", "")[:10])
            premium = float(row.get("close") or 0)
            strike = float(row.get("strike") or 0)
        except (TypeError, ValueError):
            continue
        if expiry >= signal_time.date() and premium > 0 and strike > 0:
            candidates.append(row)
    if not candidates:
        return None

    nearest_expiry = min(
        date.fromisoformat(row["expiry"][:10])
        for row in candidates
    )
    eligible = [
        row for row in candidates
        if date.fromisoformat(row["expiry"][:10]) == nearest_expiry
    ]
    strikes = sorted({float(row["strike"]) for row in eligible})
    atm_position = min(
        range(len(strikes)),
        key=lambda item: (abs(strikes[item] - spot_close), strikes[item]),
    )

    strike_offsets = {
        "ATM": (0, "ATM"),
        "one_strike_ITM": (1, "ITM"),
        "two_strike_ITM": (2, "ITM"),
        "one_strike_OTM": (1, "OTM"),
        "two_strike_OTM": (2, "OTM"),
    }
    if selection not in strike_offsets:
        raise ValueError(f"Unknown strike selection: {selection}")
    distance, moneyness = strike_offsets[selection]
    if moneyness == "ATM":
        offset = 0
    else:
        itm_direction = -1 if side == "CE" else 1
        direction = itm_direction if moneyness == "ITM" else -itm_direction
        offset = direction * distance
    selected_index = atm_position + offset
    if selected_index < 0 or selected_index >= len(strikes):
        return None
    target_strike = strikes[selected_index]
    matching = [
        row for row in eligible
        if math.isclose(float(row["strike"]), target_strike, abs_tol=1e-8)
    ]
    if not matching:
        return None
    target_premium = spot_close * 0.01
    selected = min(
        matching,
        key=lambda row: (
            abs(float(row["close"]) - target_premium),
            row["symbol"],
        ),
    )
    return selected, offset


def _phase2_metrics(
    trades: Sequence[Mapping[str, object]],
) -> dict[str, object]:
    ordered = sorted(
        trades,
        key=lambda row: str(row.get("exit_timestamp", "")),
    )
    values = [float(row.get("net_pnl_inr") or 0) for row in ordered]
    winners = [value for value in values if value > 0]
    losers = [value for value in values if value < 0]
    gross_profit = sum(winners)
    gross_loss = abs(sum(losers))
    running = 0.0
    peak = 0.0
    max_drawdown = 0.0
    pnl_by_exit: dict[str, float] = defaultdict(float)
    for row in ordered:
        pnl_by_exit[str(row.get("exit_timestamp", ""))] += float(
            row.get("net_pnl_inr") or 0
        )
    for timestamp in sorted(pnl_by_exit):
        running += pnl_by_exit[timestamp]
        peak = max(peak, running)
        max_drawdown = max(max_drawdown, peak - running)

    consecutive = 0
    max_consecutive = 0
    for value in values:
        if value < 0:
            consecutive += 1
            max_consecutive = max(max_consecutive, consecutive)
        else:
            consecutive = 0

    mfe = [
        float(row["maximum_unrealized_profit_gross_inr"])
        for row in ordered
        if row.get("maximum_unrealized_profit_gross_inr") not in (None, "")
    ]
    mae = [
        float(row["maximum_unrealized_loss_gross_inr"])
        for row in ordered
        if row.get("maximum_unrealized_loss_gross_inr") not in (None, "")
    ]
    holds = [
        float(row["holding_minutes"])
        for row in ordered
        if row.get("holding_minutes") not in (None, "")
    ]
    return {
        "closed_trades": len(ordered),
        "wins": len(winners),
        "losses": len(losers),
        "net_pnl_inr": round(sum(values), 2),
        "win_rate_pct": round(100 * len(winners) / len(values), 2) if values else 0,
        "profit_factor": (
            round(gross_profit / gross_loss, 6)
            if gross_loss
            else (math.inf if gross_profit else 0.0)
        ),
        "expectancy_net_inr": round(statistics.mean(values), 2) if values else 0.0,
        "average_winner_net_inr": (
            round(statistics.mean(winners), 2) if winners else 0.0
        ),
        "average_loser_net_inr": (
            round(statistics.mean(losers), 2) if losers else 0.0
        ),
        "maximum_drawdown_net_inr": round(max_drawdown, 2),
        "average_mfe_gross_inr": round(statistics.mean(mfe), 2) if mfe else 0.0,
        "average_mae_gross_inr": round(statistics.mean(mae), 2) if mae else 0.0,
        "average_holding_minutes": (
            round(statistics.mean(holds), 2) if holds else 0.0
        ),
        "maximum_consecutive_losses": max_consecutive,
    }


def _with_index_side_groups(
    rows: Sequence[Mapping[str, str]],
) -> list[dict[str, object]]:
    grouped: dict[tuple[object, ...], list[Mapping[str, str]]] = defaultdict(list)
    keys = (
        "strategy",
        "parent_config_id",
        "variant_id",
        "slippage_scenario",
        "period",
    )
    for row in rows:
        for index in (str(row["index"]), "TOTAL"):
            for side in (str(row["side"]), "ALL"):
                grouped[tuple(row.get(key) for key in keys) + (index, side)].append(row)

    output: list[dict[str, object]] = []
    for group_key, group_rows in grouped.items():
        base = dict(zip(keys, group_key))
        base["index"], base["side"] = group_key[-2:]
        output.append({**base, **_phase2_metrics(group_rows)})
    return output


def _phase2_trade_concentration(
    rows: Sequence[Mapping[str, str]],
) -> list[dict[str, object]]:
    grouped: dict[tuple[object, ...], list[Mapping[str, str]]] = defaultdict(list)
    keys = (
        "strategy",
        "parent_config_id",
        "variant_id",
        "index",
        "side",
    )
    for row in rows:
        if (
            row.get("period") != "november_development"
            or row.get("slippage_scenario") != "slip_0_25_pct"
        ):
            continue
        for index in (str(row["index"]), "TOTAL"):
            for side in (str(row["side"]), "ALL"):
                grouped[tuple(row.get(key) for key in keys[:3]) + (index, side)].append(row)

    output: list[dict[str, object]] = []
    for group_key, group_rows in grouped.items():
        ordered = sorted(
            group_rows,
            key=lambda row: float(row.get("net_pnl_inr") or 0),
            reverse=True,
        )
        base = dict(zip(keys, group_key))
        for excluded_count in (1, 3, 5):
            top = [
                row for row in ordered
                if float(row.get("net_pnl_inr") or 0) > 0
            ][:excluded_count]
            remaining = [
                row for row in group_rows if row not in top
            ]
            metrics = _phase2_metrics(remaining)
            output.append({
                **base,
                "excluded_top_profitable_trades": excluded_count,
                "excluded_profit_inr": round(
                    sum(float(row.get("net_pnl_inr") or 0) for row in top),
                    2,
                ),
                "actual_trades_excluded": len(top),
                "remaining_closed_trades": metrics["closed_trades"],
                "remaining_net_pnl_inr": metrics["net_pnl_inr"],
                "remaining_profit_factor": metrics["profit_factor"],
                "remaining_win_rate_pct": metrics["win_rate_pct"],
                "remaining_expectancy_net_inr": metrics[
                    "expectancy_net_inr"
                ],
            })
    return output


def _phase2_reports() -> tuple[
    list[dict[str, str]],
    list[dict[str, str]],
    list[dict[str, object]],
    list[dict[str, object]],
    list[dict[str, object]],
    list[dict[str, object]],
    list[dict[str, object]],
]:
    summary_path = PHASE2_OUTPUT_DIR / "configuration_summary.csv"
    trades_path = PHASE2_OUTPUT_DIR / "trade_log.csv"
    ranking_path = PHASE2_OUTPUT_DIR / "selection_ranking_025.csv"
    coverage_path = PHASE2_OUTPUT_DIR / "coverage.csv"
    for path in (summary_path, trades_path, ranking_path, coverage_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required Phase 2 output not found: {path}")
    summary = _read_csv(summary_path)
    phase2_trades = _read_csv(trades_path)
    rankings = _read_csv(ranking_path)
    phase2_coverage = _read_csv(coverage_path)

    kingmaker_summary = [
        row for row in summary
        if row.get("strategy") == "strategy1kingmaker"
    ]
    kingmaker_trades = [
        row for row in phase2_trades
        if row.get("strategy") == "strategy1kingmaker"
    ]
    kingmaker_rankings = sorted(
        (
            row for row in rankings
            if row.get("strategy") == "strategy1kingmaker"
            and row.get("index") == "TOTAL"
        ),
        key=lambda row: float(row.get("average_rank") or math.inf),
    )
    top5: list[dict[str, object]] = []
    if kingmaker_rankings:
        cutoff = float(kingmaker_rankings[min(4, len(kingmaker_rankings) - 1)]["average_rank"])
        for rank, row in enumerate(kingmaker_rankings, 1):
            if float(row["average_rank"]) > cutoff:
                break
            matching = next(
                (
                    item for item in summary
                    if item.get("strategy") == "strategy1kingmaker"
                    and item.get("parent_config_id") == "rsi_55_45"
                    and item.get("variant_id") == row.get("variant_id")
                    and item.get("period") == "november_development"
                    and item.get("index") == "TOTAL"
                    and item.get("slippage_scenario") == "slip_0_25_pct"
                ),
                {},
            )
            top5.append({
                "position": rank,
                "average_rank": row["average_rank"],
                "variant_id": row["variant_id"],
                "parent_config_id": "rsi_55_45 (60/40 tied)",
                "net_pnl_inr": row["net_pnl_inr"],
                "maximum_drawdown_net_inr": row[
                    "maximum_drawdown_net_inr"
                ],
                "profit_factor": row["profit_factor"],
                "expectancy_net_inr": row["expectancy_net_inr"],
                "closed_trades": matching.get("closed_trades", ""),
                "win_rate_pct": matching.get("win_rate_pct", ""),
                "cutoff_tie_included": (
                    "yes" if float(row["average_rank"]) == cutoff else "no"
                ),
            })
    return (
        phase2_trades,
        phase2_coverage,
        kingmaker_summary,
        kingmaker_trades,
        top5,
        _with_index_side_groups(phase2_trades),
        _phase2_trade_concentration(phase2_trades),
    )


def _phase2_lead_parity(
    phase2_trades: Sequence[Mapping[str, str]],
    phase2_coverage: Sequence[Mapping[str, str]],
    phase3_summary: Sequence[Mapping[str, object]],
    phase3_trades: Sequence[Mapping[str, object]],
) -> list[dict[str, object]]:
    output: list[dict[str, object]] = []
    for phase3_row in phase3_summary:
        if (
            phase3_row.get("phase3_config_id") != "supertrend_ema20_50_ATM"
            or phase3_row.get("lots") != 2
            or phase3_row.get("slippage_scenario") != "slip_0"
            or phase3_row.get("side") != "ALL"
            or phase3_row.get("index") not in ("NIFTY", "SENSEX", "TOTAL")
        ):
            continue
        def in_group(row: Mapping[str, object]) -> bool:
            return (
                row.get("strategy") == "strategy2supertrend3bar"
                and row.get("parent_config_id")
                == "baseline_atr22_mult3_lb3_window0"
                and row.get("variant_id") == "filter_ema_15m_20_50"
                and row.get("slippage_scenario") == "slip_0"
                and row.get("period") == phase3_row.get("period")
                and str(row.get("lots")) == str(phase3_row.get("lots"))
                and (
                    phase3_row.get("index") == "TOTAL"
                    or row.get("index") == phase3_row.get("index")
                )
            )

        phase2_group = [row for row in phase2_trades if in_group(row)]
        phase3_group = [
            row for row in phase3_trades
            if row.get("phase3_config_id") == "supertrend_ema20_50_ATM"
            and row.get("slippage_scenario") == "slip_0"
            and str(row.get("lots")) == str(phase3_row.get("lots"))
            and row.get("period") == phase3_row.get("period")
            and (
                phase3_row.get("index") == "TOTAL"
                or row.get("index") == phase3_row.get("index")
            )
        ]

        def entry_key(row: Mapping[str, object]) -> tuple[object, ...]:
            return (
                row.get("index"),
                row.get("session_date"),
                row.get("side"),
                row.get("signal_timestamp"),
                row.get("entry_timestamp"),
            )

        phase2_by_key = {entry_key(row): row for row in phase2_group}
        phase3_by_key = {entry_key(row): row for row in phase3_group}
        shared_keys = phase2_by_key.keys() & phase3_by_key.keys()
        common_exit_matches = sum(
            phase2_by_key[key].get("exit_timestamp")
            == phase3_by_key[key].get("exit_timestamp")
            and phase2_by_key[key].get("exit_reason")
            == phase3_by_key[key].get("exit_reason")
            for key in shared_keys
        )
        same_contract_common_entries = sum(
            phase2_by_key[key].get("option_symbol")
            == phase3_by_key[key].get("option_symbol")
            for key in shared_keys
        )
        phase2_only = phase2_by_key.keys() - phase3_by_key.keys()
        phase3_only = phase3_by_key.keys() - phase2_by_key.keys()
        missing_selection_quotes = sum(
            int(row.get("missing_selection_quotes") or 0)
            for row in phase2_coverage
            if row.get("strategy") == "strategy2supertrend3bar"
            and row.get("parent_config_id")
            == "baseline_atr22_mult3_lb3_window0"
            and row.get("variant_id") == "filter_ema_15m_20_50"
            and row.get("slippage_scenario") == "slip_0"
            and row.get("period") == phase3_row.get("period")
            and row.get("lots", str(phase3_row.get("lots")))
            == str(phase3_row.get("lots"))
            and (
                phase3_row.get("index") == "TOTAL"
                or row.get("index") == phase3_row.get("index")
            )
        )
        signal_exit_parity = (
            not phase2_only
            and not phase3_only
            and common_exit_matches == len(shared_keys)
        )
        if signal_exit_parity and same_contract_common_entries == len(shared_keys):
            parity_status = "matched"
        elif (
            not phase2_only
            and len(phase3_only) <= missing_selection_quotes
            and common_exit_matches == len(shared_keys)
        ):
            parity_status = "phase3_extra_entries_with_phase2_quote_unavailable"
        elif signal_exit_parity:
            parity_status = "signals_and_exits_match_contracts_differ"
        else:
            parity_status = "signal_or_exit_mismatch"
        pnl_comparable = (
            signal_exit_parity
            and same_contract_common_entries == len(shared_keys)
        )
        output.append({
            "period": phase3_row["period"],
            "index": phase3_row["index"],
            "lots": phase3_row["lots"],
            "slippage_scenario": phase3_row["slippage_scenario"],
            "phase3_closed_trades": phase3_row["closed_trades"],
            "phase2_closed_trades": len(phase2_group),
            "phase3_net_pnl_inr": phase3_row["net_pnl_inr"],
            "phase2_net_pnl_inr": round(
                sum(float(row.get("net_pnl_inr") or 0) for row in phase2_group),
                2,
            ),
            "phase3_maximum_drawdown_inr": phase3_row[
                "maximum_drawdown_net_inr"
            ],
            "phase2_only_entries": len(phase2_only),
            "phase3_only_entries": len(phase3_only),
            "common_exit_matches": common_exit_matches,
            "same_contract_common_entries": same_contract_common_entries,
            "phase2_missing_selection_quotes": missing_selection_quotes,
            "pnl_comparable": "yes" if pnl_comparable else "no",
            "parity_status": parity_status,
        })
    return output


def _entry_variant(experiment: Experiment) -> p2.Variant:
    if experiment.filter_id == KINGMAKER_FILTER.variant_id:
        return KINGMAKER_FILTER
    if experiment.filter_id == SUPERTREND_FILTER.variant_id:
        return SUPERTREND_FILTER
    raise ValueError(f"Unknown entry filter: {experiment.filter_id}")


def _exit_reason(
    position: dict[str, object],
    stop_variant: p2.Variant,
    target_variant: p2.Variant,
    bar: Mapping[str, object],
    indicator: p2.IndicatorBar,
    direction: int | None,
    parent: Mapping[str, object],
) -> tuple[str | None, int]:
    stop_exit = (
        p2._check_price_exit(position, stop_variant, bar)
        if stop_variant.variant_id != "baseline"
        else None
    )
    target_exit = (
        p2._check_price_exit(position, target_variant, bar)
        if target_variant.variant_id != "baseline"
        else None
    )
    baseline = p2._underlying_exit_reason(
        parent,
        position,
        indicator,
        direction,
    )
    if stop_exit is not None and stop_exit[0] == "CUSTOM_STOP":
        return stop_exit
    if baseline is not None:
        return baseline, int(position["remaining_lots"])
    if target_exit is not None:
        return target_exit
    return None, int(position["remaining_lots"])


def _position_for_lots(
    *,
    data: ReplayData,
    experiment: Experiment,
    index: str,
    session_date: date,
    signal_time: datetime,
    side: str,
    selected: Mapping[str, str],
    fill: Mapping[str, str],
    spot_close: float,
    feature: Mapping[str, float | None],
    previous_bars: Sequence[Mapping[str, object]],
    slippage_rate: float,
    scenario_id: str,
    lot_count: int,
    strike_selection: str,
    strike_offset: int,
) -> dict[str, object]:
    parent = BASE_PARENTS[experiment.strategy]
    position = p2._new_position(
        data=data,
        parent=parent,
        index=index,
        session_date=session_date,
        signal_time=signal_time,
        side=side,
        selected=selected,
        fill=fill,
        spot_signal_close=spot_close,
        feature=feature,
        previous_bars=previous_bars,
        slippage_rate=slippage_rate,
        scenario_id=scenario_id,
        variant=experiment.stop_variant,
    )
    quantity = int(position["lot_size"]) * lot_count
    fee = p2._order_fee(
        index=index,
        price=float(position["option_entry"]),
        quantity=quantity,
        is_buy=True,
    )
    raw_entry = float(position["entry_option_raw"])
    position.update({
        "variant_id": experiment.config_id,
        "phase3_config_id": experiment.config_id,
        "filter_variant_id": experiment.filter_id,
        "stop_variant_id": experiment.stop_variant.variant_id,
        "target_variant_id": experiment.target_variant.variant_id,
        "strike_selection": strike_selection,
        "strike_offset_steps": strike_offset,
        "lots": lot_count,
        "initial_lots": lot_count,
        "initial_quantity": quantity,
        "remaining_lots": lot_count,
        "entry_slippage_inr": round(
            (float(position["option_entry"]) - raw_entry) * quantity,
            2,
        ),
        "entry_charges_inr": fee["total_charges_inr"],
        "entry_charge_breakdown": json.dumps(fee, sort_keys=True),
    })
    return position


def _mark_open_position(
    position: dict[str, object],
    *,
    data: ReplayData,
    session_date: date,
    session_complete: bool,
    period: str,
    slippage_rate: float,
) -> dict[str, object]:
    index = str(position["index"])
    symbol = str(position["option_symbol"])
    mark_bar = p2.last_option_bar(
        index=index,
        symbol=symbol,
        session_date=session_date,
        rows_by_symbol=data.rows_by_symbol,
    )
    if mark_bar is None:
        return {
            "phase3_config_id": position.get("phase3_config_id", ""),
            "strategy": position["strategy"],
            "index": index,
            "session_date": session_date.isoformat(),
            "lots": position["initial_lots"],
            "option_symbol": symbol,
            "status": "OPEN_POSITION_MISSING_MARK",
        }

    raw_mark = float(mark_bar["close"])
    mark_price = p2._slippage_price(raw_mark, slippage_rate, is_buy=False)
    remaining_lots = int(position["remaining_lots"])
    remaining_qty = int(position["lot_size"]) * remaining_lots
    open_gross = (
        mark_price - float(position["option_entry"])
    ) * remaining_qty
    initial_lots = int(position["initial_lots"])
    entry_charge_share = (
        float(position["entry_charges_inr"]) * remaining_lots / initial_lots
    )
    exit_fee = p2._order_fee(
        index=index,
        price=mark_price,
        quantity=remaining_qty,
        is_buy=False,
    )
    partial_gross = float(position["gross_realized_pnl_inr"])
    partial_net = (
        partial_gross
        - float(position["exit_charges_inr"])
        - float(position["entry_charges_inr"])
        * int(position["partial_lots_exited"])
        / initial_lots
    )
    return {
        **{
            key: value for key, value in position.items()
            if key not in ("exit_events", "pending_exit")
        },
        "period": period,
        "mark_timestamp": mark_bar["timestamp"],
        "option_mark_raw": raw_mark,
        "option_mark": mark_price,
        "remaining_quantity": remaining_qty,
        "realized_partial_net_pnl_inr": round(partial_net, 2),
        "open_mark_gross_unrealized_inr": round(open_gross, 2),
        "estimated_exit_charges_inr": exit_fee["total_charges_inr"],
        "open_mark_net_if_closed_inr": round(
            open_gross + partial_net
            - entry_charge_share
            - float(exit_fee["total_charges_inr"]),
            2,
        ),
        "status": (
            "UNREALIZED_PARTIAL_SESSION"
            if not session_complete
            else "EXIT_SIGNAL_WITHOUT_OPTION_CANDLE"
        ),
        "unfilled_exit_reason": position.get("unfilled_exit_reason", ""),
    }


def _run_experiment_session(
    *,
    data: ReplayData,
    market: p2.IndexMarket,
    experiment: Experiment,
    scenario_id: str,
    slippage_rate: float,
    lot_count: int,
    session_date: date,
    source_file: str,
    session_complete: bool,
) -> tuple[list[dict[str, object]], list[dict[str, object]], dict[str, object]]:
    parent = BASE_PARENTS[experiment.strategy]
    entry_variant = _entry_variant(experiment)
    coverage = p2._new_coverage(
        parent=parent,
        variant=entry_variant,
        scenario_id=scenario_id,
        index=market.index,
        session_date=session_date,
        session_complete=session_complete,
        source_file=source_file,
    )
    coverage.update({
        "variant_id": experiment.config_id,
        "phase3_config_id": experiment.config_id,
        "filter_variant_id": experiment.filter_id,
        "stop_variant_id": experiment.stop_variant.variant_id,
        "target_variant_id": experiment.target_variant.variant_id,
        "strike_selection": experiment.strike_selection,
        "lots": lot_count,
        "slippage_rate_pct_per_side": round(slippage_rate * 100, 4),
    })
    bars, indicators, directions = p2._session_rows(market, session_date)
    if not bars:
        coverage["status"] = "NO_COMPLETE_5M_BARS"
        return [], [], coverage

    trades: list[dict[str, object]] = []
    marks: list[dict[str, object]] = []
    active_setup: dict[str, object] = {"side": None, "flip_index": None}
    position: dict[str, object] | None = None
    skip_entry_at: datetime | None = None
    for local_index, bar in enumerate(bars):
        timestamp = datetime.fromisoformat(str(bar["timestamp"]))
        absolute_index = market.offsets_by_date[session_date] + local_index
        feature = p2.feature_for(market, absolute_index)
        indicator = indicators[local_index]
        direction = directions[local_index]
        did_exit = False

        if position is not None and position.get("pending_exit") is not None:
            pending = position["pending_exit"]
            fill_time = datetime.fromisoformat(str(pending["fill_timestamp"]))
            if fill_time <= timestamp:
                was_closed = p2._finish_exit(
                    position,
                    pending,
                    slippage_rate=slippage_rate,
                )
                did_exit = True
                position = p2._close_record_if_ready(
                    position,
                    closed=was_closed,
                    market=market,
                    data=data,
                    trades=trades,
                )
            else:
                continue

        if (
            position is not None
            and position.get("unfilled_exit_reason")
            and position.get("pending_exit") is None
        ):
            continue

        if position is not None and timestamp.time() >= EXIT_TIME:
            did_exit = True
            was_closed = p2._schedule_exit(
                position,
                data=data,
                trigger_time=datetime.combine(session_date, EXIT_TIME),
                reason="MANDATORY_15_20_SQUARE_OFF",
                lots_to_exit=int(position["remaining_lots"]),
                slippage_rate=slippage_rate,
                current_time=timestamp,
                coverage=coverage,
            )
            position = p2._close_record_if_ready(
                position,
                closed=was_closed,
                market=market,
                data=data,
                trades=trades,
            )
            if position is not None:
                continue

        if position is not None and not did_exit:
            reason, lots_to_exit = _exit_reason(
                position,
                experiment.stop_variant,
                experiment.target_variant,
                bar,
                indicator,
                direction,
                parent,
            )
            if reason is not None:
                was_closed = p2._schedule_exit(
                    position,
                    data=data,
                    trigger_time=timestamp,
                    reason=reason,
                    lots_to_exit=lots_to_exit,
                    slippage_rate=slippage_rate,
                    current_time=timestamp,
                    coverage=coverage,
                )
                did_exit = True
                position = p2._close_record_if_ready(
                    position,
                    closed=was_closed,
                    market=market,
                    data=data,
                    trades=trades,
                )

        if position is None and not did_exit:
            if skip_entry_at == timestamp:
                continue
            side, active_setup = p2._generate_entry(
                data=data,
                market=market,
                parent=parent,
                variant=entry_variant,
                session_date=session_date,
                timestamp=timestamp,
                local_index=local_index,
                absolute_index=absolute_index,
                bars=bars,
                directions=market.directions_by_parent[
                    "baseline_atr22_mult3_lb3_window0"
                ],
                active_setup=active_setup,
            )
            if side is not None:
                selection = _select_offset_contract(
                    index=market.index,
                    side=side,
                    signal_time=timestamp,
                    spot_close=float(bar["close"]),
                    selection=experiment.strike_selection,
                    options_by_time=data.options_by_time,
                )
                if selection is None:
                    coverage["missing_selection_quotes"] = (
                        int(coverage["missing_selection_quotes"]) + 1
                    )
                else:
                    selected, strike_offset = selection
                    fill = p2._entry_fill(
                        data=data,
                        index=market.index,
                        symbol=selected["symbol"],
                        signal_time=timestamp,
                    )
                    if fill is None:
                        coverage["missing_entry_option_bars"] = (
                            int(coverage["missing_entry_option_bars"]) + 1
                        )
                    else:
                        position = _position_for_lots(
                            data=data,
                            experiment=experiment,
                            index=market.index,
                            session_date=session_date,
                            signal_time=timestamp,
                            side=side,
                            selected=selected,
                            fill=fill,
                            spot_close=float(bar["close"]),
                            feature=feature,
                            previous_bars=bars[:local_index],
                            slippage_rate=slippage_rate,
                            scenario_id=scenario_id,
                            lot_count=lot_count,
                            strike_selection=experiment.strike_selection,
                            strike_offset=strike_offset,
                        )
                        if experiment.strategy == "strategy2supertrend3bar":
                            flip_index = active_setup.get("entry_flip_index")
                            if flip_index is not None:
                                position["flip_timestamp"] = bars[
                                    int(flip_index)
                                ]["timestamp"]
                                position["entry_window_offset"] = (
                                    local_index - int(flip_index)
                                )
                            active_setup["side"] = None
                            active_setup["flip_index"] = None
                            active_setup.pop("entry_flip_index", None)

        if position is not None and not did_exit:
            entry_time = datetime.fromisoformat(str(position["entry_timestamp"]))
            if entry_time < timestamp:
                p2._update_protective_state(
                    position,
                    experiment.stop_variant,
                    bar,
                    feature,
                )
        if did_exit:
            skip_entry_at = timestamp

    if position is not None:
        pending = position.get("pending_exit")
        if pending is not None:
            was_closed = p2._finish_exit(
                position,
                pending,
                slippage_rate=slippage_rate,
            )
            position = p2._close_record_if_ready(
                position,
                closed=was_closed,
                market=market,
                data=data,
                trades=trades,
            )
        if position is not None:
            if session_complete and not position.get("unfilled_exit_reason"):
                forced = p2._exit_fill(
                    data=data,
                    index=market.index,
                    symbol=str(position["option_symbol"]),
                    signal_time=datetime.combine(session_date, EXIT_TIME),
                )
                if forced is not None:
                    was_closed = p2._record_exit(
                        position,
                        forced,
                        "MANDATORY_15_20_SQUARE_OFF",
                        slippage_rate=slippage_rate,
                        lots_to_exit=int(position["remaining_lots"]),
                    )
                    position = p2._close_record_if_ready(
                        position,
                        closed=was_closed,
                        market=market,
                        data=data,
                        trades=trades,
                    )
                else:
                    coverage["missing_exit_option_bars"] = (
                        int(coverage["missing_exit_option_bars"]) + 1
                    )
                    coverage["unfilled_exit_reasons"] = (
                        str(coverage["unfilled_exit_reasons"])
                        + "MANDATORY_15_20_SQUARE_OFF;"
                    )
            if position is not None:
                marks.append(_mark_open_position(
                    position,
                    data=data,
                    session_date=session_date,
                    session_complete=session_complete,
                    period=p2._period_for(session_date.isoformat()),
                    slippage_rate=slippage_rate,
                ))

    for trade in trades:
        trade["period"] = p2._period_for(str(trade["session_date"]))
        trade["phase3_config_id"] = experiment.config_id
        trade["strike_selection"] = experiment.strike_selection
        trade["lots"] = lot_count
        trade["stop_variant_id"] = experiment.stop_variant.variant_id
        trade["target_variant_id"] = experiment.target_variant.variant_id
    return trades, marks, coverage


def _capital_peak(
    trades: Sequence[Mapping[str, object]],
    marks: Sequence[Mapping[str, object]],
) -> float:
    events: list[tuple[str, int, float]] = []
    for row in trades:
        capital = (
            float(row.get("option_entry") or 0)
            * int(row.get("initial_quantity") or 0)
            + float(row.get("entry_charges_inr") or 0)
        )
        events.append((str(row["entry_timestamp"]), 1, capital))
        events.append((str(row["exit_timestamp"]), 0, -capital))
    for row in marks:
        capital = (
            float(row.get("option_entry") or 0)
            * int(row.get("initial_quantity") or 0)
            + float(row.get("entry_charges_inr") or 0)
        )
        events.append((str(row["entry_timestamp"]), 1, capital))
        events.append((str(row["mark_timestamp"]), 0, -capital))
    deployed = 0.0
    peak = 0.0
    for _, _, change in sorted(events, key=lambda event: (event[0], event[1])):
        deployed += change
        peak = max(peak, deployed)
    return round(peak, 2)


def _phase3_metrics(
    trades: Sequence[Mapping[str, object]],
    marks: Sequence[Mapping[str, object]],
) -> dict[str, object]:
    metrics = _phase2_metrics(trades)
    ordered = sorted(
        trades,
        key=lambda row: str(row.get("exit_timestamp", "")),
    )
    metrics.update({
        "gross_pnl_inr": round(
            sum(float(row.get("gross_pnl_inr") or 0) for row in ordered),
            2,
        ),
        "total_charges_inr": round(
            sum(float(row.get("total_charges_inr") or 0) for row in ordered),
            2,
        ),
        "total_slippage_inr": round(
            sum(float(row.get("total_slippage_inr") or 0) for row in ordered),
            2,
        ),
        "average_mfe_points": round(
            statistics.mean(
                float(row.get("mfe_option_points") or 0)
                for row in ordered
            ),
            4,
        ) if ordered else 0.0,
        "average_mae_points": round(
            statistics.mean(
                float(row.get("mae_option_points") or 0)
                for row in ordered
            ),
            4,
        ) if ordered else 0.0,
        "open_positions": len(marks),
        "open_mark_gross_unrealized_inr": round(
            sum(
                float(row.get("open_mark_gross_unrealized_inr") or 0)
                for row in marks
            ),
            2,
        ),
        "open_mark_net_if_closed_inr": round(
            sum(
                float(row.get("open_mark_net_if_closed_inr") or 0)
                for row in marks
            ),
            2,
        ),
        "peak_capital_deployed_inr": _capital_peak(trades, marks),
    })
    return metrics


def _phase3_summary(
    trades: Sequence[Mapping[str, object]],
    marks: Sequence[Mapping[str, object]],
    coverage: Sequence[Mapping[str, object]],
) -> list[dict[str, object]]:
    config_keys = (
        "phase3_config_id",
        "strategy",
        "parent_config_id",
        "filter_variant_id",
        "stop_variant_id",
        "target_variant_id",
        "strike_selection",
        "lots",
        "slippage_scenario",
        "slippage_rate_pct_per_side",
        "period",
    )
    coverage_groups: dict[tuple[object, ...], list[Mapping[str, object]]] = defaultdict(list)
    trade_groups: dict[tuple[object, ...], list[Mapping[str, object]]] = defaultdict(list)
    mark_groups: dict[tuple[object, ...], list[Mapping[str, object]]] = defaultdict(list)
    for row in coverage:
        coverage_groups[tuple(row.get(key) for key in config_keys)].append(row)
    for row in trades:
        trade_groups[tuple(row.get(key) for key in config_keys)].append(row)
    for row in marks:
        mark_groups[tuple(row.get(key) for key in config_keys)].append(row)

    output: list[dict[str, object]] = []
    for config_key, cover_rows in coverage_groups.items():
        group_trades = trade_groups.get(config_key, [])
        group_marks = mark_groups.get(config_key, [])
        base = dict(zip(config_keys, config_key))
        for index in ("NIFTY", "SENSEX", "TOTAL"):
            index_trades = [
                row for row in group_trades
                if index == "TOTAL" or row.get("index") == index
            ]
            index_marks = [
                row for row in group_marks
                if index == "TOTAL" or row.get("index") == index
            ]
            index_coverage = [
                row for row in cover_rows
                if index == "TOTAL" or row.get("index") == index
            ]
            for side in ("CE", "PE", "ALL"):
                selected_trades = [
                    row for row in index_trades
                    if side == "ALL" or row.get("side") == side
                ]
                selected_marks = [
                    row for row in index_marks
                    if side == "ALL" or row.get("side") == side
                ]
                dates = {str(row["session_date"]) for row in index_coverage}
                complete_dates = {
                    str(row["session_date"])
                    for row in index_coverage
                    if row["session_complete"] == "yes"
                }
                output.append({
                    **base,
                    "index": index,
                    "side": side,
                    "sessions_with_bars": len(dates),
                    "complete_sessions": len(complete_dates),
                    "partial_sessions": len(dates - complete_dates),
                    "missing_selection_quotes": sum(
                        int(row["missing_selection_quotes"])
                        for row in index_coverage
                    ),
                    "missing_entry_option_bars": sum(
                        int(row["missing_entry_option_bars"])
                        for row in index_coverage
                    ),
                    "missing_exit_option_bars": sum(
                        int(row["missing_exit_option_bars"])
                        for row in index_coverage
                    ),
                    **_phase3_metrics(selected_trades, selected_marks),
                })
    return output


def _phase3_concentration(
    trades: Sequence[Mapping[str, object]],
) -> list[dict[str, object]]:
    grouped: dict[tuple[object, ...], list[Mapping[str, object]]] = defaultdict(list)
    keys = (
        "phase3_config_id",
        "strategy",
        "strike_selection",
        "lots",
        "slippage_scenario",
        "index",
        "side",
    )
    for row in trades:
        if (
            row.get("period") != "november_development"
            or row.get("slippage_scenario") != "slip_0_25_pct"
        ):
            continue
        for index in (str(row["index"]), "TOTAL"):
            for side in (str(row["side"]), "ALL"):
                grouped[(
                    row.get("phase3_config_id"),
                    row.get("strategy"),
                    row.get("strike_selection"),
                    row.get("lots"),
                    row.get("slippage_scenario"),
                    index,
                    side,
                )].append(row)

    output: list[dict[str, object]] = []
    for group_key, rows in grouped.items():
        ordered = sorted(
            rows,
            key=lambda row: float(row.get("net_pnl_inr") or 0),
            reverse=True,
        )
        base = dict(zip(keys, group_key))
        for excluded_count in (1, 3, 5):
            top = [
                row for row in ordered
                if float(row.get("net_pnl_inr") or 0) > 0
            ][:excluded_count]
            remaining = [row for row in rows if row not in top]
            metrics = _phase2_metrics(remaining)
            output.append({
                **base,
                "excluded_top_profitable_trades": excluded_count,
                "actual_trades_excluded": len(top),
                "excluded_profit_inr": round(
                    sum(float(row.get("net_pnl_inr") or 0) for row in top),
                    2,
                ),
                "remaining_closed_trades": metrics["closed_trades"],
                "remaining_net_pnl_inr": metrics["net_pnl_inr"],
                "remaining_profit_factor": metrics["profit_factor"],
                "remaining_win_rate_pct": metrics["win_rate_pct"],
                "remaining_expectancy_net_inr": metrics[
                    "expectancy_net_inr"
                ],
            })
    return output


def _portfolio_lanes() -> list[dict[str, object]]:
    lanes: list[dict[str, object]] = []
    for strategy in ("strategy2supertrend3bar", "strategy1kingmaker"):
        parent = BASE_PARENTS[strategy]
        filter_variant = (
            SUPERTREND_FILTER
            if strategy == "strategy2supertrend3bar"
            else KINGMAKER_FILTER
        )
        for index in ("NIFTY", "SENSEX"):
            lanes.append({
                "strategy": strategy,
                "parent": parent,
                "filter": filter_variant,
                "index": index,
                "priority": (
                    0 if strategy == "strategy2supertrend3bar" else 1,
                    0 if index == "NIFTY" else 1,
                ),
            })
    return lanes


def _run_portfolio_session(
    *,
    data: ReplayData,
    markets: Mapping[str, p2.IndexMarket],
    scenario_id: str,
    slippage_rate: float,
    lot_count: int,
    session_date: date,
    source_file: str,
    session_complete: bool,
) -> tuple[
    list[dict[str, object]],
    list[dict[str, object]],
    list[dict[str, object]],
    list[dict[str, object]],
]:
    config_id = "portfolio_kingmaker_adx25_plus_supertrend_ema20_50"
    period = p2._period_for(session_date.isoformat())
    lanes = _portfolio_lanes()
    contexts: dict[str, dict[datetime, tuple[int, dict[str, object], p2.IndicatorBar, int | None]]] = {}
    timestamps: set[datetime] = set()
    coverage_rows: list[dict[str, object]] = []
    for index, market in markets.items():
        bars, indicators, directions = p2._session_rows(market, session_date)
        context: dict[
            datetime,
            tuple[int, dict[str, object], p2.IndicatorBar, int | None],
        ] = {}
        for local_index, bar in enumerate(bars):
            timestamp = datetime.fromisoformat(str(bar["timestamp"]))
            context[timestamp] = (
                local_index,
                bar,
                indicators[local_index],
                directions[local_index],
            )
            timestamps.add(timestamp)
        contexts[index] = context
        coverage_rows.append({
            "phase3_config_id": config_id,
            "strategy": "combined_kingmaker_supertrend",
            "parent_config_id": "kingmaker_adx25+supertrend_ema20_50",
            "variant_id": config_id,
            "strike_selection": "ATM",
            "lots": lot_count,
            "slippage_scenario": scenario_id,
            "slippage_rate_pct_per_side": round(slippage_rate * 100, 4),
            "index": index,
            "session_date": session_date.isoformat(),
            "period": period,
            "source_file": source_file,
            "session_complete": "yes" if session_complete else "no",
            "missing_selection_quotes": 0,
            "missing_entry_option_bars": 0,
            "missing_exit_option_bars": 0,
            "unfilled_exit_reasons": "",
            "status": "READY" if bars else "NO_COMPLETE_5M_BARS",
        })

    if not timestamps:
        return [], [], [], coverage_rows

    active_setups = {
        (str(lane["strategy"]), str(lane["index"])): {
            "side": None,
            "flip_index": None,
        }
        for lane in lanes
    }
    position: dict[str, object] | None = None
    trades: list[dict[str, object]] = []
    marks: list[dict[str, object]] = []
    suppressed: list[dict[str, object]] = []
    skip_entry_at: datetime | None = None

    for timestamp in sorted(timestamps):
        did_exit = False
        pending_waiting = False
        if position is not None and position.get("pending_exit") is not None:
            pending = position["pending_exit"]
            fill_time = datetime.fromisoformat(str(pending["fill_timestamp"]))
            if fill_time <= timestamp:
                was_closed = p2._finish_exit(
                    position,
                    pending,
                    slippage_rate=slippage_rate,
                )
                did_exit = True
                position = p2._close_record_if_ready(
                    position,
                    closed=was_closed,
                    market=markets[str(position["index"])],
                    data=data,
                    trades=trades,
                )
            else:
                pending_waiting = True

        if (
            position is not None
            and position.get("unfilled_exit_reason")
            and position.get("pending_exit") is None
        ):
            continue

        if position is not None and not did_exit and not pending_waiting:
            index = str(position["index"])
            index_context = contexts[index].get(timestamp)
            if index_context is not None:
                local_index, bar, indicator, direction = index_context
                reason: str | None = None
                if timestamp.time() >= EXIT_TIME:
                    was_closed = p2._schedule_exit(
                        position,
                        data=data,
                        trigger_time=datetime.combine(session_date, EXIT_TIME),
                        reason="MANDATORY_15_20_SQUARE_OFF",
                        lots_to_exit=int(position["remaining_lots"]),
                        slippage_rate=slippage_rate,
                        current_time=timestamp,
                        coverage=next(
                            row for row in coverage_rows
                            if row["index"] == index
                        ),
                    )
                else:
                    reason, lots_to_exit = _exit_reason(
                        position,
                        BASELINE_EXIT,
                        BASELINE_EXIT,
                        bar,
                        indicator,
                        direction,
                        BASE_PARENTS[str(position["strategy"])],
                    )
                    was_closed = False
                    if reason is not None:
                        was_closed = p2._schedule_exit(
                            position,
                            data=data,
                            trigger_time=timestamp,
                            reason=reason,
                            lots_to_exit=lots_to_exit,
                            slippage_rate=slippage_rate,
                            current_time=timestamp,
                            coverage=next(
                                row for row in coverage_rows
                                if row["index"] == index
                            ),
                        )
                if timestamp.time() >= EXIT_TIME or reason is not None:
                    did_exit = True
                    position = p2._close_record_if_ready(
                        position,
                        closed=was_closed,
                        market=markets[index],
                        data=data,
                        trades=trades,
                    )

        candidates: list[dict[str, object]] = []
        for lane in lanes:
            strategy = str(lane["strategy"])
            index = str(lane["index"])
            lane_key = (strategy, index)
            if (
                position is not None
                and strategy == position["strategy"]
                and index == position["index"]
            ):
                continue
            index_context = contexts[index].get(timestamp)
            if index_context is None:
                continue
            local_index, bar, _, _ = index_context
            market = markets[index]
            absolute_index = market.offsets_by_date[session_date] + local_index
            side, state = p2._generate_entry(
                data=data,
                market=market,
                parent=lane["parent"],
                variant=lane["filter"],
                session_date=session_date,
                timestamp=timestamp,
                local_index=local_index,
                absolute_index=absolute_index,
                bars=market.bars_by_date[session_date],
                directions=market.directions_by_parent[
                    "baseline_atr22_mult3_lb3_window0"
                ],
                active_setup=active_setups[lane_key],
            )
            active_setups[lane_key] = state
            if side is not None:
                candidates.append({
                    **lane,
                    "side": side,
                    "bar": bar,
                    "timestamp": timestamp,
                    "local_index": local_index,
                    "absolute_index": absolute_index,
                })

        if position is not None:
            for candidate in candidates:
                same_direction = (
                    candidate["side"] == position["side"]
                )
                suppressed.append({
                    "portfolio_config_id": config_id,
                    "session_date": session_date.isoformat(),
                    "signal_timestamp": timestamp.isoformat(sep=" "),
                    "strategy": candidate["strategy"],
                    "index": candidate["index"],
                    "side": candidate["side"],
                    "active_strategy": position["strategy"],
                    "active_index": position["index"],
                    "active_side": position["side"],
                    "reason": (
                        "DUPLICATE_DIRECTIONAL_EXPOSURE"
                        if same_direction
                        else "GLOBAL_SINGLE_POSITION_OCCUPIED"
                    ),
                })
            continue

        if did_exit or skip_entry_at == timestamp:
            for candidate in candidates:
                suppressed.append({
                    "portfolio_config_id": config_id,
                    "session_date": session_date.isoformat(),
                    "signal_timestamp": timestamp.isoformat(sep=" "),
                    "strategy": candidate["strategy"],
                    "index": candidate["index"],
                    "side": candidate["side"],
                    "active_strategy": "",
                    "active_index": "",
                    "active_side": "",
                    "reason": "EXIT_BAR_NO_REENTRY",
                })
            skip_entry_at = timestamp
            continue

        candidates.sort(key=lambda candidate: candidate["priority"])
        accepted = False
        for candidate_index, candidate in enumerate(candidates):
            market = markets[str(candidate["index"])]
            bar = candidate["bar"]
            selected = _select_offset_contract(
                index=str(candidate["index"]),
                side=str(candidate["side"]),
                signal_time=timestamp,
                spot_close=float(bar["close"]),
                selection="ATM",
                options_by_time=data.options_by_time,
            )
            if selected is None:
                coverage_row = next(
                    row for row in coverage_rows
                    if row["index"] == candidate["index"]
                )
                coverage_row["missing_selection_quotes"] += 1
                suppressed.append({
                    "portfolio_config_id": config_id,
                    "session_date": session_date.isoformat(),
                    "signal_timestamp": timestamp.isoformat(sep=" "),
                    "strategy": candidate["strategy"],
                    "index": candidate["index"],
                    "side": candidate["side"],
                    "active_strategy": "",
                    "active_index": "",
                    "active_side": "",
                    "reason": "MISSING_ATM_OPTION_QUOTE",
                })
                continue
            selected_contract, strike_offset = selected
            fill = p2._entry_fill(
                data=data,
                index=str(candidate["index"]),
                symbol=selected_contract["symbol"],
                signal_time=timestamp,
            )
            if fill is None:
                coverage_row = next(
                    row for row in coverage_rows
                    if row["index"] == candidate["index"]
                )
                coverage_row["missing_entry_option_bars"] += 1
                suppressed.append({
                    "portfolio_config_id": config_id,
                    "session_date": session_date.isoformat(),
                    "signal_timestamp": timestamp.isoformat(sep=" "),
                    "strategy": candidate["strategy"],
                    "index": candidate["index"],
                    "side": candidate["side"],
                    "active_strategy": "",
                    "active_index": "",
                    "active_side": "",
                    "reason": "MISSING_ENTRY_OPTION_BAR",
                })
                continue

            experiment = Experiment(
                config_id=config_id,
                strategy=str(candidate["strategy"]),
                parent_config_id=str(
                    candidate["parent"]["parent_config_id"]
                ),
                filter_id=str(candidate["filter"].variant_id),
                strike_selection="ATM",
            )
            position = _position_for_lots(
                data=data,
                experiment=experiment,
                index=str(candidate["index"]),
                session_date=session_date,
                signal_time=timestamp,
                side=str(candidate["side"]),
                selected=selected_contract,
                fill=fill,
                spot_close=float(bar["close"]),
                feature=p2.feature_for(market, int(candidate["absolute_index"])),
                previous_bars=market.bars_by_date[session_date][
                    :int(candidate["local_index"])
                ],
                slippage_rate=slippage_rate,
                scenario_id=scenario_id,
                lot_count=lot_count,
                strike_selection="ATM",
                strike_offset=strike_offset,
            )
            position["variant_id"] = config_id
            position["portfolio_config_id"] = config_id
            if candidate["strategy"] == "strategy2supertrend3bar":
                setup = active_setups[(
                    str(candidate["strategy"]),
                    str(candidate["index"]),
                )]
                flip_index = setup.get("entry_flip_index")
                if flip_index is not None:
                    position["flip_timestamp"] = market.bars_by_date[
                        session_date
                    ][int(flip_index)]["timestamp"]
                    position["entry_window_offset"] = (
                        int(candidate["local_index"]) - int(flip_index)
                    )
                setup["side"] = None
                setup["flip_index"] = None
                setup.pop("entry_flip_index", None)
            accepted = True
            for rejected in candidates[candidate_index + 1:]:
                suppressed.append({
                    "portfolio_config_id": config_id,
                    "session_date": session_date.isoformat(),
                    "signal_timestamp": timestamp.isoformat(sep=" "),
                    "strategy": rejected["strategy"],
                    "index": rejected["index"],
                    "side": rejected["side"],
                    "active_strategy": candidate["strategy"],
                    "active_index": candidate["index"],
                    "active_side": candidate["side"],
                    "reason": "SIMULTANEOUS_SIGNAL_PRIORITY",
                })
            break
        if not accepted:
            continue

    if position is not None:
        pending = position.get("pending_exit")
        if pending is not None:
            was_closed = p2._finish_exit(
                position,
                pending,
                slippage_rate=slippage_rate,
            )
            position = p2._close_record_if_ready(
                position,
                closed=was_closed,
                market=markets[str(position["index"])],
                data=data,
                trades=trades,
            )
        if position is not None:
            if session_complete and not position.get("unfilled_exit_reason"):
                forced = p2._exit_fill(
                    data=data,
                    index=str(position["index"]),
                    symbol=str(position["option_symbol"]),
                    signal_time=datetime.combine(session_date, EXIT_TIME),
                )
                if forced is not None:
                    was_closed = p2._record_exit(
                        position,
                        forced,
                        "MANDATORY_15_20_SQUARE_OFF",
                        slippage_rate=slippage_rate,
                        lots_to_exit=int(position["remaining_lots"]),
                    )
                    position = p2._close_record_if_ready(
                        position,
                        closed=was_closed,
                        market=markets[str(position["index"])],
                        data=data,
                        trades=trades,
                    )
                else:
                    coverage_row = next(
                        row for row in coverage_rows
                        if row["index"] == position["index"]
                    )
                    coverage_row["missing_exit_option_bars"] += 1
                    coverage_row["unfilled_exit_reasons"] += (
                        "MANDATORY_15_20_SQUARE_OFF;"
                    )
            if position is not None:
                marks.append(_mark_open_position(
                    position,
                    data=data,
                    session_date=session_date,
                    session_complete=session_complete,
                    period=period,
                    slippage_rate=slippage_rate,
                ))

    for trade in trades:
        trade["entry_strategy"] = trade["strategy"]
        trade["strategy"] = "combined_kingmaker_supertrend"
        trade["period"] = period
        trade["phase3_config_id"] = config_id
        trade["portfolio_config_id"] = config_id
        trade["parent_config_id"] = "kingmaker_adx25+supertrend_ema20_50"
        trade["filter_variant_id"] = "combined_leading_filters"
        trade["stop_variant_id"] = "baseline"
        trade["target_variant_id"] = "baseline"
        trade["strike_selection"] = "ATM"
        trade["lots"] = lot_count
    for mark in marks:
        mark["entry_strategy"] = mark["strategy"]
        mark["strategy"] = "combined_kingmaker_supertrend"
        mark["portfolio_config_id"] = config_id
        mark["parent_config_id"] = "kingmaker_adx25+supertrend_ema20_50"
        mark["filter_variant_id"] = "combined_leading_filters"
        mark["stop_variant_id"] = "baseline"
        mark["target_variant_id"] = "baseline"
        mark["strike_selection"] = "ATM"
        mark["lots"] = lot_count
    for row in coverage_rows:
        row["strategy"] = "combined_kingmaker_supertrend"
        row["parent_config_id"] = "kingmaker_adx25+supertrend_ema20_50"
        row["filter_variant_id"] = "combined_leading_filters"
        row["stop_variant_id"] = "baseline"
        row["target_variant_id"] = "baseline"
    return trades, marks, suppressed, coverage_rows


def _suppression_summary(
    rows: Sequence[Mapping[str, object]],
) -> list[dict[str, object]]:
    grouped: dict[tuple[object, ...], int] = defaultdict(int)
    for row in rows:
        key = (
            row.get("reason"),
            row.get("strategy"),
            row.get("index"),
            row.get("side"),
        )
        grouped[key] += 1
    return [
        {
            "reason": key[0],
            "candidate_strategy": key[1],
            "index": key[2],
            "side": key[3],
            "suppressed_signal_count": count,
        }
        for key, count in sorted(grouped.items(), key=lambda item: repr(item[0]))
    ]


def _candidate_freeze(
    kingmaker_top5: Sequence[Mapping[str, object]],
) -> list[dict[str, object]]:
    rows = [
        {
            "candidate_id": "kingmaker_adx25",
            "strategy": "strategy1kingmaker",
            "parameters": (
                "RSI 55/45 (60/40 is tied); ADX(14)>25; existing "
                "SuperTrend/R1/S1/Bollinger rules; nearest expiry; ATM."
            ),
            "selection_evidence": "Phase 2 November development, 0.25% average-rank leader.",
            "status": "frozen_for_future_fresh_validation",
        },
        {
            "candidate_id": "supertrend_ema20_50",
            "strategy": "strategy2supertrend3bar",
            "parameters": (
                "SuperTrend ATR 22, multiplier 3; 3-bar close breakout; "
                "flip-window 0 (flip candle only); 15-minute EMA 20/50 "
                "directional confirmation; ATM; baseline SuperTrend exit."
            ),
            "selection_evidence": "Phase 2 November development, highest combined average-rank candidate.",
            "status": "frozen_for_future_fresh_validation",
        },
        {
            "candidate_id": "supertrend_ema20_50_atr_stop_2_0",
            "strategy": "strategy2supertrend3bar",
            "parameters": (
                "Leading EMA candidate plus 2.0 x underlying 5-minute "
                "ATR(14) stop; stop checked on completed bars."
            ),
            "selection_evidence": "Best explicit stop variant by Phase 2 combined average rank.",
            "status": "frozen_for_future_fresh_validation",
        },
        {
            "candidate_id": "supertrend_ema20_50_target_2_0R",
            "strategy": "strategy2supertrend3bar",
            "parameters": (
                "Leading EMA candidate plus 2.0R fixed underlying target; "
                "1R is entry-time 5-minute ATR(14)."
            ),
            "selection_evidence": "Best fixed-target variant by Phase 2 combined average rank.",
            "status": "frozen_for_future_fresh_validation",
        },
        {
            "candidate_id": "supertrend_ema20_50_atr2_and_target2R",
            "strategy": "strategy2supertrend3bar",
            "parameters": (
                "Leading EMA candidate with 2.0 x ATR stop and 2.0R target; "
                "stop is assumed first if both are crossed in one bar."
            ),
            "selection_evidence": "Controlled combined-exit candidate; not independently ranked in Phase 2.",
            "status": "frozen_for_future_fresh_validation",
        },
        {
            "candidate_id": "combined_single_position_portfolio",
            "strategy": "combined_kingmaker_supertrend",
            "parameters": (
                "Kingmaker ADX25 and leading SuperTrend EMA candidate; ATM; "
                "one shared position across both indices; simultaneous "
                "signal priority: SuperTrend, then Kingmaker, then NIFTY."
            ),
            "selection_evidence": "User-approved deterministic arbitration; development candidate only.",
            "status": "frozen_for_future_fresh_validation",
        },
    ]
    for row in kingmaker_top5:
        if row["variant_id"] == "filter_adx_25":
            rows[0]["selection_evidence"] += (
                f" Top Kingmaker configuration: average rank "
                f"{row['average_rank']}."
            )
            break
    rows.append({
        "candidate_id": "strike_moneyness_sweep",
        "strategy": "both_selected_strategies",
        "parameters": "; ".join(STRIKE_CHOICES),
        "selection_evidence": (
            "All five offsets evaluated on development data; no strike "
            "category is declared validated."
        ),
        "status": "development_sweep_frozen_before_fresh_validation",
    })
    return rows


def run_phase3(
    *,
    candle_dir: Path = DEFAULT_CANDLE_DIR,
    output_dir: Path | None = None,
    instrument_master: Path = DEFAULT_INSTRUMENT_MASTER,
    start_date: date = DEFAULT_START_DATE,
    end_date: date = DEFAULT_END_DATE,
) -> dict[str, Path]:
    data = load_replay_data(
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
    all_trades: list[dict[str, object]] = []
    all_marks: list[dict[str, object]] = []
    all_coverage: list[dict[str, object]] = []

    for experiment in EXPERIMENTS:
        for lot_count in LOTS_TO_TEST:
            for scenario_id, slippage_rate in p2.SLIPPAGE_SCENARIOS:
                for index in ("NIFTY", "SENSEX"):
                    for session_date in sorted(sources):
                        source_file, complete = sources[session_date]
                        trades, marks, coverage = _run_experiment_session(
                            data=data,
                            market=markets[index],
                            experiment=experiment,
                            scenario_id=scenario_id,
                            slippage_rate=slippage_rate,
                            lot_count=lot_count,
                            session_date=session_date,
                            source_file=source_file,
                            session_complete=complete,
                        )
                        all_trades.extend(trades)
                        all_marks.extend(marks)
                        all_coverage.append(coverage)

    portfolio_trades: list[dict[str, object]] = []
    portfolio_marks: list[dict[str, object]] = []
    suppressed_signals: list[dict[str, object]] = []
    portfolio_coverage: list[dict[str, object]] = []
    for lot_count in LOTS_TO_TEST:
        for scenario_id, slippage_rate in p2.SLIPPAGE_SCENARIOS:
            for session_date in sorted(sources):
                source_file, complete = sources[session_date]
                trades, marks, suppressed, coverage_rows = (
                    _run_portfolio_session(
                        data=data,
                        markets=markets,
                        scenario_id=scenario_id,
                        slippage_rate=slippage_rate,
                        lot_count=lot_count,
                        session_date=session_date,
                        source_file=source_file,
                        session_complete=complete,
                    )
                )
                portfolio_trades.extend(trades)
                portfolio_marks.extend(marks)
                suppressed_signals.extend(suppressed)
                portfolio_coverage.extend(coverage_rows)
    all_coverage.extend(portfolio_coverage)

    (
        phase2_trades,
        phase2_coverage,
        phase2_kingmaker_summary,
        phase2_kingmaker_trades,
        phase2_top5,
        phase2_diagnostics,
        phase2_concentration,
    ) = _phase2_reports()
    phase3_summary = _phase3_summary(all_trades, all_marks, all_coverage)
    parity = _phase2_lead_parity(
        phase2_trades,
        phase2_coverage,
        phase3_summary,
        all_trades,
    )
    portfolio_summary = [
        row for row in _phase3_summary(
            portfolio_trades,
            portfolio_marks,
            portfolio_coverage,
        )
        if row["phase3_config_id"]
        == "portfolio_kingmaker_adx25_plus_supertrend_ema20_50"
    ]
    concentration = _phase3_concentration(all_trades)

    workspace = Path(__file__).resolve().parents[1]
    output_dir = output_dir or workspace / "data" / "phase3_strategy_diagnostics"
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "phase2_kingmaker_summary": output_dir / "phase2_kingmaker_complete_summary.csv",
        "phase2_kingmaker_trades": output_dir / "phase2_kingmaker_trade_log.csv",
        "phase2_kingmaker_top5": output_dir / "phase2_kingmaker_top5.csv",
        "phase2_side_diagnostics": output_dir / "phase2_trade_diagnostics.csv",
        "phase2_concentration": output_dir / "phase2_trade_concentration.csv",
        "phase3_summary": output_dir / "phase3_configuration_summary.csv",
        "phase2_phase3_parity": output_dir / "phase2_phase3_lead_parity.csv",
        "phase3_trades": output_dir / "phase3_trade_log.csv",
        "phase3_concentration": output_dir / "phase3_concentration_robustness.csv",
        "phase3_portfolio_summary": output_dir / "phase3_portfolio_summary.csv",
        "phase3_portfolio_trades": output_dir / "phase3_portfolio_trade_log.csv",
        "portfolio_suppressed": output_dir / "portfolio_suppressed_signals.csv",
        "portfolio_suppression_summary": output_dir / "portfolio_suppression_summary.csv",
        "open_marks": output_dir / "open_marks.csv",
        "coverage": output_dir / "coverage.csv",
        "candidate_freeze": output_dir / "candidate_freeze.csv",
        "assumptions": output_dir / "assumptions.csv",
        "validation_status": output_dir / "validation_status.csv",
    }
    _write_csv(paths["phase2_kingmaker_summary"], phase2_kingmaker_summary)
    _write_csv(paths["phase2_kingmaker_trades"], phase2_kingmaker_trades)
    _write_csv(paths["phase2_kingmaker_top5"], phase2_top5)
    _write_csv(paths["phase2_side_diagnostics"], phase2_diagnostics)
    _write_csv(paths["phase2_concentration"], phase2_concentration)
    _write_csv(paths["phase3_summary"], phase3_summary)
    _write_csv(
        paths["phase2_phase3_parity"],
        parity,
        (
            "period",
            "index",
            "lots",
            "slippage_scenario",
            "phase3_closed_trades",
            "phase2_closed_trades",
            "phase3_net_pnl_inr",
            "phase2_net_pnl_inr",
            "phase3_maximum_drawdown_inr",
            "phase2_only_entries",
            "phase3_only_entries",
            "common_exit_matches",
            "same_contract_common_entries",
            "phase2_missing_selection_quotes",
            "pnl_comparable",
            "parity_status",
        ),
    )
    _write_csv(
        paths["phase3_trades"],
        all_trades,
        (
            "phase3_config_id",
            "strategy",
            "index",
            "session_date",
            "side",
            "strike_selection",
            "lots",
            "signal_timestamp",
            "entry_timestamp",
            "exit_timestamp",
            "exit_reason",
            "net_pnl_inr",
        ),
    )
    _write_csv(
        paths["phase3_concentration"],
        concentration,
        (
            "phase3_config_id",
            "strategy",
            "strike_selection",
            "lots",
            "slippage_scenario",
            "index",
            "side",
            "excluded_top_profitable_trades",
            "remaining_net_pnl_inr",
        ),
    )
    _write_csv(paths["phase3_portfolio_summary"], portfolio_summary)
    _write_csv(
        paths["phase3_portfolio_trades"],
        portfolio_trades,
        (
            "portfolio_config_id",
            "entry_strategy",
            "index",
            "session_date",
            "side",
            "lots",
            "entry_timestamp",
            "exit_timestamp",
            "exit_reason",
            "net_pnl_inr",
        ),
    )
    _write_csv(
        paths["portfolio_suppressed"],
        suppressed_signals,
        (
            "portfolio_config_id",
            "session_date",
            "signal_timestamp",
            "strategy",
            "index",
            "side",
            "active_strategy",
            "active_index",
            "active_side",
            "reason",
        ),
    )
    _write_csv(
        paths["portfolio_suppression_summary"],
        _suppression_summary(suppressed_signals),
        ("reason", "candidate_strategy", "index", "side", "suppressed_signal_count"),
    )
    _write_csv(
        paths["open_marks"],
        all_marks + portfolio_marks,
        (
            "phase3_config_id",
            "strategy",
            "index",
            "session_date",
            "side",
            "strike_selection",
            "lots",
            "status",
            "open_mark_gross_unrealized_inr",
            "open_mark_net_if_closed_inr",
        ),
    )
    _write_csv(paths["coverage"], all_coverage)
    _write_csv(paths["candidate_freeze"], _candidate_freeze(phase2_top5))

    assumptions = [
        {"assumption": "phase_preservation", "value": "Phase 1 and Phase 2 scripts and outputs are read-only inputs; Phase 3 writes separately."},
        {"assumption": "development_data", "value": f"Archive {candle_dir}; {start_date} through {end_date}; November and December are development/comparative data."},
        {"assumption": "fresh_validation", "value": "No untouched actual-index/actual-option dataset is available; validation remains pending."},
        {"assumption": "ema_completion", "value": "15-minute bars require three complete, consecutive 5-minute candles; an EMA value is usable only when its 15-minute close timestamp is at or before the 5-minute signal timestamp."},
        {"assumption": "leading_supertrend", "value": "SuperTrend ATR 22, multiplier 3, 3-bar close breakout, flip-window 0 (flip candle only), EMA20/50 direction filter; the Phase 2 window-1 tied variant remains an alternate equivalent entry baseline."},
        {"assumption": "kingmaker", "value": "RSI55/45 representative of the tied RSI60/40 baseline; ADX14 strictly above 25 for the selected Phase 2 Kingmaker candidate."},
        {"assumption": "phase2_stop_exit", "value": "Select ATR stop 2.0 and fixed target 2.0R by best Phase 2 combined average ranks within explicit stop and fixed-target families; one R is entry-time 5-minute ATR14."},
        {"assumption": "strike_selection", "value": "Nearest expiry is fixed first; ATM is the closest quoted strike; ITM/OTM offsets count available strikes for that expiry, with CE/PE direction mirrored. Missing requested strikes are skipped and counted, never substituted."},
        {"assumption": "option_fills", "value": "Historical option premium selected from the quote one minute before signal; entry/exit fills use next available option 1-minute open at or after the signal/trigger."},
        {"assumption": "slippage", "value": "Adverse on entry buys and exit sells at 0%, 0.10%, 0.25%, and 0.50% per side."},
        {"assumption": "portfolio", "value": "One shared position across both strategies and indices; at coincident signals: SuperTrend first, then Kingmaker; within each strategy NIFTY before SENSEX. Only one-lot and two-lot cases are replayed separately."},
        {"assumption": "capital", "value": "Peak capital is option premium debit at entry plus modeled entry charges; it is not margin or a recommendation of available trading capital."},
        {"assumption": "ambiguous_execution", "value": "Completed 5-minute underlying bars trigger exits; stop is assumed first if stop and target both cross; existing baseline signal exits and 15:20 square-off are retained."},
        {"assumption": "portfolio_entry_priority", "value": "User approved SuperTrend-first arbitration for same-timestamp eligible portfolio signals."},
    ]
    _write_csv(paths["assumptions"], assumptions)
    validation = [{
        "status": "PENDING_FRESH_DATA",
        "current_archive": str(candle_dir),
        "current_start_date": min(row[0] for row in data.sessions).isoformat(),
        "current_end_date": max(row[0] for row in data.sessions).isoformat(),
        "fresh_validation_results": "not run",
        "note": "Freeze candidate parameters before testing; current Nov-Dec data are already inspected and remain development-only.",
    }]
    _write_csv(paths["validation_status"], validation)
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Phase 3 diagnostics and controlled experiments."
    )
    parser.add_argument("--candle-dir", type=Path, default=DEFAULT_CANDLE_DIR)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--instrument-master",
        type=Path,
        default=DEFAULT_INSTRUMENT_MASTER,
    )
    parser.add_argument(
        "--start-date",
        type=date.fromisoformat,
        default=DEFAULT_START_DATE,
    )
    parser.add_argument(
        "--end-date",
        type=date.fromisoformat,
        default=DEFAULT_END_DATE,
    )
    args = parser.parse_args()
    for label, path in run_phase3(
        candle_dir=args.candle_dir,
        output_dir=args.output_dir,
        instrument_master=args.instrument_master,
        start_date=args.start_date,
        end_date=args.end_date,
    ).items():
        print(f"{label}: {path}")


if __name__ == "__main__":
    main()


