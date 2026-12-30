"""Paper-only intraday replay for the call broken-wing butterfly."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from datetime import date, datetime, time
from math import isfinite
from pathlib import Path
from typing import Mapping, Sequence

from adaptive_paper import LOT_SIZES
from hilega_backtest import load_archived_sessions


Bar = Mapping[str, str]
BASE_DIR = Path(__file__).resolve().parent
REPORT_DIR = BASE_DIR / "data" / "reports"
LEG_RATIOS = (("A", 1), ("B", -2), ("D", 1))


@dataclass(frozen=True)
class BWBConfig:
    entry_time: time = time(9, 30)
    exit_time: time = time(15, 25)
    lower_wing_steps: int = 1
    upper_wing_steps: int = 2
    lots: int = 1
    slippage_points_per_fill: float = 0.05
    sensex_slippage_multiplier: float = 2.0

    def __post_init__(self) -> None:
        if self.entry_time >= self.exit_time:
            raise ValueError("entry_time must be before exit_time")
        if self.lower_wing_steps < 1 or self.upper_wing_steps <= self.lower_wing_steps:
            raise ValueError("upper wing must be wider than the lower wing")
        if self.lots < 1:
            raise ValueError("lots must be positive")
        if (
            not isfinite(self.slippage_points_per_fill)
            or self.slippage_points_per_fill < 0
            or not isfinite(self.sensex_slippage_multiplier)
            or self.sensex_slippage_multiplier < 0
        ):
            raise ValueError("slippage settings must be finite and non-negative")


def calculate_expiry_payoff(
    spot: float,
    strike_a: float,
    strike_b: float,
    strike_d: float,
    premium_a: float,
    premium_b: float,
    premium_d: float,
) -> float:
    """Return per-unit expiry P&L for +A call, -2B calls, +D call."""
    if not strike_a < strike_b < strike_d:
        raise ValueError("strikes must satisfy A < B < D")
    return (
        max(spot - strike_a, 0.0) - premium_a
        - 2 * (max(spot - strike_b, 0.0) - premium_b)
        + max(spot - strike_d, 0.0) - premium_d
    )


def _timestamp(row: Bar) -> datetime | None:
    try:
        return datetime.fromisoformat(row["timestamp"])
    except (KeyError, ValueError):
        return None


def _valid_bar(row: Bar) -> bool:
    if row.get("partial") == "1":
        return False
    try:
        return isfinite(float(row["open"])) and float(row["open"]) > 0
    except (KeyError, ValueError):
        return False


def _estimated_fees(
    index_name: str,
    entry_prices: Mapping[str, float],
    exit_prices: Mapping[str, float],
    ratios: Mapping[str, int],
    quantity: int,
) -> float:
    """Estimate three-leg round-trip fees using the HM paper fee schedule."""
    exchange_rate = {"NIFTY": 0.0003553, "SENSEX": 0.000325}[index_name]
    turnover = sum(
        (entry_prices[leg] + exit_prices[leg]) * abs(ratio) * quantity
        for leg, ratio in ratios.items()
    )
    brokerage = 40.0 * len(ratios)
    stt = sum(
        exit_prices[leg] * abs(ratio) * quantity * 0.0015
        for leg, ratio in ratios.items()
    )
    exchange = turnover * exchange_rate
    sebi = turnover * 0.000001
    stamp = sum(
        entry_prices[leg] * abs(ratio) * quantity * 0.00003
        for leg, ratio in ratios.items()
    )
    gst = 0.18 * (brokerage + exchange + sebi)
    return round(brokerage + stt + exchange + sebi + stamp + gst, 2)


def replay_index_session(
    session_date: date,
    rows: Sequence[Bar],
    index_name: str,
    config: BWBConfig = BWBConfig(),
) -> tuple[dict[str, object] | None, str | None]:
    """Build and mark one call BWB using entry/exit bars from one session."""
    if index_name not in LOT_SIZES:
        return None, f"unsupported index: {index_name}"

    entry_timestamp = datetime.combine(session_date, config.entry_time)
    exit_timestamp = datetime.combine(session_date, config.exit_time)
    spot_bar = None
    calls_at_entry: dict[tuple[str, float], Bar] = {}
    calls_by_time: dict[tuple[str, float, datetime], Bar] = {}
    for row in rows:
        if row.get("index") != index_name or not _valid_bar(row):
            continue
        timestamp = _timestamp(row)
        if timestamp is None or timestamp.date() != session_date:
            continue
        if row.get("option_type") == "INDEX" and timestamp == entry_timestamp:
            spot_bar = row
        elif row.get("option_type") == "CE" and row.get("expiry"):
            try:
                strike = float(row["strike"])
            except (KeyError, ValueError):
                continue
            calls_by_time[(row["expiry"], strike, timestamp)] = row
            if timestamp == entry_timestamp:
                calls_at_entry[(row["expiry"], strike)] = row

    if spot_bar is None:
        return None, "missing underlying entry bar"

    try:
        spot = float(spot_bar["open"])
        session_expiry = session_date.isoformat()
        expiries = sorted({
            expiry
            for expiry, _ in calls_at_entry
            if expiry >= session_expiry
        })
    except (KeyError, ValueError):
        return None, "invalid underlying entry price"
    if not expiries:
        return None, "no unexpired call chain at entry time"

    expiry = expiries[0]
    strikes = sorted(
        strike
        for chain_expiry, strike in calls_at_entry
        if chain_expiry == expiry
    )
    if len(strikes) < 3:
        return None, f"insufficient strikes for expiry {expiry}"

    strike_steps = [
        upper - lower
        for lower, upper in zip(strikes, strikes[1:])
        if upper > lower
    ]
    if not strike_steps:
        return None, f"cannot infer strike step for expiry {expiry}"
    step = min(strike_steps)
    strike_b = min(strikes, key=lambda strike: (abs(strike - spot), strike))
    strike_a = strike_b - config.lower_wing_steps * step
    strike_d = strike_b + config.upper_wing_steps * step
    selected_strikes = {"A": strike_a, "B": strike_b, "D": strike_d}
    available_strikes = set(strikes)
    if any(strike not in available_strikes for strike in selected_strikes.values()):
        return None, (
            f"missing required strikes for {expiry}: "
            f"A={strike_a:g}, B={strike_b:g}, D={strike_d:g}"
        )

    entry_prices: dict[str, float] = {}
    exit_prices: dict[str, float] = {}
    for leg, _ in LEG_RATIOS:
        strike = selected_strikes[leg]
        entry_bar = calls_at_entry.get((expiry, strike))
        exit_bar = calls_by_time.get((expiry, strike, exit_timestamp))
        if entry_bar is None:
            return None, f"missing {leg} entry bar"
        if exit_bar is None:
            return None, f"missing {leg} exit bar at {config.exit_time:%H:%M}"
        try:
            entry_prices[leg] = float(entry_bar["open"])
            exit_prices[leg] = float(exit_bar["open"])
        except (KeyError, ValueError):
            return None, f"invalid {leg} leg price"
        if entry_prices[leg] <= 0 or exit_prices[leg] <= 0:
            return None, f"non-positive {leg} leg price"

    ratios = dict(LEG_RATIOS)
    quantity = LOT_SIZES[index_name] * config.lots
    gross_points = sum(
        ratio * (exit_prices[leg] - entry_prices[leg])
        for leg, ratio in ratios.items()
    )
    gross_pnl = gross_points * quantity
    slippage = config.slippage_points_per_fill * (
        config.sensex_slippage_multiplier if index_name == "SENSEX" else 1.0
    )
    slippage_cost = (
        2 * slippage * sum(abs(ratio) for ratio in ratios.values()) * quantity
    )
    fees = _estimated_fees(
        index_name, entry_prices, exit_prices, ratios, quantity
    )
    net_pnl = gross_pnl - slippage_cost - fees
    opening_credit = -sum(
        ratio * entry_prices[leg] for leg, ratio in ratios.items()
    )

    return {
        "date": session_date.isoformat(),
        "index": index_name,
        "expiry": expiry,
        "entry_time": config.entry_time.strftime("%H:%M"),
        "exit_time": config.exit_time.strftime("%H:%M"),
        "spot_at_entry": round(spot, 2),
        "strike_step": step,
        "strike_a": strike_a,
        "strike_b": strike_b,
        "strike_c_skipped": strike_b + step,
        "strike_d": strike_d,
        "lot_size": LOT_SIZES[index_name],
        "lots": config.lots,
        "opening_credit_points": round(opening_credit, 4),
        "entry_a": entry_prices["A"],
        "entry_b": entry_prices["B"],
        "entry_d": entry_prices["D"],
        "exit_a": exit_prices["A"],
        "exit_b": exit_prices["B"],
        "exit_d": exit_prices["D"],
        "gross_points": round(gross_points, 4),
        "gross_pnl_inr": round(gross_pnl, 2),
        "slippage_points_per_fill": slippage,
        "slippage_cost_inr": round(slippage_cost, 2),
        "fees_inr": fees,
        "net_pnl_inr": round(net_pnl, 2),
    }, None


def _max_drawdown(pnls: Sequence[float]) -> float:
    equity = 0.0
    peak = 0.0
    drawdown = 0.0
    for pnl in pnls:
        equity += pnl
        peak = max(peak, equity)
        drawdown = max(drawdown, peak - equity)
    return drawdown


def summarize_trades(
    trades: Sequence[Mapping[str, object]],
    skips: Sequence[Mapping[str, object]],
) -> list[dict[str, object]]:
    summaries = []
    for index_name in ("NIFTY", "SENSEX", "COMBINED"):
        selected = [
            trade for trade in trades
            if index_name == "COMBINED" or trade["index"] == index_name
        ]
        ordered = sorted(
            selected,
            key=lambda trade: (str(trade["date"]), str(trade["entry_time"]), str(trade["index"])),
        )
        net_values = [float(trade["net_pnl_inr"]) for trade in ordered]
        gross = sum(float(trade["gross_pnl_inr"]) for trade in ordered)
        net = sum(net_values)
        positive = sum(value for value in net_values if value > 0)
        negative = abs(sum(value for value in net_values if value < 0))
        summaries.append({
            "index": index_name,
            "trade_count": len(ordered),
            "skipped_sessions": sum(
                1 for skipped in skips
                if index_name == "COMBINED" or skipped["index"] == index_name
            ),
            "win_rate": (
                round(sum(value > 0 for value in net_values) / len(net_values), 4)
                if net_values else ""
            ),
            "gross_pnl_inr": round(gross, 2),
            "slippage_cost_inr": round(sum(
                float(trade["slippage_cost_inr"]) for trade in ordered
            ), 2),
            "fees_inr": round(sum(float(trade["fees_inr"]) for trade in ordered), 2),
            "net_pnl_inr": round(net, 2),
            "max_drawdown_inr": round(_max_drawdown(net_values), 2),
            "profit_factor": (
                round(positive / negative, 4)
                if negative else ("inf" if positive else "")
            ),
        })
    return summaries


def _write_csv(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_backtest(
    start_date: date,
    end_date: date,
    config: BWBConfig = BWBConfig(),
) -> tuple[Path, Path, Path]:
    if end_date < start_date:
        raise ValueError("end date must be on or after start date")
    sessions = load_archived_sessions()
    trades: list[dict[str, object]] = []
    skips: list[dict[str, object]] = []
    dates = [
        day for day in sessions
        if start_date <= day <= end_date
    ]
    if not dates:
        raise FileNotFoundError(
            f"No archived sessions between {start_date} and {end_date}"
        )

    for session_date in dates:
        _, rows = sessions[session_date]
        for index_name in ("NIFTY", "SENSEX"):
            trade, reason = replay_index_session(
                session_date, rows, index_name, config
            )
            if trade is not None:
                trades.append(trade)
            else:
                skips.append({
                    "date": session_date.isoformat(),
                    "index": index_name,
                    "reason": reason or "unknown",
                })

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    stem = (
        f"bwb_call_{config.entry_time:%H%M}_{config.exit_time:%H%M}"
        f"_wing{config.lower_wing_steps}-{config.upper_wing_steps}"
        f"_{config.lots}lot_{start_date:%Y%m%d}_{end_date:%Y%m%d}"
    )
    trades_path = REPORT_DIR / f"{stem}_trades.csv"
    summary_path = REPORT_DIR / f"{stem}_summary.csv"
    skips_path = REPORT_DIR / f"{stem}_skips.csv"
    _write_csv(trades_path, trades)
    _write_csv(summary_path, summarize_trades(trades, skips))
    _write_csv(skips_path, skips)
    return trades_path, summary_path, skips_path


def _parse_date(value: str) -> date:
    try:
        return datetime.strptime(value, "%Y%m%d").date()
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "dates must use YYYYMMDD format"
        ) from error


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start-date", type=_parse_date, default=date(2026, 11, 1))
    parser.add_argument("--end-date", type=_parse_date, default=date(2026, 12, 31))
    args = parser.parse_args()
    trades, summary, skips = run_backtest(args.start_date, args.end_date)
    print(f"Trades: {trades}")
    print(f"Summary: {summary}")
    print(f"Skipped sessions: {skips}")


if __name__ == "__main__":
    main()
