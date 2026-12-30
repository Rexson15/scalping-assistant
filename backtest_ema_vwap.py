"""Backtest EMA + VWAP Momentum Breakout using futures signals and long options.

Underlying and option CSV timestamps label candle opening times. Both inputs
must use the configured timeframe and local, timezone-naive timestamps. The
underlying CSV must contain one futures instrument; the options CSV may contain
its full option chain. Underlying columns are timestamp/open/high/low/close/
volume; option columns add strike/expiry/type. Optional bid/ask and
open_interest columns are required when their corresponding liquidity filters
are enabled. Configure parameters in ``StrategyConfig`` in ema_vwap_strategy.py.
"""

import argparse
import csv
import math
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from math import floor
from pathlib import Path
from typing import Mapping

from ema_vwap_strategy import (
    EmaVwapSignalEngine,
    OptionRight,
    Side,
    StrategyConfig,
    StrategySignal,
)


DEFAULT_CONFIG = StrategyConfig()
UNDERLYING_COLUMNS = {"timestamp", "open", "high", "low", "close", "volume"}
OPTION_COLUMNS = {
    "timestamp", "open", "high", "low", "close", "volume", "strike", "expiry",
}


@dataclass(frozen=True)
class OptionContract:
    expiry: date
    strike: float
    right: OptionRight


@dataclass
class OpenPosition:
    side: Side
    contract: OptionContract
    option_symbol: str
    signal_time: datetime
    entry_time: datetime
    entry_underlying_price: float
    entry_price: float
    original_quantity: int
    remaining_quantity: int
    entry_fees: float
    entry_taxes: float
    initial_stop: float | None
    peak_premium: float
    trailing_stop: float | None = None
    partial_exit_quantity: int = 0
    partial_exit_time: datetime | None = None
    partial_exit_price: float | None = None
    partial_exit_gross: float = 0.0
    partial_exit_fees: float = 0.0
    partial_exit_taxes: float = 0.0


@dataclass
class BacktestResult:
    trades: list[dict[str, object]]
    equity_curve: list[dict[str, object]]
    summary: list[dict[str, object]]
    skipped_entries: list[dict[str, object]]


def _column_map(fieldnames: list[str] | None) -> dict[str, str]:
    return {
        name.strip().lower(): name
        for name in (fieldnames or [])
        if name and name.strip()
    }


def _read_number(
    row: Mapping[str, str],
    columns: Mapping[str, str],
    name: str,
    *,
    optional: bool = False,
) -> float | None:
    raw = row.get(columns.get(name, ""), "")
    if optional and (raw is None or not raw.strip()):
        return None
    try:
        value = float(raw)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be numeric, got {raw!r}") from error
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return value


def _read_timestamp(
    row: Mapping[str, str],
    columns: Mapping[str, str],
) -> datetime:
    try:
        raw = row[columns["timestamp"]]
        if raw is None:
            raise ValueError("timestamp is empty")
        timestamp = datetime.fromisoformat(raw.strip())
    except (AttributeError, KeyError, ValueError) as error:
        raise ValueError("timestamp must be an ISO local datetime") from error
    if timestamp.tzinfo is not None:
        raise ValueError("timestamps must be timezone-naive local exchange times")
    return timestamp


def _validate_bar(
    timestamp: datetime,
    opening: float,
    high: float,
    low: float,
    close: float,
    volume: float,
    config: StrategyConfig,
) -> None:
    if high < low or high < max(opening, close) or low > min(opening, close):
        raise ValueError(f"inconsistent OHLC values at {timestamp}")
    if volume < 0:
        raise ValueError(f"negative volume at {timestamp}")
    if not config.session_open <= timestamp.time() < config.session_close:
        raise ValueError(f"candle {timestamp} is outside the configured session")
    minute_of_day = timestamp.hour * 60 + timestamp.minute
    open_minute = config.session_open.hour * 60 + config.session_open.minute
    if (
        timestamp.second != 0
        or timestamp.microsecond != 0
        or (minute_of_day - open_minute) % config.timeframe_minutes
    ):
        raise ValueError(
            f"timestamp {timestamp} is not aligned to "
            f"{config.timeframe_minutes}-minute candles"
        )


def _read_underlying(
    input_file: Path,
    config: StrategyConfig,
) -> dict[date, list[dict[str, object]]]:
    sessions: dict[date, list[dict[str, object]]] = defaultdict(list)
    with input_file.open("r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        columns = _column_map(reader.fieldnames)
        missing = UNDERLYING_COLUMNS.difference(columns)
        if missing:
            raise ValueError(
                "underlying CSV is missing columns: "
                + ", ".join(sorted(missing))
            )
        seen: set[datetime] = set()
        for row in reader:
            timestamp = _read_timestamp(row, columns)
            if not config.session_open <= timestamp.time() < config.session_close:
                continue
            opening = _read_number(row, columns, "open")
            high = _read_number(row, columns, "high")
            low = _read_number(row, columns, "low")
            close = _read_number(row, columns, "close")
            volume = _read_number(row, columns, "volume")
            if (
                opening is None
                or high is None
                or low is None
                or close is None
                or volume is None
            ):
                raise ValueError(f"missing underlying OHLCV value at {timestamp}")
            _validate_bar(timestamp, opening, high, low, close, volume, config)
            if timestamp in seen:
                raise ValueError(f"duplicate underlying candle at {timestamp}")
            seen.add(timestamp)
            sessions[timestamp.date()].append({
                "timestamp": timestamp,
                "open": opening,
                "high": high,
                "low": low,
                "close": close,
                "volume": volume,
            })

    if not sessions:
        raise ValueError("underlying CSV contains no candles in the configured session")
    for session_date, bars in sessions.items():
        bars.sort(key=lambda candle: candle["timestamp"])
        first_timestamp = bars[0]["timestamp"]
        if first_timestamp.time() != config.session_open:
            raise ValueError(
                f"underlying data for {session_date} must start at "
                f"{config.session_open:%H:%M}"
            )
        for previous, current in zip(bars, bars[1:]):
            elapsed = current["timestamp"] - previous["timestamp"]
            if elapsed != timedelta(minutes=config.timeframe_minutes):
                raise ValueError(
                    f"missing or duplicate underlying candle between "
                    f"{previous['timestamp']} and {current['timestamp']}"
                )
    return dict(sorted(sessions.items()))


def _parse_expiry(raw: str) -> date:
    text = raw.strip() if raw is not None else ""
    try:
        return date.fromisoformat(text[:10])
    except ValueError as error:
        for date_format in ("%d-%m-%Y", "%d/%m/%Y"):
            try:
                return datetime.strptime(text, date_format).date()
            except ValueError:
                continue
        raise ValueError(
            f"expiry must use ISO, DD-MM-YYYY, or DD/MM/YYYY format, got {raw!r}"
        ) from error


def _option_right(raw: str) -> OptionRight | None:
    normalized = raw.strip().upper()
    if normalized in ("CE", "CALL"):
        return "CE"
    if normalized in ("PE", "PUT"):
        return "PE"
    return None


def _read_options(
    input_file: Path,
    config: StrategyConfig,
) -> dict[datetime, dict[OptionContract, dict[str, object]]]:
    options: dict[datetime, dict[OptionContract, dict[str, object]]] = defaultdict(dict)
    with input_file.open("r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        columns = _column_map(reader.fieldnames)
        missing = OPTION_COLUMNS.difference(columns)
        if missing:
            raise ValueError(
                "options CSV is missing columns: " + ", ".join(sorted(missing))
            )
        type_column = columns.get("option_type") or columns.get("type")
        if type_column is None:
            raise ValueError("options CSV needs a 'type' or 'option_type' column")
        if config.max_spread_pct is not None and not {
            "bid", "ask"
        }.issubset(columns):
            raise ValueError("max_spread_pct requires bid and ask columns")
        if config.minimum_open_interest > 0 and "open_interest" not in columns:
            raise ValueError(
                "minimum_open_interest requires an open_interest column"
            )

        underlying_column = next(
            (
                columns[name]
                for name in ("underlying_symbol", "underlying", "index")
                if name in columns
            ),
            None,
        )
        for row in reader:
            right = _option_right(row.get(type_column, ""))
            if right is None:
                continue
            if underlying_column is not None:
                row_underlying = row.get(underlying_column, "").strip().upper()
                if row_underlying and row_underlying != config.underlying_symbol.upper():
                    continue
            timestamp = _read_timestamp(row, columns)
            if not config.session_open <= timestamp.time() < config.session_close:
                continue
            opening = _read_number(row, columns, "open")
            high = _read_number(row, columns, "high")
            low = _read_number(row, columns, "low")
            close = _read_number(row, columns, "close")
            volume = _read_number(row, columns, "volume")
            strike = _read_number(row, columns, "strike")
            if (
                opening is None
                or high is None
                or low is None
                or close is None
                or volume is None
                or strike is None
            ):
                raise ValueError(f"missing option data at {timestamp}")
            _validate_bar(timestamp, opening, high, low, close, volume, config)
            contract = OptionContract(
                expiry=_parse_expiry(row[columns["expiry"]]),
                strike=strike,
                right=right,
            )
            option_bar: dict[str, object] = {
                "timestamp": timestamp,
                "open": opening,
                "high": high,
                "low": low,
                "close": close,
                "volume": volume,
                "symbol": row.get(columns.get("symbol", ""), "").strip(),
            }
            if "bid" in columns:
                option_bar["bid"] = _read_number(
                    row, columns, "bid", optional=True
                )
            if "ask" in columns:
                option_bar["ask"] = _read_number(
                    row, columns, "ask", optional=True
                )
            if "open_interest" in columns:
                option_bar["open_interest"] = _read_number(
                    row, columns, "open_interest", optional=True
                )
            if contract in options[timestamp]:
                raise ValueError(
                    f"duplicate option candle for {contract} at {timestamp}"
                )
            options[timestamp][contract] = option_bar

    if not options:
        raise ValueError(
            f"options CSV contains no {config.underlying_symbol} option candles "
            "in the configured session"
        )
    return dict(options)


def _select_expiry(
    expiries: set[date],
    as_of: date,
    selection: str,
) -> date | None:
    eligible = sorted(expiry for expiry in expiries if expiry >= as_of)
    if selection == "weekly":
        return eligible[0] if eligible else None
    if selection == "next_weekly":
        return eligible[1] if len(eligible) > 1 else None

    # With no expiry-kind column, the latest available expiry in the nearest
    # eligible calendar month is treated as that month's monthly expiry.
    months = sorted({(expiry.year, expiry.month) for expiry in eligible})
    if not months:
        return None
    nearest_month = months[0]
    return max(
        expiry for expiry in eligible
        if (expiry.year, expiry.month) == nearest_month
    )


def _target_strike(
    underlying_price: float,
    right: OptionRight,
    config: StrategyConfig,
) -> float:
    atm = floor(underlying_price / config.strike_interval + 0.5) * config.strike_interval
    if config.strike_selection == "atm":
        return float(atm)
    itm_offset = -1 if right == "CE" else 1
    if config.strike_selection == "itm":
        return float(atm + itm_offset * config.strike_interval)
    return float(atm - itm_offset * config.strike_interval)


def _select_option(
    signal: StrategySignal,
    entry_time: datetime,
    available: Mapping[OptionContract, dict[str, object]],
    config: StrategyConfig,
) -> tuple[OptionContract | None, dict[str, object] | None, str | None]:
    right: OptionRight = "CE" if signal.side == "long" else "PE"
    expiry = _select_expiry(
        {contract.expiry for contract in available if contract.right == right},
        entry_time.date(),
        config.expiry_selection,
    )
    if expiry is None:
        return None, None, "EXPIRY_UNAVAILABLE"
    strike = _target_strike(signal.underlying_close, right, config)
    matches = [
        contract for contract in available
        if contract.right == right
        and contract.expiry == expiry
        and math.isclose(contract.strike, strike, abs_tol=1e-8)
    ]
    if not matches:
        return None, None, "CONTRACT_NOT_AVAILABLE"
    contract = matches[0]
    option_bar = available[contract]
    opening = float(option_bar["open"])
    if opening <= 0:
        return contract, option_bar, "INVALID_OPTION_PREMIUM"
    if float(option_bar["volume"]) < config.minimum_option_volume:
        return contract, option_bar, "LOW_OPTION_VOLUME"
    if config.max_spread_pct is not None:
        bid = option_bar.get("bid")
        ask = option_bar.get("ask")
        if bid is None or ask is None:
            return contract, option_bar, "SPREAD_DATA_MISSING"
        bid_value = float(bid)
        ask_value = float(ask)
        if bid_value < 0 or ask_value < bid_value:
            return contract, option_bar, "INVALID_BID_ASK"
        spread_pct = (ask_value - bid_value) / opening * 100
        if spread_pct > config.max_spread_pct:
            return contract, option_bar, "WIDE_SPREAD"
    if config.minimum_open_interest > 0:
        open_interest = option_bar.get("open_interest")
        if (
            open_interest is None
            or float(open_interest) < config.minimum_open_interest
        ):
            return contract, option_bar, "LOW_OPEN_INTEREST"
    return contract, option_bar, None


def _buy_fill(raw_price: float, config: StrategyConfig) -> float:
    return raw_price + config.slippage_points_per_fill


def _sell_fill(raw_price: float, config: StrategyConfig) -> float:
    return max(0.0, raw_price - config.slippage_points_per_fill)


def _order_costs(
    fill_price: float,
    quantity: int,
    is_sell: bool,
    config: StrategyConfig,
) -> tuple[float, float]:
    turnover = fill_price * quantity
    fees = config.brokerage_per_order + turnover * config.charges_rate_pct / 100
    taxes = (
        turnover * config.taxes_rate_pct_on_sell / 100
        if is_sell
        else 0.0
    )
    return fees, taxes


def _new_position(
    signal: StrategySignal,
    contract: OptionContract,
    option_bar: Mapping[str, object],
    entry_time: datetime,
    config: StrategyConfig,
) -> OpenPosition:
    entry_price = _buy_fill(float(option_bar["open"]), config)
    if entry_price <= 0:
        raise ValueError("option entry fill must be positive")
    quantity = config.quantity
    entry_fees, entry_taxes = _order_costs(
        entry_price, quantity, False, config
    )
    initial_stop = (
        None
        if config.hard_stop_loss_pct is None
        else entry_price * (1 - config.hard_stop_loss_pct / 100)
    )
    return OpenPosition(
        side=signal.side,
        contract=contract,
        option_symbol=str(option_bar.get("symbol", "")),
        signal_time=signal.signal_time,
        entry_time=entry_time,
        entry_underlying_price=signal.underlying_close,
        entry_price=entry_price,
        original_quantity=quantity,
        remaining_quantity=quantity,
        entry_fees=entry_fees,
        entry_taxes=entry_taxes,
        initial_stop=initial_stop,
        peak_premium=entry_price,
    )


def _active_stop(position: OpenPosition) -> tuple[float | None, str]:
    stops = [
        (position.initial_stop, "PREMIUM_STOP"),
        (position.trailing_stop, "TRAILING_STOP"),
    ]
    available = [(price, reason) for price, reason in stops if price is not None]
    if not available:
        return None, ""
    return max(available, key=lambda value: value[0])


def _record_close(
    position: OpenPosition,
    raw_exit_price: float,
    exit_time: datetime,
    exit_signal_time: datetime | None,
    reason: str,
    config: StrategyConfig,
) -> dict[str, object]:
    exit_price = _sell_fill(raw_exit_price, config)
    exit_fees, exit_taxes = _order_costs(
        exit_price, position.remaining_quantity, True, config
    )
    final_gross = (
        exit_price - position.entry_price
    ) * position.remaining_quantity
    gross_pnl = position.partial_exit_gross + final_gross
    fees = position.entry_fees + position.partial_exit_fees + exit_fees
    taxes = position.entry_taxes + position.partial_exit_taxes + exit_taxes
    net_pnl = gross_pnl - fees - taxes
    partial_net = (
        position.partial_exit_gross
        - position.partial_exit_fees
        - position.partial_exit_taxes
        - (
            (position.entry_fees + position.entry_taxes)
            * position.partial_exit_quantity
            / position.original_quantity
        )
    )
    return {
        "underlying_symbol": config.underlying_symbol,
        "signal_time": position.signal_time.isoformat(sep=" "),
        "entry_time": position.entry_time.isoformat(sep=" "),
        "exit_signal_time": (
            "" if exit_signal_time is None
            else exit_signal_time.isoformat(sep=" ")
        ),
        "exit_time": exit_time.isoformat(sep=" "),
        "underlying_side": position.side,
        "option_type": position.contract.right,
        "option_symbol": position.option_symbol,
        "strike": position.contract.strike,
        "expiry": position.contract.expiry.isoformat(),
        "entry_underlying_price": position.entry_underlying_price,
        "entry_premium": position.entry_price,
        "exit_premium": exit_price,
        "quantity": position.original_quantity,
        "partial_quantity": position.partial_exit_quantity,
        "partial_exit_time": (
            "" if position.partial_exit_time is None
            else position.partial_exit_time.isoformat(sep=" ")
        ),
        "partial_exit_premium": (
            "" if position.partial_exit_price is None
            else position.partial_exit_price
        ),
        "partial_net_pnl": partial_net,
        "exit_reason": reason,
        "gross_pnl": gross_pnl,
        "fees": fees,
        "taxes": taxes,
        "net_pnl": net_pnl,
    }


def _time_bucket(entry_time: datetime, config: StrategyConfig) -> str:
    open_dt = datetime.combine(entry_time.date(), config.session_open)
    close_dt = datetime.combine(entry_time.date(), config.session_close)
    elapsed = int((entry_time - open_dt).total_seconds() // 60)
    bucket_start = open_dt + timedelta(
        minutes=(elapsed // config.time_bucket_minutes) * config.time_bucket_minutes
    )
    bucket_end = min(
        bucket_start + timedelta(minutes=config.time_bucket_minutes),
        close_dt,
    )
    return f"{bucket_start:%H:%M}-{bucket_end:%H:%M}"


def _metrics(
    trades: list[dict[str, object]],
    starting_equity: float,
) -> dict[str, int | float]:
    pnls = [float(trade["net_pnl"]) for trade in trades]
    wins = [pnl for pnl in pnls if pnl > 0]
    losses = [pnl for pnl in pnls if pnl < 0]
    gross_wins = sum(wins)
    gross_losses = abs(sum(losses))
    profit_factor = (
        gross_wins / gross_losses
        if gross_losses
        else (float("inf") if gross_wins else 0.0)
    )
    equity = starting_equity
    peak = equity
    max_drawdown = 0.0
    max_drawdown_pct = 0.0
    for pnl in pnls:
        equity += pnl
        peak = max(peak, equity)
        drawdown = peak - equity
        max_drawdown = max(max_drawdown, drawdown)
        if peak > 0:
            max_drawdown_pct = max(max_drawdown_pct, drawdown / peak * 100)
    total = len(pnls)
    return {
        "total_trades": total,
        "wins": len(wins),
        "losses": len(losses),
        "breakeven": total - len(wins) - len(losses),
        "win_rate_pct": len(wins) / total * 100 if total else 0.0,
        "average_win": sum(wins) / len(wins) if wins else 0.0,
        "average_loss": sum(losses) / len(losses) if losses else 0.0,
        "profit_factor": profit_factor,
        "max_drawdown": max_drawdown,
        "max_drawdown_pct": max_drawdown_pct,
        "net_pnl": sum(pnls),
        "ending_equity": equity,
    }


def _equity_curve(
    trades: list[dict[str, object]],
    config: StrategyConfig,
) -> list[dict[str, object]]:
    equity = config.starting_equity
    peak = equity
    rows: list[dict[str, object]] = [{
        "trade_number": 0,
        "timestamp": "",
        "trade_pnl": 0.0,
        "equity": equity,
        "peak_equity": peak,
        "drawdown": 0.0,
        "drawdown_pct": 0.0,
    }]
    for number, trade in enumerate(trades, start=1):
        pnl = float(trade["net_pnl"])
        equity += pnl
        peak = max(peak, equity)
        drawdown = peak - equity
        rows.append({
            "trade_number": number,
            "timestamp": trade["exit_time"],
            "trade_pnl": pnl,
            "equity": equity,
            "peak_equity": peak,
            "drawdown": drawdown,
            "drawdown_pct": drawdown / peak * 100 if peak > 0 else 0.0,
        })
    return rows


def _summary_rows(
    trades: list[dict[str, object]],
    config: StrategyConfig,
) -> list[dict[str, object]]:
    groups: dict[tuple[str, str], list[dict[str, object]]] = defaultdict(list)
    for trade in trades:
        groups[("OPTION_TYPE", str(trade["option_type"]))].append(trade)
        groups[("ENTRY_TIME", _time_bucket(
            datetime.fromisoformat(str(trade["entry_time"])),
            config,
        ))].append(trade)
    rows: list[dict[str, object]] = []
    scopes = [("ALL", "ALL", trades)]
    scopes.extend(
        (scope, group, grouped_trades)
        for (scope, group), grouped_trades in sorted(groups.items())
    )
    for scope, group, grouped_trades in scopes:
        metrics = _metrics_for_config(grouped_trades, config)
        profit_factor = metrics["profit_factor"]
        rows.append({
            "scope": scope,
            "group": group,
            "total_trades": metrics["total_trades"],
            "wins": metrics["wins"],
            "losses": metrics["losses"],
            "breakeven": metrics["breakeven"],
            "win_rate_pct": f"{metrics['win_rate_pct']:.2f}",
            "average_win": f"{metrics['average_win']:.4f}",
            "average_loss": f"{metrics['average_loss']:.4f}",
            "profit_factor": (
                "inf"
                if isinstance(profit_factor, float) and math.isinf(profit_factor)
                else f"{profit_factor:.4f}"
            ),
            "max_drawdown": f"{metrics['max_drawdown']:.4f}",
            "max_drawdown_pct": f"{metrics['max_drawdown_pct']:.2f}",
            "net_pnl": f"{metrics['net_pnl']:.4f}",
            "ending_equity": f"{metrics['ending_equity']:.4f}",
        })
    return rows


def _metrics_for_config(
    trades: list[dict[str, object]],
    config: StrategyConfig,
) -> dict[str, int | float]:
    metrics = _metrics(trades, config.starting_equity)
    metrics["ending_equity"] = config.starting_equity + float(metrics["net_pnl"])
    return metrics


def _required_option_bar(
    options_at_time: Mapping[OptionContract, dict[str, object]],
    position: OpenPosition,
    timestamp: datetime,
) -> dict[str, object]:
    option_bar = options_at_time.get(position.contract)
    if option_bar is None:
        raise ValueError(
            f"missing option candle for {position.contract} at {timestamp}; "
            "cannot safely simulate its exit"
        )
    return option_bar


def _expiry_cutoff(
    session_date: date,
    contract_expiry: date,
    config: StrategyConfig,
) -> datetime:
    cutoff = datetime.combine(session_date, config.force_close_time)
    if config.avoid_expiry_last_hour and contract_expiry == session_date:
        expiry_cutoff = (
            datetime.combine(session_date, config.session_close)
            - timedelta(minutes=config.expiry_last_hour_minutes)
        )
        cutoff = min(cutoff, expiry_cutoff)
    return cutoff


def _close_partial(
    position: OpenPosition,
    raw_exit_price: float,
    exit_time: datetime,
    config: StrategyConfig,
) -> None:
    quantity = min(config.partial_quantity, position.remaining_quantity)
    if quantity <= 0:
        return
    exit_price = _sell_fill(raw_exit_price, config)
    fees, taxes = _order_costs(exit_price, quantity, True, config)
    position.partial_exit_quantity = quantity
    position.partial_exit_time = exit_time
    position.partial_exit_price = exit_price
    position.partial_exit_gross = (exit_price - position.entry_price) * quantity
    position.partial_exit_fees = fees
    position.partial_exit_taxes = taxes
    position.remaining_quantity -= quantity


def run_backtest(
    underlying_file: Path,
    options_file: Path,
    config: StrategyConfig = DEFAULT_CONFIG,
) -> BacktestResult:
    sessions = _read_underlying(underlying_file, config)
    options_by_time = _read_options(options_file, config)
    engine = EmaVwapSignalEngine(config)
    trades: list[dict[str, object]] = []
    skipped_entries: list[dict[str, object]] = []

    for session_date, bars in sessions.items():
        trades_today = 0
        daily_realized_pnl = 0.0
        position: OpenPosition | None = None
        pending_signal: StrategySignal | None = None

        def finish_position(
            raw_price: float,
            timestamp: datetime,
            reason: str,
            exit_signal_time: datetime | None = None,
        ) -> None:
            nonlocal position, daily_realized_pnl
            if position is None:
                return
            trade = _record_close(
                position,
                raw_price,
                timestamp,
                exit_signal_time,
                reason,
                config,
            )
            trades.append(trade)
            daily_realized_pnl += float(trade["net_pnl"])
            position = None

        for candle in bars:
            timestamp = candle["timestamp"]
            if not isinstance(timestamp, datetime):
                raise TypeError("loaded underlying timestamp must be datetime")
            next_bar_time = timestamp + timedelta(minutes=config.timeframe_minutes)
            options_at_time = options_by_time.get(timestamp, {})

            if position is not None:
                option_bar = _required_option_bar(
                    options_at_time, position, timestamp
                )
                cutoff = _expiry_cutoff(
                    session_date, position.contract.expiry, config
                )
                if next_bar_time >= cutoff:
                    reason = (
                        "EXPIRY_DAY_EXIT"
                        if (
                            config.avoid_expiry_last_hour
                            and position.contract.expiry == session_date
                            and cutoff
                            < datetime.combine(session_date, config.force_close_time)
                        )
                        else "TIME_EXIT"
                    )
                    finish_position(
                        float(option_bar["open"]), timestamp, reason
                    )
                    pending_signal = None
                else:
                    stop_price, stop_reason = _active_stop(position)
                    if (
                        stop_price is not None
                        and float(option_bar["open"]) <= stop_price
                    ):
                        finish_position(
                            float(option_bar["open"]),
                            timestamp,
                            f"{stop_reason}_GAP",
                        )
                        pending_signal = None
                    elif (
                        pending_signal is not None
                        and pending_signal.action == "exit"
                    ):
                        finish_position(
                            float(option_bar["open"]),
                            timestamp,
                            "EMA_EXIT",
                            pending_signal.signal_time,
                        )
                        pending_signal = None

            if pending_signal is not None and pending_signal.action == "entry":
                signal = pending_signal
                pending_signal = None
                reason: str | None = None
                if position is not None:
                    reason = "POSITION_ALREADY_OPEN"
                elif trades_today >= config.max_trades_per_day:
                    reason = "MAX_TRADES_PER_DAY"
                elif (
                    config.max_daily_loss is not None
                    and daily_realized_pnl <= -config.max_daily_loss
                ):
                    reason = "MAX_DAILY_LOSS"
                elif next_bar_time >= datetime.combine(
                    session_date, config.force_close_time
                ):
                    reason = "TIME_EXIT_WINDOW"
                if reason is not None:
                    skipped_entries.append({
                        "signal_time": signal.signal_time.isoformat(sep=" "),
                        "entry_time": timestamp.isoformat(sep=" "),
                        "underlying_side": signal.side,
                        "underlying_price": signal.underlying_close,
                        "reason": reason,
                    })
                else:
                    contract, option_bar, reason = _select_option(
                        signal,
                        timestamp,
                        options_at_time,
                        config,
                    )
                    if (
                        contract is not None
                        and option_bar is not None
                        and reason is None
                        and next_bar_time >= _expiry_cutoff(
                            session_date, contract.expiry, config
                        )
                    ):
                        reason = "EXPIRY_DAY_EXIT_WINDOW"
                    if reason is not None or contract is None or option_bar is None:
                        skipped_entries.append({
                            "signal_time": signal.signal_time.isoformat(sep=" "),
                            "entry_time": timestamp.isoformat(sep=" "),
                            "underlying_side": signal.side,
                            "underlying_price": signal.underlying_close,
                            "reason": reason or "CONTRACT_NOT_AVAILABLE",
                        })
                    else:
                        position = _new_position(
                            signal, contract, option_bar, timestamp, config
                        )
                        trades_today += 1

            if position is not None:
                option_bar = _required_option_bar(
                    options_at_time, position, timestamp
                )
                stop_price, stop_reason = _active_stop(position)
                if stop_price is not None and float(option_bar["low"]) <= stop_price:
                    finish_position(
                        stop_price, timestamp, stop_reason
                    )
                    pending_signal = None
                else:
                    if (
                        config.partial_profit_pct is not None
                        and position.partial_exit_quantity == 0
                    ):
                        target = position.entry_price * (
                            1 + config.partial_profit_pct / 100
                        )
                        option_open = float(option_bar["open"])
                        option_high = float(option_bar["high"])
                        if option_open >= target:
                            _close_partial(
                                position, option_open, timestamp, config
                            )
                        elif option_high >= target:
                            _close_partial(
                                position, target, timestamp, config
                            )
                    if (
                        config.trailing_stop_pct is not None
                        and position.remaining_quantity > 0
                    ):
                        position.peak_premium = max(
                            position.peak_premium,
                            float(option_bar["high"]),
                        )
                        trailing = position.peak_premium * (
                            1 - config.trailing_stop_pct / 100
                        )
                        position.trailing_stop = max(
                            position.trailing_stop or 0.0,
                            trailing,
                        )

            current_side = position.side if position is not None else None
            signal = engine.on_candle_close(
                candle,
                position_side=current_side,
            )
            if signal is not None:
                pending_signal = signal

        if position is not None:
            last_timestamp = bars[-1]["timestamp"]
            if not isinstance(last_timestamp, datetime):
                raise TypeError("loaded underlying timestamp must be datetime")
            last_option_bar = _required_option_bar(
                options_by_time.get(last_timestamp, {}),
                position,
                last_timestamp,
            )
            finish_position(
                float(last_option_bar["close"]),
                last_timestamp + timedelta(minutes=config.timeframe_minutes),
                "SESSION_END",
            )

    equity_curve = _equity_curve(trades, config)
    summary = _summary_rows(trades, config)
    return BacktestResult(trades, equity_curve, summary, skipped_entries)


def _write_csv(
    output_file: Path,
    rows: list[dict[str, object]],
    fields: list[str],
) -> None:
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with output_file.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


TRADE_FIELDS = [
    "underlying_symbol", "signal_time", "entry_time", "exit_signal_time", "exit_time",
    "underlying_side", "option_type", "option_symbol", "strike", "expiry",
    "entry_underlying_price", "entry_premium", "exit_premium", "quantity",
    "partial_quantity", "partial_exit_time", "partial_exit_premium",
    "partial_net_pnl", "exit_reason", "gross_pnl", "fees", "taxes", "net_pnl",
]
SUMMARY_FIELDS = [
    "scope", "group", "total_trades", "wins", "losses", "breakeven",
    "win_rate_pct", "average_win", "average_loss", "profit_factor",
    "max_drawdown", "max_drawdown_pct", "net_pnl", "ending_equity",
]
EQUITY_FIELDS = [
    "trade_number", "timestamp", "trade_pnl", "equity", "peak_equity",
    "drawdown", "drawdown_pct",
]
SKIPPED_FIELDS = [
    "signal_time", "entry_time", "underlying_side", "underlying_price", "reason",
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("underlying_csv", type=Path)
    parser.add_argument("options_csv", type=Path)
    parser.add_argument("--trades-output", type=Path)
    parser.add_argument("--summary-output", type=Path)
    parser.add_argument("--equity-output", type=Path)
    parser.add_argument("--skips-output", type=Path)
    args = parser.parse_args()
    if not args.underlying_csv.exists():
        raise FileNotFoundError(args.underlying_csv)
    if not args.options_csv.exists():
        raise FileNotFoundError(args.options_csv)

    result = run_backtest(args.underlying_csv, args.options_csv)
    suffix = f"{args.underlying_csv.stem}_ema_vwap_options"
    output_directory = args.underlying_csv.parent
    outputs = {
        "trades": args.trades_output or output_directory / f"{suffix}_trades.csv",
        "summary": args.summary_output or output_directory / f"{suffix}_summary.csv",
        "equity": args.equity_output or output_directory / f"{suffix}_equity.csv",
        "skips": args.skips_output or output_directory / f"{suffix}_skips.csv",
    }
    _write_csv(outputs["trades"], result.trades, TRADE_FIELDS)
    _write_csv(outputs["summary"], result.summary, SUMMARY_FIELDS)
    _write_csv(outputs["equity"], result.equity_curve, EQUITY_FIELDS)
    _write_csv(outputs["skips"], result.skipped_entries, SKIPPED_FIELDS)

    overall = next(
        row for row in result.summary
        if row["scope"] == "ALL"
    )
    print("Historical simulation only; no broker orders are submitted.")
    print(
        f"Trades: {overall['total_trades']} "
        f"(wins {overall['wins']}, losses {overall['losses']}, "
        f"breakeven {overall['breakeven']})"
    )
    print(f"Win rate: {overall['win_rate_pct']}%")
    print(f"Average win: {overall['average_win']}")
    print(f"Average loss: {overall['average_loss']}")
    print(f"Profit factor: {overall['profit_factor']}")
    print(f"Max drawdown: {overall['max_drawdown']} ({overall['max_drawdown_pct']}%)")
    print(f"Net P&L: {overall['net_pnl']}")
    print(f"Skipped entries: {len(result.skipped_entries)}")
    for label, output in outputs.items():
        print(f"{label.title()}: {output}")


if __name__ == "__main__":
    main()
