"""Offline L.I.M. 5-minute index backtest with optional Al Brooks context.

The replay uses index OHLC candles as an underlying proxy. It does not submit
orders, estimate futures P&L, or treat zero-volume index bars as tradable volume.
SL10 and SL15 run as separate profiles; each trade uses two equal hypothetical
units, with one unit assigned to each take-profit level.
"""

import argparse
import csv
import re
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Mapping, Sequence

from adaptive_method import classify_adaptive_setup
from signal_engine import FrameAnalysis, analyze_frames


Bar = Mapping[str, object]
DEFAULT_DATA_DIR = Path(__file__).resolve().parent / "data" / "candles"
DEFAULT_REPORT_DIR = Path(__file__).resolve().parent / "data" / "reports"
AL_BROOKS_BREAKOUT_SETUPS = {
    "trend_continuation",
    "range_breakout",
    "transition_breakout",
}


@dataclass(frozen=True)
class LimSignal:
    timestamp: datetime
    index: str
    direction: str
    entry: float
    anchor: float
    trigger_level: float
    strength: float
    al_brooks_setup: str | None


def _bar_time(bar: Bar) -> datetime:
    return datetime.fromisoformat(str(bar["timestamp"]))


def discover_session_files(
    month: str,
    data_dir: Path = DEFAULT_DATA_DIR,
) -> dict[date, Path]:
    if not re.fullmatch(r"\d{4}-\d{2}", month):
        raise ValueError("month must use YYYY-MM format")
    month_key = month.replace("-", "")
    files = list(data_dir.glob(f"market_day_1minute_{month_key}*.csv"))
    files.extend(data_dir.glob(f"today_1minute_{month_key}*.csv"))
    sessions: dict[date, Path] = {}
    for path in sorted(files):
        match = re.search(r"(\d{8})", path.name)
        if match is None:
            continue
        session_date = datetime.strptime(match.group(1), "%Y%m%d").date()
        if session_date.strftime("%Y-%m") == month:
            current = sessions.get(session_date)
            if current is None or path.name.startswith("market_day_"):
                sessions[session_date] = path
    return sessions


def load_index_bars(path: Path, session_date: date) -> dict[str, list[dict[str, object]]]:
    by_index: dict[str, dict[tuple[str, str], dict[str, object]]] = defaultdict(dict)
    with path.open("r", newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            if (
                row.get("option_type") != "INDEX"
                or not row.get("timestamp", "").startswith(session_date.isoformat())
                or row.get("partial") == "1"
            ):
                continue
            token = row.get("instrument_token", "")
            timestamp = row["timestamp"]
            by_index[row["index"]][(token, timestamp)] = {
                "timestamp": timestamp,
                "open": float(row["open"]),
                "high": float(row["high"]),
                "low": float(row["low"]),
                "close": float(row["close"]),
                "volume": float(row.get("volume") or 0),
            }

    return {
        index: sorted(rows.values(), key=lambda bar: str(bar["timestamp"]))
        for index, rows in by_index.items()
    }


def aggregate_five_minute_bars(
    one_minute_bars: Sequence[Bar],
) -> list[dict[str, object]]:
    if not one_minute_bars:
        return []
    session_open = _bar_time(one_minute_bars[0])
    groups: dict[int, list[Bar]] = defaultdict(list)
    for bar in one_minute_bars:
        elapsed = int((_bar_time(bar) - session_open).total_seconds() // 60)
        groups[elapsed // 5].append(bar)

    aggregated = []
    for group in groups.values():
        group.sort(key=lambda bar: str(bar["timestamp"]))
        timestamps = [_bar_time(bar) for bar in group]
        if len(group) != 5 or any(
            current - previous != timedelta(minutes=1)
            for previous, current in zip(timestamps, timestamps[1:])
        ):
            continue
        aggregated.append({
            "timestamp": (timestamps[-1] + timedelta(minutes=1)).isoformat(sep=" "),
            "open": float(group[0]["open"]),
            "high": max(float(bar["high"]) for bar in group),
            "low": min(float(bar["low"]) for bar in group),
            "close": float(group[-1]["close"]),
            "volume": sum(float(bar.get("volume") or 0) for bar in group),
        })
    return sorted(aggregated, key=lambda bar: str(bar["timestamp"]))


def _reference_level(
    bar: Bar,
    direction: str,
    level_mode: str,
) -> float:
    if level_mode == "close":
        return float(bar["close"])
    if level_mode == "body":
        return float(bar["open"])
    if level_mode == "extreme":
        return float(bar["high"] if direction == "long" else bar["low"])
    raise ValueError(f"Unsupported trigger level: {level_mode}")


def generate_lim_signals(
    index: str,
    bars: Sequence[Bar],
    frames: Sequence[FrameAnalysis | None],
    *,
    level_mode: str = "close",
    anchor_mode: str = "close",
    start_time: time = time(9, 30),
    end_time: time = time(15, 20),
    trade_mode: str = "both",
) -> list[LimSignal]:
    if len(bars) != len(frames):
        raise ValueError("Each 5-minute bar must have one analysis frame")
    if level_mode not in {"close", "body", "extreme"}:
        raise ValueError("level_mode must be close, body, or extreme")
    if anchor_mode not in {"close", "extreme"}:
        raise ValueError("anchor_mode must be close or extreme")
    if trade_mode not in {"both", "long", "short"}:
        raise ValueError("trade_mode must be both, long, or short")

    pending_red: float | None = None
    pending_green: float | None = None
    signals = []
    for bar, frame in zip(bars, frames):
        open_price = float(bar["open"])
        high = float(bar["high"])
        low = float(bar["low"])
        close = float(bar["close"])
        signal_direction: str | None = None
        trigger_level: float | None = None

        if close > open_price:
            if pending_red is not None and close > pending_red:
                signal_direction = "long"
                trigger_level = pending_red
            pending_red = None
            pending_green = _reference_level(bar, "short", level_mode)
        elif close < open_price:
            if pending_green is not None and close < pending_green:
                signal_direction = "short"
                trigger_level = pending_green
            pending_green = None
            pending_red = _reference_level(bar, "long", level_mode)
        else:
            pending_red = None
            pending_green = None

        if signal_direction is None:
            continue
        if trade_mode != "both" and signal_direction != trade_mode:
            continue

        timestamp = _bar_time(bar)
        if not start_time <= timestamp.time() <= end_time:
            continue

        anchor = close
        if anchor_mode == "extreme":
            anchor = high if signal_direction == "long" else low
        option_type = "CE" if signal_direction == "long" else "PE"
        al_brooks_setup = (
            classify_adaptive_setup(frame, option_type)
            if frame is not None
            else None
        )
        candle_range = high - low
        strength = (
            abs(close - open_price) / candle_range
            if candle_range > 0
            else 0.0
        )
        signals.append(LimSignal(
            timestamp=timestamp,
            index=index,
            direction=signal_direction,
            entry=close,
            anchor=anchor,
            trigger_level=trigger_level,
            strength=strength,
            al_brooks_setup=al_brooks_setup,
        ))
    return signals


def simulate_trade(
    signal: LimSignal,
    one_minute_bars: Sequence[Bar],
    *,
    stop_points: float,
    target_1_points: float,
    target_2_points: float,
) -> dict[str, object]:
    if stop_points <= 0 or target_1_points <= 0 or target_2_points <= target_1_points:
        raise ValueError("stop must be positive and target 2 must exceed target 1")
    is_long = signal.direction == "long"
    if is_long:
        stop = signal.anchor - stop_points
        target_1 = signal.anchor + target_1_points
        target_2 = signal.anchor + target_2_points
    else:
        stop = signal.anchor + stop_points
        target_1 = signal.anchor - target_1_points
        target_2 = signal.anchor - target_2_points

    remaining_units = 2
    realized_points = 0.0
    target_1_hit = False
    target_2_hit = False
    stop_units = 0
    ambiguous_stop_target_bar = False
    exit_reason = "SESSION_CLOSE"
    exit_time: datetime | None = None
    exit_price: float | None = None
    future_bars = [
        bar for bar in one_minute_bars
        if _bar_time(bar) >= signal.timestamp
    ]
    if not future_bars:
        raise ValueError(
            f"No one-minute exit bars after signal at {signal.timestamp}"
        )

    for bar in future_bars:
        bar_time = _bar_time(bar)
        open_price = float(bar["open"])
        high = float(bar["high"])
        low = float(bar["low"])
        close = float(bar["close"])
        stop_touched = low <= stop if is_long else high >= stop
        if stop_touched and remaining_units:
            target_touched = (
                high >= target_1 if is_long else low <= target_1
            )
            ambiguous_stop_target_bar = target_touched
            stop_fill = min(stop, open_price) if is_long else max(stop, open_price)
            realized_points += (
                (stop_fill - signal.entry) if is_long else (signal.entry - stop_fill)
            ) * remaining_units
            stop_units = remaining_units
            remaining_units = 0
            exit_reason = "STOP_AFTER_T1" if target_1_hit else "STOP"
            exit_time = bar_time + timedelta(minutes=1)
            exit_price = stop_fill
            break

        target_1_touched = high >= target_1 if is_long else low <= target_1
        target_2_touched = high >= target_2 if is_long else low <= target_2
        if target_1_touched and not target_1_hit:
            realized_points += (
                (target_1 - signal.entry)
                if is_long
                else (signal.entry - target_1)
            )
            remaining_units -= 1
            target_1_hit = True
            exit_time = bar_time + timedelta(minutes=1)
            exit_price = target_1
            exit_reason = "TARGET_1_PARTIAL"
        if target_2_touched and remaining_units:
            realized_points += (
                (target_2 - signal.entry)
                if is_long
                else (signal.entry - target_2)
            ) * remaining_units
            target_2_hit = True
            remaining_units = 0
            exit_time = bar_time + timedelta(minutes=1)
            exit_price = target_2
            exit_reason = "TARGET_2"
            break

        if bar_time.date() != signal.timestamp.date():
            break
        if bar is future_bars[-1] and remaining_units:
            realized_points += (
                (close - signal.entry) if is_long else (signal.entry - close)
            ) * remaining_units
            exit_time = bar_time + timedelta(minutes=1)
            exit_price = close
            exit_reason = "SESSION_CLOSE"

    if exit_time is None or exit_price is None:
        raise ValueError(f"Unable to resolve exit for signal at {signal.timestamp}")
    return {
        "EntryTime": signal.timestamp.strftime("%Y-%m-%d %H:%M:%S"),
        "ExitTime": exit_time.strftime("%Y-%m-%d %H:%M:%S"),
        "Index": signal.index,
        "Direction": signal.direction.upper(),
        "EntryPrice": round(signal.entry, 2),
        "AnchorPrice": round(signal.anchor, 2),
        "TriggerLevel": round(signal.trigger_level, 2),
        "StopPrice": round(stop, 2),
        "Target1Price": round(target_1, 2),
        "Target2Price": round(target_2, 2),
        "ExitPrice": round(exit_price, 2),
        "ExitReason": exit_reason,
        "Target1Hit": target_1_hit,
        "Target2Hit": target_2_hit,
        "UnitsAtTarget1": int(target_1_hit),
        "UnitsAtTarget2": int(target_2_hit),
        "UnitsStopped": stop_units,
        "AmbiguousStopTargetBar": ambiguous_stop_target_bar,
        "TradePoints": round(realized_points / 2, 2),
        "TotalPointsForTwoUnits": round(realized_points, 2),
        "StopDistancePoints": stop_points,
        "LIMStrength": round(signal.strength, 4),
        "AlBrooksSetup": signal.al_brooks_setup or "",
    }


def simulate_portfolio(
    signals: Sequence[LimSignal],
    one_minute_by_index: Mapping[str, Sequence[Bar]],
    *,
    strategy: str,
    stop_points: float,
    target_1_points: float,
    target_2_points: float,
) -> list[dict[str, object]]:
    by_time: dict[datetime, list[LimSignal]] = defaultdict(list)
    for signal in signals:
        by_time[signal.timestamp].append(signal)

    trades: list[dict[str, object]] = []
    occupied_until: datetime | None = None
    for timestamp in sorted(by_time):
        if occupied_until is not None and timestamp <= occupied_until:
            continue
        signal = min(
            by_time[timestamp],
            key=lambda item: (-item.strength, item.index, item.direction),
        )
        trade = simulate_trade(
            signal,
            one_minute_by_index[signal.index],
            stop_points=stop_points,
            target_1_points=target_1_points,
            target_2_points=target_2_points,
        )
        trade["Date"] = timestamp.date().isoformat()
        trade["Strategy"] = strategy
        trade["StopProfile"] = f"SL{stop_points:g}"
        occupied_until = datetime.fromisoformat(str(trade["ExitTime"]))
        trades.append(trade)
    return trades


def _summary_row(
    trades: Sequence[Mapping[str, object]],
    *,
    strategy: str,
    stop_profile: str,
    session: str,
) -> dict[str, object]:
    ordered = sorted(
        trades,
        key=lambda trade: (str(trade["EntryTime"]), str(trade["Index"])),
    )
    points = [float(trade["TradePoints"]) for trade in ordered]
    equity = 0.0
    peak = 0.0
    max_drawdown = 0.0
    for result in points:
        equity += result
        peak = max(peak, equity)
        max_drawdown = max(max_drawdown, peak - equity)
    count = len(ordered)
    wins = sum(result > 0 for result in points)
    return {
        "Date": session,
        "Strategy": strategy,
        "StopProfile": stop_profile,
        "Trades": count,
        "Wins": wins,
        "Losses": count - wins,
        "WinRatePct": round(100 * wins / count, 2) if count else 0.0,
        "TotalTradePoints": round(sum(points), 2),
        "ExpectancyPoints": round(sum(points) / count, 2) if count else 0.0,
        "MaxDrawdownPoints": round(max_drawdown, 2),
        "Target1Hits": sum(bool(trade["Target1Hit"]) for trade in ordered),
        "Target2Hits": sum(bool(trade["Target2Hit"]) for trade in ordered),
        "StopExits": sum(
            str(trade["ExitReason"]).startswith("STOP")
            for trade in ordered
        ),
        "AmbiguousStopTargetBars": sum(
            bool(trade["AmbiguousStopTargetBar"])
            for trade in ordered
        ),
    }


def _parse_time(value: str) -> time:
    try:
        return datetime.strptime(value, "%H:%M").time()
    except ValueError as error:
        raise argparse.ArgumentTypeError("time must use HH:MM format") from error


def run_backtest(
    *,
    month: str = "2026-11",
    data_dir: Path = DEFAULT_DATA_DIR,
    output_dir: Path = DEFAULT_REPORT_DIR,
    level_mode: str = "close",
    anchor_mode: str = "close",
    start_time: time = time(9, 30),
    end_time: time = time(15, 20),
    trade_mode: str = "both",
    stop_profiles: Sequence[float] = (10.0, 15.0),
    target_1_points: float = 10.0,
    target_2_points: float = 20.0,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    sessions = discover_session_files(month, data_dir)
    if not sessions:
        raise FileNotFoundError(f"No {month} one-minute candle files in {data_dir}")
    if start_time >= end_time:
        raise ValueError("start_time must be earlier than end_time")
    if not stop_profiles or any(value <= 0 for value in stop_profiles):
        raise ValueError("stop profiles must contain positive distances")
    if target_1_points <= 0 or target_2_points <= target_1_points:
        raise ValueError("targets must be positive and target 2 > target 1")

    all_trades: list[dict[str, object]] = []
    session_dates = []
    for session_date, path in sorted(sessions.items()):
        one_minute_by_index = load_index_bars(path, session_date)
        if not one_minute_by_index:
            continue
        session_dates.append(session_date.isoformat())
        signals: list[LimSignal] = []
        for index, one_minute_bars in one_minute_by_index.items():
            five_minute_bars = aggregate_five_minute_bars(one_minute_bars)
            frames = analyze_frames(five_minute_bars, "5m")
            signals.extend(generate_lim_signals(
                index,
                five_minute_bars,
                frames,
                level_mode=level_mode,
                anchor_mode=anchor_mode,
                start_time=start_time,
                end_time=end_time,
                trade_mode=trade_mode,
            ))

        strategy_signals = {
            "LIM 5m": signals,
            "LIM 5m + Al Brooks breakout/trend filter": [
                signal for signal in signals
                if signal.al_brooks_setup in AL_BROOKS_BREAKOUT_SETUPS
            ],
        }
        for strategy, selected_signals in strategy_signals.items():
            for stop_distance in stop_profiles:
                all_trades.extend(simulate_portfolio(
                    selected_signals,
                    one_minute_by_index,
                    strategy=strategy,
                    stop_points=stop_distance,
                    target_1_points=target_1_points,
                    target_2_points=target_2_points,
                ))

    summary: list[dict[str, object]] = []
    strategies = (
        "LIM 5m",
        "LIM 5m + Al Brooks breakout/trend filter",
    )
    for strategy in strategies:
        for stop_distance in stop_profiles:
            profile = f"SL{stop_distance:g}"
            selected = [
                trade for trade in all_trades
                if trade["Strategy"] == strategy
                and trade["StopProfile"] == profile
            ]
            summary.append(_summary_row(
                selected,
                strategy=strategy,
                stop_profile=profile,
                session="ALL",
            ))
            for session in session_dates:
                daily = [
                    trade for trade in selected
                    if trade["Date"] == session
                ]
                summary.append(_summary_row(
                    daily,
                    strategy=strategy,
                    stop_profile=profile,
                    session=session,
                ))

    output_dir.mkdir(parents=True, exist_ok=True)
    month_slug = month.replace("-", "")
    trade_path = output_dir / f"lim_5m_{month_slug}_trades.csv"
    summary_path = output_dir / f"lim_5m_{month_slug}_summary.csv"
    if all_trades:
        trade_fields = list(all_trades[0])
    else:
        trade_fields = [
            "Date", "Strategy", "StopProfile", "EntryTime", "ExitTime",
            "Index", "Direction", "EntryPrice", "AnchorPrice", "TriggerLevel",
            "StopPrice", "Target1Price", "Target2Price", "ExitPrice",
            "ExitReason", "Target1Hit", "Target2Hit", "UnitsAtTarget1",
            "UnitsAtTarget2", "UnitsStopped", "AmbiguousStopTargetBar", "TradePoints",
            "TotalPointsForTwoUnits", "StopDistancePoints", "LIMStrength",
            "AlBrooksSetup",
        ]
    with trade_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=trade_fields)
        writer.writeheader()
        writer.writerows(all_trades)
    with summary_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)

    print(f"Month: {month}; available sessions: {len(session_dates)}")
    print(f"Session dates: {', '.join(session_dates)}")
    print(f"Trigger level: previous opposite-color candle {level_mode}")
    print(f"Anchor: {anchor_mode}; session: {start_time:%H:%M}-{end_time:%H:%M}")
    print(
        f"Targets: {target_1_points:g}/{target_2_points:g}; "
        f"stop profiles: {', '.join(f'{value:g}' for value in stop_profiles)}"
    )
    for row in summary:
        if row["Date"] == "ALL":
            print(
                f"{row['Strategy']} {row['StopProfile']}: "
                f"{row['Trades']} trades, win rate {row['WinRatePct']:.2f}%, "
                f"points/trade {row['ExpectancyPoints']:.2f}, "
                f"total {row['TotalTradePoints']:.2f}, "
                f"max DD {row['MaxDrawdownPoints']:.2f}"
            )
    print(f"Trades CSV: {trade_path}")
    print(f"Summary CSV: {summary_path}")
    return all_trades, summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--month", default="2026-11", help="Month to replay (YYYY-MM)")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_REPORT_DIR)
    parser.add_argument(
        "--trigger-level",
        choices=("close", "body", "extreme"),
        default="close",
        help="Break the prior opposite candle close, body edge, or wick extreme.",
    )
    parser.add_argument(
        "--anchor",
        choices=("close", "extreme"),
        default="close",
        help="Anchor stop/target distances at signal close or signal wick extreme.",
    )
    parser.add_argument("--session-start", type=_parse_time, default=time(9, 30))
    parser.add_argument("--session-end", type=_parse_time, default=time(15, 20))
    parser.add_argument(
        "--trade-mode",
        choices=("both", "long", "short"),
        default="both",
    )
    parser.add_argument(
        "--sl1",
        type=float,
        default=10.0,
        help="First stop-distance profile in index points (default: 10).",
    )
    parser.add_argument(
        "--sl2",
        type=float,
        default=15.0,
        help="Second stop-distance profile in index points (default: 15).",
    )
    parser.add_argument("--tp1", type=float, default=10.0)
    parser.add_argument("--tp2", type=float, default=20.0)
    args = parser.parse_args()
    run_backtest(
        month=args.month,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        level_mode=args.trigger_level,
        anchor_mode=args.anchor,
        start_time=args.session_start,
        end_time=args.session_end,
        trade_mode=args.trade_mode,
        stop_profiles=(args.sl1, args.sl2),
        target_1_points=args.tp1,
        target_2_points=args.tp2,
    )


if __name__ == "__main__":
    main()
