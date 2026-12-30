"""Offline mechanics for the combined-premium Kasliwal strategy."""

from dataclasses import dataclass
from datetime import datetime, time
from statistics import mean
from typing import Mapping, Sequence


ATR_PERIOD = 7
SUPERTREND_FACTOR = 2.0
ENTRY_TIME = time(9, 30)
EXIT_TIME = time(15, 20)
DAILY_LOSS_LIMIT_INR = 3000.0


@dataclass(frozen=True)
class CombinedBar:
    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    supertrend: float | None = None


@dataclass(frozen=True)
class ShortPosition:
    index: str
    expiry: str
    call_strike: float
    put_strike: float
    lot_size: int
    lots: int
    entry_timestamp: datetime
    entry_premium: float
    reentry: bool


@dataclass(frozen=True)
class ClosedTrade:
    position: ShortPosition
    exit_timestamp: datetime
    exit_mark_timestamp: datetime
    exit_premium: float
    pnl_inr: float
    exit_reason: str


def build_combined_bars(
    call_bars: Sequence[Mapping[str, object]],
    put_bars: Sequence[Mapping[str, object]],
) -> list[CombinedBar]:
    puts_by_timestamp = {
        str(bar["timestamp"]): bar
        for bar in put_bars
    }
    combined = []
    for call in call_bars:
        timestamp = str(call["timestamp"])
        put = puts_by_timestamp.get(timestamp)
        if put is None:
            continue
        open_price = float(call["open"]) + float(put["open"])
        close_price = float(call["close"]) + float(put["close"])
        combined.append(CombinedBar(
            timestamp=datetime.fromisoformat(timestamp),
            open=open_price,
            high=max(open_price, close_price),
            low=min(open_price, close_price),
            close=close_price,
        ))
    return sorted(combined, key=lambda bar: bar.timestamp)


def add_supertrend(
    bars: Sequence[CombinedBar],
    period: int = ATR_PERIOD,
    factor: float = SUPERTREND_FACTOR,
) -> list[CombinedBar]:
    if period < 1 or factor <= 0:
        raise ValueError("Supertrend period and factor must be positive")
    if not bars:
        return []

    ordered = sorted(bars, key=lambda bar: bar.timestamp)
    true_ranges = []
    previous_close = None
    for bar in ordered:
        true_ranges.append(
            bar.high - bar.low
            if previous_close is None
            else max(
                bar.high - bar.low,
                abs(bar.high - previous_close),
                abs(bar.low - previous_close),
            )
        )
        previous_close = bar.close

    result: list[CombinedBar] = []
    atr = None
    final_upper = None
    final_lower = None
    previous_direction = 1
    for index, bar in enumerate(ordered):
        if index == period - 1:
            atr = mean(true_ranges[:period])
        elif index >= period:
            atr = (atr * (period - 1) + true_ranges[index]) / period
        if atr is None:
            result.append(bar)
            continue

        source = (bar.high + bar.low + bar.close) / 3
        basic_upper = source + factor * atr
        basic_lower = source - factor * atr
        if final_upper is None or final_lower is None:
            final_upper = basic_upper
            final_lower = basic_lower
            direction = 1
        else:
            previous_bar = ordered[index - 1]
            final_upper = (
                basic_upper
                if basic_upper < final_upper
                or previous_bar.close > final_upper
                else final_upper
            )
            final_lower = (
                basic_lower
                if basic_lower > final_lower
                or previous_bar.close < final_lower
                else final_lower
            )
            if previous_direction == 1:
                direction = (
                    -1 if bar.close > final_upper else 1
                )
            else:
                direction = (
                    1 if bar.close < final_lower else -1
                )
        supertrend = final_lower if direction == -1 else final_upper
        previous_direction = direction
        result.append(CombinedBar(
            timestamp=bar.timestamp,
            open=bar.open,
            high=bar.high,
            low=bar.low,
            close=bar.close,
            supertrend=supertrend,
        ))
    return result


def simulate_short_premium_day(
    bars_by_index: Mapping[str, Sequence[CombinedBar]],
    contract_info: Mapping[str, tuple[str, float, float, int]],
    *,
    lots: int = 1,
    daily_loss_limit_inr: float = DAILY_LOSS_LIMIT_INR,
) -> tuple[list[ClosedTrade], float, bool]:
    if lots < 1 or daily_loss_limit_inr <= 0:
        raise ValueError("Lots and daily loss limit must be positive")

    indexed = {
        index: {bar.timestamp: bar for bar in bars}
        for index, bars in bars_by_index.items()
    }
    timestamps = sorted({
        timestamp
        for bars in indexed.values()
        for timestamp in bars
    })
    positions: dict[str, ShortPosition] = {}
    last_marks: dict[str, tuple[datetime, float]] = {}
    trades: list[ClosedTrade] = []
    realized_pnl = 0.0
    stopped_for_day = False
    daily_loss_stopped = False
    initial_entry_attempted: set[str] = set()
    awaiting_reentry: set[str] = set()

    def open_pnl() -> float:
        return sum(
            (
                position.entry_premium
                - (
                    current_marks[index].close
                    if index in current_marks
                    else last_marks[index][1]
                )
            )
            * position.lot_size
            * position.lots
            for index, position in positions.items()
        )

    def close_position(
        index: str,
        timestamp: datetime,
        premium: float,
        reason: str,
        *,
        mark_timestamp: datetime | None = None,
    ) -> None:
        nonlocal realized_pnl
        position = positions.pop(index)
        pnl = (
            (position.entry_premium - premium)
            * position.lot_size
            * position.lots
        )
        realized_pnl += pnl
        trades.append(ClosedTrade(
            position=position,
            exit_timestamp=timestamp,
            exit_mark_timestamp=mark_timestamp or timestamp,
            exit_premium=premium,
            pnl_inr=round(pnl, 2),
            exit_reason=reason,
        ))

    for timestamp in timestamps:
        current = {
            index: bars[timestamp]
            for index, bars in indexed.items()
            if timestamp in bars
        }
        current_marks = current
        for index, bar in current.items():
            last_marks[index] = (timestamp, bar.close)

        if timestamp.time() >= EXIT_TIME:
            for index in list(positions):
                bar = current.get(index)
                mark_timestamp, last_price = last_marks[index]
                mark = bar.open if bar is not None else last_price
                close_position(
                    index,
                    timestamp,
                    mark,
                    "TIME_EXIT",
                    mark_timestamp=timestamp if bar is not None else mark_timestamp,
                )
            stopped_for_day = True
            continue

        if not stopped_for_day and timestamp.time() == ENTRY_TIME:
            for index, bar in current.items():
                if (
                    index in contract_info
                    and index not in initial_entry_attempted
                    and bar.supertrend is not None
                ):
                    initial_entry_attempted.add(index)
                    expiry, call_strike, put_strike, lot_size = contract_info[index]
                    positions[index] = ShortPosition(
                        index=index,
                        expiry=expiry,
                        call_strike=call_strike,
                        put_strike=put_strike,
                        lot_size=lot_size,
                        lots=lots,
                        entry_timestamp=timestamp,
                        entry_premium=bar.open,
                        reentry=False,
                    )

        for index, bar in current.items():
            if index not in positions or bar.supertrend is None:
                continue
            if bar.close > bar.supertrend:
                close_position(index, timestamp, bar.close, "SUPERTREND_EXIT")
                awaiting_reentry.add(index)

        if realized_pnl + open_pnl() <= -daily_loss_limit_inr:
            stopped_for_day = True
            daily_loss_stopped = True
            for index in list(positions):
                bar = current.get(index)
                mark = bar.close if bar is not None else last_marks[index][1]
                close_position(
                    index,
                    timestamp,
                    mark,
                    "DAILY_MTM_STOP",
                    mark_timestamp=(
                        timestamp if bar is not None else last_marks[index][0]
                    ),
                )

        if not stopped_for_day:
            for index, bar in current.items():
                if index not in contract_info or bar.supertrend is None:
                    continue
                expiry, call_strike, put_strike, lot_size = contract_info[index]
                if (
                    index not in positions
                    and index in awaiting_reentry
                    and bar.close < bar.supertrend
                ):
                    positions[index] = ShortPosition(
                        index=index,
                        expiry=expiry,
                        call_strike=call_strike,
                        put_strike=put_strike,
                        lot_size=lot_size,
                        lots=lots,
                        entry_timestamp=timestamp,
                        entry_premium=bar.close,
                        reentry=True,
                    )
                    awaiting_reentry.discard(index)

            if realized_pnl + open_pnl() <= -daily_loss_limit_inr:
                stopped_for_day = True
                daily_loss_stopped = True
                for index in list(positions):
                    bar = current.get(index)
                    mark = bar.close if bar is not None else last_marks[index][1]
                    close_position(
                        index,
                        timestamp,
                        mark,
                        "DAILY_MTM_STOP",
                        mark_timestamp=(
                            timestamp if bar is not None else last_marks[index][0]
                        ),
                    )
    for index in list(positions):
        timestamp, mark = last_marks[index]
        close_position(
            index,
            timestamp,
            mark,
            "DATA_END_LAST_MARK",
            mark_timestamp=timestamp,
        )
    return trades, round(realized_pnl, 2), daily_loss_stopped
