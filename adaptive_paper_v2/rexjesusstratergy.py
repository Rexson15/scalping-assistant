"""Paper-only Supertrend/RSI confluence strategy.

Signals and ATR risk levels are calculated from 3-minute index candles.
Option premium candles are used only for paper entry/exit prices.
"""

from collections import defaultdict
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from statistics import mean
from typing import Mapping, Sequence


STRATEGY_NAME = "rexjesusstratergy"
SUPERTREND_PERIOD = 10
SUPERTREND_MULTIPLIER = 3.0
RSI_PERIOD = 14
EMA_PERIOD = 50
VOLUME_LOOKBACK = 5
STOP_ATR_MULTIPLIER = 0.8
TARGET_ATR_MULTIPLIER = 1.5
MAX_TRADES_PER_INDEX_PER_DAY = 2
FORCE_EXIT_TIME = time(15, 15)
SESSION_OPEN = time(9, 15)


@dataclass(frozen=True)
class IndicatorBar:
    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float
    atr: float | None
    rsi: float | None
    ema50: float | None
    supertrend_direction: int | None
    previous_five_volume_average: float | None


@dataclass(frozen=True)
class EntrySignal:
    side: str
    index: str
    timestamp: datetime
    index_entry: float
    atr: float
    stop: float
    target: float
    rsi: float
    option_symbol: str
    option_type: str
    option_entry: float
    lot_size: int


@dataclass(frozen=True)
class TradeExit:
    timestamp: datetime
    option_mark_timestamp: datetime
    reason: str
    option_exit: float
    pnl_inr: float


def _ema(values: Sequence[float], period: int) -> list[float | None]:
    result: list[float | None] = [None] * len(values)
    if len(values) < period:
        return result
    current = mean(values[:period])
    result[period - 1] = current
    alpha = 2.0 / (period + 1)
    for index in range(period, len(values)):
        current = alpha * values[index] + (1 - alpha) * current
        result[index] = current
    return result


def _wilder_rsi(
    closes: Sequence[float],
    period: int,
) -> list[float | None]:
    result: list[float | None] = [None] * len(closes)
    if len(closes) <= period:
        return result
    changes = [
        closes[index] - closes[index - 1]
        for index in range(1, len(closes))
    ]
    average_gain = mean(max(change, 0.0) for change in changes[:period])
    average_loss = mean(max(-change, 0.0) for change in changes[:period])

    def value(gain: float, loss: float) -> float:
        if loss == 0:
            return 100.0 if gain > 0 else 50.0
        return 100.0 - 100.0 / (1.0 + gain / loss)

    result[period] = value(average_gain, average_loss)
    for index in range(period + 1, len(closes)):
        change = changes[index - 1]
        average_gain = (
            average_gain * (period - 1) + max(change, 0.0)
        ) / period
        average_loss = (
            average_loss * (period - 1) + max(-change, 0.0)
        ) / period
        result[index] = value(average_gain, average_loss)
    return result


def _wilder_atr(
    bars: Sequence[Mapping[str, object]],
    period: int,
) -> list[float | None]:
    result: list[float | None] = [None] * len(bars)
    if len(bars) < period:
        return result
    true_ranges = []
    previous_close = None
    for bar in bars:
        high = float(bar["high"])
        low = float(bar["low"])
        close = float(bar["close"])
        true_ranges.append(
            high - low
            if previous_close is None
            else max(
                high - low,
                abs(high - previous_close),
                abs(low - previous_close),
            )
        )
        previous_close = close

    current = mean(true_ranges[:period])
    result[period - 1] = current
    for index in range(period, len(bars)):
        current = (
            current * (period - 1) + true_ranges[index]
        ) / period
        result[index] = current
    return result


def _supertrend_directions(
    bars: Sequence[Mapping[str, object]],
    atr_values: Sequence[float | None],
    period: int,
    multiplier: float,
) -> list[int | None]:
    directions: list[int | None] = [None] * len(bars)
    final_upper: list[float | None] = [None] * len(bars)
    final_lower: list[float | None] = [None] * len(bars)
    first_valid = next(
        (index for index, value in enumerate(atr_values) if value is not None),
        None,
    )
    if first_valid is None:
        return directions

    for index in range(first_valid, len(bars)):
        atr = atr_values[index]
        if atr is None:
            continue
        high = float(bars[index]["high"])
        low = float(bars[index]["low"])
        close = float(bars[index]["close"])
        midpoint = (high + low) / 2
        basic_upper = midpoint + multiplier * atr
        basic_lower = midpoint - multiplier * atr

        if index == first_valid:
            final_upper[index] = basic_upper
            final_lower[index] = basic_lower
            directions[index] = 1 if close >= midpoint else -1
            continue

        previous_close = float(bars[index - 1]["close"])
        previous_upper = final_upper[index - 1]
        previous_lower = final_lower[index - 1]
        previous_direction = directions[index - 1]
        if previous_upper is None or previous_lower is None:
            final_upper[index] = basic_upper
            final_lower[index] = basic_lower
            directions[index] = 1 if close >= midpoint else -1
            continue

        upper = (
            basic_upper
            if basic_upper < previous_upper or previous_close > previous_upper
            else previous_upper
        )
        lower = (
            basic_lower
            if basic_lower > previous_lower or previous_close < previous_lower
            else previous_lower
        )
        final_upper[index] = upper
        final_lower[index] = lower
        if previous_direction == -1 and close > previous_upper:
            directions[index] = 1
        elif previous_direction == 1 and close < previous_lower:
            directions[index] = -1
        else:
            directions[index] = previous_direction
    return directions


def calculate_indicators(
    bars: Sequence[Mapping[str, object]],
) -> list[IndicatorBar]:
    ordered = sorted(bars, key=lambda bar: str(bar["timestamp"]))
    closes = [float(bar["close"]) for bar in ordered]
    volumes = [float(bar.get("volume") or 0) for bar in ordered]
    atr_values = _wilder_atr(ordered, SUPERTREND_PERIOD)
    rsi_values = _wilder_rsi(closes, RSI_PERIOD)
    ema_values = _ema(closes, EMA_PERIOD)
    directions = _supertrend_directions(
        ordered,
        atr_values,
        SUPERTREND_PERIOD,
        SUPERTREND_MULTIPLIER,
    )
    result = []
    for index, bar in enumerate(ordered):
        average_volume = (
            mean(volumes[index - VOLUME_LOOKBACK:index])
            if index >= VOLUME_LOOKBACK
            else None
        )
        result.append(IndicatorBar(
            timestamp=datetime.fromisoformat(str(bar["timestamp"])),
            open=float(bar["open"]),
            high=float(bar["high"]),
            low=float(bar["low"]),
            close=closes[index],
            volume=volumes[index],
            atr=atr_values[index],
            rsi=rsi_values[index],
            ema50=ema_values[index],
            supertrend_direction=directions[index],
            previous_five_volume_average=average_volume,
        ))
    return result


def entry_side(
    previous: IndicatorBar,
    current: IndicatorBar,
    *,
    option_volume: float | None,
    option_previous_five_volume_average: float | None,
) -> str | None:
    if (
        previous.rsi is None
        or current.rsi is None
        or previous.ema50 is None
        or current.atr is None
        or current.supertrend_direction is None
        or option_volume is None
        or option_previous_five_volume_average is None
        or current.timestamp.time() >= FORCE_EXIT_TIME
        or option_volume <= option_previous_five_volume_average
    ):
        return None

    bullish = (
        current.supertrend_direction == 1
        and previous.rsi <= 40
        and 40 < current.rsi < 70
        and previous.close > previous.ema50
    )
    if bullish:
        return "CE"

    bearish = (
        current.supertrend_direction == -1
        and previous.rsi >= 60
        and 30 < current.rsi < 60
        and previous.close < previous.ema50
    )
    if bearish:
        return "PE"
    return None


def exit_reason(
    side: str,
    position_stop: float,
    position_target: float,
    previous: IndicatorBar,
    current: IndicatorBar,
) -> str | None:
    if side not in ("CE", "PE"):
        raise ValueError("side must be CE or PE")
    if side == "CE":
        if current.low <= position_stop:
            return "STOP"
        if current.high >= position_target:
            return "TARGET"
        if current.supertrend_direction == -1:
            return "SUPERTREND_SELL"
        if (
            previous.rsi is not None
            and current.rsi is not None
            and previous.rsi >= 70
            and current.rsi < 70
        ):
            return "RSI_PROFIT_EXIT"
    else:
        if current.high >= position_stop:
            return "STOP"
        if current.low <= position_target:
            return "TARGET"
        if current.supertrend_direction == 1:
            return "SUPERTREND_BUY"
        if (
            previous.rsi is not None
            and current.rsi is not None
            and previous.rsi <= 30
            and current.rsi > 30
        ):
            return "RSI_PROFIT_EXIT"
    if current.timestamp.time() >= FORCE_EXIT_TIME:
        return "TIME_EXIT"
    return None


def aggregate_three_minute_bars(
    rows: Sequence[Mapping[str, object]],
) -> list[dict[str, object]]:
    grouped: dict[
        tuple[int, date, int],
        dict[int, Mapping[str, object]],
    ] = defaultdict(dict)
    metadata: dict[tuple[int, date, int], Mapping[str, object]] = {}
    for row in rows:
        if int(row.get("partial") or 0):
            continue
        timestamp = datetime.fromisoformat(str(row["timestamp"]))
        session_start = datetime.combine(timestamp.date(), SESSION_OPEN)
        minute_offset = int((timestamp - session_start).total_seconds() // 60)
        if minute_offset < 0:
            continue
        bucket = minute_offset // 3
        key = (int(row["instrument_token"]), timestamp.date(), bucket)
        grouped[key][minute_offset % 3] = row
        metadata[key] = row

    result = []
    for key, minutes in grouped.items():
        if set(minutes) != {0, 1, 2}:
            continue
        first = minutes[0]
        middle = minutes[1]
        last = minutes[2]
        timestamps = [
            datetime.fromisoformat(str(minutes[offset]["timestamp"]))
            for offset in range(3)
        ]
        if any(
            timestamps[index] - timestamps[index - 1] != timedelta(minutes=1)
            for index in (1, 2)
        ):
            continue
        end_time = timestamps[0] + timedelta(minutes=3)
        row_metadata = metadata[key]
        result.append({
            "timestamp": end_time.strftime("%Y-%m-%d %H:%M:%S"),
            "instrument_token": key[0],
            "index": str(row_metadata["index"]),
            "symbol": str(row_metadata["symbol"]),
            "expiry": str(row_metadata.get("expiry") or ""),
            "strike": float(row_metadata.get("strike") or 0),
            "option_type": str(row_metadata["option_type"]),
            "lot_size": int(row_metadata.get("lot_size") or 0),
            "open": float(first["open"]),
            "high": max(float(minutes[offset]["high"]) for offset in range(3)),
            "low": min(float(minutes[offset]["low"]) for offset in range(3)),
            "close": float(last["close"]),
            "volume": sum(float(minutes[offset].get("volume") or 0) for offset in range(3)),
            "partial": 0,
        })
    return sorted(
        result,
        key=lambda bar: (
            str(bar["timestamp"]),
            str(bar["index"]),
            int(bar["instrument_token"]),
        ),
    )


class RexJesusPaperTrader:
    """Single-position paper execution and per-index daily trade cap."""

    def __init__(self, lots: int = 1) -> None:
        if lots < 1:
            raise ValueError("lots must be positive")
        self.lots = lots
        self.position: EntrySignal | None = None
        self.trades_per_day: dict[tuple[date, str], int] = {}

    def can_enter(self, index: str, trading_date: date) -> bool:
        return (
            self.position is None
            and self.trades_per_day.get((trading_date, index), 0)
            < MAX_TRADES_PER_INDEX_PER_DAY
        )

    def open(
        self,
        *,
        index: str,
        side: str,
        timestamp: datetime,
        index_entry: float,
        atr: float,
        rsi: float,
        option_symbol: str,
        option_entry: float,
        lot_size: int,
    ) -> EntrySignal:
        if side not in ("CE", "PE"):
            raise ValueError("side must be CE or PE")
        if atr <= 0 or option_entry <= 0 or lot_size <= 0:
            raise ValueError("ATR, option entry, and lot size must be positive")
        if not self.can_enter(index, timestamp.date()):
            raise RuntimeError("The position or daily trade limit blocks entry")
        risk = STOP_ATR_MULTIPLIER * atr
        reward = TARGET_ATR_MULTIPLIER * atr
        if side == "CE":
            stop, target = index_entry - risk, index_entry + reward
        else:
            stop, target = index_entry + risk, index_entry - reward
        position = EntrySignal(
            side=side,
            index=index,
            timestamp=timestamp,
            index_entry=index_entry,
            atr=atr,
            stop=stop,
            target=target,
            rsi=rsi,
            option_symbol=option_symbol,
            option_type=side,
            option_entry=option_entry,
            lot_size=lot_size,
        )
        self.position = position
        key = (timestamp.date(), index)
        self.trades_per_day[key] = self.trades_per_day.get(key, 0) + 1
        return position

    def close(
        self,
        timestamp: datetime,
        option_exit: float,
        reason: str,
        *,
        option_mark_timestamp: datetime | None = None,
    ) -> TradeExit:
        if self.position is None:
            raise RuntimeError("Cannot close without an open position")
        if option_exit <= 0:
            raise ValueError("option_exit must be positive")
        position = self.position
        pnl = (
            (option_exit - position.option_entry)
            * position.lot_size
            * self.lots
        )
        self.position = None
        return TradeExit(
            timestamp=timestamp,
            option_mark_timestamp=option_mark_timestamp or timestamp,
            reason=reason,
            option_exit=option_exit,
            pnl_inr=round(pnl, 2),
        )


class RexJesusEngine:
    def __init__(self, lots: int = 1) -> None:
        self.trader = RexJesusPaperTrader(lots)
        self.index_history: dict[str, list[dict[str, object]]] = defaultdict(list)
        self.index_indicators: dict[str, list[IndicatorBar]] = {}
        self.option_history: dict[int, list[dict[str, object]]] = defaultdict(list)
        self._seen_index_bars: set[tuple[str, str]] = set()
        self._seen_option_bars: set[tuple[int, str]] = set()

    @staticmethod
    def _expiry(value: object, trading_date: date) -> date | None:
        text = str(value or "")
        try:
            expiry = date.fromisoformat(text[:10])
        except ValueError:
            return None
        return expiry if expiry >= trading_date else None

    def _select_option(
        self,
        index: str,
        side: str,
        timestamp: datetime,
        spot: float,
        current_option_bars: Sequence[Mapping[str, object]],
    ) -> Mapping[str, object] | None:
        eligible = [
            bar
            for bar in current_option_bars
            if bar["index"] == index
            and bar["option_type"] == side
            and str(bar["timestamp"]) == timestamp.strftime(
                "%Y-%m-%d %H:%M:%S"
            )
            and self._expiry(bar.get("expiry"), timestamp.date()) is not None
            and float(bar.get("lot_size") or 0) > 0
        ]
        if not eligible:
            return None
        nearest_expiry = min(
            self._expiry(bar.get("expiry"), timestamp.date())
            for bar in eligible
        )
        same_expiry = [
            bar
            for bar in eligible
            if self._expiry(bar.get("expiry"), timestamp.date())
            == nearest_expiry
        ]
        return min(
            same_expiry,
            key=lambda bar: (
                abs(float(bar["strike"]) - spot),
                str(bar["symbol"]),
            ),
        )

    def _prior_option_volume_average(
        self,
        option_token: int,
        timestamp: datetime,
    ) -> float | None:
        session_first_close = datetime.combine(
            timestamp.date(),
            SESSION_OPEN,
        ) + timedelta(minutes=3)
        earliest_required = timestamp - timedelta(
            minutes=3 * VOLUME_LOOKBACK
        )
        if earliest_required < session_first_close:
            return None
        by_timestamp = {
            str(bar["timestamp"]): float(bar.get("volume") or 0)
            for bar in self.option_history.get(option_token, [])
        }
        prior_volumes = [
            by_timestamp.get(
                (timestamp - timedelta(minutes=3 * offset)).strftime(
                    "%Y-%m-%d %H:%M:%S"
                ),
                0.0,
            )
            for offset in range(1, VOLUME_LOOKBACK + 1)
        ]
        return mean(prior_volumes)

    def process(
        self,
        timestamp: datetime,
        index_bars: Sequence[Mapping[str, object]],
        option_bars: Sequence[Mapping[str, object]],
        *,
        allow_trades: bool,
    ) -> list[tuple[str, object]]:
        events: list[tuple[str, object]] = []
        current_options: dict[tuple[str, str], list[Mapping[str, object]]] = (
            defaultdict(list)
        )
        for bar in option_bars:
            token = int(bar["instrument_token"])
            key = (token, str(bar["timestamp"]))
            if key not in self._seen_option_bars:
                self._seen_option_bars.add(key)
                self.option_history[token].append(dict(bar))
            if str(bar["timestamp"]) == timestamp.strftime(
                "%Y-%m-%d %H:%M:%S"
            ):
                current_options[(str(bar["index"]), str(bar["option_type"]))].append(bar)

        updated_indices: set[str] = set()
        for bar in index_bars:
            index = str(bar["index"])
            key = (index, str(bar["timestamp"]))
            if key in self._seen_index_bars:
                continue
            self._seen_index_bars.add(key)
            self.index_history[index].append(dict(bar))
            updated_indices.add(index)
            self.index_indicators[index] = calculate_indicators(
                self.index_history[index]
            )

        position = self.trader.position
        if position is not None and position.index in updated_indices:
            indicator_history = self.index_indicators[position.index]
            if len(indicator_history) >= 2:
                previous, current = indicator_history[-2:]
                underlying = next(
                    bar
                    for bar in index_bars
                    if bar["index"] == position.index
                    and str(bar["timestamp"])
                    == timestamp.strftime("%Y-%m-%d %H:%M:%S")
                )
                reason = exit_reason(
                    position.side,
                    position.stop,
                    position.target,
                    previous,
                    current,
                )
                if reason is not None:
                    option_bar = next(
                        (
                            bar
                            for bar in option_bars
                            if bar["symbol"] == position.option_symbol
                            and str(bar["timestamp"])
                            == timestamp.strftime("%Y-%m-%d %H:%M:%S")
                        ),
                        None,
                    )
                    if option_bar is not None:
                        exit_event = self.trader.close(
                            timestamp,
                            float(option_bar["close"]),
                            reason,
                        )
                        events.append(("EXIT", exit_event))
                    else:
                        recent_option_bars = [
                            bar
                            for bars in self.option_history.values()
                            for bar in bars
                            if bar["symbol"] == position.option_symbol
                            and datetime.fromisoformat(
                                str(bar["timestamp"])
                            ) <= timestamp
                        ]
                        last_option_bar = max(
                            recent_option_bars,
                            key=lambda bar: str(bar["timestamp"]),
                            default=None,
                        )
                        if last_option_bar is None:
                            events.append((
                                "EXIT_WAITING_FOR_OPTION_BAR",
                                position.option_symbol,
                            ))
                        else:
                            mark_timestamp = datetime.fromisoformat(
                                str(last_option_bar["timestamp"])
                            )
                            exit_event = self.trader.close(
                                timestamp,
                                float(last_option_bar["close"]),
                                f"{reason}_LAST_MARK",
                                option_mark_timestamp=mark_timestamp,
                            )
                            events.append(("EXIT", exit_event))
                    return events

        if (
            not allow_trades
            or self.trader.position is not None
            or timestamp.time() >= FORCE_EXIT_TIME
        ):
            return events

        entry_candidates: list[tuple[float, EntrySignal]] = []
        for index in sorted(updated_indices):
            trading_date = timestamp.date()
            if not self.trader.can_enter(index, trading_date):
                continue
            history = self.index_indicators[index]
            if len(history) < 2:
                continue
            previous, current = history[-2:]
            spot = current.close
            for side in ("CE", "PE"):
                option_bar = self._select_option(
                    index,
                    side,
                    timestamp,
                    spot,
                    current_options.get((index, side), []),
                )
                if option_bar is None:
                    continue
                option_token = int(option_bar["instrument_token"])
                average_volume = self._prior_option_volume_average(
                    option_token,
                    timestamp,
                )
                proposed_side = entry_side(
                    previous,
                    current,
                    option_volume=float(option_bar.get("volume") or 0),
                    option_previous_five_volume_average=average_volume,
                )
                if (
                    proposed_side != side
                    or current.atr is None
                    or current.rsi is None
                ):
                    continue
                position = EntrySignal(
                    side=side,
                    index=index,
                    timestamp=timestamp,
                    index_entry=spot,
                    atr=current.atr,
                    stop=(
                        spot - STOP_ATR_MULTIPLIER * current.atr
                        if side == "CE"
                        else spot + STOP_ATR_MULTIPLIER * current.atr
                    ),
                    target=(
                        spot + TARGET_ATR_MULTIPLIER * current.atr
                        if side == "CE"
                        else spot - TARGET_ATR_MULTIPLIER * current.atr
                    ),
                    rsi=current.rsi,
                    option_symbol=str(option_bar["symbol"]),
                    option_type=side,
                    option_entry=float(option_bar["close"]),
                    lot_size=int(option_bar["lot_size"]),
                )
                relative_volume = (
                    float(option_bar.get("volume") or 0) / average_volume
                    if average_volume and average_volume > 0
                    else float(option_bar.get("volume") or 0)
                )
                entry_candidates.append((relative_volume, position))

        if entry_candidates:
            _, selected = max(
                entry_candidates,
                key=lambda candidate: (
                    candidate[0],
                    candidate[1].index,
                    candidate[1].option_symbol,
                ),
            )
            opened = self.trader.open(
                index=selected.index,
                side=selected.side,
                timestamp=selected.timestamp,
                index_entry=selected.index_entry,
                atr=selected.atr,
                rsi=selected.rsi,
                option_symbol=selected.option_symbol,
                option_entry=selected.option_entry,
                lot_size=selected.lot_size,
            )
            events.append(("ENTRY", opened))
        return events
