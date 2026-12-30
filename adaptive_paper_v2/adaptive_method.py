from dataclasses import dataclass
from datetime import datetime
from typing import Mapping, Sequence

from option_selection import is_within_spot_range
from signal_engine import FrameAnalysis


Bar = Mapping[str, object]

BREAKOUT_SETUPS = {"Bullish breakout", "Bearish breakout"}
FAILED_BREAKOUT_SETUPS = {
    "Failed upside breakout",
    "Failed downside breakout",
}


@dataclass(frozen=True)
class AdaptiveCandidate:
    regime: str
    direction: str
    setup: str
    entry: float
    stop: float
    target_1: float
    target_2: float
    relative_volume: float | None


def _desired_direction(option_type: str) -> str:
    direction = {"CE": "bullish", "PE": "bearish"}.get(option_type)
    if direction is None:
        raise ValueError("option_type must be CE or PE")
    return direction


def classify_adaptive_setup(
    index_frame: FrameAnalysis,
    option_type: str,
) -> str | None:
    direction = _desired_direction(option_type)
    if (
        not index_frame.setup_triggered
        or index_frame.setup_direction != direction
    ):
        return None

    if (
        index_frame.market_state == "trend"
        and index_frame.always_in_direction == direction
    ):
        return "trend_continuation"

    if index_frame.market_state == "trading_range":
        if index_frame.setup in FAILED_BREAKOUT_SETUPS:
            return "range_reversal"
        if index_frame.setup in BREAKOUT_SETUPS:
            return "range_breakout"

    if (
        index_frame.market_state == "unclear_trend"
        and index_frame.setup in BREAKOUT_SETUPS
    ):
        return "transition_breakout"

    return None


def has_recent_liquidity_sweep_and_break(
    index_bars: Sequence[Bar],
    direction: str,
) -> bool:
    """Require a confirmed two-bar swing sweep followed by a close through it."""
    if direction not in ("bullish", "bearish"):
        raise ValueError("direction must be bullish or bearish")

    current_index = len(index_bars) - 1
    if current_index < 7:
        return False

    first_sweep = max(0, current_index - 5)
    for sweep_index in range(first_sweep, current_index):
        pivot_level = None
        pivot_start = max(2, sweep_index - 20)
        for pivot_index in range(pivot_start, sweep_index - 2):
            pivot_value = float(
                index_bars[pivot_index]["low" if direction == "bullish" else "high"]
            )
            previous_values = [
                float(index_bars[position]["low" if direction == "bullish" else "high"])
                for position in range(pivot_index - 2, pivot_index)
            ]
            following_values = [
                float(index_bars[position]["low" if direction == "bullish" else "high"])
                for position in range(pivot_index + 1, pivot_index + 3)
            ]
            if direction == "bullish":
                confirmed = (
                    pivot_value < min(previous_values)
                    and pivot_value <= min(following_values)
                )
            else:
                confirmed = (
                    pivot_value > max(previous_values)
                    and pivot_value >= max(following_values)
                )
            if confirmed:
                pivot_level = pivot_value

        if pivot_level is None:
            continue

        sweep = index_bars[sweep_index]
        sweep_high = float(sweep["high"])
        sweep_low = float(sweep["low"])
        sweep_close = float(sweep["close"])
        if direction == "bullish":
            swept_and_reclaimed = (
                sweep_low < pivot_level and sweep_close > pivot_level
            )
        else:
            swept_and_reclaimed = (
                sweep_high > pivot_level and sweep_close < pivot_level
            )
        if not swept_and_reclaimed:
            continue

        for break_index in range(
            sweep_index + 1,
            min(current_index + 1, sweep_index + 4),
        ):
            if current_index - break_index > 2:
                continue
            break_close = float(index_bars[break_index]["close"])
            if (
                direction == "bullish"
                and break_close > sweep_high
            ) or (
                direction == "bearish"
                and break_close < sweep_low
            ):
                return True

    return False


def build_adaptive_candidate(
    index_frame: FrameAnalysis,
    option_frame: FrameAnalysis,
    option_type: str,
    strike: float,
) -> AdaptiveCandidate | None:
    regime = classify_adaptive_setup(index_frame, option_type)
    if regime is None or index_frame.close is None:
        return None
    if not is_within_spot_range(strike, index_frame.close):
        return None
    if (
        option_frame.setup_direction != "bullish"
        or option_frame.close is None
        or option_frame.entry_trigger is None
        or option_frame.stop_loss is None
        or option_frame.close < option_frame.entry_trigger
        or option_frame.entry_trigger <= option_frame.stop_loss
    ):
        return None

    entry = option_frame.entry_trigger
    stop = option_frame.stop_loss
    risk = entry - stop
    return AdaptiveCandidate(
        regime=regime,
        direction=_desired_direction(option_type),
        setup=index_frame.setup or "unknown",
        entry=entry,
        stop=stop,
        target_1=entry + risk,
        target_2=entry + 2 * risk,
        relative_volume=option_frame.volume_ratio,
    )


def _confirmed_swing_low(
    bars: Sequence[Bar],
    index: int,
) -> float | None:
    if index < 2:
        return None

    previous_low = float(bars[index - 2]["low"])
    swing_low = float(bars[index - 1]["low"])
    current_low = float(bars[index]["low"])
    if swing_low < previous_low and swing_low <= current_low:
        return swing_low
    return None


class AdaptiveExitTracker:
    def __init__(
        self,
        timestamp: datetime,
        entry: float,
        stop: float,
        target_1: float,
        target_2: float,
        initial_bars: Sequence[Bar] = (),
        protect_at_t1: bool = False,
    ) -> None:
        self.timestamp = timestamp
        self.entry = entry
        self.stop = stop
        self.target_1 = target_1
        self.target_2 = target_2
        self.protect_at_t1 = protect_at_t1
        self.bars = list(initial_bars)
        self.target_1_hit = False
        self.target_2_hit = False
        self.trailing_stop: float | None = None
        self.last_close: float | None = None
        self.last_timestamp: datetime | None = None
        self.outcome: tuple[str, float, bool, bool, datetime] | None = None
        self._ended = False

    def update(
        self,
        bar: Bar,
    ) -> tuple[str, float, bool, bool, datetime] | None:
        if self.outcome is not None or self._ended:
            return self.outcome

        self.bars.append(bar)
        current = datetime.fromisoformat(str(bar["timestamp"]))
        if current <= self.timestamp:
            return None
        if current.date() != self.timestamp.date():
            self._ended = True
            return None

        self.last_close = float(bar["close"])
        self.last_timestamp = current
        high = float(bar["high"])
        low = float(bar["low"])

        if self.trailing_stop is None:
            if low <= self.stop:
                self.outcome = (
                    "STOP",
                    self.stop - self.entry,
                    self.target_1_hit,
                    False,
                    current,
                )
                return self.outcome
            if high >= self.target_1:
                self.target_1_hit = True
            if high >= self.target_2:
                self.target_1_hit = True
                self.target_2_hit = True
                swing_low = _confirmed_swing_low(
                    self.bars,
                    len(self.bars) - 1,
                )
                self.trailing_stop = max(
                    self.target_1,
                    swing_low if swing_low is not None else self.target_1,
                )
            elif self.protect_at_t1 and self.target_1_hit:
                self.trailing_stop = self.target_1
            return None

        if low <= self.trailing_stop:
            self.outcome = (
                "TRAIL_STOP",
                self.trailing_stop - self.entry,
                self.target_1_hit,
                self.target_2_hit,
                current,
            )
            return self.outcome
        if high >= self.target_1:
            self.target_1_hit = True
        if high >= self.target_2:
            self.target_2_hit = True
        if self.target_2_hit:
            swing_low = _confirmed_swing_low(
                self.bars,
                len(self.bars) - 1,
            )
            if swing_low is not None:
                self.trailing_stop = max(self.trailing_stop, swing_low)
        return None

    def close_at_session_end(
        self,
    ) -> tuple[str, float, bool, bool, datetime]:
        if self.outcome is not None:
            return self.outcome
        if self.last_close is None or self.last_timestamp is None:
            raise ValueError(
                f"No same-session bars after entry at {self.timestamp}"
            )

        self.outcome = (
            "SESSION_CLOSE",
            self.last_close - self.entry,
            self.target_1_hit,
            self.target_2_hit,
            self.last_timestamp,
        )
        return self.outcome

    def force_exit(
        self,
        reason: str,
        price: float,
        timestamp: datetime,
    ) -> tuple[str, float, bool, bool, datetime]:
        self.outcome = (
            reason,
            price - self.entry,
            self.target_1_hit,
            self.target_2_hit,
            timestamp,
        )
        return self.outcome


def resolve_adaptive_exit(
    timestamp: datetime,
    entry: float,
    stop: float,
    target_1: float,
    target_2: float,
    bars: Sequence[Bar],
    protect_at_t1: bool = False,
) -> tuple[str, float, bool, bool, datetime]:
    tracker = AdaptiveExitTracker(
        timestamp,
        entry,
        stop,
        target_1,
        target_2,
        protect_at_t1=protect_at_t1,
    )
    for bar in bars:
        outcome = tracker.update(bar)
        if outcome is not None:
            return outcome
    return tracker.close_at_session_end()
