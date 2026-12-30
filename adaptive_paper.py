from collections import defaultdict
from dataclasses import dataclass, replace
from datetime import datetime, time, timedelta
from math import isfinite
from statistics import mean
from typing import Mapping, Sequence

from adaptive_method import (
    AdaptiveCandidate,
    AdaptiveExitTracker,
    build_adaptive_candidate,
    has_recent_liquidity_sweep_and_break,
)
from option_selection import is_within_spot_range
from signal_engine import analyze_frames


Bar = Mapping[str, str]
LOT_SIZES = {"NIFTY": 65, "SENSEX": 20}
MAX_PAPER_LOTS = 2
DEFAULT_DAILY_LOSS_LIMIT_INR = 1000.0
FIVE_MINUTE_RELATIVE_VOLUME_THRESHOLD = 2.5


def _paper_entry_time_allowed(timestamp: datetime) -> bool:
    entry_time = timestamp.time().replace(tzinfo=None)
    return not (
        time(9, 30) <= entry_time < time(10, 30)
        or entry_time >= time(14, 45)
    )


@dataclass(frozen=True)
class PaperSignal:
    timestamp: datetime
    candidate: AdaptiveCandidate
    metadata: Bar
    option_bars: list[Bar]
    rank: tuple[float, float, float]


def _session_bars(
    bars: Sequence[Bar],
    timestamp: datetime,
) -> list[Bar]:
    return [
        bar
        for bar in bars
        if datetime.fromisoformat(bar["timestamp"]).date() == timestamp.date()
        and datetime.fromisoformat(bar["timestamp"]) <= timestamp
    ]


def _frame_at(
    bars: Sequence[Bar],
    timestamp: datetime,
    minimum_bars: int,
):
    session = _session_bars(bars, timestamp)
    if (
        len(session) < minimum_bars
        or datetime.fromisoformat(session[-1]["timestamp"]) != timestamp
    ):
        return None
    frames = analyze_frames(
        session,
        "1m",
        selected_indices=[len(session) - 1],
    )
    return frames[0] if frames else None


def _completed_five_minute_bars(
    bars: Sequence[Bar],
    timestamp: datetime,
) -> list[dict[str, object]]:
    session = _session_bars(bars, timestamp)
    if not session:
        return []

    session_open = datetime.fromisoformat(session[0]["timestamp"])
    grouped: dict[int, list[Bar]] = defaultdict(list)
    for bar in session:
        bar_timestamp = datetime.fromisoformat(bar["timestamp"])
        elapsed_minutes = int(
            (bar_timestamp - session_open).total_seconds() // 60
        )
        grouped[elapsed_minutes // 5].append(bar)

    completed = []
    for group in grouped.values():
        group.sort(key=lambda bar: bar["timestamp"])
        group_timestamps = [
            datetime.fromisoformat(bar["timestamp"])
            for bar in group
        ]
        if len(group) != 5 or any(
            current - previous != timedelta(minutes=1)
            for previous, current in zip(
                group_timestamps,
                group_timestamps[1:],
            )
        ):
            continue

        available_at = group_timestamps[-1] + timedelta(minutes=1)
        if available_at > timestamp:
            continue
        completed.append({
            "timestamp": available_at.isoformat(sep=" "),
            "open": float(group[0]["open"]),
            "high": max(float(bar["high"]) for bar in group),
            "low": min(float(bar["low"]) for bar in group),
            "close": float(group[-1]["close"]),
            "volume": sum(float(bar["volume"]) for bar in group),
        })

    return sorted(completed, key=lambda bar: str(bar["timestamp"]))


def _five_minute_option_relative_volume(
    option_bars: Sequence[Bar],
    timestamp: datetime,
) -> float | None:
    completed = _completed_five_minute_bars(option_bars, timestamp)
    if len(completed) < 21:
        return None

    volumes = [float(bar["volume"]) for bar in completed]
    baseline = mean(volumes[-21:-1])
    if baseline <= 0:
        return None
    return volumes[-1] / baseline


def _index_frame_for_scanner(
    bars: Sequence[Bar],
    timestamp: datetime,
    five_minute_context: bool,
):
    one_minute_frame = _frame_at(bars, timestamp, 60)
    if not five_minute_context:
        return one_minute_frame
    if one_minute_frame is None or one_minute_frame.close is None:
        return None

    completed = _completed_five_minute_bars(bars, timestamp)
    frames = analyze_frames(completed, "5m")
    if not frames:
        return None
    return replace(frames[-1], close=one_minute_frame.close)


class AdaptivePaperScanner:
    def __init__(
        self,
        require_liquidity_sweep: bool = False,
        five_minute_volume_filter: bool = False,
        relative_volume_threshold: float = FIVE_MINUTE_RELATIVE_VOLUME_THRESHOLD,
    ) -> None:
        if (
            not isfinite(relative_volume_threshold)
            or relative_volume_threshold <= 0
        ):
            raise ValueError(
                "relative_volume_threshold must be positive and finite"
            )
        self.require_liquidity_sweep = require_liquidity_sweep
        self.five_minute_volume_filter = five_minute_volume_filter
        self.relative_volume_threshold = relative_volume_threshold
        self._previous_candidate: dict[tuple[str, str], bool] = {}

    def _build_candidate(
        self,
        index_frame,
        option_frame,
        option_type: str,
        strike: float,
        option_bars: Sequence[Bar],
        timestamp: datetime,
    ) -> AdaptiveCandidate | None:
        candidate = build_adaptive_candidate(
            index_frame,
            option_frame,
            option_type,
            strike,
        )
        if candidate is None or not self.five_minute_volume_filter:
            return candidate

        relative_volume = _five_minute_option_relative_volume(
            option_bars,
            timestamp,
        )
        if (
            relative_volume is None
            or relative_volume < self.relative_volume_threshold
        ):
            return None
        return replace(candidate, relative_volume=relative_volume)

    def seed(self, rows: list[dict[str, str]]) -> None:
        index_bars: dict[str, list[Bar]] = defaultdict(list)
        option_bars: dict[tuple[str, str], list[Bar]] = defaultdict(list)
        for row in rows:
            if row.get("option_type") == "INDEX":
                index_bars[row["index"]].append(row)
            elif row.get("option_type") in {"CE", "PE"}:
                key = (row["index"], row["instrument_token"])
                option_bars[key].append(row)

        for bars in index_bars.values():
            bars.sort(key=lambda bar: bar["timestamp"])
        for bars in option_bars.values():
            bars.sort(key=lambda bar: bar["timestamp"])

        for key, bars in option_bars.items():
            timestamp = datetime.fromisoformat(bars[-1]["timestamp"])
            index_frame = _index_frame_for_scanner(
                index_bars.get(key[0], []),
                timestamp,
                self.five_minute_volume_filter,
            )
            option_frame = _frame_at(bars, timestamp, 61)
            candidate = None
            if index_frame is not None and option_frame is not None:
                metadata = bars[-1]
                candidate = self._build_candidate(
                    index_frame,
                    option_frame,
                    metadata["option_type"],
                    float(metadata.get("strike") or 0),
                    bars,
                    timestamp,
                )
                if (
                    candidate is not None
                    and self.require_liquidity_sweep
                    and not has_recent_liquidity_sweep_and_break(
                        _session_bars(
                            index_bars.get(key[0], []),
                            timestamp,
                        ),
                        candidate.direction,
                    )
                ):
                    candidate = None
            self._previous_candidate[key] = candidate is not None

    def scan(
        self,
        timestamp: datetime,
        rows: list[dict[str, str]],
    ) -> PaperSignal | None:
        index_bars: dict[str, list[Bar]] = defaultdict(list)
        option_bars: dict[tuple[str, str], list[Bar]] = defaultdict(list)
        for row in rows:
            if row.get("option_type") == "INDEX":
                index_bars[row["index"]].append(row)
            elif row.get("option_type") in {"CE", "PE"}:
                key = (row["index"], row["instrument_token"])
                option_bars[key].append(row)

        for bars in index_bars.values():
            bars.sort(key=lambda bar: bar["timestamp"])
        for bars in option_bars.values():
            bars.sort(key=lambda bar: bar["timestamp"])

        index_frames = {
            index_name: _index_frame_for_scanner(
                bars,
                timestamp,
                self.five_minute_volume_filter,
            )
            for index_name, bars in index_bars.items()
        }
        sweep_confirmations = {}
        if self.require_liquidity_sweep:
            for index_name, bars in index_bars.items():
                index_history = _session_bars(bars, timestamp)
                for direction in ("bullish", "bearish"):
                    sweep_confirmations[(index_name, direction)] = (
                        has_recent_liquidity_sweep_and_break(
                            index_history,
                            direction,
                        )
                    )
        candidates: list[PaperSignal] = []
        for key, bars in option_bars.items():
            current_bars = _session_bars(bars, timestamp)
            if (
                not current_bars
                or datetime.fromisoformat(current_bars[-1]["timestamp"])
                != timestamp
            ):
                continue

            index_frame = index_frames.get(key[0])
            metadata = current_bars[-1]
            strike = float(metadata.get("strike") or 0)
            if (
                index_frame is None
                or index_frame.close is None
                or not is_within_spot_range(strike, index_frame.close)
            ):
                self._previous_candidate[key] = False
                continue

            option_frame = _frame_at(current_bars, timestamp, 61)
            if option_frame is None:
                self._previous_candidate[key] = False
                continue

            candidate = self._build_candidate(
                index_frame,
                option_frame,
                metadata["option_type"],
                strike,
                current_bars,
                timestamp,
            )
            if (
                candidate is not None
                and self.require_liquidity_sweep
                and not sweep_confirmations.get(
                    (key[0], candidate.direction),
                    False,
                )
            ):
                candidate = None
            active = candidate is not None
            was_active = self._previous_candidate.get(key, False)
            self._previous_candidate[key] = active
            if not active or was_active:
                continue

            previous_close = float(current_bars[-2]["close"])
            premium_momentum = (
                (option_frame.close - previous_close) / previous_close
                if previous_close > 0
                else float("-inf")
            )
            relative_volume = (
                candidate.relative_volume
                if candidate.relative_volume is not None
                else float("-inf")
            )
            distance_from_atm = abs(
                float(metadata.get("strike") or 0) - index_frame.close
            )
            candidates.append(PaperSignal(
                timestamp=timestamp,
                candidate=candidate,
                metadata=metadata,
                option_bars=current_bars,
                rank=(
                    premium_momentum,
                    relative_volume,
                    -distance_from_atm,
                ),
            ))

        if not candidates:
            return None
        return min(
            candidates,
            key=lambda signal: (
                -signal.rank[0],
                -signal.rank[1],
                -signal.rank[2],
                signal.metadata["symbol"],
            ),
        )


class PaperAdaptiveTrader:
    EVENT_FIELDS = [
        "timestamp",
        "event",
        "index",
        "symbol",
        "expiry",
        "option_type",
        "lots",
        "price",
        "stop",
        "target_1",
        "target_2",
        "exit_reason",
        "points_captured",
        "pnl_inr",
    ]

    def __init__(
        self,
        lots: int = 2,
        daily_loss_limit_inr: float | None = DEFAULT_DAILY_LOSS_LIMIT_INR,
        protect_at_t1: bool = False,
    ) -> None:
        if not 1 <= lots <= MAX_PAPER_LOTS:
            raise ValueError(
                f"Paper mode supports between 1 and {MAX_PAPER_LOTS} lots"
            )
        if daily_loss_limit_inr is not None and daily_loss_limit_inr <= 0:
            raise ValueError("Daily loss limit must be positive")
        self.lots = lots
        self.daily_loss_limit_inr = daily_loss_limit_inr
        self.protect_at_t1 = protect_at_t1
        self.daily_realized_pnl_inr = 0.0
        self.daily_halted = False
        self.last_skip_reason: str | None = None
        self.position: dict[str, object] | None = None
        self.last_exit_timestamp: datetime | None = None
        self.events: list[dict[str, str]] = []

    def can_open(self, timestamp: datetime) -> bool:
        return (
            _paper_entry_time_allowed(timestamp)
            and not self.daily_halted
            and self.position is None
            and (
                self.last_exit_timestamp is None
                or timestamp > self.last_exit_timestamp
            )
        )

    def open(self, signal: PaperSignal) -> bool:
        self.last_skip_reason = None
        if self.daily_halted:
            self.last_skip_reason = "daily loss limit reached; entries halted"
            return False
        if not _paper_entry_time_allowed(signal.timestamp):
            self.last_skip_reason = (
                "new entries blocked from 09:30 to 10:29 and from 14:45 onward"
            )
            return False
        if not self.can_open(signal.timestamp):
            return False

        metadata = signal.metadata
        index_name = metadata["index"]
        if index_name not in LOT_SIZES:
            raise ValueError(f"Unsupported index for paper sizing: {index_name}")

        candidate = signal.candidate
        risk_inr = round(
            (candidate.entry - candidate.stop)
            * self.lots
            * LOT_SIZES[index_name],
            2,
        )
        if self.daily_loss_limit_inr is not None:
            remaining_daily_loss = round(
                self.daily_loss_limit_inr + self.daily_realized_pnl_inr,
                2,
            )
            if risk_inr > remaining_daily_loss:
                self.last_skip_reason = (
                    f"planned stop risk INR {risk_inr:.2f} exceeds the "
                    f"remaining daily loss budget INR "
                    f"{max(0.0, remaining_daily_loss):.2f}"
                )
                return False

        tracker = AdaptiveExitTracker(
            signal.timestamp,
            candidate.entry,
            candidate.stop,
            candidate.target_1,
            candidate.target_2,
            initial_bars=signal.option_bars,
            protect_at_t1=self.protect_at_t1,
        )
        self.position = {
            "timestamp": signal.timestamp,
            "index": index_name,
            "symbol": metadata["symbol"],
            "expiry": metadata.get("expiry", ""),
            "option_type": metadata["option_type"],
            "candidate": candidate,
            "tracker": tracker,
            "last_trailing_stop": None,
        }
        self._record(
            signal.timestamp,
            "PAPER_BUY",
            price=candidate.entry,
            stop=candidate.stop,
        )
        return True

    def process_bar(self, bar: Bar) -> None:
        position = self.position
        if position is None or bar.get("symbol") != position["symbol"]:
            return

        tracker = position["tracker"]
        previous_trailing_stop = tracker.trailing_stop
        outcome = tracker.update(bar)
        if (
            tracker.trailing_stop is not None
            and tracker.trailing_stop != previous_trailing_stop
        ):
            position["last_trailing_stop"] = tracker.trailing_stop
            self._record(
                datetime.fromisoformat(bar["timestamp"]),
                "TRAIL_STOP_RAISED",
                price=tracker.trailing_stop,
                stop=tracker.trailing_stop,
            )

        if self.daily_loss_limit_inr is not None:
            candidate = position["candidate"]
            remaining_daily_loss = max(
                0.0,
                self.daily_loss_limit_inr + self.daily_realized_pnl_inr,
            )
            daily_stop_price = candidate.entry - (
                remaining_daily_loss
                / (self.lots * LOT_SIZES[str(position["index"])])
            )
            bar_low = float(bar["low"])
            if bar_low <= daily_stop_price:
                if outcome is None:
                    outcome = tracker.force_exit(
                        "DAILY_STOP",
                        daily_stop_price,
                        datetime.fromisoformat(bar["timestamp"]),
                    )
                else:
                    strategy_exit_price = candidate.entry + outcome[1]
                    if daily_stop_price > strategy_exit_price:
                        outcome = tracker.force_exit(
                            "DAILY_STOP",
                            daily_stop_price,
                            outcome[4],
                        )
        if outcome is not None:
            self._finish(outcome)

    def close_at_session_end(self) -> None:
        if self.position is not None:
            tracker = self.position["tracker"]
            self._finish(tracker.close_at_session_end())

    def drain_events(self) -> list[dict[str, str]]:
        events = self.events
        self.events = []
        return events

    def _record(
        self,
        timestamp: datetime,
        event: str,
        *,
        price: float,
        stop: float,
        exit_reason: str = "",
        points: float | None = None,
        pnl_inr: float | None = None,
    ) -> None:
        position = self.position
        if position is None:
            raise RuntimeError("Cannot record an event without a position")
        candidate = position["candidate"]
        self.events.append({
            "timestamp": timestamp.strftime("%Y-%m-%d %H:%M:%S"),
            "event": event,
            "index": str(position["index"]),
            "symbol": str(position["symbol"]),
            "expiry": str(position["expiry"]),
            "option_type": str(position["option_type"]),
            "lots": str(self.lots),
            "price": f"{price:.2f}",
            "stop": f"{stop:.2f}",
            "target_1": f"{candidate.target_1:.2f}",
            "target_2": f"{candidate.target_2:.2f}",
            "exit_reason": exit_reason,
            "points_captured": "" if points is None else f"{points:.2f}",
            "pnl_inr": "" if pnl_inr is None else f"{pnl_inr:.2f}",
        })

    def _finish(
        self,
        outcome: tuple[str, float, bool, bool, datetime],
    ) -> None:
        position = self.position
        if position is None:
            raise RuntimeError("Cannot close a position that is not open")
        reason, points, _, _, timestamp = outcome
        candidate = position["candidate"]
        exit_price = candidate.entry + points
        pnl_inr = (
            points
            * self.lots
            * LOT_SIZES[str(position["index"])]
        )
        pnl_inr = round(pnl_inr, 2)
        self._record(
            timestamp,
            "PAPER_SELL",
            price=exit_price,
            stop=(
                position["last_trailing_stop"]
                if position["last_trailing_stop"] is not None
                else candidate.stop
            ),
            exit_reason=reason,
            points=points,
            pnl_inr=pnl_inr,
        )
        self.last_exit_timestamp = timestamp
        self.daily_realized_pnl_inr += pnl_inr
        if (
            self.daily_loss_limit_inr is not None
            and self.daily_realized_pnl_inr <= -self.daily_loss_limit_inr
        ):
            self.daily_halted = True
        self.position = None
