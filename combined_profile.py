"""Al Brooks + volume/momentum combined strategy scoring.

The history analyzer uses this profile for live and snapshot candidates.
Backtest engines retain their own scoring paths.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

from signal_engine import (
    Opportunity,
    FrameAnalysis,
    analyze_frame,
    resample_bars,
)


Bar = Mapping[str, object]


@dataclass(frozen=True)
class CombinedOpportunity(Opportunity):
    pass


def analyze_combined_opportunity(
    index_bars_1m: Sequence[Bar],
    option_bars_1m: Sequence[Bar],
    option_type: str,
) -> Opportunity:
    option_type = option_type.upper()
    if option_type not in ("CE", "PE"):
        raise ValueError("option_type must be CE or PE")

    desired_index_bias = "bullish" if option_type == "CE" else "bearish"
    desired_option_direction = "bullish"

    index_1m = analyze_frame(index_bars_1m, "1m")
    index_5m = analyze_frame(
        resample_bars(index_bars_1m, 5),
        "5m",
    )
    index_15m = analyze_frame(
        resample_bars(index_bars_1m, 15),
        "15m",
    )
    option_1m = analyze_frame(option_bars_1m, "1m")

    confirmations = []
    missing = []

    def record(condition: bool, points: int, label: str) -> int:
        (confirmations if condition else missing).append(label)
        return points if condition else 0

    score = 0
    score += record(
        index_15m.bias == desired_index_bias,
        2,
        "15m index trend",
    )
    score += record(
        index_5m.bias == desired_index_bias,
        2,
        "5m index trend",
    )
    score += record(
        index_1m.bias == desired_index_bias,
        1,
        "1m index trend",
    )
    score += record(
        index_1m.setup_direction == desired_index_bias,
        2,
        "Al Brooks 1m setup",
    )
    score += record(
        index_1m.market_state == "trend"
        and index_1m.always_in_direction == desired_index_bias,
        2,
        "Brooks trend + Always-In",
    )
    score += record(
        index_1m.setup_grade >= 3,
        1,
        "strong Brooks setup grade",
    )
    score += record(
        option_1m.setup_direction == desired_option_direction,
        1,
        "option 1m price action",
    )
    score += record(
        option_1m.volume_ratio is not None
        and option_1m.volume_ratio >= 1.5,
        1,
        "relative volume",
    )
    option_momentum_ok = (
        option_1m.macd_histogram is not None
        and (
            option_1m.macd_histogram > 0
            if option_type == "CE"
            else option_1m.macd_histogram > 0
        )
    )
    score += record(
        option_momentum_ok,
        1,
        "MACD momentum",
    )
    option_rsi_ok = (
        option_1m.rsi is not None
        and (
            50 <= option_1m.rsi <= 75
            if option_type == "CE"
            else 25 <= option_1m.rsi <= 50
        )
    )
    score += record(
        option_rsi_ok,
        1,
        "RSI momentum",
    )
    score += record(
        option_1m.bollinger_middle is not None
        and option_1m.close is not None
        and option_1m.close > option_1m.bollinger_middle
        and option_1m.bollinger_expanding,
        1,
        "Bollinger expansion",
    )

    minimum_score = 12
    qualifies = (
        "relative volume" in confirmations
        and "MACD momentum" in confirmations
        and "RSI momentum" in confirmations
        and "Bollinger expansion" in confirmations
        and "Brooks trend + Always-In" in confirmations
        and "strong Brooks setup grade" in confirmations
        and score >= minimum_score
    )

    entry = option_1m.entry_trigger
    stop = option_1m.stop_loss
    target_1 = None
    target_2 = None
    if entry is not None and stop is not None:
        risk = entry - stop
        if risk > 0:
            target_1 = entry + risk
            target_2 = entry + 2 * risk

    return Opportunity(
        option_type=option_type,
        score=score,
        maximum_score=15,
        qualifies=qualifies,
        status="TRIGGERED" if qualifies and option_1m.setup_triggered else (
            "DEVELOPING" if qualifies else None
        ),
        setup=index_1m.setup,
        entry_trigger=entry,
        stop_loss=stop,
        target_1=target_1,
        target_2=target_2,
        confirmations=tuple(confirmations),
        missing_confirmations=tuple(missing),
    )


def score_combined_frames(
    index_1m: FrameAnalysis,
    index_5m: FrameAnalysis,
    index_15m: FrameAnalysis,
    option_1m: FrameAnalysis,
    option_type: str,
) -> Opportunity:
    option_type = option_type.upper()
    if option_type not in ("CE", "PE"):
        raise ValueError("option_type must be CE or PE")

    desired_index_bias = "bullish" if option_type == "CE" else "bearish"
    confirmations = []
    missing = []

    def record(condition: bool, points: int, label: str) -> int:
        (confirmations if condition else missing).append(label)
        return points if condition else 0

    score = 0
    score += record(index_15m.bias == desired_index_bias, 2, "15m index trend")
    score += record(index_5m.bias == desired_index_bias, 2, "5m index trend")
    score += record(index_1m.bias == desired_index_bias, 1, "1m index trend")
    score += record(index_1m.setup_direction == desired_index_bias, 2, "Al Brooks 1m setup")
    score += record(
        index_1m.market_state == "trend"
        and index_1m.always_in_direction == desired_index_bias,
        2,
        "Brooks trend + Always-In",
    )
    score += record(index_1m.setup_grade >= 3, 1, "strong Brooks setup grade")
    score += record(
        option_1m.setup_direction == "bullish",
        1,
        "option 1m price action",
    )
    score += record(
        option_1m.volume_ratio is not None
        and option_1m.volume_ratio >= 1.5,
        1,
        "relative volume",
    )
    score += record(
        option_1m.macd_histogram is not None
        and option_1m.macd_histogram > 0,
        1,
        "MACD momentum",
    )
    score += record(
        option_1m.rsi is not None
        and (
            50 <= option_1m.rsi <= 75
            if option_type == "CE"
            else 25 <= option_1m.rsi <= 50
        ),
        1,
        "RSI momentum",
    )
    score += record(
        option_1m.bollinger_middle is not None
        and option_1m.close is not None
        and option_1m.close > option_1m.bollinger_middle
        and option_1m.bollinger_expanding,
        1,
        "Bollinger expansion",
    )

    required = (
        "relative volume",
        "MACD momentum",
        "RSI momentum",
        "Bollinger expansion",
        "Brooks trend + Always-In",
        "strong Brooks setup grade",
    )
    qualifies = all(label in confirmations for label in required) and score >= 12

    entry = option_1m.entry_trigger
    stop = option_1m.stop_loss
    target_1 = None
    target_2 = None
    if entry is not None and stop is not None:
        risk = entry - stop
        if risk > 0:
            target_1 = entry + risk
            target_2 = entry + 2 * risk
            if target_1 is not None:
                pass

    return Opportunity(
        option_type=option_type,
        score=score,
        maximum_score=15,
        qualifies=qualifies,
        status="TRIGGERED" if qualifies and option_1m.setup_triggered else (
            "DEVELOPING" if qualifies else None
        ),
        setup=index_1m.setup,
        entry_trigger=entry,
        stop_loss=stop,
        target_1=target_1,
        target_2=target_2,
        confirmations=tuple(confirmations),
        missing_confirmations=tuple(missing),
    )
