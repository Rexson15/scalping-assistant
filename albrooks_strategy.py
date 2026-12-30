from signal_engine import FrameAnalysis, Opportunity
from option_selection import is_within_spot_range


BIG_MOVE_MIN_VOLUME_RATIO = 1.5
ALLOWED_SETUPS = {
    "H1",
    "H2",
    "L1",
    "L2",
    "Bullish breakout",
    "Bearish breakout",
    "Failed upside breakout",
    "Failed downside breakout",
}


def is_albrooks_setup_qualified(
    result: Opportunity,
    index_frame: FrameAnalysis,
    option_type: str,
) -> bool:
    desired_direction = {
        "CE": "bullish",
        "PE": "bearish",
    }.get(option_type)
    if desired_direction is None:
        raise ValueError("option_type must be CE or PE")

    desired_context = (
        index_frame.market_state == "trend"
        and index_frame.always_in_direction == desired_direction
    )
    return result.qualifies or (
        desired_context
        and index_frame.setup in ALLOWED_SETUPS
        and index_frame.setup_direction == desired_direction
    )


def qualifies_big_move_candidate(
    index_frame: FrameAnalysis,
    option_frame: FrameAnalysis,
    option_type: str,
    strike: float,
) -> bool:
    desired_direction = {
        "CE": "bullish",
        "PE": "bearish",
    }.get(option_type)
    if desired_direction is None:
        raise ValueError("option_type must be CE or PE")
    if index_frame.close is None:
        return False

    return (
        is_within_spot_range(strike, index_frame.close)
        and index_frame.market_state == "trend"
        and index_frame.always_in_direction == desired_direction
        and index_frame.setup_grade >= 4
        and option_frame.volume_ratio is not None
        and option_frame.volume_ratio >= BIG_MOVE_MIN_VOLUME_RATIO
        and option_frame.macd_histogram is not None
        and option_frame.macd_histogram > 0
        and option_frame.bollinger_expanding
        and option_frame.bollinger_middle is not None
        and option_frame.close is not None
        and option_frame.close > option_frame.bollinger_middle
    )


def select_one_candidate_per_directional_minute(
    candidates: list[dict[str, str]],
) -> list[dict[str, str]]:
    selected = {}
    for candidate in candidates:
        key = (
            candidate["trigger_timestamp"],
            candidate["index"],
            candidate["option_type"],
        )
        current = selected.get(key)
        candidate_rank = (
            float(candidate["relative_volume"]),
            candidate["symbol"],
        )
        current_rank = (
            float(current["relative_volume"]),
            current["symbol"],
        ) if current else None
        if current_rank is None or candidate_rank[0] > current_rank[0] or (
            candidate_rank[0] == current_rank[0]
            and candidate_rank[1] < current_rank[1]
        ):
            selected[key] = candidate

    return sorted(
        selected.values(),
        key=lambda row: (
            row["trigger_timestamp"],
            row["index"],
            row["symbol"],
        ),
    )
