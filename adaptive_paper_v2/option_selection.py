MAX_SPOT_DISTANCE = 300.0


def is_within_spot_range(strike: float, spot: float | None) -> bool:
    return spot is not None and abs(strike - spot) <= MAX_SPOT_DISTANCE
