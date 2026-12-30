import unittest
from datetime import datetime, timedelta

from kingmaker_strategy import (
    IndicatorBar,
    aggregate_bars,
    calculate_indicators,
    entry_side,
    exit_reason,
    traditional_pivots,
)


def _indicator(
    *,
    close: float,
    supertrend: float,
    direction: int,
    rsi: float,
    upper: float,
    lower: float,
) -> IndicatorBar:
    return IndicatorBar(
        timestamp=datetime.fromisoformat("2026-12-01 10:00:00"),
        open=close,
        high=close,
        low=close,
        close=close,
        supertrend=supertrend,
        supertrend_direction=direction,
        rsi=rsi,
        bollinger_upper=upper,
        bollinger_lower=lower,
    )


class KingmakerStrategyTests(unittest.TestCase):
    def test_indicator_warmup_and_wilder_rsi(self):
        start = datetime.fromisoformat("2026-12-01 09:15:00")
        bars = [
            {
                "timestamp": (
                    start + timedelta(minutes=index)
                ).strftime("%Y-%m-%d %H:%M:%S"),
                "open": 100 + index,
                "high": 102 + index,
                "low": 99 + index,
                "close": 101 + index,
            }
            for index in range(25)
        ]

        indicators = calculate_indicators(bars)

        self.assertEqual(indicators[14].rsi, 100.0)
        self.assertIsNotNone(indicators[9].supertrend)
        self.assertIsNone(indicators[18].bollinger_upper)
        self.assertIsNotNone(indicators[19].bollinger_upper)

    def test_entry_requires_all_confluences_and_strict_rsi_threshold(self):
        bullish = _indicator(
            close=120,
            supertrend=110,
            direction=1,
            rsi=70.01,
            upper=115,
            lower=100,
        )
        self.assertEqual(
            entry_side(bullish, resistance_1=118, support_1=90),
            "CE",
        )
        self.assertIsNone(
            entry_side(
                _indicator(
                    close=120,
                    supertrend=110,
                    direction=1,
                    rsi=70,
                    upper=115,
                    lower=100,
                ),
                resistance_1=118,
                support_1=90,
            )
        )

    def test_mirrored_put_entry_and_supertrend_flip_exit(self):
        bearish = _indicator(
            close=80,
            supertrend=90,
            direction=-1,
            rsi=29.99,
            upper=100,
            lower=85,
        )
        self.assertEqual(
            entry_side(bearish, resistance_1=110, support_1=82),
            "PE",
        )
        self.assertEqual(exit_reason("CE", bearish), "SUPERTREND_FLIP")

    def test_traditional_daily_r1_and_s1(self):
        pivot, resistance_1, support_1 = traditional_pivots([
            {
                "timestamp": "2026-12-01 09:15:00",
                "high": 110,
                "low": 90,
                "close": 100,
            },
            {
                "timestamp": "2026-12-01 15:29:00",
                "high": 108,
                "low": 92,
                "close": 105,
            },
        ])

        self.assertAlmostEqual(pivot, 101.6666667)
        self.assertAlmostEqual(resistance_1, 113.3333333)
        self.assertAlmostEqual(support_1, 93.3333333)

    def test_aggregation_discards_incomplete_timeframe_bucket(self):
        start = datetime.fromisoformat("2026-12-01 09:15:00")
        rows = [
            {
                "timestamp": (
                    start + timedelta(minutes=index)
                ).strftime("%Y-%m-%d %H:%M:%S"),
                "open": 100 + index,
                "high": 102 + index,
                "low": 99 + index,
                "close": 101 + index,
                "volume": 10,
            }
            for index in range(6)
        ]

        bars = aggregate_bars(rows, 5)

        self.assertEqual(len(bars), 1)
        self.assertEqual(bars[0]["timestamp"], "2026-12-01 09:20:00")
        self.assertEqual(bars[0]["close"], 105.0)


if __name__ == "__main__":
    unittest.main()
