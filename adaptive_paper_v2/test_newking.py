import sys
import unittest
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from newking import (
    _directional_score,
    _latest_completed_indicator,
    _new_candidate_edge,
)
from kingmaker_strategy import IndicatorBar


class NewKingTests(unittest.TestCase):
    def test_continuous_setup_emits_only_one_signal(self):
        self.assertEqual(_new_candidate_edge("CE", None), ("CE", "CE"))
        self.assertEqual(_new_candidate_edge("CE", "CE"), (None, "CE"))
        self.assertEqual(_new_candidate_edge(None, "CE"), (None, None))
        self.assertEqual(_new_candidate_edge("CE", None), ("CE", "CE"))

    def test_only_completed_five_minute_indicator_is_used(self):
        first = IndicatorBar(
            datetime(2026, 11, 5, 9, 20), 100, 101, 99, 100,
            98, 1, 55, 102, 98,
        )
        future = IndicatorBar(
            datetime(2026, 11, 5, 9, 25), 100, 102, 99, 101,
            99, -1, 45, 103, 97,
        )
        indicators = [first, future]
        stamps = [item.timestamp for item in indicators]
        self.assertIs(
            _latest_completed_indicator(
                indicators, stamps, datetime(2026, 11, 5, 9, 24)
            ),
            first,
        )

    def test_entry_requires_trend_supertrend_acceleration_and_score(self):
        feature = {
            "close": 102.0,
            "open": 101.0,
            "high": 103.0,
            "low": 100.5,
            "fast_ema": 101.0,
            "slow_ema": 100.0,
            "atr": 2.0,
            "atr_baseline": 1.5,
            "rsi": 60.0,
            "macd_histogram": 0.5,
            "adx": 25.0,
            "plus_di": 30.0,
            "minus_di": 10.0,
            "mean_line": 100.5,
            "volume": 150.0,
            "external_structure": 1,
            "bb_width": 2.0,
        }
        king_bar = IndicatorBar(
            datetime(2026, 11, 5, 9, 20), 101, 103, 100, 102,
            99, 1, 72, 101.5, 98.5,
        )
        previous = [
            {"high": 100.0, "low": 99.0, "close": 99.5, "volume": 100.0, "bb_width": 1.0}
            for _ in range(3)
        ]
        side, details = _directional_score(
            feature,
            king_bar,
            pivot=99,
            resistance_1=100,
            support_1=98,
            previous_features=previous,
        )
        self.assertEqual(side, "CE")
        self.assertGreaterEqual(details["confluence_score"], 4)

    def test_entry_rejects_without_acceleration_even_with_trend(self):
        feature = {
            "close": 101.0,
            "open": 101.0,
            "high": 101.5,
            "low": 100.5,
            "fast_ema": 100.5,
            "slow_ema": 100.0,
            "atr": None,
            "atr_baseline": None,
            "rsi": 60.0,
            "macd_histogram": 0.1,
            "adx": 25.0,
            "plus_di": 20.0,
            "minus_di": 10.0,
            "mean_line": 100.0,
            "volume": 100.0,
            "external_structure": 1,
            "bb_width": 1.0,
        }
        king_bar = IndicatorBar(
            datetime(2026, 11, 5, 9, 20), 100, 101.5, 100, 101,
            99, 1, 60, 110, 90,
        )
        previous = [
            {"high": 110.0, "low": 90.0, "close": 100.0, "volume": 100.0, "bb_width": 1.0}
            for _ in range(3)
        ]
        side, details = _directional_score(
            feature,
            king_bar,
            pivot=99,
            resistance_1=105,
            support_1=95,
            previous_features=previous,
        )
        self.assertIsNone(side)
        self.assertEqual(details["rejection"], "no_acceleration_trigger")


if __name__ == "__main__":
    unittest.main()
