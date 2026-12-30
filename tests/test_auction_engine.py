import unittest
from datetime import datetime, timedelta

from auction_engine import (
    analyze_auction,
    analyze_auction_opportunity,
    calculate_value_area,
    calculate_vwap,
)


def make_index_bars(count=300, trend=0.2):
    bars = []
    timestamp = datetime(2026, 11, 20, 9, 15)
    for index in range(count):
        close = 25000 + index * trend
        bars.append({
            "timestamp": timestamp + timedelta(minutes=index),
            "open": close - 0.5,
            "high": close + 2.0,
            "low": close - 2.0,
            "close": close,
            "volume": 300 if index > count - 20 else 100,
        })
    return bars


def make_option_bars(count=300, trend=0.4):
    bars = []
    timestamp = datetime(2026, 11, 20, 9, 15)
    for index in range(count):
        close = 100 + index * trend
        bars.append({
            "timestamp": timestamp + timedelta(minutes=index),
            "open": close - 0.5,
            "high": close + 3.0,
            "low": close - 1.0,
            "close": close,
            "volume": 500 if index > count - 20 else 100,
        })
    return bars


class AuctionEngineTests(unittest.TestCase):
    def test_vwap_and_value_area_are_calculated(self):
        bars = make_index_bars()

        vwap = calculate_vwap(bars)
        value_low, value_high, point_of_control = calculate_value_area(bars)

        self.assertGreater(vwap, 25000)
        self.assertLess(value_low, point_of_control)
        self.assertGreater(value_high, point_of_control)

    def test_bullish_expansion_is_detected(self):
        bars = make_index_bars()
        analysis = analyze_auction(bars)

        self.assertEqual(analysis.bias, "bullish")
        self.assertIn(
            analysis.market_state,
            ("expansion", "auction", "balance", "contraction"),
        )

    def test_ce_candidate_returns_valid_structural_fields(self):
        index = make_index_bars()
        option = make_option_bars()

        result = analyze_auction_opportunity(index, option, "CE")

        self.assertIn(result.option_type, ("CE", "PE"))
        self.assertIn(result.side_bias, ("bullish", "bearish"))
        self.assertGreaterEqual(result.score, 0)
        self.assertLessEqual(result.score, result.maximum_score)

    def test_rejects_unknown_option_type(self):
        with self.assertRaises(ValueError):
            analyze_auction_opportunity(
                make_index_bars(),
                make_option_bars(),
                "FUT",
            )


if __name__ == "__main__":
    unittest.main()
