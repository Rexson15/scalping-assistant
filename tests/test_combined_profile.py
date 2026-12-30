import unittest
from datetime import datetime, timedelta

from combined_profile import analyze_combined_opportunity


def make_bars(count=300, start=100.0, step=0.2, volume=100):
    bars = []
    timestamp = datetime(2026, 11, 20, 9, 15)
    for index in range(count):
        close = start + index * step
        bars.append({
            "timestamp": timestamp + timedelta(minutes=index),
            "open": close - 0.1,
            "high": close + 0.3,
            "low": close - 0.3,
            "close": close,
            "volume": volume * (3 if index >= count - 20 else 1),
        })
    return bars


class CombinedProfileTests(unittest.TestCase):
    def test_ce_combined_profile_requires_explicit_confirmations(self):
        index = make_bars(start=25000, step=0.2, volume=300)
        option = make_bars(start=100, step=0.2, volume=300)

        result = analyze_combined_opportunity(index, option, "CE")

        self.assertLessEqual(result.score, result.maximum_score)
        self.assertFalse(result.qualifies)
        self.assertIn(
            "relative volume",
            result.confirmations + result.missing_confirmations,
        )
        self.assertIn("MACD momentum", result.missing_confirmations)

    def test_rejects_unknown_option_type(self):
        with self.assertRaises(ValueError):
            analyze_combined_opportunity(
                make_bars(start=25000),
                make_bars(),
                "FUT",
            )


if __name__ == "__main__":
    unittest.main()
