import sys
import unittest
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from newtrial import (
    Config,
    _bollinger_width,
    _ema,
    _macd_histogram,
    _resample_bars,
    _wilder_rsi,
)


class NewTrialTests(unittest.TestCase):
    def test_completed_features_use_past_closes_only(self):
        values = [100.0 + i for i in range(100)]
        original = _ema(values, 21)
        changed = list(values)
        changed[-1] = 10000.0
        changed_result = _ema(changed, 21)
        for i in range(21, len(values) - 1):
            self.assertEqual(original[i], changed_result[i])

    def test_rsi_and_macd_are_positive_or_negative_not_future_dependent(self):
        values = [100.0 + i * 0.5 for i in range(80)]
        rsi = _wilder_rsi(values, 14)
        macd = _macd_histogram(values, 12, 26, 9)
        self.assertIsNotNone(rsi[-1])
        self.assertGreater(rsi[-1], 50)
        self.assertIsNotNone(macd[-1])
        self.assertGreater(macd[-1], -1e-12)

    def test_bollinger_width_and_240_minute_aggregation(self):
        width = _bollinger_width([100.0 + i for i in range(60)], 20, 2.0)
        self.assertTrue(any(value is not None for value in width))
        start = datetime(2026, 11, 5, 9, 15)
        bars = []
        for i in range(480):
            close = 100.0 + i * 0.01
            bars.append({
                "timestamp": (start + timedelta(minutes=i)).isoformat(sep=" "),
                "open": str(close - 0.1),
                "high": str(close + 0.2),
                "low": str(close - 0.2),
                "close": str(close),
                "volume": "100",
            })
        htf = _resample_bars(bars, 240)
        self.assertGreaterEqual(len(htf), 2)
        self.assertEqual(htf[-1]["timestamp"].minute, 0)

    def test_baseline_config_matches_pasted_defaults(self):
        config = Config()
        self.assertEqual(config.fast_ema, 21)
        self.assertEqual(config.slow_ema, 50)
        self.assertEqual(config.minimum_signal_score, 86)
        self.assertEqual(config.minimum_score_advantage, 25)
        self.assertEqual(config.htf_minutes, 240)
        self.assertEqual(config.slippage_rate, 0.0025)


if __name__ == "__main__":
    unittest.main()
