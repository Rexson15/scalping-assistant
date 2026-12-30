import unittest
from datetime import datetime, timedelta

from scalppinecode import (
    STOP_FRACTION,
    estimate_round_trip_costs,
    signals_from_timeframe_bars,
    resample_index_bars,
    resolve_exit,
    size_position,
)


class ScalppinecodeTests(unittest.TestCase):
    @staticmethod
    def bar(timestamp, close=100):
        return {
            "timestamp": timestamp.isoformat(sep=" "),
            "open": str(close),
            "high": str(close + 1),
            "low": str(close - 1),
            "close": str(close),
        }

    def test_resampler_omits_incomplete_and_missing_minute_buckets(self):
        start = datetime.fromisoformat("2026-11-05 09:15:00")
        bars = [
            self.bar(start + timedelta(minutes=minute), 100 + minute)
            for minute in range(10)
            if minute != 7
        ]

        result = resample_index_bars(bars, 5)

        self.assertEqual(len(result), 1)
        self.assertEqual(
            result[0]["timestamp"],
            datetime.fromisoformat("2026-11-05 09:20:00"),
        )
        self.assertEqual(result[0]["close"], 104)

    def test_bullish_cross_requires_rsi_and_macd_confirmation(self):
        closes = [100 - index for index in range(20)]
        closes.extend(81 + index * 1.5 for index in range(35))
        bars = [
            {"timestamp": datetime(2026, 11, 5, 9, 15) + timedelta(minutes=5 * i),
             "close": close}
            for i, close in enumerate(closes)
        ]

        signals = signals_from_timeframe_bars(bars)

        self.assertTrue(any(signal.direction == "bullish" for signal in signals))

    def test_stop_has_priority_when_stop_and_target_hit_same_bar(self):
        outcome = resolve_exit(
            100.0,
            {"open": "100", "low": "98", "high": "103"},
        )

        self.assertEqual(outcome, ("STOP", 99.0))

    def test_position_sizing_keeps_planned_loss_within_one_percent(self):
        lots, quantity = size_position("NIFTY", 100.0)
        expected_loss = (
            100.0 * STOP_FRACTION * quantity
            + estimate_round_trip_costs(
                "NIFTY",
                100.0,
                100.0 * (1 - STOP_FRACTION),
                quantity,
            )
        )

        self.assertGreaterEqual(lots, 1)
        self.assertEqual(quantity, lots * 65)
        self.assertLessEqual(expected_loss, 250)


if __name__ == "__main__":
    unittest.main()
