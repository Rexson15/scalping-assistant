import unittest
from datetime import date, datetime, timedelta

from adaptive_method import AdaptiveCandidate
from backtest_adaptive_method import (
    _five_minute_option_relative_volume_by_timestamp,
    _volume_threshold_for_candidate,
    run_backtest,
)


class AdaptiveFiveMinuteRV20Tests(unittest.TestCase):
    def test_rv20_uses_completed_bar_then_carries_until_next_close(self):
        start = datetime.fromisoformat("2026-11-26 09:15:00")
        bars = []
        for minute in range(110):
            timestamp = start + timedelta(minutes=minute)
            volume = 1.5 if 100 <= minute < 105 else 1.0
            bars.append({
                "timestamp": timestamp.isoformat(sep=" "),
                "open": "10",
                "high": "11",
                "low": "9",
                "close": "10",
                "volume": str(volume),
            })

        relative_volumes = _five_minute_option_relative_volume_by_timestamp(
            bars
        )
        self.assertNotIn(start + timedelta(minutes=104), relative_volumes)
        self.assertAlmostEqual(
            relative_volumes[start + timedelta(minutes=105)],
            1.5,
        )
        self.assertAlmostEqual(
            relative_volumes[start + timedelta(minutes=109)],
            1.5,
        )

    def test_volume_threshold_must_be_positive(self):
        with self.assertRaises(ValueError):
            run_backtest(
                date(2026, 11, 5),
                five_minute_option_volume_threshold=0,
            )
        with self.assertRaises(ValueError):
            run_backtest(
                date(2026, 11, 5),
                range_reversal_five_minute_option_volume_threshold=0,
            )

    def test_lower_threshold_applies_only_to_range_reversals(self):
        range_reversal = AdaptiveCandidate(
            regime="range_reversal",
            direction="bearish",
            setup="Failed upside breakout",
            entry=100.0,
            stop=110.0,
            target_1=90.0,
            target_2=80.0,
            relative_volume=None,
        )
        range_breakout = AdaptiveCandidate(
            regime="range_breakout",
            direction="bearish",
            setup="Bearish breakout",
            entry=100.0,
            stop=110.0,
            target_1=90.0,
            target_2=80.0,
            relative_volume=None,
        )

        self.assertEqual(
            _volume_threshold_for_candidate(range_reversal, 1.5, 0.6),
            0.6,
        )
        self.assertEqual(
            _volume_threshold_for_candidate(range_breakout, 1.5, 0.6),
            1.5,
        )
