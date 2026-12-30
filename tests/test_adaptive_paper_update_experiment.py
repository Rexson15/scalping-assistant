import unittest
from datetime import datetime, timedelta

from experiment_adaptive_paper_updates_nov_dec import (
    anchored_completed_five_minute_bars,
    anchored_option_rv20_by_timestamp,
    _with_stop_slippage,
)


class AdaptivePaperUpdateExperimentTests(unittest.TestCase):
    @staticmethod
    def bar(timestamp, volume=10):
        return {
            "timestamp": timestamp,
            "open": "100",
            "high": "101",
            "low": "99",
            "close": "100",
            "volume": str(volume),
        }

    def test_five_minute_buckets_anchor_at_915_and_allow_missing_minutes(self):
        bars = [
            self.bar("2026-11-05 09:15:00"),
            self.bar("2026-11-05 09:16:00"),
            self.bar("2026-11-05 09:18:00"),
            self.bar("2026-11-05 09:19:00"),
        ]

        self.assertEqual(
            anchored_completed_five_minute_bars(
                bars,
                datetime.fromisoformat("2026-11-05 09:19:00"),
            ),
            [],
        )
        completed = anchored_completed_five_minute_bars(
            bars,
            datetime.fromisoformat("2026-11-05 09:20:00"),
        )

        self.assertEqual(len(completed), 1)
        self.assertEqual(completed[0]["timestamp"], "2026-11-05 09:20:00")
        self.assertEqual(completed[0]["volume"], 40)

    def test_rv20_counts_an_entirely_missing_bucket_as_zero_volume(self):
        bars = []
        start = datetime.fromisoformat("2026-11-05 09:15:00")
        for slot in range(21):
            if slot == 10:
                continue
            for minute in range(5):
                timestamp = start + timedelta(minutes=slot * 5 + minute)
                bars.append(self.bar(timestamp.isoformat(sep=" "), volume=20))
        bars.append(self.bar("2026-11-05 11:04:00", volume=20))

        relative_volume = anchored_option_rv20_by_timestamp(bars)
        expected_timestamp = datetime.fromisoformat("2026-11-05 11:04:00")

        self.assertAlmostEqual(relative_volume[expected_timestamp], 100 / 95)

    def test_stop_slippage_uses_the_lower_of_stop_and_bar_open(self):
        def resolver(*args, **kwargs):
            return (
                "STOP",
                -10.0,
                False,
                False,
                datetime.fromisoformat("2026-11-05 10:01:00"),
            )

        resolve = _with_stop_slippage(resolver, 0.05)
        result = resolve(
            datetime.fromisoformat("2026-11-05 10:00:00"),
            100.0,
            90.0,
            110.0,
            120.0,
            [{
                **self.bar("2026-11-05 10:01:00", volume=0),
                "open": "88",
                "low": "87",
            }],
        )

        self.assertEqual(result[0], "STOP")
        self.assertAlmostEqual(result[1], 87.95 - 100)


if __name__ == "__main__":
    unittest.main()
