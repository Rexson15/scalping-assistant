import unittest
from datetime import datetime

from backtest_signals import Trigger, _in_entry_window, resolve_outcome


def trigger():
    return Trigger(
        index="NIFTY",
        symbol="NIFTY_TEST_CE",
        option_type="CE",
        instrument_token="101",
        timestamp=datetime(2026, 11, 19, 10, 0),
        score=9,
        entry=100.0,
        stop=95.0,
        target_1=105.0,
        target_2=110.0,
    )


class BacktestTests(unittest.TestCase):
    def test_target_then_stop_counts_target_one_only(self):
        outcome = resolve_outcome(trigger(), [
            {
                "timestamp": "2026-11-19 10:01:00",
                "high": "106",
                "low": "99",
            },
            {
                "timestamp": "2026-11-19 10:02:00",
                "high": "104",
                "low": "94",
            },
        ])

        self.assertTrue(outcome.target_1_hit)
        self.assertFalse(outcome.target_2_hit)
        self.assertTrue(outcome.stop_after_target_1)

    def test_same_bar_stop_and_target_counts_stop_first(self):
        outcome = resolve_outcome(trigger(), [{
            "timestamp": "2026-11-19 10:01:00",
            "high": "111",
            "low": "94",
        }])

        self.assertFalse(outcome.target_1_hit)
        self.assertFalse(outcome.target_2_hit)
        self.assertTrue(outcome.stop_before_target_1)

    def test_entry_window_is_inclusive_at_both_ends(self):
        self.assertTrue(_in_entry_window(
            datetime(2026, 11, 19, 9, 30),
            datetime(2026, 11, 19).date(),
        ))
        self.assertTrue(_in_entry_window(
            datetime(2026, 11, 19, 15, 30),
            datetime(2026, 11, 19).date(),
        ))
        self.assertFalse(_in_entry_window(
            datetime(2026, 11, 19, 9, 29),
            datetime(2026, 11, 19).date(),
        ))


if __name__ == "__main__":
    unittest.main()
