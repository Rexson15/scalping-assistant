import unittest
from datetime import datetime

from gamma_blast_strategy import (
    SignalBar,
    calculate_signal_bars,
    literal_expiry_window,
    simulate_option_day,
)


class GammaBlastStrategyTests(unittest.TestCase):
    def test_literal_expiry_filter_allows_monday_through_thursday(self):
        days = [
            datetime(2026, 11, 16, 10).weekday(),
            datetime(2026, 11, 17, 10).weekday(),
            datetime(2026, 11, 18, 10).weekday(),
            datetime(2026, 11, 19, 10).weekday(),
            datetime(2026, 11, 20, 10).weekday(),
        ]

        self.assertEqual(days, [0, 1, 2, 3, 4])
        self.assertTrue(literal_expiry_window(datetime(2026, 11, 16, 10)))
        self.assertTrue(literal_expiry_window(datetime(2026, 11, 19, 10)))
        self.assertFalse(literal_expiry_window(datetime(2026, 11, 20, 10)))

    def test_vwap_uses_option_volume_and_stays_missing_without_volume(self):
        bars = [
            {
                "timestamp": "2026-12-01 09:15:00",
                "open": 100,
                "high": 101,
                "low": 99,
                "close": 100,
                "volume": 1,
            },
            {
                "timestamp": "2026-12-01 09:16:00",
                "open": 120,
                "high": 121,
                "low": 119,
                "close": 120,
                "volume": 3,
            },
        ]

        signals = calculate_signal_bars(bars)
        no_volume = calculate_signal_bars([
            {**bar, "volume": 0} for bar in bars
        ])

        self.assertEqual(signals[1].vwap, 115)
        self.assertIsNone(no_volume[0].vwap)
        self.assertIsNone(no_volume[1].vwap)

    def test_signal_fills_next_bar_and_bracket_closes_at_target(self):
        bars = [
            SignalBar(
                datetime(2026, 11, 16, 9, 15),
                100, 101, 99, 100, 10, 10, 1, 99, True,
            ),
            SignalBar(
                datetime(2026, 11, 16, 9, 16),
                101, 131, 100, 125, 10, 10, 1, 100, False,
            ),
        ]

        trades = simulate_option_day(bars, lot_size=65)

        self.assertEqual(len(trades), 1)
        self.assertEqual(trades[0].entry_timestamp, bars[1].timestamp)
        self.assertEqual(trades[0].option_entry, 101)
        self.assertEqual(trades[0].option_exit, 130)
        self.assertEqual(trades[0].exit_reason, "TARGET")
        self.assertEqual(trades[0].lots, 1)

    def test_stop_wins_if_stop_and_target_both_hit(self):
        bars = [
            SignalBar(
                datetime(2026, 11, 16, 9, 15),
                100, 101, 99, 100, 10, 10, 1, 99, True,
            ),
            SignalBar(
                datetime(2026, 11, 16, 9, 16),
                101, 135, 80, 120, 10, 10, 1, 100, False,
            ),
        ]

        trades = simulate_option_day(bars, lot_size=65)

        self.assertEqual(trades[0].option_exit, 85)
        self.assertEqual(trades[0].exit_reason, "STOP")

    def test_end_of_day_close_and_partial_mark_are_distinguished(self):
        bars = [
            SignalBar(
                datetime(2026, 11, 16, 9, 15),
                100, 101, 99, 100, 10, 10, 1, 99, True,
            ),
            SignalBar(
                datetime(2026, 11, 16, 9, 16),
                101, 102, 100, 102, 10, 10, 1, 100, False,
            ),
        ]

        complete = simulate_option_day(
            bars,
            lot_size=65,
            complete_session=True,
        )
        partial = simulate_option_day(
            bars,
            lot_size=65,
            complete_session=False,
        )

        self.assertEqual(complete[0].exit_reason, "SESSION_END_CLOSE")
        self.assertEqual(partial[0].exit_reason, "DATA_END_LAST_MARK")

    def test_budget_skips_entry_when_one_lot_is_unaffordable(self):
        bars = [
            SignalBar(
                datetime(2026, 11, 16, 9, 15),
                200, 201, 199, 200, 10, 10, 1, 199, True,
            ),
            SignalBar(
                datetime(2026, 11, 16, 9, 16),
                200, 201, 199, 200, 10, 10, 1, 200, False,
            ),
        ]

        trades = simulate_option_day(bars, lot_size=65)

        self.assertEqual(trades, [])


if __name__ == "__main__":
    unittest.main()
