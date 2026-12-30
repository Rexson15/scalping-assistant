import unittest
from datetime import datetime, time, timedelta

from backtest_lim_5m import (
    LimSignal,
    aggregate_five_minute_bars,
    generate_lim_signals,
    simulate_trade,
)


def _bar(timestamp, opening, high, low, close):
    return {
        "timestamp": timestamp,
        "open": opening,
        "high": high,
        "low": low,
        "close": close,
        "volume": 0,
    }


class LimFiveMinuteBacktestTests(unittest.TestCase):
    def test_aggregation_skips_incomplete_five_minute_groups(self):
        start = datetime.fromisoformat("2026-11-05 09:15:00")
        bars = [
            _bar(
                (start + timedelta(minutes=minute)).isoformat(sep=" "),
                100 + minute,
                101 + minute,
                99 + minute,
                100 + minute,
            )
            for minute in range(7)
        ]

        result = aggregate_five_minute_bars(bars)

        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["timestamp"], "2026-11-05 09:20:00")
        self.assertEqual(result[0]["open"], 100)
        self.assertEqual(result[0]["close"], 104)

    def test_failed_green_break_resets_until_a_new_red_candle(self):
        bars = [
            _bar("2026-11-05 09:30:00", 101, 102, 99, 100),
            _bar("2026-11-05 09:35:00", 98, 100, 97, 99),
            _bar("2026-11-05 09:40:00", 99, 102, 98, 101),
            _bar("2026-11-05 09:45:00", 103, 104, 101, 102),
            _bar("2026-11-05 09:50:00", 101, 102, 98, 99),
            _bar("2026-11-05 09:55:00", 99, 103, 98, 102),
        ]

        signals = generate_lim_signals(
            "NIFTY",
            bars,
            [None] * len(bars),
            start_time=time(9, 30),
            end_time=time(15, 20),
        )

        self.assertEqual(len(signals), 1)
        self.assertEqual(signals[0].timestamp, datetime.fromisoformat(bars[-1]["timestamp"]))
        self.assertEqual(signals[0].direction, "long")
        self.assertEqual(signals[0].trigger_level, 99)

    def test_extreme_trigger_uses_prior_red_high(self):
        bars = [
            _bar("2026-11-05 09:30:00", 101, 104, 98, 100),
            _bar("2026-11-05 09:35:00", 100, 106, 99, 105),
        ]

        signals = generate_lim_signals(
            "NIFTY",
            bars,
            [None, None],
            level_mode="extreme",
        )

        self.assertEqual(len(signals), 1)
        self.assertEqual(signals[0].trigger_level, 104)

    def test_short_signal_breaks_prior_green_close(self):
        bars = [
            _bar("2026-11-05 09:30:00", 100, 103, 99, 102),
            _bar("2026-11-05 09:35:00", 103, 104, 100, 101),
        ]

        signals = generate_lim_signals(
            "NIFTY",
            bars,
            [None, None],
        )

        self.assertEqual(len(signals), 1)
        self.assertEqual(signals[0].direction, "short")
        self.assertEqual(signals[0].trigger_level, 102)

    def test_intrabar_stop_wins_when_stop_and_target_both_touch(self):
        signal = LimSignal(
            timestamp=datetime.fromisoformat("2026-11-05 09:30:00"),
            index="NIFTY",
            direction="long",
            entry=100,
            anchor=100,
            trigger_level=99,
            strength=1,
            al_brooks_setup=None,
        )
        bars = [
            _bar("2026-11-05 09:30:00", 100, 111, 89, 105),
        ]

        trade = simulate_trade(
            signal,
            bars,
            stop_points=10,
            target_1_points=10,
            target_2_points=20,
        )

        self.assertEqual(trade["ExitReason"], "STOP")
        self.assertFalse(trade["Target1Hit"])
        self.assertEqual(trade["TradePoints"], -10)

    def test_targets_book_two_equal_units_at_separate_levels(self):
        signal = LimSignal(
            timestamp=datetime.fromisoformat("2026-11-05 09:30:00"),
            index="NIFTY",
            direction="long",
            entry=100,
            anchor=100,
            trigger_level=99,
            strength=1,
            al_brooks_setup="range_breakout",
        )
        bars = [
            _bar("2026-11-05 09:30:00", 100, 121, 100, 120),
        ]

        trade = simulate_trade(
            signal,
            bars,
            stop_points=10,
            target_1_points=10,
            target_2_points=20,
        )

        self.assertEqual(trade["ExitReason"], "TARGET_2")
        self.assertTrue(trade["Target1Hit"])
        self.assertTrue(trade["Target2Hit"])
        self.assertEqual(trade["TotalPointsForTwoUnits"], 30)
        self.assertEqual(trade["TradePoints"], 15)


if __name__ == "__main__":
    unittest.main()
