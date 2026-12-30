import unittest
from datetime import datetime

from kasliwal_strategy import (
    CombinedBar,
    add_supertrend,
    build_combined_bars,
    simulate_short_premium_day,
)


class KasliwalStrategyTests(unittest.TestCase):
    def test_combined_bar_matches_pine_body_only_high_low(self):
        call = [{
            "timestamp": "2026-12-01 09:15:00",
            "open": 100,
            "high": 120,
            "low": 90,
            "close": 110,
        }]
        put = [{
            "timestamp": "2026-12-01 09:15:00",
            "open": 50,
            "high": 60,
            "low": 40,
            "close": 45,
        }]

        result = build_combined_bars(call, put)

        self.assertEqual(
            (result[0].open, result[0].high, result[0].low, result[0].close),
            (150, 155, 150, 155),
        )

    def test_supertrend_warms_up_for_seven_bars(self):
        bars = [
            CombinedBar(
                datetime(2026, 12, 1, 9, 15 + index),
                100 + index,
                102 + index,
                99 + index,
                101 + index,
            )
            for index in range(7)
        ]

        result = add_supertrend(bars)

        self.assertTrue(all(bar.supertrend is None for bar in result[:6]))
        self.assertIsNotNone(result[6].supertrend)

    def test_st_exit_reentry_and_time_exit_pnl(self):
        bars = [
            CombinedBar(
                datetime.fromisoformat("2026-12-01 09:30:00"),
                100, 100, 95, 95, 110,
            ),
            CombinedBar(
                datetime.fromisoformat("2026-12-01 09:31:00"),
                95, 115, 95, 115, 110,
            ),
            CombinedBar(
                datetime.fromisoformat("2026-12-01 09:32:00"),
                115, 115, 105, 105, 110,
            ),
            CombinedBar(
                datetime.fromisoformat("2026-12-01 15:20:00"),
                102, 102, 99, 99, 110,
            ),
        ]

        trades, pnl, stopped = simulate_short_premium_day(
            {"NIFTY": bars},
            {"NIFTY": ("2026-12-08", 20000, 19500, 20)},
        )

        self.assertEqual(
            [trade.exit_reason for trade in trades],
            ["SUPERTREND_EXIT", "TIME_EXIT"],
        )
        self.assertFalse(trades[0].position.reentry)
        self.assertTrue(trades[1].position.reentry)
        self.assertEqual(pnl, -240)
        self.assertFalse(stopped)

    def test_shared_daily_loss_cap_closes_and_blocks_reentry(self):
        bars = [
            CombinedBar(
                datetime.fromisoformat("2026-12-01 09:30:00"),
                100, 260, 100, 260, 300,
            ),
            CombinedBar(
                datetime.fromisoformat("2026-12-01 09:31:00"),
                260, 265, 260, 265, 300,
            ),
        ]

        trades, pnl, stopped = simulate_short_premium_day(
            {"NIFTY": bars},
            {"NIFTY": ("2026-12-08", 20000, 19500, 20)},
            daily_loss_limit_inr=3000,
        )

        self.assertEqual(len(trades), 1)
        self.assertEqual(trades[0].exit_reason, "DAILY_MTM_STOP")
        self.assertEqual(pnl, -3200)
        self.assertTrue(stopped)


if __name__ == "__main__":
    unittest.main()
