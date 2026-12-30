import unittest
from datetime import date

from backtest_broken_wing_butterfly import (
    BWBConfig,
    calculate_expiry_payoff,
    replay_index_session,
)


class BrokenWingButterflyTests(unittest.TestCase):
    def test_article_example_expiry_payoffs(self):
        premiums = (36.5, 23.5, 8.5)
        self.assertEqual(
            calculate_expiry_payoff(1100, 1140, 1160, 1200, *premiums),
            2.0,
        )
        self.assertEqual(
            calculate_expiry_payoff(1160, 1140, 1160, 1200, *premiums),
            22.0,
        )
        self.assertEqual(
            calculate_expiry_payoff(1250, 1140, 1160, 1200, *premiums),
            -18.0,
        )

    def test_replay_uses_unbalanced_call_wing_and_adverse_slippage(self):
        session_date = date(2026, 11, 30)
        rows = [
            {
                "timestamp": "2026-11-30 09:30:00",
                "index": "NIFTY",
                "option_type": "INDEX",
                "open": "25820",
                "partial": "0",
            },
        ]
        for strike, entry, exit_price in (
            (25750, 100, 120),
            (25800, 80, 90),
            (25850, 70, 75),
            (25900, 50, 55),
        ):
            for timestamp, price in (
                ("2026-11-30 09:30:00", entry),
                ("2026-11-30 15:25:00", exit_price),
            ):
                rows.append({
                    "timestamp": timestamp,
                    "index": "NIFTY",
                    "option_type": "CE",
                    "expiry": "2026-12-01",
                    "strike": str(strike),
                    "open": str(price),
                    "partial": "0",
                })

        trade, reason = replay_index_session(
            session_date,
            rows,
            "NIFTY",
            BWBConfig(slippage_points_per_fill=0.0),
        )

        self.assertIsNone(reason)
        self.assertIsNotNone(trade)
        assert trade is not None
        self.assertEqual(
            (trade["strike_a"], trade["strike_b"], trade["strike_c_skipped"], trade["strike_d"]),
            (25750, 25800, 25850, 25900),
        )
        self.assertEqual(trade["gross_points"], 5.0)
        self.assertEqual(trade["gross_pnl_inr"], 325.0)
        self.assertGreater(trade["fees_inr"], 0)
        self.assertLess(trade["net_pnl_inr"], trade["gross_pnl_inr"])

    def test_missing_exit_bar_is_reported_as_skipped(self):
        rows = [
            {
                "timestamp": "2026-11-30 09:30:00",
                "index": "NIFTY",
                "option_type": "INDEX",
                "open": "25820",
                "partial": "0",
            },
        ]
        for strike, price in ((25750, 100), (25800, 80), (25900, 50)):
            rows.append({
                "timestamp": "2026-11-30 09:30:00",
                "index": "NIFTY",
                "option_type": "CE",
                "expiry": "2026-12-01",
                "strike": str(strike),
                "open": str(price),
                "partial": "0",
            })

        trade, reason = replay_index_session(
            date(2026, 11, 30), rows, "NIFTY"
        )

        self.assertIsNone(trade)
        self.assertEqual(reason, "missing A exit bar at 15:25")


if __name__ == "__main__":
    unittest.main()
