import unittest

from backtest_supertrend_3bar import _select_option, _trade_record


class SupertrendThreeBarBacktestTests(unittest.TestCase):
    def test_selects_nearest_expiry_then_atm_strike(self):
        options_by_time = {
            ("NIFTY", "CE", "2026-11-05 09:19:00"): [
                {
                    "expiry": "2026-11-12",
                    "strike": "25000",
                    "close": "251",
                    "symbol": "FAR_EXPIRY_ATM",
                },
                {
                    "expiry": "2026-11-05",
                    "strike": "24900",
                    "close": "250",
                    "symbol": "NEAR_EXPIRY_OTM",
                },
                {
                    "expiry": "2026-11-05",
                    "strike": "25000",
                    "close": "280",
                    "symbol": "NEAR_EXPIRY_ATM",
                },
            ],
        }
        rows_by_symbol = {
            ("NIFTY", "NEAR_EXPIRY_ATM"): [{
                "timestamp": "2026-11-05 09:20:00",
                "open": "281",
            }],
        }

        selection = _select_option(
            index="NIFTY",
            side="CE",
            signal_bar={
                "timestamp": "2026-11-05 09:20:00",
                "close": 25000,
            },
            options_by_time=options_by_time,
            rows_by_symbol=rows_by_symbol,
        )

        self.assertIsNotNone(selection)
        selected, fill, target = selection
        self.assertEqual(selected["symbol"], "NEAR_EXPIRY_ATM")
        self.assertEqual(fill["open"], "281")
        self.assertEqual(target, 250)

    def test_trade_record_calculates_two_lot_gross_pnl(self):
        position = {
            "index": "NIFTY",
            "side": "PE",
            "session_date": "2026-11-05",
            "signal_timestamp": "2026-11-05 09:20:00",
            "entry_timestamp": "2026-11-05 09:20:00",
            "option_symbol": "NIFTYTESTPE",
            "option_expiry": "2026-11-12",
            "strike": "25000",
            "selection_premium": 255,
            "target_premium": 250,
            "option_entry": 257,
            "lot_size": 65,
        }
        exit_bar = {
            "timestamp": "2026-11-05 10:45:00",
            "open": "202",
        }

        trade = _trade_record(position, exit_bar, "OPPOSITE_SUPERTREND_FLIP")

        self.assertEqual(trade["lots"], 2)
        self.assertEqual(trade["gross_pnl_inr"], "-7150.00")


if __name__ == "__main__":
    unittest.main()
