import unittest
from datetime import date
from pathlib import Path

from backtest_kasliwal_strategy import (
    _summary,
    _select_expiry,
    _select_otm5_strikes,
)


class KasliwalBacktestSelectionTests(unittest.TestCase):
    def test_expiry_day_uses_next_available_expiry(self):
        options = [
            {"expiry": "2026-12-01"},
            {"expiry": "2026-12-08"},
        ]

        expiry, status = _select_expiry(
            date(2026, 12, 1),
            options,
        )

        self.assertEqual(expiry, "2026-12-08")
        self.assertEqual(status, "OK")

    def test_expiry_day_is_skipped_when_next_contract_is_missing(self):
        expiry, status = _select_expiry(
            date(2026, 12, 1),
            [{"expiry": "2026-12-01"}],
        )

        self.assertIsNone(expiry)
        self.assertEqual(status, "EXPIRY_DAY_NEXT_WEEK_DATA_MISSING")

    def test_otm5_selects_five_listed_strike_steps_from_atm(self):
        options = [
            {
                "expiry": "2026-12-08",
                "strike": str(strike),
                "option_type": option_type,
            }
            for strike in range(75, 126, 5)
            for option_type in ("CE", "PE")
        ]

        strikes = _select_otm5_strikes(100, options, "2026-12-08")

        self.assertEqual(strikes, (125, 75))

    def test_partial_session_mark_is_not_counted_as_a_closed_trade(self):
        session_date = date(2026, 12, 2)
        rows = _summary(
            [(session_date, Path("partial.csv"), False)],
            [{"session_date": "2026-12-02", "status": "READY"}],
            [
                {
                    "session_date": "2026-12-02",
                    "gross_pnl_inr": "100.00",
                    "exit_reason": "SUPERTREND",
                },
                {
                    "session_date": "2026-12-02",
                    "gross_pnl_inr": "468.00",
                    "exit_reason": "DATA_END_LAST_MARK",
                },
            ],
            {session_date: False},
        )

        self.assertEqual(rows[-1]["trades"], 1)
        self.assertEqual(rows[-1]["marked_positions"], 1)
        self.assertEqual(rows[-1]["gross_pnl_inr"], "100.00")
        self.assertEqual(rows[-1]["marked_pnl_inr"], "468.00")


if __name__ == "__main__":
    unittest.main()
