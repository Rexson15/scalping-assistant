import unittest
from datetime import date
from pathlib import Path

from backtest_gamma_blast import (
    _is_market_bar,
    _select_atm_call,
    _summary_rows,
)


class GammaBlastBacktestTests(unittest.TestCase):
    def test_market_bar_window_excludes_after_close_data(self):
        session_date = date(2026, 11, 25)

        self.assertTrue(_is_market_bar({
            "timestamp": "2026-11-25 15:29:00",
            "partial": "0",
        }, session_date))
        self.assertFalse(_is_market_bar({
            "timestamp": "2026-11-25 15:30:00",
            "partial": "0",
        }, session_date))
        self.assertFalse(_is_market_bar({
            "timestamp": "2026-11-25 15:28:00",
            "partial": "1",
        }, session_date))

    def test_selects_nearest_expiry_atm_call_and_lot_size(self):
        rows = [
            {
                "index": "NIFTY",
                "option_type": "CE",
                "expiry": "2026-12-08",
                "strike": "25500",
                "symbol": "NIFTY_CALL_25500",
                "lot_size": "65",
            },
            {
                "index": "NIFTY",
                "option_type": "CE",
                "expiry": "2026-12-08",
                "strike": "25600",
                "symbol": "NIFTY_CALL_25600",
                "lot_size": "65",
            },
            {
                "index": "NIFTY",
                "option_type": "CE",
                "expiry": "2026-12-15",
                "strike": "25500",
                "symbol": "NIFTY_LATER_CALL",
                "lot_size": "65",
            },
        ]

        selected = _select_atm_call(date(2026, 12, 1), 25550, rows)

        self.assertEqual(
            selected,
            ("2026-12-08", 25500.0, "NIFTY_CALL_25500", 65),
        )

    def test_partial_session_mark_is_not_realized_pnl(self):
        session_date = date(2026, 12, 2)
        coverage = [{
            "session_date": "2026-12-02",
            "status": "READY",
        }]
        trades = [
            {
                "session_date": "2026-12-02",
                "gross_pnl_inr": "100.00",
                "exit_reason": "TARGET",
            },
            {
                "session_date": "2026-12-02",
                "gross_pnl_inr": "468.00",
                "exit_reason": "DATA_END_LAST_MARK",
            },
        ]

        rows = _summary_rows(
            [(session_date, Path("partial.csv"), False)],
            coverage,
            trades,
        )

        self.assertEqual(rows[-1]["closed_trades"], 1)
        self.assertEqual(rows[-1]["marked_positions"], 1)
        self.assertEqual(rows[-1]["gross_pnl_inr"], "100.00")
        self.assertEqual(rows[-1]["marked_pnl_inr"], "468.00")


if __name__ == "__main__":
    unittest.main()
