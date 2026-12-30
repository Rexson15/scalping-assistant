import unittest
from datetime import datetime

from kingmaker_strategy import IndicatorBar
from kingultimate_test import (
    _combined_entry_side,
    _hybrid_entry_side,
    _summary_rows,
    _trade_record,
    _trend_rsi_side,
)


class KingUltimateTestTests(unittest.TestCase):
    def test_entry_requires_matching_kingmaker_and_breakout_sides(self):
        self.assertEqual(
            _combined_entry_side("CE", "CE"),
            "CE",
        )
        self.assertEqual(
            _combined_entry_side("PE", "PE"),
            "PE",
        )
        self.assertIsNone(_combined_entry_side("CE", "PE"))
        self.assertIsNone(_combined_entry_side(None, "CE"))

    def test_trend_rsi_filter_uses_aligned_trend_and_midline(self):
        bullish = IndicatorBar(
            datetime(2026, 11, 5, 10, 0),
            100, 105, 99, 104, 101, 1, 55, 110, 90,
        )
        bearish = IndicatorBar(
            datetime(2026, 11, 5, 10, 5),
            100, 101, 95, 96, 99, -1, 45, 110, 90,
        )
        neutral_rsi = IndicatorBar(
            datetime(2026, 11, 5, 10, 10),
            100, 105, 99, 104, 101, 1, 50, 110, 90,
        )

        self.assertEqual(_trend_rsi_side(bullish), "CE")
        self.assertEqual(_trend_rsi_side(bearish), "PE")
        self.assertIsNone(_trend_rsi_side(neutral_rsi))

    def test_window_variant_accepts_only_recent_aligned_confirmation(self):
        indicator = IndicatorBar(
            datetime(2026, 11, 5, 10, 0),
            100, 105, 99, 104, 101, 1, 55, 110, 90,
        )
        misaligned_indicator = IndicatorBar(
            datetime(2026, 11, 5, 10, 0),
            100, 105, 99, 104, 101, -1, 55, 110, 90,
        )
        confirmations = [None, None, "CE", None, None, None]

        self.assertEqual(
            _hybrid_entry_side(
                variant="kingmaker_window",
                indicator=indicator,
                kingmaker_sides=confirmations,
                breakout_side="CE",
                bar_index=4,
            ),
            "CE",
        )
        self.assertIsNone(
            _hybrid_entry_side(
                variant="kingmaker_window",
                indicator=misaligned_indicator,
                kingmaker_sides=confirmations,
                breakout_side="CE",
                bar_index=4,
            ),
        )
        self.assertIsNone(
            _hybrid_entry_side(
                variant="kingmaker_window",
                indicator=indicator,
                kingmaker_sides=confirmations,
                breakout_side="CE",
                bar_index=5,
            ),
        )

    def test_trade_record_uses_requested_lot_count(self):
        position = {
            "variant": "strict",
            "index": "NIFTY",
            "session_date": "2026-11-05",
            "signal_timestamp": "2026-11-05 09:20:00",
            "entry_timestamp": "2026-11-05 09:20:00",
            "side": "CE",
            "filter_confirmation_side": "CE",
            "three_bar_breakout_side": "CE",
            "option_symbol": "NIFTYTESTCE",
            "option_expiry": "2026-11-12",
            "strike": 25000,
            "selection_premium": 250,
            "target_premium": 250,
            "option_entry": 100,
            "lot_size": 65,
        }
        exit_bar = {
            "timestamp": "2026-11-05 10:45:00",
            "open": "110",
        }

        trade = _trade_record(position, exit_bar, "TIME_EXIT", lots=1)

        self.assertEqual(trade["lots"], 1)
        self.assertEqual(trade["gross_pnl_inr"], "650.00")

    def test_summary_reports_open_marks_separately(self):
        summary = _summary_rows(
            trades=[],
            marks=[{
                "month": "2026-12",
                "index": "NIFTY",
                "marked_pnl_inr": "50.00",
            }],
            coverage=[{
                "session_date": "2026-12-09",
                "index": "NIFTY",
                "session_complete": "no",
            }],
            missed_by_index={"NIFTY": 0, "SENSEX": 0},
            variant="trend_rsi",
        )

        nifty = next(row for row in summary if row["index"] == "NIFTY")
        self.assertEqual(nifty["closed_trades"], 0)
        self.assertEqual(nifty["open_positions"], 1)
        self.assertEqual(nifty["open_mark_pnl_inr"], "50.00")


if __name__ == "__main__":
    unittest.main()
