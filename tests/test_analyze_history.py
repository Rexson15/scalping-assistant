import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from analyze_history import analyze_file, analyze_rows
from signal_engine import Opportunity


class HistoricalAnalysisTests(unittest.TestCase):
    def test_candidate_scoring_uses_combined_profile(self):
        rows = [
            {
                "timestamp": "2026-11-19 15:29:00",
                "instrument_token": token,
                "index": "NIFTY",
                "symbol": symbol,
                "expiry": "2026-11-23" if option_type == "CE" else "",
                "strike": "100" if option_type == "CE" else "",
                "option_type": option_type,
                "open": "100",
                "high": "101",
                "low": "99",
                "close": "100",
                "volume": "100",
            }
            for token, symbol, option_type in (
                ("1", "NIFTY", "INDEX"),
                ("2", "NIFTY_TEST_CE", "CE"),
            )
        ]
        combined_result = Opportunity(
            option_type="CE",
            score=13,
            maximum_score=15,
            qualifies=True,
            status="TRIGGERED",
            setup="H1",
            entry_trigger=100.0,
            stop_loss=95.0,
            target_1=105.0,
            target_2=110.0,
            confirmations=("Brooks trend + Always-In", "relative volume"),
            missing_confirmations=(),
        )

        with patch(
            "analyze_history.score_combined_frames",
            return_value=combined_result,
        ) as combined_scorer:
            candidates, stale_count = analyze_rows(rows)

        self.assertEqual(stale_count, 0)
        self.assertEqual(len(candidates), 1)
        self.assertIs(candidates[0].result, combined_result)
        combined_scorer.assert_called_once()

    def test_excludes_option_strikes_more_than_300_points_from_spot(self):
        rows = [
            {
                "timestamp": "2026-11-19 15:29:00",
                "instrument_token": token,
                "index": "NIFTY",
                "symbol": symbol,
                "expiry": expiry,
                "strike": strike,
                "option_type": option_type,
                "open": "100",
                "high": "101",
                "low": "99",
                "close": close,
                "volume": "100",
            }
            for token, symbol, expiry, strike, option_type, close in (
                ("1", "NIFTY", "", "", "INDEX", "24000"),
                ("2", "NIFTY_FAR_CE", "2026-11-23", "24301", "CE", "100"),
            )
        ]

        with patch("analyze_history.score_combined_frames") as scorer:
            candidates, stale_count = analyze_rows(rows)

        self.assertEqual(stale_count, 0)
        self.assertEqual(candidates, [])
        scorer.assert_not_called()

    def test_skips_option_history_without_recent_matching_index_bar(self):
        rows = [
            {
                "timestamp": "2026-11-19 15:30:00",
                "instrument_token": "1",
                "index": "NIFTY",
                "symbol": "NIFTY",
                "expiry": "",
                "strike": "",
                "option_type": "INDEX",
                "open": "100",
                "high": "101",
                "low": "99",
                "close": "100",
                "volume": "0",
            },
            {
                "timestamp": "2026-11-19 15:40:00",
                "instrument_token": "2",
                "index": "NIFTY",
                "symbol": "NIFTY_TEST_CE",
                "expiry": "2026-11-23",
                "strike": "100",
                "option_type": "CE",
                "open": "10",
                "high": "11",
                "low": "9",
                "close": "10",
                "volume": "100",
            },
        ]
        fields = list(rows[0])

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "history.csv"
            with open(path, "w", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(file, fieldnames=fields)
                writer.writeheader()
                writer.writerows(rows)

            candidates, stale_count = analyze_file(path)

        self.assertEqual(candidates, [])
        self.assertEqual(stale_count, 1)

    def test_aligns_later_option_bars_to_latest_underlying_bar(self):
        rows = [
            {
                "timestamp": timestamp,
                "instrument_token": token,
                "index": "NIFTY",
                "symbol": symbol,
                "expiry": "2026-11-23" if option_type == "CE" else "",
                "strike": "100" if option_type == "CE" else "",
                "option_type": option_type,
                "open": "100",
                "high": "101",
                "low": "99",
                "close": "100",
                "volume": "100",
            }
            for timestamp, token, symbol, option_type in (
                ("2026-11-19 15:29:00", "1", "NIFTY", "INDEX"),
                ("2026-11-19 15:29:00", "2", "NIFTY_TEST_CE", "CE"),
                ("2026-11-19 15:39:00", "2", "NIFTY_TEST_CE", "CE"),
            )
        ]
        fields = list(rows[0])

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "history.csv"
            with open(path, "w", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(file, fieldnames=fields)
                writer.writeheader()
                writer.writerows(rows)

            candidates, stale_count = analyze_file(path)

        self.assertEqual(len(candidates), 1)
        self.assertEqual(stale_count, 0)
        self.assertEqual(
            candidates[0].last_bar_time.isoformat(),
            "2026-11-19T15:29:00",
        )


if __name__ == "__main__":
    unittest.main()
