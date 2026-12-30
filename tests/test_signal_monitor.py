import csv
import tempfile
import unittest
from datetime import datetime
from pathlib import Path

from analyze_history import ScoredCandidate
from signal_engine import Opportunity
from telegram_alerts import AlertCandidate
from signal_monitor import (
    CandleStore,
    CsvTail,
    build_alert_digest,
    first_exit_after_trigger,
    is_current_live_bar,
)


class SignalMonitorTests(unittest.TestCase):
    @staticmethod
    def scored_candidate(
        symbol,
        option_type,
        strike,
        score,
        *,
        spot=25000.0,
        expiry="2026-11-23",
    ):
        result = Opportunity(
            option_type=option_type,
            score=score,
            maximum_score=15,
            qualifies=True,
            status="TRIGGERED",
            setup="H1",
            entry_trigger=100.0,
            stop_loss=95.0,
            target_1=105.0,
            target_2=110.0,
            confirmations=("momentum",),
            missing_confirmations=(),
        )
        return ScoredCandidate(
            index="NIFTY",
            symbol=symbol,
            expiry=expiry,
            strike=str(strike),
            index_close=spot,
            result=result,
            last_bar_time=datetime(2026, 11, 20, 10, 0),
        )

    def test_digest_selects_best_itm_atm_and_capped_otm_then_one_final(self):
        digest = build_alert_digest([
            self.scored_candidate("ITM_CE", "CE", 24900, 9),
            self.scored_candidate("ATM_CE", "CE", 25000, 10),
            self.scored_candidate("ATM_PE", "PE", 25000, 11),
            self.scored_candidate("OTM_CE", "CE", 25100, 12),
            self.scored_candidate("TOO_FAR_CE", "CE", 25400, 12),
            self.scored_candidate("TOO_FAR_ITM_CE", "CE", 24600, 15),
            self.scored_candidate("TOO_FAR_ITM_PE", "PE", 25600, 15),
        ])

        self.assertIsNotNone(digest)
        self.assertEqual(digest.sections[0].itm.symbol, "ITM_CE")
        self.assertEqual(digest.sections[0].atm.symbol, "ATM_PE")
        self.assertEqual(digest.sections[0].otm.symbol, "OTM_CE")
        self.assertEqual(digest.best_category, "OTM")
        self.assertEqual(digest.best_candidate.symbol, "OTM_CE")

    def test_digest_returns_none_when_all_candidates_are_outside_spot_band(self):
        digest = build_alert_digest([
            self.scored_candidate("DEEP_ITM_CE", "CE", 24600, 15),
            self.scored_candidate("DEEP_ITM_PE", "PE", 25600, 15),
        ])

        self.assertIsNone(digest)

    def test_digest_returns_none_when_no_candidate_qualifies(self):
        candidate = self.scored_candidate("NIFTY_CE", "CE", 25000, 12)
        candidate = ScoredCandidate(
            index=candidate.index,
            symbol=candidate.symbol,
            expiry=candidate.expiry,
            strike=candidate.strike,
            index_close=candidate.index_close,
            result=Opportunity(
                option_type="CE",
                score=12,
                maximum_score=12,
                qualifies=False,
                status=None,
                setup=None,
                entry_trigger=None,
                stop_loss=None,
                target_1=None,
                target_2=None,
                confirmations=(),
                missing_confirmations=(),
            ),
            last_bar_time=candidate.last_bar_time,
        )

        self.assertIsNone(build_alert_digest([candidate]))

    def test_csv_tail_reads_appended_rows_once(self):
        fields = ["timestamp", "instrument_token", "partial"]
        row_one = {
            "timestamp": "2026-11-20 09:15:00",
            "instrument_token": "101",
            "partial": "0",
        }
        row_two = {
            "timestamp": "2026-11-20 09:16:00",
            "instrument_token": "101",
            "partial": "0",
        }

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "candles.csv"
            with open(path, "w", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(file, fieldnames=fields)
                writer.writeheader()
                writer.writerow(row_one)

            tail = CsvTail()
            self.assertEqual(tail.read_new_rows(path), [row_one])
            self.assertEqual(tail.read_new_rows(path), [])

            with open(path, "a", newline="", encoding="utf-8") as file:
                csv.DictWriter(file, fieldnames=fields).writerow(row_two)

            self.assertEqual(tail.read_new_rows(path), [row_two])

    def test_csv_tail_can_skip_an_existing_large_file(self):
        fields = ["timestamp", "instrument_token", "partial"]
        row_one = {
            "timestamp": "2026-11-20 09:15:00",
            "instrument_token": "101",
            "partial": "0",
        }
        row_two = {
            "timestamp": "2026-11-20 09:16:00",
            "instrument_token": "101",
            "partial": "0",
        }

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "candles.csv"
            with open(path, "w", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(file, fieldnames=fields)
                writer.writeheader()
                writer.writerow(row_one)

            tail = CsvTail()
            self.assertGreater(tail.skip_existing(path), 0)
            self.assertEqual(tail.read_new_rows(path), [])

            with open(path, "a", newline="", encoding="utf-8") as file:
                csv.DictWriter(file, fieldnames=fields).writerow(row_two)

            self.assertEqual(tail.read_new_rows(path), [row_two])

    def test_store_filters_unknown_and_partial_rows(self):
        historical = [{
            "timestamp": "2026-11-20 09:15:00",
            "instrument_token": "101",
            "partial": "0",
        }]
        store = CandleStore(historical)

        accepted, ignored = store.add_live_rows([
            {
                "timestamp": "2026-11-20 09:16:00",
                "instrument_token": "101",
                "partial": "0",
            },
            {
                "timestamp": "2026-11-20 09:17:00",
                "instrument_token": "101",
                "partial": "1",
            },
            {
                "timestamp": "2026-11-20 09:16:00",
                "instrument_token": "999",
                "partial": "0",
            },
        ])

        self.assertEqual(accepted, 1)
        self.assertEqual(ignored, 1)
        self.assertEqual(len(store.snapshot()), 2)

    def test_store_accepts_preselected_tokens_before_their_first_bar(self):
        store = CandleStore([], selected_tokens={"101"})

        accepted, ignored = store.add_live_rows([
            {
                "timestamp": "2026-11-20 09:16:00",
                "instrument_token": "101",
                "partial": "0",
            },
            {
                "timestamp": "2026-11-20 09:16:00",
                "instrument_token": "999",
                "partial": "0",
            },
        ])

        self.assertEqual(accepted, 1)
        self.assertEqual(ignored, 1)
        self.assertEqual(
            [row["instrument_token"] for row in store.snapshot()],
            ["101"],
        )

    def test_only_recent_weekday_market_bars_are_live(self):
        during_market = datetime(2026, 11, 20, 10, 5)

        self.assertTrue(
            is_current_live_bar(datetime(2026, 11, 20, 10, 2), during_market)
        )
        self.assertFalse(
            is_current_live_bar(datetime(2026, 11, 20, 9, 55), during_market)
        )
        self.assertFalse(
            is_current_live_bar(
                datetime(2026, 11, 19, 15, 29),
                datetime(2026, 11, 20, 10, 5),
            )
        )
        self.assertFalse(
            is_current_live_bar(
                datetime(2026, 11, 21, 10, 2),
                datetime(2026, 11, 21, 10, 5),
            )
        )

    def test_exit_check_ignores_trigger_candle_and_uses_first_later_exit(self):
        alert = AlertCandidate(
            state="TRIGGERED",
            index="NIFTY",
            symbol="NIFTY_PE",
            option_type="PE",
            setup="L1",
            entry_trigger=100.0,
            stop_loss=95.0,
            target_1=105.0,
            target_2=110.0,
            score=8,
            confirmations=(),
            last_bar_time=datetime(2026, 11, 20, 10, 0),
        )
        rows = [
            {
                "symbol": "NIFTY_PE",
                "timestamp": "2026-11-20 10:00:00",
                "low": "94.0",
                "high": "112.0",
            },
            {
                "symbol": "NIFTY_PE",
                "timestamp": "2026-11-20 10:01:00",
                "low": "99.0",
                "high": "111.0",
            },
            {
                "symbol": "NIFTY_PE",
                "timestamp": "2026-11-20 10:02:00",
                "low": "94.0",
                "high": "112.0",
            },
        ]

        self.assertEqual(first_exit_after_trigger(rows, alert), "TARGET2")
        self.assertIsNone(first_exit_after_trigger(rows[:1], alert))
        self.assertEqual(
            first_exit_after_trigger([rows[0], rows[2]], alert),
            "STOP",
        )


if __name__ == "__main__":
    unittest.main()
