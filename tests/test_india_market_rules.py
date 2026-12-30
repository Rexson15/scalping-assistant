import csv
import tempfile
import unittest
from datetime import date, datetime, time
from pathlib import Path

from fabio_orderflow_recorder import (
    parse_full_tick,
    record_snapshot,
    record_snapshots,
)
from fabio_paper_monitor import _round_trip_cost
from fabio_valenti import FabioConfig
from india_market_rules import (
    IndiaSessionConfig,
    contract_close,
    contract_market_is_open,
    entry_deadline,
    flat_deadline,
)


class IndiaMarketRulesTests(unittest.TestCase):
    def test_expiry_specific_closes_and_cutoffs(self):
        config = IndiaSessionConfig()
        session_date = date(2026, 12, 9)
        expiry = session_date
        non_expiry = date(2026, 12, 10)

        self.assertEqual(contract_close(session_date, expiry, config), time(15, 30))
        self.assertEqual(contract_close(session_date, non_expiry, config), time(15, 45))
        self.assertEqual(flat_deadline(session_date, expiry, config).time(), time(15, 15))
        self.assertEqual(flat_deadline(session_date, non_expiry, config).time(), time(15, 30))
        self.assertEqual(entry_deadline(session_date, expiry, config).time(), time(15, 10))
        self.assertEqual(entry_deadline(session_date, non_expiry, config).time(), time(15, 25))

    def test_market_open_is_continuous_session_and_contract_specific(self):
        session_date = date(2026, 12, 9)
        expiry = session_date

        self.assertFalse(contract_market_is_open(datetime(2026, 12, 9, 9, 14), expiry))
        self.assertTrue(contract_market_is_open(datetime(2026, 12, 9, 9, 15), expiry))
        self.assertFalse(contract_market_is_open(datetime(2026, 12, 9, 15, 30), expiry))
        self.assertTrue(contract_market_is_open(
            datetime(2026, 12, 9, 15, 30),
            date(2026, 12, 10),
        ))
        self.assertFalse(contract_market_is_open(datetime(2026, 12, 12, 10, 0), None))

    def test_full_tick_reads_nested_depth_and_master_contract_fields(self):
        snapshot = parse_full_tick(
            {
                "last_price": 100.0,
                "last_quantity": 25,
                "volume_traded": 500,
                "oi": 1200,
                "depth": {
                    "buy": [{"price": 99.9, "quantity": 650}],
                    "sell": [{"price": 100.1, "quantity": 650}],
                },
            },
            {
                "instrument_token": "123",
                "index": "NIFTY",
                "symbol": "NIFTYTESTCE",
                "option_type": "CE",
                "expiry": "2026-12-10",
                "strike": 100,
                "lot_size": 65,
                "tick_size": 0.05,
            },
            None,
            datetime(2026, 12, 9, 9, 15),
        )

        self.assertEqual(snapshot["best_bid"], 99.9)
        self.assertEqual(snapshot["best_ask"], 100.1)
        self.assertEqual(snapshot["lot_size"], 65)
        self.assertEqual(snapshot["tick_size"], 0.05)
        self.assertEqual(snapshot["expiry"], "2026-12-10")

    def test_recorder_excludes_preopen_and_honors_expiry_close(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "flow.csv"
            def sample(timestamp: str) -> dict[str, object]:
                row = parse_full_tick(
                    {"last_price": 100.0, "volume_traded": 10},
                    {
                        "instrument_token": "1",
                        "index": "NIFTY",
                        "symbol": "NIFTY26DECFUT",
                        "option_type": "FUTURE",
                        "expiry": "2026-12-09",
                        "strike": "",
                        "lot_size": 65,
                        "tick_size": 0.05,
                    },
                    None,
                    datetime.fromisoformat(timestamp),
                )
                return row

            self.assertFalse(record_snapshot(path, sample("2026-12-09 09:10:00")))
            self.assertFalse(path.exists())

            self.assertFalse(record_snapshot(path, sample("2026-12-09 15:30:00")))

            self.assertTrue(record_snapshot(path, sample("2026-12-09 15:29:00")))
            with path.open(newline="", encoding="utf-8") as file:
                self.assertEqual(len(list(csv.DictReader(file))), 1)

    def test_recorder_appends_valid_snapshot_batch_in_one_call(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "flow.csv"

            def sample(timestamp: str) -> dict[str, object]:
                return {
                    "timestamp": timestamp,
                    "instrument_token": "1",
                    "index": "NIFTY",
                    "symbol": "NIFTY26DECFUT",
                    "option_type": "FUTURE",
                    "expiry": "2026-12-10",
                    "strike": "",
                    "lot_size": 65,
                    "tick_size": 0.05,
                    "ltp": 100.0,
                    "last_quantity": 1,
                    "volume": 10,
                    "dv": 1,
                    "classified_side": "buy",
                    "classification_rule": "quote",
                    "best_bid": 99.95,
                    "best_bid_qty": 1,
                    "best_ask": 100.05,
                    "best_ask_qty": 1,
                    "depth_buy_qty": 1,
                    "depth_sell_qty": 1,
                    "oi": 1,
                }

            written = record_snapshots(path, [
                sample("2026-12-09 09:14:59"),
                sample("2026-12-09 09:15:00"),
                sample("2026-12-09 15:45:00"),
            ])

            self.assertEqual(written, 1)
            with path.open(newline="", encoding="utf-8") as file:
                self.assertEqual(len(list(csv.DictReader(file))), 1)

    def test_round_trip_fee_uses_exchange_specific_rate_and_user_cost_inputs(self):
        config = FabioConfig(
            brokerage_per_order_inr=20,
            nse_option_exchange_charge_rate=0.0003553,
            bse_option_exchange_charge_rate=0.000325,
            gst_rate=0.18,
            sebi_charge_rate=0.000001,
            stamp_duty_rate=0.00003,
        )
        nifty_cost = _round_trip_cost(config, "NIFTY", 100, 110, 65)
        sensex_cost = _round_trip_cost(config, "SENSEX", 100, 110, 65)

        self.assertAlmostEqual(nifty_cost, 63.86, places=2)
        self.assertLess(sensex_cost, nifty_cost)

    def test_missing_user_fee_schedule_prevents_fee_calculation(self):
        self.assertIsNone(_round_trip_cost(FabioConfig(), "NIFTY", 100, 110, 65))


if __name__ == "__main__":
    unittest.main()
