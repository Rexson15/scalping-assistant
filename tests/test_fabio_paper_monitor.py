import csv
import tempfile
import unittest
from datetime import date, datetime
from pathlib import Path
from unittest.mock import patch

from fabio_paper_monitor import (
    SnapshotCache,
    _hybrid_bid_exit_fill,
    _hybrid_cost_to_initial_risk_ratio,
    _hybrid_bars,
    _hybrid_spot_exit_reason,
    _load_hybrid_history,
    _india_vix_context,
    _select_option,
)
from fabio_valenti import FabioConfig


class SnapshotCacheTests(unittest.TestCase):
    def test_india_vix_context_uses_previous_session_only(self):
        rows = [
            {
                "timestamp": "2026-12-11 15:29:00",
                "index": "NIFTY",
                "option_type": "INDEX",
                "close": "26000",
                "partial": "0",
            },
            {
                "timestamp": "2026-12-11 15:29:00",
                "index": "NIFTY",
                "option_type": "VIX",
                "close": "12",
                "partial": "0",
            },
            {
                "timestamp": "2026-12-12 09:15:00",
                "index": "NIFTY",
                "option_type": "VIX",
                "close": "99",
                "partial": "0",
            },
        ]
        vix, low, high = _india_vix_context(
            rows,
            [],
            date(2026, 12, 12),
        )
        self.assertEqual(vix, 12.0)
        self.assertLess(low, 26000)
        self.assertGreater(high, 26000)

    def test_hybrid_spot_exit_uses_underlying_stop_and_target(self):
        self.assertEqual(
            _hybrid_spot_exit_reason("long", 95.0, 112.0, 96.0, 110.0),
            "HYBRID_SPOT_STOP",
        )
        self.assertEqual(
            _hybrid_spot_exit_reason("long", 100.0, 111.0, 96.0, 110.0),
            "HYBRID_SPOT_TARGET",
        )
        self.assertEqual(
            _hybrid_spot_exit_reason("short", 99.0, 105.0, 104.0, 100.0),
            "HYBRID_SPOT_STOP",
        )
        self.assertEqual(
            _hybrid_spot_exit_reason(
                "short",
                99.0,
                103.0,
                104.0,
                100.0,
                force_exit=True,
            ),
            "HYBRID_FORCE_EXIT",
        )

    def test_hybrid_exit_fill_requires_fresh_bid_and_never_uses_ltp(self):
        timestamp = datetime(2026, 12, 10, 10, 0)
        quote = {
            "timestamp": "2026-12-10 10:00:00",
            "symbol": "NIFTY26DEC25600CE",
            "best_bid": "100.10",
            "best_ask": "100.20",
            "ltp": "100.18",
        }

        fill = _hybrid_bid_exit_fill(
            [quote],
            "NIFTY26DEC25600CE",
            timestamp,
            max_age_seconds=3.0,
            tick_size=0.05,
            slippage=0.05,
        )
        self.assertEqual(fill, 100.05)
        self.assertIsNone(_hybrid_bid_exit_fill(
            [{**quote, "best_bid": "0", "ltp": "100.18"}],
            "NIFTY26DEC25600CE",
            timestamp,
            max_age_seconds=3.0,
            tick_size=0.05,
            slippage=0.05,
        ))
        self.assertIsNone(_hybrid_bid_exit_fill(
            [{**quote, "timestamp": "2026-12-10 09:59:50"}],
            "NIFTY26DEC25600CE",
            timestamp,
            max_age_seconds=3.0,
            tick_size=0.05,
            slippage=0.05,
        ))

    def test_hybrid_option_selection_prefers_nearest_expiry_atm_contract(self):
        candle_rows = [
            {
                "timestamp": "2026-12-10 09:59:00",
                "index": "NIFTY",
                "option_type": "CE",
                "partial": "0",
                "expiry": expiry,
                "strike": str(strike),
                "symbol": f"NIFTY{expiry.replace('-', '')}{strike}CE",
            }
            for expiry in ("2026-12-17", "2026-12-24")
            for strike in (25400, 25500, 25600, 25700)
        ]

        selected = _select_option(
            candle_rows,
            "NIFTY",
            spot=25600.0,
            direction="long",
            timestamp=datetime(2026, 12, 10, 10, 0),
            config=FabioConfig(),
        )

        self.assertIsNotNone(selected)
        assert selected is not None
        self.assertEqual(selected["expiry"], "2026-12-17")
        self.assertEqual(selected["strike"], "25600")

    def test_hybrid_cost_gate_uses_twenty_percent_of_initial_risk(self):
        config = FabioConfig(
            brokerage_per_order_inr=6.5,
            exchange_charge_rate=0.0,
            nse_option_exchange_charge_rate=0.0,
            gst_rate=0.0,
            sebi_charge_rate=0.0,
            stamp_duty_rate=0.0,
            option_sell_stt_rate=0.0,
            slippage_points=0.0,
        )

        ratio = _hybrid_cost_to_initial_risk_ratio(
            config,
            "NIFTY",
            entry=100.0,
            premium_stop_distance=1.0,
            spread=0.0,
            quantity=65,
            tick_size=0.05,
        )

        self.assertAlmostEqual(ratio or 0.0, 0.20)
        self.assertFalse((ratio or 0.0) > 0.20)

    def test_hybrid_cost_gate_rejects_costs_above_twenty_percent(self):
        config = FabioConfig(
            brokerage_per_order_inr=7.0,
            exchange_charge_rate=0.0,
            nse_option_exchange_charge_rate=0.0,
            gst_rate=0.0,
            sebi_charge_rate=0.0,
            stamp_duty_rate=0.0,
            option_sell_stt_rate=0.0,
            slippage_points=0.0,
        )

        ratio = _hybrid_cost_to_initial_risk_ratio(
            config,
            "NIFTY",
            entry=100.0,
            premium_stop_distance=1.0,
            spread=0.0,
            quantity=65,
            tick_size=0.05,
        )

        self.assertIsNotNone(ratio)
        assert ratio is not None
        self.assertGreater(ratio, 0.20)

    def test_hybrid_history_uses_latest_sessions_and_best_source_per_day(self):
        fields = [
            "timestamp", "index", "symbol", "option_type", "is_future",
            "partial", "open", "high", "low", "close", "volume",
        ]
        with tempfile.TemporaryDirectory() as temp_dir:
            candle_dir = Path(temp_dir)
            historical = candle_dir / "historical_1minute_20261210.csv"
            with historical.open("w", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(file, fieldnames=fields)
                writer.writeheader()
                for day in ("2026-12-08", "2026-12-09", "2026-12-10"):
                    for option_type in ("INDEX", "FUTURE"):
                        writer.writerow({
                            "timestamp": f"{day} 09:15:00",
                            "index": "NIFTY",
                            "symbol": "NIFTY" if option_type == "INDEX" else "NIFTYFUT",
                            "option_type": option_type,
                            "is_future": "1" if option_type == "FUTURE" else "0",
                            "partial": "0",
                            "open": "100",
                            "high": "101",
                            "low": "99",
                            "close": "100",
                            "volume": "50",
                        })
            incomplete = candle_dir / "one_minute_20261209.csv"
            with incomplete.open("w", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(file, fieldnames=fields)
                writer.writeheader()
                writer.writerow({
                    "timestamp": "2026-12-09 09:15:00",
                    "index": "NIFTY",
                    "symbol": "NIFTYFUT",
                    "option_type": "FUTURE",
                    "is_future": "1",
                    "partial": "0",
                    "open": "100",
                    "high": "101",
                    "low": "99",
                    "close": "100",
                    "volume": "50",
                })

            with patch("fabio_paper_monitor.CANDLE_DIR", candle_dir):
                rows = _load_hybrid_history(datetime(2026, 12, 10).date())

        self.assertEqual(len(rows), 4)
        self.assertEqual(
            {row["timestamp"][:10] for row in rows},
            {"2026-12-08", "2026-12-09"},
        )
        self.assertEqual(
            {row["option_type"] for row in rows},
            {"INDEX", "FUTURE"},
        )

    def test_hybrid_bars_use_selected_instrument_and_drop_incomplete_candles(self):
        candle_rows = [
            {
                "timestamp": "2026-12-10 09:15:00",
                "index": "NIFTY",
                "symbol": "NIFTY",
                "option_type": "INDEX",
                "partial": "0",
                "open": "100",
                "high": "102",
                "low": "99",
                "close": "101",
                "volume": "0",
            },
            {
                "timestamp": "2026-12-10 09:16:00",
                "index": "NIFTY",
                "symbol": "NIFTY",
                "option_type": "INDEX",
                "partial": "1",
                "open": "101",
                "high": "103",
                "low": "100",
                "close": "102",
                "volume": "60",
            },
            {
                "timestamp": "2026-12-10 09:15:00",
                "index": "NIFTY",
                "symbol": "NIFTYFUT",
                "option_type": "FUTURE",
                "partial": "0",
                "open": "100",
                "high": "102",
                "low": "99",
                "close": "101",
                "volume": "50",
            },
        ]

        bars = _hybrid_bars(
            candle_rows,
            "NIFTY",
            "INDEX",
            datetime(2026, 12, 10, 9, 17),
            [],
        )

        self.assertEqual(len(bars), 1)
        self.assertEqual(bars[0]["timestamp"], datetime(2026, 12, 10, 9, 16))
        self.assertEqual(bars[0]["volume"], 0.0)
        futures_bars = _hybrid_bars(
            candle_rows,
            "NIFTY",
            "FUTURE",
            datetime(2026, 12, 10, 9, 17),
            [],
        )
        self.assertEqual(len(futures_bars), 1)
        self.assertEqual(futures_bars[0]["volume"], 50.0)

    def test_retains_future_history_and_only_recent_option_snapshots(self):
        cache = SnapshotCache(option_retention_minutes=2)
        cache.add([
            {
                "timestamp": "2026-12-09 09:15:01",
                "option_type": "FUTURE",
                "symbol": "NIFTYFUT",
            },
            {
                "timestamp": "2026-12-09 09:15:01",
                "option_type": "CE",
                "symbol": "NIFTYCE",
            },
            {
                "timestamp": "2026-12-09 09:16:02",
                "option_type": "CE",
                "symbol": "NIFTYCE",
                "ltp": "10",
            },
            {
                "timestamp": "2026-12-09 09:18:03",
                "option_type": "PE",
                "symbol": "NIFTYPE",
            },
        ])

        rows = cache.rows()
        self.assertEqual(
            [row["symbol"] for row in rows if row["option_type"] == "FUTURE"],
            ["NIFTYFUT"],
        )
        self.assertEqual(
            [row["timestamp"] for row in rows if row["symbol"] == "NIFTYCE"],
            ["2026-12-09 09:16:02"],
        )
        self.assertEqual(
            [row["symbol"] for row in rows if row["option_type"] in {"CE", "PE"}],
            ["NIFTYCE", "NIFTYPE"],
        )

    def test_rejects_non_positive_option_retention(self):
        with self.assertRaises(ValueError):
            SnapshotCache(option_retention_minutes=0)


if __name__ == "__main__":
    unittest.main()
