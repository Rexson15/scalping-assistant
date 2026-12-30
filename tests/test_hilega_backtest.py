import csv
import tempfile
import unittest
from pathlib import Path

from hilega_backtest import (
    _trade_rows,
    consolidate_suppressed_events,
    load_archived_sessions,
    summarize_shadow_trades,
)


class HilegaBacktestTests(unittest.TestCase):
    def test_merges_dedicated_future_backfill_into_best_session_source(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            candle_dir = Path(temporary_directory)
            fields = [
                "timestamp", "instrument_token", "index", "symbol", "expiry",
                "strike", "option_type", "is_future", "open", "high", "low",
                "close", "volume", "tick_updates", "partial",
            ]
            base_rows = [
                {
                    "timestamp": "2026-11-27 09:15:00",
                    "instrument_token": "index-token",
                    "index": "NIFTY",
                    "symbol": "NIFTY",
                    "option_type": "INDEX",
                    "partial": "0",
                },
                {
                    "timestamp": "2026-11-27 09:15:00",
                    "instrument_token": "option-token",
                    "index": "NIFTY",
                    "symbol": "NIFTY26DEC25000CE",
                    "option_type": "CE",
                    "partial": "0",
                },
            ]
            future_row = {
                "timestamp": "2026-11-27 09:15:00",
                "instrument_token": "future-token",
                "index": "NIFTY",
                "symbol": "NIFTY26DECFUT",
                "expiry": "2026-12-29",
                "option_type": "FUTURE",
                "is_future": "1",
                "volume": "1250",
                "partial": "0",
            }
            for name, rows in (
                ("market_day_1minute_20261127.csv", base_rows),
                ("hm_futures_backfill_20261127_20261203.csv", [future_row]),
            ):
                with (candle_dir / name).open(
                    "w", newline="", encoding="utf-8"
                ) as file:
                    writer = csv.DictWriter(file, fieldnames=fields)
                    writer.writeheader()
                    writer.writerows(rows)

            sessions = load_archived_sessions(candle_dir)
            source, rows = sessions[next(iter(sessions))]

        self.assertIn("market_day_1minute_20261127.csv", source)
        self.assertIn("hm_futures_backfill_20261127_20261203.csv", source)
        self.assertEqual(
            {row["option_type"] for row in rows},
            {"INDEX", "CE", "FUTURE"},
        )
        self.assertEqual(
            next(row for row in rows if row["option_type"] == "FUTURE")["volume"],
            "1250",
        )

    def test_shadow_trade_rows_are_separate_and_grouped_by_blocking_filter(self):
        events = [
            {
                "event": "PAPER_BUY",
                "position_id": "paper",
                "timestamp": "2026-11-27 11:00:00",
                "price": "100",
                "rule_code": "TREND_LONG",
                "index": "NIFTY",
                "symbol": "NIFTY_CE",
            },
            {
                "event": "PAPER_SELL",
                "position_id": "paper",
                "timestamp": "2026-11-27 11:01:00",
                "price": "105",
                "rule_code": "TREND_LONG",
                "index": "NIFTY",
                "symbol": "NIFTY_CE",
                "points_captured": "5",
                "gross_pnl_inr": "325",
                "net_pnl_inr": "300",
                "costs_inr": "25",
                "lots": "1",
                "exit_reason": "TARGET",
                "shadow_reason": "",
            },
            {
                "event": "SHADOW_BUY",
                "position_id": "shadow",
                "timestamp": "2026-11-27 10:00:00",
                "price": "100",
                "rule_code": "TREND_LONG",
                "index": "NIFTY",
                "symbol": "NIFTY_CE",
            },
            {
                "event": "SHADOW_SELL",
                "position_id": "shadow",
                "timestamp": "2026-11-27 10:02:00",
                "price": "90",
                "rule_code": "TREND_LONG",
                "index": "NIFTY",
                "symbol": "NIFTY_CE",
                "points_captured": "-10",
                "gross_pnl_inr": "-650",
                "net_pnl_inr": "-675",
                "costs_inr": "25",
                "lots": "1",
                "exit_reason": "STOP",
                "shadow_reason": "existing paper entry-time filter blocked entry",
            },
        ]

        self.assertEqual(len(_trade_rows(events)), 1)
        shadow_trades = _trade_rows(events, shadow_only=True)
        self.assertEqual(len(shadow_trades), 1)
        summary = summarize_shadow_trades(shadow_trades)
        self.assertEqual(summary[0]["scope"], "SHADOW_ENTRY_TIME")
        self.assertEqual(summary[0]["trade_count"], 1)

    def test_same_time_suppression_events_are_consolidated_by_rule_priority(self):
        events = [
            {
                "timestamp": "2026-12-01 10:00:00",
                "index": "NIFTY",
                "timeframe": timeframe,
                "rule_code": rule,
                "reason": "HTF blocked",
                "event_type": "SIGNAL_SUPPRESSED",
            }
            for timeframe in ("10m", "15m")
            for rule in ("TREND_SHORT", "KILLER_WAVE_SHORT")
        ]

        consolidated = consolidate_suppressed_events(events)

        self.assertEqual(len(consolidated), 1)
        self.assertEqual(consolidated[0]["rule_code"], "KILLER_WAVE_SHORT")
        self.assertEqual(consolidated[0]["other_rules"], "TREND_SHORT")
        self.assertEqual(consolidated[0]["timeframe"], "10m|15m")


if __name__ == "__main__":
    unittest.main()
