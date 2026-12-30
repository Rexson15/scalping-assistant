import tempfile
import unittest
from datetime import date, datetime
from pathlib import Path

from candle_store import CandleStore
from adaptive_paper import (
    FIVE_MINUTE_RELATIVE_VOLUME_THRESHOLD,
    PaperAdaptiveTrader,
)
from instrument_universe import select_instruments
from live_candles import CandleAggregator


class FakeKite:
    def ltp(self, symbols):
        return {
            "NSE:NIFTY 50": {
                "last_price": 22000,
                "instrument_token": 101,
            },
            "BSE:SENSEX": {
                "last_price": 73000,
                "instrument_token": 202,
            },
        }

    def instruments(self):
        return [
            {
                "exchange": "NFO",
                "name": "NIFTY",
                "instrument_type": "CE",
                "expiry": date(2026, 12, 31),
                "strike": 22000,
                "instrument_token": 1001,
                "tradingsymbol": "NIFTY_TEST_CE",
                "lot_size": 65,
            },
            {
                "exchange": "NFO",
                "name": "NIFTY",
                "instrument_type": "PE",
                "expiry": date(2027, 1, 7),
                "strike": 22000,
                "instrument_token": 1002,
                "tradingsymbol": "NIFTY_FAR_EXPIRY",
                "lot_size": 65,
            },
            {
                "exchange": "BFO",
                "name": "SENSEX",
                "instrument_type": "PE",
                "expiry": date(2026, 12, 31),
                "strike": 73000,
                "instrument_token": 2001,
                "tradingsymbol": "SENSEX_TEST_PE",
                "lot_size": 20,
            },
        ]


def candle(
    timestamp: str,
    *,
    token: int = 1001,
    partial: int = 0,
    closed: int = 1,
) -> dict[str, object]:
    return {
        "timestamp": timestamp,
        "instrument_token": token,
        "index": "NIFTY",
        "symbol": "NIFTY_TEST_CE",
        "expiry": "2026-12-31",
        "strike": 22000,
        "option_type": "CE",
        "lot_size": 65,
        "open": 100,
        "high": 101,
        "low": 99,
        "close": 100,
        "volume": 5,
        "tick_updates": 1,
        "partial": partial,
        "closed": closed,
    }


class ProjectCoreTests(unittest.TestCase):
    def test_selects_nearest_expiry_and_carries_lot_size(self):
        universe = select_instruments(
            FakeKite(),
            date(2026, 12, 4),
        )

        self.assertIn(1001, universe.metadata)
        self.assertNotIn(1002, universe.metadata)
        self.assertEqual(universe.metadata[1001]["lot_size"], 65)
        self.assertEqual(set(universe.index_tokens), {101, 202})

    def test_store_returns_only_closed_nonpartial_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            store = CandleStore(Path(directory) / "candles.sqlite3")
            store.write_batch([
                candle("2026-12-04 09:15:00"),
                candle("2026-12-04 09:15:00", partial=1),
                candle("2026-12-04 09:16:00", partial=1),
                candle("2026-12-04 09:17:00", closed=0),
            ])

            rows = store.read_rows(session_date=date(2026, 12, 4))

        self.assertEqual([row["timestamp"] for row in rows], [
            "2026-12-04 09:15:00",
        ])

    def test_first_live_bar_is_partial_and_next_minute_closes_cleanly(self):
        aggregator = CandleAggregator({
            1001: {
                "index": "NIFTY",
                "symbol": "NIFTY_TEST_CE",
                "expiry": "2026-12-31",
                "strike": 22000,
                "option_type": "CE",
                "lot_size": 65,
            },
        })

        first = aggregator.add_tick(
            1001,
            100,
            0,
            datetime.fromisoformat("2026-12-04 09:15:05"),
        )
        closed = aggregator.add_tick(
            1001,
            101,
            2,
            datetime.fromisoformat("2026-12-04 09:16:01"),
        )

        self.assertEqual(first, [])
        self.assertEqual(len(closed), 1)
        self.assertEqual(closed[0]["partial"], 1)
        self.assertEqual(closed[0]["closed"], 1)
        self.assertEqual(closed[0]["volume"], 0)

        next_closed = aggregator.add_tick(
            1001,
            102,
            3,
            datetime.fromisoformat("2026-12-04 09:17:01"),
        )
        self.assertEqual(next_closed[0]["partial"], 0)
        self.assertEqual(next_closed[0]["volume"], 2)

    def test_paper_defaults_match_selected_adaptive_configuration(self):
        trader = PaperAdaptiveTrader(daily_loss_limit_inr=None)

        self.assertEqual(FIVE_MINUTE_RELATIVE_VOLUME_THRESHOLD, 1.5)
        self.assertEqual(trader.lots, 1)
        self.assertFalse(trader.protect_at_t1)

    def test_open_bar_is_marked_partial_when_feed_restarts(self):
        aggregator = CandleAggregator({
            1001: {
                "index": "NIFTY",
                "symbol": "NIFTY_TEST_CE",
                "expiry": "2026-12-31",
                "strike": 22000,
                "option_type": "CE",
                "lot_size": 65,
            },
        })
        aggregator.add_tick(
            1001,
            100,
            0,
            datetime.fromisoformat("2026-12-04 09:15:05"),
        )

        partial = aggregator.flush_open_as_partial()

        self.assertEqual(len(partial), 1)
        self.assertEqual(partial[0]["partial"], 1)
        self.assertEqual(partial[0]["closed"], 1)


if __name__ == "__main__":
    unittest.main()
