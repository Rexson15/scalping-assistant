import csv
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path

from kingmaker_supertrend_paper import (
    BASELINE_ATR_LENGTH,
    LtpQuote,
    PaperPosition,
    StrategyPaperMonitor,
    baseline_supertrend_directions,
    supertrend_breakout_side,
)
from settings import IST


def _bar(timestamp, *, high, low, close, open_price=None):
    return {
        "timestamp": timestamp.strftime("%Y-%m-%d %H:%M:%S"),
        "open": close if open_price is None else open_price,
        "high": high,
        "low": low,
        "close": close,
    }


class KingmakerSupertrendPaperTests(unittest.TestCase):
    def test_baseline_supertrend_waits_for_atr_warmup(self):
        start = datetime.fromisoformat("2026-12-17 09:15:00")
        bars = [
            _bar(
                start + timedelta(minutes=5 * index),
                high=102 + index,
                low=99 + index,
                close=101 + index,
            )
            for index in range(BASELINE_ATR_LENGTH + 1)
        ]

        directions = baseline_supertrend_directions(bars)

        self.assertTrue(all(value is None for value in directions[:21]))
        self.assertEqual(directions[21], 1)
        self.assertIsNotNone(directions[22])

    def test_breakout_requires_supertrend_flip_and_close_beyond_three_bars(self):
        start = datetime.fromisoformat("2026-12-17 09:20:00")
        bars = [
            _bar(start + timedelta(minutes=5 * index), high=105, low=95, close=100)
            for index in range(4)
        ]
        bars[3] = _bar(
            start + timedelta(minutes=15),
            high=111,
            low=106,
            close=110,
        )

        self.assertEqual(
            supertrend_breakout_side(bars, [-1, -1, -1, 1], 3),
            "CE",
        )
        self.assertIsNone(
            supertrend_breakout_side(bars, [1, 1, 1, 1], 3),
        )

    def test_breakout_does_not_span_sessions(self):
        start = datetime.fromisoformat("2026-12-17 15:10:00")
        bars = [
            _bar(start + timedelta(minutes=5 * index), high=105, low=95, close=100)
            for index in range(3)
        ]
        bars.append(_bar(
            datetime.fromisoformat("2026-12-18 09:20:00"),
            high=111,
            low=106,
            close=110,
        ))

        self.assertIsNone(
            supertrend_breakout_side(bars, [-1, -1, -1, 1], 3),
        )

    def test_positions_are_marked_only_after_a_new_completed_bar(self):
        now = datetime(2026, 12, 17, 13, 10, tzinfo=IST)
        with tempfile.TemporaryDirectory() as directory:
            event_path = Path(directory) / "events.csv"
            monitor = StrategyPaperMonitor(
                today=now.date(),
                started_at=now,
                metadata={},
                option_tokens=(),
                index_history={"NIFTY": [], "SENSEX": []},
                seed_quotes={123: LtpQuote(100, now)},
                pivots={},
                event_path=event_path,
            )
            monitor.positions[("Kingmaker", "NIFTY")] = PaperPosition(
                strategy="Kingmaker",
                index="NIFTY",
                side="CE",
                token=123,
                symbol="NIFTYTEST",
                expiry="2026-12-24",
                strike=26000,
                entry_price=95,
                entry_time=now,
                lot_size=25,
            )

            monitor.process_ready_bars(now)

            with event_path.open(newline="", encoding="utf-8") as file:
                self.assertEqual(list(csv.DictReader(file)), [])


if __name__ == "__main__":
    unittest.main()
