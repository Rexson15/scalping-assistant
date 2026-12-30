import unittest
from datetime import datetime, timedelta
from unittest.mock import patch

from albrooks_live import analyze_albrooks_rows
from signal_engine import FrameAnalysis, Opportunity


class AlBrooksLiveTests(unittest.TestCase):
    @staticmethod
    def rows(contracts, minute_count=61):
        start = datetime(2026, 11, 25, 9, 15)
        rows = []
        for minute in range(minute_count):
            timestamp = (start + timedelta(minutes=minute)).strftime(
                "%Y-%m-%d %H:%M:%S"
            )
            rows.append({
                "timestamp": timestamp,
                "instrument_token": "index-token",
                "index": "NIFTY",
                "symbol": "NIFTY",
                "expiry": "",
                "strike": "",
                "option_type": "INDEX",
                "open": "25000",
                "high": "25010",
                "low": "24990",
                "close": "25000",
                "volume": "1000",
            })
            for token, symbol, strike, volume_ratio in contracts:
                rows.append({
                    "timestamp": timestamp,
                    "instrument_token": token,
                    "index": "NIFTY",
                    "symbol": symbol,
                    "expiry": "2026-11-26",
                    "strike": str(strike),
                    "option_type": "PE",
                    "relative_volume": str(volume_ratio),
                    "open": "200",
                    "high": "202",
                    "low": "198",
                    "close": "200",
                    "volume": "2000",
                })
        return rows

    @staticmethod
    def frame(
        timeframe,
        *,
        close,
        setup="L1",
        volume_ratio=2.0,
    ):
        return FrameAnalysis(
            timeframe=timeframe,
            bias="bearish",
            close=close,
            rsi=60.0,
            macd_histogram=1.0,
            bollinger_middle=190.0 if timeframe == "1m" else None,
            bollinger_upper=None,
            bollinger_lower=None,
            bollinger_expanding=True,
            volume_ratio=volume_ratio,
            setup=setup,
            setup_direction="bearish",
            entry_trigger=201.0 if timeframe == "1m" else None,
            stop_loss=198.0 if timeframe == "1m" else None,
            setup_triggered=True,
            market_state="trend",
            always_in_direction="bearish",
            setup_grade=4,
        )

    @staticmethod
    def opportunity():
        return Opportunity(
            option_type="PE",
            score=8,
            maximum_score=12,
            qualifies=False,
            status=None,
            setup="L1",
            entry_trigger=201.0,
            stop_loss=198.0,
            target_1=204.0,
            target_2=207.0,
            confirmations=(),
            missing_confirmations=(),
        )

    def analyze(self, rows):
        def fake_analyze_frames(
            bars,
            timeframe,
            *,
            selected_indices=None,
        ):
            first = bars[0]
            if first.get("option_type") == "PE":
                volume_ratio = float(first["relative_volume"])
                frame = self.frame(
                    timeframe,
                    close=200.0,
                    volume_ratio=volume_ratio,
                )
            else:
                frame = self.frame(timeframe, close=25000.0)
            count = (
                len(bars)
                if selected_indices is None
                else len(selected_indices)
            )
            return [frame for _ in range(count)]

        with (
            patch(
                "albrooks_live.analyze_frames",
                side_effect=fake_analyze_frames,
            ),
            patch(
                "albrooks_live.score_frames",
                return_value=self.opportunity(),
            ),
        ):
            return analyze_albrooks_rows(rows)

    def test_selects_highest_relative_volume_in_band_live_trigger(self):
        rows = self.rows([
            ("low-token", "NIFTY_LOW_PE", 25100, 2.0),
            ("high-token", "NIFTY_HIGH_PE", 25200, 3.0),
            ("outside-token", "NIFTY_OUTSIDE_PE", 25301, 4.0),
        ])

        candidates, stale_count = self.analyze(rows)

        self.assertEqual(stale_count, 0)
        self.assertEqual([item.symbol for item in candidates], ["NIFTY_HIGH_PE"])
        self.assertEqual(candidates[0].relative_volume, 3.0)
        self.assertEqual(candidates[0].last_bar_time, datetime(2026, 11, 25, 10, 14))
        self.assertTrue(candidates[0].result.qualifies)
        self.assertEqual(candidates[0].result.status, "TRIGGERED")

    def test_does_not_return_candidate_when_only_strike_is_out_of_band(self):
        rows = self.rows([
            ("outside-token", "NIFTY_OUTSIDE_PE", 25301, 4.0),
        ])

        candidates, _ = self.analyze(rows)

        self.assertEqual(candidates, [])

    def test_does_not_realert_a_setup_that_qualified_before_recent_window(self):
        rows = self.rows([
            ("token", "NIFTY_PE", 25200, 2.0),
        ], minute_count=76)

        candidates, _ = self.analyze(rows)

        self.assertEqual(candidates, [])


if __name__ == "__main__":
    unittest.main()
