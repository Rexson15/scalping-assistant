import unittest
from datetime import date, datetime, timedelta
from types import SimpleNamespace

import newking_research as research


def option_bar(timestamp, *, open_price, high, low, close, volume=100, partial=0):
    return {
        "timestamp": timestamp.isoformat(sep=" "),
        "open": str(open_price),
        "high": str(high),
        "low": str(low),
        "close": str(close),
        "volume": str(volume),
        "partial": str(partial),
    }


class NewkingResearchTests(unittest.TestCase):
    def test_event_return_uses_next_open_slippage_and_rejects_gaps(self):
        start = datetime(2026, 11, 5, 10, 0)
        rows = [
            option_bar(start, open_price=100, high=103, low=99, close=102),
            option_bar(start + timedelta(minutes=1), open_price=103, high=110, low=102, close=109),
            option_bar(start + timedelta(minutes=2), open_price=109, high=113, low=108, close=112),
        ]
        result = research._event_outcome(rows, [start, start + timedelta(minutes=1), start + timedelta(minutes=2)], 0, 3)
        self.assertIsNotNone(result)
        net, raw, _ = result
        self.assertAlmostEqual(raw, 0.12)
        self.assertAlmostEqual(net, 112 * 0.9975 / (100 * 1.0025) - 1)

        gap_times = [start, start + timedelta(minutes=1), start + timedelta(minutes=3)]
        self.assertIsNone(research._event_outcome(rows, gap_times, 0, 3))

    def test_event_labels_stop_at_session_boundary(self):
        start = datetime(2026, 11, 5, 15, 14)
        rows = [
            option_bar(start + timedelta(minutes=i), open_price=100, high=102, low=99, close=101)
            for i in range(3)
        ]
        times = [datetime.fromisoformat(row["timestamp"]) for row in rows]
        self.assertIsNone(research._event_outcome(rows, times, 0, 3))

    def test_overlapping_contract_events_keep_earliest_causal_sample(self):
        samples = [
            {
                "event_5pct_3m": True,
                "event_start": "2026-11-05 10:00:00",
                "index": "NIFTY",
                "side": "CE",
                "session_date": "2026-11-05",
                "option_symbol": "NIFTY26NOV24000CE",
                "entry_premium_raw": 100,
            },
            {
                "event_5pct_3m": True,
                "event_start": "2026-11-05 10:02:00",
                "index": "NIFTY",
                "side": "CE",
                "session_date": "2026-11-05",
                "option_symbol": "NIFTY26NOV24000CE",
                "entry_premium_raw": 110,
            },
            {
                "event_5pct_3m": True,
                "event_start": "2026-11-05 10:03:00",
                "index": "NIFTY",
                "side": "CE",
                "session_date": "2026-11-05",
                "option_symbol": "NIFTY26NOV24000CE",
                "entry_premium_raw": 120,
            },
        ]
        events = research._deduplicate_labeled_events(
            samples, "5pct_3m", unit="contract"
        )
        self.assertEqual(len(events), 2)
        self.assertEqual(events[0]["event_start"], "2026-11-05 10:00:00")
        self.assertEqual(events[0]["entry_premium_raw"], 100)
        self.assertEqual(events[0]["dedup_cluster_size"], 2)

    def test_missing_option_acceleration_is_not_recorded_as_false(self):
        flags = research._event_condition_flags(
            {
                "side": "CE",
                "option_premium_acceleration_1m": None,
                "option_volume_acceleration_1m": None,
                "underlying_roc1_acceleration": None,
                "pullback_depth_atr": None,
                "days_to_expiry": 0,
                "time_of_day": "09:30:00",
            },
            "CE",
        )
        self.assertIsNone(flags["option_premium_accelerating"])
        self.assertIsNone(flags["option_volume_accelerating"])
        self.assertTrue(flags["expiry_within_1d"])
        self.assertTrue(flags["before_10am"])

    def test_feature_snapshot_handles_unavailable_earlier_minutes(self):
        timestamp = datetime(2026, 11, 5, 9, 15)
        feature = {
            "timestamp": timestamp,
            "open": 100.0,
            "high": 102.0,
            "low": 99.0,
            "close": 101.0,
            "previous_high": {},
            "previous_low": {},
            "close_position": 2 / 3,
        }
        option = option_bar(
            timestamp, open_price=50, high=51, low=49, close=50, volume=10
        )
        snapshot = research._event_features(
            "NIFTY",
            "CE",
            date(2026, 11, 5),
            0,
            SimpleNamespace(
                features=[feature],
                pivot_r1=None,
                pivot_s1=None,
            ),
            [option],
            [timestamp],
            0,
            {},
            100.0,
            100.0,
            date(2026, 11, 26),
            "ATM",
            None,
            None,
        )
        self.assertIsNone(snapshot["ema50_lag1"])
        self.assertIsNone(snapshot["macd_histogram_change_lag1"])
        self.assertIsNone(snapshot["roc1"])


if __name__ == "__main__":
    unittest.main()
