import sys
import unittest
from datetime import date, datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from kingmaker_momentum_scalper import (
    Config,
    ReplayStore,
    _build_features,
    _deduplicate_events,
    _event_return,
    _make_signals,
    _price_exit_reason,
)
from strategy_variant_common import ReplayData


def _option_bar(timestamp: datetime, price: float) -> dict[str, str]:
    return {
        "timestamp": timestamp.isoformat(sep=" "),
        "open": str(price),
        "high": str(price),
        "low": str(price),
        "close": str(price),
        "volume": "10",
        "partial": "0",
    }


class KingmakerMomentumScalperTests(unittest.TestCase):
    def test_stop_wins_when_stop_and_target_are_both_touched(self):
        self.assertEqual(
            _price_exit_reason("CE", high=112, low=98, stop=99, target=110),
            "STOP_LOSS",
        )
        self.assertEqual(
            _price_exit_reason("PE", high=102, low=88, stop=101, target=90),
            "STOP_LOSS",
        )

    def test_event_return_uses_executable_prices_and_horizon_boundary(self):
        day = date(2026, 11, 5)
        start = datetime(2026, 11, 5, 9, 30)
        symbol = "NIFTY_TEST_CE"
        rows = []
        for minute in range(8):
            stamp = start + timedelta(minutes=minute)
            price = 101.0 if minute == 5 else 200.0 if minute > 5 else 100.0
            rows.append(_option_bar(stamp, price))
        key = ("NIFTY", symbol, day)
        data = ReplayData([], {}, {}, {}, {}, {})
        store = ReplayStore(
            data=data,
            days={},
            option_series={key: rows},
            option_times={key: [datetime.fromisoformat(row["timestamp"]) for row in rows]},
            volume_reliable={key: True},
            sessions={},
        )

        result = _event_return(
            store,
            "NIFTY",
            day,
            symbol,
            start,
            horizon=5,
            slippage=0.0025,
            minimum_premium=20,
        )

        self.assertIsNotNone(result)
        assert result is not None
        self.assertEqual(result[2], "2026-11-05 09:35:00")
        self.assertAlmostEqual(result[1], 0.01)

    def test_deduplication_does_not_chain_non_overlapping_windows(self):
        base = datetime(2026, 11, 5, 10, 0)
        events = [
            {
                "index": "NIFTY",
                "side": "CE",
                "session_date": "2026-11-05",
                "event_start": (base + timedelta(minutes=offset)).isoformat(sep=" "),
                "max_net_return_5m_pct": ret,
                "max_net_return_10m_pct": ret,
                "entry_premium": 100,
            }
            for offset, ret in ((0, 15), (9, 20), (18, 12))
        ]

        result = _deduplicate_events(events)

        self.assertEqual(len(result), 2)
        self.assertEqual(
            [row["event_start"] for row in result],
            [
                (base + timedelta(minutes=9)).isoformat(sep=" "),
                (base + timedelta(minutes=18)).isoformat(sep=" "),
            ],
        )

    def test_failed_breakout_uses_frozen_original_resistance(self):
        features = []
        for _ in range(24):
            features.append({
                "open": 98.0,
                "high": 100.0,
                "low": 95.0,
                "close": 99.0,
                "range": 5.0,
                "body_ratio": 0.2,
                "close_position": 0.8,
                "ema9": 99.0,
                "ema21": 98.0,
                "atr14_prior": 2.0,
                "atr_expansion": 1.0,
                "adx14": 25.0,
                "adx_slope3": 1.0,
                "rsi14": 50.0,
                "bb_upper": 101.0,
                "bb_lower": 96.0,
                "bb_squeeze_recent": False,
                "bb_expanding": False,
                "supertrend_5m_direction": 1,
                "pivot_r1": 102.0,
                "pivot_s1": 96.0,
                "previous_high": {3: 100.0, 5: 100.0, 10: 100.0},
                "previous_low": {3: 95.0, 5: 95.0, 10: 95.0},
            })
        features[20].update({"high": 101.0, "close": 100.5})
        features[21].update({
            "open": 100.0,
            "high": 100.5,
            "low": 95.0,
            "close": 95.5,
            "range": 5.5,
            "body_ratio": 0.82,
            "close_position": 0.09,
            "atr_expansion": 2.75,
            "rsi14": 45.0,
        })

        signals, failures = _make_signals(
            "D_failed_breakout",
            features,
            Config(
                setup="D_failed_breakout",
                atr_expansion=1.2,
                body_ratio=0.6,
                breakout_lookback=10,
            ),
        )

        self.assertIn(21, failures)
        self.assertEqual(signals[21], ("PE", 101.0, 100.0))

    def test_features_do_not_change_when_future_candle_changes(self):
        bars = [
            {
                "timestamp": (datetime(2026, 11, 5, 9, 15) + timedelta(minutes=i)).isoformat(sep=" "),
                "open": str(100 + i * 0.1),
                "high": str(101 + i * 0.1),
                "low": str(99 + i * 0.1),
                "close": str(100.5 + i * 0.1),
                "partial": "0",
            }
            for i in range(80)
        ]
        original = _build_features(bars, None)
        changed = [dict(row) for row in bars]
        changed[-1].update({"open": "1", "high": "1000", "low": "0", "close": "2"})

        actual = _build_features(changed, None)

        self.assertEqual(original[60]["ema9"], actual[60]["ema9"])
        self.assertEqual(original[60]["adx14"], actual[60]["adx14"])
        self.assertEqual(original[60]["bb_width"], actual[60]["bb_width"])


if __name__ == "__main__":
    unittest.main()
