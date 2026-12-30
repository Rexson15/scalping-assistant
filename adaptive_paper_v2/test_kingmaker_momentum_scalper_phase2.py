import sys
import unittest
from datetime import date, datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import kingmaker_momentum_scalper as phase1
import kingmaker_momentum_scalper_phase2 as phase2
from strategy_variant_common import ReplayData


def _bars(start: datetime, count: int) -> list[dict[str, str]]:
    rows = []
    for i in range(count):
        close = 100.0 + i * 0.1
        rows.append({
            "timestamp": (start + timedelta(minutes=i)).isoformat(sep=" "),
            "open": str(close - 0.1),
            "high": str(close + 0.5),
            "low": str(close - 0.5),
            "close": str(close),
            "partial": "0",
        })
    return rows


def _pullback_fixture() -> list[dict[str, object]]:
    features: list[dict[str, object]] = []
    for _ in range(24):
        features.append({
            "open": 100.0,
            "high": 101.0,
            "low": 99.0,
            "close": 100.0,
            "range": 2.0,
            "body_ratio": 0.0,
            "close_position": 0.5,
            "ema9": 100.5,
            "ema21": 100.0,
            "atr14_prior": 2.0,
            "atr_expansion": 1.0,
            "adx14": 25.0,
            "adx_slope3": 1.0,
            "rsi14": 50.0,
            "supertrend_5m_direction": 1,
            "previous_high": {3: 101.0, 5: 101.0, 10: 101.0},
            "previous_low": {3: 99.0, 5: 99.0, 10: 99.0},
        })
    features[20].update({
        "open": 100.0,
        "high": 104.0,
        "low": 100.0,
        "close": 103.0,
        "range": 4.0,
        "body_ratio": 0.75,
    })
    features[21].update({
        "open": 101.0,
        "high": 103.0,
        "low": 99.0,
        "close": 100.5,
        "range": 4.0,
        "body_ratio": 0.125,
        "ema9": 101.0,
        "ema21": 100.0,
    })
    features[22].update({
        "open": 100.2,
        "high": 103.0,
        "low": 99.5,
        "close": 101.0,
        "range": 3.5,
        "body_ratio": 0.229,
        "ema9": 101.5,
        "ema21": 100.5,
    })
    features[23].update({
        "open": 102.0,
        "high": 106.0,
        "low": 101.0,
        "close": 105.5,
        "range": 5.0,
        "body_ratio": 0.7,
        "ema9": 104.0,
        "ema21": 102.0,
        "previous_high": {3: 104.0, 5: 104.0, 10: 104.0},
    })
    return features


class KingmakerMomentumScalperPhase2Tests(unittest.TestCase):
    def test_feature_snapshot_uses_only_completed_pre_event_bars(self):
        session_date = date(2026, 11, 5)
        start = datetime(2026, 11, 5, 9, 15)
        underlying = _bars(start, 35)
        option = _bars(start, 35)
        option = [
            {
                **row,
                "volume": "100",
                "option_type": "CE",
                "symbol": "NIFTY_TEST_CE",
                "strike": "100",
                "expiry": "2026-11-26",
            }
            for row in option
        ]
        event_start = start + timedelta(minutes=20)
        key = ("NIFTY", "NIFTY_TEST_CE", session_date)

        def make_store(index_bars, option_rows):
            features = phase1._build_features(index_bars, None)
            day = phase1.DayData(
                index="NIFTY",
                session_date=session_date,
                bars=index_bars,
                features=features,
                signals={},
                failed_breakout_indices=set(),
                pivot_r1=None,
                pivot_s1=None,
                complete=True,
            )
            data = ReplayData([], {}, {}, {}, {}, {})
            return phase1.ReplayStore(
                data=data,
                days={("NIFTY", session_date): day},
                option_series={key: option_rows},
                option_times={
                    key: [datetime.fromisoformat(row["timestamp"]) for row in option_rows]
                },
                volume_reliable={key: True},
                sessions={session_date: ("test.csv", True)},
            )

        original = make_store(underlying, option)
        changed_underlying = [dict(row) for row in underlying]
        changed_underlying[20].update({
            "open": "1",
            "high": "10000",
            "low": "0.5",
            "close": "9000",
        })
        changed_option = [dict(row) for row in option]
        changed_option[20].update({
            "open": "1",
            "high": "10000",
            "low": "0.5",
            "close": "9000",
            "volume": "999999",
        })
        changed = make_store(changed_underlying, changed_option)

        original_snapshot = phase2._feature_snapshot(
            original,
            index="NIFTY",
            session_date=session_date,
            side="CE",
            event_start=event_start,
            symbol="NIFTY_TEST_CE",
            strike=100.0,
            expiry=date(2026, 11, 26),
        )
        changed_snapshot = phase2._feature_snapshot(
            changed,
            index="NIFTY",
            session_date=session_date,
            side="CE",
            event_start=event_start,
            symbol="NIFTY_TEST_CE",
            strike=100.0,
            expiry=date(2026, 11, 26),
        )

        self.assertIsNotNone(original_snapshot)
        self.assertIsNotNone(changed_snapshot)
        assert original_snapshot is not None and changed_snapshot is not None
        self.assertEqual(
            original_snapshot["underlying_close_pre"],
            changed_snapshot["underlying_close_pre"],
        )
        self.assertEqual(
            original_snapshot["option_premium_pre"],
            changed_snapshot["option_premium_pre"],
        )

    def test_requested_pullback_lengths_match_legacy_baseline_signal_rules(self):
        features = _pullback_fixture()
        config = phase1._base_config("C_pullback_continuation")
        legacy, _ = phase1._make_signals(
            "C_pullback_continuation", features, config,
        )
        requested = phase2._pullback_signals(
            features,
            config,
            pullback_bars=(1, 4),
        )

        self.assertEqual(legacy, requested)
        self.assertEqual(requested, {23: ("CE", 99.0, None)})

    def test_feature_ranking_reports_base_rate_lift_and_error_rates(self):
        samples = []
        for i in range(4):
            samples.append({
                "index": "NIFTY",
                "side": "CE",
                "period": "november_development",
                "label_10pct_5m": i < 2,
                "breakout_3": i < 2,
            })

        rankings = phase2._feature_rankings(samples)
        row = next(
            item for item in rankings
            if item["index"] == "ALL"
            and item["side"] == "ALL"
            and item["period"] == "ALL"
            and item["label"] == "10pct_5m"
            and item["feature"] == "breakout_3"
        )

        self.assertEqual(row["base_event_rate_pct"], 50.0)
        self.assertEqual(row["precision_pct"], 100.0)
        self.assertEqual(row["recall_pct"], 100.0)
        self.assertEqual(row["false_positive_rate_pct"], 0.0)
        self.assertEqual(row["predictive_lift"], 2.0)


if __name__ == "__main__":
    unittest.main()
