import sys
import unittest
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import newking_v2 as v2
from kingmaker_strategy import IndicatorBar


class NewKingV2Tests(unittest.TestCase):
    def test_major_pivot_is_not_backdated_to_center_candle(self):
        highs = [1, 2, 3, 10, 5, 4, 3]
        rows = [
            {
                "high": float(high),
                "low": float(high - 1),
                "close": float(high - 0.5),
                "atr": 1.0,
            }
            for high in highs
        ]
        v2._confirmed_structure(rows, swing_length=3, buffer_atr=0.05)
        self.assertFalse(rows[3]["major_swing_high_confirmed"])
        self.assertIsNone(rows[3]["last_major_high"])
        self.assertTrue(rows[6]["major_swing_high_confirmed"])
        self.assertEqual(rows[6]["last_major_high"], 10.0)
        self.assertEqual(rows[6]["last_major_high_index"], 3)

    def test_structure_exit_uses_latest_valid_level(self):
        scenario = v2.Scenario(
            scenario_id="structure-exit",
            model="test",
            exit_variant="C",
        )
        call_distance, call_target = v2._exit_parameters(
            scenario,
            {
                "side": "CE",
                "last_major_low": 90.0,
                "last_major_low_index": 4,
                "last_internal_low": 95.0,
                "last_internal_low_index": 8,
            },
            entry_spot=100.0,
            entry_atr=10.0,
        )
        put_distance, put_target = v2._exit_parameters(
            scenario,
            {
                "side": "PE",
                "last_major_high": 110.0,
                "last_major_high_index": 4,
                "last_internal_high": 105.0,
                "last_internal_high_index": 8,
            },
            entry_spot=100.0,
            entry_atr=10.0,
        )
        self.assertEqual(call_distance, 6.0)
        self.assertEqual(put_distance, 6.0)
        self.assertEqual(call_target, 2.0)
        self.assertEqual(put_target, 2.0)

    def test_completed_five_minute_indicator_alignment(self):
        first = IndicatorBar(
            datetime(2026, 11, 5, 9, 20),
            100, 101, 99, 100, 98, 1, 55, 102, 98,
        )
        future = IndicatorBar(
            datetime(2026, 11, 5, 9, 25),
            100, 102, 99, 101, 99, -1, 45, 103, 97,
        )
        indicators = [first, future]
        stamps = [item.timestamp for item in indicators]
        self.assertIs(
            v2._latest_completed_indicator(
                indicators, stamps, datetime(2026, 11, 5, 9, 24)
            ),
            first,
        )

    def test_entries_respect_requested_session_window(self):
        self.assertFalse(v2._entry_time_allowed(datetime(2026, 11, 5, 10, 28)))
        self.assertTrue(v2._entry_time_allowed(datetime(2026, 11, 5, 10, 29)))
        self.assertTrue(v2._entry_time_allowed(datetime(2026, 11, 5, 14, 29)))
        self.assertFalse(v2._entry_time_allowed(datetime(2026, 11, 5, 14, 30)))

    def test_missing_volume_does_not_award_a_confirmation(self):
        feature = {
            "close": 110.0,
            "open": 109.0,
            "fast_ema": 108.0,
            "slow_ema": 105.0,
            "mean_line": 106.0,
            "kingmaker_supertrend_direction": 1,
            "kingmaker_supertrend": 100.0,
            "kingmaker_close": 110.0,
            "adx": 25.0,
            "plus_di": 30.0,
            "minus_di": 10.0,
            "structure_direction": 1,
            "bb_width": 2.0,
            "bb_width_baseline": 2.0,
            "compression": False,
            "directional_regime": True,
            "range_bound": False,
            "rsi": 60.0,
            "macd_histogram": 1.0,
            "relative_volume": None,
            "atr_expansion": True,
            "roc_3": 0.01,
            "body_ratio": 0.6,
        }
        result = v2._filter_result(
            feature, "CE", adx_threshold=22, confirmations_required=3
        )
        self.assertTrue(result["fully_confirmed"])
        self.assertEqual(result["confirmation_available"], 5)
        self.assertEqual(result["confirmation_successes"], 5)
        self.assertIsNone(result["confirmations"]["relative_volume"])

    def test_stop_has_priority_when_stop_and_target_cross_same_bar(self):
        self.assertEqual(
            v2._price_exit_reason("CE", high=112, low=98, stop=100, target=110),
            "STOP_LOSS",
        )
        self.assertEqual(
            v2._price_exit_reason("PE", high=102, low=88, stop=100, target=90),
            "STOP_LOSS",
        )

    def test_execution_rejects_stale_and_zero_volume_quotes(self):
        quotes = [
            {
                "timestamp": "2026-11-05 09:20:00",
                "open": "100", "high": "101", "low": "99", "close": "100",
                "volume": "0", "partial": "0",
            },
            {
                "timestamp": "2026-11-05 09:22:00",
                "open": "100", "high": "101", "low": "99", "close": "100",
                "volume": "10", "partial": "0",
            },
        ]
        self.assertIsNone(
            v2._find_executable_option(
                quotes, datetime(2026, 11, 5, 9, 20)
            )
        )
        self.assertEqual(
            v2._find_executable_option(
                quotes, datetime(2026, 11, 5, 9, 21)
            )["timestamp"],
            "2026-11-05 09:22:00",
        )


if __name__ == "__main__":
    unittest.main()
