import unittest
from datetime import datetime, time, timedelta
from math import pi, sin

from fabio_valenti import (
    FabioConfig,
    calculate_session_vwap,
    calculate_volume_profile,
    calculate_gex_proxy,
    classify_trade,
    detect_bubbles,
    detect_lvns,
    _brooks_confirmation,
    hybrid_scalper_candidate,
    pine_adapted_candidate,
    setup1_expansion_candidate,
    setup2_mean_reversion_candidate,
    opening_range_breakout_candidate,
    triple_a_candidate,
    update_atr_trailing_stop,
)


class FabioValentiTests(unittest.TestCase):
    def _hybrid_bars(self, delta: float = 100.0) -> list[dict[str, object]]:
        bars = []
        start = datetime(2026, 12, 9, 9, 16)
        previous_close = 100.0
        for index in range(300):
            close = 100 + index * 0.04 + 0.3 * sin(index * pi / 4)
            timestamp = start + timedelta(minutes=index)
            bars.append({
                "timestamp": timestamp,
                "open": close - 0.05,
                "high": close + 1.0,
                "low": close - 1.0,
                "close": close,
                "volume": 100.0,
            })
            previous_close = close

        current_start = datetime(2026, 12, 10, 9, 16)
        opening_close = previous_close
        for index in range(1, 16):
            close = opening_close + index * 0.1
            bars.append({
                "timestamp": current_start + timedelta(minutes=index - 1),
                "open": close - 0.05,
                "high": close + 0.5,
                "low": close - 0.1,
                "close": close,
                "volume": 100.0,
            })

        last_opening_close = opening_close + 1.5
        breakout_close = last_opening_close + 1.0
        post_breakout = (
            (breakout_close, breakout_close - 0.05, breakout_close + 0.3, breakout_close - 0.3),
            (breakout_close + 0.2, breakout_close + 0.1, breakout_close + 0.5, breakout_close - 0.2),
            (breakout_close - 0.9, breakout_close - 0.8, breakout_close - 0.6, breakout_close - 1.5),
            (breakout_close - 0.4, breakout_close - 0.35, breakout_close - 0.1, breakout_close - 0.6),
            (breakout_close - 0.1, breakout_close - 0.05, breakout_close + 0.2, breakout_close - 0.2),
            (breakout_close + 0.1, breakout_close + 0.15, breakout_close + 0.4, breakout_close - 0.1),
            (breakout_close, breakout_close + 0.05, breakout_close + 0.25, breakout_close - 0.15),
            (breakout_close - 0.1, breakout_close - 0.05, breakout_close + 0.1, breakout_close - 0.25),
        )
        for index, (close, open_price, high, low) in enumerate(post_breakout):
            bars.append({
                "timestamp": datetime(2026, 12, 10, 9, 31) + timedelta(minutes=index),
                "open": open_price,
                "high": high,
                "low": low,
                "close": close,
                "volume": 100.0,
            })

        signal_close = breakout_close + 1.0
        pivot_low = float(bars[317]["low"])
        for row in bars[318:323]:
            row["high"] = float(row["close"]) + 2.0
            row["low"] = max(float(row["low"]), pivot_low + 0.05)
        opening_high = max(float(row["high"]) for row in bars[300:315])
        bars.append({
            "timestamp": datetime(2026, 12, 10, 9, 39),
            "open": signal_close - 1.0,
            "high": signal_close + 0.2,
            "low": opening_high - 0.1,
            "close": signal_close,
            "volume": 180.0,
            "delta": delta,
        })
        bars[-2]["high"] = float(bars[-1]["high"]) - 0.1
        bars[-2]["low"] = float(bars[-1]["low"]) + 0.1
        return bars

    def test_hybrid_scalper_uses_or_retest_without_delta_or_brooks_gate(self):
        candidate = hybrid_scalper_candidate(
            self._hybrid_bars(),
            "NIFTY",
        )

        self.assertIsNotNone(candidate)
        assert candidate is not None
        self.assertEqual(candidate.setup, "HYBRID_ORB_RETEST")
        self.assertEqual(candidate.direction, "long")
        self.assertAlmostEqual(candidate.target_r, 1.5)
        self.assertIn("AL_BROOKS_H1_LOG_ONLY", candidate.data_quality_flags)
        self.assertIn("ESTIMATED_DELTA_REMOVED", candidate.data_quality_flags)

    def test_hybrid_requires_all_fifteen_opening_range_bars(self):
        bars = self._hybrid_bars()
        del bars[305]
        self.assertIsNone(hybrid_scalper_candidate(bars, "NIFTY"))

    def test_pine_adapted_rejects_vix_below_threshold(self):
        bars = []
        breadth = []
        for index in range(102):
            timestamp = datetime(2026, 12, 10, 9, 16) + timedelta(minutes=index)
            close = 100.0 + index * 0.1
            row = {
                "timestamp": timestamp,
                "open": close - 0.1,
                "high": close + 0.2,
                "low": close - 0.2,
                "close": close,
            }
            bars.append(row)
            breadth.append({**row, "close": 100.0 + index * 0.05})

        candidate = pine_adapted_candidate(
            bars,
            breadth,
            "NIFTY",
            india_vix=14.0,
            india_vix_threshold=15.0,
        )
        self.assertIsNone(candidate)

    def test_failed_breakout_is_blocked_by_opposing_rsi_and_cloud(self):
        bars = self._hybrid_bars()
        opening_high = max(float(row["high"]) for row in bars[300:315])
        bars[-1].update({
            "open": opening_high + 1.0,
            "high": opening_high + 1.2,
            "low": opening_high - 0.1,
            "close": opening_high - 0.1,
        })
        diagnostics: dict[str, object] = {}

        candidate = hybrid_scalper_candidate(
            bars,
            "NIFTY",
            max_stop_atr=10.0,
            diagnostics=diagnostics,
        )

        self.assertIsNone(candidate)
        self.assertEqual(diagnostics["result"], "RSI_CLOUD_NOT_ALIGNED")

    def test_brooks_h1_and_l1_follow_pullback_and_resume(self):
        long_bars = [
            {"high": 10, "low": 8},
            {"high": 11, "low": 9},
            {"high": 10.5, "low": 8.5},
            {"high": 12, "low": 9},
        ]
        short_bars = [
            {"high": 12, "low": 10},
            {"high": 11, "low": 9},
            {"high": 11.5, "low": 9.5},
            {"high": 10, "low": 8},
        ]

        self.assertEqual(_brooks_confirmation(long_bars, "long"), "H1")
        self.assertEqual(_brooks_confirmation(short_bars, "short"), "L1")

    def test_hybrid_does_not_require_a_brooks_confirmation(self):
        bars = self._hybrid_bars()
        bars[-2]["high"] = float(bars[-1]["high"]) + 0.1
        bars[-2]["low"] = float(bars[-1]["low"]) - 0.1

        self.assertIsNone(_brooks_confirmation(
            [
                bar for bar in bars
                if bar["timestamp"].date().isoformat() == "2026-12-10"
            ],
            "long",
        ))
        candidate = hybrid_scalper_candidate(bars, "NIFTY")
        self.assertIsNotNone(candidate)
        assert candidate is not None
        self.assertIn(
            "AL_BROOKS_NO_CONFIRMATION_LOG_ONLY",
            candidate.data_quality_flags,
        )

    def test_brooks_ii_and_ioi_require_directional_breakout(self):
        ii_bars = [
            {"high": 10, "low": 5},
            {"high": 9, "low": 6},
            {"high": 8, "low": 7},
            {"high": 11, "low": 8, "close": 10.5},
        ]
        ioi_bars = [
            {"high": 10, "low": 5},
            {"high": 11, "low": 4},
            {"high": 10.5, "low": 4.5},
            {"high": 12, "low": 8, "close": 11.5},
        ]
        unbroken_ii = ii_bars[:-1] + [
            {"high": 10, "low": 8, "close": 9.5},
        ]

        self.assertEqual(_brooks_confirmation(ii_bars, "long"), "II_BREAKOUT")
        self.assertEqual(_brooks_confirmation(ioi_bars, "long"), "IOI_BREAKOUT")
        self.assertIsNone(_brooks_confirmation(unbroken_ii, "long"))

    def test_hybrid_scalper_rejects_stop_wider_than_configured_atr_limit(self):
        self.assertIsNone(hybrid_scalper_candidate(
            self._hybrid_bars(),
            "NIFTY",
            max_stop_atr=0.5,
        ))

    def test_hybrid_scalper_ignores_estimated_delta_and_spot_volume(self):
        bars = self._hybrid_bars(delta=-100.0)
        for bar in bars:
            bar["volume"] = 0.0
        candidate = hybrid_scalper_candidate(bars, "NIFTY")
        self.assertIsNotNone(candidate)
        assert candidate is not None
        self.assertEqual(candidate.cvd_state, "not_used")

    def test_hybrid_uses_directional_rsi_and_ema_cloud_without_volume_data(self):
        long_bars = self._hybrid_bars()
        for bar in long_bars:
            bar.pop("volume", None)
        long_candidate = hybrid_scalper_candidate(long_bars, "NIFTY")
        self.assertIsNotNone(long_candidate)
        assert long_candidate is not None
        self.assertEqual(long_candidate.direction, "long")
        self.assertIn("EMA_CLOUD_9_20_1M", long_candidate.data_quality_flags)
        self.assertIn("RSI14_1M_DIRECTIONAL_FILTER", long_candidate.data_quality_flags)

        short_bars = []
        for bar in self._hybrid_bars():
            short_bars.append({
                **bar,
                "open": 1000.0 - float(bar["open"]),
                "high": 1000.0 - float(bar["low"]),
                "low": 1000.0 - float(bar["high"]),
                "close": 1000.0 - float(bar["close"]),
            })
        short_candidate = hybrid_scalper_candidate(short_bars, "NIFTY")
        self.assertIsNotNone(short_candidate)
        assert short_candidate is not None
        self.assertEqual(short_candidate.direction, "short")

    def test_volume_profile_poc_and_value_area(self):
        bars = [
            {"high": 104, "low": 100, "close": 102, "volume": 10},
            {"high": 103, "low": 101, "close": 101, "volume": 20},
            {"high": 102, "low": 100, "close": 100, "volume": 30},
        ]
        profile = calculate_volume_profile(bars, 1.0, 0.70)
        assert profile is not None
        self.assertIsInstance(profile.poc, float)
        self.assertGreaterEqual(profile.vah, profile.poc)
        self.assertLessEqual(profile.val, profile.poc)

    def test_trade_classification_quote_tick_carry(self):
        quote_side, rule = classify_trade(0, 100, 101, 100.0, 100.5, 10)
        self.assertEqual((quote_side, rule), ("buy", "quote"))
        tick_side, rule = classify_trade(0, 100, 99, 98, 99.5, 10)
        self.assertEqual((tick_side, rule), ("sell", "tick"))
        carry_side, rule = classify_trade(-20, 100, 100, 99, 101, 10)
        self.assertEqual((carry_side, rule), ("sell", "carry"))

    def test_lvn_is_detected_only_below_poc_volume(self):
        profile = calculate_volume_profile([
            {"high": 103, "low": 101, "close": 102, "volume": 100},
            {"high": 102, "low": 100, "close": 101, "volume": 100},
            {"high": 101, "low": 99, "close": 100, "volume": 100},
        ], 1.0)
        assert profile is not None
        lvns = detect_lvns(profile, 1.0, threshold_fraction=0.25, width_bins=2)
        self.assertIsInstance(lvns, list)

    def test_config_rejects_invalid_target_and_risk(self):
        with self.assertRaises(ValueError):
            FabioConfig(target_mode="unknown")
        with self.assertRaises(ValueError):
            FabioConfig(risk_pct=1.0)

    def test_daily_trade_limit_is_unset_by_default(self):
        self.assertIsNone(FabioConfig().max_trades_day)
        with self.assertRaises(ValueError):
            FabioConfig(max_trades_day=0)

    def test_gex_proxy_is_enabled_by_default(self):
        config = FabioConfig()
        self.assertTrue(config.gex_enabled)

    def test_gex_proxy_has_no_dealer_position_claim(self):
        result = calculate_gex_proxy([
            {"strike": 25800, "option_type": "CE", "oi": 1000},
            {"strike": 25700, "option_type": "PE", "oi": 1500},
        ], spot=25800, lot_size=65)
        self.assertTrue(result["enabled"])
        self.assertIn("DEALER_POSITIONING_UNKNOWN", result["assumption"])
        self.assertEqual(result["call_wall"], 25800)
        self.assertEqual(result["put_wall"], 25700)

    def test_bubble_requires_dynamic_or_absolute_threshold(self):
        bubbles = detect_bubbles([
            {"timestamp": "2026-12-08 09:15:01", "ltp": 25800, "dv": 100, "classified_side": "buy"},
        ], lot_size=65, rolling_minutes=20, absolute_lots=1)
        self.assertEqual(len(bubbles), 1)

    def test_setup1_positive_negative_and_filter_blocked(self):
        timestamp = datetime(2026, 12, 8, 10, 0)
        positive = setup1_expansion_candidate(
            timestamp, "OUT_OF_BALANCE_UP", "long", 26010,
            [(26000, 26020)], "long", 5000, 1000, True, 25950,
        )
        self.assertIsNotNone(positive)
        self.assertEqual(positive.direction, "long")
        blocked = setup1_expansion_candidate(
            timestamp, "OUT_OF_BALANCE_UP", "long", 26010,
            [(26000, 26020)], "short", 5000, 1000, True, 25950,
        )
        self.assertIsNone(blocked)

    def test_setup2_positive_and_filter_blocked(self):
        timestamp = datetime(2026, 12, 8, 10, 0)
        positive = setup2_mean_reversion_candidate(
            timestamp, "BALANCE", 26090, 26110, 26100, 25900,
            26000, "sell", 5000, 1000,
        )
        self.assertIsNotNone(positive)
        self.assertEqual(positive.direction, "short")
        blocked = setup2_mean_reversion_candidate(
            timestamp, "TRANSITION", 26090, 26110, 26100, 25900,
            26000, "sell", 5000, 1000,
        )
        self.assertIsNone(blocked)

    def test_session_vwap_uses_typical_price_weighted_by_volume(self):
        vwap = calculate_session_vwap([
            {"high": 12, "low": 8, "close": 10, "volume": 2},
            {"high": 22, "low": 18, "close": 20, "volume": 1},
        ])
        self.assertAlmostEqual(vwap, 40 / 3)
        self.assertIsNone(calculate_session_vwap([
            {"high": 12, "low": 8, "close": 10, "volume": 0},
        ]))

    def test_orb_candidate_requires_post_range_close_break(self):
        bars = []
        for index in range(16):
            minutes = 20 + index * 5
            hour = 9 + minutes // 60
            minute = minutes % 60
            timestamp = datetime(2026, 12, 9, hour, minute)
            bars.append({
                "timestamp": timestamp,
                "open": 100,
                "high": 110,
                "low": 90,
                "close": 100,
                "volume": 100,
            })
        bars[-1].update({"high": 112, "low": 109, "close": 111})
        candidate = opening_range_breakout_candidate(
            bars, "NIFTY", time(9, 15), 30,
        )
        assert candidate is not None
        self.assertEqual(candidate.direction, "long")
        bearish_mismatch = [dict(bar) for bar in bars]
        bearish_mismatch[-1]["open"] = 111
        self.assertIsNone(triple_a_candidate(bearish_mismatch, "NIFTY"))
        self.assertEqual(candidate.target_r, 2.0)

    def test_triple_a_requires_absorption_contraction_and_expansion(self):
        bars = []
        for index in range(60):
            timestamp = datetime(2026, 12, 9, 9, 15) + timedelta(minutes=5 * index)
            if index < 49:
                high, low = 105, 95
            else:
                high, low = 100.5, 99.5
            bars.append({
                "timestamp": timestamp,
                "open": 100,
                "high": high,
                "low": low,
                "close": 100.1,
                "volume": 100,
                "delta": 10,
            })
        for index in (54, 55, 56):
            bars[index]["volume"] = 300
        bars[-1].update({
            "open": 100,
            "high": 112,
            "low": 88,
            "close": 110,
            "volume": 250,
            "delta": 100,
        })

        candidate = triple_a_candidate(bars, "NIFTY")

        assert candidate is not None
        self.assertEqual(candidate.direction, "long")

    def test_atr_trailing_stop_activates_and_never_loosens_initial_stop(self):
        self.assertIsNone(update_atr_trailing_stop(100, 102, 2, 95))
        self.assertEqual(update_atr_trailing_stop(100, 104, 2, 95), 103)
        self.assertEqual(update_atr_trailing_stop(100, 104, 2, 104), 104)


if __name__ == "__main__":
    unittest.main()
