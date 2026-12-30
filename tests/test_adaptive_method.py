import unittest
from datetime import datetime

from adaptive_method import (
    AdaptiveExitTracker,
    build_adaptive_candidate,
    classify_adaptive_setup,
    has_recent_liquidity_sweep_and_break,
    resolve_adaptive_exit,
)
from signal_engine import FrameAnalysis


def frame(
    *,
    close=100.0,
    setup="Bullish breakout",
    setup_direction="bullish",
    setup_triggered=True,
    market_state="trend",
    always_in_direction="bullish",
    entry_trigger=100.0,
    stop_loss=95.0,
    volume_ratio=2.0,
):
    return FrameAnalysis(
        timeframe="1m",
        bias="bullish",
        close=close,
        rsi=60.0,
        macd_histogram=1.0,
        bollinger_middle=95.0,
        bollinger_upper=105.0,
        bollinger_lower=85.0,
        bollinger_expanding=True,
        volume_ratio=volume_ratio,
        setup=setup,
        setup_direction=setup_direction,
        entry_trigger=entry_trigger,
        stop_loss=stop_loss,
        setup_triggered=setup_triggered,
        market_state=market_state,
        always_in_direction=always_in_direction,
        setup_grade=4,
    )


class AdaptiveMethodTests(unittest.TestCase):
    def test_liquidity_sweep_requires_reclaim_and_directional_break(self):
        bullish_bars = [
            {"high": "110", "low": "100", "close": "105"},
            {"high": "108", "low": "99", "close": "104"},
            {"high": "107", "low": "95", "close": "100"},
            {"high": "108", "low": "98", "close": "102"},
            {"high": "109", "low": "97", "close": "103"},
            {"high": "105", "low": "94", "close": "96"},
            {"high": "111", "low": "96", "close": "106"},
            {"high": "112", "low": "104", "close": "108"},
        ]
        self.assertFalse(
            has_recent_liquidity_sweep_and_break(
                bullish_bars[:6],
                "bullish",
            )
        )
        self.assertTrue(
            has_recent_liquidity_sweep_and_break(
                bullish_bars,
                "bullish",
            )
        )

        no_break = list(bullish_bars)
        no_break[6] = {"high": "111", "low": "96", "close": "105"}
        no_break[7] = {"high": "112", "low": "104", "close": "104"}
        self.assertFalse(
            has_recent_liquidity_sweep_and_break(no_break, "bullish")
        )

    def test_liquidity_sweep_supports_bearish_structure_breaks(self):
        bearish_bars = [
            {"high": "100", "low": "90", "close": "95"},
            {"high": "105", "low": "92", "close": "100"},
            {"high": "110", "low": "93", "close": "105"},
            {"high": "107", "low": "94", "close": "102"},
            {"high": "108", "low": "95", "close": "103"},
            {"high": "112", "low": "101", "close": "109"},
            {"high": "108", "low": "98", "close": "100"},
            {"high": "105", "low": "99", "close": "102"},
        ]
        self.assertTrue(
            has_recent_liquidity_sweep_and_break(
                bearish_bars,
                "bearish",
            )
        )

    def test_liquidity_sweep_rejects_unknown_direction(self):
        with self.assertRaises(ValueError):
            has_recent_liquidity_sweep_and_break([], "sideways")

    def test_selects_both_directions_in_directional_markets(self):
        self.assertEqual(
            classify_adaptive_setup(frame(), "CE"),
            "trend_continuation",
        )
        self.assertEqual(
            classify_adaptive_setup(frame(
                setup="Bearish breakout",
                setup_direction="bearish",
                always_in_direction="bearish",
            ), "PE"),
            "trend_continuation",
        )

    def test_selects_range_reversals_and_range_breakouts(self):
        self.assertEqual(
            classify_adaptive_setup(frame(
                setup="Failed upside breakout",
                setup_direction="bearish",
                market_state="trading_range",
                always_in_direction="neutral",
            ), "PE"),
            "range_reversal",
        )
        self.assertEqual(
            classify_adaptive_setup(frame(
                setup="Bullish breakout",
                market_state="trading_range",
                always_in_direction="neutral",
            ), "CE"),
            "range_breakout",
        )

    def test_builds_candidate_only_when_option_premium_confirms(self):
        candidate = build_adaptive_candidate(
            frame(close=25000),
            frame(close=101),
            "CE",
            25000,
        )
        self.assertIsNotNone(candidate)
        self.assertEqual(candidate.target_1, 105.0)
        self.assertEqual(candidate.target_2, 110.0)

        self.assertIsNone(build_adaptive_candidate(
            frame(close=25000),
            frame(close=99),
            "CE",
            25000,
        ))
        self.assertIsNone(build_adaptive_candidate(
            frame(close=25000),
            frame(close=101),
            "CE",
            25301,
        ))

    def test_t2_starts_swing_trailing_instead_of_exiting(self):
        outcome = resolve_adaptive_exit(
            datetime.fromisoformat("2026-11-26 10:00:00"),
            100.0,
            90.0,
            110.0,
            120.0,
            [
                {
                    "timestamp": "2026-11-26 10:00:00",
                    "high": "101",
                    "low": "99",
                    "close": "100",
                },
                {
                    "timestamp": "2026-11-26 10:01:00",
                    "high": "121",
                    "low": "119",
                    "close": "120",
                },
                {
                    "timestamp": "2026-11-26 10:02:00",
                    "high": "125",
                    "low": "116",
                    "close": "123",
                },
                {
                    "timestamp": "2026-11-26 10:03:00",
                    "high": "128",
                    "low": "118",
                    "close": "126",
                },
                {
                    "timestamp": "2026-11-26 10:04:00",
                    "high": "122",
                    "low": "115",
                    "close": "117",
                },
            ],
        )

        self.assertEqual(
            outcome,
            (
                "TRAIL_STOP",
                16.0,
                True,
                True,
                datetime.fromisoformat("2026-11-26 10:04:00"),
            ),
        )

    def test_t1_protection_arms_on_the_next_bar(self):
        outcome = resolve_adaptive_exit(
            datetime.fromisoformat("2026-11-26 10:00:00"),
            100.0,
            90.0,
            110.0,
            120.0,
            [
                {
                    "timestamp": "2026-11-26 10:00:00",
                    "high": "101",
                    "low": "99",
                    "close": "100",
                },
                {
                    "timestamp": "2026-11-26 10:01:00",
                    "high": "111",
                    "low": "105",
                    "close": "109",
                },
                {
                    "timestamp": "2026-11-26 10:02:00",
                    "high": "115",
                    "low": "109",
                    "close": "112",
                },
            ],
            protect_at_t1=True,
        )

        self.assertEqual(
            outcome,
            (
                "TRAIL_STOP",
                10.0,
                True,
                False,
                datetime.fromisoformat("2026-11-26 10:02:00"),
            ),
        )

    def test_t1_protection_keeps_t2_swing_trailing(self):
        tracker = AdaptiveExitTracker(
            datetime.fromisoformat("2026-11-26 10:00:00"),
            100.0,
            90.0,
            110.0,
            120.0,
            protect_at_t1=True,
        )
        bars = [
            {
                "timestamp": "2026-11-26 10:00:00",
                "high": "101",
                "low": "99",
                "close": "100",
            },
            {
                "timestamp": "2026-11-26 10:01:00",
                "high": "111",
                "low": "110.8",
                "close": "111",
            },
            {
                "timestamp": "2026-11-26 10:02:00",
                "high": "121",
                "low": "110.5",
                "close": "120.5",
            },
            {
                "timestamp": "2026-11-26 10:03:00",
                "high": "119",
                "low": "111",
                "close": "118",
            },
            {
                "timestamp": "2026-11-26 10:04:00",
                "high": "112",
                "low": "110.4",
                "close": "111",
            },
        ]
        outcome = None
        for bar in bars:
            outcome = tracker.update(bar)

        self.assertEqual(
            outcome,
            (
                "TRAIL_STOP",
                10.5,
                True,
                True,
                datetime.fromisoformat("2026-11-26 10:04:00"),
            ),
        )

    def test_initial_stop_wins_if_both_stop_and_t2_touch_same_bar(self):
        outcome = resolve_adaptive_exit(
            datetime.fromisoformat("2026-11-26 10:00:00"),
            100.0,
            90.0,
            110.0,
            120.0,
            [
                {
                    "timestamp": "2026-11-26 10:01:00",
                    "high": "121",
                    "low": "89",
                    "close": "100",
                }
            ],
        )

        self.assertEqual(outcome[:4], ("STOP", -10.0, False, False))


if __name__ == "__main__":
    unittest.main()
