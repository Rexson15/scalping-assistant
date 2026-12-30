import unittest
from dataclasses import replace
from datetime import datetime

from backtest_albrooks_session import (
    qualifies_big_move_candidate,
    resolve_outcome,
    resolve_outcome_t1_protect,
    select_one_candidate_per_directional_minute,
)
from signal_engine import FrameAnalysis


def frame(
    *,
    timeframe="1m",
    bias="neutral",
    close=100.0,
    rsi=60.0,
    macd_histogram=1.0,
    bollinger_middle=95.0,
    bollinger_upper=105.0,
    bollinger_lower=85.0,
    bollinger_expanding=True,
    volume_ratio=2.0,
    setup_direction="bearish",
    market_state="trend",
    always_in_direction="bearish",
    setup_grade=4,
):
    return FrameAnalysis(
        timeframe=timeframe,
        bias=bias,
        close=close,
        rsi=rsi,
        macd_histogram=macd_histogram,
        bollinger_middle=bollinger_middle,
        bollinger_upper=bollinger_upper,
        bollinger_lower=bollinger_lower,
        bollinger_expanding=bollinger_expanding,
        volume_ratio=volume_ratio,
        setup="Bearish breakout",
        setup_direction=setup_direction,
        entry_trigger=None,
        stop_loss=None,
        setup_triggered=False,
        market_state=market_state,
        always_in_direction=always_in_direction,
        setup_grade=setup_grade,
    )


class AlBrooksMomentumFilterTests(unittest.TestCase):
    def test_candidate_passes_at_itm_and_volume_thresholds(self):
        index_frame = frame(close=25000.0)
        option_frame = frame(close=200.0, bollinger_middle=190.0)

        self.assertTrue(qualifies_big_move_candidate(
            index_frame,
            option_frame,
            "PE",
            25200.0,
        ))
        self.assertTrue(qualifies_big_move_candidate(
            replace(index_frame, always_in_direction="bullish"),
            option_frame,
            "CE",
            24800.0,
        ))
        self.assertFalse(qualifies_big_move_candidate(
            replace(index_frame, always_in_direction="bullish"),
            option_frame,
            "CE",
            25301.0,
        ))

    def test_candidate_fails_when_any_momentum_requirement_is_missing(self):
        index_frame = frame(close=25000.0)
        option_frame = frame(close=200.0, bollinger_middle=190.0)

        self.assertFalse(qualifies_big_move_candidate(
            index_frame,
            option_frame,
            "PE",
            25301.0,
        ))
        self.assertFalse(qualifies_big_move_candidate(
            index_frame,
            replace(option_frame, volume_ratio=1.49),
            "PE",
            25200.0,
        ))
        self.assertFalse(qualifies_big_move_candidate(
            index_frame,
            replace(option_frame, macd_histogram=0.0),
            "PE",
            25200.0,
        ))
        self.assertFalse(qualifies_big_move_candidate(
            index_frame,
            replace(option_frame, bollinger_expanding=False),
            "PE",
            25200.0,
        ))
        self.assertFalse(qualifies_big_move_candidate(
            replace(index_frame, always_in_direction="bullish"),
            option_frame,
            "PE",
            25200.0,
        ))

    def test_selector_keeps_highest_volume_contract_per_directional_minute(self):
        candidates = [
            {
                "trigger_timestamp": "2026-11-23 10:00:00",
                "index": "NIFTY",
                "option_type": "CE",
                "symbol": "NIFTY_CE_B",
                "relative_volume": "2.5",
            },
            {
                "trigger_timestamp": "2026-11-23 10:00:00",
                "index": "NIFTY",
                "option_type": "CE",
                "symbol": "NIFTY_CE_A",
                "relative_volume": "2.5",
            },
            {
                "trigger_timestamp": "2026-11-23 10:00:00",
                "index": "NIFTY",
                "option_type": "PE",
                "symbol": "NIFTY_PE",
                "relative_volume": "1.8",
            },
            {
                "trigger_timestamp": "2026-11-23 10:01:00",
                "index": "NIFTY",
                "option_type": "CE",
                "symbol": "NIFTY_CE_NEXT",
                "relative_volume": "1.7",
            },
        ]

        result = select_one_candidate_per_directional_minute(candidates)

        self.assertEqual(
            [row["symbol"] for row in result],
            ["NIFTY_CE_A", "NIFTY_PE", "NIFTY_CE_NEXT"],
        )


class AlBrooksExitRuleTests(unittest.TestCase):
    def test_t1_protection_exits_at_t1_on_a_later_pullback(self):
        outcome = resolve_outcome_t1_protect(
            datetime.fromisoformat("2026-11-25 10:00:00"),
            100.0,
            90.0,
            105.0,
            110.0,
            [
                {
                    "timestamp": "2026-11-25 10:01:00",
                    "high": "106",
                    "low": "99",
                    "close": "105",
                },
                {
                    "timestamp": "2026-11-25 10:02:00",
                    "high": "108",
                    "low": "104",
                    "close": "105",
                },
            ],
        )

        self.assertEqual(
            outcome,
            (
                "T1_PROTECT",
                5.0,
                True,
                False,
                datetime.fromisoformat("2026-11-25 10:02:00"),
            ),
        )

    def test_t2_remains_exit_if_reached_before_t1_protection(self):
        outcome = resolve_outcome_t1_protect(
            datetime.fromisoformat("2026-11-25 10:00:00"),
            100.0,
            90.0,
            105.0,
            110.0,
            [
                {
                    "timestamp": "2026-11-25 10:01:00",
                    "high": "111",
                    "low": "99",
                    "close": "110",
                }
            ],
        )

        self.assertEqual(
            outcome,
            (
                "T2",
                10.0,
                True,
                True,
                datetime.fromisoformat("2026-11-25 10:01:00"),
            ),
        )

    def test_initial_stop_precedes_t1_or_t2_if_both_touch_same_bar(self):
        outcome = resolve_outcome_t1_protect(
            datetime.fromisoformat("2026-11-25 10:00:00"),
            100.0,
            90.0,
            105.0,
            110.0,
            [
                {
                    "timestamp": "2026-11-25 10:01:00",
                    "high": "111",
                    "low": "89",
                    "close": "100",
                }
            ],
        )

        self.assertEqual(outcome[:4], ("STOP", -10.0, False, False))

    def test_t2_remains_profit_exit_after_five_minutes(self):
        outcome = resolve_outcome(
            datetime.fromisoformat("2026-11-25 10:00:00"),
            100.0,
            90.0,
            105.0,
            110.0,
            [
                {
                    "timestamp": "2026-11-25 10:02:00",
                    "high": "106",
                    "low": "99",
                    "close": "105",
                },
                {
                    "timestamp": "2026-11-25 10:07:00",
                    "high": "111",
                    "low": "104",
                    "close": "110",
                },
            ],
        )

        self.assertEqual(
            outcome,
            (
                "T2",
                10.0,
                True,
                True,
                datetime.fromisoformat("2026-11-25 10:07:00"),
            ),
        )

    def test_sl_remains_loss_exit_after_five_minutes(self):
        outcome = resolve_outcome(
            datetime.fromisoformat("2026-11-25 10:00:00"),
            100.0,
            90.0,
            105.0,
            110.0,
            [
                {
                    "timestamp": "2026-11-25 10:02:00",
                    "high": "106",
                    "low": "99",
                    "close": "105",
                },
                {
                    "timestamp": "2026-11-25 10:07:00",
                    "high": "101",
                    "low": "89",
                    "close": "90",
                },
            ],
        )

        self.assertEqual(outcome[:4], ("STOP", -10.0, True, False))
        self.assertEqual(
            outcome[4],
            datetime.fromisoformat("2026-11-25 10:07:00"),
        )

    def test_open_trade_closes_at_last_same_day_close_with_t1_as_marker(self):
        outcome = resolve_outcome(
            datetime.fromisoformat("2026-11-25 15:27:00"),
            100.0,
            90.0,
            105.0,
            110.0,
            [
                {
                    "timestamp": "2026-11-25 15:28:00",
                    "high": "106",
                    "low": "99",
                    "close": "104",
                },
                {
                    "timestamp": "2026-11-25 15:29:00",
                    "high": "108",
                    "low": "101",
                    "close": "107",
                },
            ],
        )

        self.assertEqual(
            outcome,
            (
                "SESSION_CLOSE",
                7.0,
                True,
                False,
                datetime.fromisoformat("2026-11-25 15:29:00"),
            ),
        )

    def test_stop_takes_precedence_if_stop_and_t2_touch_same_bar(self):
        outcome = resolve_outcome(
            datetime.fromisoformat("2026-11-25 10:00:00"),
            100.0,
            90.0,
            105.0,
            110.0,
            [
                {
                    "timestamp": "2026-11-25 10:01:00",
                    "high": "111",
                    "low": "89",
                    "close": "100",
                }
            ],
        )

        self.assertEqual(outcome[:4], ("STOP", -10.0, False, False))


if __name__ == "__main__":
    unittest.main()
