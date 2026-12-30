import unittest
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from adaptive_method import AdaptiveCandidate, AdaptiveExitTracker
from adaptive_paper import (
    AdaptivePaperScanner,
    DEFAULT_DAILY_LOSS_LIMIT_INR,
    PaperAdaptiveTrader,
    PaperSignal,
    _five_minute_option_relative_volume,
)
from adaptive_paper_monitor import (
    _build_argument_parser,
    _daily_loss_limit_for_run,
    _paper_trader_runs,
    _t1_protection_enabled,
    DEFAULT_PAPER_RV20_THRESHOLD,
)


class AdaptivePaperTests(unittest.TestCase):
    def test_active_five_minute_paper_defaults_match_older_ledger_setup(self):
        args = _build_argument_parser().parse_args(["--five-minute-volume"])

        self.assertEqual(DEFAULT_PAPER_RV20_THRESHOLD, 1.5)
        self.assertEqual(args.rv20_threshold, 1.5)
        self.assertEqual(args.lots, 1)
        self.assertFalse(_t1_protection_enabled(args))

        runs = _paper_trader_runs(
            compare_no_t1_protection=False,
            lots=args.lots,
            daily_loss_limit_inr=None,
            protect_at_t1=_t1_protection_enabled(args),
            events_file=Path("paper_events_20261202.csv"),
        )
        self.assertEqual(runs[0][1].lots, 1)
        self.assertFalse(runs[0][1].protect_at_t1)

    def test_active_comparison_runs_both_t1_variants_at_active_defaults(self):
        args = _build_argument_parser().parse_args([
            "--five-minute-volume",
            "--compare-no-t1-protection",
        ])
        runs = _paper_trader_runs(
            compare_no_t1_protection=args.compare_no_t1_protection,
            lots=args.lots,
            daily_loss_limit_inr=None,
            protect_at_t1=_t1_protection_enabled(args),
            events_file=Path("paper_events_20261202.csv"),
        )

        self.assertEqual(args.rv20_threshold, 1.5)
        self.assertEqual([run[1].lots for run in runs], [1, 1])
        self.assertEqual(
            [run[1].protect_at_t1 for run in runs],
            [True, False],
        )

    def test_paper_entry_time_filter_and_boundaries(self):
        candidate = AdaptiveCandidate(
            regime="trend_continuation",
            direction="bullish",
            setup="Bullish breakout",
            entry=100.0,
            stop=90.0,
            target_1=110.0,
            target_2=120.0,
            relative_volume=2.0,
        )

        for value, expected in (
            ("2026-12-03 09:29:00", True),
            ("2026-12-03 09:30:00", False),
            ("2026-12-03 10:29:00", False),
            ("2026-12-03 10:30:00", True),
            ("2026-12-03 14:44:00", True),
            ("2026-12-03 14:45:00", False),
        ):
            timestamp = datetime.fromisoformat(value)
            signal = PaperSignal(
                timestamp=timestamp,
                candidate=candidate,
                metadata={
                    "index": "NIFTY",
                    "symbol": "NIFTY_PAPER_CE",
                    "option_type": "CE",
                },
                option_bars=[{
                    "timestamp": timestamp.isoformat(sep=" "),
                    "high": "101",
                    "low": "99",
                    "close": "100",
                }],
                rank=(0.1, 2.0, -10.0),
            )
            trader = PaperAdaptiveTrader(
                lots=1,
                daily_loss_limit_inr=None,
            )

            self.assertEqual(trader.can_open(timestamp), expected)
            self.assertEqual(trader.open(signal), expected)
            if not expected:
                self.assertIn("new entries blocked", trader.last_skip_reason)

    def test_existing_position_uses_normal_exit_after_entry_cutoff(self):
        timestamp = datetime.fromisoformat("2026-12-03 14:44:00")
        candidate = AdaptiveCandidate(
            regime="trend_continuation",
            direction="bullish",
            setup="Bullish breakout",
            entry=100.0,
            stop=90.0,
            target_1=110.0,
            target_2=120.0,
            relative_volume=2.0,
        )
        signal = PaperSignal(
            timestamp=timestamp,
            candidate=candidate,
            metadata={
                "index": "NIFTY",
                "symbol": "NIFTY_PAPER_CE",
                "option_type": "CE",
            },
            option_bars=[{
                "timestamp": timestamp.isoformat(sep=" "),
                "high": "101",
                "low": "99",
                "close": "100",
            }],
            rank=(0.1, 2.0, -10.0),
        )
        trader = PaperAdaptiveTrader(
            lots=1,
            daily_loss_limit_inr=None,
        )

        self.assertTrue(trader.open(signal))
        trader.process_bar({
            "timestamp": "2026-12-03 14:45:00",
            "high": "100",
            "low": "90",
            "close": "90",
            "symbol": "NIFTY_PAPER_CE",
        })

        events = trader.drain_events()
        self.assertEqual(events[-1]["event"], "PAPER_SELL")
        self.assertEqual(events[-1]["exit_reason"], "STOP")
        self.assertEqual(events[-1]["timestamp"], "2026-12-03 14:45:00")

    def test_paired_paper_runs_have_independent_exit_rules_and_logs(self):
        runs = _paper_trader_runs(
            compare_no_t1_protection=True,
            lots=1,
            daily_loss_limit_inr=None,
            protect_at_t1=True,
            events_file=Path("paper_events_20261202.csv"),
        )

        self.assertEqual(
            [run[0] for run in runs],
            ["T1-protected", "No-T1-protection"],
        )
        self.assertTrue(runs[0][1].protect_at_t1)
        self.assertFalse(runs[1][1].protect_at_t1)
        self.assertEqual(runs[0][1].lots, 1)
        self.assertEqual(runs[1][1].lots, 1)
        self.assertNotEqual(runs[0][2], runs[1][2])
        self.assertEqual(
            runs[0][2].name,
            "paper_events_20261202_t1_protect.csv",
        )
        self.assertEqual(
            runs[1][2].name,
            "paper_events_20261202_no_t1_protect.csv",
        )

    def test_daily_loss_limit_is_disabled_only_for_opt_in_5m_mode(self):
        self.assertIsNone(_daily_loss_limit_for_run(
            five_minute_volume=True,
            no_daily_loss_limit=False,
        ))
        self.assertEqual(
            _daily_loss_limit_for_run(
                five_minute_volume=False,
                no_daily_loss_limit=False,
            ),
            DEFAULT_DAILY_LOSS_LIMIT_INR,
        )
        self.assertIsNone(_daily_loss_limit_for_run(
            five_minute_volume=False,
            no_daily_loss_limit=True,
        ))

    def test_5m_volume_uses_completed_bars_and_prior_twenty(self):
        start = datetime.fromisoformat("2026-11-26 09:15:00")
        bars = []
        for minute in range(106):
            timestamp = start + timedelta(minutes=minute)
            volume = 1.5 if 100 <= minute < 105 else 1.0
            bars.append({
                "timestamp": timestamp.isoformat(sep=" "),
                "open": "10",
                "high": "11",
                "low": "9",
                "close": "10",
                "volume": str(volume),
            })

        self.assertIsNone(
            _five_minute_option_relative_volume(
                bars,
                start + timedelta(minutes=104),
            )
        )
        self.assertAlmostEqual(
            _five_minute_option_relative_volume(
                bars,
                start + timedelta(minutes=105),
            ),
            1.5,
        )

    def test_5m_filter_rejects_low_volume_and_uses_5m_ratio(
        self,
    ):
        scanner = AdaptivePaperScanner(five_minute_volume_filter=True)
        timestamp = datetime.fromisoformat("2026-11-26 11:00:00")
        candidate = AdaptiveCandidate(
            regime="trend_continuation",
            direction="bullish",
            setup="Bullish breakout",
            entry=100.0,
            stop=90.0,
            target_1=110.0,
            target_2=120.0,
            relative_volume=2.0,
        )
        index_frame = SimpleNamespace(close=25000.0)
        option_frame = SimpleNamespace(volume_ratio=4.0)

        with patch(
            "adaptive_paper.build_adaptive_candidate",
            return_value=candidate,
        ):
            with patch(
                "adaptive_paper._five_minute_option_relative_volume",
                return_value=2.49,
            ):
                self.assertIsNone(scanner._build_candidate(
                    index_frame,
                    option_frame,
                    "CE",
                    25000.0,
                    [],
                    timestamp,
                ))
            with patch(
                "adaptive_paper._five_minute_option_relative_volume",
                return_value=2.5,
            ):
                filtered = scanner._build_candidate(
                    index_frame,
                    option_frame,
                    "CE",
                    25000.0,
                    [],
                    timestamp,
                )

        self.assertIsNotNone(filtered)
        self.assertEqual(filtered.relative_volume, 2.5)

    def test_5m_filter_accepts_configured_1_5_threshold(self):
        scanner = AdaptivePaperScanner(
            five_minute_volume_filter=True,
            relative_volume_threshold=1.5,
        )
        timestamp = datetime.fromisoformat("2026-11-26 11:00:00")
        candidate = AdaptiveCandidate(
            regime="trend_continuation",
            direction="bullish",
            setup="Bullish breakout",
            entry=100.0,
            stop=90.0,
            target_1=110.0,
            target_2=120.0,
            relative_volume=2.0,
        )
        index_frame = SimpleNamespace(close=25000.0)
        option_frame = SimpleNamespace(volume_ratio=4.0)

        with patch(
            "adaptive_paper.build_adaptive_candidate",
            return_value=candidate,
        ):
            with patch(
                "adaptive_paper._five_minute_option_relative_volume",
                return_value=1.49,
            ):
                self.assertIsNone(scanner._build_candidate(
                    index_frame,
                    option_frame,
                    "CE",
                    25000.0,
                    [],
                    timestamp,
                ))
            with patch(
                "adaptive_paper._five_minute_option_relative_volume",
                return_value=1.5,
            ):
                filtered = scanner._build_candidate(
                    index_frame,
                    option_frame,
                    "CE",
                    25000.0,
                    [],
                    timestamp,
                )

        self.assertIsNotNone(filtered)
        self.assertEqual(filtered.relative_volume, 1.5)

    def test_5m_relative_volume_threshold_must_be_positive(self):
        with self.assertRaises(ValueError):
            AdaptivePaperScanner(
                five_minute_volume_filter=True,
                relative_volume_threshold=0,
            )

    def test_default_scanner_keeps_existing_candidate_volume(self):
        scanner = AdaptivePaperScanner()
        timestamp = datetime.fromisoformat("2026-11-26 11:00:00")
        candidate = AdaptiveCandidate(
            regime="trend_continuation",
            direction="bullish",
            setup="Bullish breakout",
            entry=100.0,
            stop=90.0,
            target_1=110.0,
            target_2=120.0,
            relative_volume=2.0,
        )

        with patch(
            "adaptive_paper.build_adaptive_candidate",
            return_value=candidate,
        ):
            with patch(
                "adaptive_paper._five_minute_option_relative_volume",
                side_effect=AssertionError("filter must be disabled by default"),
            ):
                result = scanner._build_candidate(
                    SimpleNamespace(close=25000.0),
                    SimpleNamespace(volume_ratio=3.0),
                    "CE",
                    25000.0,
                    [],
                    timestamp,
                )

        self.assertIs(result, candidate)

    def test_paper_t1_protection_exits_at_t1_before_t2(self):
        timestamp = datetime.fromisoformat("2026-11-26 11:00:00")
        candidate = AdaptiveCandidate(
            regime="trend_continuation",
            direction="bullish",
            setup="Bullish breakout",
            entry=100.0,
            stop=90.0,
            target_1=110.0,
            target_2=120.0,
            relative_volume=2.0,
        )
        signal = PaperSignal(
            timestamp=timestamp,
            candidate=candidate,
            metadata={
                "index": "NIFTY",
                "symbol": "NIFTY_PAPER_CE",
                "option_type": "CE",
            },
            option_bars=[{
                "timestamp": timestamp.isoformat(sep=" "),
                "high": "101",
                "low": "99",
                "close": "100",
            }],
            rank=(0.1, 2.0, -10.0),
        )
        trader = PaperAdaptiveTrader(
            lots=2,
            daily_loss_limit_inr=None,
            protect_at_t1=True,
        )
        self.assertTrue(trader.open(signal))

        trader.process_bar({
            "timestamp": "2026-11-26 11:01:00",
            "high": "111",
            "low": "105",
            "close": "109",
            "symbol": "NIFTY_PAPER_CE",
        })
        trader.process_bar({
            "timestamp": "2026-11-26 11:02:00",
            "high": "115",
            "low": "109",
            "close": "112",
            "symbol": "NIFTY_PAPER_CE",
        })

        events = trader.drain_events()
        self.assertEqual(
            [event["event"] for event in events],
            ["PAPER_BUY", "TRAIL_STOP_RAISED", "PAPER_SELL"],
        )
        self.assertEqual(events[-1]["exit_reason"], "TRAIL_STOP")
        self.assertEqual(events[-1]["price"], "110.00")
        self.assertEqual(events[-1]["pnl_inr"], "1300.00")

    def test_paper_trade_uses_trigger_fill_and_trails_after_t2(self):
        timestamp = datetime.fromisoformat("2026-11-26 11:00:00")
        candidate = AdaptiveCandidate(
            regime="trend_continuation",
            direction="bullish",
            setup="Bullish breakout",
            entry=100.0,
            stop=90.0,
            target_1=110.0,
            target_2=120.0,
            relative_volume=2.0,
        )
        entry_bar = {
            "timestamp": "2026-11-26 11:00:00",
            "high": "101",
            "low": "99",
            "close": "100",
        }
        signal = PaperSignal(
            timestamp=timestamp,
            candidate=candidate,
            metadata={
                "index": "NIFTY",
                "symbol": "NIFTY_PAPER_CE",
                "expiry": "2026-11-26",
                "option_type": "CE",
                "strike": "25000",
            },
            option_bars=[entry_bar],
            rank=(0.1, 2.0, -10.0),
        )
        trader = PaperAdaptiveTrader(lots=2, daily_loss_limit_inr=2000)

        self.assertTrue(trader.open(signal))
        self.assertFalse(trader.open(signal))

        for bar in [
            {
                "timestamp": "2026-11-26 11:01:00",
                "high": "121",
                "low": "119",
                "close": "120",
                "symbol": "NIFTY_PAPER_CE",
            },
            {
                "timestamp": "2026-11-26 11:02:00",
                "high": "125",
                "low": "116",
                "close": "123",
                "symbol": "NIFTY_PAPER_CE",
            },
            {
                "timestamp": "2026-11-26 11:03:00",
                "high": "128",
                "low": "118",
                "close": "126",
                "symbol": "NIFTY_PAPER_CE",
            },
            {
                "timestamp": "2026-11-26 11:04:00",
                "high": "122",
                "low": "115",
                "close": "117",
                "symbol": "NIFTY_PAPER_CE",
            },
        ]:
            trader.process_bar(bar)

        events = trader.drain_events()
        self.assertEqual(
            [event["event"] for event in events],
            [
                "PAPER_BUY",
                "TRAIL_STOP_RAISED",
                "TRAIL_STOP_RAISED",
                "PAPER_SELL",
            ],
        )
        self.assertEqual(events[0]["price"], "100.00")
        self.assertEqual(events[-1]["exit_reason"], "TRAIL_STOP")
        self.assertEqual(events[-1]["price"], "116.00")
        self.assertEqual(events[-1]["points_captured"], "16.00")
        self.assertEqual(events[-1]["pnl_inr"], "2080.00")
        self.assertIsNone(trader.position)
        self.assertFalse(trader.can_open(timestamp.replace(minute=4)))
        self.assertTrue(trader.can_open(timestamp.replace(minute=5)))

    def test_paper_mode_rejects_lot_size_above_configured_cap(self):
        with self.assertRaises(ValueError):
            PaperAdaptiveTrader(lots=3)

    def test_paper_entry_is_rejected_when_stop_risk_exceeds_daily_budget(self):
        timestamp = datetime.fromisoformat("2026-11-26 11:00:00")
        candidate = AdaptiveCandidate(
            regime="trend_continuation",
            direction="bullish",
            setup="Bullish breakout",
            entry=100.0,
            stop=92.0,
            target_1=108.0,
            target_2=116.0,
            relative_volume=2.0,
        )
        signal = PaperSignal(
            timestamp=timestamp,
            candidate=candidate,
            metadata={
                "index": "NIFTY",
                "symbol": "NIFTY_PAPER_CE",
                "option_type": "CE",
            },
            option_bars=[],
            rank=(0.1, 2.0, -10.0),
        )
        trader = PaperAdaptiveTrader(lots=2)

        self.assertFalse(trader.open(signal))
        self.assertIsNone(trader.position)
        self.assertIn("1040.00", trader.last_skip_reason)
        self.assertIn("1000.00", trader.last_skip_reason)

    def test_no_daily_limit_allows_trade_risk_and_does_not_halt(self):
        timestamp = datetime.fromisoformat("2026-11-26 11:00:00")
        candidate = AdaptiveCandidate(
            regime="trend_continuation",
            direction="bullish",
            setup="Bullish breakout",
            entry=100.0,
            stop=92.0,
            target_1=108.0,
            target_2=116.0,
            relative_volume=2.0,
        )
        signal = PaperSignal(
            timestamp=timestamp,
            candidate=candidate,
            metadata={
                "index": "NIFTY",
                "symbol": "NIFTY_PAPER_CE",
                "option_type": "CE",
            },
            option_bars=[{
                "timestamp": timestamp.isoformat(sep=" "),
                "high": "100",
                "low": "99",
                "close": "100",
            }],
            rank=(0.1, 2.0, -10.0),
        )
        trader = PaperAdaptiveTrader(
            lots=2,
            daily_loss_limit_inr=None,
        )

        self.assertTrue(trader.open(signal))
        trader.process_bar({
            "timestamp": "2026-11-26 11:01:00",
            "high": "100",
            "low": "92",
            "close": "92",
            "symbol": "NIFTY_PAPER_CE",
        })

        self.assertAlmostEqual(trader.daily_realized_pnl_inr, -1040.0)
        self.assertFalse(trader.daily_halted)
        self.assertTrue(trader.can_open(timestamp.replace(minute=2)))

    def test_daily_loss_limit_halts_new_entries(self):
        timestamp = datetime.fromisoformat("2026-11-26 11:00:00")
        risk = 1000 / (2 * 65)
        candidate = AdaptiveCandidate(
            regime="trend_continuation",
            direction="bullish",
            setup="Bullish breakout",
            entry=100.0,
            stop=100.0 - risk,
            target_1=100.0 + risk,
            target_2=100.0 + 2 * risk,
            relative_volume=2.0,
        )

        def make_signal(at: datetime) -> PaperSignal:
            return PaperSignal(
                timestamp=at,
                candidate=candidate,
                metadata={
                    "index": "NIFTY",
                    "symbol": "NIFTY_PAPER_CE",
                    "option_type": "CE",
                },
                option_bars=[{
                    "timestamp": at.isoformat(sep=" "),
                    "high": "100",
                    "low": "99",
                    "close": "100",
                }],
                rank=(0.1, 2.0, -10.0),
            )

        trader = PaperAdaptiveTrader(lots=2)
        self.assertTrue(trader.open(make_signal(timestamp)))
        trader.process_bar({
            "timestamp": "2026-11-26 11:01:00",
            "high": "100",
            "low": str(candidate.stop),
            "close": str(candidate.stop),
            "symbol": "NIFTY_PAPER_CE",
        })

        self.assertAlmostEqual(trader.daily_realized_pnl_inr, -1000.0)
        self.assertTrue(trader.daily_halted)
        self.assertFalse(trader.can_open(timestamp.replace(minute=2)))
        self.assertFalse(trader.open(make_signal(timestamp.replace(minute=2))))

    def test_exit_tracker_supports_incremental_bars(self):
        timestamp = datetime.fromisoformat("2026-11-26 10:00:00")
        tracker = AdaptiveExitTracker(
            timestamp,
            100.0,
            90.0,
            110.0,
            120.0,
            initial_bars=[{
                "timestamp": "2026-11-26 10:00:00",
                "high": "101",
                "low": "99",
                "close": "100",
            }],
        )

        outcome = None
        for bar in [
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
        ]:
            outcome = tracker.update(bar)
            if outcome is not None:
                break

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


if __name__ == "__main__":
    unittest.main()
