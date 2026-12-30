import unittest
from dataclasses import replace
from datetime import date, datetime, time, timedelta

from hilega_milega import (
    HMConfig,
    HMFrame,
    HilegaMilegaScanner,
    HilegaPaperTrader,
    HMCandidate,
    HMSignal,
    _candidate_rules,
    _pivots_for_sessions,
    _volume_lines,
    _ema,
    _sma,
    _bollinger,
    resample_fixed_grid,
    weighted_moving_average,
    wilder_rsi,
)


class HilegaMilegaTests(unittest.TestCase):
    @staticmethod
    def row(timestamp, close, *, volume=0, option_type="INDEX", token="1",
            index="NIFTY", expiry="", strike="", symbol="NIFTY", partial="0"):
        return {
            "timestamp": timestamp.isoformat(sep=" "),
            "instrument_token": token,
            "index": index,
            "symbol": symbol,
            "expiry": expiry,
            "strike": str(strike),
            "option_type": option_type,
            "is_future": "1" if option_type == "FUTURE" else "0",
            "open": str(close),
            "high": str(close + 1),
            "low": str(close - 1),
            "close": str(close),
            "volume": str(volume),
            "partial": partial,
        }

    def test_indicator_values_match_hand_computed_fixture(self):
        self.assertEqual(wilder_rsi([1, 2, 3, 2, 3], 2), [None, None, 100, 50, 75])
        self.assertAlmostEqual(weighted_moving_average([1, 2, 3], 3)[-1], 14 / 6)
        self.assertEqual(_ema([1, 2, 3], 3), [1, 1.5, 2.25])
        self.assertEqual(_sma([1, 2, 3], 2), [None, 1.5, 2.5])
        middle, upper, lower = _bollinger([1, 2, 3], 2, 1)[-1]
        self.assertEqual((middle, upper, lower), (2.5, 3.0, 2.0))

    def test_vwap_and_previous_session_pivots_match_hand_fixture(self):
        futures = [
            self.row(datetime(2026, 11, 23, 9, 15), 10, volume=2,
                     option_type="FUTURE", token="future", expiry="2026-11-26"),
            self.row(datetime(2026, 11, 23, 9, 16), 20, volume=4,
                     option_type="FUTURE", token="future", expiry="2026-11-26"),
        ]
        vwap, avwap = _volume_lines(
            futures,
            [],
            datetime(2026, 11, 23, 9, 17),
            HMConfig(),
        )
        self.assertAlmostEqual(vwap, 100 / 6)
        self.assertEqual(vwap, avwap)

        prior = [
            self.row(datetime(2026, 11, 20, 9, 15), 100),
            {
                **self.row(datetime(2026, 11, 20, 9, 16), 110),
                "high": "120",
                "low": "90",
            },
        ]
        target_date = date(2026, 11, 23)
        pivots = _pivots_for_sessions(prior, [target_date])[target_date]
        self.assertAlmostEqual(pivots["P"], (120 + 90 + 110) / 3)
        self.assertEqual(pivots["BC"], 105)
        self.assertAlmostEqual(pivots["TC"], (2 * ((120 + 90 + 110) / 3)) - 105)
        self.assertAlmostEqual(pivots["R1"], 2 * pivots["P"] - 90)
        self.assertAlmostEqual(pivots["S1"], 2 * pivots["P"] - 120)
        self.assertAlmostEqual(pivots["R2"], pivots["P"] + 30)
        self.assertAlmostEqual(pivots["S2"], pivots["P"] - 30)

    def test_fixed_grid_75m_125m_keeps_missing_minutes_and_waits_for_close(self):
        start = datetime(2026, 11, 20, 9, 15)
        rows = [
            self.row(start + timedelta(minutes=minute), 100 + minute)
            for minute in range(130)
            if minute != 10
        ]
        at_75m = resample_fixed_grid(
            rows, 75, datetime(2026, 11, 20, 10, 30)
        )
        self.assertEqual(at_75m[0]["timestamp"], datetime(2026, 11, 20, 10, 30))
        self.assertEqual(at_75m[0]["bars_present"], 74)
        self.assertEqual(at_75m[0]["bars_expected"], 75)
        self.assertEqual(
            resample_fixed_grid(rows, 75, datetime(2026, 11, 20, 10, 29)),
            [],
        )
        at_125m = resample_fixed_grid(
            rows, 125, datetime(2026, 11, 20, 11, 20)
        )
        self.assertEqual(at_125m[0]["timestamp"], datetime(2026, 11, 20, 11, 20))
        self.assertEqual(at_125m[0]["bars_present"], 124)

    @staticmethod
    def frame(**overrides):
        base = HMFrame(
            timestamp=datetime(2026, 11, 20, 12, 45),
            open=100,
            high=102,
            low=99,
            close=101,
            rsi=55,
            wma=50,
            ema=52,
            gap=5,
            sma5=100,
            sma20=99,
            atr=2,
            bb_upper=110,
            bb_middle=100,
            bb_lower=90,
            bb_width_percentile=10,
            vwap=99,
            avwap=98,
            pivots={},
            gap_increasing=False,
            gap_decreasing=False,
            gap_widening_up=False,
            gap_widening_down=False,
            parallel=False,
            rsi_wma_parallel=False,
            parallel_up_cross=False,
            parallel_down_cross=False,
            steep_rsi_drop=False,
            steep_rsi_rise=False,
            close_crossed_sma5_up=False,
            close_crossed_sma5_down=False,
            rsi_crossed_50_up=False,
            rsi_crossed_50_down=False,
            flat=False,
            narrow=False,
            previous_flat=False,
            previous_flat_high=None,
            previous_flat_low=None,
            three_higher_closes=False,
            three_lower_closes=False,
            open_low=False,
            open_high=False,
            lower_band_touch=False,
            upper_band_touch=False,
            lower_band_touches_recent=0,
            upper_band_touches_recent=0,
            htf_state="bullish",
            htf_flat_bullish=False,
            htf_flat_bearish=False,
            hourly_state="bullish",
            rsi_slope=0,
            wma_slope=0,
        )
        return replace(base, **overrides)

    @staticmethod
    def previous_frame(**overrides):
        values = {
            "timestamp": datetime(2026, 11, 20, 12, 35),
            "open": 100,
            "high": 102,
            "low": 98,
            "close": 100,
            "bb_upper": 110,
            "bb_lower": 90,
        }
        values.update(overrides)
        return HilegaMilegaTests.frame(**values)

    def rule_fixture(self, rule):
        frame = self.frame()
        history = [self.previous_frame(), frame]
        timeframe = "10m"
        if rule == "TREND_LONG":
            frame = replace(
                frame,
                gap=5,
                gap_increasing=True,
                close_crossed_sma5_up=True,
            )
        elif rule == "DIP_BUY":
            frame = replace(
                frame,
                htf_flat_bullish=True,
                low=99.1,
                open=100,
            )
        elif rule == "FLAT_BREAKOUT_LONG":
            frame = replace(
                frame,
                previous_flat=True,
                previous_flat_high=100.5,
                narrow=True,
                close=101,
                wma=51,
                gap=4,
            )
        elif rule == "SHORT_AT_SMA20":
            frame = replace(
                frame,
                open=101,
                high=101,
                close=99,
                rsi=45,
                wma=48,
                gap=-3,
                rsi_wma_parallel=True,
                htf_state="bearish",
            )
        elif rule == "BAND_BLAST_LONG":
            frame = replace(
                frame,
                high=112,
                bb_upper=110,
                upper_band_touch=True,
                gap_widening_up=True,
                three_higher_closes=True,
            )
        elif rule == "OPEN_LOW_LONG":
            frame = replace(frame, open_low=True)
        elif rule == "BB_TRAP_LONG":
            history = [
                self.previous_frame(low=89, bb_lower=90),
                frame,
            ]
        elif rule == "UD_JAA":
            previous = [
                self.frame(
                    timestamp=datetime(2026, 11, 20, 12, minute),
                    high=102,
                    low=99,
                    close=101,
                    vwap=99,
                    atr=2,
                )
                for minute in (5, 15, 25, 35)
            ]
            frame = replace(
                frame,
                high=112,
                upper_band_touches_recent=2,
                three_higher_closes=True,
                vwap=99,
            )
            history = previous + [frame]
        if history[-1].timestamp != frame.timestamp or history[-1] != frame:
            history = history[:-1] + [frame]
        return history, frame, timeframe

    def test_rules_have_positive_negative_and_filter_blocked_fixtures(self):
        rules = (
            "TREND_LONG",
            "DIP_BUY",
            "FLAT_BREAKOUT_LONG",
            "SHORT_AT_SMA20",
            "BAND_BLAST_LONG",
            "OPEN_LOW_LONG",
            "BB_TRAP_LONG",
            "UD_JAA",
        )
        config = HMConfig(underlying_volume_source="none")
        for rule in rules:
            with self.subTest(rule=rule):
                history, frame, timeframe = self.rule_fixture(rule)
                candidates = _candidate_rules(history, timeframe, config)
                self.assertIn(rule, {candidate[0] for candidate in candidates})

                negative_history = [
                    self.previous_frame(),
                    self.frame(
                        timestamp=frame.timestamp,
                        rsi=55,
                        wma=50,
                        ema=52,
                        gap=0,
                        close=101,
                    ),
                ]
                self.assertNotIn(
                    rule,
                    {
                        candidate[0]
                        for candidate in _candidate_rules(
                            negative_history, timeframe, config
                        )
                    },
                )

                opposite_state = (
                    "bearish" if frame.htf_state == "bullish" else "bullish"
                )
                blocked_frame = replace(frame, htf_state=opposite_state)
                reason = HilegaMilegaScanner(config)._filters(
                    blocked_frame,
                    "bullish" if frame.htf_state == "bullish" else "bearish",
                    self.frame(),
                    config,
                )
                self.assertIsNotNone(reason)

    def test_scan_is_invariant_to_future_bars(self):
        first_date = date(2026, 10, 1)
        days = []
        current_date = first_date
        while len(days) < 15:
            if current_date.weekday() < 5:
                days.append(current_date)
            current_date += timedelta(days=1)

        prior_rows = []
        token = "spot"
        for day in days:
            start = datetime.combine(day, time(9, 15))
            for minute in range(375):
                close = 25000 + minute * 0.1
                prior_rows.append(
                    self.row(
                        start + timedelta(minutes=minute),
                        close,
                        token=token,
                        index="NIFTY",
                        symbol="NIFTY",
                    )
                )
        current_day = date(2026, 10, 26)
        start = datetime.combine(current_day, time(9, 15))
        current_rows = [
            self.row(
                start + timedelta(minutes=minute),
                25200 + minute * 0.1,
                token=token,
                index="NIFTY",
                symbol="NIFTY",
            )
            for minute in range(100)
        ]
        as_of = datetime(2026, 10, 26, 10, 55)
        future_rows = [
            self.row(
                datetime(2026, 10, 26, 11, 0),
                30000,
                token=token,
                index="NIFTY",
                symbol="NIFTY",
            )
        ]
        config = HMConfig(underlying_volume_source="none")
        first = HilegaMilegaScanner(config)
        second = HilegaMilegaScanner(config)
        first.seed(prior_rows, as_of=start)
        second.seed(prior_rows, as_of=start)
        first_signal = first.scan(as_of, current_rows)
        second_signal = second.scan(as_of, current_rows + future_rows)
        self.assertEqual(first_signal, second_signal)
        self.assertEqual(
            first.latest_frames[("NIFTY", "10m")],
            second.latest_frames[("NIFTY", "10m")],
        )

    def test_momentum_and_hourly_switches_change_and_log_behavior(self):
        frame = self.frame(rsi=52, ema=53, close=101)
        standard = HilegaPaperTrader(
            HMConfig(momentum_decay_rule="rsi_below_ema3")
        )
        literal = HilegaPaperTrader(HMConfig(momentum_decay_rule="literal"))
        self.assertEqual(
            standard._underlying_exit_reason(frame, None, "bullish"),
            "MOMENTUM_DECAY",
        )
        self.assertIsNone(
            literal._underlying_exit_reason(frame, None, "bullish")
        )

        htf_bearish = self.frame(htf_state="bearish")
        hourly_bullish = self.frame(rsi=60, wma=55)
        consistent = HilegaMilegaScanner(
            HMConfig(hourly_bias_rule="consistent")
        )._filters(htf_bearish, "bearish", hourly_bullish, HMConfig())
        literal = HilegaMilegaScanner(
            HMConfig(hourly_bias_rule="literal")
        )._filters(
            htf_bearish,
            "bearish",
            hourly_bullish,
            HMConfig(hourly_bias_rule="literal"),
        )
        self.assertIsNotNone(consistent)
        self.assertIsNone(literal)

        event_trader = HilegaPaperTrader(
            HMConfig(momentum_decay_rule="literal", hourly_bias_rule="literal")
        )
        event_trader.record_suppression({
            "timestamp": "2026-11-20 12:45:00",
            "index": "NIFTY",
            "rule_code": "TREND_SHORT",
            "reason": "literal hourly bias",
        })
        event = event_trader.drain_events()[0]
        self.assertEqual(event["momentum_rule"], "literal")
        self.assertEqual(event["hourly_rule"], "literal")

    def test_pdf_exit_profile_has_no_fixed_target_and_logs_net_pnl_field(self):
        signal_time = datetime(2026, 11, 20, 11, 0)
        symbol = "NIFTY26DEC25000CE"
        option_bars = tuple(
            {
                **self.row(
                    signal_time - timedelta(minutes=20 - index),
                    100 + index * 0.2,
                    option_type="CE",
                    token="option",
                    symbol=symbol,
                    expiry="2026-12-03",
                    strike=25000,
                ),
                "high": str(101 + index * 0.2),
                "low": str(99 + index * 0.2),
            }
            for index in range(20)
        )
        candidate = HMCandidate(
            index="NIFTY",
            timeframe="10m",
            timestamp=signal_time,
            direction="bullish",
            rule_code="TREND_LONG",
            close=25000,
            underlying_stop=None,
            target_level=None,
            tags=(),
            frame=self.frame(timestamp=signal_time),
            htf_state="bullish",
            filters_passed="HTF=PASS",
            signal_strength=1,
        )
        signal = HMSignal(
            **candidate.__dict__,
            option_symbol=symbol,
            option_type="CE",
            expiry="2026-12-03",
            strike=25000,
            option_bar=option_bars[-1],
            option_bars=option_bars,
        )
        pdf_trader = HilegaPaperTrader(HMConfig(exit_profile="strict_sma5"))
        fixed_trader = HilegaPaperTrader(HMConfig(exit_profile="fixed_2r"))

        self.assertTrue(pdf_trader.open(signal))
        self.assertTrue(fixed_trader.open(signal))
        self.assertIsNone(pdf_trader.position["target"])
        self.assertGreater(fixed_trader.position["target"], fixed_trader.position["entry"])
        self.assertEqual(fixed_trader._slippage_for_index("NIFTY"), 0.05)
        self.assertEqual(fixed_trader._slippage_for_index("SENSEX"), 0.1)
        self.assertIn("net_pnl_inr", fixed_trader.EVENT_FIELDS)
        self.assertNotIn("pnl_inr", fixed_trader.EVENT_FIELDS)

        blocked_time = datetime(2026, 11, 20, 10, 0)
        shadow_bars = tuple(
            {
                **bar,
                "timestamp": (
                    blocked_time - timedelta(minutes=20 - index)
                ).isoformat(sep=" "),
            }
            for index, bar in enumerate(option_bars)
        )
        shadow_signal = replace(
            signal,
            timestamp=blocked_time,
            frame=self.frame(timestamp=blocked_time),
            option_bar=shadow_bars[-1],
            option_bars=shadow_bars,
        )
        entry_filter_trader = HilegaPaperTrader(HMConfig())
        self.assertFalse(entry_filter_trader.open(shadow_signal))
        shadow_trader = HilegaPaperTrader(HMConfig())
        self.assertTrue(shadow_trader.open(
            shadow_signal,
            shadow=True,
            shadow_reason="existing paper entry-time filter blocked entry",
        ))
        shadow_buy = shadow_trader.drain_events()[0]
        self.assertEqual(shadow_buy["event"], "SHADOW_BUY")
        self.assertEqual(
            shadow_buy["shadow_reason"],
            "existing paper entry-time filter blocked entry",
        )


if __name__ == "__main__":
    unittest.main()
