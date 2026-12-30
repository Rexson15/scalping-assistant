import unittest
from datetime import date, datetime, timedelta
from types import SimpleNamespace

import newking_v3_research as research


def option_bar(timestamp, *, symbol, side, strike, expiry, lot_size=75):
    return {
        "timestamp": timestamp.isoformat(sep=" "),
        "open": "50",
        "high": "52",
        "low": "49",
        "close": "51",
        "volume": "100",
        "partial": "0",
        "symbol": symbol,
        "option_type": side,
        "strike": str(strike),
        "expiry": expiry.isoformat(),
        "lot_size": str(lot_size),
    }


def trend_feature(*, low, high, open_price, close, ema21=99.0):
    return {
        "open": open_price,
        "high": high,
        "low": low,
        "close": close,
        "ema9": 100.0,
        "ema21": ema21,
        "ema9_prior": 99.9,
        "atr14": 1.0,
        "close_position": (close - low) / (high - low),
        "internal_swing_low": 98.0,
        "internal_swing_high": 102.0,
        "bb_compressed": False,
        "adx14": 25.0,
        "plus_di": 30.0,
        "minus_di": 10.0,
        "supertrend_5m_direction": 1,
    }


class NewkingV3ResearchTests(unittest.TestCase):
    def test_entry_window_includes_boundaries_only(self):
        self.assertTrue(research._entry_time_allowed(datetime(2026, 11, 5, 10, 0)))
        self.assertTrue(research._entry_time_allowed(datetime(2026, 11, 5, 14, 30)))
        self.assertFalse(research._entry_time_allowed(datetime(2026, 11, 5, 9, 59)))
        self.assertFalse(research._entry_time_allowed(datetime(2026, 11, 5, 14, 31)))

    def test_ce_and_pe_moneyness_choose_correct_strike_direction(self):
        day = date(2026, 11, 5)
        expiry = date(2026, 11, 26)
        stamp = datetime(2026, 11, 5, 10, 0)
        chain = []
        series = {}
        times = {}
        for side in ("CE", "PE"):
            for strike in (22000, 22050, 22100):
                symbol = f"NIFTY26NOV{strike}{side}"
                rows = [
                    option_bar(
                        stamp + timedelta(minutes=offset),
                        symbol=symbol,
                        side=side,
                        strike=strike,
                        expiry=expiry,
                    )
                    for offset in (0, 1)
                ]
                chain.append(rows[0])
                series["NIFTY", symbol, day] = rows
                times["NIFTY", symbol, day] = [
                    stamp, stamp + timedelta(minutes=1),
                ]
        data = SimpleNamespace(options_by_time={
            ("NIFTY", side, stamp.strftime("%Y-%m-%d %H:%M:%S")): [
                row for row in chain if row["option_type"] == side
            ]
            for side in ("CE", "PE")
        })

        for side, moneyness, expected_strike in (
            ("CE", "one_step_ITM", 22000),
            ("CE", "one_step_OTM", 22100),
            ("PE", "one_step_ITM", 22100),
            ("PE", "one_step_OTM", 22000),
        ):
            selected, error = research._select_contract(
                data,
                series,
                times,
                {},
                index="NIFTY",
                side=side,
                session_date=day,
                signal_time=stamp,
                spot_close=22050,
                moneyness=moneyness,
            )
            self.assertEqual(error, "")
            self.assertIsNotNone(selected)
            self.assertEqual(selected["strike"], expected_strike)

    def test_missing_next_option_candle_is_rejected(self):
        day = date(2026, 11, 5)
        expiry = date(2026, 11, 26)
        stamp = datetime(2026, 11, 5, 10, 0)
        quote = option_bar(
            stamp,
            symbol="NIFTY26NOV22050CE",
            side="CE",
            strike=22050,
            expiry=expiry,
        )
        data = SimpleNamespace(options_by_time={
            ("NIFTY", "CE", stamp.strftime("%Y-%m-%d %H:%M:%S")): [quote],
        })
        selected, error = research._select_contract(
            data,
            {("NIFTY", quote["symbol"], day): [quote]},
            {("NIFTY", quote["symbol"], day): [stamp]},
            {},
            index="NIFTY",
            side="CE",
            session_date=day,
            signal_time=stamp,
            spot_close=22050,
            moneyness="ATM",
        )
        self.assertIsNone(selected)
        self.assertEqual(error, "missing_next_option_entry_candle")

    def test_stop_wins_when_stop_and_target_touch_same_bar(self):
        self.assertEqual(
            research._bar_exit_reason(
                "CE", high=105, low=95, stop=97, target=103,
            ),
            "STOP_LOSS",
        )
        self.assertEqual(
            research._bar_exit_reason(
                "PE", high=105, low=95, stop=103, target=97,
            ),
            "STOP_LOSS",
        )

    def test_trade_mfe_excludes_exit_candle_after_next_open_fill(self):
        entry = datetime(2026, 11, 5, 10, 0)
        exit_time = entry + timedelta(minutes=1)
        rows = [
            option_bar(
                entry,
                symbol="NIFTY26NOV22050CE",
                side="CE",
                strike=22050,
                expiry=date(2026, 11, 26),
            ),
            option_bar(
                exit_time,
                symbol="NIFTY26NOV22050CE",
                side="CE",
                strike=22050,
                expiry=date(2026, 11, 26),
            ),
        ]
        rows[1]["high"] = "500"
        held = research._option_bars_held_until_exit(
            rows, [entry, exit_time], entry, exit_time,
        )
        self.assertEqual(len(held), 1)
        self.assertEqual(held[0]["timestamp"], entry.isoformat(sep=" "))

    def test_first_pullback_requires_confirmation_after_rejection(self):
        features = [
            trend_feature(low=100.5, high=101.2, open_price=100.6, close=101.0),
            trend_feature(low=99.9, high=100.5, open_price=100.1, close=100.4),
            trend_feature(low=100.0, high=100.6, open_price=100.2, close=100.5),
            trend_feature(low=100.1, high=100.8, open_price=100.3, close=100.6),
        ]
        signals = research._first_pullback_signals(
            features, use_5m_supertrend=True,
        )
        self.assertEqual(signals, {3: ("CE", 98.0)})

    def test_constant_groups_have_no_two_proportion_p_value(self):
        self.assertIsNone(research._two_proportion_p([True, True], [True, True]))
        self.assertIsNone(research._two_proportion_p([], [True, False]))

    def test_event_dedup_extends_through_chained_overlapping_windows(self):
        rows = [
            {
                "event_10pct_5m": True,
                "signal_timestamp": f"2026-11-05 10:{minute:02d}:00",
                "index": "NIFTY",
                "side": "CE",
                "session_date": "2026-11-05",
                "option_symbol": "NIFTY26NOV22050CE",
            }
            for minute in (0, 10, 20)
        ]
        deduplicated = research._deduplicate_events(
            rows,
            "10pct_5m",
            15,
            ("index", "side", "session_date", "option_symbol"),
        )
        self.assertEqual(len(deduplicated), 1)
        self.assertEqual(deduplicated[0]["deduplicated_cluster_size"], 3)


if __name__ == "__main__":
    unittest.main()
