import unittest
from datetime import datetime

from backtest_kingmaker import _select_option
from kingmaker_strategy import IndicatorBar


class KingmakerBacktestSelectionTests(unittest.TestCase):
    def test_selects_nearest_expiry_then_premium_closest_to_one_percent_spot(self):
        signal = IndicatorBar(
            timestamp=datetime.fromisoformat("2026-12-01 10:00:00"),
            open=20000,
            high=20020,
            low=19980,
            close=20000,
            supertrend=19900,
            supertrend_direction=1,
            rsi=75,
            bollinger_upper=19950,
            bollinger_lower=19850,
        )
        earlier_expiry = {
            "index": "NIFTY",
            "option_type": "CE",
            "timestamp": "2026-12-01 09:59:00",
            "expiry": "2026-12-03",
            "symbol": "NIFTY_NEAR_CE",
            "strike": "20100",
            "close": "205",
        }
        later_expiry = {
            **earlier_expiry,
            "expiry": "2026-12-10",
            "symbol": "NIFTY_LATER_CE",
            "close": "200",
        }
        option_fill = {
            **earlier_expiry,
            "timestamp": "2026-12-01 10:00:00",
            "open": "207",
        }

        selected = _select_option(
            index="NIFTY",
            side="CE",
            signal_bar=signal,
            options_by_time={
                (
                    "NIFTY",
                    "CE",
                    "2026-12-01 09:59:00",
                ): [earlier_expiry, later_expiry],
            },
            rows_by_symbol={
                ("NIFTY", "NIFTY_NEAR_CE"): [
                    earlier_expiry,
                    option_fill,
                ],
            },
        )

        self.assertIsNotNone(selected)
        if selected is None:
            return
        self.assertEqual(selected[0]["symbol"], "NIFTY_NEAR_CE")
        self.assertEqual(selected[1]["open"], "207")
        self.assertEqual(selected[2], 200.0)


if __name__ == "__main__":
    unittest.main()
