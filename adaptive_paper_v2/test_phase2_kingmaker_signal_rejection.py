import sys
import unittest
from datetime import date, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import phase2_kingmaker_signal_rejection as audit
from kingmaker_strategy import IndicatorBar


class KingmakerSignalRejectionTests(unittest.TestCase):
    def setUp(self):
        self.parent = {"rsi_upper": 55.0, "rsi_lower": 45.0}
        self.indicator = IndicatorBar(
            timestamp=datetime(2026, 11, 5, 10, 0),
            open=109.0,
            high=111.0,
            low=108.0,
            close=110.0,
            supertrend=100.0,
            supertrend_direction=1,
            rsi=60.0,
            bollinger_upper=105.0,
            bollinger_lower=95.0,
        )
        self.pivot = (108.0, 90.0, date(2026, 11, 4))

    def test_all_five_conditions_pass_for_bullish_breakout(self):
        values = audit._conditions_for_side(
            indicator=self.indicator,
            feature={"adx14": 30.0},
            pivot=self.pivot,
            parent=self.parent,
            side="CE",
        )

        self.assertEqual(list(values), list(audit.CONDITIONS))
        self.assertTrue(all(values.values()))

    def test_adx_is_the_sole_blocker_when_other_four_pass(self):
        values = audit._conditions_for_side(
            indicator=self.indicator,
            feature={"adx14": 25.0},
            pivot=self.pivot,
            parent=self.parent,
            side="CE",
        )

        self.assertEqual(sum(values.values()), 4)
        self.assertEqual(
            [name for name, passed in values.items() if not passed],
            ["adx"],
        )

    def test_ablation_can_remove_missing_supertrend_value(self):
        indicator = IndicatorBar(
            timestamp=self.indicator.timestamp,
            open=self.indicator.open,
            high=self.indicator.high,
            low=self.indicator.low,
            close=self.indicator.close,
            supertrend=None,
            supertrend_direction=None,
            rsi=self.indicator.rsi,
            bollinger_upper=self.indicator.bollinger_upper,
            bollinger_lower=self.indicator.bollinger_lower,
        )
        entry_side = audit._entry_side_without("supertrend")

        self.assertEqual(
            entry_side(
                indicator,
                resistance_1=self.pivot[0],
                support_1=self.pivot[1],
                config=self.parent,
            ),
            "CE",
        )

    def test_30_minute_bucket_includes_1430_bar(self):
        self.assertEqual(
            audit._bucket_label(datetime(2026, 12, 1, 10, 0)),
            "10:00-10:30",
        )
        self.assertEqual(
            audit._bucket_label(datetime(2026, 12, 1, 14, 30)),
            "14:00-14:30",
        )


if __name__ == "__main__":
    unittest.main()
