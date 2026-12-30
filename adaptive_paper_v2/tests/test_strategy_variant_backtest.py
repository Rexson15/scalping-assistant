import unittest
from datetime import datetime

from kingmaker_strategy import IndicatorBar
from kingmaker_supertrend_paper import baseline_supertrend_directions
from strategy_variant_common import (
    next_option_bar,
    option_order_charges,
    rank_configurations,
    trade_metrics,
)
from stratergy1kingmaker import CONFIGS as KINGMAKER_CONFIGS, _entry_side
from stratergy2supertrend3bar import (
    BASELINE,
    CONFIGS as SUPERTREND_CONFIGS,
    _breakout_side,
    _flip_side,
    supertrend_directions,
)


class StrategyVariantBacktestTests(unittest.TestCase):
    def test_kingmaker_rsi_threshold_variant_changes_only_rsi(self):
        bullish = IndicatorBar(
            datetime(2026, 11, 5, 10, 0),
            100, 105, 99, 104, 101, 1, 57, 103, 90,
        )
        self.assertEqual(
            _entry_side(
                bullish,
                resistance_1=102,
                support_1=98,
                config=KINGMAKER_CONFIGS[0],
            ),
            "CE",
        )
        self.assertIsNone(
            _entry_side(
                bullish,
                resistance_1=102,
                support_1=98,
                config=KINGMAKER_CONFIGS[1],
            ),
        )

    def test_supertrend_defaults_match_original_algorithm(self):
        bars = []
        close = 100.0
        for index in range(100):
            close += 2.0 if index % 8 < 4 else -2.5
            bars.append({
                "timestamp": f"2026-11-05 09:{15 + index:02d}:00",
                "open": close - 0.5,
                "high": close + 1.0,
                "low": close - 1.0,
                "close": close,
            })

        self.assertEqual(
            supertrend_directions(bars, 22, 3.0),
            baseline_supertrend_directions(bars),
        )

    def test_supertrend_configurations_change_one_parameter_at_a_time(self):
        base_parameters = {
            key: value for key, value in BASELINE.items() if key != "config_id"
        }
        self.assertEqual(len(SUPERTREND_CONFIGS), 10)
        for config in SUPERTREND_CONFIGS[1:]:
            changed = sum(
                config[key] != value for key, value in base_parameters.items()
            )
            self.assertEqual(changed, 1, config["config_id"])

    def test_flip_detection_does_not_cross_sessions(self):
        bars = [
            {"timestamp": "2026-11-05 15:15:00"},
            {"timestamp": "2026-11-06 09:20:00"},
        ]
        self.assertIsNone(_flip_side(bars, [-1, 1], 1))

    def test_breakout_uses_prior_completed_bars_only(self):
        bars = [
            {
                "timestamp": f"2026-11-05 09:{minute:02d}:00",
                "high": high,
                "low": low,
                "close": close,
            }
            for minute, high, low, close in (
                (20, 102, 98, 101),
                (25, 103, 99, 102),
                (30, 104, 100, 103),
                (35, 105, 101, 106),
            )
        ]
        self.assertEqual(_breakout_side(bars, [1, 1, 1, 1], 3, 3), "CE")
        self.assertIsNone(_breakout_side(bars, [1, 1, 1, 1], 2, 3))

    def test_option_fill_uses_first_candle_at_or_after_signal(self):
        rows = [
            {"timestamp": "2026-11-04 15:20:00", "open": "100"},
            {"timestamp": "2026-11-05 09:19:00", "open": "100"},
            {"timestamp": "2026-11-05 09:20:00", "open": "101"},
            {"timestamp": "2026-11-05 09:21:00", "open": "102"},
            {"timestamp": "2026-11-05 15:20:00", "open": "103"},
        ]
        by_symbol = {("NIFTY", "TEST"): rows}
        fill = next_option_bar(
            index="NIFTY",
            symbol="TEST",
            timestamp=datetime(2026, 11, 5, 9, 20),
            rows_by_symbol=by_symbol,
        )
        self.assertEqual(fill["timestamp"], "2026-11-05 09:20:00")
        self.assertIsNone(
            next_option_bar(
                index="NIFTY",
                symbol="TEST",
                timestamp=datetime(2026, 11, 5, 15, 19),
                rows_by_symbol=by_symbol,
                before_time=datetime.strptime("15:20", "%H:%M").time(),
            ),
        )

    def test_option_charge_sides_and_trade_metrics(self):
        buy = option_order_charges(
            index="NIFTY",
            premium=100,
            quantity=100,
            is_buy=True,
        )
        sell = option_order_charges(
            index="NIFTY",
            premium=100,
            quantity=100,
            is_buy=False,
        )
        self.assertEqual(buy["stamp_duty_inr"], 0.3)
        self.assertEqual(buy["stt_inr"], 0.0)
        self.assertEqual(sell["stt_inr"], 15.0)
        self.assertEqual(sell["stamp_duty_inr"], 0.0)

        trades = [
            {
                "exit_timestamp": f"2026-11-05 10:{minute:02d}:00",
                "gross_pnl_inr": gross,
                "total_charges_inr": 0,
                "net_pnl_inr": net,
                "holding_minutes": 10,
                "option_entry": 100,
                "lot_size": 1,
                "lots": 1,
                "entry_timestamp": f"2026-11-05 09:{minute:02d}:00",
            }
            for minute, gross, net in (
                (30, 100, 100),
                (40, -50, -50),
                (50, -20, -20),
                (59, 80, 80),
            )
        ]
        metrics = trade_metrics(trades)
        self.assertEqual(metrics["wins"], 2)
        self.assertEqual(metrics["losses"], 2)
        self.assertEqual(metrics["maximum_drawdown_net_inr"], 70.0)
        self.assertEqual(metrics["maximum_consecutive_losses"], 2)
        self.assertEqual(metrics["expectancy_net_inr"], 27.5)

    def test_configuration_ranking_uses_selection_rows_only(self):
        rows = []
        for config_id, net, period in (
            ("a", 100, "selection"),
            ("b", 50, "selection"),
            ("a", -10000, "holdout"),
            ("b", 10000, "holdout"),
        ):
            rows.append({
                "period": period,
                "index": "TOTAL",
                "config_id": config_id,
                "parameters": "{}",
                "net_pnl_inr": net,
                "maximum_drawdown_net_inr": 0,
                "expectancy_net_inr": net,
                "profit_factor": net,
            })
        ranked = rank_configurations(rows)
        total_rank = {
            row["config_id"]: row["net_pnl_rank"]
            for row in ranked
            if row["index"] == "TOTAL"
        }
        self.assertLess(total_rank["a"], total_rank["b"])

    def test_equal_config_metrics_receive_equal_ranks(self):
        rows = [
            {
                "period": "selection",
                "index": "TOTAL",
                "config_id": config_id,
                "parameters": "{}",
                "net_pnl_inr": 100,
                "maximum_drawdown_net_inr": 20,
                "expectancy_net_inr": 10,
                "profit_factor": 2,
            }
            for config_id in ("a", "b")
        ]
        ranked = rank_configurations(rows)
        total_rank = {
            row["config_id"]: row["average_rank"]
            for row in ranked
            if row["index"] == "TOTAL"
        }
        self.assertEqual(total_rank["a"], total_rank["b"])


if __name__ == "__main__":
    unittest.main()
