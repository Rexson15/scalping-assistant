import sys
import unittest
from datetime import date, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from phase2_strategy_optimization import (
    IndexMarket,
    Variant,
    _activate_partial_trail,
    _adx,
    _check_price_exit,
    _fifteen_minute_closes,
    _position_trade_record,
    _slippage_price,
    filter_passes,
)
from strategy_variant_common import ReplayData


def _bar(timestamp: str, opening: float, high: float, low: float, close: float):
    return {
        "timestamp": timestamp,
        "open": opening,
        "high": high,
        "low": low,
        "close": close,
    }


class Phase2StrategyOptimizationTests(unittest.TestCase):
    def test_adx_does_not_use_future_bars(self):
        bars = [
            _bar(
                f"2026-11-05 09:{minute:02d}:00",
                100 + minute,
                102 + minute,
                99 + minute,
                101 + minute,
            )
            for minute in range(28)
        ]
        original = _adx(bars, 14)
        changed = list(bars)
        changed[-1] = _bar("2026-11-05 09:27:00", 1, 1000, 0, 2)

        self.assertIsNone(original[26])
        self.assertIsNotNone(original[27])
        self.assertEqual(original[27], _adx(changed, 14)[27])

    def test_fifteen_minute_series_uses_only_complete_groups(self):
        bars = [
            _bar(f"2026-11-05 09:{minute:02d}:00", 100, 101, 99, minute)
            for minute in (20, 25, 30, 35, 40)
        ]

        closes = _fifteen_minute_closes({date(2026, 11, 5): bars})

        self.assertEqual(
            closes,
            [
                (datetime(2026, 11, 5, 9, 30), 30.0),
            ],
        )

    def test_directional_ema_filters_and_adverse_slippage(self):
        feature = {
            "adx14": 25.0,
            "ema9": 102.0,
            "ema21": 101.0,
            "ema20_15m": 103.0,
            "ema50_15m": 102.0,
            "body_ratio": 0.60,
        }

        self.assertTrue(filter_passes("CE", feature, "filter_ema_9_21"))
        self.assertFalse(filter_passes("PE", feature, "filter_ema_9_21"))
        self.assertTrue(filter_passes("CE", feature, "filter_ema_15m_20_50"))
        self.assertFalse(filter_passes("CE", feature, "filter_adx_25"))
        feature["adx14"] = 25.1
        self.assertTrue(filter_passes("CE", feature, "filter_adx_25"))
        self.assertEqual(_slippage_price(100.0, 0.005, is_buy=True), 100.5)
        self.assertEqual(_slippage_price(100.0, 0.005, is_buy=False), 99.5)

    def test_ambiguous_stop_and_target_assumes_stop_first(self):
        position = {
            "side": "CE",
            "underlying_entry": 100.0,
            "initial_risk_points": 1.0,
            "remaining_lots": 2,
            "active_stop_level": 99.0,
            "partial_target_hit": False,
        }

        result = _check_price_exit(
            position,
            Variant("target_1_5R", "exit", "target_R", "1.5"),
            _bar("2026-11-05 09:30:00", 100, 102, 98, 101),
        )

        self.assertEqual(result, ("CUSTOM_STOP", 2))

    def test_partial_booking_initializes_remaining_lot_trail(self):
        position = {
            "side": "CE",
            "underlying_entry": 100.0,
            "initial_risk_points": 2.0,
        }

        _activate_partial_trail(position, {"atr14": 1.5})

        self.assertEqual(position["best_favorable_underlying"], 103.0)
        self.assertEqual(position["active_stop_level"], 101.5)

    def test_trade_diagnostics_calculate_mfe_mae_and_giveback(self):
        session_date = date(2026, 11, 5)
        index_rows = [
            {
                **_bar("2026-11-05 09:25:00", 100, 105, 98, 104),
                "partial": "0",
            },
            {
                **_bar("2026-11-05 09:30:00", 104, 107, 103, 106),
                "partial": "0",
            },
            {
                **_bar("2026-11-05 09:35:00", 106, 107, 105, 106),
                "partial": "0",
            },
        ]
        option_rows = [
            {
                **_bar("2026-11-05 09:25:00", 10, 16, 8, 12),
                "partial": "0",
            },
            {
                **_bar("2026-11-05 09:30:00", 12, 14, 11, 12),
                "partial": "0",
            },
        ]
        market = IndexMarket(
            index="NIFTY",
            ordered_bars=[],
            bars_by_date={},
            indicators=[],
            atr14=[],
            adx14=[],
            ema9=[],
            ema21=[],
            ema20_15m_by_timestamp={},
            ema50_15m_by_timestamp={},
            directions_by_parent={},
            offsets_by_date={},
            index_rows_by_date={session_date: index_rows},
        )
        data = ReplayData(
            sessions=[],
            index_bars={},
            options_by_time={},
            rows_by_symbol={("NIFTY", "OPT"): option_rows},
            pivots={},
            complete_dates={},
        )
        position = {
            "index": "NIFTY",
            "side": "CE",
            "option_symbol": "OPT",
            "session_date": session_date.isoformat(),
            "option_expiry": session_date.isoformat(),
            "entry_timestamp": "2026-11-05 09:25:00",
            "underlying_entry": 100.0,
            "option_entry": 10.0,
            "initial_quantity": 50,
            "gross_realized_pnl_inr": 100.0,
            "entry_charges_inr": 10.0,
            "exit_charges_inr": 5.0,
            "entry_slippage_inr": 0.0,
            "exit_slippage_inr": 0.0,
            "partial_lots_exited": 2,
            "exit_events": [{
                "timestamp": "2026-11-05 09:35:00",
                "option_exit": 12.0,
                "quantity": 50,
                "reason": "TEST",
                "charge_breakdown": {},
            }],
            "last_exit_price": 12.0,
        }

        trade = _position_trade_record(position, market, data)

        self.assertEqual(trade["maximum_unrealized_profit_gross_inr"], 300.0)
        self.assertEqual(trade["maximum_unrealized_loss_gross_inr"], -100.0)
        self.assertEqual(trade["realized_profit_pct_of_mfe"], 33.33)
        self.assertEqual(trade["profit_given_back_gross_inr"], 200.0)
        self.assertEqual(trade["underlying_mfe_points"], 7.0)
        self.assertEqual(trade["underlying_mae_points"], -2.0)
        self.assertEqual(trade["holding_minutes"], 10.0)


if __name__ == "__main__":
    unittest.main()
