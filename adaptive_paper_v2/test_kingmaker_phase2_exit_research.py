import sys
import unittest
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from kingmaker_phase2_exit_research import (
    TradeWindow,
    _run_flat_exit,
    _simulate_partial,
)


def _bar(timestamp, opening, high, low, close):
    return {
        "timestamp": timestamp,
        "open": str(opening),
        "high": str(high),
        "low": str(low),
        "close": str(close),
        "volume": "0",
        "partial": "0",
    }


def _trade():
    bars = [
        _bar("2026-12-01 09:20:00", 100, 102, 99, 101),
        _bar("2026-12-01 09:21:00", 101, 101.5, 100, 100.5),
        _bar("2026-12-01 09:22:00", 100.5, 101, 100, 100.75),
        _bar("2026-12-01 09:23:00", 100.75, 101, 100.5, 100.75),
    ]
    return TradeWindow(
        row={
            "index": "NIFTY",
            "side": "CE",
            "option_symbol": "TEST",
            "session_date": "2026-12-01",
            "entry_timestamp": "2026-12-01 09:20:00",
            "exit_timestamp": "2026-12-01 09:23:00",
            "exit_reason": "SUPERTREND_FLIP",
            "lots": "2",
            "initial_quantity": "2",
            "lot_size": "1",
            "option_entry": "100",
            "option_exit": "100.75",
            "entry_charges_inr": "0",
            "net_pnl_inr": "0",
            "gross_pnl_inr": "0",
            "total_charges_inr": "0",
        },
        option_bars=bars,
        underlying_bars=[],
        entry_time=datetime.fromisoformat("2026-12-01 09:20:00"),
        exit_time=datetime.fromisoformat("2026-12-01 09:23:00"),
        entry_price=100,
        entry_raw=100,
        exit_price=100.75,
        exit_raw=100.75,
        quantity=2,
        lot_size=1,
        r_per_share=1,
        r_sample_bars=14,
        peak_bar=bars[0],
        peak_price=102,
        peak_net=4,
        actual_net=0,
    )


class KingmakerPhase2ExitResearchTests(unittest.TestCase):
    def test_fixed_time_exit_fills_at_next_available_open(self):
        result = _run_flat_exit(
            _trade(),
            method="fixed_time",
            params={"minutes": 2},
            slippage_rate=0,
        )
        self.assertEqual(result["exit_timestamp"], "2026-12-01 09:22:00")
        self.assertEqual(result["exit_raw"], 100.5)

    def test_trailing_stop_activates_after_peak_bar_not_inside_it(self):
        result = _run_flat_exit(
            _trade(),
            method="peak_trail",
            params={"giveback": 0.5, "activation_r": 1.0},
            slippage_rate=0,
        )
        self.assertEqual(result["exit_timestamp"], "2026-12-01 09:21:00")
        self.assertEqual(result["exit_raw"], 101.0)
        self.assertEqual(result["exit_reason"], "PEAK_TRAIL_STOP")

    def test_fractional_partial_lot_is_rejected(self):
        result = _simulate_partial(
            _trade(),
            fraction=0.25,
            target_r=1,
            slippage_rate=0,
        )
        self.assertEqual(result["status"], "INFEASIBLE_FRACTIONAL_LOT")

    def test_one_lot_partial_is_simulated_with_remainder(self):
        result = _simulate_partial(
            _trade(),
            fraction=0.5,
            target_r=1,
            slippage_rate=0,
        )
        self.assertEqual(result["status"], "TESTED")
        self.assertIn("PARTIAL_50%", result["exit_reason"])
        self.assertEqual(result["exit_timestamp"], "2026-12-01 09:23:00")


if __name__ == "__main__":
    unittest.main()
