import sys
import unittest
from datetime import date, datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import phase2_strategy_optimization as p2
import phase3_strategy_diagnostics as p3
from strategy_variant_common import ReplayData


class Phase3StrategyDiagnosticsTests(unittest.TestCase):
    def test_strike_offsets_mirror_for_calls_and_puts(self):
        signal_time = datetime(2026, 11, 5, 9, 20)
        quote_time = "2026-11-05 09:19:00"
        strikes = (90, 95, 100, 105, 110)
        options = {}
        for side in ("CE", "PE"):
            options[("NIFTY", side, quote_time)] = [
                {
                    "expiry": "2026-11-12",
                    "close": str(10 + strike / 100),
                    "strike": str(strike),
                    "symbol": f"{side}{strike}",
                    "lot_size": "50",
                }
                for strike in strikes
            ]

        def selected(side: str, choice: str) -> str:
            result = p3._select_offset_contract(
                index="NIFTY",
                side=side,
                signal_time=signal_time,
                spot_close=100,
                selection=choice,
                options_by_time=options,
            )
            self.assertIsNotNone(result)
            return result[0]["symbol"]

        self.assertEqual(selected("CE", "ATM"), "CE100")
        self.assertEqual(selected("CE", "one_strike_ITM"), "CE95")
        self.assertEqual(selected("CE", "two_strike_ITM"), "CE90")
        self.assertEqual(selected("CE", "one_strike_OTM"), "CE105")
        self.assertEqual(selected("CE", "two_strike_OTM"), "CE110")
        self.assertEqual(selected("PE", "one_strike_ITM"), "PE105")
        self.assertEqual(selected("PE", "two_strike_OTM"), "PE90")

    def test_15_minute_ema_is_not_visible_before_its_close(self):
        sessions = []
        index_bars = {}
        dates = (date(2026, 11, 5), date(2026, 11, 6), date(2026, 11, 9))
        for day_number, session_date in enumerate(dates):
            sessions.append((
                session_date,
                Path(f"market_day_{session_date:%Y%m%d}.csv"),
                True,
            ))
            rows = []
            timestamp = datetime.combine(
                session_date,
                datetime.strptime("09:15", "%H:%M").time(),
            )
            for minute in range(375):
                current = timestamp + timedelta(minutes=minute)
                price = 1000 + day_number * 100 + minute * 0.1
                rows.append({
                    "timestamp": current.strftime("%Y-%m-%d %H:%M:%S"),
                    "open": str(price),
                    "high": str(price + 1),
                    "low": str(price - 1),
                    "close": str(price + 0.2),
                    "volume": "0",
                    "partial": "0",
                    "option_type": "INDEX",
                    "index": "NIFTY",
                })
            index_bars[("NIFTY", session_date)] = rows

        data = ReplayData(
            sessions=sessions,
            index_bars=index_bars,
            options_by_time={},
            rows_by_symbol={},
            pivots={},
            complete_dates={session_date: True for session_date in dates},
        )
        market = p2.build_market_data(data, "NIFTY")
        prior = market.ema50_15m_by_timestamp["2026-11-09 09:20:00"]

        self.assertIsNotNone(prior)
        self.assertEqual(
            market.ema50_15m_by_timestamp["2026-11-09 09:25:00"],
            prior,
        )
        self.assertNotEqual(
            market.ema50_15m_by_timestamp["2026-11-09 09:30:00"],
            prior,
        )

    def test_portfolio_arbitration_uses_supertrend_then_nifty(self):
        priorities = [
            (lane["strategy"], lane["index"], lane["priority"])
            for lane in p3._portfolio_lanes()
        ]

        self.assertEqual(
            sorted(priorities, key=lambda row: row[2])[:3],
            [
                (
                    "strategy2supertrend3bar",
                    "NIFTY",
                    (0, 0),
                ),
                (
                    "strategy2supertrend3bar",
                    "SENSEX",
                    (0, 1),
                ),
                (
                    "strategy1kingmaker",
                    "NIFTY",
                    (1, 0),
                ),
            ],
        )

    def test_capital_peak_releases_position_before_same_time_reentry(self):
        trades = [
            {
                "entry_timestamp": "2026-11-05 09:20:00",
                "exit_timestamp": "2026-11-05 09:30:00",
                "option_entry": 100.0,
                "initial_quantity": 50,
                "entry_charges_inr": 10.0,
            },
            {
                "entry_timestamp": "2026-11-05 09:30:00",
                "exit_timestamp": "2026-11-05 09:40:00",
                "option_entry": 80.0,
                "initial_quantity": 50,
                "entry_charges_inr": 10.0,
            },
        ]

        self.assertEqual(p3._capital_peak(trades, []), 5010.0)

    def test_lead_parity_explains_extra_atm_entry_when_phase2_quote_was_missing(self):
        phase2_trade = {
            "strategy": "strategy2supertrend3bar",
            "parent_config_id": "baseline_atr22_mult3_lb3_window0",
            "variant_id": "filter_ema_15m_20_50",
            "slippage_scenario": "slip_0",
            "period": "december_comparative",
            "lots": "2",
            "index": "SENSEX",
            "session_date": "2026-12-03",
            "side": "PE",
            "signal_timestamp": "2026-12-03 09:45:00",
            "entry_timestamp": "2026-12-03 09:45:00",
            "exit_timestamp": "2026-12-03 13:10:00",
            "exit_reason": "OPPOSITE_SUPERTREND_FLIP",
            "option_symbol": "SENSEX26D0383700PE",
            "net_pnl_inr": "1000",
        }
        phase3_common = {
            **phase2_trade,
            "phase3_config_id": "supertrend_ema20_50_ATM",
        }
        phase3_extra = {
            **phase2_trade,
            "phase3_config_id": "supertrend_ema20_50_ATM",
            "index": "SENSEX",
            "session_date": "2026-12-04",
            "side": "PE",
            "signal_timestamp": "2026-12-04 10:05:00",
            "entry_timestamp": "2026-12-04 10:05:00",
            "exit_timestamp": "2026-12-04 10:10:00",
            "option_symbol": "SENSEX26D1083900PE",
        }
        result = p3._phase2_lead_parity(
            [phase2_trade],
            [{
                "strategy": "strategy2supertrend3bar",
                "parent_config_id": "baseline_atr22_mult3_lb3_window0",
                "variant_id": "filter_ema_15m_20_50",
                "slippage_scenario": "slip_0",
                "period": "december_comparative",
                "index": "SENSEX",
                "missing_selection_quotes": "1",
            }],
            [{
                "phase3_config_id": "supertrend_ema20_50_ATM",
                "lots": 2,
                "slippage_scenario": "slip_0",
                "side": "ALL",
                "index": "SENSEX",
                "period": "december_comparative",
                "closed_trades": 2,
                "net_pnl_inr": 0.0,
                "maximum_drawdown_net_inr": 0.0,
            }],
            [phase3_common, phase3_extra],
        )

        self.assertEqual(
            result[0]["parity_status"],
            "phase3_extra_entries_with_phase2_quote_unavailable",
        )
        self.assertEqual(result[0]["phase3_only_entries"], 1)
        self.assertEqual(result[0]["phase2_missing_selection_quotes"], 1)
        self.assertEqual(result[0]["pnl_comparable"], "no")


if __name__ == "__main__":
    unittest.main()
