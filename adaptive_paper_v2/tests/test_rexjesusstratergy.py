import csv
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zoneinfo import ZoneInfo

from rexjesusstratergy_paper import _force_time_exit
from rexjesusstratergy import (
    IndicatorBar,
    RexJesusEngine,
    RexJesusPaperTrader,
    aggregate_three_minute_bars,
    calculate_indicators,
    entry_side,
    exit_reason,
)


def indicator(
    timestamp: str,
    *,
    close: float,
    high: float,
    low: float,
    rsi: float | None,
    ema50: float | None,
    direction: int | None,
) -> IndicatorBar:
    return IndicatorBar(
        timestamp=datetime.fromisoformat(timestamp),
        open=close,
        high=high,
        low=low,
        close=close,
        volume=0,
        atr=10,
        rsi=rsi,
        ema50=ema50,
        supertrend_direction=direction,
        previous_five_volume_average=0,
    )


class RexJesusStrategyTests(unittest.TestCase):
    def test_indicator_calculation_warms_up_all_configured_indicators(self):
        start = datetime.fromisoformat("2026-12-01 09:15:00")
        bars = [
            {
                "timestamp": (
                    start + timedelta(minutes=3 * index)
                ).strftime("%Y-%m-%d %H:%M:%S"),
                "open": 100 + index,
                "high": 102 + index,
                "low": 99 + index,
                "close": 101 + index,
                "volume": 10,
            }
            for index in range(60)
        ]

        calculated = calculate_indicators(bars)

        self.assertIsNotNone(calculated[49].ema50)
        self.assertIsNotNone(calculated[14].rsi)
        self.assertIsNotNone(calculated[9].atr)
        self.assertIn(calculated[-1].supertrend_direction, (-1, 1))

    def test_long_call_entry_uses_index_signals_and_option_volume(self):
        previous = indicator(
            "2026-12-01 10:00:00",
            close=101,
            high=102,
            low=100,
            rsi=39,
            ema50=100,
            direction=1,
        )
        current = indicator(
            "2026-12-01 10:03:00",
            close=102,
            high=103,
            low=101,
            rsi=45,
            ema50=100,
            direction=1,
        )

        self.assertEqual(
            entry_side(
                previous,
                current,
                option_volume=120,
                option_previous_five_volume_average=100,
            ),
            "CE",
        )

    def test_mirrored_put_entry_and_option_volume_filter(self):
        previous = indicator(
            "2026-12-01 10:00:00",
            close=100,
            high=101,
            low=99,
            rsi=61,
            ema50=101,
            direction=-1,
        )
        current = indicator(
            "2026-12-01 10:03:00",
            close=99,
            high=100,
            low=98,
            rsi=55,
            ema50=100,
            direction=-1,
        )

        self.assertEqual(
            entry_side(
                previous,
                current,
                option_volume=121,
                option_previous_five_volume_average=100,
            ),
            "PE",
        )
        self.assertIsNone(entry_side(
            previous,
            current,
            option_volume=100,
            option_previous_five_volume_average=100,
        ))

    def test_stop_wins_if_stop_and_target_are_both_touched(self):
        previous = indicator(
            "2026-12-01 10:00:00",
            close=100,
            high=101,
            low=99,
            rsi=60,
            ema50=99,
            direction=1,
        )
        current = indicator(
            "2026-12-01 10:03:00",
            close=100,
            high=120,
            low=80,
            rsi=60,
            ema50=99,
            direction=1,
        )

        self.assertEqual(
            exit_reason("CE", 90, 110, previous, current),
            "STOP",
        )

    def test_option_pnl_and_two_trades_per_index_daily_cap(self):
        trader = RexJesusPaperTrader(lots=1)
        first = trader.open(
            index="NIFTY",
            side="CE",
            timestamp=datetime.fromisoformat("2026-12-01 10:00:00"),
            index_entry=20000,
            atr=100,
            rsi=45,
            option_symbol="NIFTY_TEST_CE",
            option_entry=100,
            lot_size=65,
        )
        self.assertEqual(first.stop, 19920)
        self.assertEqual(first.target, 20150)
        self.assertFalse(trader.can_enter("SENSEX", first.timestamp.date()))

        result = trader.close(
            datetime.fromisoformat("2026-12-01 10:03:00"),
            110,
            "TARGET",
        )
        self.assertEqual(result.pnl_inr, 650)
        self.assertTrue(trader.can_enter("NIFTY", first.timestamp.date()))
        trader.open(
            index="NIFTY",
            side="PE",
            timestamp=datetime.fromisoformat("2026-12-01 10:06:00"),
            index_entry=20000,
            atr=100,
            rsi=55,
            option_symbol="NIFTY_TEST_PE",
            option_entry=100,
            lot_size=65,
        )
        trader.close(
            datetime.fromisoformat("2026-12-01 10:09:00"),
            95,
            "STOP",
        )
        self.assertFalse(trader.can_enter("NIFTY", first.timestamp.date()))

    def test_engine_selects_atm_option_and_exits_using_last_option_mark(self):
        engine = RexJesusEngine()
        previous = indicator(
            "2026-12-01 09:30:00",
            close=101,
            high=102,
            low=100,
            rsi=39,
            ema50=100,
            direction=1,
        )
        current = indicator(
            "2026-12-01 09:33:00",
            close=103,
            high=104,
            low=101,
            rsi=45,
            ema50=100,
            direction=1,
        )

        def option_bar(
            timestamp: str,
            *,
            token: int,
            symbol: str,
            strike: float,
            volume: float,
            close: float = 10,
        ) -> dict[str, object]:
            return {
                "timestamp": timestamp,
                "instrument_token": token,
                "index": "NIFTY",
                "symbol": symbol,
                "expiry": "2026-12-31",
                "strike": strike,
                "option_type": "CE",
                "lot_size": 65,
                "open": close,
                "high": close,
                "low": close,
                "close": close,
                "volume": volume,
            }

        for minute in (18, 21, 24, 27, 30):
            timestamp = f"2026-12-01 09:{minute:02}:00"
            engine.process(
                datetime.fromisoformat(timestamp),
                [],
                [
                    option_bar(
                        timestamp,
                        token=105,
                        symbol="NIFTY_ATM_CE",
                        strike=105,
                        volume=100,
                    )
                ],
                allow_trades=False,
            )

        entry_time = datetime.fromisoformat("2026-12-01 09:33:00")
        entry_options = [
            option_bar(
                "2026-12-01 09:33:00",
                token=104,
                symbol="NIFTY_FAR_CE",
                strike=100,
                volume=1000,
            ),
            option_bar(
                "2026-12-01 09:33:00",
                token=105,
                symbol="NIFTY_ATM_CE",
                strike=105,
                volume=120,
                close=12,
            ),
        ]
        index_bar = {
            "timestamp": "2026-12-01 09:33:00",
            "index": "NIFTY",
            "open": 101,
            "high": 104,
            "low": 101,
            "close": 103,
            "volume": 0,
        }
        with patch(
            "rexjesusstratergy.calculate_indicators",
            return_value=[previous, current],
        ):
            events = engine.process(
                entry_time,
                [index_bar],
                entry_options,
                allow_trades=True,
            )

        self.assertEqual(events[0][0], "ENTRY")
        self.assertEqual(events[0][1].option_symbol, "NIFTY_ATM_CE")

        exit_time = datetime.fromisoformat("2026-12-01 09:36:00")
        bearish = indicator(
            "2026-12-01 09:36:00",
            close=102,
            high=103,
            low=101,
            rsi=48,
            ema50=100,
            direction=-1,
        )
        exit_index_bar = {
            **index_bar,
            "timestamp": "2026-12-01 09:36:00",
        }
        with patch(
            "rexjesusstratergy.calculate_indicators",
            return_value=[current, bearish],
        ):
            events = engine.process(
                exit_time,
                [exit_index_bar],
                [],
                allow_trades=True,
            )

        self.assertEqual(events[0][0], "EXIT")
        self.assertEqual(events[0][1].reason, "SUPERTREND_SELL_LAST_MARK")
        self.assertEqual(events[0][1].option_mark_timestamp, entry_time)
        self.assertIsNone(engine.trader.position)

    def test_paper_monitor_forces_time_exit_with_audited_option_mark(self):
        engine = RexJesusEngine()
        engine.trader.open(
            index="NIFTY",
            side="CE",
            timestamp=datetime.fromisoformat("2026-12-01 14:00:00"),
            index_entry=20000,
            atr=100,
            rsi=45,
            option_symbol="NIFTY_TEST_CE",
            option_entry=100,
            lot_size=65,
        )
        engine.option_history[123].append({
            "timestamp": "2026-12-01 15:12:00",
            "instrument_token": 123,
            "symbol": "NIFTY_TEST_CE",
            "close": 110,
        })

        with TemporaryDirectory() as directory:
            log_path = Path(directory) / "trades.csv"
            _force_time_exit(
                engine,
                datetime(
                    2026, 12, 1, 15, 15, tzinfo=ZoneInfo("Asia/Kolkata")
                ),
                log_path,
            )
            with log_path.open(newline="", encoding="utf-8") as file:
                row = next(csv.DictReader(file))

        self.assertIsNone(engine.trader.position)
        self.assertEqual(row["exit_reason"], "TIME_EXIT")
        self.assertEqual(row["option_mark_timestamp"], "2026-12-01 15:12:00")
        self.assertEqual(row["gross_pnl_inr"], "650.00")

    def test_three_minute_bars_are_anchored_at_915(self):
        rows = []
        for minute, price in ((15, 100), (16, 101), (17, 102)):
            rows.append({
                "timestamp": f"2026-12-01 09:{minute:02}:00",
                "instrument_token": 1,
                "index": "NIFTY",
                "symbol": "NIFTY",
                "expiry": "",
                "strike": 0,
                "option_type": "INDEX",
                "lot_size": 0,
                "open": price,
                "high": price + 1,
                "low": price - 1,
                "close": price,
                "volume": 0,
                "partial": 0,
            })

        result = aggregate_three_minute_bars(rows)

        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["timestamp"], "2026-12-01 09:18:00")
        self.assertEqual(result[0]["open"], 100)
        self.assertEqual(result[0]["close"], 102)
        self.assertEqual(result[0]["high"], 103)
        self.assertEqual(result[0]["low"], 99)


if __name__ == "__main__":
    unittest.main()
