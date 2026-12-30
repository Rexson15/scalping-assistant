import csv
import tempfile
import unittest
from datetime import time
from pathlib import Path

from backtest_ema_vwap import run_backtest
from ema_vwap_strategy import EmaVwapSignalEngine, StrategyConfig


DAY = "2026-11-05"


def _candle(
    minute: int,
    close: float,
    *,
    opening: float | None = None,
    high: float | None = None,
    low: float | None = None,
    volume: float = 10.0,
) -> dict[str, object]:
    timestamp = f"{DAY} 09:{minute:02d}:00"
    candle_open = close if opening is None else opening
    return {
        "timestamp": timestamp,
        "open": candle_open,
        "high": max(candle_open, close) if high is None else high,
        "low": min(candle_open, close) if low is None else low,
        "close": close,
        "volume": volume,
    }


def _write_csv(path: Path, fields: list[str], rows: list[dict[str, object]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _underlying_rows() -> list[dict[str, object]]:
    return [
        _candle(15, 9, high=12, low=9),
        _candle(18, 9),
        _candle(21, 11),
        _candle(24, 8, opening=11, high=12, low=7),
        _candle(27, 8),
    ]


def _option_rows(
    *,
    entry_low: float = 9.5,
    entry_high: float = 10.5,
    entry_bid: float | None = None,
    entry_ask: float | None = None,
) -> list[dict[str, object]]:
    rows = []
    for minute, opening, high, low, close in (
        (24, 10.0, entry_high, entry_low, 10.0),
        (27, 12.0, 12.5, 11.5, 12.0),
    ):
        row = {
            "timestamp": f"{DAY} 09:{minute:02d}:00",
            "open": opening,
            "high": high,
            "low": low,
            "close": close,
            "volume": 100,
            "strike": 11,
            "expiry": "2026-11-12",
            "type": "CE",
            "symbol": "NIFTY_TEST_CE",
        }
        if entry_bid is not None and minute == 24:
            row["bid"] = entry_bid
            row["ask"] = entry_ask
        rows.append(row)
    return rows


def _run(
    underlying_rows: list[dict[str, object]],
    option_rows: list[dict[str, object]],
    config: StrategyConfig,
):
    with tempfile.TemporaryDirectory() as temporary_directory:
        underlying_file = Path(temporary_directory) / "underlying.csv"
        options_file = Path(temporary_directory) / "options.csv"
        _write_csv(
            underlying_file,
            ["timestamp", "open", "high", "low", "close", "volume"],
            underlying_rows,
        )
        option_fields = list(option_rows[0])
        _write_csv(options_file, option_fields, option_rows)
        return run_backtest(underlying_file, options_file, config)


class EmaVwapOptionsStrategyTests(unittest.TestCase):
    def test_vwap_resets_each_session(self):
        engine = EmaVwapSignalEngine(StrategyConfig(ema_period=2, atr_period=2))
        first = _candle(15, 10)
        engine.on_candle_close(first)
        next_day = dict(first, timestamp="2026-11-06 09:15:00", close=20,
                        open=20, high=20, low=20)
        engine.on_candle_close(next_day)

        self.assertEqual(engine.latest_vwap, 20)

    def test_bullish_and_bearish_crosses_create_directional_signals(self):
        config = StrategyConfig(
            ema_period=2,
            atr_period=2,
            skip_first_minutes=0,
        )
        bullish = EmaVwapSignalEngine(config)
        bullish_signals = [
            bullish.on_candle_close(candle)
            for candle in [
                _candle(15, 9, high=12, low=9),
                _candle(18, 9),
                _candle(21, 11),
            ]
        ]
        self.assertEqual(bullish_signals[-1].action, "entry")
        self.assertEqual(bullish_signals[-1].side, "long")

        bearish = EmaVwapSignalEngine(config)
        bearish_signals = [
            bearish.on_candle_close(candle)
            for candle in [
                _candle(15, 11, high=11, low=8),
                _candle(18, 11),
                _candle(21, 9),
            ]
        ]
        self.assertEqual(bearish_signals[-1].action, "entry")
        self.assertEqual(bearish_signals[-1].side, "short")

    def test_ema_slope_filter_blocks_cross_against_slope(self):
        engine = EmaVwapSignalEngine(StrategyConfig(
            ema_period=2,
            atr_period=2,
            skip_first_minutes=0,
            use_ema_slope_filter=True,
        ))
        bars = [
            _candle(15, 18, high=18, low=15),
            _candle(18, 10),
            _candle(21, 14),
        ]

        signals = [engine.on_candle_close(bar) for bar in bars]

        self.assertIsNone(signals[-1])

    def test_ema_trend_and_body_filters_can_block_a_cross(self):
        trend_engine = EmaVwapSignalEngine(StrategyConfig(
            ema_period=2,
            atr_period=2,
            skip_first_minutes=0,
            use_ema_trend_filter=True,
        ))
        trend_bars = [
            _candle(15, 18, high=18, low=15),
            _candle(18, 10),
            _candle(21, 14),
        ]
        trend_signals = [
            trend_engine.on_candle_close(bar) for bar in trend_bars
        ]
        self.assertIsNone(trend_signals[-1])

        body_engine = EmaVwapSignalEngine(StrategyConfig(
            ema_period=2,
            atr_period=2,
            skip_first_minutes=0,
            minimum_body_atr_ratio=0.5,
        ))
        body_bars = [
            _candle(15, 9, high=12, low=9),
            _candle(18, 9),
            _candle(21, 11, opening=10.9),
        ]
        body_signals = [body_engine.on_candle_close(bar) for bar in body_bars]
        self.assertIsNone(body_signals[-1])

    def test_call_entry_and_ema_exit_use_next_option_candle_opens(self):
        config = StrategyConfig(
            ema_period=2,
            atr_period=2,
            skip_first_minutes=0,
            strike_interval=1,
            max_trades_per_day=1,
        )

        result = _run(_underlying_rows(), _option_rows(), config)

        self.assertEqual(len(result.trades), 1)
        trade = result.trades[0]
        self.assertEqual(trade["option_type"], "CE")
        self.assertEqual(trade["entry_time"], f"{DAY} 09:24:00")
        self.assertEqual(trade["exit_time"], f"{DAY} 09:27:00")
        self.assertEqual(trade["exit_reason"], "EMA_EXIT")
        self.assertAlmostEqual(float(trade["net_pnl"]), 2.0)
        self.assertEqual(result.summary[0]["scope"], "ALL")
        self.assertEqual(len(result.equity_curve), 2)

    def test_put_is_bought_for_bearish_cross(self):
        underlying = [
            _candle(15, 11, high=11, low=8),
            _candle(18, 11),
            _candle(21, 9),
            _candle(24, 12, opening=9, high=12, low=9),
            _candle(27, 12),
        ]
        options = []
        for minute, opening in ((24, 5), (27, 4)):
            options.append({
                "timestamp": f"{DAY} 09:{minute:02d}:00",
                "open": opening,
                "high": opening + 0.5,
                "low": opening - 0.5,
                "close": opening,
                "volume": 100,
                "strike": 9,
                "expiry": "2026-11-12",
                "type": "PE",
                "symbol": "NIFTY_TEST_PE",
            })
        config = StrategyConfig(
            ema_period=2,
            atr_period=2,
            skip_first_minutes=0,
            strike_interval=1,
        )

        result = _run(underlying, options, config)

        self.assertEqual(len(result.trades), 1)
        self.assertEqual(result.trades[0]["option_type"], "PE")
        self.assertEqual(result.trades[0]["underlying_side"], "short")

    def test_spread_filter_skips_illiquid_option(self):
        config = StrategyConfig(
            ema_period=2,
            atr_period=2,
            skip_first_minutes=0,
            strike_interval=1,
            max_spread_pct=1,
        )
        options = _option_rows(entry_bid=9.0, entry_ask=10.0)

        result = _run(_underlying_rows(), options, config)

        self.assertEqual(result.trades, [])
        self.assertEqual(result.skipped_entries[0]["reason"], "WIDE_SPREAD")

    def test_next_weekly_selects_itm_call(self):
        options = _option_rows()
        for minute, opening in ((24, 10), (27, 12)):
            options.append({
                "timestamp": f"{DAY} 09:{minute:02d}:00",
                "open": opening,
                "high": opening + 0.5,
                "low": opening - 0.5,
                "close": opening,
                "volume": 100,
                "strike": 10,
                "expiry": "2026-11-19",
                "type": "CE",
                "symbol": "NIFTY_NEXT_WEEK_CE",
            })
        config = StrategyConfig(
            ema_period=2,
            atr_period=2,
            skip_first_minutes=0,
            strike_interval=1,
            expiry_selection="next_weekly",
            strike_selection="itm",
        )

        result = _run(_underlying_rows(), options, config)

        self.assertEqual(result.trades[0]["expiry"], "2026-11-19")
        self.assertEqual(float(result.trades[0]["strike"]), 10)

    def test_monthly_selects_last_available_expiry_in_nearest_month(self):
        options = _option_rows()
        for expiry in ("2026-11-19", "2026-11-26", "2026-12-03"):
            for minute, opening in ((24, 10), (27, 12)):
                options.append({
                    "timestamp": f"{DAY} 09:{minute:02d}:00",
                    "open": opening,
                    "high": opening + 0.5,
                    "low": opening - 0.5,
                    "close": opening,
                    "volume": 100,
                    "strike": 11,
                    "expiry": expiry,
                    "type": "CE",
                    "symbol": f"NIFTY_{expiry}_CE",
                })
        config = StrategyConfig(
            ema_period=2,
            atr_period=2,
            skip_first_minutes=0,
            strike_interval=1,
            expiry_selection="monthly",
        )

        result = _run(_underlying_rows(), options, config)

        self.assertEqual(result.trades[0]["expiry"], "2026-11-26")

    def test_premium_stop_can_close_during_entry_candle(self):
        config = StrategyConfig(
            ema_period=2,
            atr_period=2,
            skip_first_minutes=0,
            strike_interval=1,
            hard_stop_loss_pct=25,
        )
        options = _option_rows(entry_low=7.0)

        result = _run(_underlying_rows(), options, config)

        self.assertEqual(result.trades[0]["exit_reason"], "PREMIUM_STOP")
        self.assertEqual(result.trades[0]["exit_time"], f"{DAY} 09:24:00")
        self.assertAlmostEqual(float(result.trades[0]["exit_premium"]), 7.5)

    def test_partial_profit_books_whole_lot_and_keeps_remainder(self):
        config = StrategyConfig(
            ema_period=2,
            atr_period=2,
            skip_first_minutes=0,
            strike_interval=1,
            lots=2,
            lot_size=1,
            partial_profit_pct=10,
            partial_profit_fraction=0.5,
        )
        options = _option_rows(entry_high=12)

        result = _run(_underlying_rows(), options, config)

        trade = result.trades[0]
        self.assertEqual(trade["partial_quantity"], 1)
        self.assertAlmostEqual(float(trade["partial_exit_premium"]), 11.0)
        self.assertAlmostEqual(float(trade["net_pnl"]), 3.0)

    def test_trailing_stop_uses_completed_bar_high_on_next_bar(self):
        config = StrategyConfig(
            ema_period=2,
            atr_period=2,
            skip_first_minutes=0,
            strike_interval=1,
            trailing_stop_pct=10,
        )
        options = _option_rows(entry_high=15)

        result = _run(_underlying_rows(), options, config)

        self.assertEqual(result.trades[0]["exit_reason"], "TRAILING_STOP_GAP")
        self.assertEqual(result.trades[0]["exit_time"], f"{DAY} 09:27:00")
        self.assertAlmostEqual(float(result.trades[0]["exit_premium"]), 12.0)

    def test_daily_loss_limit_blocks_next_signal_after_realized_loss(self):
        underlying = _underlying_rows()[:-1] + [
            _candle(27, 12, opening=9, high=12, low=9),
            _candle(30, 12),
        ]
        options = _option_rows()
        options[1]["open"] = 4
        options[1]["high"] = 4.5
        options[1]["low"] = 3.5
        options[1]["close"] = 4
        options[1]["expiry"] = "2026-11-12"
        config = StrategyConfig(
            ema_period=2,
            atr_period=2,
            skip_first_minutes=0,
            strike_interval=1,
            hard_stop_loss_pct=None,
            max_daily_loss=5,
        )

        result = _run(underlying, options, config)

        self.assertEqual(len(result.trades), 1)
        self.assertLess(float(result.trades[0]["net_pnl"]), -5)
        self.assertEqual(result.skipped_entries[-1]["reason"], "MAX_DAILY_LOSS")

    def test_force_close_uses_cutoff_and_blocks_expiry_last_hour(self):
        config = StrategyConfig(
            ema_period=2,
            atr_period=2,
            skip_first_minutes=0,
            strike_interval=1,
            session_close=time(9, 33),
            force_close_minutes_before_close=1,
            expiry_last_hour_minutes=3,
            avoid_expiry_last_hour=True,
        )
        options = [
            {
                "timestamp": f"{DAY} 09:{minute:02d}:00",
                "open": 10,
                "high": 10.5,
                "low": 9.5,
                "close": 10,
                "volume": 100,
                "strike": 11,
                "expiry": DAY,
                "type": "CE",
                "symbol": "NIFTY_EXPIRY_CE",
            }
            for minute in (24, 27)
        ]

        result = _run(_underlying_rows(), options, config)

        self.assertEqual(len(result.trades), 1)
        self.assertEqual(result.trades[0]["exit_reason"], "EXPIRY_DAY_EXIT")
        self.assertEqual(result.trades[0]["exit_time"], f"{DAY} 09:27:00")


if __name__ == "__main__":
    unittest.main()
