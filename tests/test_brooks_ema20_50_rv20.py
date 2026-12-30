import unittest
from datetime import datetime, timedelta

from backtest_brooks_ema20_50_rv20 import (
    _build_option_entry,
    _five_minute_option_relative_volume_by_timestamp,
)
from signal_engine import FrameAnalysis


def frame(
    *,
    timeframe: str,
    close: float,
    setup: str,
    direction: str,
    setup_triggered: bool,
    market_state: str = "trend",
    always_in_direction: str = "bullish",
    entry_trigger: float | None = None,
    stop_loss: float | None = None,
) -> FrameAnalysis:
    return FrameAnalysis(
        timeframe=timeframe,
        bias=direction,
        close=close,
        rsi=None,
        macd_histogram=None,
        bollinger_middle=None,
        bollinger_upper=None,
        bollinger_lower=None,
        bollinger_expanding=False,
        volume_ratio=None,
        setup=setup,
        setup_direction=direction,
        entry_trigger=entry_trigger,
        stop_loss=stop_loss,
        setup_triggered=setup_triggered,
        market_state=market_state,
        always_in_direction=always_in_direction,
    )


class BrooksFiveMinuteExecutionTests(unittest.TestCase):
    def test_setup_uses_5m_always_in_context_and_1m_option_trigger(self):
        context = frame(
            timeframe="5m",
            close=25000,
            setup="H1",
            direction="bullish",
            setup_triggered=True,
        )
        option = frame(
            timeframe="1m",
            close=101,
            setup="Bullish breakout",
            direction="bullish",
            setup_triggered=True,
            entry_trigger=100,
            stop_loss=90,
        )

        candidate = _build_option_entry(context, option, "CE")
        self.assertEqual(candidate["entry"], 100)
        self.assertEqual(candidate["target_1"], 110)
        self.assertEqual(candidate["target_2"], 120)
        self.assertIsNone(_build_option_entry(context, option, "PE"))

    def test_option_rv20_uses_only_completed_bars_and_prior_twenty(self):
        start = datetime.fromisoformat("2026-11-26 09:15:00")
        bars = []
        for minute in range(110):
            timestamp = start + timedelta(minutes=minute)
            volume = 1.5 if 100 <= minute < 105 else 1.0
            bars.append({
                "timestamp": timestamp.isoformat(sep=" "),
                "open": "10",
                "high": "11",
                "low": "9",
                "close": "10",
                "volume": str(volume),
            })

        relative_volumes = _five_minute_option_relative_volume_by_timestamp(
            bars
        )
        self.assertNotIn(start + timedelta(minutes=104), relative_volumes)
        self.assertAlmostEqual(
            relative_volumes[start + timedelta(minutes=105)],
            1.5,
        )
        self.assertAlmostEqual(
            relative_volumes[start + timedelta(minutes=109)],
            1.5,
        )
