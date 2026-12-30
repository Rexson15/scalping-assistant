import unittest
from datetime import datetime, timedelta
from math import sin

from signal_engine import (
    FrameAnalysis,
    analyze_frame,
    analyze_frames,
    analyze_opportunity,
    resample_bars,
    score_frames,
)


def make_bars(count, start=100.0, step=0.2, volume=100):
    bars = []
    timestamp = datetime(2026, 11, 20, 9, 15)
    for index in range(count):
        close = start + step * index
        bars.append({
            "timestamp": timestamp + timedelta(minutes=index),
            "open": close - 0.1,
            "high": close + 0.2,
            "low": close - 0.2,
            "close": close,
            "volume": volume,
        })
    return bars


def make_wave_bars(count, start=100.0, trend=0.1):
    bars = []
    timestamp = datetime(2026, 11, 20, 9, 15)
    closes = [
        start + index * trend + 1.5 * sin(index * 0.2)
        for index in range(count)
    ]
    closes[-3] = closes[-4] + (0.1 if trend > 0 else -0.1)
    closes[-2] = closes[-3] - (0.5 if trend > 0 else -0.5)
    closes[-1] = closes[-2] + (1.0 if trend > 0 else -1.0)

    for index, close in enumerate(closes):
        previous = closes[index - 1] if index else close - trend
        bars.append({
            "timestamp": timestamp + timedelta(minutes=index),
            "open": previous,
            "high": max(previous, close) + 0.2,
            "low": min(previous, close) - 0.2,
            "close": close,
            "volume": 300 if index == count - 1 else 100,
        })
    return bars


class SignalEngineTests(unittest.TestCase):
    def test_resample_aggregates_ohlcv(self):
        bars = make_bars(10)

        result = resample_bars(bars, 5)

        self.assertEqual(len(result), 2)
        self.assertEqual(result[0]["open"], bars[0]["open"])
        self.assertEqual(result[0]["close"], bars[4]["close"])
        self.assertEqual(result[0]["high"], max(bar["high"] for bar in bars[:5]))
        self.assertEqual(result[0]["low"], min(bar["low"] for bar in bars[:5]))
        self.assertEqual(result[0]["volume"], 500)

    def test_indicators_wait_for_warmup_and_detect_trend(self):
        short = analyze_frame(make_bars(10))
        ready = analyze_frame(make_bars(60))

        self.assertIsNone(short.rsi)
        self.assertIsNone(short.macd_histogram)
        self.assertEqual(ready.bias, "bullish")
        self.assertIsNotNone(ready.rsi)
        self.assertIsNotNone(ready.macd_histogram)

    def test_prefix_analysis_matches_single_frame_analysis(self):
        bars = make_bars(60)
        frames = analyze_frames(bars)

        for end in (1, 20, 34, 50, 60):
            self.assertEqual(
                frames[end - 1],
                analyze_frame(bars[:end]),
            )

    def test_selected_indices_match_their_full_prefix_frames(self):
        bars = make_bars(60)
        full_frames = analyze_frames(bars)

        selected_frames = analyze_frames(
            bars,
            selected_indices=(10, 30, 59),
        )

        self.assertEqual(
            selected_frames,
            [full_frames[index] for index in (10, 30, 59)],
        )

    def test_brooks_context_fields_are_populated(self):
        frame = analyze_frame(make_bars(60))

        self.assertIn(
            frame.market_state,
            ("trend", "unclear_trend", "trading_range"),
        )
        self.assertIn(
            frame.always_in_direction,
            ("bullish", "bearish", "neutral"),
        )
        self.assertIn(frame.swing_structure, (
            "higher highs / higher lows",
            "lower highs / lower lows",
            "overlapping swing structure",
            "unclear",
        ))
        self.assertGreaterEqual(frame.setup_grade, 0)

    def test_opportunity_requires_both_higher_timeframes(self):
        index_bars = make_bars(60, step=-0.2)
        option_bars = make_bars(60)

        candidate = analyze_opportunity(index_bars, option_bars, "CE")

        self.assertFalse(candidate.qualifies)
        self.assertIsNone(candidate.status)
        self.assertIn("15m index trend", candidate.missing_confirmations)
        self.assertIn("5m index trend", candidate.missing_confirmations)

    def test_strong_confluence_can_qualify_ce_and_pe(self):
        rising_index = make_bars(800, step=0.2, volume=300)
        falling_index = make_bars(800, step=-0.2, volume=300)
        rising_option = make_bars(800, start=50.0, step=0.2, volume=300)

        ce = analyze_opportunity(rising_index, rising_option, "CE")
        pe = analyze_opportunity(falling_index, rising_option, "PE")

        self.assertFalse(ce.qualifies)
        self.assertFalse(pe.qualifies)

    def test_candidate_with_stop_above_entry_does_not_qualify(self):
        bullish = FrameAnalysis(
            timeframe="1m",
            bias="bullish",
            close=101.0,
            rsi=60.0,
            macd_histogram=1.0,
            bollinger_middle=100.0,
            bollinger_upper=102.0,
            bollinger_lower=98.0,
            bollinger_expanding=True,
            volume_ratio=2.0,
            setup="Bullish breakout",
            setup_direction="bullish",
            entry_trigger=100.0,
            stop_loss=101.0,
            setup_triggered=True,
        )
        index_5m = FrameAnalysis(
            timeframe="5m",
            bias="bullish",
            close=101.0,
            rsi=None,
            macd_histogram=None,
            bollinger_middle=None,
            bollinger_upper=None,
            bollinger_lower=None,
            bollinger_expanding=False,
            volume_ratio=None,
            setup="Bullish breakout",
            setup_direction="bullish",
            entry_trigger=None,
            stop_loss=None,
            setup_triggered=False,
        )
        index_15m = FrameAnalysis(
            timeframe="15m",
            bias="bullish",
            close=101.0,
            rsi=None,
            macd_histogram=None,
            bollinger_middle=None,
            bollinger_upper=None,
            bollinger_lower=None,
            bollinger_expanding=False,
            volume_ratio=None,
            setup="Bullish breakout",
            setup_direction="bullish",
            entry_trigger=None,
            stop_loss=None,
            setup_triggered=False,
        )

        result = score_frames(bullish, index_5m, index_15m, bullish, "CE")

        self.assertFalse(result.qualifies)
        self.assertIsNone(result.status)
        self.assertIsNone(result.target_1)
        self.assertIsNone(result.target_2)

    def test_requires_all_four_indicators(self):
        bullish = FrameAnalysis(
            timeframe="1m",
            bias="bullish",
            close=101.0,
            rsi=60.0,
            macd_histogram=1.0,
            bollinger_middle=100.0,
            bollinger_upper=102.0,
            bollinger_lower=98.0,
            bollinger_expanding=True,
            volume_ratio=2.0,
            setup="Bullish breakout",
            setup_direction="bullish",
            entry_trigger=100.0,
            stop_loss=99.0,
            setup_triggered=True,
            swing_structure="higher highs / higher lows",
            market_state="trend",
            always_in_direction="bullish",
            setup_grade=5,
            context="trend",
        )
        index_5m = FrameAnalysis(
            timeframe="5m",
            bias="bullish",
            close=101.0,
            rsi=None,
            macd_histogram=None,
            bollinger_middle=None,
            bollinger_upper=None,
            bollinger_lower=None,
            bollinger_expanding=False,
            volume_ratio=None,
            setup=None,
            setup_direction=None,
            entry_trigger=None,
            stop_loss=None,
            setup_triggered=False,
        )
        index_15m = FrameAnalysis(
            timeframe="15m",
            bias="bullish",
            close=101.0,
            rsi=None,
            macd_histogram=None,
            bollinger_middle=None,
            bollinger_upper=None,
            bollinger_lower=None,
            bollinger_expanding=False,
            volume_ratio=None,
            setup=None,
            setup_direction=None,
            entry_trigger=None,
            stop_loss=None,
            setup_triggered=False,
        )

        strict = score_frames(bullish, index_5m, index_15m, bullish, "CE")

        weak = bullish
        weak_option = FrameAnalysis(
            timeframe="1m",
            bias="bullish",
            close=101.0,
            rsi=60.0,
            macd_histogram=-1.0,
            bollinger_middle=100.0,
            bollinger_upper=102.0,
            bollinger_lower=98.0,
            bollinger_expanding=False,
            volume_ratio=None,
            setup="Bullish breakout",
            setup_direction="bullish",
            entry_trigger=100.0,
            stop_loss=99.0,
            setup_triggered=True,
            swing_structure="higher highs / higher lows",
            market_state="trend",
            always_in_direction="bullish",
            setup_grade=5,
            context="trend",
        )
        weak_result = score_frames(
            bullish,
            index_5m,
            index_15m,
            weak_option,
            "CE",
        )

        self.assertTrue(strict.qualifies)
        self.assertFalse(weak_result.qualifies)

    def test_rejects_unknown_option_type(self):
        with self.assertRaises(ValueError):
            analyze_opportunity(make_bars(60), make_bars(60), "FUT")


if __name__ == "__main__":
    unittest.main()
