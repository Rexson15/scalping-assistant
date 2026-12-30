"""Underlying EMA/VWAP signals and configuration for options buying.

Feed completed underlying-futures candles to ``EmaVwapSignalEngine``. It
returns close-only directional signals; execution and option selection belong
to the backtester or a live-feed adapter.
"""

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from math import floor, isfinite
from statistics import mean
from typing import Literal, Mapping


Side = Literal["long", "short"]
Action = Literal["entry", "exit"]
ExpirySelection = Literal["weekly", "next_weekly", "monthly"]
StrikeSelection = Literal["atm", "itm", "otm"]
OptionRight = Literal["CE", "PE"]


@dataclass(frozen=True)
class StrategyConfig:
    """All strategy, contract-selection, risk, and cost parameters."""

    underlying_symbol: str = "NIFTY"
    timeframe_minutes: int = 3
    ema_period: int = 20
    atr_period: int = 14
    session_open: time = time(9, 15)
    session_close: time = time(15, 30)
    skip_first_minutes: int = 15
    use_ema_trend_filter: bool = False
    minimum_body_atr_ratio: float | None = None
    use_ema_slope_filter: bool = False
    expiry_selection: ExpirySelection = "weekly"
    strike_selection: StrikeSelection = "atm"
    strike_interval: float = 50.0
    lots: int = 1
    lot_size: int = 1
    max_spread_pct: float | None = None
    minimum_open_interest: int = 0
    minimum_option_volume: float = 0.0
    force_close_minutes_before_close: int = 5
    avoid_expiry_last_hour: bool = True
    expiry_last_hour_minutes: int = 60
    max_trades_per_day: int = 3
    max_daily_loss: float | None = None
    hard_stop_loss_pct: float | None = 25.0
    trailing_stop_pct: float | None = None
    partial_profit_pct: float | None = None
    partial_profit_fraction: float = 0.5
    slippage_points_per_fill: float = 0.0
    brokerage_per_order: float = 0.0
    charges_rate_pct: float = 0.0
    taxes_rate_pct_on_sell: float = 0.0
    starting_equity: float = 100_000.0
    time_bucket_minutes: int = 60

    def __post_init__(self) -> None:
        numeric_fields = (
            "timeframe_minutes",
            "ema_period",
            "atr_period",
            "skip_first_minutes",
            "minimum_body_atr_ratio",
            "strike_interval",
            "lots",
            "lot_size",
            "max_spread_pct",
            "minimum_open_interest",
            "minimum_option_volume",
            "force_close_minutes_before_close",
            "expiry_last_hour_minutes",
            "max_trades_per_day",
            "max_daily_loss",
            "hard_stop_loss_pct",
            "trailing_stop_pct",
            "partial_profit_pct",
            "partial_profit_fraction",
            "slippage_points_per_fill",
            "brokerage_per_order",
            "charges_rate_pct",
            "taxes_rate_pct_on_sell",
            "starting_equity",
            "time_bucket_minutes",
        )
        for field_name in numeric_fields:
            value = getattr(self, field_name)
            if value is not None and not isfinite(float(value)):
                raise ValueError(f"{field_name} must be finite")
        integer_fields = (
            "timeframe_minutes",
            "ema_period",
            "atr_period",
            "skip_first_minutes",
            "lots",
            "lot_size",
            "minimum_open_interest",
            "force_close_minutes_before_close",
            "expiry_last_hour_minutes",
            "max_trades_per_day",
            "time_bucket_minutes",
        )
        for field_name in integer_fields:
            if not isinstance(getattr(self, field_name), int):
                raise ValueError(f"{field_name} must be an integer")
        if not self.underlying_symbol.strip():
            raise ValueError("underlying_symbol cannot be empty")
        if self.timeframe_minutes < 1:
            raise ValueError("timeframe_minutes must be at least 1")
        if self.ema_period < 1 or self.atr_period < 1:
            raise ValueError("EMA and ATR periods must be at least 1")
        if self.skip_first_minutes < 0:
            raise ValueError("skip_first_minutes cannot be negative")
        if self.expiry_selection not in ("weekly", "next_weekly", "monthly"):
            raise ValueError("expiry_selection must be weekly, next_weekly, or monthly")
        if self.strike_selection not in ("atm", "itm", "otm"):
            raise ValueError("strike_selection must be atm, itm, or otm")
        if self.strike_interval <= 0:
            raise ValueError("strike_interval must be positive")
        if self.lots < 1 or self.lot_size < 1:
            raise ValueError("lots and lot_size must be at least 1")
        if self.max_spread_pct is not None and self.max_spread_pct < 0:
            raise ValueError("max_spread_pct cannot be negative")
        if self.minimum_open_interest < 0:
            raise ValueError("minimum_open_interest cannot be negative")
        if self.minimum_option_volume < 0:
            raise ValueError("minimum_option_volume cannot be negative")
        if self.force_close_minutes_before_close < 0:
            raise ValueError("force-close minutes cannot be negative")
        if self.expiry_last_hour_minutes < 0:
            raise ValueError("expiry_last_hour_minutes cannot be negative")
        if self.max_trades_per_day < 1:
            raise ValueError("max_trades_per_day must be at least 1")
        if self.max_daily_loss is not None and self.max_daily_loss <= 0:
            raise ValueError("max_daily_loss must be positive when enabled")
        if (
            self.hard_stop_loss_pct is not None
            and not 0 < self.hard_stop_loss_pct < 100
        ):
            raise ValueError("hard_stop_loss_pct must be between 0 and 100")
        if (
            self.trailing_stop_pct is not None
            and not 0 < self.trailing_stop_pct < 100
        ):
            raise ValueError("trailing_stop_pct must be between 0 and 100")
        if self.partial_profit_pct is not None and self.partial_profit_pct <= 0:
            raise ValueError("partial_profit_pct must be positive when enabled")
        if not 0 < self.partial_profit_fraction < 1:
            raise ValueError("partial_profit_fraction must be between 0 and 1")
        if self.partial_profit_pct is not None and (
            self.partial_lots < 1 or self.partial_lots >= self.lots
        ):
            raise ValueError(
                "partial profit requires enough lots to leave at least one lot open"
            )
        if (
            self.minimum_body_atr_ratio is not None
            and self.minimum_body_atr_ratio < 0
        ):
            raise ValueError("minimum_body_atr_ratio cannot be negative")
        if self.slippage_points_per_fill < 0 or self.brokerage_per_order < 0:
            raise ValueError("slippage and brokerage cannot be negative")
        if self.charges_rate_pct < 0 or self.taxes_rate_pct_on_sell < 0:
            raise ValueError("charges and taxes cannot be negative")
        if self.starting_equity < 0:
            raise ValueError("starting_equity cannot be negative")
        if self.time_bucket_minutes < 1:
            raise ValueError("time_bucket_minutes must be at least 1")

        session_minutes = (
            datetime.combine(date.min, self.session_close)
            - datetime.combine(date.min, self.session_open)
        ).total_seconds() / 60
        if session_minutes <= 0:
            raise ValueError("session_close must be after session_open")
        if self.force_close_minutes_before_close >= session_minutes:
            raise ValueError("force-close time must be inside the trading session")
        if (
            self.avoid_expiry_last_hour
            and self.expiry_last_hour_minutes >= session_minutes
        ):
            raise ValueError("expiry last-hour cutoff must be inside the session")

    @property
    def force_close_time(self) -> time:
        close = datetime.combine(date.min, self.session_close)
        return (
            close - timedelta(minutes=self.force_close_minutes_before_close)
        ).time()

    @property
    def quantity(self) -> int:
        return self.lots * self.lot_size

    @property
    def partial_lots(self) -> int:
        return floor(self.lots * self.partial_profit_fraction)

    @property
    def partial_quantity(self) -> int:
        if self.partial_profit_pct is None:
            return 0
        return floor(self.lots * self.partial_profit_fraction) * self.lot_size


@dataclass(frozen=True)
class StrategySignal:
    action: Action
    side: Side
    signal_time: datetime
    underlying_close: float
    vwap: float | None
    ema: float
    atr: float | None


class EmaVwapSignalEngine:
    """Incremental close-only signal engine reusable by backtests and live feeds."""

    def __init__(self, config: StrategyConfig) -> None:
        self.config = config
        self._session_date: date | None = None
        self._session_notional = 0.0
        self._session_volume = 0.0
        self._previous_session_close: float | None = None
        self._previous_vwap: float | None = None
        self._ema_seed: list[float] = []
        self._ema: float | None = None
        self._atr_seed: list[float] = []
        self._atr: float | None = None
        self._previous_atr_close: float | None = None
        self._last_timestamp: datetime | None = None
        self.latest_vwap: float | None = None
        self.latest_ema: float | None = None
        self.latest_atr: float | None = None

    def on_candle_close(
        self,
        candle: Mapping[str, object],
        position_side: Side | None = None,
    ) -> StrategySignal | None:
        if position_side not in (None, "long", "short"):
            raise ValueError("position_side must be long, short, or None")

        timestamp = self._timestamp(candle["timestamp"])
        if timestamp.tzinfo is not None:
            raise ValueError("timestamps must be timezone-naive local times")
        if not self.config.session_open <= timestamp.time() < self.config.session_close:
            raise ValueError("candle timestamp is outside the configured session")
        minute_of_day = timestamp.hour * 60 + timestamp.minute
        open_minute = self.config.session_open.hour * 60 + self.config.session_open.minute
        if (
            timestamp.second != 0
            or timestamp.microsecond != 0
            or (minute_of_day - open_minute) % self.config.timeframe_minutes
        ):
            raise ValueError("candle timestamp is not aligned to the configured timeframe")
        if self._last_timestamp is not None and timestamp <= self._last_timestamp:
            raise ValueError("candles must be supplied in timestamp order")

        open_price = self._number(candle, "open")
        high = self._number(candle, "high")
        low = self._number(candle, "low")
        close = self._number(candle, "close")
        volume = self._number(candle, "volume")
        if high < low or high < max(open_price, close) or low > min(open_price, close):
            raise ValueError("candle OHLC values are inconsistent")
        if volume < 0:
            raise ValueError("volume cannot be negative")

        if self._session_date != timestamp.date():
            self._session_date = timestamp.date()
            self._session_notional = 0.0
            self._session_volume = 0.0
            self._previous_session_close = None
            self._previous_vwap = None

        typical_price = (high + low + close) / 3
        self._session_notional += typical_price * volume
        self._session_volume += volume
        vwap = (
            self._session_notional / self._session_volume
            if self._session_volume > 0
            else None
        )
        previous_ema = self._ema
        self._update_ema(close)
        self._update_atr(high, low, close)
        ema_slope = (
            None
            if previous_ema is None or self._ema is None
            else self._ema - previous_ema
        )
        self.latest_vwap = vwap
        self.latest_ema = self._ema
        self.latest_atr = self._atr

        signal = self._signal(
            timestamp,
            open_price,
            close,
            volume,
            vwap,
            ema_slope,
            position_side,
        )
        self._previous_session_close = close
        self._previous_vwap = vwap
        self._previous_atr_close = close
        self._last_timestamp = timestamp
        return signal

    def _signal(
        self,
        timestamp: datetime,
        open_price: float,
        close: float,
        volume: float,
        vwap: float | None,
        ema_slope: float | None,
        position_side: Side | None,
    ) -> StrategySignal | None:
        if self._ema is None:
            return None
        close_time = timestamp + timedelta(minutes=self.config.timeframe_minutes)
        if position_side == "long" and close < self._ema:
            return StrategySignal(
                "exit", "long", close_time, close, vwap, self._ema, self._atr
            )
        if position_side == "short" and close > self._ema:
            return StrategySignal(
                "exit", "short", close_time, close, vwap, self._ema, self._atr
            )
        if position_side is not None or vwap is None or volume <= 0:
            return None
        if self._previous_session_close is None or self._previous_vwap is None:
            return None

        session_open = datetime.combine(timestamp.date(), self.config.session_open)
        if close_time < session_open + timedelta(
            minutes=self.config.skip_first_minutes,
        ):
            return None
        if (
            self.config.minimum_body_atr_ratio is not None
            and (
                self._atr is None
                or abs(close - open_price)
                < self.config.minimum_body_atr_ratio * self._atr
            )
        ):
            return None

        crossed_up = (
            self._previous_session_close <= self._previous_vwap and close > vwap
        )
        crossed_down = (
            self._previous_session_close >= self._previous_vwap and close < vwap
        )
        if not crossed_up and not crossed_down:
            return None

        side: Side = "long" if crossed_up else "short"
        if self.config.use_ema_trend_filter:
            if side == "long" and close <= self._ema:
                return None
            if side == "short" and close >= self._ema:
                return None
        if self.config.use_ema_slope_filter:
            if ema_slope is None:
                return None
            if side == "long" and ema_slope <= 0:
                return None
            if side == "short" and ema_slope >= 0:
                return None
        return StrategySignal(
            "entry", side, close_time, close, vwap, self._ema, self._atr
        )

    def _update_ema(self, close: float) -> None:
        if self._ema is None:
            self._ema_seed.append(close)
            if len(self._ema_seed) == self.config.ema_period:
                self._ema = mean(self._ema_seed)
            return
        multiplier = 2 / (self.config.ema_period + 1)
        self._ema = close * multiplier + self._ema * (1 - multiplier)

    def _update_atr(self, high: float, low: float, close: float) -> None:
        if self._previous_atr_close is None:
            true_range = high - low
        else:
            true_range = max(
                high - low,
                abs(high - self._previous_atr_close),
                abs(low - self._previous_atr_close),
            )
        if self._atr is None:
            self._atr_seed.append(true_range)
            if len(self._atr_seed) == self.config.atr_period:
                self._atr = mean(self._atr_seed)
            return
        self._atr = (
            self._atr * (self.config.atr_period - 1) + true_range
        ) / self.config.atr_period

    @staticmethod
    def _timestamp(value: object) -> datetime:
        if isinstance(value, datetime):
            return value
        if isinstance(value, str):
            return datetime.fromisoformat(value)
        raise ValueError("timestamp must be an ISO datetime string")

    @staticmethod
    def _number(candle: Mapping[str, object], key: str) -> float:
        try:
            value = float(candle[key])
        except (TypeError, ValueError, KeyError) as error:
            raise ValueError(f"candle {key} must be numeric") from error
        if not isfinite(value):
            raise ValueError(f"candle {key} must be finite")
        return value
