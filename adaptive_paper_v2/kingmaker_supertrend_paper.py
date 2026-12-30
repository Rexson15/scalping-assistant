import csv
import logging
import os
import queue
import threading
import time
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, datetime, time as day_time, timedelta
from pathlib import Path
from typing import Mapping, Sequence

from dotenv import load_dotenv
from kiteconnect import KiteConnect, KiteTicker

from backtest_rexjesusstratergy import (
    DEFAULT_CANDLE_DIR,
    discover_session_files,
)
from candle_store import CandleStore
from instrument_universe import select_instruments
from kingmaker_strategy import (
    ENTRY_CUTOFF as KINGMAKER_ENTRY_CUTOFF,
    ENTRY_START as KINGMAKER_ENTRY_START,
    FORCE_EXIT_TIME,
    IndicatorBar,
    aggregate_bars,
    calculate_indicators,
    entry_side,
    exit_reason,
    traditional_pivots,
)
from live_candles import CandleAggregator
from settings import IST


ROOT_DIR = Path(__file__).resolve().parents[1]
TOKEN_PATH = ROOT_DIR / ".kite_token"
EVENT_FIELDS = (
    "timestamp",
    "strategy",
    "index",
    "event",
    "side",
    "symbol",
    "expiry",
    "strike",
    "lots",
    "lot_size",
    "price",
    "entry_price",
    "pnl_inr",
    "reason",
    "fill_model",
)
LOTS = 2
QUOTE_MAX_AGE = timedelta(seconds=90)
BAR_ARRIVAL_GRACE = timedelta(seconds=10)
BASELINE_ENTRY_CUTOFF = day_time(15, 20)
SESSION_END = day_time(15, 40)
BASELINE_ATR_LENGTH = 22
BASELINE_MULTIPLIER = 3.0
BASELINE_BREAK_BARS = 3

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)
LOGGER = logging.getLogger("kingmaker_supertrend_paper")


@dataclass(frozen=True)
class LtpQuote:
    price: float
    timestamp: datetime


@dataclass
class PaperPosition:
    strategy: str
    index: str
    side: str
    token: int
    symbol: str
    expiry: str
    strike: float
    entry_price: float
    entry_time: datetime
    lot_size: int


def _session_time(value: datetime) -> datetime:
    return value.replace(tzinfo=None)


def baseline_supertrend_directions(
    bars: Sequence[Mapping[str, object]],
) -> list[int | None]:
    size = len(bars)
    true_ranges: list[float] = []
    previous_close: float | None = None
    for bar in bars:
        high = float(bar["high"])
        low = float(bar["low"])
        close = float(bar["close"])
        true_ranges.append(
            high - low
            if previous_close is None
            else max(
                high - low,
                abs(high - previous_close),
                abs(low - previous_close),
            )
        )
        previous_close = close

    atr: list[float | None] = [None] * size
    if size >= BASELINE_ATR_LENGTH:
        atr[BASELINE_ATR_LENGTH - 1] = (
            sum(true_ranges[:BASELINE_ATR_LENGTH]) / BASELINE_ATR_LENGTH
        )
        for index in range(BASELINE_ATR_LENGTH, size):
            previous_atr = atr[index - 1]
            if previous_atr is None:
                continue
            atr[index] = (
                previous_atr * (BASELINE_ATR_LENGTH - 1)
                + true_ranges[index]
            ) / BASELINE_ATR_LENGTH

    long_stop: list[float | None] = [None] * size
    short_stop: list[float | None] = [None] * size
    direction: list[int | None] = [None] * size
    for index, bar in enumerate(bars):
        current_atr = atr[index]
        if current_atr is None:
            continue

        high = float(bar["high"])
        low = float(bar["low"])
        open_price = float(bar["open"])
        close = float(bar["close"])
        midpoint = (high + low) / 2
        basic_long = midpoint - BASELINE_MULTIPLIER * current_atr
        basic_short = midpoint + BASELINE_MULTIPLIER * current_atr
        prior_long = long_stop[index - 1] if index else None
        prior_short = short_stop[index - 1] if index else None
        if prior_long is None:
            prior_long = basic_long
        if prior_short is None:
            prior_short = basic_short

        doji = open_price == close == low == high
        if basic_long > 0:
            if doji:
                basic_long = prior_long
            elif index and float(bars[index - 1]["low"]) > prior_long:
                basic_long = max(basic_long, prior_long)
        else:
            basic_long = prior_long

        if basic_short > 0:
            if doji:
                basic_short = prior_short
            elif index and float(bars[index - 1]["high"]) < prior_short:
                basic_short = min(basic_short, prior_short)
        else:
            basic_short = prior_short

        long_stop[index] = basic_long
        short_stop[index] = basic_short
        prior_direction = direction[index - 1] if index else 1
        if prior_direction is None:
            prior_direction = 1
        if prior_direction == -1 and high > prior_short:
            direction[index] = 1
        elif prior_direction == 1 and low < prior_long:
            direction[index] = -1
        else:
            direction[index] = prior_direction
    return direction


def supertrend_breakout_side(
    bars: Sequence[Mapping[str, object]],
    directions: Sequence[int | None],
    index: int,
) -> str | None:
    if index < BASELINE_BREAK_BARS or index >= len(bars):
        return None
    current_direction = directions[index]
    previous_direction = directions[index - 1]
    if current_direction is None or previous_direction is None:
        return None
    current_time = datetime.fromisoformat(str(bars[index]["timestamp"]))
    previous_time = datetime.fromisoformat(str(bars[index - 1]["timestamp"]))
    if (
        current_time.date() != previous_time.date()
        or current_time - previous_time != timedelta(minutes=5)
    ):
        return None

    side = None
    if previous_direction == -1 and current_direction == 1:
        side = "CE"
    elif previous_direction == 1 and current_direction == -1:
        side = "PE"
    if side is None:
        return None

    previous_bars = bars[index - BASELINE_BREAK_BARS:index]
    previous_times = [
        datetime.fromisoformat(str(bar["timestamp"]))
        for bar in previous_bars
    ]
    if (
        len(previous_bars) != BASELINE_BREAK_BARS
        or any(timestamp.date() != current_time.date() for timestamp in previous_times)
        or any(
            current - previous != timedelta(minutes=5)
            for previous, current in zip(previous_times, previous_times[1:])
        )
        or current_time - previous_times[-1] != timedelta(minutes=5)
    ):
        return None

    close = float(bars[index]["close"])
    if side == "CE" and close > max(float(bar["high"]) for bar in previous_bars):
        return "CE"
    if side == "PE" and close < min(float(bar["low"]) for bar in previous_bars):
        return "PE"
    return None


class StrategyPaperMonitor:
    def __init__(
        self,
        *,
        today: date,
        started_at: datetime,
        metadata: dict[int, dict[str, object]],
        option_tokens: Sequence[int],
        index_history: dict[str, list[dict[str, str]]],
        seed_quotes: dict[int, LtpQuote],
        pivots: dict[str, tuple[float, float]],
        event_path: Path,
    ) -> None:
        self.today = today
        self.started_at = started_at
        self.metadata = metadata
        self.option_tokens = tuple(option_tokens)
        self.index_history = index_history
        self.latest_quotes = seed_quotes
        self.pivots = pivots
        self.event_path = event_path
        self.positions: dict[tuple[str, str], PaperPosition] = {}
        self.latest_timestamp: dict[str, datetime] = {}
        self.quote_lock = threading.Lock()
        self.event_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.event_path.exists() or self.event_path.stat().st_size == 0:
            with self.event_path.open("w", newline="", encoding="utf-8") as file:
                csv.DictWriter(file, fieldnames=EVENT_FIELDS).writeheader()

        for index in ("NIFTY", "SENSEX"):
            bars = aggregate_bars(index_history[index], 5)
            self.latest_timestamp[index] = (
                datetime.fromisoformat(str(bars[-1]["timestamp"]))
                if bars
                else _session_time(started_at)
            )

    def update_quotes(self, quotes: dict[int, LtpQuote]) -> None:
        with self.quote_lock:
            self.latest_quotes.update(quotes)

    def process_closed_rows(
        self,
        rows: Sequence[dict[str, object]],
        store: CandleStore,
    ) -> None:
        if not rows:
            return
        store.write_batch(rows)
        for row in rows:
            if row.get("partial") or row.get("option_type") != "INDEX":
                continue
            index = str(row["index"])
            if index not in self.index_history:
                continue
            self.index_history[index].append({
                key: str(value)
                for key, value in row.items()
                if key != "closed"
            })

    def _quote_for(self, token: int, now: datetime) -> LtpQuote | None:
        with self.quote_lock:
            quote = self.latest_quotes.get(token)
        if quote is None:
            return None
        age = now - quote.timestamp
        if age < -timedelta(seconds=5) or age > QUOTE_MAX_AGE:
            return None
        return quote

    def _select_option(
        self,
        *,
        strategy: str,
        index: str,
        side: str,
        spot: float,
        now: datetime,
    ) -> tuple[int, dict[str, object], LtpQuote] | None:
        candidates = []
        for token in self.option_tokens:
            metadata = self.metadata[token]
            if (
                metadata["index"] != index
                or metadata["option_type"] != side
            ):
                continue
            quote = self._quote_for(token, now)
            if quote is None:
                continue
            strike = float(metadata["strike"])
            if strategy == "Kingmaker":
                target = spot * 0.01
                rank = (abs(quote.price - target), abs(strike - spot))
            else:
                rank = (abs(strike - spot), abs(quote.price - spot * 0.01))
            candidates.append((rank, str(metadata["symbol"]), token, metadata, quote))
        if not candidates:
            return None
        _, _, token, metadata, quote = min(candidates, key=lambda row: (row[0], row[1]))
        return token, metadata, quote

    def _write_event(
        self,
        *,
        strategy: str,
        index: str,
        event: str,
        side: str = "",
        symbol: str = "",
        expiry: str = "",
        strike: str | float = "",
        lot_size: int | str = "",
        price: float | str = "",
        entry_price: float | str = "",
        pnl: float | str = "",
        reason: str = "",
    ) -> None:
        row = {
            "timestamp": datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S"),
            "strategy": strategy,
            "index": index,
            "event": event,
            "side": side,
            "symbol": symbol,
            "expiry": expiry,
            "strike": strike,
            "lots": LOTS if event in ("OPEN", "CLOSE", "MARK") else "",
            "lot_size": lot_size,
            "price": price,
            "entry_price": entry_price,
            "pnl_inr": pnl,
            "reason": reason,
            "fill_model": "LTP estimate",
        }
        with self.event_path.open("a", newline="", encoding="utf-8") as file:
            csv.DictWriter(file, fieldnames=EVENT_FIELDS).writerow(row)

    def _open(
        self,
        *,
        strategy: str,
        index: str,
        side: str,
        spot: float,
        signal_time: datetime,
        now: datetime,
    ) -> bool:
        key = (strategy, index)
        selection = self._select_option(
            strategy=strategy,
            index=index,
            side=side,
            spot=spot,
            now=now,
        )
        if selection is None:
            self._write_event(
                strategy=strategy,
                index=index,
                event="SKIP",
                side=side,
                reason="No fresh LTP for an eligible option",
            )
            LOGGER.warning(
                "%s %s %s signal skipped: no fresh option LTP",
                strategy,
                index,
                side,
            )
            return False
        token, metadata, quote = selection
        lot_size = int(float(metadata.get("lot_size") or 0))
        if lot_size <= 0:
            raise ValueError(f"Invalid lot size for {metadata['symbol']}")
        position = PaperPosition(
            strategy=strategy,
            index=index,
            side=side,
            token=token,
            symbol=str(metadata["symbol"]),
            expiry=str(metadata["expiry"]),
            strike=float(metadata["strike"]),
            entry_price=quote.price,
            entry_time=now,
            lot_size=lot_size,
        )
        self.positions[key] = position
        self._write_event(
            strategy=strategy,
            index=index,
            event="OPEN",
            side=side,
            symbol=position.symbol,
            expiry=position.expiry,
            strike=position.strike,
            lot_size=position.lot_size,
            price=position.entry_price,
            entry_price=position.entry_price,
            reason=f"Signal bar {signal_time:%H:%M}; spot {spot:.2f}",
        )
        LOGGER.info(
            "PAPER OPEN %s %s %s %s at LTP %.2f (%d lots)",
            strategy,
            index,
            side,
            position.symbol,
            position.entry_price,
            LOTS,
        )
        return True

    def _close(
        self,
        key: tuple[str, str],
        *,
        now: datetime,
        reason: str,
        allow_stale: bool = False,
    ) -> bool:
        position = self.positions.get(key)
        if position is None:
            return False
        quote = self._quote_for(position.token, now)
        stale = False
        if quote is None and allow_stale:
            with self.quote_lock:
                quote = self.latest_quotes.get(position.token)
            stale = quote is not None
        if quote is None:
            LOGGER.warning(
                "%s %s exit waiting for an option LTP",
                position.strategy,
                position.symbol,
            )
            return False
        pnl = (
            quote.price - position.entry_price
        ) * position.lot_size * LOTS
        final_reason = f"{reason}; stale LTP" if stale else reason
        self._write_event(
            strategy=position.strategy,
            index=position.index,
            event="CLOSE",
            side=position.side,
            symbol=position.symbol,
            expiry=position.expiry,
            strike=position.strike,
            lot_size=position.lot_size,
            price=quote.price,
            entry_price=position.entry_price,
            pnl=f"{pnl:.2f}",
            reason=final_reason,
        )
        LOGGER.info(
            "PAPER CLOSE %s %s %s at LTP %.2f; gross P&L %.2f (%s)",
            position.strategy,
            position.index,
            position.symbol,
            quote.price,
            pnl,
            final_reason,
        )
        del self.positions[key]
        return True

    def _mark_positions(self, now: datetime) -> None:
        for position in self.positions.values():
            quote = self._quote_for(position.token, now)
            if quote is None:
                continue
            pnl = (
                quote.price - position.entry_price
            ) * position.lot_size * LOTS
            self._write_event(
                strategy=position.strategy,
                index=position.index,
                event="MARK",
                side=position.side,
                symbol=position.symbol,
                expiry=position.expiry,
                strike=position.strike,
                lot_size=position.lot_size,
                price=quote.price,
                entry_price=position.entry_price,
                pnl=f"{pnl:.2f}",
                reason="Indicative LTP mark; unrealized",
            )

    def process_ready_bars(self, now: datetime) -> None:
        ready_before = _session_time(now - BAR_ARRIVAL_GRACE)
        processed_bar = False
        for index in ("NIFTY", "SENSEX"):
            one_minute = self.index_history[index]
            five_minute = aggregate_bars(one_minute, 5)
            indicators = calculate_indicators(five_minute)
            baseline_directions = baseline_supertrend_directions(five_minute)
            for position, indicator in enumerate(indicators):
                timestamp = indicator.timestamp
                if timestamp <= self.latest_timestamp[index]:
                    continue
                if timestamp <= _session_time(self.started_at):
                    self.latest_timestamp[index] = timestamp
                    continue
                if timestamp > ready_before:
                    continue
                if timestamp.date() != self.today:
                    self.latest_timestamp[index] = timestamp
                    continue
                self._process_bar(
                    index=index,
                    bar=indicator,
                    five_minute=five_minute,
                    baseline_directions=baseline_directions,
                    bar_index=position,
                    now=now,
                )
                self.latest_timestamp[index] = timestamp
                processed_bar = True
        if processed_bar:
            self._mark_positions(now)

    def _process_bar(
        self,
        *,
        index: str,
        bar: IndicatorBar,
        five_minute: Sequence[Mapping[str, object]],
        baseline_directions: Sequence[int | None],
        bar_index: int,
        now: datetime,
    ) -> None:
        timestamp = bar.timestamp
        king_key = ("Kingmaker", index)
        baseline_key = ("SuperTrend+3bar", index)
        exited: set[tuple[str, str]] = set()

        if king_key in self.positions:
            reason = exit_reason(self.positions[king_key].side, bar)
            if timestamp.time() >= FORCE_EXIT_TIME:
                reason = "15:20 time exit"
            if reason and self._close(king_key, now=now, reason=reason):
                exited.add(king_key)
        if baseline_key in self.positions:
            direction = baseline_directions[bar_index]
            side = self.positions[baseline_key].side
            opposing = (
                (side == "CE" and direction == -1)
                or (side == "PE" and direction == 1)
            )
            reason = "Opposite SuperTrend flip" if opposing else ""
            if timestamp.time() >= FORCE_EXIT_TIME:
                reason = "15:20 time exit"
            if reason and self._close(baseline_key, now=now, reason=reason):
                exited.add(baseline_key)

        if timestamp.time() >= FORCE_EXIT_TIME:
            return

        if (
            king_key not in self.positions
            and king_key not in exited
            and KINGMAKER_ENTRY_START <= timestamp.time() < KINGMAKER_ENTRY_CUTOFF
        ):
            levels = self.pivots.get(index)
            if levels is not None:
                side = entry_side(
                    bar,
                    resistance_1=levels[0],
                    support_1=levels[1],
                )
                if side is not None:
                    self._open(
                        strategy="Kingmaker",
                        index=index,
                        side=side,
                        spot=bar.close,
                        signal_time=timestamp,
                        now=now,
                    )

        if baseline_key in self.positions or baseline_key in exited:
            return
        if not (KINGMAKER_ENTRY_START <= timestamp.time() < BASELINE_ENTRY_CUTOFF):
            return
        side = supertrend_breakout_side(
            five_minute,
            baseline_directions,
            bar_index,
        )
        if side is not None:
            self._open(
                strategy="SuperTrend+3bar",
                index=index,
                side=side,
                spot=bar.close,
                signal_time=timestamp,
                now=now,
            )

    def force_time_exits(self, now: datetime) -> None:
        if now.time().replace(tzinfo=None) < FORCE_EXIT_TIME:
            return
        for key in list(self.positions):
            self._close(
                key,
                now=now,
                reason="15:20 time exit",
                allow_stale=True,
            )

    def close_remaining(self, now: datetime, reason: str) -> None:
        for key in list(self.positions):
            self._close(key, now=now, reason=reason, allow_stale=True)


def _load_seed_data(
    today: date,
) -> tuple[
    dict[str, list[dict[str, str]]],
    dict[int, LtpQuote],
    dict[str, tuple[float, float]],
]:
    sessions = discover_session_files(DEFAULT_CANDLE_DIR)
    if not sessions:
        raise FileNotFoundError(f"No daily candle files in {DEFAULT_CANDLE_DIR}")

    index_history: dict[str, list[dict[str, str]]] = {
        "NIFTY": [],
        "SENSEX": [],
    }
    previous_session_rows: dict[str, list[dict[str, str]]] = {
        "NIFTY": [],
        "SENSEX": [],
    }
    current_quotes: dict[int, LtpQuote] = {}
    prior_complete = [
        session_date
        for session_date, _, complete in sessions
        if session_date < today and complete
    ]
    if not prior_complete:
        raise RuntimeError("No previous complete session is available for pivots")
    pivot_date = max(prior_complete)

    for session_date, path, _ in sessions:
        with path.open(newline="", encoding="utf-8-sig") as file:
            for row in csv.DictReader(file):
                option_type = row.get("option_type", "")
                if option_type == "INDEX":
                    index = row.get("index", "")
                    if index in index_history and row.get("partial", "0") == "0":
                        index_history[index].append(row)
                        if session_date == pivot_date:
                            previous_session_rows[index].append(row)
                elif session_date == today and option_type in ("CE", "PE"):
                    try:
                        token = int(row["instrument_token"])
                        price = float(row["close"])
                        timestamp = datetime.fromisoformat(row["timestamp"])
                    except (KeyError, TypeError, ValueError):
                        continue
                    if timestamp.tzinfo is None:
                        timestamp = timestamp.replace(tzinfo=IST)
                    current_quotes[token] = LtpQuote(price, timestamp)

    pivots = {}
    for index in ("NIFTY", "SENSEX"):
        if not previous_session_rows[index]:
            raise RuntimeError(
                f"No {index} bars found for prior complete session {pivot_date}"
            )
        _, resistance_1, support_1 = traditional_pivots(
            previous_session_rows[index]
        )
        pivots[index] = (resistance_1, support_1)

    for rows in index_history.values():
        rows.sort(key=lambda row: row["timestamp"])
    return index_history, current_quotes, pivots


def run() -> None:
    today = datetime.now(IST).date()
    load_dotenv(ROOT_DIR / ".env")
    api_key = os.getenv("KITE_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("KITE_API_KEY is missing from the workspace .env")
    if not TOKEN_PATH.exists():
        raise FileNotFoundError(
            f"Kite access token missing at {TOKEN_PATH}; run main.py first"
        )
    access_token = TOKEN_PATH.read_text(encoding="utf-8").strip()
    if not access_token:
        raise RuntimeError("Kite access token is empty; run main.py again")

    kite = KiteConnect(api_key=api_key)
    kite.set_access_token(access_token)
    universe = select_instruments(kite, today)
    index_history, seed_quotes, pivots = _load_seed_data(today)
    started_at = datetime.now(IST)
    event_path = (
        Path(__file__).resolve().parent
        / "data"
        / f"kingmaker_supertrend_paper_{today:%Y%m%d}.csv"
    )
    monitor = StrategyPaperMonitor(
        today=today,
        started_at=started_at,
        metadata=universe.metadata,
        option_tokens=universe.option_tokens,
        index_history=index_history,
        seed_quotes=seed_quotes,
        pivots=pivots,
        event_path=event_path,
    )
    store = CandleStore()
    aggregator = CandleAggregator(universe.metadata)
    ticker = KiteTicker(api_key, access_token)
    previous_volumes: dict[int, int] = {}
    closed_rows: queue.Queue[dict[str, object]] = queue.Queue()
    stop_event = threading.Event()
    def on_connect(ws, response) -> None:
        previous_volumes.clear()
        aggregator.partial_next.update(universe.metadata)
        ws.subscribe(list(universe.metadata))
        ws.set_mode(ws.MODE_QUOTE, list(universe.option_tokens))
        ws.set_mode(ws.MODE_FULL, list(universe.index_tokens))
        LOGGER.info(
            "Connected paper-only feed: %d options, 2 indices; no broker orders",
            len(universe.option_tokens),
        )

    def on_ticks(ws, ticks) -> None:
        received_at = datetime.now(IST)
        quotes = {}
        for tick in ticks:
            token = int(tick.get("instrument_token") or 0)
            metadata = universe.metadata.get(token)
            if metadata is None:
                continue
            price = float(tick.get("last_price") or 0)
            if price <= 0:
                continue
            event_time = received_at
            volume_delta = 0.0
            if metadata["option_type"] == "INDEX":
                exchange_time = tick.get("exchange_timestamp")
                if isinstance(exchange_time, datetime):
                    event_time = (
                        exchange_time.replace(tzinfo=IST)
                        if exchange_time.tzinfo is None
                        else exchange_time.astimezone(IST)
                    )
            else:
                cumulative = tick.get("volume_traded")
                if cumulative is not None:
                    cumulative = int(cumulative)
                    previous = previous_volumes.get(token)
                    if previous is not None and cumulative >= previous:
                        volume_delta = cumulative - previous
                    previous_volumes[token] = cumulative
                quotes[token] = LtpQuote(price, received_at)
            for row in aggregator.add_tick(
                token,
                price,
                volume_delta,
                event_time,
            ):
                closed_rows.put(row)
        if quotes:
            monitor.update_quotes(quotes)

    def on_error(ws, code, reason) -> None:
        LOGGER.error("Kite ticker error %s: %s", code, reason)

    def on_close(ws, code, reason) -> None:
        partial = aggregator.flush_open_as_partial()
        if partial:
            store.write_batch(partial)
        LOGGER.warning("Kite ticker closed (%s): %s", code, reason)

    def on_reconnect(ws, attempts) -> None:
        LOGGER.warning("Kite ticker reconnecting, attempt %s", attempts)

    def on_noreconnect(ws) -> None:
        LOGGER.error("Kite ticker stopped retrying")
        stop_event.set()

    ticker.on_connect = on_connect
    ticker.on_ticks = on_ticks
    ticker.on_error = on_error
    ticker.on_close = on_close
    ticker.on_reconnect = on_reconnect
    ticker.on_noreconnect = on_noreconnect

    LOGGER.info(
        "Paper monitor starting at %s; lots=%d per strategy/index; "
        "fills and marks use LTP estimates",
        started_at.strftime("%H:%M:%S"),
        LOTS,
    )
    LOGGER.info("Event log: %s", event_path)
    LOGGER.info("Pivots use previous complete session; no morning trades replayed")
    ticker.connect(threaded=True)
    try:
        while not stop_event.wait(1):
            for row in aggregator.flush_expired(datetime.now(IST)):
                closed_rows.put(row)
            batch = []
            while True:
                try:
                    batch.append(closed_rows.get_nowait())
                except queue.Empty:
                    break
            monitor.process_closed_rows(batch, store)
            now = datetime.now(IST)
            monitor.process_ready_bars(now)
            monitor.force_time_exits(now)
            if now.date() == today and now.time().replace(tzinfo=None) >= SESSION_END:
                monitor.close_remaining(now, "Session end")
                LOGGER.info("Market session ended; paper monitor stopping")
                break
    except KeyboardInterrupt:
        LOGGER.info("Stopping paper monitor; no live orders were placed")
        monitor.close_remaining(datetime.now(IST), "Manual stop")
    finally:
        ticker.close()
        partial = aggregator.flush_open_as_partial()
        if partial:
            store.write_batch(partial)


if __name__ == "__main__":
    run()
