import logging
import threading
import time
from datetime import datetime, time as day_time

from kiteconnect import KiteTicker

from candle_store import CandleStore
from instrument_universe import select_instruments
from kite_client import api_key, create_kite_client
from settings import IST


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)
LOGGER = logging.getLogger("adaptive_paper_v2.candles")


def _market_open(timestamp: datetime) -> bool:
    return (
        timestamp.weekday() < 5
        and day_time(9, 15) <= timestamp.time().replace(tzinfo=None)
        < day_time(15, 40)
    )


class CandleAggregator:
    def __init__(self, metadata: dict[int, dict[str, object]]) -> None:
        self.metadata = metadata
        self.current: dict[int, dict[str, object]] = {}
        self.last_finalized: dict[int, datetime] = {}
        self.partial_next = set(metadata)
        self.lock = threading.Lock()

    def add_tick(
        self,
        token: int,
        price: float,
        volume_delta: float,
        timestamp: datetime,
    ) -> list[dict[str, object]]:
        if price <= 0 or token not in self.metadata or not _market_open(timestamp):
            return []
        if timestamp.tzinfo is None:
            timestamp = timestamp.replace(tzinfo=IST)
        else:
            timestamp = timestamp.astimezone(IST)
        minute = timestamp.replace(second=0, microsecond=0)
        result = []
        with self.lock:
            if minute <= self.last_finalized.get(token, datetime.min.replace(tzinfo=IST)):
                return []
            existing = self.current.get(token)
            if existing is not None:
                old_minute = existing["_minute"]
                if minute < old_minute:
                    return []
                if minute > old_minute:
                    result.append(self._close(existing, partial=False))
                    self.last_finalized[token] = old_minute
                    del self.current[token]
            if token not in self.current:
                metadata = self.metadata[token]
                self.current[token] = {
                    "_minute": minute,
                    "timestamp": minute.strftime("%Y-%m-%d %H:%M:%S"),
                    "instrument_token": token,
                    **metadata,
                    "open": price,
                    "high": price,
                    "low": price,
                    "close": price,
                    "volume": max(0.0, volume_delta),
                    "tick_updates": 1,
                    "partial": int(token in self.partial_next),
                }
                self.partial_next.discard(token)
            else:
                bar = self.current[token]
                bar["high"] = max(float(bar["high"]), price)
                bar["low"] = min(float(bar["low"]), price)
                bar["close"] = price
                bar["volume"] = float(bar["volume"]) + max(0.0, volume_delta)
                bar["tick_updates"] = int(bar["tick_updates"]) + 1
        return result

    @staticmethod
    def _close(
        bar: dict[str, object],
        *,
        partial: bool,
    ) -> dict[str, object]:
        row = {key: value for key, value in bar.items() if key != "_minute"}
        row["partial"] = int(bool(row["partial"]) or partial)
        row["closed"] = 1
        return row

    def flush_expired(self, now: datetime) -> list[dict[str, object]]:
        minute_now = now.replace(second=0, microsecond=0)
        result = []
        with self.lock:
            expired = [
                (token, bar)
                for token, bar in self.current.items()
                if bar["_minute"] < minute_now
            ]
            for token, bar in expired:
                result.append(self._close(bar, partial=False))
                self.last_finalized[token] = bar["_minute"]
                del self.current[token]
        return result

    def flush_open_as_partial(self) -> list[dict[str, object]]:
        result = []
        with self.lock:
            for token, bar in list(self.current.items()):
                result.append(self._close(bar, partial=True))
                self.last_finalized[token] = bar["_minute"]
                del self.current[token]
                self.partial_next.add(token)
        return result


def run() -> None:
    kite = create_kite_client()
    now = datetime.now(IST)
    universe = select_instruments(kite, now.date())
    store = CandleStore()
    aggregator = CandleAggregator(universe.metadata)
    ticker = KiteTicker(api_key(), kite.access_token)
    previous_volumes: dict[int, int] = {}
    stop_event = threading.Event()

    def on_connect(ws, response) -> None:
        previous_volumes.clear()
        aggregator.partial_next.update(universe.metadata)
        ws.subscribe(list(universe.metadata))
        ws.set_mode(ws.MODE_QUOTE, list(universe.option_tokens))
        ws.set_mode(ws.MODE_FULL, list(universe.index_tokens))
        LOGGER.info(
            "Connected; subscribed to %d instruments",
            len(universe.metadata),
        )

    def on_ticks(ws, ticks) -> None:
        received_at = datetime.now(IST)
        batch = []
        for tick in ticks:
            token = int(tick.get("instrument_token") or 0)
            metadata = universe.metadata.get(token)
            if metadata is None:
                continue
            price = float(tick.get("last_price") or 0)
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
            batch.extend(
                aggregator.add_tick(
                    token,
                    price,
                    volume_delta,
                    event_time,
                )
            )
        if batch:
            store.write_batch(batch)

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
        "Paper-only candle collector; no order APIs. SQLite: %s",
        store.path,
    )
    try:
        ticker.connect(threaded=True)
        while not stop_event.wait(1):
            expired = aggregator.flush_expired(datetime.now(IST))
            if expired:
                store.write_batch(expired)
            if datetime.now(IST).time() >= day_time(15, 40):
                break
    except KeyboardInterrupt:
        LOGGER.info("Stopping candle collector")
    finally:
        ticker.close()
        partial = aggregator.flush_open_as_partial()
        if partial:
            store.write_batch(partial)
        LOGGER.info("Candle collector stopped")


if __name__ == "__main__":
    run()
