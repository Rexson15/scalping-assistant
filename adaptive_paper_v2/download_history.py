import argparse
import time
from datetime import datetime, time as day_time, timedelta

from candle_store import CandleStore
from instrument_universe import select_instruments
from kite_client import create_kite_client
from settings import IST


REQUEST_DELAY_SECONDS = 0.4


def download(days: int = 7) -> int:
    if days < 1:
        raise ValueError("days must be at least one")
    kite = create_kite_client()
    now = datetime.now(IST)
    universe = select_instruments(kite, now.date())
    start = datetime.combine(
        now.date() - timedelta(days=days),
        day_time(9, 15),
    )
    end = (
        now.replace(second=0, microsecond=0) - timedelta(minutes=1)
    ).replace(tzinfo=None)
    store = CandleStore()
    output = []
    tokens = sorted(universe.metadata)
    for position, token in enumerate(tokens, start=1):
        metadata = universe.metadata[token]
        candles = kite.historical_data(
            token,
            start,
            end,
            "minute",
        )
        for candle in candles:
            timestamp = candle["date"]
            if timestamp.tzinfo is None:
                timestamp = timestamp.replace(tzinfo=IST)
            else:
                timestamp = timestamp.astimezone(IST)
            output.append({
                "timestamp": timestamp.strftime("%Y-%m-%d %H:%M:%S"),
                "instrument_token": token,
                **metadata,
                "open": candle["open"],
                "high": candle["high"],
                "low": candle["low"],
                "close": candle["close"],
                "volume": candle["volume"],
                "tick_updates": 0,
                "partial": 0,
                "closed": 1,
            })
        print(
            f"[{position}/{len(tokens)}] {metadata['symbol']}: "
            f"{len(candles)} candles",
            flush=True,
        )
        if position < len(tokens):
            time.sleep(REQUEST_DELAY_SECONDS)
    if not output:
        raise RuntimeError("Kite returned no historical candles")
    count = store.write_batch(output)
    print(f"Stored {count} historical candle rows in {store.path}")
    return count


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download recent Kite 1-minute candles into SQLite."
    )
    parser.add_argument("--days", type=int, default=7)
    args = parser.parse_args()
    download(args.days)


if __name__ == "__main__":
    main()
