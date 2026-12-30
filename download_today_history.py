import csv
import os
import time
from datetime import datetime, time as dt_time
from pathlib import Path
from zoneinfo import ZoneInfo

from dotenv import load_dotenv
from kiteconnect import KiteConnect


BASE_DIR = Path(__file__).resolve().parent
CANDLE_DIR = BASE_DIR / "data" / "candles"
TOKEN_FILE = BASE_DIR / ".kite_token"
IST = ZoneInfo("Asia/Kolkata")
REQUEST_DELAY_SECONDS = 0.4

CSV_FIELDS = [
    "timestamp",
    "instrument_token",
    "index",
    "symbol",
    "expiry",
    "strike",
    "option_type",
    "is_future",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "tick_updates",
    "partial",
]


def _latest_history_file() -> Path:
    files = sorted(CANDLE_DIR.glob("historical_1minute_*.csv"))
    if not files:
        raise FileNotFoundError(
            f"No instrument history seed found in {CANDLE_DIR}; "
            "run download_history.py first."
        )
    return files[-1]


def main() -> None:
    load_dotenv(BASE_DIR / ".env")
    api_key = os.getenv("KITE_API_KEY")
    if not api_key:
        raise RuntimeError("KITE_API_KEY missing from .env")
    if not TOKEN_FILE.exists():
        raise FileNotFoundError("Access token missing. Run python main.py first.")

    access_token = TOKEN_FILE.read_text(encoding="utf-8").strip()
    if not access_token:
        raise RuntimeError("Access token file is empty")

    source_file = _latest_history_file()
    with open(source_file, "r", newline="", encoding="utf-8") as file:
        seed_rows = list(csv.DictReader(file))
    metadata = {}
    for row in seed_rows:
        token = row.get("instrument_token")
        if token:
            metadata[token] = row
    if not metadata:
        raise ValueError(f"No instruments found in {source_file}")

    kite = KiteConnect(api_key=api_key)
    kite.set_access_token(access_token)

    now = datetime.now(IST)
    start = datetime.combine(now.date(), dt_time(9, 15))
    end = now.replace(tzinfo=None)
    rows = []

    print(
        f"Downloading today's 1-minute candles for {len(metadata)} seeded "
        f"instruments from {start} through {end}..."
    )

    for position, (token, instrument) in enumerate(metadata.items(), start=1):
        try:
            candles = kite.historical_data(
                int(token),
                start,
                end,
                "minute",
            )
        except Exception as error:
            raise RuntimeError(
                f"History request failed for {instrument['symbol']} "
                f"(token {token}): {error}"
            ) from error

        for candle in candles:
            rows.append({
                "timestamp": candle["date"].astimezone(IST).strftime(
                    "%Y-%m-%d %H:%M:%S"
                ),
                "instrument_token": token,
                "index": instrument["index"],
                "symbol": instrument["symbol"],
                "expiry": instrument["expiry"],
                "strike": instrument["strike"],
                "option_type": instrument["option_type"],
                "is_future": instrument.get("is_future", 0),
                "open": candle["open"],
                "high": candle["high"],
                "low": candle["low"],
                "close": candle["close"],
                "volume": candle["volume"],
                "tick_updates": "",
                "partial": 0,
            })

        print(
            f"[{position}/{len(metadata)}] {instrument['symbol']}: "
            f"{len(candles)} candles"
        )
        if position < len(metadata):
            time.sleep(REQUEST_DELAY_SECONDS)

    if not rows:
        raise RuntimeError("Kite returned no candles for today's session")

    output_file = CANDLE_DIR / f"today_1minute_{now.date():%Y%m%d}.csv"
    rows.sort(key=lambda row: (
        row["timestamp"],
        int(row["instrument_token"]),
    ))
    with open(output_file, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved {len(rows)} today's candles to {output_file}")


if __name__ == "__main__":
    main()
