import csv
import os
import time
from datetime import date, datetime, time as dt_time
from pathlib import Path
from zoneinfo import ZoneInfo

from dotenv import load_dotenv
from kiteconnect import KiteConnect


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
CANDLE_DIR = DATA_DIR / "candles"
TOKEN_FILE = BASE_DIR / ".kite_token"

IST = ZoneInfo("Asia/Kolkata")
REQUEST_DELAY_SECONDS = 0.45
CHECKPOINT_EVERY = 50

INDEX_CONFIG = {
    "NIFTY": {
        "exchange": "NFO",
        "quote": "NSE:NIFTY 50",
    },
    "SENSEX": {
        "exchange": "BFO",
        "quote": "BSE:SENSEX",
    },
}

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


def parse_date(value):
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        try:
            return date.fromisoformat(value.strip()[:10])
        except ValueError:
            return None
    return None


def write_rows(path: Path, rows: list[dict[str, object]]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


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

    kite = KiteConnect(api_key=api_key)
    kite.set_access_token(access_token)

    today = datetime.now(IST).date()
    quotes = kite.ltp([
        config["quote"] for config in INDEX_CONFIG.values()
    ] + ["NSE:INDIA VIX"])
    instruments = kite.instruments()

    metadata = {}
    vix_quote = quotes.get("NSE:INDIA VIX")
    if vix_quote:
        vix_token = int(vix_quote["instrument_token"])
        metadata[vix_token] = {
            "index": "NIFTY",
            "symbol": "INDIA VIX",
            "expiry": "",
            "strike": "",
            "option_type": "VIX",
            "is_future": 0,
        }
    for index_name, config in INDEX_CONFIG.items():
        quote = quotes.get(config["quote"])
        if not quote:
            raise RuntimeError(f"Could not retrieve {index_name} index token")

        index_token = int(quote["instrument_token"])
        metadata[index_token] = {
            "index": index_name,
            "symbol": index_name,
            "expiry": "",
            "strike": "",
            "option_type": "INDEX",
            "is_future": 0,
        }

        eligible = []
        for item in instruments:
            expiry = parse_date(item.get("expiry"))
            if (
                item.get("exchange") == config["exchange"]
                and item.get("name") == index_name
                and item.get("instrument_type") in ("CE", "PE")
                and expiry is not None
                and expiry >= today
                and float(item.get("strike") or 0) > 0
            ):
                eligible.append((item, expiry))

        if not eligible:
            raise RuntimeError(
                f"No current expiry options found for {index_name}"
            )

        nearest_expiry = min(expiry for _, expiry in eligible)
        expiry_contracts = [
            item for item, expiry in eligible if expiry == nearest_expiry
        ]
        for item in expiry_contracts:
            token = int(item["instrument_token"])
            metadata[token] = {
                "index": index_name,
                "symbol": item["tradingsymbol"],
                "expiry": nearest_expiry.isoformat(),
                "strike": float(item["strike"]),
                "option_type": item["instrument_type"],
                "is_future": 0,
            }

        print(
            f"{index_name}: expiry={nearest_expiry}, "
            f"contracts={len(expiry_contracts)}"
        )

    start = datetime.combine(today, dt_time(9, 15))
    end = datetime.combine(today, dt_time(15, 40))
    output_file = CANDLE_DIR / f"market_day_1minute_{today:%Y%m%d}.csv"
    partial_file = output_file.with_name(
        f"{output_file.stem}.partial.csv"
    )
    rows = []
    tokens = sorted(metadata)

    print(
        f"Requesting full-session 1-minute history for {len(tokens)} "
        f"instruments: {start} through {end}"
    )

    for position, token in enumerate(tokens, start=1):
        instrument = metadata[token]
        try:
            candles = kite.historical_data(
                token,
                start,
                end,
                "minute",
            )
        except Exception as error:
            if rows:
                rows.sort(key=lambda row: (
                    row["timestamp"],
                    int(row["instrument_token"]),
                ))
                write_rows(partial_file, rows)
                print(f"Partial download saved to {partial_file}")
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
                **instrument,
                "open": candle["open"],
                "high": candle["high"],
                "low": candle["low"],
                "close": candle["close"],
                "volume": candle["volume"],
                "tick_updates": "",
                "partial": 0,
            })

        if position % 25 == 0 or position == len(tokens):
            print(
                f"[{position}/{len(tokens)}] "
                f"{len(rows)} candles retrieved"
            )
        if position % CHECKPOINT_EVERY == 0:
            checkpoint_rows = sorted(rows, key=lambda row: (
                row["timestamp"],
                int(row["instrument_token"]),
            ))
            write_rows(partial_file, checkpoint_rows)
        if position < len(tokens):
            time.sleep(REQUEST_DELAY_SECONDS)

    if not rows:
        raise RuntimeError("Kite returned no full-session candle data")

    rows.sort(key=lambda row: (
        row["timestamp"],
        int(row["instrument_token"]),
    ))
    write_rows(output_file, rows)
    if partial_file.exists():
        partial_file.unlink()

    print(f"Saved {len(rows)} candles across {len(tokens)} instruments")
    print("Output:", output_file)


if __name__ == "__main__":
    main()
