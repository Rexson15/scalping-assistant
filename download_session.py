import csv
import os
import time
from datetime import date, datetime, time as dt_time
from pathlib import Path
from zoneinfo import ZoneInfo

from dotenv import load_dotenv
from kiteconnect import KiteConnect


BASE_DIR = Path(__file__).resolve().parent
CANDLE_DIR = BASE_DIR / "data" / "candles"
TOKEN_FILE = BASE_DIR / ".kite_token"
IST = ZoneInfo("Asia/Kolkata")

INDEX_CONFIG = {
    "NIFTY": {"exchange": "NFO", "quote": "NSE:NIFTY 50"},
    "SENSEX": {"exchange": "BFO", "quote": "BSE:SENSEX"},
}

CSV_FIELDS = [
    "timestamp", "instrument_token", "index", "symbol", "expiry",
    "strike", "option_type", "open", "high", "low", "close",
    "volume", "tick_updates", "partial",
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


def main():
    if not len(__import__("sys").argv) == 2:
        raise SystemExit("Usage: python download_session.py YYYY-MM-DD")

    session_date = date.fromisoformat(__import__("sys").argv[1])
    load_dotenv(BASE_DIR / ".env")
    api_key = os.getenv("KITE_API_KEY")
    if not api_key:
        raise RuntimeError("KITE_API_KEY missing from .env")
    if not TOKEN_FILE.exists():
        raise FileNotFoundError("Access token missing. Run python main.py first.")

    kite = KiteConnect(api_key=api_key)
    kite.set_access_token(TOKEN_FILE.read_text(encoding="utf-8").strip())

    if not any(
        datetime.combine(session_date, dt_time(9, 15)).weekday() == weekday
        for weekday in range(5)
    ):
        raise RuntimeError("The requested date is a weekend")

    instruments = kite.instruments()
    quotes = kite.ltp([
        config["quote"] for config in INDEX_CONFIG.values()
    ])
    metadata = {}

    for index_name, config in INDEX_CONFIG.items():
        quote = quotes.get(config["quote"])
        if not quote:
            raise RuntimeError(f"Could not retrieve {index_name}")
        index_token = int(quote["instrument_token"])
        metadata[index_token] = {
            "index": index_name,
            "symbol": index_name,
            "expiry": "",
            "strike": "",
            "option_type": "INDEX",
        }

        eligible = []
        for item in instruments:
            expiry = parse_date(item.get("expiry"))
            if (
                item.get("exchange") == config["exchange"]
                and item.get("name") == index_name
                and item.get("instrument_type") in ("CE", "PE")
                and expiry is not None
                and expiry >= session_date
                and float(item.get("strike") or 0) > 0
            ):
                eligible.append((item, expiry))
        if not eligible:
            raise RuntimeError(f"No options for {index_name}")

        nearest_expiry = min(expiry for _, expiry in eligible)
        contracts = [
            item for item, expiry in eligible if expiry == nearest_expiry
        ]
        for item in contracts:
            token = int(item["instrument_token"])
            metadata[token] = {
                "index": index_name,
                "symbol": item["tradingsymbol"],
                "expiry": nearest_expiry.isoformat(),
                "strike": float(item["strike"]),
                "option_type": item["instrument_type"],
            }
        print(
            f"{index_name}: expiry={nearest_expiry}, "
            f"contracts={len(contracts)}"
        )

    start = datetime.combine(session_date, dt_time(9, 15))
    end = datetime.combine(session_date, dt_time(15, 40))
    rows = []
    total = len(metadata)
    for position, (token, instrument) in enumerate(metadata.items(), start=1):
        try:
            candles = kite.historical_data(
                token,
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
                **instrument,
                "open": candle["open"],
                "high": candle["high"],
                "low": candle["low"],
                "close": candle["close"],
                "volume": candle["volume"],
                "tick_updates": "",
                "partial": 0,
            })
        if position % 25 == 0 or position == total:
            print(f"[{position}/{total}] candles={len(rows)}")
        if position < total:
            time.sleep(0.45)

    CANDLE_DIR.mkdir(parents=True, exist_ok=True)
    output_file = CANDLE_DIR / f"market_day_1minute_{session_date:%Y%m%d}.csv"
    rows.sort(key=lambda row: (
        row["timestamp"],
        int(row["instrument_token"]),
    ))
    with open(output_file, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {len(rows)} candles to {output_file}")


if __name__ == "__main__":
    main()
