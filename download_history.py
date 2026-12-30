import csv
import os
import time
from datetime import date, datetime, time as dt_time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from dotenv import load_dotenv
from kiteconnect import KiteConnect


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
CANDLE_DIR = DATA_DIR / "candles"
TOKEN_FILE = BASE_DIR / ".kite_token"

IST = ZoneInfo("Asia/Kolkata")
LOOKBACK_DAYS = 45
# Seed a wider band so contracts entering the live ±300-point range stay warm.
HISTORY_WARMUP_BUFFER = 600.0
REQUEST_DELAY_SECONDS = 0.4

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


def main():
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

    selected = {}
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
        if not quote or not quote.get("last_price"):
            raise RuntimeError(f"Could not get latest {index_name} spot price")
        spot = float(quote["last_price"])

        eligible = []
        for item in instruments:
            expiry = parse_date(item.get("expiry"))
            strike = float(item.get("strike") or 0)
            if (
                item.get("exchange") == config["exchange"]
                and item.get("name") == index_name
                and item.get("instrument_type") in ("CE", "PE")
                and expiry is not None
                and expiry >= today
                and strike > 0
            ):
                eligible.append((item, expiry, strike))

        if not eligible:
            raise RuntimeError(f"No current option contracts found for {index_name}")

        nearest_expiry = min(expiry for _, expiry, _ in eligible)
        expiry_contracts = [
            (item, strike)
            for item, expiry, strike in eligible
            if expiry == nearest_expiry
        ]
        strikes = sorted({strike for _, strike in expiry_contracts})
        nearby_strikes = {
            strike for strike in strikes
            if abs(strike - spot) <= HISTORY_WARMUP_BUFFER
        }
        if not nearby_strikes:
            raise RuntimeError(
                f"No {index_name} strikes found within "
                f"{HISTORY_WARMUP_BUFFER:g} points of spot "
                f"{spot:g}"
            )

        contracts = [
            item
            for item, strike in expiry_contracts
            if strike in nearby_strikes
        ]
        selected[index_name] = contracts

        index_quote = quote
        index_token = int(index_quote["instrument_token"])
        metadata[index_token] = {
            "index": index_name,
            "symbol": index_name,
            "expiry": "",
            "strike": "",
            "option_type": "INDEX",
            "is_future": 0,
        }

        for item in contracts:
            token = int(item["instrument_token"])
            metadata[token] = {
                "index": index_name,
                "symbol": item["tradingsymbol"],
                "expiry": str(nearest_expiry),
                "strike": float(item["strike"]),
                "option_type": item["instrument_type"],
                "is_future": 0,
            }

        eligible_futures = []
        for item in instruments:
            expiry = parse_date(item.get("expiry"))
            if (
                item.get("exchange") == config["exchange"]
                and item.get("name") == index_name
                and item.get("instrument_type") == "FUT"
                and expiry is not None
                and expiry >= today
            ):
                eligible_futures.append((item, expiry))
        if not eligible_futures:
            raise RuntimeError(f"No current index futures found for {index_name}")
        nearest_future_expiry = min(expiry for _, expiry in eligible_futures)
        nearest_future = [
            item
            for item, expiry in eligible_futures
            if expiry == nearest_future_expiry
        ]
        if len(nearest_future) != 1:
            raise RuntimeError(
                f"Expected one nearest {index_name} future, found "
                f"{len(nearest_future)}"
            )
        future = nearest_future[0]
        future_token = int(future["instrument_token"])
        metadata[future_token] = {
            "index": index_name,
            "symbol": future["tradingsymbol"],
            "expiry": str(nearest_future_expiry),
            "strike": "",
            "option_type": "FUTURE",
            "is_future": 1,
        }

        print(
            f"{index_name}: spot={spot:g}, option expiry={nearest_expiry}, "
            f"volume future={future['tradingsymbol']} "
            f"({nearest_future_expiry}), "
            f"nearby strikes={len(nearby_strikes)}, contracts={len(contracts)}"
        )

    start = datetime.combine(
        today - timedelta(days=LOOKBACK_DAYS),
        dt_time(9, 15),
    )
    end = datetime.now(IST).replace(tzinfo=None)
    tokens = sorted(metadata)
    rows = []

    print(
        f"\nRequesting 1-minute history for {len(tokens)} instruments "
        f"from {start} through {end}..."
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

        print(
            f"[{position}/{len(tokens)}] {instrument['symbol']}: "
            f"{len(candles)} candles"
        )
        if position < len(tokens):
            time.sleep(REQUEST_DELAY_SECONDS)

    if not rows:
        raise RuntimeError("Kite returned no historical candles")

    CANDLE_DIR.mkdir(parents=True, exist_ok=True)
    output_file = CANDLE_DIR / f"historical_1minute_{today:%Y%m%d}.csv"
    rows.sort(key=lambda row: (
        row["timestamp"],
        int(row["instrument_token"]),
    ))

    with open(output_file, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nSaved {len(rows)} candles to {output_file}")


if __name__ == "__main__":
    main()
