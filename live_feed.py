
import csv
import os
import time
import threading

from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from dotenv import load_dotenv
from kiteconnect import KiteConnect, KiteTicker


# ==================================================
# CONFIGURATION
# ==================================================

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

MASTER_FILE = DATA_DIR / "kite_instruments.csv"
TOKEN_FILE = BASE_DIR / ".kite_token"

load_dotenv(BASE_DIR / ".env")

API_KEY = os.getenv("KITE_API_KEY")

if not API_KEY:
    raise RuntimeError("KITE_API_KEY missing from .env")

if not TOKEN_FILE.exists():
    raise FileNotFoundError(
        "Access token missing. Run python main.py"
    )

ACCESS_TOKEN = TOKEN_FILE.read_text(
    encoding="utf-8"
).strip()

if not ACCESS_TOKEN:
    raise RuntimeError("Access token file is empty")

if not MASTER_FILE.exists():
    raise FileNotFoundError(
        "Instrument master missing. Run "
        "python verify_contracts.py first."
    )


# ==================================================
# INITIALISE KITE
# ==================================================

kite = KiteConnect(api_key=API_KEY)
kite.set_access_token(ACCESS_TOKEN)

IST = ZoneInfo("Asia/Kolkata")
TODAY = datetime.now(IST).date()

INDEX_SYMBOLS = {
    "NIFTY": "NSE:NIFTY 50",
    "SENSEX": "BSE:SENSEX"
}

INDEX_EXCHANGES = {
    "NIFTY": "NFO",
    "SENSEX": "BFO"
}


# ==================================================
# DATE PARSER
# ==================================================

def parse_expiry(value):

    if not value:
        return None

    try:
        return date.fromisoformat(value.strip()[:10])
    except (ValueError, AttributeError):
        return None


# ==================================================
# DOWNLOAD INDEX TOKENS
# ==================================================

print("\nFetching index instrument tokens...")

index_quotes = kite.ltp(
    list(INDEX_SYMBOLS.values())
)

index_tokens = {}
index_prices = {}

for name, symbol in INDEX_SYMBOLS.items():

    quote = index_quotes.get(symbol)

    if not quote:
        raise RuntimeError(
            f"Could not retrieve {name} instrument: {symbol}"
        )

    index_tokens[name] = int(
        quote["instrument_token"]
    )

    index_prices[name] = quote.get("last_price")

    print(
        name,
        "| Token:", index_tokens[name],
        "| Last available price:", index_prices[name]
    )


# ==================================================
# LOAD SAVED INSTRUMENT MASTER
# ==================================================

print("\nLoading instrument master...")

with open(
    MASTER_FILE,
    "r",
    encoding="utf-8",
    newline=""
) as file:

    instruments = list(csv.DictReader(file))

print("Instrument records:", len(instruments))


# ==================================================
# SELECT NEAREST EXPIRY FOR BOTH INDICES
# ==================================================

selected_options = {}
token_metadata = {}

for index_name, exchange in INDEX_EXCHANGES.items():

    matching = []

    for item in instruments:

        expiry = parse_expiry(item.get("expiry"))

        if (
            item.get("exchange") == exchange
            and item.get("name") == index_name
            and item.get("instrument_type") in ("CE", "PE")
            and expiry is not None
            and expiry >= TODAY
        ):
            matching.append((item, expiry))

    if not matching:
        raise RuntimeError(
            f"No valid expiry contracts found for {index_name}"
        )

    nearest_expiry = min(
        expiry for _, expiry in matching
    )

    contracts = [
        item for item, expiry in matching
        if expiry == nearest_expiry
    ]

    selected_options[index_name] = contracts

    for item in contracts:

        token = int(item["instrument_token"])

        token_metadata[token] = {
    		"index": index_name,
                "symbol": item["tradingsymbol"],
                "strike": float(item["strike"]),
                "instrument_type": item["instrument_type"],
                "expiry": nearest_expiry
}

    print("\n", index_name)
    print("Nearest expiry:", nearest_expiry)
    print("Contracts selected:", len(contracts))


# ==================================================
# ADD UNDERLYING INDEX TOKENS
# ==================================================

for name, token in index_tokens.items():

    token_metadata[token] = {
        "index": name,
        "symbol": name,
        "instrument_type": "INDEX",
        "expiry": None
    }


# ==================================================
# PREPARE SUBSCRIPTIONS
# ==================================================

tokens = sorted(token_metadata.keys())

print("\n==========================================")
print("LIVE MARKET SCANNER")
print("==========================================")

print("Total option contracts:", sum(
    len(items) for items in selected_options.values()
))

print("Index instruments:", len(index_tokens))
print("Total subscriptions:", len(tokens))

if len(tokens) > 3000:
    raise RuntimeError(
        "More than 3000 instruments. Split subscriptions."
    )

print("Subscription limit check: PASSED")


# ==================================================
# LIVE TICK STORAGE
# ==================================================

ticker = KiteTicker(API_KEY, ACCESS_TOKEN)

latest_ticks = {}
tick_count = 0

lock = threading.Lock()
connected = threading.Event()


# ==================================================
# WEBSOCKET CALLBACKS
# ==================================================

def on_connect(ws, response):

    print("\nWEBSOCKET CONNECTED")

    ws.subscribe(tokens)

    # Initial scanning mode:
    # All contracts receive quote data.
    ws.set_mode(ws.MODE_QUOTE, tokens)

    connected.set()

    print("Subscribed instruments:", len(tokens))
    print("Streaming mode: QUOTE")
    print("Waiting for market ticks...")


def on_ticks(ws, ticks):

    global tick_count

    with lock:

        for tick in ticks:

            token = tick.get("instrument_token")

            if token in token_metadata:

                latest_ticks[token] = tick.copy()

        tick_count += len(ticks)


def on_error(ws, code, reason):

    print("\nWEBSOCKET ERROR:", code, reason)


def on_close(ws, code, reason):

    connected.clear()

    print("\nWEBSOCKET CLOSED:", code, reason)


def on_reconnect(ws, attempts_count):

    print(
        "\nReconnecting... Attempt:",
        attempts_count
    )


def on_noreconnect(ws):

    print("\nWebSocket reconnection attempts exhausted.")


ticker.on_connect = on_connect
ticker.on_ticks = on_ticks
ticker.on_error = on_error
ticker.on_close = on_close
ticker.on_reconnect = on_reconnect
ticker.on_noreconnect = on_noreconnect


# ==================================================
# DISPLAY LIVE DATA
# ==================================================


def display_snapshot():

    with lock:
        snapshot = latest_ticks.copy()
        received = tick_count

    if not snapshot:
        print("\nNo market ticks received.")
        return

    now = datetime.now(IST)

    print("\n==========================================")
    print("MARKET DATA SNAPSHOT")
    print("Time:", now.strftime("%d-%m-%Y %H:%M:%S"))
    print("Quote packets received:", received)
    print("==========================================")

    # Display underlying index prices
    for name in INDEX_SYMBOLS:

        token = index_tokens[name]
        tick = snapshot.get(token)

        if tick:
            print(
                f"{name}: {tick.get('last_price')}"
            )

    # Collect contracts with positive traded volume
    active_contracts = []

    for token, tick in snapshot.items():

        meta = token_metadata.get(token, {})

        if meta.get("instrument_type") not in ("CE", "PE"):
            continue

        ltp = float(tick.get("last_price") or 0)
        volume = int(tick.get("volume_traded") or 0)

        if ltp <= 0 or volume <= 0:
            continue

        active_contracts.append({
            "symbol": meta["symbol"],
            "index": meta["index"],
            "strike": meta["strike"],
            "type": meta["instrument_type"],
            "ltp": ltp,
            "volume": volume
        })

    print("\n------------------------------------------")
    print("ACTIVE CONTRACTS")
    print("------------------------------------------")

    if not active_contracts:

        print(
            "No contracts have positive traded volume "
            "in the current session."
        )

        print(
            "No opportunity ranking generated."
        )

        return

    # Show highest-volume contracts first.
    # This is a liquidity shortlist, NOT a momentum signal.
    active_contracts.sort(
        key=lambda x: x["volume"],
        reverse=True
    )

    for item in active_contracts[:15]:

        print(
            f"{item['index']} | "
            f"{item['symbol']} | "
            f"{item['type']} | "
            f"LTP: {item['ltp']} | "
            f"Volume: {item['volume']}"
        )

    print("\nTotal active contracts:", len(active_contracts))
    print("Ranking basis: Traded volume only.")
    print("No entry signals have been generated.")


# ==================================================
# START WEBSOCKET
# ==================================================

print("\nStarting Kite WebSocket...")

try:

    ticker.connect(threaded=True)

    print("WebSocket client started.")

    last_count = -1

    while True:

        time.sleep(5)

        if not connected.is_set():
            continue

        with lock:
            current_count = tick_count

        if current_count != last_count:

            display_snapshot()
            last_count = current_count

        elif current_count == 0:

            print(
                "\nConnected; no ticks received yet. "
                "Check again during market hours."
            )

except KeyboardInterrupt:

    print("\nStopping live scanner...")

    ticker.close()

    print("Scanner stopped.")

except Exception as error:

    print("\nScanner error:", repr(error))

    try:
        ticker.close()
    except Exception:
        pass
