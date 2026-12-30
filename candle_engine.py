
import csv
import os
import time
import queue
import threading

from datetime import datetime, date
from pathlib import Path
from zoneinfo import ZoneInfo

from dotenv import load_dotenv
from kiteconnect import KiteConnect, KiteTicker
from fabio_orderflow_recorder import parse_full_tick, record_snapshots
from india_market_rules import DEFAULT_INDIA_SESSION, contract_market_is_open


# =====================================================
# 1. CONFIGURATION
# =====================================================

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
CANDLE_DIR = DATA_DIR / "candles"

CANDLE_DIR.mkdir(parents=True, exist_ok=True)

IST = ZoneInfo("Asia/Kolkata")
TODAY = datetime.now(IST).date()

load_dotenv(BASE_DIR / ".env")

API_KEY = os.getenv("KITE_API_KEY")
TOKEN_FILE = BASE_DIR / ".kite_token"

if not API_KEY:
    raise RuntimeError("KITE_API_KEY missing in .env")

if not TOKEN_FILE.exists():
    raise RuntimeError(
        "Access token missing. Run python main.py first."
    )

ACCESS_TOKEN = TOKEN_FILE.read_text(
    encoding="utf-8"
).strip()

if not ACCESS_TOKEN:
    raise RuntimeError("Access token file is empty")


# =====================================================
# 2. INITIALISE KITE
# =====================================================

kite = KiteConnect(api_key=API_KEY)
kite.set_access_token(ACCESS_TOKEN)

ticker = KiteTicker(API_KEY, ACCESS_TOKEN)


# =====================================================
# 3. MARKET CONFIGURATION
# =====================================================

INDEX_CONFIG = {
    "NIFTY": {
        "exchange": "NFO",
        "quote": "NSE:NIFTY 50"
    },
    "SENSEX": {
        "exchange": "BFO",
        "quote": "BSE:SENSEX"
    }
}


# =====================================================
# 4. LOAD INSTRUMENT MASTER
# =====================================================

print("\nDownloading instrument master...")

instruments = kite.instruments()

print("Instrument records:", len(instruments))


def parse_date(value):

    if isinstance(value, datetime):
        return value.date()

    if isinstance(value, date):
        return value

    if isinstance(value, str):

        value = value.strip()

        if not value:
            return None

        try:
            return date.fromisoformat(value[:10])
        except ValueError:
            return None

    return None


# =====================================================
# 5. SELECT NEAREST EXPIRY CONTRACTS
# =====================================================

token_metadata = {}
option_tokens = []
future_tokens = []
vix_tokens = []
selected_expiries = {}

for index_name, config in INDEX_CONFIG.items():

    matching = []

    for item in instruments:

        expiry = parse_date(item.get("expiry"))

        if (
            item.get("exchange") == config["exchange"]
            and item.get("name") == index_name
            and item.get("instrument_type") in ("CE", "PE")
            and expiry is not None
            and expiry >= TODAY
        ):
            matching.append((item, expiry))

    if not matching:
        raise RuntimeError(
            f"No eligible contracts found for {index_name}"
        )

    nearest_expiry = min(
        expiry for _, expiry in matching
    )

    selected = [
        item for item, expiry in matching
        if expiry == nearest_expiry
    ]

    selected_expiries[index_name] = nearest_expiry

    for item in selected:

        token = int(item["instrument_token"])

        token_metadata[token] = {
            "index": index_name,
            "symbol": item["tradingsymbol"],
            "option_type": item["instrument_type"],
            "strike": float(item["strike"]),
            "expiry": str(nearest_expiry),
            "lot_size": int(item["lot_size"]),
            "tick_size": float(item["tick_size"]),
            "is_future": 0,
        }

        option_tokens.append(token)

    futures = [
        (item, parse_date(item.get("expiry")))
        for item in instruments
        if (
            item.get("exchange") == config["exchange"]
            and item.get("name") == index_name
            and item.get("instrument_type") == "FUT"
            and parse_date(item.get("expiry")) is not None
            and parse_date(item.get("expiry")) >= TODAY
        )
    ]
    if not futures:
        raise RuntimeError(f"No current index futures found for {index_name}")
    nearest_future_expiry = min(expiry for _, expiry in futures)
    nearest_futures = [
        item for item, expiry in futures if expiry == nearest_future_expiry
    ]
    if len(nearest_futures) != 1:
        raise RuntimeError(
            f"Expected one nearest {index_name} future, found "
            f"{len(nearest_futures)}"
        )
    future = nearest_futures[0]
    future_token = int(future["instrument_token"])
    token_metadata[future_token] = {
        "index": index_name,
        "symbol": future["tradingsymbol"],
        "option_type": "FUTURE",
        "strike": "",
        "expiry": str(nearest_future_expiry),
        "lot_size": int(future["lot_size"]),
        "tick_size": float(future["tick_size"]),
        "is_future": 1,
    }
    future_tokens.append(future_token)
    print(
        index_name,
        "| Volume future:", future["tradingsymbol"],
        "| Expiry:", nearest_future_expiry,
    )

    print(
        index_name,
        "| Expiry:", nearest_expiry,
        "| Contracts:", len(selected)
    )


# =====================================================
# 6. GET UNDERLYING INDEX TOKENS
# =====================================================

index_quotes = kite.ltp([
    config["quote"]
    for config in INDEX_CONFIG.values()
] + ["NSE:INDIA VIX"])

index_tokens = []

for index_name, config in INDEX_CONFIG.items():

    symbol = config["quote"]
    quote = index_quotes.get(symbol)

    if not quote:
        raise RuntimeError(
            f"Could not identify index token: {symbol}"
        )

    token = int(quote["instrument_token"])

    index_tokens.append(token)

    token_metadata[token] = {
        "index": index_name,
        "symbol": index_name,
        "option_type": "INDEX",
        "strike": "",
        "expiry": "",
        "lot_size": "",
        "tick_size": "",
        "is_future": 0,
    }

    print(
        index_name,
        "| Token:", token
    )

vix_quote = index_quotes.get("NSE:INDIA VIX")
if vix_quote:
    vix_token = int(vix_quote["instrument_token"])
    vix_tokens.append(vix_token)
    token_metadata[vix_token] = {
        "index": "NIFTY",
        "symbol": "INDIA VIX",
        "option_type": "VIX",
        "strike": "",
        "expiry": "",
        "lot_size": "",
        "tick_size": "",
        "is_future": 0,
    }
    print("INDIA VIX | Token:", vix_token)


# =====================================================
# 7. SUBSCRIPTION VALIDATION
# =====================================================

all_tokens = sorted(token_metadata.keys())

print("\n====================================")
print("CANDLE ENGINE")
print("====================================")

print("Option contracts:", len(option_tokens))
print("Index futures:", len(future_tokens))
print("Index instruments:", len(index_tokens))
print("India VIX:", len(vix_tokens))
print("Total subscriptions:", len(all_tokens))

if len(all_tokens) > 3000:
    raise RuntimeError(
        "Kite subscription limit exceeded."
    )


# =====================================================
# 8. CANDLE STORAGE
# =====================================================

CSV_FILE = (
    CANDLE_DIR /
    f"one_minute_{TODAY.strftime('%Y%m%d')}.csv"
)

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
    "partial"
]

current_bars = {}
previous_volumes = {}
previous_flow_snapshots = {}
FLOW_SNAPSHOT_FILE = CANDLE_DIR / f"fabio_flow_snapshots_{TODAY.strftime('%Y%m%d')}.csv"
FLOW_MINUTE_FILE = CANDLE_DIR / f"fabio_flow_1minute_{TODAY.strftime('%Y%m%d')}.csv"

# Track finalized minutes so late exchange-time ticks cannot recreate bars.
last_finalized_minute = {}

# Avoid writing duplicate instrument/timestamp rows, including after restart.
written_keys = set()

completed_bars = queue.Queue()

lock = threading.Lock()

tick_packets = 0
saved_bars = 0


def load_written_keys():
    if not CSV_FILE.exists() or CSV_FILE.stat().st_size == 0:
        return

    with open(CSV_FILE, "r", newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            token = row.get("instrument_token")
            timestamp = row.get("timestamp")
            if token and timestamp:
                written_keys.add((str(token), str(timestamp)))


def ensure_csv_schema():
    if not CSV_FILE.exists() or CSV_FILE.stat().st_size == 0:
        return
    with open(CSV_FILE, "r", newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames == CSV_FIELDS:
            return
        rows = list(reader)

    temporary_file = CSV_FILE.with_suffix(CSV_FILE.suffix + ".tmp")
    with open(temporary_file, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for row in rows:
            row["is_future"] = (
                "1" if row.get("option_type") == "FUTURE" else "0"
            )
            writer.writerow(row)
    os.replace(temporary_file, CSV_FILE)


ensure_csv_schema()
load_written_keys()


# =====================================================
# 9. TIME HELPERS
# =====================================================

def convert_to_ist(value):

    if not isinstance(value, datetime):
        return None

    if value.tzinfo is None:
        # Kite SDK returns naive local timestamps.
        # This assumes Windows is configured for IST.
        return value.replace(tzinfo=IST)

    return value.astimezone(IST)


def market_is_open(timestamp, metadata=None):

    if timestamp.date() != TODAY:
        return False

    expiry_date = None
    if metadata and metadata.get("expiry"):
        expiry_date = parse_date(metadata["expiry"])
    return contract_market_is_open(
        timestamp,
        expiry_date,
        DEFAULT_INDIA_SESSION,
    )


# =====================================================
# 10. CREATE OR UPDATE ONE-MINUTE CANDLE
# =====================================================

def process_price(token, price, volume_delta, event_time):

    if price is None or price <= 0:
        return

    metadata = token_metadata[token]
    if not market_is_open(event_time, metadata):
        return

    minute = event_time.replace(
        second=0,
        microsecond=0
    )

    with lock:

        # Ignore late ticks for a minute already finalized.
        finalized_minute = last_finalized_minute.get(token)
        if finalized_minute is not None and minute <= finalized_minute:
            return

        existing = current_bars.get(token)

        if existing is not None:

            existing_minute = existing["_minute"]

            # Ignore older/out-of-order ticks.
            if minute < existing_minute:
                return

            # New minute: complete previous candle exactly once.
            if minute > existing_minute:

                completed_bars.put(existing.copy())
                last_finalized_minute[token] = existing_minute

                del current_bars[token]

        if token not in current_bars:
            current_bars[token] = {
                "_minute": minute,
                "timestamp": minute.strftime(
                    "%Y-%m-%d %H:%M:%S"
                ),
                "instrument_token": token,
                "index": metadata["index"],
                "symbol": metadata["symbol"],
                "expiry": metadata["expiry"],
                "strike": metadata["strike"],
                "option_type": metadata["option_type"],
                "open": price,
                "high": price,
                "low": price,
                "close": price,
                "volume": volume_delta,
                "tick_updates": 1,
                "partial": 0
            }

        else:

            bar = current_bars[token]

            bar["high"] = max(
                bar["high"], price
            )

            bar["low"] = min(
                bar["low"], price
            )

            bar["close"] = price

            bar["volume"] += volume_delta

            bar["tick_updates"] += 1


# =====================================================
# 11. PROCESS KITE WEBSOCKET TICKS
# =====================================================

def on_ticks(ws, ticks):
    """Process incoming Kite ticks and build option/index candles."""
    global tick_packets

    received_at = datetime.now(IST)
    flow_snapshots = []

    with lock:
        tick_packets += len(ticks)

    for tick in ticks:
        token = tick.get("instrument_token")
        if token not in token_metadata:
            continue

        metadata = token_metadata[token]
        price = tick.get("last_price")

        if metadata["option_type"] in ("FUTURE", "CE", "PE"):
            event_time = convert_to_ist(tick.get("exchange_timestamp")) or received_at
            if not market_is_open(event_time, metadata):
                continue
            flow_metadata = {
                **metadata,
                "instrument_token": str(token),
            }
            flow_snapshot = parse_full_tick(
                tick,
                flow_metadata,
                previous_flow_snapshots.get(token),
                event_time,
            )
            flow_snapshots.append(flow_snapshot)
            previous_flow_snapshots[token] = flow_snapshot

        # Index packets are subscribed in FULL mode, so use
        # the exchange timestamp supplied by Kite.
        if metadata["option_type"] == "INDEX":
            event_time = convert_to_ist(tick.get("exchange_timestamp"))
            if event_time is None:
                continue

            process_price(
                token=token,
                price=price,
                volume_delta=0,
                event_time=event_time,
            )
            continue

        if metadata["option_type"] == "FUTURE":
            event_time = convert_to_ist(tick.get("exchange_timestamp"))
            if event_time is None:
                continue
        else:
            event_time = received_at

        # Option/future volume_traded is cumulative. The first packet
        # establishes the in-process baseline.
        cumulative_volume = tick.get("volume_traded")
        previous = previous_volumes.get(token)
        volume_delta = 0

        if cumulative_volume is not None:
            cumulative_volume = int(cumulative_volume)

            if previous is not None:
                difference = cumulative_volume - previous
                volume_delta = max(0, difference)

            # The first packet establishes a baseline; earlier session
            # volume is not assigned to the first candle.
            previous_volumes[token] = cumulative_volume

        # Process price updates even when the volume delta is zero.
        process_price(
            token=token,
            price=price,
            volume_delta=volume_delta,
            event_time=event_time,
        )

    if flow_snapshots:
        record_snapshots(FLOW_SNAPSHOT_FILE, flow_snapshots)


# =====================================================
# 12. WEBSOCKET CALLBACKS
# =====================================================

def on_connect(ws, response):

    print("\nWEBSOCKET CONNECTED")

    ws.subscribe(all_tokens)

    # Options: FULL data for per-snapshot bid/ask/depth/OI proxy recording.
    # This is intentionally not a live order API; it only adds read-only market data.
    ws.set_mode(
        ws.MODE_FULL,
        option_tokens
    )

    # Indices: full data, including exchange timestamp.
    ws.set_mode(
        ws.MODE_FULL,
        index_tokens + future_tokens + vix_tokens
    )

    print("Subscriptions:", len(all_tokens))
    print("Options mode: FULL")
    print("Index/future mode: FULL")
    print("Candle timeframe: 1 minute")


def on_error(ws, code, reason):

    print(
        "\nWEBSOCKET ERROR:",
        code,
        reason
    )


def on_close(ws, code, reason):

    print(
        "\nWEBSOCKET CLOSED:",
        code,
        reason
    )


def on_reconnect(ws, attempts_count):

    print(
        "\nReconnecting:",
        attempts_count
    )


def on_noreconnect(ws):

    print("\nNo further reconnection attempts.")


ticker.on_connect = on_connect
ticker.on_ticks = on_ticks
ticker.on_error = on_error
ticker.on_close = on_close
ticker.on_reconnect = on_reconnect
ticker.on_noreconnect = on_noreconnect


# =====================================================
# 13. SAVE COMPLETED CANDLES
# =====================================================

def save_rows(rows):

    global saved_bars

    if not rows:
        return 0

    file_exists = CSV_FILE.exists() and CSV_FILE.stat().st_size > 0
    output = []
    batch_keys = set()

    for row in rows:
        clean = {
            key: value
            for key, value in row.items()
            if key != "_minute"
        }

        key = (str(clean["instrument_token"]), str(clean["timestamp"]))

        if key in written_keys or key in batch_keys:
            continue

        batch_keys.add(key)
        output.append(clean)

    if not output:
        return 0

    with open(
        CSV_FILE,
        "a",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(file, fieldnames=CSV_FIELDS)

        if not file_exists:
            writer.writeheader()

        writer.writerows(output)
        file.flush()

    written_keys.update(batch_keys)
    saved_bars += len(output)
    return len(output)


def flush_expired_bars():

    now = datetime.now(IST)

    current_minute = now.replace(
        second=0,
        microsecond=0
    )

    with lock:

        expired = [
            token
            for token, bar in current_bars.items()
            if bar["_minute"] < current_minute
        ]

        for token in expired:

            bar = current_bars.pop(token)
            completed_bars.put(bar)
            last_finalized_minute[token] = bar["_minute"]


def save_pending_bars():

    batch = []

    while True:

        try:
            batch.append(
                completed_bars.get_nowait()
            )
        except queue.Empty:
            break

    return save_rows(batch)


# =====================================================
# 14. START LIVE ENGINE
# =====================================================

print("\nStarting candle engine...")

print("Output file:", CSV_FILE)

try:

    ticker.connect(threaded=True)

    print("WebSocket client started.")

    last_report = time.monotonic()
    saved_since_report = 0

    while True:

        time.sleep(1)

        flush_expired_bars()

        just_saved = save_pending_bars()
        saved_since_report += just_saved

        if time.monotonic() - last_report >= 30:

            with lock:

                open_count = len(current_bars)
                packet_count = tick_packets

            print("\n------------------------------")
            print("CANDLE ENGINE STATUS")
            print("Time:", datetime.now(IST))
            print("Tick packets:", packet_count)
            print("Open candles:", open_count)
            print("New candles saved:", saved_since_report)
            print("Total candles saved this run:", saved_bars)
            print("CSV:", CSV_FILE)
            print("------------------------------")

            last_report = time.monotonic()
            saved_since_report = 0


except KeyboardInterrupt:

    print("\nStopping candle engine...")

    ticker.close()

    # Save remaining open candles as partial.
    remaining = []

    with lock:

        for bar in current_bars.values():

            bar["partial"] = 1
            remaining.append(bar)

        current_bars.clear()

    save_rows(remaining)
    save_pending_bars()

    print("Candle engine stopped.")
    print("Total candles saved:", saved_bars)
    print("Output:", CSV_FILE)


except Exception as error:

    print("\nCANDLE ENGINE ERROR:", repr(error))

    try:
        ticker.close()
    except Exception:
        pass
