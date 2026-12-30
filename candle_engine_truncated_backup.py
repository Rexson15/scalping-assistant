
import csv
import os
import time
import queue
import threading

from datetime import datetime, date, time as dt_time
from pathlib import Path
from zoneinfo import ZoneInfo

from dotenv import load_dotenv
from kiteconnect import KiteConnect, KiteTicker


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
