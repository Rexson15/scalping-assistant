
import csv
from datetime import date
from pathlib import Path

from kiteconnect import KiteConnect
from dotenv import load_dotenv
import os

# -----------------------------------------
# CONFIGURATION
# -----------------------------------------

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(exist_ok=True)

load_dotenv(BASE_DIR / ".env")

API_KEY = os.getenv("KITE_API_KEY")
TOKEN_FILE = BASE_DIR / ".kite_token"

if not API_KEY:
    raise ValueError("KITE_API_KEY missing from .env")

if not TOKEN_FILE.exists():
    raise FileNotFoundError(
        "Access token missing. Run python main.py first."
    )

ACCESS_TOKEN = TOKEN_FILE.read_text().strip()

kite = KiteConnect(api_key=API_KEY)
kite.set_access_token(ACCESS_TOKEN)


# -----------------------------------------
# DOWNLOAD INSTRUMENT MASTER
# -----------------------------------------

print("\nDownloading Kite instrument master...")

instruments = kite.instruments()

print("Total instruments downloaded:", len(instruments))

# Save complete master for inspection/reuse
master_file = DATA_DIR / "kite_instruments.csv"

if instruments:
    with open(master_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=instruments[0].keys()
        )
        writer.writeheader()
        writer.writerows(instruments)

print("Instrument master saved:", master_file)


# -----------------------------------------
# SELECT NEAREST EXPIRY CONTRACTS
# -----------------------------------------

today = date.today()

INDEX_CONFIG = {
    "NIFTY": {
        "exchange": "NFO",
        "name": "NIFTY"
    },
    "SENSEX": {
        "exchange": "BFO",
        "name": "SENSEX"
    }
}

selected_contracts = {}

for index_name, config in INDEX_CONFIG.items():

    print("\n" + "=" * 45)
    print(index_name)
    print("=" * 45)

    matching = []

    for item in instruments:

        if item["exchange"] != config["exchange"]:
            continue

        if item["name"] != config["name"]:
            continue

        if item["instrument_type"] not in ("CE", "PE"):
            continue

        expiry = item["expiry"]

        if isinstance(expiry, str):
            expiry = date.fromisoformat(expiry)

        if expiry >= today:
            matching.append(item)

    if not matching:
        print("No eligible option contracts found.")
        selected_contracts[index_name] = []
        continue

    nearest_expiry = min(
        item["expiry"] for item in matching
    )

    if isinstance(nearest_expiry, str):
        nearest_expiry = date.fromisoformat(nearest_expiry)

    expiry_contracts = [
        item for item in matching
        if item["expiry"] == nearest_expiry
    ]

    expiry_contracts.sort(
        key=lambda x: (
            float(x["strike"]),
            x["instrument_type"]
        )
    )

    selected_contracts[index_name] = expiry_contracts

    ce_count = sum(
        1 for x in expiry_contracts
        if x["instrument_type"] == "CE"
    )

    pe_count = sum(
        1 for x in expiry_contracts
        if x["instrument_type"] == "PE"
    )

    strikes = sorted({
        float(x["strike"]) for x in expiry_contracts
    })

    print("Nearest expiry:", nearest_expiry)
    print("Total contracts:", len(expiry_contracts))
    print("CE contracts:", ce_count)
    print("PE contracts:", pe_count)
    print("Unique strikes:", len(strikes))

    if strikes:
        print("Lowest strike:", strikes[0])
        print("Highest strike:", strikes[-1])

    print("\nSample contracts:")

    for item in expiry_contracts[:5]:
        print(
            item["tradingsymbol"],
            "|",
            item["instrument_type"],
            "| Strike:",
            item["strike"],
            "| Token:",
            item["instrument_token"]
        )


# -----------------------------------------
# SAVE SELECTED CONTRACTS
# -----------------------------------------

output_file = DATA_DIR / "nearest_expiry_options.csv"

all_selected = []

for contracts in selected_contracts.values():
    all_selected.extend(contracts)

if all_selected:

    fields = [
        "instrument_token",
        "exchange",
        "tradingsymbol",
        "name",
        "expiry",
        "strike",
        "instrument_type",
        "lot_size",
        "segment"
    ]

    with open(output_file, "w", newline="", encoding="utf-8") as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fields,
            extrasaction="ignore"
        )

        writer.writeheader()
        writer.writerows(all_selected)

    print("\n" + "=" * 45)
    print("EXPIRY SCAN COMPLETED")
    print("=" * 45)

    print("Total selected contracts:", len(all_selected))
    print("Saved to:", output_file)

else:
    print("\nNo contracts selected. Check instrument master.")
