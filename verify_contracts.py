
import os
from datetime import date, datetime
from pathlib import Path

from dotenv import load_dotenv
from kiteconnect import KiteConnect

# -----------------------------
# CONNECT TO KITE
# -----------------------------

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

api_key = os.getenv("KITE_API_KEY")
token_file = BASE_DIR / ".kite_token"

if not api_key or not token_file.exists():
    raise RuntimeError("API key or access token missing")

kite = KiteConnect(api_key=api_key)
kite.set_access_token(token_file.read_text().strip())


def to_date(value):

    if value is None:
        return None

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


# -----------------------------
# GET INDEX PRICES
# -----------------------------

today = date.today()

print("Computer date:", today)
print("\nFetching latest available index quotes...")

quotes = kite.ltp(["NSE:NIFTY 50", "BSE:SENSEX"])

indexes = {
    "NIFTY": {
        "exchange": "NFO",
        "quote_key": "NSE:NIFTY 50"
    },
    "SENSEX": {
        "exchange": "BFO",
        "quote_key": "BSE:SENSEX"
    }
}

instruments = kite.instruments()

print("Instrument records downloaded:", len(instruments))


# -----------------------------
# VERIFY EACH INDEX EXPIRY
# -----------------------------

for index_name, config in indexes.items():

    print("\n" + "=" * 55)
    print(index_name)
    print("=" * 55)

    quote = quotes.get(config["quote_key"], {})
    spot = quote.get("last_price")

    if not spot:
        manual = input(
            f"Enter {index_name} index price manually: "
        ).strip()
        spot = float(manual)

    print("Latest available index price:", spot)

    if today.weekday() >= 5:
        print(
            "NOTE: Market is closed today. "
            "This quote is not a live market price."
        )

    # Find eligible options for this index
    matching = []

    for item in instruments:

        expiry = to_date(item.get("expiry"))

        if (
            item.get("exchange") == config["exchange"]
            and item.get("name") == index_name
            and item.get("instrument_type") in ("CE", "PE")
            and expiry is not None
            and expiry >= today
            and float(item.get("strike") or 0) > 0
        ):
            matching.append((item, expiry))

    if not matching:
        print("No eligible option contracts found.")
        continue

    # Select nearest expiry
    nearest_expiry = min(expiry for _, expiry in matching)

    contracts = [
        item for item, expiry in matching
        if expiry == nearest_expiry
    ]

    strikes = sorted({
        float(item["strike"]) for item in contracts
    })

    if not strikes:
        print("No valid strikes found.")
        continue

    # Calculate ATM from actual listed strikes
    atm = min(strikes, key=lambda x: abs(x - spot))
    atm_index = strikes.index(atm)

    ce_count = sum(
        item["instrument_type"] == "CE"
        for item in contracts
    )
    pe_count = sum(
        item["instrument_type"] == "PE"
        for item in contracts
    )

    print("\nNearest expiry:", nearest_expiry)
    print("Total contracts:", len(contracts))
    print("CE contracts:", ce_count)
    print("PE contracts:", pe_count)

    print("\nLowest listed strike:", strikes[0])
    print("Highest listed strike:", strikes[-1])
    print("Number of unique strikes:", len(strikes))

    print("\nCalculated ATM:", atm)

    # Show nearby listed strikes
    nearby = strikes[
        max(0, atm_index - 3):
        min(len(strikes), atm_index + 4)
    ]

    print("\nContracts around ATM:")

    for strike in nearby:
        for option_type in ("CE", "PE"):

            selected = [
                item for item in contracts
                if float(item["strike"]) == strike
                and item["instrument_type"] == option_type
            ]

            for item in selected:
                print(
                    item["tradingsymbol"],
                    "|",
                    option_type,
                    "| Strike:", strike,
                    "| Token:", item["instrument_token"]
                )

    # Specifically investigate 20850
    print("\nChecking 20850 strike:")

    found = [
        item for item in contracts
        if float(item["strike"]) == 20850
    ]

    if found:
        for item in found:
            print(
                "FOUND:",
                item["tradingsymbol"],
                "| Token:",
                item["instrument_token"]
            )
        print("Distance from index:", round(spot - 20850, 2))
    else:
        print(
            "20850 is NOT present in the selected nearest expiry."
        )

print("\nVerification completed.")
