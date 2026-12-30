"""Check the read-only expiry lookup used by download_upstox_p6.py."""
from getpass import getpass
from pathlib import Path
import os
import requests
from dotenv import dotenv_values, set_key

ENV = Path(__file__).with_name(".env")
KEY = "UPSTOX_ACCESS_TOKEN"


def check(token):
    response = requests.get(
        "https://api.upstox.com/v2/expired-instruments/expiries",
        params={"instrument_key": "NSE_INDEX|Nifty 50"},
        headers={"Authorization": "Bearer " + token, "Accept": "application/json"},
        timeout=20, allow_redirects=False,
    )
    if response.status_code != 200:
        print("Expiry lookup failed. HTTP", response.status_code)
        return False
    dates = response.json().get("data")
    if not isinstance(dates, list) or not dates:
        print("No NIFTY expiries returned.")
        return False
    print("NIFTY expiries available", len(dates))
    return True


def main():
    current = os.getenv(KEY) or dotenv_values(ENV).get(KEY)
    if current and check(current.strip()):
        return
    if KEY in os.environ:
        raise SystemExit("Clear the shell's UPSTOX_ACCESS_TOKEN override first.")
    token = getpass("Paste Upstox token (hidden), then press Enter: ").strip()
    if not token or not token.isascii() or any(c.isspace() for c in token):
        raise SystemExit("Expected the token alone.")
    if not check(token):
        raise SystemExit("Token was not saved.")
    set_key(str(ENV), KEY, token)
    print("Saved UPSTOX_ACCESS_TOKEN in the project .env")


if __name__ == "__main__":
    try:
        main()
    except (requests.RequestException, ValueError):
        raise SystemExit("Could not verify Upstox access. Check the connection and retry.")
