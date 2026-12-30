"""Cache Upstox one-minute spot and nearest-expiry option data for P6."""
import gzip
import json
import os
import time
from datetime import date, timedelta
from pathlib import Path
from urllib.parse import quote

import requests
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
START, END = date(2026, 6, 26), date(2026, 12, 25)
DAY = timedelta(days=1)
INDICES = {"NIFTY": "NSE_INDEX|Nifty 50", "SENSEX": "BSE_INDEX|SENSEX"}


def fetch(session, path, **params):
    for delay in (1, 3, 10, 30):
        time.sleep(.35)
        response = session.get("https://api.upstox.com/" + path, params=params, timeout=45)
        if response.status_code == 429 or response.status_code >= 500:
            time.sleep(delay)
            continue
        if not response.ok:
            raise RuntimeError(f"Upstox HTTP {response.status_code} on {path}: {response.text[:200]}")
        return response.json()["data"]
    raise RuntimeError("Upstox repeatedly unavailable or rate limited")


def cached(file, download):
    if file.exists():
        with gzip.open(file, "rt") as stream:
            return json.load(stream)
    data = download()
    file.parent.mkdir(parents=True, exist_ok=True)
    tmp = file.with_suffix(".part")
    with gzip.open(tmp, "wt") as stream:
        json.dump(data, stream)
    tmp.replace(file)
    return data


def download(session, name, key, folder):
    expiries = sorted(set(map(date.fromisoformat, fetch(session,
        "v2/expired-instruments/expiries", instrument_key=key))))
    if not expiries:
        raise RuntimeError(f"No expiries returned for {name}")
    print(name, "earliest listed expiry", expiries[0], flush=True)
    first = START - 14*DAY
    while first <= END:
        last = min(first + 26*DAY, END)
        path = f"v3/historical-candle/{quote(key, safe='')}/minutes/1/{last}/{first}"
        candles = cached(folder/f"spot_{first}_{last}.json.gz", lambda: fetch(session,path)["candles"])
        if not candles:
            raise RuntimeError(f"Missing spot candles for {first} through {last}")
        first = last + DAY
    first = START
    for expiry in expiries:
        if expiry < first:
            continue
        if first > END:
            break
        last = min(expiry, END)
        group = folder/f"{first}_{last}_{expiry}"
        contracts = cached(group/"contracts.json.gz", lambda: fetch(session,
            "v2/expired-instruments/option/contract", instrument_key=key, expiry_date=str(expiry)))
        if not contracts:
            raise RuntimeError(f"No contracts for {name} {expiry}")
        nonempty = 0
        for item in contracts:
            instrument = quote(item["instrument_key"], safe="")
            path = f"v2/expired-instruments/historical-candle/{instrument}/1minute/{last}/{first}"
            candles = cached(group/f"{instrument}.json.gz", lambda: fetch(session,path)["candles"])
            nonempty += bool(candles)
        print(name, first, last, nonempty, "contracts with candles of", len(contracts), flush=True)
        first = last + DAY
    if first <= END:
        print(name, "uncovered from", first, "through", END)


if __name__ == "__main__":
    load_dotenv(ROOT/".env")
    token = os.getenv("UPSTOX_ACCESS_TOKEN", "").strip()
    if not token:
        raise SystemExit("Missing UPSTOX_ACCESS_TOKEN in environment or project .env")
    with requests.Session() as session:
        session.headers.update({"Authorization": "Bearer " + token, "Accept": "application/json"})
        for name, key in INDICES.items():
            download(session, name, key, ROOT/"data"/"upstox_p6"/name)
