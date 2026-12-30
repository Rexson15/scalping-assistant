from dataclasses import dataclass
from datetime import date, datetime


INDEX_CONFIG = {
    "NIFTY": {"exchange": "NFO", "quote": "NSE:NIFTY 50"},
    "SENSEX": {"exchange": "BFO", "quote": "BSE:SENSEX"},
}
MAX_SUBSCRIPTIONS = 3000
DEFAULT_STRIKE_RANGE = 600.0


@dataclass(frozen=True)
class InstrumentUniverse:
    metadata: dict[int, dict[str, object]]
    option_tokens: tuple[int, ...]
    index_tokens: tuple[int, ...]


def _expiry_date(value: object) -> date | None:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, str) and value.strip():
        try:
            return date.fromisoformat(value.strip()[:10])
        except ValueError:
            return None
    return None


def select_instruments(
    kite,
    today: date,
    strike_range: float = DEFAULT_STRIKE_RANGE,
) -> InstrumentUniverse:
    if strike_range <= 0:
        raise ValueError("strike_range must be positive")

    quotes = kite.ltp([
        config["quote"] for config in INDEX_CONFIG.values()
    ])
    instrument_rows = kite.instruments()
    metadata: dict[int, dict[str, object]] = {}
    option_tokens: list[int] = []
    index_tokens: list[int] = []

    for index_name, config in INDEX_CONFIG.items():
        quote = quotes.get(config["quote"])
        if not quote or not quote.get("last_price") or not quote.get("instrument_token"):
            raise RuntimeError(f"Missing spot quote for {index_name}")
        spot = float(quote["last_price"])
        eligible = []
        for item in instrument_rows:
            expiry = _expiry_date(item.get("expiry"))
            if (
                item.get("exchange") == config["exchange"]
                and item.get("name") == index_name
                and item.get("instrument_type") in ("CE", "PE")
                and expiry is not None
                and expiry >= today
                and abs(float(item.get("strike") or 0) - spot) <= strike_range
            ):
                eligible.append((item, expiry))
        if not eligible:
            raise RuntimeError(
                f"No {index_name} options found within {strike_range:g} "
                "points for an eligible expiry"
            )
        nearest_expiry = min(expiry for _, expiry in eligible)
        for item, expiry in eligible:
            if expiry != nearest_expiry:
                continue
            token = int(item["instrument_token"])
            metadata[token] = {
                "index": index_name,
                "symbol": str(item["tradingsymbol"]),
                "expiry": expiry.isoformat(),
                "strike": float(item["strike"]),
                "option_type": str(item["instrument_type"]),
                "lot_size": int(item.get("lot_size") or 0),
            }
            option_tokens.append(token)

        index_token = int(quote["instrument_token"])
        metadata[index_token] = {
            "index": index_name,
            "symbol": index_name,
            "expiry": "",
            "strike": 0.0,
            "option_type": "INDEX",
            "lot_size": 0,
        }
        index_tokens.append(index_token)

    if len(metadata) > MAX_SUBSCRIPTIONS:
        raise RuntimeError(
            f"Selected {len(metadata)} instruments, exceeding the configured "
            f"Kite subscription limit of {MAX_SUBSCRIPTIONS}"
        )
    return InstrumentUniverse(
        metadata=metadata,
        option_tokens=tuple(sorted(option_tokens)),
        index_tokens=tuple(sorted(index_tokens)),
    )
