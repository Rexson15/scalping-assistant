import os

from kiteconnect import KiteConnect

from settings import TOKEN_PATH


def api_key() -> str:
    value = os.getenv("KITE_API_KEY", "").strip()
    if not value:
        raise RuntimeError("KITE_API_KEY is missing from this project's .env")
    return value


def create_kite_client() -> KiteConnect:
    key = api_key()
    if not TOKEN_PATH.exists():
        raise FileNotFoundError(
            f"Kite access token not found at {TOKEN_PATH}; run auth.py first"
        )
    token = TOKEN_PATH.read_text(encoding="utf-8").strip()
    if not token:
        raise RuntimeError("Kite access token file is empty; run auth.py again")
    client = KiteConnect(api_key=key)
    client.set_access_token(token)
    return client
