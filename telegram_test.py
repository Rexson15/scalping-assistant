
import os
import json
import urllib.request
import urllib.parse
from dotenv import load_dotenv

load_dotenv()

TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")

if not TOKEN:
    raise ValueError("Telegram bot token missing from .env")

def telegram_api(method, data=None):
    url = f"https://api.telegram.org/bot{TOKEN}/{method}"

    if data:
        encoded = urllib.parse.urlencode(data).encode()
        request = urllib.request.Request(url, data=encoded)
    else:
        request = urllib.request.Request(url)

    with urllib.request.urlopen(request, timeout=15) as response:
        return json.loads(response.read().decode())


if not CHAT_ID:
    result = telegram_api("getUpdates")

    for update in result.get("result", []):
        message = update.get("message")

        if message:
            print("Telegram Chat ID:", message["chat"]["id"])

    print("\nCopy your Chat ID into .env")

else:
    result = telegram_api(
        "sendMessage",
        {
            "chat_id": CHAT_ID,
            "text": "SUCCESS! Your Scalping Assistant Telegram connection is working."
        }
    )

    print("Telegram message sent successfully:", result.get("ok"))
