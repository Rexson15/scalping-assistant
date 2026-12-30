import json
import os
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from dotenv import load_dotenv


BASE_DIR = Path(__file__).resolve().parent
IST = ZoneInfo("Asia/Kolkata")


@dataclass(frozen=True)
class AlertCandidate:
    state: str
    index: str
    symbol: str
    option_type: str
    setup: str
    entry_trigger: float
    stop_loss: float
    target_1: float
    target_2: float
    score: int
    confirmations: tuple[str, ...]
    reason: str = ""
    maximum_score: int = 12
    last_bar_time: datetime | None = None
    strike: float | None = None
    underlying_spot: float | None = None


@dataclass(frozen=True)
class AlertSection:
    index: str
    expiry: str
    underlying_spot: float
    as_of: datetime
    itm: AlertCandidate | None
    atm: AlertCandidate | None
    otm: AlertCandidate | None


@dataclass(frozen=True)
class AlertDigest:
    sections: tuple[AlertSection, ...]
    best_index: str
    best_category: str
    best_candidate: AlertCandidate


class TelegramAlerter:
    def __init__(self):
        load_dotenv(BASE_DIR / ".env")
        self.token = os.getenv("TELEGRAM_BOT_TOKEN")
        self.chat_id = os.getenv("TELEGRAM_CHAT_ID")
        self.last_sent = {}

        if not self.token:
            raise RuntimeError("TELEGRAM_BOT_TOKEN missing from .env")
        if not self.chat_id:
            raise RuntimeError("TELEGRAM_CHAT_ID missing from .env")

    def api(self, method: str, data: dict[str, str]) -> dict:
        url = (
            f"https://api.telegram.org/bot"
            f"{self.token}/{method}"
        )
        encoded = urllib.parse.urlencode(data).encode("utf-8")
        request = urllib.request.Request(url, data=encoded)
        with urllib.request.urlopen(request, timeout=15) as response:
            return json.loads(response.read().decode("utf-8"))

    def format_message(self, candidate: AlertCandidate) -> str:
        option_type = candidate.option_type.upper()
        state = candidate.state.upper()
        if state == "TRIGGERED":
            icon = "🟢"
            action = "BUY"
        elif state == "DEVELOPING":
            icon = "🟡"
            action = "WATCH"
        elif state == "TARGET HIT":
            icon = "✅"
            action = "TARGET HIT"
        elif state == "INVALIDATED" and "stop" in candidate.reason.lower():
            icon = "🔴"
            action = "SELL / EXIT"
        elif state in ("INVALIDATED", "MISSED"):
            icon = "⚪"
            action = "CANCEL"
        else:
            icon = "🔵"
            action = state

        instrument = (
            f"{candidate.index} {candidate.strike:,.0f} {option_type}"
            if candidate.strike is not None
            else f"{candidate.index} {option_type}"
        )
        lines = [
            f"{icon} {action} — {instrument}",
            f"Entry ₹{candidate.entry_trigger:,.2f} | "
            f"Stop ₹{candidate.stop_loss:,.2f}",
            f"T1 ₹{candidate.target_1:,.2f} | "
            f"T2 ₹{candidate.target_2:,.2f}",
        ]
        if candidate.underlying_spot is not None:
            lines.append(f"Spot {candidate.underlying_spot:,.2f}")
        if candidate.last_bar_time is not None:
            lines.append(f"Time {candidate.last_bar_time:%H:%M}")
        if state == "INVALIDATED" and "stop" in candidate.reason.lower():
            lines.append("🛑 Stop hit")
        elif state == "TARGET HIT":
            lines.append("🎯 Target 2 hit")
        elif state == "MISSED":
            lines.append("Signal passed — no entry")
        elif state == "INVALIDATED":
            lines.append("Setup cancelled")
        lines.append("⚠️ Alert only · no auto-order")
        return "\n".join(lines)

    def format_digest(self, digest: AlertDigest) -> str:
        return self.format_message(digest.best_candidate)

    def send(self, candidate: AlertCandidate) -> bool:
        key = (
            candidate.state,
            candidate.index,
            candidate.symbol,
            candidate.entry_trigger,
            candidate.stop_loss,
            candidate.target_1,
            candidate.target_2,
        )
        if self.last_sent.get(key):
            return False

        message = self.format_message(candidate)
        response = self.api(
            "sendMessage",
            {
                "chat_id": self.chat_id,
                "text": message,
                "disable_web_page_preview": "true",
            },
        )
        if not response.get("ok"):
            raise RuntimeError(
                f"Telegram send failed: {response}"
            )
        self.last_sent[key] = datetime.now(IST)
        return True

    def send_digest(self, digest: AlertDigest) -> bool:
        picks = [
            (section.index, category, candidate)
            for section in digest.sections
            for category, candidate in (
                ("ITM", section.itm),
                ("ATM", section.atm),
                ("OTM", section.otm),
            )
            if candidate is not None
        ]
        key = (
            "DIGEST",
            tuple(
                (
                    index,
                    category,
                    candidate.state,
                    candidate.symbol,
                    candidate.score,
                    candidate.entry_trigger,
                    candidate.stop_loss,
                    candidate.target_1,
                    candidate.target_2,
                    candidate.last_bar_time,
                    candidate.strike,
                    candidate.underlying_spot,
                )
                for index, category, candidate in picks
            ),
            digest.best_index,
            digest.best_category,
        )
        if self.last_sent.get(key):
            return False

        response = self.api(
            "sendMessage",
            {
                "chat_id": self.chat_id,
                "text": self.format_digest(digest),
                "disable_web_page_preview": "true",
            },
        )
        if not response.get("ok"):
            raise RuntimeError(f"Telegram send failed: {response}")
        self.last_sent[key] = datetime.now(IST)
        return True
