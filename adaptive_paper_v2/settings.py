from pathlib import Path
from zoneinfo import ZoneInfo

from dotenv import load_dotenv


PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
DATABASE_PATH = DATA_DIR / "paper_candles.sqlite3"
TOKEN_PATH = PROJECT_DIR / ".kite_token"
ENV_PATH = PROJECT_DIR / ".env"
IST = ZoneInfo("Asia/Kolkata")

load_dotenv(ENV_PATH)


def ensure_data_dir() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
