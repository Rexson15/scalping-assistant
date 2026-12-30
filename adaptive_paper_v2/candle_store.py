from contextlib import contextmanager
import sqlite3
from collections.abc import Iterable
from datetime import date
from pathlib import Path
from typing import Iterator

from settings import DATABASE_PATH, ensure_data_dir


CREATE_TABLE = """
CREATE TABLE IF NOT EXISTS candles (
    instrument_token INTEGER NOT NULL,
    timestamp TEXT NOT NULL,
    idx TEXT NOT NULL,
    symbol TEXT NOT NULL,
    expiry TEXT NOT NULL,
    strike REAL NOT NULL,
    option_type TEXT NOT NULL,
    lot_size INTEGER NOT NULL DEFAULT 0,
    open REAL NOT NULL,
    high REAL NOT NULL,
    low REAL NOT NULL,
    close REAL NOT NULL,
    volume REAL NOT NULL,
    tick_updates INTEGER NOT NULL DEFAULT 0,
    partial INTEGER NOT NULL DEFAULT 0,
    closed INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (instrument_token, timestamp)
)
"""

UPSERT = """
INSERT INTO candles (
    instrument_token, timestamp, idx, symbol, expiry, strike, option_type,
    lot_size, open, high, low, close, volume, tick_updates, partial, closed
) VALUES (
    :instrument_token, :timestamp, :index, :symbol, :expiry, :strike,
    :option_type, :lot_size, :open, :high, :low, :close, :volume,
    :tick_updates, :partial, :closed
)
ON CONFLICT(instrument_token, timestamp) DO UPDATE SET
    idx = excluded.idx,
    symbol = excluded.symbol,
    expiry = excluded.expiry,
    strike = excluded.strike,
    option_type = excluded.option_type,
    lot_size = excluded.lot_size,
    open = excluded.open,
    high = excluded.high,
    low = excluded.low,
    close = excluded.close,
    volume = excluded.volume,
    tick_updates = excluded.tick_updates,
    partial = MIN(candles.partial, excluded.partial),
    closed = MAX(candles.closed, excluded.closed)
"""


class CandleStore:
    def __init__(self, path: Path = DATABASE_PATH) -> None:
        ensure_data_dir()
        self.path = path
        with self._connect() as connection:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute(CREATE_TABLE)
            connection.execute(
                "CREATE INDEX IF NOT EXISTS ix_candles_timestamp "
                "ON candles(timestamp)"
            )

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.path, timeout=30)
        connection.row_factory = sqlite3.Row
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def write_batch(self, rows: Iterable[dict[str, object]]) -> int:
        batch = [self._normalized(row) for row in rows]
        if not batch:
            return 0
        with self._connect() as connection:
            connection.executemany(UPSERT, batch)
        return len(batch)

    @staticmethod
    def _normalized(row: dict[str, object]) -> dict[str, object]:
        required = (
            "instrument_token", "timestamp", "index", "symbol", "expiry",
            "strike", "option_type", "open", "high", "low", "close",
            "volume",
        )
        missing = [key for key in required if key not in row]
        if missing:
            raise ValueError(f"Candle is missing required fields: {missing}")
        return {
            **row,
            "instrument_token": int(row["instrument_token"]),
            "timestamp": str(row["timestamp"]),
            "index": str(row["index"]),
            "symbol": str(row["symbol"]),
            "expiry": str(row["expiry"]),
            "strike": float(row["strike"] or 0),
            "option_type": str(row["option_type"]),
            "lot_size": int(row.get("lot_size") or 0),
            "open": float(row["open"]),
            "high": float(row["high"]),
            "low": float(row["low"]),
            "close": float(row["close"]),
            "volume": float(row["volume"] or 0),
            "tick_updates": int(row.get("tick_updates") or 0),
            "partial": int(bool(int(row.get("partial") or 0))),
            "closed": int(bool(int(row.get("closed") or 0))),
        }

    def read_rows(
        self,
        *,
        session_date: date | None = None,
        after_timestamp: str | None = None,
        completed_only: bool = True,
    ) -> list[dict[str, str]]:
        clauses = []
        parameters: list[object] = []
        if completed_only:
            clauses.extend(("closed = 1", "partial = 0"))
        if session_date is not None:
            clauses.append("substr(timestamp, 1, 10) = ?")
            parameters.append(session_date.isoformat())
        if after_timestamp is not None:
            clauses.append("timestamp > ?")
            parameters.append(after_timestamp)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        query = (
            "SELECT instrument_token, timestamp, idx AS 'index', symbol, "
            "expiry, strike, option_type, lot_size, open, high, low, close, "
            "volume, tick_updates, partial "
            f"FROM candles {where} ORDER BY timestamp, instrument_token"
        )
        with self._connect() as connection:
            rows = connection.execute(query, parameters).fetchall()
        return [
            {key: str(value) for key, value in dict(row).items()}
            for row in rows
        ]

    def last_timestamp(self, *, session_date: date | None = None) -> str | None:
        if session_date is None:
            query = "SELECT MAX(timestamp) FROM candles WHERE closed = 1 AND partial = 0"
            parameters: tuple[object, ...] = ()
        else:
            query = (
                "SELECT MAX(timestamp) FROM candles WHERE closed = 1 "
                "AND partial = 0 AND substr(timestamp, 1, 10) = ?"
            )
            parameters = (session_date.isoformat(),)
        with self._connect() as connection:
            row = connection.execute(query, parameters).fetchone()
        return row[0] if row and row[0] else None
