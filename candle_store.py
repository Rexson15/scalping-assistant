"""In-memory candle history and incremental CSV reading helpers."""

import csv
from pathlib import Path


MAX_BARS_PER_TOKEN = 2000


class CandleStore:
    def __init__(
        self,
        rows: list[dict[str, str]],
        selected_tokens: set[str] | None = None,
        max_bars_per_token: int = MAX_BARS_PER_TOKEN,
    ):
        if max_bars_per_token < 1:
            raise ValueError("max_bars_per_token must be positive")
        self._max_bars_per_token = max_bars_per_token
        self._rows_by_token: dict[str, dict[str, dict[str, str]]] = {}
        self._selected_tokens = set(selected_tokens or ())
        for row in rows:
            if self._insert(row):
                self._selected_tokens.add(row["instrument_token"])

    def _insert(self, row: dict[str, str]) -> bool:
        token = row.get("instrument_token")
        timestamp = row.get("timestamp")
        if not token or not timestamp or row.get("partial") == "1":
            return False

        token_rows = self._rows_by_token.setdefault(token, {})
        token_rows[timestamp] = row
        if len(token_rows) > self._max_bars_per_token:
            oldest = sorted(token_rows)[
                :len(token_rows) - self._max_bars_per_token
            ]
            for old_timestamp in oldest:
                del token_rows[old_timestamp]
        return True

    def add_live_rows(self, rows: list[dict[str, str]]) -> tuple[int, int]:
        accepted = 0
        ignored = 0
        for row in rows:
            token = row.get("instrument_token")
            if token not in self._selected_tokens:
                ignored += 1
                continue
            accepted += int(self._insert(row))
        return accepted, ignored

    def snapshot(self) -> list[dict[str, str]]:
        return [
            row
            for token_rows in self._rows_by_token.values()
            for row in token_rows.values()
        ]


class CsvTail:
    def __init__(self):
        self._path: Path | None = None
        self._offset = 0
        self._header: list[str] | None = None
        self._pending = ""

    def skip_existing(self, path: Path) -> int:
        """Start tailing at EOF without loading an existing, potentially large file."""
        if not path.exists():
            return 0

        with open(path, "r", newline="", encoding="utf-8") as file:
            header_line = file.readline()
            if not header_line:
                return 0
            self._header = next(csv.reader([header_line]))
            file.seek(0, 2)
            self._offset = file.tell()
            self._path = path
            self._pending = ""
            return self._offset

    def read_new_rows(self, path: Path) -> list[dict[str, str]]:
        if not path.exists():
            return []

        size = path.stat().st_size
        if self._path != path or size < self._offset:
            self._path = path
            self._offset = 0
            self._header = None
            self._pending = ""

        with open(path, "r", newline="", encoding="utf-8") as file:
            if self._header is None:
                header_line = file.readline()
                if not header_line:
                    return []
                self._header = next(csv.reader([header_line]))
                self._offset = file.tell()

            file.seek(self._offset)
            content = file.read()
            self._offset = file.tell()

        lines = (self._pending + content).splitlines(keepends=True)
        if lines and not lines[-1].endswith(("\n", "\r")):
            self._pending = lines.pop()
        else:
            self._pending = ""

        rows = []
        for values in csv.reader(lines):
            if not values:
                continue
            if len(values) != len(self._header):
                raise ValueError(f"Malformed candle row in {path}")
            rows.append(dict(zip(self._header, values)))
        return rows
