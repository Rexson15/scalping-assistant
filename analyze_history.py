import csv
import sys
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

from combined_profile import score_combined_frames
from option_selection import is_within_spot_range
from signal_engine import (
    Opportunity,
    analyze_frame,
    resample_bars,
)


BASE_DIR = Path(__file__).resolve().parent
CANDLE_DIR = BASE_DIR / "data" / "candles"
MAX_OPTION_STALENESS = timedelta(minutes=5)


@dataclass(frozen=True)
class ScoredCandidate:
    index: str
    symbol: str
    expiry: str
    strike: str
    index_close: float
    result: Opportunity
    last_bar_time: datetime
    relative_volume: float = 0.0


def _parse_timestamp(value: str) -> datetime:
    try:
        return datetime.fromisoformat(value)
    except ValueError as error:
        raise ValueError(f"Invalid candle timestamp: {value!r}") from error


def analyze_rows(rows: list[dict[str, str]]) -> tuple[list[ScoredCandidate], int]:
    if not rows:
        raise ValueError("No candle rows provided")

    index_bars: dict[str, list[dict[str, str]]] = {}
    option_bars: dict[tuple[str, str], list[dict[str, str]]] = {}
    option_metadata = {}

    for row in rows:
        index_name = row.get("index")
        option_type = row.get("option_type")
        token = row.get("instrument_token")
        if not index_name or not option_type or not token:
            raise ValueError("Missing instrument metadata in candle rows")

        if option_type == "INDEX":
            index_bars.setdefault(index_name, []).append(row)
            continue
        if option_type not in {"CE", "PE"}:
            continue

        key = (index_name, token)
        option_bars.setdefault(key, []).append(row)
        option_metadata[key] = row

    for bars in index_bars.values():
        bars.sort(key=lambda row: row["timestamp"])

    results = []
    stale_count = 0
    index_frame_cache = {}

    for (index_name, token), bars in option_bars.items():
        underlying = index_bars.get(index_name, [])
        if not underlying:
            raise ValueError(f"No index candles found for {index_name}")

        bars.sort(key=lambda row: row["timestamp"])
        last_option_time = _parse_timestamp(bars[-1]["timestamp"])
        last_index_available = max(
            _parse_timestamp(row["timestamp"])
            for row in underlying
        )
        common_time = min(last_option_time, last_index_available)
        aligned_options = [
            row for row in bars
            if _parse_timestamp(row["timestamp"]) <= common_time
        ]
        aligned_index = [
            row for row in underlying
            if _parse_timestamp(row["timestamp"]) <= common_time
        ]
        if not aligned_index or not aligned_options:
            stale_count += 1
            continue

        last_index_time = _parse_timestamp(aligned_index[-1]["timestamp"])
        last_aligned_option_time = _parse_timestamp(
            aligned_options[-1]["timestamp"]
        )
        if (
            last_index_time.date() != last_aligned_option_time.date()
            or abs(last_index_time - last_aligned_option_time)
            > MAX_OPTION_STALENESS
        ):
            stale_count += 1
            continue

        metadata = option_metadata[(index_name, token)]
        spot = float(aligned_index[-1]["close"])
        if not is_within_spot_range(float(metadata["strike"]), spot):
            continue

        frame_key = (index_name, len(aligned_index))
        frames = index_frame_cache.get(frame_key)
        if frames is None:
            frames = (
                analyze_frame(aligned_index, "1m"),
                analyze_frame(resample_bars(aligned_index, 5), "5m"),
                analyze_frame(resample_bars(aligned_index, 15), "15m"),
            )
            index_frame_cache[frame_key] = frames

        result = score_combined_frames(
            *frames,
            analyze_frame(aligned_options, "1m"),
            metadata["option_type"],
        )
        results.append(ScoredCandidate(
            index=index_name,
            symbol=metadata["symbol"],
            expiry=metadata["expiry"],
            strike=metadata["strike"],
            index_close=spot,
            result=result,
            last_bar_time=last_aligned_option_time,
        ))

    return results, stale_count


def analyze_file(file_path: Path) -> tuple[list[ScoredCandidate], int]:
    with open(file_path, "r", newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    if not rows:
        raise ValueError(f"No candle rows found in {file_path}")
    return analyze_rows(rows)


def print_candidate(candidate: ScoredCandidate) -> None:
    result = candidate.result
    print(
        f"{candidate.symbol} | {result.option_type} | "
        f"score {result.score}/{result.maximum_score} | "
        f"{result.status} | setup: {result.setup}"
    )
    print(f"  Last candle: {candidate.last_bar_time}")
    if result.entry_trigger is not None and result.stop_loss is not None:
        print(
            f"  Trigger: {result.entry_trigger:.2f} | "
            f"Stop: {result.stop_loss:.2f} | "
            f"T1: {result.target_1!s} | T2: {result.target_2!s}"
        )
    if result.confirmations:
        print("  Confirmed:", ", ".join(result.confirmations))
    if result.missing_confirmations:
        print("  Missing:", ", ".join(result.missing_confirmations))


def main() -> None:
    if len(sys.argv) > 2:
        raise SystemExit("Usage: python analyze_history.py [history_csv]")

    if len(sys.argv) == 2:
        file_path = Path(sys.argv[1])
    else:
        files = sorted(CANDLE_DIR.glob("historical_1minute_*.csv"))
        if not files:
            raise FileNotFoundError(
                f"No historical candle files found in {CANDLE_DIR}"
            )
        file_path = files[-1]

    candidates, stale_count = analyze_file(file_path)
    candidates.sort(
        key=lambda candidate: (
            candidate.result.score,
            candidate.last_bar_time,
            candidate.symbol,
        ),
        reverse=True,
    )

    print("HISTORICAL ANALYSIS ONLY — not a live signal")
    print("Input:", file_path)
    print("Fresh candidates evaluated:", len(candidates))
    print("Skipped as stale/misaligned:", stale_count)

    qualified = [candidate for candidate in candidates if candidate.result.qualifies]
    if qualified:
        print("\nQualified candidates:")
        for candidate in qualified:
            print_candidate(candidate)
    else:
        print("\nNo candidates met the current confluence rules.")
        if candidates:
            print("\nHighest-scoring non-qualified candidates:")
            for candidate in candidates[:3]:
                print_candidate(candidate)


if __name__ == "__main__":
    main()
