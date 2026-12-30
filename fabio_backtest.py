"""Honest paper replay for Fabio Valentini AMT proxies.

Older archived OHLCV cannot provide Kite snapshot trade classification, 5-level depth,
aggressor flags or historical OI. This runner therefore runs profile/state proxies but
does not claim real order-flow-triggered P&L. Older candles are useful for setup/placebo
coverage only. Live/recently recorded order-flow bars are required for trade candidates.
"""

from __future__ import annotations

import argparse
import csv
from datetime import date, datetime
from pathlib import Path

from fabio_valenti import (
    FabioConfig,
    atr,
    calculate_volume_profile,
    classify_am_t_state,
)
from hilega_backtest import load_archived_sessions


BASE_DIR = Path(__file__).resolve().parent
REPORT_DIR = BASE_DIR / "data" / "reports"


def resample_five_minute(rows: list[dict[str, str]]) -> list[dict[str, object]]:
    groups: dict[datetime, list[dict[str, str]]] = {}
    for row in rows:
        if row.get("partial") == "1":
            continue
        timestamp = datetime.fromisoformat(row["timestamp"])
        bucket = timestamp.replace(
            minute=timestamp.minute - timestamp.minute % 5,
            second=0,
            microsecond=0,
        )
        groups.setdefault(bucket, []).append(row)
    output = []
    for bucket in sorted(groups):
        bars = groups[bucket]
        output.append({
            "timestamp": bucket,
            "open": float(bars[0]["open"]),
            "high": max(float(bar["high"]) for bar in bars),
            "low": min(float(bar["low"]) for bar in bars),
            "close": float(bars[-1]["close"]),
            "volume": sum(float(bar["volume"]) for bar in bars),
        })
    return output


def replay_proxy_session(
    session_date: date,
    rows: list[dict[str, str]],
    index_name: str,
    config: FabioConfig,
) -> dict[str, object]:
    index_rows = [
        row for row in rows
        if row.get("index") == index_name
        and row.get("option_type") == "INDEX"
        and row.get("partial") != "1"
    ]
    bars = resample_five_minute(index_rows)
    bin_size = config.future_bin_nifty if index_name == "NIFTY" else config.future_bin_sensex
    profile = calculate_volume_profile(bars, bin_size, config.value_area_pct)
    atr_value = atr(bars)
    state = (
        classify_am_t_state(
            bars,
            profile,
            atr_value,
            poc_crosses=0,
            outside_close_count=config.out_balance_close_count,
            outside_minutes=0,
        )
        if profile is not None else "TRANSITION"
    )
    return {
        "date": session_date.isoformat(),
        "index": index_name,
        "candidate_count": 0,
        "trade_count": 0,
        "state": state,
        "poc": "" if profile is None else f"{profile.poc:.2f}",
        "vah": "" if profile is None else f"{profile.vah:.2f}",
        "val": "" if profile is None else f"{profile.val:.2f}",
        "bubble_count": 0,
        "data_quality": "NO_HISTORICAL_KITE_FULL_DEPTH; ORDER_FLOW_SHADOW_ONLY",
    }


def run_backtest(start_date: date, end_date: date) -> Path:
    sessions = load_archived_sessions()
    rows_out = []
    for session_date in sorted(sessions):
        if start_date <= session_date <= end_date:
            _, rows = sessions[session_date]
            for index_name in ("NIFTY", "SENSEX"):
                rows_out.append(replay_proxy_session(session_date, rows, index_name, FabioConfig()))
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    path = REPORT_DIR / (
        f"fabio_valenti_proxy_{start_date:%Y%m%d}_{end_date:%Y%m%d}_summary.csv"
    )
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows_out[0]) if rows_out else [
            "date", "index", "candidate_count", "trade_count", "state",
            "poc", "vah", "val", "bubble_count", "data_quality",
        ])
        writer.writeheader()
        writer.writerows(rows_out)
    return path


def _parse_date(value: str) -> date:
    try:
        return datetime.strptime(value, "%Y%m%d").date()
    except ValueError as error:
        raise argparse.ArgumentTypeError("dates must use YYYYMMDD format") from error


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start-date", type=_parse_date, default=date(2026, 11, 1))
    parser.add_argument("--end-date", type=_parse_date, default=date(2026, 12, 31))
    args = parser.parse_args()
    print(run_backtest(args.start_date, args.end_date))


if __name__ == "__main__":
    main()
