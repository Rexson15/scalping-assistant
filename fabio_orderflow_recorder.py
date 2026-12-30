"""Separate append-only Fabio Valentini order-flow snapshot/1-minute recorder."""

from __future__ import annotations

import csv
from collections import defaultdict
from datetime import date, datetime
from pathlib import Path
from typing import Iterable, Mapping

from fabio_valenti import classify_trade
from india_market_rules import DEFAULT_INDIA_SESSION, contract_market_is_open


SNAPSHOT_FIELDS = (
    "timestamp",
    "instrument_token",
    "index",
    "symbol",
    "option_type",
    "expiry",
    "strike",
    "lot_size",
    "tick_size",
    "ltp",
    "last_quantity",
    "volume",
    "dv",
    "classified_side",
    "classification_rule",
    "best_bid",
    "best_bid_qty",
    "best_ask",
    "best_ask_qty",
    "depth_buy_qty",
    "depth_sell_qty",
    "oi",
)

MINUTE_FIELDS = (
    "timestamp",
    "instrument_token",
    "index",
    "symbol",
    "open",
    "high",
    "low",
    "close",
    "total_volume",
    "buy_volume",
    "sell_volume",
    "delta",
    "cvd",
    "obi",
    "avg_spread",
)


def _append_csv(path: Path, fields: Iterable[str], rows: Iterable[Mapping[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(fields))
        if write_header:
            writer.writeheader()
        writer.writerows(rows)


def record_snapshot(
    path: Path,
    snapshot: Mapping[str, object],
) -> bool:
    """Append a contract-hours-valid snapshot without changing candle CSV schema."""
    return record_snapshots(path, [snapshot]) == 1


def record_snapshots(
    path: Path,
    snapshots: Iterable[Mapping[str, object]],
) -> int:
    """Append a valid batch with one file open instead of reopening per tick."""
    valid_snapshots = []
    for snapshot in snapshots:
        timestamp = datetime.fromisoformat(str(snapshot["timestamp"]))
        expiry_text = str(snapshot.get("expiry") or "")
        expiry = date.fromisoformat(expiry_text) if expiry_text else None
        if contract_market_is_open(timestamp, expiry, DEFAULT_INDIA_SESSION):
            valid_snapshots.append(snapshot)
    if valid_snapshots:
        _append_csv(path, SNAPSHOT_FIELDS, valid_snapshots)
    return len(valid_snapshots)


def depth_totals(depth: object) -> tuple[float, float]:
    if not isinstance(depth, dict):
        return 0.0, 0.0
    buy = sum(
        float(level.get("quantity", 0) or 0)
        for level in depth.get("buy", [])[:5]
        if isinstance(level, dict)
    )
    sell = sum(
        float(level.get("quantity", 0) or 0)
        for level in depth.get("sell", [])[:5]
        if isinstance(level, dict)
    )
    return buy, sell


def parse_full_tick(
    tick: Mapping[str, object],
    metadata: Mapping[str, object],
    previous: Mapping[str, object] | None,
    timestamp: datetime,
) -> dict[str, object]:
    ltp = float(tick.get("last_price") or 0)
    last_qty = float(tick.get("last_quantity") or 0)
    volume = float(tick.get("volume_traded") or tick.get("volume") or 0)
    previous_volume = float(previous.get("volume") or 0) if previous else volume
    dv = max(0.0, volume - previous_volume)
    depth = tick.get("depth")
    buy_levels = depth.get("buy", []) if isinstance(depth, dict) else []
    sell_levels = depth.get("sell", []) if isinstance(depth, dict) else []
    best_bid = buy_levels[0] if buy_levels and isinstance(buy_levels[0], dict) else {}
    best_ask = sell_levels[0] if sell_levels and isinstance(sell_levels[0], dict) else {}
    bid = float(best_bid.get("price") or tick.get("best_bid_price") or 0)
    ask = float(best_ask.get("price") or tick.get("best_ask_price") or 0)
    bid_qty = float(best_bid.get("quantity") or tick.get("best_bid_quantity") or 0)
    ask_qty = float(best_ask.get("quantity") or tick.get("best_ask_quantity") or 0)
    previous_ltp = float(previous.get("ltp") or ltp) if previous else ltp
    previous_delta_volume = float(previous.get("dv") or 0) if previous else 0.0
    side, rule = classify_trade(previous_delta_volume, previous_ltp, ltp, bid, ask, dv)

    buy_depth = sell_depth = 0.0
    if isinstance(depth, dict):
        buy_depth = sum(
            float(level.get("quantity", 0) or 0)
            for level in depth.get("buy", [])[:5]
        )
        sell_depth = sum(
            float(level.get("quantity", 0) or 0)
            for level in depth.get("sell", [])[:5]
        )
    oi = float(tick.get("oi") or 0)
    return {
        "timestamp": timestamp.replace(tzinfo=None).isoformat(sep=" "),
        "instrument_token": metadata.get("instrument_token", ""),
        "index": metadata.get("index", ""),
        "symbol": metadata.get("symbol", ""),
        "option_type": metadata.get("option_type", ""),
        "expiry": metadata.get("expiry", ""),
        "strike": metadata.get("strike", ""),
        "lot_size": metadata.get("lot_size", ""),
        "tick_size": metadata.get("tick_size", ""),
        "ltp": ltp,
        "last_quantity": last_qty,
        "volume": volume,
        "dv": dv,
        "classified_side": side,
        "classification_rule": rule,
        "best_bid": bid,
        "best_bid_qty": bid_qty,
        "best_ask": ask,
        "best_ask_qty": ask_qty,
        "depth_buy_qty": buy_depth,
        "depth_sell_qty": sell_depth,
        "oi": oi,
    }


def aggregate_snapshots(
    snapshot_rows: Iterable[Mapping[str, object]],
) -> list[dict[str, object]]:
    grouped: dict[tuple[str, str], list[Mapping[str, object]]] = defaultdict(list)
    for row in snapshot_rows:
        timestamp = str(row["timestamp"])
        minute = timestamp[:16] + ":00"
        key = (minute, str(row["instrument_token"]))
        grouped[key].append(row)

    result = []
    running_cvd: dict[str, float] = {}
    for (minute, token), rows in sorted(grouped.items()):
        rows = sorted(rows, key=lambda row: str(row["timestamp"]))
        ltps = [float(row["ltp"]) for row in rows]
        buy_volume = sum(
            float(row["dv"]) for row in rows if row["classified_side"] == "buy"
        )
        sell_volume = sum(
            float(row["dv"]) for row in rows if row["classified_side"] == "sell"
        )
        delta = buy_volume - sell_volume
        cvd = running_cvd.get(token, 0.0) + delta
        running_cvd[token] = cvd
        buy_depth = sum(float(row["depth_buy_qty"]) for row in rows)
        sell_depth = sum(float(row["depth_sell_qty"]) for row in rows)
        obi = (buy_depth - sell_depth) / (buy_depth + sell_depth) if buy_depth + sell_depth else 0.0
        spreads = [
            float(row["best_ask"]) - float(row["best_bid"])
            for row in rows
            if float(row["best_ask"] or 0) > 0 and float(row["best_bid"] or 0) > 0
        ]
        result.append({
            "timestamp": minute,
            "instrument_token": token,
            "index": rows[0]["index"],
            "symbol": rows[0]["symbol"],
            "open": ltps[0],
            "high": max(ltps),
            "low": min(ltps),
            "close": ltps[-1],
            "total_volume": buy_volume + sell_volume,
            "buy_volume": buy_volume,
            "sell_volume": sell_volume,
            "delta": delta,
            "cvd": cvd,
            "obi": obi,
            "avg_spread": sum(spreads) / len(spreads) if spreads else 0.0,
        })
    return result


def closing_reference_vwap(
    snapshot_rows: Iterable[Mapping[str, object]],
    index_name: str,
    session_date: str,
    start_time: str = "15:15",
    end_time: str = "15:45",
) -> float | None:
    """Reference-only future VWAP for the configured daily closing window."""
    selected = []
    for row in snapshot_rows:
        if row.get("index") != index_name or row.get("option_type") != "FUTURE":
            continue
        timestamp = str(row.get("timestamp", ""))
        if not timestamp.startswith(session_date):
            continue
        clock = timestamp[11:16]
        if not start_time <= clock < end_time:
            continue
        price = float(row.get("ltp") or 0)
        volume = float(row.get("dv") or 0)
        if price > 0 and volume > 0:
            selected.append((price, volume))
    volume_sum = sum(volume for _, volume in selected)
    if not volume_sum:
        return None
    return sum(price * volume for price, volume in selected) / volume_sum

