"""Paper-only live Fabio Valentini AMT shadow monitor.

It tails recorded order-flow snapshots and never imports or calls broker order APIs.
It is suitable for shadow monitoring only until at least 40 recorded sessions exist.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from dataclasses import replace
from datetime import date, datetime, time as clock_time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from candle_store import CsvTail
from fabio_orderflow_recorder import aggregate_snapshots, closing_reference_vwap
from india_market_rules import (
    DEFAULT_INDIA_SESSION,
    entry_deadline,
    flat_deadline,
)
from fabio_valenti import (
    FabioCandidate,
    FabioConfig,
    atr,
    calculate_session_vwap,
    calculate_volume_profile,
    detect_lvns,
    detect_bubbles,
    hybrid_scalper_candidate,
    pine_adapted_candidate,
    opening_range_breakout_candidate,
    setup1_expansion_candidate,
    setup2_mean_reversion_candidate,
    triple_a_candidate,
    update_atr_trailing_stop,
)
from hilega_backtest import load_archived_sessions


BASE_DIR = Path(__file__).resolve().parent
CANDLE_DIR = BASE_DIR / "data" / "candles"
REPORT_DIR = BASE_DIR / "data" / "reports"
IST = ZoneInfo("Asia/Kolkata")

EVENT_FIELDS = [
    "timestamp",
    "event",
    "index",
    "symbol",
    "setup",
    "state",
    "target_mode",
    "zone",
    "bubble_size",
    "cvd_state",
    "obi",
    "spread",
    "stop_to_spread_ratio",
    "model_delta",
    "gex_features",
    "calibration_bucket",
    "exit_reason",
    "data_quality_flags",
    "entry_premium",
    "exit_premium",
    "cash_required_inr",
    "gross_pnl_inr",
    "fees_inr",
    "net_pnl_inr",
]


def snapshot_path(session_date: date) -> Path:
    return CANDLE_DIR / f"fabio_flow_snapshots_{session_date:%Y%m%d}.csv"


def _target_mode_label(config: FabioConfig) -> str:
    if config.pine_adapted_enabled:
        return "pine_adapted_india"
    if config.hybrid_scalper_enabled:
        return "hybrid_v2_1.5R"
    return config.target_mode


def _candidate_zone(candidate: FabioCandidate, spot: float) -> str:
    if candidate.setup.startswith("HYBRID_"):
        return (
            f"entry={spot:.2f};stop={candidate.stop:.2f};"
            f"target={candidate.target:.2f};R={candidate.target_r:.2f}"
        )
    return f"{candidate.zone_low}:{candidate.zone_high}"


def event_path(session_date: date, config: FabioConfig) -> Path:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    suffix = _target_mode_label(config)
    if not config.hybrid_scalper_enabled:
        suffix += f"_gex{'on' if config.gex_enabled else 'off'}"
    suffix += (
        f"_risk{config.risk_pct:.2f}"
        f"_vwap{int(config.vwap_filter_enabled)}"
        f"_orb{int(config.orb_enabled)}"
        f"_tripleA{int(config.triple_a_enabled)}"
        f"_atrTrail{int(config.atr_trailing_enabled)}"
    )
    return REPORT_DIR / f"fabio_valenti_{session_date:%Y%m%d}_{suffix}_events.csv"


def append_event(path: Path, event: dict[str, object]) -> None:
    write_header = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=EVENT_FIELDS)
        if write_header:
            writer.writeheader()
        writer.writerow({field: event.get(field, "") for field in EVENT_FIELDS})
        file.flush()


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def _load_hybrid_history(
    session_date: date,
    max_sessions: int = 2,
) -> list[dict[str, str]]:
    rows_by_session_file: dict[
        tuple[date, Path],
        list[dict[str, str]],
    ] = {}
    def file_date(path: Path, prefix: str) -> date | None:
        try:
            return datetime.strptime(
                path.stem[len(prefix):],
                "%Y%m%d",
            ).date()
        except ValueError:
            return None

    historical_files = [
        (file_date(path, "historical_1minute_"), path)
        for path in CANDLE_DIR.glob("historical_1minute_*.csv")
    ]
    historical_files = [
        (file_day, path)
        for file_day, path in historical_files
        if file_day is not None and file_day <= session_date
    ]
    def add_file_rows(path: Path) -> None:
        with path.open("r", newline="", encoding="utf-8") as file:
            for row in csv.DictReader(file):
                option_type = row.get("option_type")
                if not option_type and row.get("is_future") == "1":
                    option_type = "FUTURE"
                if (
                    row.get("partial") == "1"
                    or row.get("index") != "NIFTY"
                    or option_type not in {"INDEX", "FUTURE", "VIX"}
                ):
                    continue
                try:
                    row_date = datetime.fromisoformat(row["timestamp"]).date()
                except (KeyError, ValueError):
                    continue
                if row_date >= session_date:
                    continue
                rows_by_session_file.setdefault((row_date, path), []).append({
                    **row,
                    "option_type": str(option_type),
                })

    def selected_rows() -> list[dict[str, str]]:
        rows_by_session: dict[date, list[dict[str, str]]] = {}
        for session in sorted(
            {session for session, _ in rows_by_session_file},
            reverse=True,
        )[:max_sessions]:
            candidates = [
                (path, rows)
                for (row_date, path), rows in rows_by_session_file.items()
                if row_date == session
            ]
            _, rows = max(
                candidates,
                key=lambda item: (
                    sum(row.get("option_type") == "INDEX" for row in item[1]),
                    sum(row.get("option_type") == "FUTURE" for row in item[1]),
                    len(item[1]),
                    int("historical_1minute_" in item[0].name),
                ),
            )
            rows_by_session[session] = rows
        return [
            row
            for session in sorted(rows_by_session)
            for row in rows_by_session[session]
        ]

    def has_trend_warmup(rows: list[dict[str, str]]) -> bool:
        index_bars = _hybrid_bars(
            rows, "NIFTY", "INDEX", datetime.max, []
        )
        return len(index_bars) >= 20

    if historical_files:
        add_file_rows(max(historical_files)[1])
        archived_rows = selected_rows()
        if has_trend_warmup(archived_rows):
            return archived_rows

    daily_files: dict[date, list[Path]] = {}
    for prefix in ("today_1minute_", "one_minute_"):
        for path in CANDLE_DIR.glob(f"{prefix}*.csv"):
            file_day = file_date(path, prefix)
            if file_day is not None and file_day < session_date:
                daily_files.setdefault(file_day, []).append(path)
    for file_day in sorted(daily_files, reverse=True)[:max_sessions]:
        for path in daily_files[file_day]:
            add_file_rows(path)
    return selected_rows()


def _hybrid_bars(
    candle_rows: list[dict[str, str]],
    index_name: str,
    option_type: str,
    as_of: datetime,
    history_rows: list[dict[str, str]],
) -> list[dict[str, object]]:
    result_by_timestamp: dict[datetime, dict[str, object]] = {}
    for row in history_rows + candle_rows:
        if (
            row.get("index") != index_name
            or row.get("option_type") != option_type
            or row.get("partial") == "1"
        ):
            continue
        minute_start = datetime.fromisoformat(row["timestamp"])
        minute_end = minute_start + timedelta(minutes=1)
        if minute_end > as_of:
            continue
        result_by_timestamp[minute_end] = {
            "timestamp": minute_end,
            "open": float(row["open"]),
            "high": float(row["high"]),
            "low": float(row["low"]),
            "close": float(row["close"]),
            "volume": float(row["volume"]),
        }
    return [result_by_timestamp[key] for key in sorted(result_by_timestamp)]


def _india_vix_context(
    candle_rows: list[dict[str, str]],
    history_rows: list[dict[str, str]],
    session_date: date,
) -> tuple[float | None, float | None, float | None]:
    all_rows = history_rows + candle_rows
    vix_rows = []
    nifty_rows = []
    for row in all_rows:
        if row.get("partial") == "1":
            continue
        try:
            timestamp = datetime.fromisoformat(row["timestamp"])
        except (KeyError, ValueError, TypeError):
            continue
        if timestamp.date() >= session_date:
            continue
        if row.get("index") == "NIFTY" and row.get("option_type") == "VIX":
            vix_rows.append((timestamp, row))
        if row.get("index") == "NIFTY" and row.get("option_type") == "INDEX":
            nifty_rows.append((timestamp, row))

    if not vix_rows:
        return None, None, None
    _, vix_row = max(vix_rows, key=lambda item: item[0])
    try:
        india_vix = float(vix_row["close"])
    except (KeyError, TypeError, ValueError):
        return None, None, None
    if india_vix <= 0:
        return None, None, None

    if not nifty_rows:
        return india_vix, None, None
    _, nifty_row = max(nifty_rows, key=lambda item: item[0])
    try:
        previous_nifty_close = float(nifty_row["close"])
    except (KeyError, TypeError, ValueError):
        return india_vix, None, None
    from math import sqrt
    one_sigma = previous_nifty_close * (india_vix / 100.0) / sqrt(252.0)
    return (
        india_vix,
        previous_nifty_close - one_sigma,
        previous_nifty_close + one_sigma,
    )


class SnapshotCache:
    def __init__(self, option_retention_minutes: int = 10):
        if option_retention_minutes < 1:
            raise ValueError("option_retention_minutes must be positive")
        self.option_retention_minutes = option_retention_minutes
        self.future_rows: list[dict[str, str]] = []
        self.option_rows: dict[str, dict[str, dict[str, str]]] = {}
        self.latest_timestamp: datetime | None = None

    def add(self, rows: list[dict[str, str]]) -> None:
        for row in rows:
            timestamp_text = row.get("timestamp", "")
            if not timestamp_text:
                continue
            timestamp = datetime.fromisoformat(timestamp_text)
            if self.latest_timestamp is None or timestamp > self.latest_timestamp:
                self.latest_timestamp = timestamp
            option_type = row.get("option_type")
            if option_type == "FUTURE":
                self.future_rows.append(row)
            elif option_type in {"CE", "PE"}:
                symbol = row.get("symbol", "")
                if symbol:
                    minute = timestamp.strftime("%Y-%m-%d %H:%M")
                    self.option_rows.setdefault(symbol, {})[minute] = row

        if self.latest_timestamp is not None:
            cutoff = self.latest_timestamp - timedelta(
                minutes=self.option_retention_minutes
            )
            cutoff_minute = cutoff.strftime("%Y-%m-%d %H:%M")
            for symbol, minute_rows in list(self.option_rows.items()):
                for minute in list(minute_rows):
                    if minute < cutoff_minute:
                        del minute_rows[minute]
                if not minute_rows:
                    del self.option_rows[symbol]

    def rows(self) -> list[dict[str, str]]:
        return self.future_rows + [
            row
            for minute_rows in self.option_rows.values()
            for row in minute_rows.values()
        ]


def _slippage(config: FabioConfig, index_name: str) -> float:
    return config.slippage_points * (
        config.sensex_slippage_multiplier if index_name == "SENSEX" else 1.0
    )


def _resample_future_snapshot(
    snapshot_rows: list[dict[str, str]],
    index_name: str,
    as_of: datetime,
) -> list[dict[str, object]]:
    bars: dict[datetime, list[dict[str, str]]] = {}
    for row in snapshot_rows:
        if row.get("index") != index_name or row.get("option_type") != "FUTURE":
            continue
        timestamp = datetime.fromisoformat(row["timestamp"])
        bucket = timestamp.replace(
            minute=timestamp.minute - timestamp.minute % 5,
            second=0,
            microsecond=0,
        )
        if bucket + timedelta(minutes=5) > as_of:
            continue
        bars.setdefault(bucket, []).append(row)
    result = []
    for bucket, group in sorted(bars.items()):
        ordered_group = sorted(group, key=lambda row: row["timestamp"])
        buy_volume = sum(
            float(row["dv"])
            for row in ordered_group
            if row.get("classified_side") == "buy"
        )
        sell_volume = sum(
            float(row["dv"])
            for row in ordered_group
            if row.get("classified_side") == "sell"
        )
        result.append({
            "timestamp": bucket.replace(second=0, microsecond=0) + timedelta(minutes=5),
            "open": float(ordered_group[0]["ltp"]),
            "high": max(float(row["ltp"]) for row in ordered_group),
            "low": min(float(row["ltp"]) for row in ordered_group),
            "close": float(ordered_group[-1]["ltp"]),
            "volume": buy_volume + sell_volume,
            "delta": buy_volume - sell_volume,
        })
    return result


def _latest_snapshot_for_index(
    snapshot_rows: list[dict[str, str]],
    index_name: str,
) -> dict[str, str] | None:
    candidates = [
        row for row in snapshot_rows
        if row.get("index") == index_name
        and row.get("option_type") == "FUTURE"
    ]
    return sorted(candidates, key=lambda row: row["timestamp"])[-1] if candidates else None


def _latest_option_snapshot(
    snapshot_rows: list[dict[str, str]],
    symbol: str,
    timestamp: datetime,
) -> dict[str, str] | None:
    candidates = [
        row for row in snapshot_rows
        if row.get("symbol") == symbol
        and datetime.fromisoformat(row["timestamp"]) <= timestamp
    ]
    return sorted(candidates, key=lambda row: row["timestamp"])[-1] if candidates else None


def _select_option(
    candle_rows: list[dict[str, str]],
    index_name: str,
    spot: float,
    direction: str,
    timestamp: datetime,
    config: FabioConfig,
) -> dict[str, str] | None:
    if index_name not in {"NIFTY", "SENSEX"}:
        return None
    option_type = "CE" if direction == "long" else "PE"
    candidates: list[tuple[date, float, dict[str, str]]] = []
    for row in candle_rows:
        if (
            row.get("index") != index_name
            or row.get("option_type") != option_type
            or row.get("partial") == "1"
        ):
            continue
        row_time = datetime.fromisoformat(row["timestamp"])
        if row_time > timestamp:
            continue
        expiry = _contract_expiry(row)
        if expiry is None or expiry < timestamp.date():
            continue
        if expiry == timestamp.date() and not config.allow_expiry_day:
            continue
        try:
            strike = float(row["strike"])
        except (KeyError, TypeError, ValueError):
            continue
        candidates.append((expiry, strike, row))
    if not candidates:
        return None
    nearest_expiry = min(item[0] for item in candidates)
    expiry_candidates = [
        item for item in candidates if item[0] == nearest_expiry
    ]
    strikes = sorted({item[1] for item in expiry_candidates})
    atm_strike = min(strikes, key=lambda strike: abs(strike - spot))
    itm_strike = (
        max((strike for strike in strikes if strike < spot), default=None)
        if option_type == "CE"
        else min((strike for strike in strikes if strike > spot), default=None)
    )
    allowed_strikes = {atm_strike}
    if itm_strike is not None:
        allowed_strikes.add(itm_strike)
    eligible = [
        item for item in expiry_candidates
        if item[1] in allowed_strikes
    ]
    _, _, row = min(
        eligible,
        key=lambda item: (abs(item[1] - spot), item[2]["symbol"]),
    )
    return row


def _option_premium(snapshot: dict[str, str] | None) -> float | None:
    if snapshot:
        ask = float(snapshot.get("best_ask") or 0)
        if ask > 0:
            return ask
    return None


def _hybrid_spot_exit_reason(
    direction: str,
    low: float,
    high: float,
    stop: float,
    target: float,
    force_exit: bool = False,
) -> str | None:
    if force_exit:
        return "HYBRID_FORCE_EXIT"
    if direction == "long":
        if low <= stop:
            return "HYBRID_SPOT_STOP"
        if high >= target:
            return "HYBRID_SPOT_TARGET"
    elif direction == "short":
        if high >= stop:
            return "HYBRID_SPOT_STOP"
        if low <= target:
            return "HYBRID_SPOT_TARGET"
    return None


def _hybrid_bid_exit_fill(
    snapshot_rows: list[dict[str, str]],
    symbol: str,
    timestamp: datetime,
    max_age_seconds: float,
    tick_size: float,
    slippage: float,
) -> float | None:
    snapshot = _latest_option_snapshot(snapshot_rows, symbol, timestamp)
    if snapshot is None:
        return None
    bid = float(snapshot.get("best_bid") or 0)
    quote_time = datetime.fromisoformat(snapshot["timestamp"])
    age = (timestamp - quote_time).total_seconds()
    if bid <= 0 or age < 0 or age > max_age_seconds:
        return None
    return _round_to_tick(
        bid - slippage,
        tick_size,
        round_up=False,
    )


def _round_trip_cost(
    config: FabioConfig,
    index_name: str,
    entry: float,
    exit_price: float,
    quantity: int,
) -> float | None:
    if any(value is None for value in (
        config.brokerage_per_order_inr,
        config.gst_rate,
        config.sebi_charge_rate,
        config.stamp_duty_rate,
    )):
        return None
    exchange_rate = (
        config.nse_option_exchange_charge_rate
        if index_name == "NIFTY"
        else config.bse_option_exchange_charge_rate
    ) or config.exchange_charge_rate
    if exchange_rate is None:
        return None
    turnover = (entry + exit_price) * quantity
    brokerage = float(config.brokerage_per_order_inr) * 2
    stt = exit_price * quantity * config.option_sell_stt_rate
    exchange = turnover * float(exchange_rate)
    sebi = turnover * float(config.sebi_charge_rate)
    stamp = entry * quantity * float(config.stamp_duty_rate)
    gst = float(config.gst_rate) * (brokerage + exchange + sebi)
    return round(brokerage + stt + exchange + sebi + stamp + gst, 2)


def _hybrid_cost_to_initial_risk_ratio(
    config: FabioConfig,
    index_name: str,
    entry: float,
    premium_stop_distance: float,
    spread: float,
    quantity: int,
    tick_size: float,
) -> float | None:
    if premium_stop_distance <= 0 or quantity <= 0:
        return None
    estimated_stop_exit = max(tick_size, entry - premium_stop_distance)
    fees = _round_trip_cost(
        config,
        index_name,
        entry,
        estimated_stop_exit,
        quantity,
    )
    if fees is None:
        return None
    round_trip_costs = fees + (
        2 * _slippage(config, index_name) + spread
    ) * quantity
    initial_risk = premium_stop_distance * quantity
    return round_trip_costs / initial_risk


def _contract_expiry(row: dict[str, str]) -> date | None:
    try:
        return date.fromisoformat(row.get("expiry", ""))
    except ValueError:
        return None


def _contract_size(
    snapshot_rows: list[dict[str, str]],
    symbol: str,
) -> tuple[int | None, float | None]:
    rows = [row for row in snapshot_rows if row.get("symbol") == symbol]
    if not rows:
        return None, None
    latest = max(rows, key=lambda row: row["timestamp"])
    try:
        lot_size = int(latest["lot_size"])
        tick_size = float(latest["tick_size"])
    except (KeyError, TypeError, ValueError):
        return None, None
    if lot_size <= 0 or tick_size <= 0:
        return None, None
    return lot_size, tick_size


def _round_to_tick(price: float, tick_size: float, *, round_up: bool) -> float:
    import math

    units = price / tick_size
    nearest = round(units)
    if math.isclose(units, nearest, rel_tol=0.0, abs_tol=1e-9):
        units = float(nearest)
    rounded = math.ceil(units) if round_up else math.floor(units)
    return round(rounded * tick_size, 10)


def print_run_config(config: FabioConfig) -> None:
    print(
        "Fabio paper config | orders=disabled | target_mode={}".format(
            _target_mode_label(config)
        )
    )
    print(
        "Session: open={}; expiry close={}; non-expiry close={}; flat offset={}m; "
        "no-entry offset={}m".format(
            config.session.session_open,
            config.session.expiring_close,
            config.session.non_expiring_close,
            config.session.flat_by_offset_minutes,
            config.session.no_new_entry_offset_minutes,
        )
    )
    print(
        "Cash/fees: cash={}; brokerage/order={}; NSE_exchange_rate={}; "
        "BSE_exchange_rate={}; GST_rate={}; "
        "SEBI_rate={}; stamp_rate={}; option_sell_STT_rate={}; "
        "exercise_STT_rate={}; futures_sell_STT_rate={}".format(
            config.available_cash_inr,
            config.brokerage_per_order_inr,
            config.nse_option_exchange_charge_rate or config.exchange_charge_rate,
            config.bse_option_exchange_charge_rate or config.exchange_charge_rate,
            config.gst_rate,
            config.sebi_charge_rate,
            config.stamp_duty_rate,
            config.option_sell_stt_rate,
            config.option_exercise_stt_rate,
            config.futures_sell_stt_rate,
        )
    )
    print(
        "Pine-inspired paper variants: VWAP_filter={}; ORB={} ({}m); "
        "Triple_A={}; ATR_trailing={}; hybrid_scalper={}; pine_adapted={}; "
        "india_vix_threshold={}".format(
            config.vwap_filter_enabled,
            config.orb_enabled,
            config.orb_minutes,
            config.triple_a_enabled,
            config.atr_trailing_enabled,
            config.hybrid_scalper_enabled,
            config.pine_adapted_enabled,
            config.india_vix_threshold,
        )
    )


def _read_paper_settings() -> dict[str, object]:
    path = BASE_DIR / "fabio_paper_settings.json"
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as file:
        value = json.load(file)
    if not isinstance(value, dict):
        raise ValueError(f"Paper settings must be a JSON object: {path}")
    return value


def run_shadow_monitor(config: FabioConfig, poll_seconds: float = 2.0) -> None:
    session_date = datetime.now(IST).date()
    source = snapshot_path(session_date)
    events = event_path(session_date, config)
    tail = CsvTail()
    skipped_existing_snapshots = False
    if source.exists():
        skipped_bytes = tail.skip_existing(source)
        if skipped_bytes:
            skipped_existing_snapshots = True
            print(
                "Existing order-flow snapshots skipped at startup "
                "to avoid loading the full file."
            )
    snapshot_cache = SnapshotCache()
    candle_path = CANDLE_DIR / f"one_minute_{session_date:%Y%m%d}.csv"
    candle_rows = _read_csv(candle_path)
    hybrid_candle_rows = [
        row for row in candle_rows
        if row.get("option_type") in {"INDEX", "FUTURE", "VIX"}
    ] if config.hybrid_scalper_enabled or config.pine_adapted_enabled else []
    hybrid_history_rows = (
        _load_hybrid_history(session_date)
        if config.hybrid_scalper_enabled or config.pine_adapted_enabled
        else []
    )
    candle_tail = CsvTail()
    if candle_path.exists():
        candle_tail.skip_existing(candle_path)
    position: dict[str, object] | None = None
    seen_buckets: set[tuple[str, str, str]] = set()
    trades_today = 0
    consecutive_losses = 0
    halted = False
    daily_realized_pnl = 0.0
    daily_loss_limit = config.daily_loss_limit_inr
    printed_reference_vwap: set[str] = set()
    print_run_config(config)
    print(
        f"FABIO VALENTI SHADOW MONITOR | {session_date} "
        "| PAPER-ONLY, NO BROKER ORDERS | waiting for " + str(source)
    )
    append_event(events, {
        "timestamp": datetime.now(IST).replace(tzinfo=None).strftime(
            "%Y-%m-%d %H:%M:%S"
        ),
        "event": "MONITOR_STARTED",
        "index": "ALL",
        "state": "STARTUP",
        "target_mode": _target_mode_label(config),
        "exit_reason": (
            "EXISTING_SNAPSHOTS_SKIPPED"
            if skipped_existing_snapshots
            else "WAITING_FOR_NEW_SNAPSHOTS"
        ),
        "data_quality_flags": (
            "PAPER_ONLY;INCREMENTAL_SNAPSHOT_CACHE;NO_BROKER_ORDERS"
        ),
    })
    if not source.exists():
        print("Start candle_engine.py so it records FULL snapshots.")
    while True:
        try:
            new_rows = tail.read_new_rows(source)
            new_candle_rows = candle_tail.read_new_rows(candle_path)
            new_hybrid_candle_rows = [
                row for row in new_candle_rows
                if row.get("option_type") in {"INDEX", "FUTURE", "VIX"}
                and row.get("partial") != "1"
            ] if config.hybrid_scalper_enabled or config.pine_adapted_enabled else []
            hybrid_updated_indices = {
                row.get("index", "")
                for row in new_hybrid_candle_rows
                if row.get("option_type") == "INDEX"
            }
            if new_rows:
                snapshot_cache.add(new_rows)
            if new_rows or new_candle_rows:
                if new_candle_rows:
                    candle_rows.extend(new_candle_rows)
                    if config.hybrid_scalper_enabled or config.pine_adapted_enabled:
                        hybrid_candle_rows.extend(
                            row for row in new_candle_rows
                            if row.get("option_type") in {"INDEX", "FUTURE", "VIX"}
                            and row.get("partial") != "1"
                        )
                snapshot_rows = snapshot_cache.rows()
                now = datetime.now(IST).replace(tzinfo=None)
                if now.time() >= config.session.reference_vwap_end:
                    scan_indices = (
                        ("NIFTY",)
                        if config.hybrid_scalper_enabled or config.pine_adapted_enabled
                        else ("NIFTY", "SENSEX")
                    )
                    for index_name in scan_indices:
                        if index_name in printed_reference_vwap:
                            continue
                        reference = closing_reference_vwap(
                            snapshot_rows,
                            index_name,
                            session_date.isoformat(),
                            config.session.reference_vwap_start.strftime("%H:%M"),
                            config.session.reference_vwap_end.strftime("%H:%M"),
                        )
                        if reference is not None:
                            append_event(events, {
                                "timestamp": now.strftime("%Y-%m-%d %H:%M:%S"),
                                "event": "REFERENCE_ONLY_DAILY_CLOSING_VWAP",
                                "index": index_name,
                                "symbol": "",
                                "setup": "",
                                "state": "REFERENCE_ONLY",
                                "target_mode": _target_mode_label(config),
                                "zone": f"{reference:.4f}",
                                "data_quality_flags": (
                                    "15:15-15:45_VOLUME_WEIGHTED_PROXY; "
                                    "NOT_USED_FOR_ENTRY_OR_EXIT"
                                ),
                            })
                            printed_reference_vwap.add(index_name)

                if position is not None:
                    is_hybrid_position = str(position["setup"]).startswith("HYBRID_")
                    if is_hybrid_position and position.get("pending_exit_reason"):
                        position_bars: list[dict[str, object]] = [{
                            "timestamp": now,
                            "pending_exit": True,
                        }]
                    elif is_hybrid_position:
                        position_bars = []
                        for row in candle_rows:
                            if (
                                row.get("index") != position["index"]
                                or row.get("option_type") != "INDEX"
                                or row.get("partial") == "1"
                            ):
                                continue
                            minute_start = datetime.fromisoformat(row["timestamp"])
                            minute_end = minute_start + timedelta(minutes=1)
                            if (
                                minute_end <= position["entry_timestamp"]
                                or minute_end > now
                            ):
                                continue
                            position_bars.append({
                                "timestamp": minute_end,
                                "open": float(row["open"]),
                                "high": float(row["high"]),
                                "low": float(row["low"]),
                                "close": float(row["close"]),
                            })
                        if now.time() >= clock_time(15, 20):
                            position_bars.append({
                                "timestamp": now,
                                "force_exit": True,
                            })
                        position_bars.sort(key=lambda bar: bar["timestamp"])
                    else:
                        option_rows = [
                            row for row in candle_rows
                            if row.get("symbol") == position["symbol"]
                            and datetime.fromisoformat(row["timestamp"]) <= now
                            and datetime.fromisoformat(row["timestamp"]) > position["entry_timestamp"]
                            and row.get("partial") != "1"
                        ]
                        position_bars = sorted(
                            option_rows,
                            key=lambda row: row["timestamp"],
                        )

                    for bar in position_bars:
                        bar_time = bar["timestamp"]
                        timestamp = (
                            bar_time
                            if isinstance(bar_time, datetime)
                            else datetime.fromisoformat(str(bar_time))
                        )
                        exit_reason = ""
                        exit_price = None
                        low = float(bar.get("low", 0.0))
                        high = float(bar.get("high", 0.0))
                        if is_hybrid_position:
                            if bar.get("pending_exit"):
                                exit_reason = str(position["pending_exit_reason"])
                            else:
                                exit_reason = _hybrid_spot_exit_reason(
                                    str(position["direction"]),
                                    low,
                                    high,
                                    float(position["underlying_stop"]),
                                    float(position["underlying_target"]),
                                    force_exit=(
                                        bool(bar.get("force_exit"))
                                        or timestamp.time() >= clock_time(15, 20)
                                    ),
                                ) or ""
                            if exit_reason:
                                quote_as_of = now if bar.get("pending_exit") else timestamp
                                exit_price = _hybrid_bid_exit_fill(
                                    snapshot_rows,
                                    str(position["symbol"]),
                                    quote_as_of,
                                    config.snapshot_fresh_seconds,
                                    float(position["tick_size"]),
                                    _slippage(config, str(position["index"])),
                                )
                                if exit_price is None:
                                    if not position.get("pending_exit_reason"):
                                        append_event(events, {
                                            "timestamp": quote_as_of.strftime(
                                                "%Y-%m-%d %H:%M:%S"
                                            ),
                                            "event": "HYBRID_EXIT_PENDING",
                                            "index": position["index"],
                                            "symbol": position["symbol"],
                                            "setup": position["setup"],
                                            "exit_reason": "NO_FRESH_OPTION_BID",
                                            "data_quality_flags": (
                                                f"UNDERLYING_TRIGGER={exit_reason};"
                                                "POSITION_REMAINS_OPEN"
                                            ),
                                        })
                                    position["pending_exit_reason"] = exit_reason
                                    break
                                position.pop("pending_exit_reason", None)
                        else:
                            initial_stop = float(position["premium_stop"])
                            trailing_stop = position.get("trailing_stop")
                            stop = max(
                                initial_stop,
                                float(trailing_stop) if trailing_stop is not None else initial_stop,
                            )
                            target = float(position["premium_target"])
                            if low <= stop:
                                exit_reason = (
                                    "ATR_TRAIL_STOP"
                                    if trailing_stop is not None and stop > initial_stop
                                    else "STOP"
                                )
                                stop_open = float(bar["open"])
                                raw_exit = min(stop, stop_open)
                                exit_price = _round_to_tick(
                                    raw_exit - _slippage(config, str(position["index"])),
                                    float(position["tick_size"]),
                                    round_up=False,
                                )
                            elif high >= target:
                                exit_reason = (
                                    "TARGET_2R"
                                    if str(position["setup"]).startswith("PINE_")
                                    else "TARGET_POC"
                                )
                                exit_price = _round_to_tick(
                                    target - _slippage(config, str(position["index"])),
                                    float(position["tick_size"]),
                                    round_up=False,
                                )
                            position_expiry = _contract_expiry({
                                "expiry": str(position["expiry"])
                            })
                            contract_flat_deadline = flat_deadline(
                                timestamp.date(),
                                position_expiry,
                                config.session,
                            )
                            if timestamp >= contract_flat_deadline and exit_price is None:
                                exit_reason = "FLAT_CONTRACT_OFFSET"
                                snapshot = _latest_option_snapshot(
                                    snapshot_rows,
                                    str(position["symbol"]),
                                    timestamp,
                                )
                                raw_exit = (
                                    float(snapshot["best_bid"])
                                    if snapshot and float(snapshot["best_bid"] or 0) > 0
                                    else float(bar["close"])
                                )
                                exit_price = _round_to_tick(
                                    raw_exit - _slippage(config, str(position["index"])),
                                    float(position["tick_size"]),
                                    round_up=False,
                                )
                        if (
                            not is_hybrid_position
                            and exit_price is None
                            and config.atr_trailing_enabled
                        ):
                            option_history = [
                                {
                                    "high": float(row["high"]),
                                    "low": float(row["low"]),
                                    "close": float(row["close"]),
                                }
                                for row in candle_rows
                                if row.get("symbol") == position["symbol"]
                                and row.get("partial") != "1"
                                and datetime.fromisoformat(row["timestamp"]) <= timestamp
                            ]
                            option_atr = atr(option_history)
                            highest_premium = max(
                                float(position.get("highest_option_premium", position["entry"])),
                                high,
                            )
                            position["highest_option_premium"] = highest_premium
                            trail = update_atr_trailing_stop(
                                float(position["entry"]),
                                highest_premium,
                                option_atr,
                                initial_stop,
                                config.atr_trail_activation_multiple,
                                config.atr_trail_offset_multiple,
                            )
                            if trail is not None:
                                position["trailing_stop"] = _round_to_tick(
                                    trail,
                                    float(position["tick_size"]),
                                    round_up=False,
                                )
                        if exit_price is not None:
                            quantity = int(position["lot_size"]) * int(position["lots"])
                            points = exit_price - float(position["entry"])
                            gross = points * quantity
                            costs = _round_trip_cost(
                                config,
                                str(position["index"]),
                                float(position["entry"]),
                                exit_price,
                                quantity,
                            )
                            if costs is None:
                                raise RuntimeError(
                                    "Broker fee schedule is required before paper entries"
                                )
                            net = gross - costs
                            daily_realized_pnl += net
                            trades_today += 0
                            consecutive_losses = consecutive_losses + 1 if net < 0 else 0
                            append_event(events, {
                                "timestamp": timestamp.strftime("%Y-%m-%d %H:%M:%S"),
                                "event": "PAPER_SELL",
                                "index": position["index"],
                                "symbol": position["symbol"],
                                "setup": position["setup"],
                                "state": position["state"],
                                "target_mode": _target_mode_label(config),
                                "zone": f"{position['zone_low']}:{position['zone_high']}",
                                "bubble_size": position["bubble_size"],
                                "cvd_state": position["cvd_state"],
                                "obi": position["obi"],
                                "spread": position["spread"],
                                "stop_to_spread_ratio": position["stop_to_spread_ratio"],
                                "model_delta": position["model_delta"],
                                "gex_features": "gex_proxy_enabled" if config.gex_enabled else "gex_disabled",
                                "calibration_bucket": "uncalibrated",
                                "exit_reason": exit_reason,
                                "data_quality_flags": (
                                    (
                                        "UNDERLYING_SPOT_TRIGGER;OPTION_BID_MINUS_SLIPPAGE"
                                        if is_hybrid_position
                                        else "PAPER_FILL_BEST_BID_MINUS_SLIPPAGE"
                                    )
                                    + (
                                        ";OPTION_PREMIUM_ATR_TRAIL_PROXY"
                                        if config.atr_trailing_enabled and not is_hybrid_position
                                        else ""
                                    )
                                ),
                                "entry_premium": f"{float(position['entry']):.2f}",
                                "exit_premium": f"{exit_price:.2f}",
                                "gross_pnl_inr": f"{gross:.2f}",
                                "fees_inr": f"{costs:.2f}",
                                "net_pnl_inr": f"{net:.2f}",
                            })
                            position = None
                            if net < 0 and consecutive_losses >= config.consecutive_loss_pause:
                                halted = True
                            if daily_loss_limit is not None and daily_realized_pnl <= -daily_loss_limit:
                                halted = True
                            break

                scan_indices = (
                    ("NIFTY",)
                    if config.hybrid_scalper_enabled or config.pine_adapted_enabled
                    else ("NIFTY", "SENSEX")
                )
                for index_name in scan_indices:
                    as_of = datetime.now(IST).replace(tzinfo=None)
                    if config.hybrid_scalper_enabled or config.pine_adapted_enabled:
                        if index_name not in hybrid_updated_indices:
                            continue
                        spot_rows = _hybrid_bars(
                            hybrid_candle_rows,
                            index_name,
                            "INDEX",
                            as_of,
                            hybrid_history_rows,
                        )
                        future_rows = _hybrid_bars(
                            hybrid_candle_rows,
                            index_name,
                            "FUTURE",
                            as_of,
                            hybrid_history_rows,
                        )
                    else:
                        spot_rows = []
                        future_rows = _resample_future_snapshot(
                            snapshot_rows,
                            index_name,
                            as_of,
                        )
                    if config.hybrid_scalper_enabled:
                        if not spot_rows:
                            continue
                        complete = spot_rows[-1]
                    else:
                        if len(future_rows) < 14:
                            continue
                        complete = future_rows[-1]
                    timestamp = datetime.fromisoformat(str(complete["timestamp"]))
                    if timestamp.time() < config.session.session_open:
                        continue
                    bucket_key = (timestamp.strftime("%Y-%m-%d %H:%M"), index_name, str(complete["close"]))
                    if bucket_key in seen_buckets:
                        continue
                    seen_buckets.add(bucket_key)

                    bin_size = config.future_bin_nifty if index_name == "NIFTY" else config.future_bin_sensex
                    profile = calculate_volume_profile(
                        future_rows,
                        bin_size,
                        config.value_area_pct,
                    )
                    if (
                        profile is None
                        and not config.hybrid_scalper_enabled
                        and not config.pine_adapted_enabled
                    ):
                        continue
                    atr_value = atr(future_rows)
                    closes = [float(bar["close"]) for bar in future_rows[-config.out_balance_close_count:]]
                    outside_up = len(closes) == config.out_balance_close_count and all(close >= profile.vah for close in closes)
                    outside_down = len(closes) == config.out_balance_close_count and all(close <= profile.val for close in closes)
                    state = "TRANSITION"
                    if atr_value is not None:
                        expansion = closes[-1] - closes[0] >= config.range_expansion_atr * atr_value
                        contraction = closes[0] - closes[-1] >= config.range_expansion_atr * atr_value
                        if outside_up and expansion:
                            state = "OUT_OF_BALANCE_UP"
                        elif outside_down and contraction:
                            state = "OUT_OF_BALANCE_DOWN"
                        elif all(profile.val <= close <= profile.vah for close in closes):
                            state = "BALANCE"

                    spot_row = _latest_snapshot_for_index(snapshot_rows, index_name)
                    spot = float(complete["close"])
                    if spot_row and not config.hybrid_scalper_enabled:
                        spot = float(spot_row.get("ltp") or spot)

                    future_snapshot = _latest_snapshot_for_index(snapshot_rows, index_name)
                    if (
                        not config.hybrid_scalper_enabled
                        and (future_snapshot is None or not future_snapshot.get("lot_size"))
                    ):
                        continue
                    future_lot_size = (
                        int(future_snapshot["lot_size"])
                        if future_snapshot and future_snapshot.get("lot_size")
                        else 0
                    )
                    bubbles = detect_bubbles(
                        [
                            row for row in snapshot_rows
                            if row.get("index") == index_name
                            and row.get("option_type") == "FUTURE"
                        ],
                        lot_size=future_lot_size or 1,
                        rolling_minutes=config.bubble_rolling_minutes,
                        absolute_lots=config.bubble_abs_lots,
                    )
                    bubble = bubbles[-1] if future_lot_size and bubbles else None
                    bubble_size = float(bubble["size"]) if bubble else 0.0
                    bubble_threshold = float(bubble["threshold"]) if bubble else 0.0
                    bubble_direction = (
                        "long"
                        if bubble and bubble["side"] == "buy"
                        else "short"
                        if bubble and bubble["side"] == "sell"
                        else None
                    )

                    cvd_state = "neutral"
                    index_bars = aggregate_snapshots([
                        row for row in snapshot_rows
                        if row.get("index") == index_name
                        and row.get("option_type") == "FUTURE"
                    ])
                    if len(index_bars) >= 3:
                        cvd_values = [float(bar["cvd"]) for bar in index_bars[-3:]]
                        if cvd_values[-1] > cvd_values[0]:
                            cvd_state = "leading_up"
                        elif cvd_values[-1] < cvd_values[0]:
                            cvd_state = "leading_down"

                    candidate = None
                    setup = ""
                    hybrid_diagnostics: dict[str, object] = {}
                    if config.pine_adapted_enabled:
                        pine_diagnostics: dict[str, object] = {}
                        india_vix, vix_range_low, vix_range_high = _india_vix_context(
                            hybrid_candle_rows,
                            hybrid_history_rows,
                            session_date,
                        )
                        candidate = pine_adapted_candidate(
                            spot_rows,
                            future_rows,
                            index_name,
                            session_open=config.session.session_open,
                            india_vix=india_vix,
                            india_vix_threshold=config.india_vix_threshold,
                            vix_expected_range_low=vix_range_low,
                            vix_expected_range_high=vix_range_high,
                            diagnostics=pine_diagnostics,
                        )
                        append_event(events, {
                            "timestamp": timestamp.strftime("%Y-%m-%d %H:%M:%S"),
                            "event": "PINE_ADAPT_SCAN",
                            "index": index_name,
                            "setup": candidate.setup if candidate else "",
                            "state": candidate.state if candidate else state,
                            "target_mode": _target_mode_label(config),
                            "exit_reason": pine_diagnostics.get(
                                "result",
                                "NO_CANDIDATE",
                            ),
                            "data_quality_flags": ";".join(
                                f"{key.upper()}={value}"
                                for key, value in pine_diagnostics.items()
                            ),
                        })
                        if candidate is not None:
                            setup = candidate.setup
                            state = candidate.state
                            bubble_size = candidate.bubble_size
                            cvd_state = candidate.cvd_state
                    elif config.hybrid_scalper_enabled:
                        candidate = hybrid_scalper_candidate(
                            spot_rows,
                            index_name,
                            session_open=config.session.session_open,
                            diagnostics=hybrid_diagnostics,
                        )
                        diagnostic_values = hybrid_diagnostics or {
                            "result": "INSUFFICIENT_SIGNAL_CONTEXT"
                        }
                        append_event(events, {
                            "timestamp": timestamp.strftime("%Y-%m-%d %H:%M:%S"),
                            "event": "HYBRID_SCAN",
                            "index": index_name,
                            "setup": candidate.setup if candidate else "",
                            "state": candidate.state if candidate else state,
                            "target_mode": _target_mode_label(config),
                            "exit_reason": diagnostic_values.get(
                                "result",
                                "NO_CANDIDATE",
                            ),
                            "data_quality_flags": ";".join(
                                f"{key.upper()}={value}"
                                for key, value in diagnostic_values.items()
                            ),
                        })
                        if candidate is not None:
                            setup = candidate.setup
                            state = candidate.state
                            bubble_size = candidate.bubble_size
                            cvd_state = candidate.cvd_state
                    elif state in {"OUT_OF_BALANCE_UP", "OUT_OF_BALANCE_DOWN"}:
                        lvns = detect_lvns(
                            profile,
                            bin_size,
                            config.lvn_smoothing,
                            config.lvn_width_bins,
                        )
                        direction = "long" if state == "OUT_OF_BALANCE_UP" else "short"
                        prior_profile_poc = profile.poc
                        sessions = load_archived_sessions()
                        prior_dates = [day for day in sessions if day < session_date]
                        if prior_dates:
                            _, prior_rows = sessions[max(prior_dates)]
                            prior_future = [
                                bar for bar in prior_rows
                                if bar.get("index") == index_name
                                and bar.get("option_type") == "FUTURE"
                                and bar.get("partial") != "1"
                            ]
                            prior_bars = [
                                {
                                    "high": float(row["high"]),
                                    "low": float(row["low"]),
                                    "close": float(row["close"]),
                                    "volume": float(row["volume"]),
                                }
                                for row in prior_future
                            ]
                            prior_profile = calculate_volume_profile(prior_bars, bin_size, config.value_area_pct)
                            if prior_profile:
                                prior_profile_poc = prior_profile.poc
                        cvd_leading = (
                            (direction == "long" and cvd_state == "leading_up")
                            or (direction == "short" and cvd_state == "leading_down")
                        )
                        candidate = setup1_expansion_candidate(
                            timestamp,
                            state,
                            direction,
                            spot,
                            lvns,
                            bubble_direction,
                            bubble_size,
                            bubble_threshold,
                            cvd_leading,
                            prior_profile_poc,
                            config.target_min_r,
                            config.lvn_reaction_bins * bin_size,
                        )
                        setup = "SETUP1_OUT_OF_BALANCE_EXPANSION"
                    elif state == "BALANCE" and len(future_rows) >= 2:
                        previous = float(future_rows[-2]["close"])
                        actual_bubble_direction = (
                            str(bubble["side"])
                            if bubble is not None
                            else None
                        )
                        candidate = setup2_mean_reversion_candidate(
                            timestamp,
                            state,
                            spot,
                            previous,
                            profile.vah,
                            profile.val,
                            profile.poc,
                            actual_bubble_direction,
                            bubble_size,
                            bubble_threshold,
                            config.inside_buffer_points,
                        )
                        setup = "SETUP2_BALANCE_MEAN_REVERSION"

                    if (
                        candidate is None
                        and not config.hybrid_scalper_enabled
                        and config.orb_enabled
                    ):
                        candidate = opening_range_breakout_candidate(
                            future_rows,
                            index_name,
                            config.session.session_open,
                            config.orb_minutes,
                        )
                        if candidate is not None:
                            setup = candidate.setup
                    if (
                        candidate is None
                        and not config.hybrid_scalper_enabled
                        and config.triple_a_enabled
                    ):
                        triple_a_bars = []
                        for bar in index_bars:
                            bar_start = datetime.fromisoformat(str(bar["timestamp"]))
                            if bar_start + timedelta(minutes=1) > timestamp:
                                continue
                            triple_a_bars.append({
                                "timestamp": bar_start + timedelta(minutes=1),
                                "open": float(bar["open"]),
                                "high": float(bar["high"]),
                                "low": float(bar["low"]),
                                "close": float(bar["close"]),
                                "volume": float(bar["total_volume"]),
                                "delta": float(bar["delta"]),
                            })
                        candidate = triple_a_candidate(triple_a_bars, index_name)
                        if candidate is not None:
                            setup = candidate.setup

                    if (
                        candidate is not None
                        and config.vwap_filter_enabled
                        and not config.hybrid_scalper_enabled
                    ):
                        session_vwap = calculate_session_vwap(future_rows)
                        direction = (
                            "long"
                            if candidate.direction in {"long", "buy"}
                            else "short"
                        )
                        signal_close = float(complete["close"])
                        aligned = (
                            session_vwap is not None
                            and (
                                (direction == "long" and signal_close > session_vwap)
                                or (direction == "short" and signal_close < session_vwap)
                            )
                        )
                        if not aligned:
                            append_event(events, {
                                "timestamp": timestamp.strftime("%Y-%m-%d %H:%M:%S"),
                                "event": "SHADOW_SUPPRESSED",
                                "index": index_name,
                                "setup": setup,
                                "state": state,
                                "target_mode": _target_mode_label(config),
                                "exit_reason": (
                                    "VWAP_UNAVAILABLE"
                                    if session_vwap is None
                                    else "VWAP_DIRECTION_FILTER"
                                ),
                                "data_quality_flags": "FUTURES_SESSION_VWAP_FILTER",
                            })
                            candidate = None

                    if candidate is not None:
                        direction = "long" if candidate.direction in {"long", "buy"} else "short"
                        option_row = _select_option(
                            candle_rows,
                            index_name,
                            spot,
                            direction,
                            timestamp,
                            config,
                        )
                        if option_row is None:
                            append_event(events, {
                                "timestamp": timestamp.strftime("%Y-%m-%d %H:%M:%S"),
                                "event": "SHADOW_SUPPRESSED",
                                "index": index_name,
                                "symbol": "",
                                "setup": setup,
                                "state": state,
                                "target_mode": _target_mode_label(config),
                                "zone": _candidate_zone(candidate, spot),
                                "bubble_size": f"{bubble_size:.2f}",
                                "cvd_state": cvd_state,
                                "obi": "",
                                "spread": "",
                                "stop_to_spread_ratio": "",
                                "model_delta": f"{candidate.model_delta:.4f}",
                                "gex_features": "gex_proxy_enabled" if config.gex_enabled else "gex_disabled",
                                "calibration_bucket": "uncalibrated",
                                "exit_reason": "NO_OPTION_LEG",
                                "data_quality_flags": (
                                    "PAPER_ONLY;"
                                    + ";".join(candidate.data_quality_flags)
                                ),
                            })
                        else:
                            option_snapshot = _latest_option_snapshot(
                                snapshot_rows,
                                str(option_row["symbol"]),
                                timestamp,
                            )
                            now_snapshot = datetime.now(IST).replace(tzinfo=None)
                            stale = True
                            if option_snapshot:
                                snapshot_time = datetime.fromisoformat(option_snapshot["timestamp"])
                                stale = abs((now_snapshot - snapshot_time).total_seconds()) > config.snapshot_fresh_seconds
                            entry = _option_premium(option_snapshot)
                            expiry_date = _contract_expiry(option_row)
                            lot_size, tick_size = _contract_size(
                                snapshot_rows,
                                str(option_row["symbol"]),
                            )
                            bid = float(option_snapshot["best_bid"]) if option_snapshot else 0.0
                            ask = float(option_snapshot["best_ask"]) if option_snapshot else 0.0
                            spread = max(0.0, ask - bid)
                            spread_pct = spread / entry if entry and entry > 0 else 1.0
                            bid_qty = float(option_snapshot["best_bid_qty"]) if option_snapshot else 0.0
                            ask_qty = float(option_snapshot["best_ask_qty"]) if option_snapshot else 0.0
                            planned_underlying_stop = candidate.stop
                            premium_stop_distance = abs(spot - planned_underlying_stop) * candidate.model_delta
                            stop_to_spread_ratio = premium_stop_distance / spread if spread > 0 else 0.0
                            risk_per_lot = (
                                premium_stop_distance * lot_size
                                if lot_size is not None
                                else 0.0
                            )
                            risk_budget = (
                                config.fixed_risk_inr
                                if config.fixed_risk_inr is not None
                                else (
                                    config.available_cash_inr * config.risk_pct / 100
                                    if config.available_cash_inr is not None
                                    else 0.0
                                )
                            )
                            candidate_lots = (
                                min(config.max_lots, int(risk_budget / risk_per_lot))
                                if risk_per_lot > 0
                                else 0
                            )
                            candidate_fill = (
                                _round_to_tick(
                                    ask + _slippage(config, index_name),
                                    tick_size,
                                    round_up=True,
                                )
                                if tick_size is not None and ask > 0
                                else 0.0
                            )
                            cash_required = (
                                candidate_fill * lot_size * candidate_lots
                                if lot_size is not None
                                else 0.0
                            )
                            cost_to_initial_risk = None
                            if (
                                lot_size is not None
                                and candidate_lots > 0
                                and tick_size is not None
                                and entry is not None
                            ):
                                quantity = lot_size * candidate_lots
                                cost_to_initial_risk = (
                                    _hybrid_cost_to_initial_risk_ratio(
                                        config,
                                        index_name,
                                        candidate_fill,
                                        premium_stop_distance,
                                        spread,
                                        quantity,
                                        float(tick_size),
                                    )
                                )
                            suppression = ""
                            if stale:
                                suppression = "STALE_OPTION_SNAPSHOT"
                            elif spread > config.max_spread_abs or spread_pct > config.max_spread_pct:
                                suppression = "OPTION_SPREAD_FILTER"
                            elif lot_size is None or tick_size is None:
                                suppression = "CONTRACT_MASTER_SIZE_MISSING"
                            elif expiry_date is None:
                                suppression = "CONTRACT_EXPIRY_MISSING"
                            elif timestamp >= entry_deadline(
                                timestamp.date(),
                                expiry_date,
                                config.session,
                            ):
                                suppression = "NO_NEW_ENTRY_CUTOFF"
                            elif bid_qty < config.min_bid_ask_qty_lots * lot_size or ask_qty < config.min_bid_ask_qty_lots * lot_size:
                                suppression = "OPTION_DEPTH_FILTER"
                            elif stop_to_spread_ratio < config.min_stop_to_spread_ratio:
                                suppression = "STOP_TO_SPREAD_FILTER"
                            elif entry is None or entry < config.option_premium_min or entry > config.option_premium_max:
                                suppression = "OPTION_PREMIUM_FILTER"
                            elif config.available_cash_inr is None:
                                suppression = "AVAILABLE_CASH_NOT_CONFIGURED"
                            elif candidate_lots < 1:
                                suppression = "RISK_BUDGET_BELOW_ONE_LOT"
                            elif cost_to_initial_risk is None:
                                suppression = "BROKER_FEE_SCHEDULE_NOT_CONFIGURED"
                            elif (
                                setup.startswith("HYBRID_")
                                and cost_to_initial_risk is not None
                                and cost_to_initial_risk > 0.20
                            ):
                                suppression = "ROUND_TRIP_COST_EXCEEDS_20PCT_INITIAL_RISK"
                            elif cash_required > config.available_cash_inr + daily_realized_pnl:
                                suppression = "INSUFFICIENT_OPTION_BUYING_CASH"
                            elif position is not None:
                                suppression = "ONE_POSITION_LIMIT"
                            elif (
                                config.max_trades_day is not None
                                and trades_today >= config.max_trades_day
                            ):
                                suppression = "MAX_TRADES_LIMIT"
                            elif halted:
                                suppression = "DAILY_OR_CONSECUTIVE_LOSS_PAUSE"
                            if suppression:
                                append_event(events, {
                                    "timestamp": timestamp.strftime("%Y-%m-%d %H:%M:%S"),
                                    "event": "SHADOW_SUPPRESSED",
                                    "index": index_name,
                                    "symbol": option_row["symbol"],
                                    "setup": setup,
                                    "state": state,
                                    "target_mode": _target_mode_label(config),
                                    "zone": _candidate_zone(candidate, spot),
                                    "bubble_size": f"{bubble_size:.2f}",
                                    "cvd_state": cvd_state,
                                    "obi": "",
                                    "spread": f"{spread:.4f}",
                                    "stop_to_spread_ratio": f"{stop_to_spread_ratio:.2f}",
                                    "model_delta": f"{candidate.model_delta:.4f}",
                                    "gex_features": "gex_proxy_enabled" if config.gex_enabled else "gex_disabled",
                                    "calibration_bucket": "uncalibrated",
                                    "exit_reason": suppression,
                                    "data_quality_flags": (
                                        "PAPER_ONLY;"
                                        + ";".join(candidate.data_quality_flags)
                                        + (
                                            f";ROUND_TRIP_COST_RISK={cost_to_initial_risk:.4f}"
                                            if cost_to_initial_risk is not None
                                            else ""
                                        )
                                    ),
                                })
                            elif entry is not None:
                                fill = candidate_fill
                                premium_stop = max(0.01, fill - premium_stop_distance)
                                premium_stop = _round_to_tick(
                                    premium_stop,
                                    float(tick_size),
                                    round_up=False,
                                )
                                premium_target = fill + abs(candidate.target - spot) * candidate.model_delta
                                premium_target = _round_to_tick(
                                    premium_target,
                                    float(tick_size),
                                    round_up=False,
                                )
                                position = {
                                    "index": index_name,
                                    "symbol": option_row["symbol"],
                                    "expiry": str(option_row["expiry"]),
                                    "lot_size": lot_size,
                                    "tick_size": tick_size,
                                    "entry": fill,
                                    "premium_stop": premium_stop,
                                    "premium_target": premium_target,
                                    "underlying_stop": candidate.stop,
                                    "underlying_target": candidate.target,
                                    "highest_option_premium": fill,
                                    "trailing_stop": None,
                                    "lots": candidate_lots,
                                    "entry_timestamp": timestamp,
                                    "setup": setup,
                                    "direction": candidate.direction,
                                    "state": state,
                                    "zone_low": candidate.zone_low,
                                    "zone_high": candidate.zone_high,
                                    "bubble_size": f"{bubble_size:.2f}",
                                    "cvd_state": cvd_state,
                                    "obi": "",
                                    "spread": f"{spread:.4f}",
                                    "stop_to_spread_ratio": f"{stop_to_spread_ratio:.2f}",
                                    "model_delta": f"{candidate.model_delta:.4f}",
                                }
                                trades_today += 1
                                append_event(events, {
                                    "timestamp": timestamp.strftime("%Y-%m-%d %H:%M:%S"),
                                    "event": "PAPER_BUY",
                                    "index": index_name,
                                    "symbol": option_row["symbol"],
                                    "setup": setup,
                                    "state": state,
                                    "target_mode": _target_mode_label(config),
                                    "zone": _candidate_zone(candidate, spot),
                                    "bubble_size": f"{bubble_size:.2f}",
                                    "cvd_state": cvd_state,
                                    "obi": "",
                                    "spread": f"{spread:.4f}",
                                    "stop_to_spread_ratio": f"{stop_to_spread_ratio:.2f}",
                                    "model_delta": f"{candidate.model_delta:.4f}",
                                    "gex_features": "gex_proxy_enabled" if config.gex_enabled else "gex_disabled",
                                    "calibration_bucket": "uncalibrated",
                                    "exit_reason": "PAPER_ENTRY_BEST_ASK_PLUS_SLIPPAGE",
                                    "data_quality_flags": (
                                        "PAPER_ONLY;"
                                        + ";".join(candidate.data_quality_flags)
                                        + (
                                            ";OPTION_PREMIUM_ATR_TRAIL_PROXY"
                                            if config.atr_trailing_enabled
                                            and not setup.startswith("HYBRID_")
                                            else ""
                                        )
                                        + (
                                            f";ROUND_TRIP_COST_RISK={cost_to_initial_risk:.4f}"
                                            if cost_to_initial_risk is not None
                                            else ""
                                        )
                                    ),
                                    "entry_premium": f"{fill:.2f}",
                                    "cash_required_inr": f"{cash_required:.2f}",
                                })
            time.sleep(poll_seconds)
        except KeyboardInterrupt:
            print("Shadow monitor stopped.")
            return


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--poll-seconds", type=float, default=2.0)
    parser.add_argument("--target-mode", choices=("poc_full_exit", "uncapped_trail", "gex_zone"), default="poc_full_exit")
    parser.add_argument("--vwap-filter", action="store_true")
    parser.add_argument("--orb", action="store_true")
    parser.add_argument("--orb-minutes", type=int, default=30)
    parser.add_argument("--triple-a", action="store_true")
    parser.add_argument("--atr-trailing", action="store_true")
    parser.add_argument(
        "--hybrid-scalper",
        action="store_true",
        help="Use the NIFTY spot-based V2 opening-range scalper in paper mode.",
    )
    parser.add_argument(
        "--pine-adapted",
        action="store_true",
        help="Use the India-adapted EMA20/RSI/Stochastic/VIX breadth variant.",
    )
    parser.add_argument(
        "--india-vix-threshold",
        type=float,
        default=15.0,
        help="India VIX level filter; unavailable VIX data is clearly marked and not invented.",
    )
    parser.add_argument("--cash-inr", type=float, default=None)
    parser.add_argument("--brokerage-per-order-inr", type=float, default=None)
    parser.add_argument(
        "--exchange-charge-rate",
        type=float,
        default=None,
        help="Fallback exchange charge as a decimal rate.",
    )
    parser.add_argument(
        "--nse-exchange-charge-rate",
        type=float,
        default=None,
        help="NSE options transaction charge as a decimal rate.",
    )
    parser.add_argument(
        "--bse-exchange-charge-rate",
        type=float,
        default=None,
        help="BSE options transaction charge as a decimal rate.",
    )
    parser.add_argument(
        "--gst-rate",
        type=float,
        default=None,
        help="GST as a decimal rate, e.g. 0.18.",
    )
    parser.add_argument(
        "--sebi-charge-rate",
        type=float,
        default=None,
        help="SEBI charge as a decimal rate of turnover.",
    )
    parser.add_argument(
        "--stamp-duty-rate",
        type=float,
        default=None,
        help="Stamp duty as a decimal rate.",
    )
    parser.add_argument("--fixed-risk-inr", type=float, default=None)
    parser.add_argument("--max-lots", type=int, default=2)
    parser.add_argument("--session-open", type=clock_time.fromisoformat, default=None)
    parser.add_argument("--expiring-close", type=clock_time.fromisoformat, default=None)
    parser.add_argument("--non-expiring-close", type=clock_time.fromisoformat, default=None)
    parser.add_argument("--flat-by-offset-minutes", type=int, default=None)
    parser.add_argument("--no-new-entry-offset-minutes", type=int, default=None)
    args = parser.parse_args()
    if args.poll_seconds < 0.25:
        raise ValueError("poll_seconds must be at least 0.25")
    if args.hybrid_scalper and args.pine_adapted:
        raise ValueError("--hybrid-scalper and --pine-adapted cannot be enabled together")
    settings = _read_paper_settings()

    def setting(cli_value: float | None, key: str) -> float | None:
        if cli_value is not None:
            return cli_value
        value = settings.get(key)
        return float(value) if value is not None else None

    session = replace(
        DEFAULT_INDIA_SESSION,
        session_open=args.session_open or DEFAULT_INDIA_SESSION.session_open,
        expiring_close=args.expiring_close or DEFAULT_INDIA_SESSION.expiring_close,
        non_expiring_close=(
            args.non_expiring_close
            or DEFAULT_INDIA_SESSION.non_expiring_close
        ),
        flat_by_offset_minutes=(
            args.flat_by_offset_minutes
            if args.flat_by_offset_minutes is not None
            else DEFAULT_INDIA_SESSION.flat_by_offset_minutes
        ),
        no_new_entry_offset_minutes=(
            args.no_new_entry_offset_minutes
            if args.no_new_entry_offset_minutes is not None
            else DEFAULT_INDIA_SESSION.no_new_entry_offset_minutes
        ),
    )
    config = FabioConfig(
        target_mode=args.target_mode,
        vwap_filter_enabled=args.vwap_filter,
        orb_enabled=args.orb,
        orb_minutes=args.orb_minutes,
        triple_a_enabled=args.triple_a,
        atr_trailing_enabled=args.atr_trailing,
        hybrid_scalper_enabled=args.hybrid_scalper,
        pine_adapted_enabled=args.pine_adapted,
        india_vix_threshold=args.india_vix_threshold,
        session=session,
        available_cash_inr=setting(args.cash_inr, "available_cash_inr"),
        brokerage_per_order_inr=setting(
            args.brokerage_per_order_inr,
            "brokerage_per_order_inr",
        ),
        exchange_charge_rate=setting(
            args.exchange_charge_rate,
            "exchange_charge_rate",
        ),
        nse_option_exchange_charge_rate=setting(
            args.nse_exchange_charge_rate,
            "nse_option_exchange_charge_rate",
        ),
        bse_option_exchange_charge_rate=setting(
            args.bse_exchange_charge_rate,
            "bse_option_exchange_charge_rate",
        ),
        gst_rate=setting(args.gst_rate, "gst_rate"),
        sebi_charge_rate=setting(args.sebi_charge_rate, "sebi_charge_rate"),
        stamp_duty_rate=setting(args.stamp_duty_rate, "stamp_duty_rate"),
        option_sell_stt_rate=setting(
            None,
            "option_sell_stt_rate",
        ) or 0.0015,
        option_exercise_stt_rate=setting(
            None,
            "option_exercise_stt_rate",
        ) or 0.0015,
        futures_sell_stt_rate=setting(
            None,
            "futures_sell_stt_rate",
        ) or 0.0005,
        fixed_risk_inr=args.fixed_risk_inr,
        max_lots=args.max_lots,
    )
    print(
        "Fee schedule source: {} (checked {})".format(
            settings.get("source", "not supplied"),
            settings.get("checked_on", "unknown"),
        )
    )
    run_shadow_monitor(config, args.poll_seconds)


if __name__ == "__main__":
    main()
