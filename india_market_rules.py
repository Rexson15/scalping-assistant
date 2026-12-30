"""Configurable Indian index-derivatives session rules."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
import os
from typing import Mapping


@dataclass(frozen=True)
class IndiaSessionConfig:
    pre_open_start: time = time(9, 0)
    session_open: time = time(9, 15)
    expiring_close: time = time(15, 30)
    non_expiring_close: time = time(15, 45)
    flat_by_offset_minutes: int = 15
    no_new_entry_offset_minutes: int = 20
    reference_vwap_start: time = time(15, 15)
    reference_vwap_end: time = time(15, 45)

    def __post_init__(self) -> None:
        if self.session_open <= self.pre_open_start:
            raise ValueError("session_open must follow pre_open_start")
        if self.expiring_close <= self.session_open:
            raise ValueError("expiring_close must follow session_open")
        if self.non_expiring_close <= self.session_open:
            raise ValueError("non_expiring_close must follow session_open")
        if self.flat_by_offset_minutes < 0 or self.no_new_entry_offset_minutes < 0:
            raise ValueError("close offsets must be non-negative")


def load_india_session_config(
    environ: Mapping[str, str] | None = None,
) -> IndiaSessionConfig:
    values = os.environ if environ is None else environ

    def clock(name: str, fallback: time) -> time:
        raw = values.get(name)
        return time.fromisoformat(raw) if raw else fallback

    defaults = IndiaSessionConfig()
    return IndiaSessionConfig(
        pre_open_start=clock("INDIA_PRE_OPEN_START", defaults.pre_open_start),
        session_open=clock("INDIA_SESSION_OPEN", defaults.session_open),
        expiring_close=clock("INDIA_EXPIRING_CLOSE", defaults.expiring_close),
        non_expiring_close=clock(
            "INDIA_NON_EXPIRING_CLOSE",
            defaults.non_expiring_close,
        ),
        flat_by_offset_minutes=int(values.get(
            "INDIA_FLAT_BY_OFFSET_MINUTES",
            defaults.flat_by_offset_minutes,
        )),
        no_new_entry_offset_minutes=int(values.get(
            "INDIA_NO_NEW_ENTRY_OFFSET_MINUTES",
            defaults.no_new_entry_offset_minutes,
        )),
        reference_vwap_start=clock(
            "INDIA_REFERENCE_VWAP_START",
            defaults.reference_vwap_start,
        ),
        reference_vwap_end=clock(
            "INDIA_REFERENCE_VWAP_END",
            defaults.reference_vwap_end,
        ),
    )


DEFAULT_INDIA_SESSION = load_india_session_config()


def contract_close(
    timestamp_date: date,
    expiry_date: date | None,
    config: IndiaSessionConfig = DEFAULT_INDIA_SESSION,
) -> time:
    if expiry_date == timestamp_date:
        return config.expiring_close
    return config.non_expiring_close


def flat_deadline(
    timestamp_date: date,
    expiry_date: date | None,
    config: IndiaSessionConfig = DEFAULT_INDIA_SESSION,
) -> datetime:
    close = contract_close(timestamp_date, expiry_date, config)
    close_at = datetime.combine(timestamp_date, close)
    return close_at - timedelta(minutes=config.flat_by_offset_minutes)


def entry_deadline(
    timestamp_date: date,
    expiry_date: date | None,
    config: IndiaSessionConfig = DEFAULT_INDIA_SESSION,
) -> datetime:
    close = contract_close(timestamp_date, expiry_date, config)
    close_at = datetime.combine(timestamp_date, close)
    return close_at - timedelta(minutes=config.no_new_entry_offset_minutes)


def contract_market_is_open(
    timestamp: datetime,
    expiry_date: date | None,
    config: IndiaSessionConfig = DEFAULT_INDIA_SESSION,
) -> bool:
    if timestamp.weekday() >= 5 or timestamp.time() < config.session_open:
        return False
    close = contract_close(timestamp.date(), expiry_date, config)
    return timestamp.time() < close
