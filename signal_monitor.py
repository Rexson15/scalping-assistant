import csv
import time
from datetime import datetime, time as dt_time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from albrooks_live import analyze_albrooks_rows
from analyze_history import ScoredCandidate, print_candidate
from candle_store import CandleStore, CsvTail
from option_selection import (
    MAX_SPOT_DISTANCE,
    is_within_spot_range,
)
from telegram_alerts import (
    AlertCandidate,
    AlertDigest,
    AlertSection,
    TelegramAlerter,
)


BASE_DIR = Path(__file__).resolve().parent
CANDLE_DIR = BASE_DIR / "data" / "candles"
IST = ZoneInfo("Asia/Kolkata")
POLL_SECONDS = 2
MAX_LIVE_BAR_AGE = timedelta(minutes=5)


def _latest_history_file() -> Path:
    files = sorted(CANDLE_DIR.glob("historical_1minute_*.csv"))
    if not files:
        raise FileNotFoundError(
            "No historical candles found. Run python download_history.py first."
        )
    return files[-1]


def _live_file_for_today() -> Path:
    today = datetime.now(IST).date()
    return CANDLE_DIR / f"one_minute_{today:%Y%m%d}.csv"


def _today_history_file() -> Path:
    today = datetime.now(IST).date()
    return CANDLE_DIR / f"today_1minute_{today:%Y%m%d}.csv"


def is_current_live_bar(timestamp: datetime, now: datetime) -> bool:
    if now.tzinfo is not None:
        now = now.astimezone(IST).replace(tzinfo=None)
    if timestamp.tzinfo is not None:
        timestamp = timestamp.astimezone(IST).replace(tzinfo=None)

    age = now - timestamp
    return (
        now.weekday() < 5
        and now.date() == timestamp.date()
        and dt_time(9, 15) <= now.time() < dt_time(15, 40)
        and timedelta(0) <= age <= MAX_LIVE_BAR_AGE
    )


def _report(candidates: list[ScoredCandidate], stale_count: int) -> None:
    qualified = [candidate for candidate in candidates if candidate.result.qualifies]
    best_by_index = {}
    for candidate in qualified:
        current = best_by_index.get(candidate.index)
        rank = (
            (
                candidate.relative_volume
                if candidate.relative_volume > 0
                else candidate.result.score
                / candidate.result.maximum_score
            ),
            candidate.last_bar_time,
            candidate.symbol,
        )
        current_rank = (
            current.result.score,
            current.last_bar_time,
            current.symbol,
        ) if current else None
        if current_rank is None or rank > current_rank:
            best_by_index[candidate.index] = candidate

    now = datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S")
    if not best_by_index:
        print(
            f"{now} | No qualified candidates | "
            f"evaluated={len(candidates)} stale={stale_count}"
        )
        return

    print(f"\n{now} | Best qualifying candidates")
    for index_name in sorted(best_by_index):
        print(index_name)
        print_candidate(best_by_index[index_name])


def first_exit_after_trigger(
    rows: list[dict[str, str]],
    alert: AlertCandidate,
) -> str | None:
    if alert.last_bar_time is None:
        return None

    future_rows = []
    for row in rows:
        if row.get("symbol") != alert.symbol or not row.get("timestamp"):
            continue
        timestamp = datetime.fromisoformat(row["timestamp"])
        if timestamp > alert.last_bar_time:
            future_rows.append((timestamp, row))

    for _, row in sorted(future_rows, key=lambda item: item[0]):
        if float(row.get("low") or 0) <= alert.stop_loss:
            return "STOP"
        if float(row.get("high") or 0) >= alert.target_2:
            return "TARGET2"
    return None


def _to_alert_candidate(candidate: ScoredCandidate) -> AlertCandidate | None:
    result = candidate.result
    if (
        result.entry_trigger is None
        or result.stop_loss is None
        or result.target_1 is None
        or result.target_2 is None
    ):
        return None
    return AlertCandidate(
        state=result.status or "DEVELOPING",
        index=candidate.index,
        symbol=candidate.symbol,
        option_type=result.option_type,
        setup=result.setup or "No setup identified",
        entry_trigger=result.entry_trigger,
        stop_loss=result.stop_loss,
        target_1=result.target_1,
        target_2=result.target_2,
        score=result.score,
        maximum_score=result.maximum_score,
        confirmations=result.confirmations,
        last_bar_time=candidate.last_bar_time,
        strike=float(candidate.strike),
        underlying_spot=candidate.index_close,
    )


def _rank_candidate(candidate: ScoredCandidate) -> tuple:
    return (
        (
            candidate.relative_volume
            if candidate.relative_volume > 0
            else candidate.result.score / candidate.result.maximum_score
        ),
        candidate.result.status == "TRIGGERED",
        candidate.last_bar_time,
        candidate.symbol,
    )


def build_alert_digest(
    candidates: list[ScoredCandidate],
) -> AlertDigest | None:
    eligible = [
        candidate for candidate in candidates
        if candidate.result.qualifies
        and candidate.result.maximum_score > 0
        and is_within_spot_range(
            float(candidate.strike),
            candidate.index_close,
        )
    ]
    if not eligible:
        return None

    by_index_expiry: dict[tuple[str, str], list[ScoredCandidate]] = {}
    for candidate in eligible:
        by_index_expiry.setdefault(
            (candidate.index, candidate.expiry), []
        ).append(candidate)

    sections = []
    category_picks = []
    by_index: dict[str, list[ScoredCandidate]] = {}
    for candidate in candidates:
        by_index.setdefault(candidate.index, []).append(candidate)

    for index in sorted({candidate.index for candidate in eligible}):
        index_candidates = by_index[index]
        expiries = sorted({
            candidate.expiry for candidate in eligible
            if candidate.index == index and candidate.expiry
        })
        if not expiries:
            continue
        expiry = expiries[0]
        expiry_qualified = by_index_expiry.get((index, expiry), [])
        if not expiry_qualified:
            continue
        spot = max(expiry_qualified, key=lambda item: item.last_bar_time).index_close
        listed_strikes = {
            float(candidate.strike)
            for candidate in index_candidates
            if candidate.expiry == expiry and candidate.strike
        }
        if not listed_strikes:
            continue
        atm_strike = min(listed_strikes, key=lambda strike: abs(strike - spot))

        buckets: dict[str, list[ScoredCandidate]] = {
            "ITM": [],
            "ATM": [],
            "OTM": [],
        }
        for candidate in expiry_qualified:
            strike = float(candidate.strike)
            if strike == atm_strike:
                buckets["ATM"].append(candidate)
                continue
            signed_distance = (
                spot - strike
                if candidate.result.option_type == "CE"
                else strike - spot
            )
            if signed_distance > 0:
                buckets["ITM"].append(candidate)
            elif abs(signed_distance) <= MAX_SPOT_DISTANCE:
                buckets["OTM"].append(candidate)

        picks = {}
        for category, bucket in buckets.items():
            ranked = sorted(bucket, key=_rank_candidate, reverse=True)
            picks[category] = _to_alert_candidate(ranked[0]) if ranked else None
            if picks[category] is not None:
                category_picks.append((index, category, ranked[0]))

        sections.append(AlertSection(
            index=index,
            expiry=expiry,
            underlying_spot=spot,
            as_of=max(
                candidate.last_bar_time for candidate in expiry_qualified
            ),
            itm=picks["ITM"],
            atm=picks["ATM"],
            otm=picks["OTM"],
        ))

    if not category_picks or not sections:
        return None
    best_index, best_category, best_candidate = max(
        category_picks,
        key=lambda pick: _rank_candidate(pick[2]),
    )
    alert_candidate = _to_alert_candidate(best_candidate)
    if alert_candidate is None:
        return None
    return AlertDigest(
        sections=tuple(sections),
        best_index=best_index,
        best_category=best_category,
        best_candidate=alert_candidate,
    )


def main() -> None:
    history_file = _latest_history_file()
    with open(history_file, "r", newline="", encoding="utf-8") as file:
        historical_rows = list(csv.DictReader(file))
    if not historical_rows:
        raise ValueError(f"No historical candles found in {history_file}")

    store = CandleStore(historical_rows)
    today_history_file = _today_history_file()
    today_history_count = 0
    if today_history_file.exists():
        with open(
            today_history_file,
            "r",
            newline="",
            encoding="utf-8",
        ) as file:
            today_rows = list(csv.DictReader(file))
        accepted, ignored = store.add_live_rows(today_rows)
        today_history_count = accepted
        if ignored:
            print(
                f"Skipped {ignored} today's backfill rows without a "
                "matching historical-seed instrument."
            )

    tail = CsvTail()
    reported: dict[tuple[str, str], tuple[object, ...]] = {}
    alerter = TelegramAlerter()
    active_alerts: dict[tuple[str, str], AlertCandidate] = {}
    triggered_alerts: dict[tuple[str, str], AlertCandidate] = {}

    print(
        "LIVE AL BROOKS MOMENTUM ANALYZER — analysis and Telegram alerts only; "
        "no orders"
    )
    print("Prior sessions used only to warm up indicators:", history_file)
    if today_history_count:
        print(
            "Today's Kite history loaded:",
            today_history_count,
            "candles from",
            today_history_file,
        )
    else:
        print(
            "Today's earlier candles are not backfilled; run "
            "download_today_history.py to include the session from 09:15."
        )
    print("Analyzed instruments:", len(store._selected_tokens))
    print("Waiting for candle_engine.py to append today's completed candles...")

    try:
        while True:
            new_rows = tail.read_new_rows(_live_file_for_today())
            if new_rows:
                accepted, ignored = store.add_live_rows(new_rows)
                if ignored:
                    print(
                        f"Ignored {ignored} live rows without matching "
                        "historical tokens; refresh historical data if contracts rolled."
                    )
                if accepted:
                    candidates, stale_count = analyze_albrooks_rows(
                        store.snapshot()
                    )
                    now = datetime.now(IST)
                    candidates = [
                        candidate for candidate in candidates
                        if is_current_live_bar(candidate.last_bar_time, now)
                    ]
                    if not candidates:
                        print(
                            f"{now.strftime('%Y-%m-%d %H:%M:%S')} | "
                            "No fresh current-session Al Brooks triggers; "
                            "historical data is not reported as live."
                        )

                    reportable = []
                    tracked_candidates = {
                        (candidate.index, candidate.symbol): candidate
                        for candidate in candidates
                    }

                    for key, alert in list(active_alerts.items()):
                        candidate = tracked_candidates.get(key)
                        if candidate is None:
                            invalidated = AlertCandidate(
                                state="INVALIDATED",
                                index=alert.index,
                                symbol=alert.symbol,
                                option_type=alert.option_type,
                                setup=alert.setup,
                                entry_trigger=alert.entry_trigger,
                                stop_loss=alert.stop_loss,
                                target_1=alert.target_1,
                                target_2=alert.target_2,
                                score=alert.score,
                                confirmations=alert.confirmations,
                                reason="The setup disappeared or became stale.",
                                last_bar_time=alert.last_bar_time,
                                strike=alert.strike,
                                underlying_spot=alert.underlying_spot,
                            )
                            alerter.send(invalidated)
                            del active_alerts[key]

                    for key, alert in list(triggered_alerts.items()):
                        candidate = tracked_candidates.get(key)
                        exit_reason = first_exit_after_trigger(
                            store.snapshot(),
                            alert,
                        )
                        if exit_reason is not None:
                            outcome = AlertCandidate(
                                state=(
                                    "INVALIDATED"
                                    if exit_reason == "STOP"
                                    else "TARGET HIT"
                                ),
                                index=alert.index,
                                symbol=alert.symbol,
                                option_type=alert.option_type,
                                setup=alert.setup,
                                entry_trigger=alert.entry_trigger,
                                stop_loss=alert.stop_loss,
                                target_1=alert.target_1,
                                target_2=alert.target_2,
                                score=alert.score,
                                confirmations=alert.confirmations,
                                reason=(
                                    "A later candle hit the stop-loss."
                                    if exit_reason == "STOP"
                                    else "A later candle hit target 2."
                                ),
                                last_bar_time=alert.last_bar_time,
                                strike=alert.strike,
                                underlying_spot=alert.underlying_spot,
                            )
                            alerter.send(outcome)
                            del triggered_alerts[key]
                            continue
                        if candidate is None:
                            missed = AlertCandidate(
                                state="MISSED",
                                index=alert.index,
                                symbol=alert.symbol,
                                option_type=alert.option_type,
                                setup=alert.setup,
                                entry_trigger=alert.entry_trigger,
                                stop_loss=alert.stop_loss,
                                target_1=alert.target_1,
                                target_2=alert.target_2,
                                score=alert.score,
                                confirmations=alert.confirmations,
                                reason="Triggered opportunity passed or went stale.",
                                last_bar_time=alert.last_bar_time,
                                strike=alert.strike,
                                underlying_spot=alert.underlying_spot,
                            )
                            alerter.send(missed)
                            del triggered_alerts[key]

                    for candidate in candidates:
                        if not candidate.result.qualifies:
                            continue
                        key = (candidate.index, candidate.symbol)
                        signature = (
                            candidate.result.status,
                            candidate.result.setup,
                            candidate.result.entry_trigger,
                            candidate.result.stop_loss,
                            candidate.last_bar_time,
                        )
                        if reported.get(key) != signature:
                            reported[key] = signature
                            reportable.append(candidate)

                    if reportable:
                        _report(reportable, stale_count)
                        for candidate in reportable:
                            alert = _to_alert_candidate(candidate)
                            if alert is None:
                                continue
                            key = (candidate.index, candidate.symbol)
                            if alert.state == "TRIGGERED":
                                triggered_alerts[key] = alert
                            else:
                                active_alerts[key] = alert
                    elif candidates and not any(
                        candidate.result.qualifies for candidate in candidates
                    ):
                        _report(candidates, stale_count)

            time.sleep(POLL_SECONDS)
    except KeyboardInterrupt:
        print("\nLive console analyzer stopped.")


if __name__ == "__main__":
    main()
