"""Offline experiment for proposed Adaptive paper-pipeline changes."""

import csv
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from typing import Iterator, Mapping, Sequence

import adaptive_paper
import backtest_adaptive_5m_rv20_recalc as rv20_recalc
import backtest_adaptive_method as adaptive_backtest


BASE_DIR = Path(__file__).resolve().parent
CANDLE_DIR = BASE_DIR / "data" / "candles"
REPORT_DIR = BASE_DIR / "data" / "reports"
SESSION_OPEN = time(9, 15)
SESSION_CLOSE = time(15, 30)
STOP_SLIPPAGE_POINTS = 0.05


@dataclass(frozen=True)
class Variant:
    name: str
    rv20_threshold: float
    lots: int
    protect_at_t1: bool
    position_cap: bool
    anchored_buckets: bool
    stop_slippage_points: float
    range_reversal_threshold: float | None = None


VARIANTS = (
    Variant(
        "Active baseline: 2L RV20 2.5x T1 capped",
        2.5,
        2,
        True,
        True,
        False,
        0.0,
    ),
    Variant(
        "Active bucket-only: 2L RV20 2.5x T1 capped",
        2.5,
        2,
        True,
        True,
        True,
        0.0,
    ),
    Variant(
        "Active stop-fill-only: 2L RV20 2.5x T1 capped",
        2.5,
        2,
        True,
        True,
        False,
        STOP_SLIPPAGE_POINTS,
    ),
    Variant(
        "Updated active: 2L RV20 2.5x T1 capped",
        2.5,
        2,
        True,
        True,
        True,
        STOP_SLIPPAGE_POINTS,
    ),
    Variant(
        "Updated active: 2L RV20 2.5x no-T1 capped",
        2.5,
        2,
        False,
        True,
        True,
        STOP_SLIPPAGE_POINTS,
    ),
    Variant(
        "Signal A/B: 2L RV20 2.5x no-T1 uncapped",
        2.5,
        2,
        False,
        False,
        True,
        STOP_SLIPPAGE_POINTS,
    ),
    Variant(
        "Signal A/B: 2L RV20 2.5x T1 uncapped",
        2.5,
        2,
        True,
        False,
        True,
        STOP_SLIPPAGE_POINTS,
    ),
    Variant(
        "Paper pair: 1L RV20 2.5x T1 capped",
        2.5,
        1,
        True,
        True,
        False,
        0.0,
    ),
    Variant(
        "Paper pair: 1L RV20 2.5x no-T1 capped",
        2.5,
        1,
        False,
        True,
        False,
        0.0,
    ),
    Variant(
        "Tagged baseline: 1L RV20 1.5x no-T1 capped",
        1.5,
        1,
        False,
        True,
        False,
        0.0,
    ),
    Variant(
        "Updated tagged: 1L RV20 1.5x no-T1 capped",
        1.5,
        1,
        False,
        True,
        True,
        STOP_SLIPPAGE_POINTS,
    ),
    Variant(
        "Updated tagged: range reversal RV20 0.6x",
        1.5,
        1,
        False,
        True,
        True,
        STOP_SLIPPAGE_POINTS,
        range_reversal_threshold=0.6,
    ),
)


def _available_sessions() -> dict[date, Path]:
    sources: dict[date, Path] = {}
    for pattern in (
        "historical_1minute_202611*.csv",
        "historical_1minute_202612*.csv",
        "market_day_1minute_202611*.csv",
        "market_day_1minute_202612*.csv",
    ):
        for path in CANDLE_DIR.glob(pattern):
            session_date = datetime.strptime(path.stem[-8:], "%Y%m%d").date()
            if pattern.startswith("market_day") or session_date not in sources:
                sources[session_date] = path
    return dict(sorted(sources.items()))


def _clean_csv(
    source: Path,
    destination: Path,
    session_date: date | None = None,
) -> None:
    with source.open("r", newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames is None:
            raise ValueError(f"Missing CSV header in {source}")
        fields = reader.fieldnames
        rows = []
        for row in reader:
            timestamp_text = row.get("timestamp", "")
            try:
                timestamp = datetime.fromisoformat(timestamp_text)
            except ValueError:
                continue
            if row.get("partial") == "1":
                continue
            if session_date is not None and timestamp.date() != session_date:
                continue
            if not SESSION_OPEN <= timestamp.time() < SESSION_CLOSE:
                continue
            rows.append(row)

    with destination.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def anchored_completed_five_minute_bars(
    bars: Sequence[Mapping[str, object]],
    timestamp: datetime,
) -> list[dict[str, object]]:
    by_date: dict[date, list[Mapping[str, object]]] = defaultdict(list)
    for bar in bars:
        bar_timestamp = datetime.fromisoformat(str(bar["timestamp"]))
        if bar_timestamp <= timestamp:
            by_date[bar_timestamp.date()].append(bar)

    completed: list[dict[str, object]] = []
    for session_date, session_bars in sorted(by_date.items()):
        session_bars.sort(key=lambda bar: str(bar["timestamp"]))
        session_start = datetime.combine(session_date, SESSION_OPEN)
        complete_slots = max(
            0,
            int((timestamp - session_start).total_seconds() // 300),
        )
        slot_rows: dict[int, list[Mapping[str, object]]] = defaultdict(list)
        for bar in session_bars:
            bar_timestamp = datetime.fromisoformat(str(bar["timestamp"]))
            slot = int((bar_timestamp - session_start).total_seconds() // 300)
            if 0 <= slot < complete_slots:
                slot_rows[slot].append(bar)

        for slot in range(complete_slots):
            rows = slot_rows.get(slot, [])
            if not rows:
                continue
            rows.sort(key=lambda bar: str(bar["timestamp"]))
            completed.append({
                "timestamp": (
                    session_start + timedelta(minutes=(slot + 1) * 5)
                ).isoformat(sep=" "),
                "open": float(rows[0]["open"]),
                "high": max(float(row["high"]) for row in rows),
                "low": min(float(row["low"]) for row in rows),
                "close": float(rows[-1]["close"]),
                "volume": sum(float(row.get("volume") or 0) for row in rows),
            })
    return completed


def anchored_option_rv20_by_timestamp(
    bars: list[dict[str, str]],
) -> dict[datetime, float]:
    by_date: dict[date, list[dict[str, str]]] = defaultdict(list)
    for bar in bars:
        timestamp = datetime.fromisoformat(bar["timestamp"])
        by_date[timestamp.date()].append(bar)

    values: dict[datetime, float] = {}
    for session_date, session_bars in by_date.items():
        session_start = datetime.combine(session_date, SESSION_OPEN)
        volume_by_slot: dict[int, float] = defaultdict(float)
        for bar in session_bars:
            timestamp = datetime.fromisoformat(bar["timestamp"])
            slot = int((timestamp - session_start).total_seconds() // 300)
            if slot >= 0:
                volume_by_slot[slot] += float(bar.get("volume") or 0)

        for bar in session_bars:
            timestamp = datetime.fromisoformat(bar["timestamp"])
            completed_count = int(
                (timestamp - session_start).total_seconds() // 300
            )
            current_slot = completed_count - 1
            if current_slot < 20:
                continue
            prior_volumes = [
                volume_by_slot.get(slot, 0.0)
                for slot in range(current_slot - 20, current_slot)
            ]
            baseline = mean(prior_volumes)
            if baseline > 0:
                values[timestamp] = (
                    volume_by_slot.get(current_slot, 0.0) / baseline
                )
    return values


def _with_stop_slippage(
    resolver,
    slippage_points: float,
):
    def resolve(
        timestamp,
        entry,
        stop,
        target_1,
        target_2,
        bars,
        protect_at_t1=False,
    ):
        outcome = resolver(
            timestamp,
            entry,
            stop,
            target_1,
            target_2,
            bars,
            protect_at_t1=protect_at_t1,
        )
        reason, points, t1_hit, t2_hit, exit_timestamp = outcome
        if reason not in {"STOP", "TRAIL_STOP"}:
            return outcome

        exit_bar = next(
            (
                bar for bar in bars
                if datetime.fromisoformat(str(bar["timestamp"]))
                == exit_timestamp
            ),
            None,
        )
        if exit_bar is None:
            raise RuntimeError(
                f"Missing stop-fill candle at {exit_timestamp}"
            )
        stop_price = entry + points
        fill = max(
            0.0,
            min(stop_price, float(exit_bar["open"])) - slippage_points,
        )
        return (
            reason,
            fill - entry,
            t1_hit,
            t2_hit,
            exit_timestamp,
        )

    return resolve


@contextmanager
def _experiment_patches(
    variant: Variant,
    option_frame_cache: dict[tuple[int, str], object],
    relative_volume_cache: dict[tuple[int, bool], object],
) -> Iterator[None]:
    originals = (
        adaptive_backtest._completed_five_minute_bars,
        adaptive_backtest._five_minute_option_relative_volume_by_timestamp,
        adaptive_backtest.resolve_adaptive_exit,
        rv20_recalc._completed_five_minute_bars,
        adaptive_backtest.analyze_frames,
    )
    original_volume = originals[1]
    original_analyze = originals[4]

    def cached_option_frames(bars, interval, *args, **kwargs):
        if interval != "1m" or args or kwargs:
            return original_analyze(bars, interval, *args, **kwargs)
        key = (id(bars), interval)
        if key not in option_frame_cache:
            option_frame_cache[key] = original_analyze(bars, interval)
        return option_frame_cache[key]

    def cached_relative_volumes(bars):
        key = (id(bars), variant.anchored_buckets)
        if key not in relative_volume_cache:
            if variant.anchored_buckets:
                relative_volume_cache[key] = (
                    anchored_option_rv20_by_timestamp(bars)
                )
            else:
                relative_volume_cache[key] = original_volume(bars)
        return relative_volume_cache[key]

    adaptive_backtest.analyze_frames = cached_option_frames
    adaptive_backtest._five_minute_option_relative_volume_by_timestamp = (
        cached_relative_volumes
    )
    if variant.anchored_buckets:
        adaptive_backtest._completed_five_minute_bars = (
            anchored_completed_five_minute_bars
        )
        rv20_recalc._completed_five_minute_bars = (
            anchored_completed_five_minute_bars
        )
    if variant.stop_slippage_points:
        adaptive_backtest.resolve_adaptive_exit = _with_stop_slippage(
            originals[2],
            variant.stop_slippage_points,
        )
    try:
        yield
    finally:
        (
            adaptive_backtest._completed_five_minute_bars,
            adaptive_backtest._five_minute_option_relative_volume_by_timestamp,
            adaptive_backtest.resolve_adaptive_exit,
            rv20_recalc._completed_five_minute_bars,
            adaptive_backtest.analyze_frames,
        ) = originals


def _estimated_fees(
    index_name: str,
    entry: float,
    exit_price: float,
    quantity: int,
) -> float:
    turnover = (entry + exit_price) * quantity
    brokerage = 2 * rv20_recalc.BROKERAGE_PER_ORDER_INR
    stt = exit_price * quantity * rv20_recalc.STT_SELL_RATE
    exchange = turnover * rv20_recalc.EXCHANGE_RATE[index_name]
    sebi = turnover * rv20_recalc.SEBI_RATE
    stamp_duty = entry * quantity * rv20_recalc.STAMP_DUTY_BUY_RATE
    gst = rv20_recalc.GST_RATE * (brokerage + exchange + sebi)
    return round(
        brokerage + stt + exchange + sebi + stamp_duty + gst,
        2,
    )


def _make_trade_rows(
    variant: Variant,
    session_date: date,
    rows: list[dict[str, object]],
) -> list[dict[str, object]]:
    trades = []
    for row in rows:
        index_name = str(row["index"])
        quantity = variant.lots * adaptive_paper.LOT_SIZES[index_name]
        entry = float(row["entry"])
        points = float(row["points_captured"])
        exit_price = max(0.0, entry + points)
        gross = points * quantity
        fees = _estimated_fees(index_name, entry, exit_price, quantity)
        trades.append({
            "Variant": variant.name,
            "Date": session_date.isoformat(),
            "Index": index_name,
            "Contract": row["symbol"],
            "OptionType": row["option_type"],
            "EntryTime": row["trigger_timestamp"],
            "EntryPrice": f"{entry:.2f}",
            "ExitTime": row["exit_timestamp"],
            "ExitPrice": f"{exit_price:.2f}",
            "Regime": row["market_regime"],
            "RV20": row["relative_volume"],
            "ExitReason": row["exit_reason"],
            "PointsCaptured": f"{points:.2f}",
            "Lots": variant.lots,
            "GrossINR": f"{gross:.2f}",
            "EstimatedFeesINR": f"{fees:.2f}",
            "EstimatedNetINR": f"{gross - fees:.2f}",
        })
    return trades


def _summarize(
    variant: Variant,
    date_label: str,
    trades: list[dict[str, object]],
    signals: int,
    skipped: int,
) -> dict[str, object]:
    net_values = [float(row["EstimatedNetINR"]) for row in trades]
    return {
        "Variant": variant.name,
        "Date": date_label,
        "RV20Threshold": variant.rv20_threshold,
        "RangeReversalRV20": (
            variant.range_reversal_threshold
            if variant.range_reversal_threshold is not None
            else ""
        ),
        "Lots": variant.lots,
        "T1Protection": variant.protect_at_t1,
        "PositionCap": variant.position_cap,
        "BucketModel": "09:15 + zero-volume gaps" if variant.anchored_buckets else "existing",
        "StopSlippagePoints": variant.stop_slippage_points,
        "CandidateSignals": signals,
        "Trades": len(trades),
        "NetWinners": sum(value > 0 for value in net_values),
        "NetLosers": sum(value < 0 for value in net_values),
        "SkippedWhileOpen": skipped,
        "GrossINR": f"{sum(float(row['GrossINR']) for row in trades):.2f}",
        "EstimatedFeesINR": (
            f"{sum(float(row['EstimatedFeesINR']) for row in trades):.2f}"
        ),
        "EstimatedNetINR": f"{sum(net_values):.2f}",
    }


def _assert_signal_level_pair(
    trade_rows: list[dict[str, object]],
) -> None:
    no_t1_name = "Signal A/B: 2L RV20 2.5x no-T1 uncapped"
    t1_name = "Signal A/B: 2L RV20 2.5x T1 uncapped"
    no_t1 = {
        (row["Date"], row["EntryTime"], row["Index"], row["Contract"])
        for row in trade_rows
        if row["Variant"] == no_t1_name
    }
    t1 = {
        (row["Date"], row["EntryTime"], row["Index"], row["Contract"])
        for row in trade_rows
        if row["Variant"] == t1_name
    }
    if no_t1 != t1:
        raise RuntimeError(
            "Signal-level T1 variants did not receive identical signals"
        )


def run_experiment() -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    sources = _available_sessions()
    if not sources:
        raise FileNotFoundError("No November/December 2026 sessions found")

    summary_rows: list[dict[str, object]] = []
    trade_rows: list[dict[str, object]] = []
    with TemporaryDirectory(prefix="adaptive_paper_experiment_") as temporary:
        temporary_dir = Path(temporary)
        cleaned_sources: dict[date, Path] = {}
        for session_date, source in sources.items():
            cleaned = temporary_dir / source.name
            _clean_csv(source, cleaned, session_date)
            cleaned_sources[session_date] = cleaned

        history_files = []
        for index, source in enumerate(
            sorted(CANDLE_DIR.glob("index_only_1minute_*.csv"))
        ):
            clean_history = temporary_dir / f"index_history_{index}.csv"
            _clean_csv(source, clean_history)
            history_files.append(clean_history)
        history_files.extend(cleaned_sources.values())
        index_history = rv20_recalc._read_index_history(history_files)

        original_index_frames = adaptive_backtest._index_frames
        original_market_reader = adaptive_backtest._read_market_data
        try:
            for session_date, data_file in cleaned_sources.items():
                market_data = original_market_reader(data_file)
                index_bars = market_data[0]
                adaptive_backtest._read_market_data = (
                    lambda _path, result=market_data: result
                )
                index_frame_cache: dict[
                    bool, dict[str, dict[datetime, object]]
                ] = {}
                option_frame_cache: dict[tuple[int, str], object] = {}
                relative_volume_cache: dict[tuple[int, bool], object] = {}

                for variant in VARIANTS:
                    with _experiment_patches(
                        variant,
                        option_frame_cache,
                        relative_volume_cache,
                    ):
                        if variant.anchored_buckets not in index_frame_cache:
                            index_frame_cache[variant.anchored_buckets] = (
                                rv20_recalc._five_minute_index_frames(
                                    index_bars,
                                    index_history,
                                    session_date,
                                )
                            )
                        current_index_frames = index_frame_cache[
                            variant.anchored_buckets
                        ]
                        adaptive_backtest._index_frames = (
                            lambda _bars, frames=current_index_frames: frames
                        )
                        rows, signals, skipped = adaptive_backtest.run_backtest(
                            session_date,
                            protect_at_t1=variant.protect_at_t1,
                            five_minute_option_volume_threshold=(
                                variant.rv20_threshold
                            ),
                            data_file=data_file,
                            range_reversal_five_minute_option_volume_threshold=(
                                variant.range_reversal_threshold
                            ),
                            paper_entry_time_filter=True,
                            single_position_across_indices=True,
                            position_cap=variant.position_cap,
                        )
                    daily_trades = _make_trade_rows(
                        variant,
                        session_date,
                        rows,
                    )
                    trade_rows.extend(daily_trades)
                    summary_rows.append(_summarize(
                        variant,
                        session_date.isoformat(),
                        daily_trades,
                        signals,
                        skipped,
                    ))
                print(f"Completed {session_date}", flush=True)
        finally:
            adaptive_backtest._index_frames = original_index_frames
            adaptive_backtest._read_market_data = original_market_reader

    _assert_signal_level_pair(trade_rows)
    for variant in VARIANTS:
        variant_daily = [
            row for row in summary_rows if row["Variant"] == variant.name
        ]
        variant_trades = [
            row for row in trade_rows if row["Variant"] == variant.name
        ]
        summary_rows.append(_summarize(
            variant,
            "ALL",
            variant_trades,
            sum(int(row["CandidateSignals"]) for row in variant_daily),
            sum(int(row["SkippedWhileOpen"]) for row in variant_daily),
        ))
    return summary_rows, trade_rows


def _write_csv(
    path: Path,
    rows: list[dict[str, object]],
    fieldnames: list[str],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    summary_rows, trade_rows = run_experiment()
    summary_file = REPORT_DIR / "adaptive_paper_updates_nov_dec_summary.csv"
    trades_file = REPORT_DIR / "adaptive_paper_updates_nov_dec_trades.csv"
    summary_fields = [
        "Variant",
        "Date",
        "RV20Threshold",
        "RangeReversalRV20",
        "Lots",
        "T1Protection",
        "PositionCap",
        "BucketModel",
        "StopSlippagePoints",
        "CandidateSignals",
        "Trades",
        "NetWinners",
        "NetLosers",
        "SkippedWhileOpen",
        "GrossINR",
        "EstimatedFeesINR",
        "EstimatedNetINR",
    ]
    trade_fields = [
        "Variant",
        "Date",
        "Index",
        "Contract",
        "OptionType",
        "EntryTime",
        "EntryPrice",
        "ExitTime",
        "ExitPrice",
        "Regime",
        "RV20",
        "ExitReason",
        "PointsCaptured",
        "Lots",
        "GrossINR",
        "EstimatedFeesINR",
        "EstimatedNetINR",
    ]
    _write_csv(summary_file, summary_rows, summary_fields)
    _write_csv(trades_file, trade_rows, trade_fields)

    sessions = len(_available_sessions())
    print("Offline-only experiment; no paper/live monitors or broker APIs used.")
    print(f"Sessions: {sessions}; partial and out-of-session rows excluded.")
    print("Entry filter: block 09:30-10:29 and 14:45 onward.")
    print("Fees exclude slippage; stop slippage is included in stop fills.")
    for variant in VARIANTS:
        total = next(
            row for row in summary_rows
            if row["Variant"] == variant.name and row["Date"] == "ALL"
        )
        print(
            f"{variant.name}: {total['Trades']} trades, "
            f"net wins/losses {total['NetWinners']}/{total['NetLosers']}, "
            f"gross INR {total['GrossINR']}, "
            f"estimated net INR {total['EstimatedNetINR']}"
        )
    print(f"Summary: {summary_file}")
    print(f"Trade ledger: {trades_file}")


if __name__ == "__main__":
    main()
