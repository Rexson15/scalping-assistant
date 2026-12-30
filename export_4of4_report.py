import csv
from collections import defaultdict
from datetime import date
from pathlib import Path

from backtest_signals import find_triggers, resolve_outcome


BASE_DIR = Path(__file__).resolve().parent
CANDLE_DIR = BASE_DIR / "data" / "candles"
SESSION_DATE = date(2026, 11, 20)


def load_rows() -> list[dict[str, str]]:
    rows = []
    for file_name in (
        "historical_1minute_20261120.csv",
        "market_day_1minute_20261120.csv",
    ):
        path = CANDLE_DIR / file_name
        if not path.exists():
            continue
        with open(path, "r", newline="", encoding="utf-8") as file:
            rows.extend(csv.DictReader(file))

    rows = [
        row for row in rows
        if "09:15" <= row["timestamp"][11:16] <= "15:30"
    ]
    return rows


def main() -> None:
    rows = load_rows()
    market_rows = []
    for file_name in (
        "historical_1minute_20261120.csv",
        "market_day_1minute_20261120.csv",
    ):
        path = CANDLE_DIR / file_name
        if not path.exists():
            continue
        with open(path, "r", newline="", encoding="utf-8") as file:
            market_rows.extend(csv.DictReader(file))
    market_rows = [
        row for row in market_rows
        if "09:15" <= row["timestamp"][11:16] <= "15:30"
    ]

    triggers, skipped = find_triggers(market_rows, SESSION_DATE)

    bars_by_token = defaultdict(list)
    for row in rows:
        bars_by_token[row["instrument_token"]].append(row)
    for bars in bars_by_token.values():
        bars.sort(key=lambda row: row["timestamp"])

    report_rows = []
    for trigger in triggers:
        bars = bars_by_token.get(trigger.instrument_token, [])
        outcome = resolve_outcome(trigger, bars)
        max_profit = 0.0
        exit_price = trigger.entry
        exit_reason = "NO_EXIT_5M"
        exit_time = trigger.timestamp

        from datetime import timedelta
        deadline = trigger.timestamp + timedelta(minutes=5)
        for bar in bars:
            from datetime import datetime
            timestamp = datetime.fromisoformat(bar["timestamp"])
            if timestamp <= trigger.timestamp:
                continue
            if timestamp > deadline:
                break

            high = float(bar["high"])
            low = float(bar["low"])
            bar_max_profit = max(0.0, high - trigger.entry)
            if bar_max_profit > max_profit:
                max_profit = bar_max_profit

            exit_price = float(bar["close"])
            exit_time = timestamp

            if low <= trigger.stop:
                exit_reason = "STOP"
                exit_price = trigger.stop
                exit_time = timestamp
                break
            if high >= trigger.target_2:
                exit_reason = "T2"
                exit_price = trigger.target_2
                exit_time = timestamp
                break
            if high >= trigger.target_1:
                exit_reason = "T1"
                exit_price = trigger.target_1
                exit_time = timestamp
                break

        points_captured = exit_price - trigger.entry
        risk_points = trigger.entry - trigger.stop
        reward_r = (
            points_captured / risk_points
            if risk_points > 0
            else 0.0
        )

        report_rows.append({
            "session_date": SESSION_DATE.isoformat(),
            "trigger_timestamp": trigger.timestamp.strftime(
                "%Y-%m-%d %H:%M:%S"
            ),
            "index": trigger.index,
            "instrument_token": trigger.instrument_token,
            "symbol": trigger.symbol,
            "option_type": trigger.option_type,
            "score": trigger.score,
            "setup": trigger.setup or "",
            "market_state": trigger.market_state,
            "setup_grade": trigger.setup_grade,
            "indicator_confirmations": len(
                trigger.indicator_confirmations
            ),
            "entry": f"{trigger.entry:.2f}",
            "stop": f"{trigger.stop:.2f}",
            "target_1": f"{trigger.target_1:.2f}",
            "target_2": f"{trigger.target_2:.2f}",
            "exit_reason": exit_reason,
            "exit_timestamp": exit_time.strftime("%Y-%m-%d %H:%M:%S"),
            "exit_premium": f"{exit_price:.2f}",
            "points_captured": f"{points_captured:.2f}",
            "max_premium_move": f"{max_profit:.2f}",
            "reward_in_r": f"{reward_r:.2f}",
            "risk_points": f"{risk_points:.2f}",
            "t1_hit_before_stop": int(outcome.target_1_hit),
            "t2_hit_before_stop": int(outcome.target_2_hit),
        })

    report_rows.sort(
        key=lambda row: (
            row["trigger_timestamp"],
            row["index"],
            row["symbol"],
        )
    )
    output_file = CANDLE_DIR / "strict_trade_points_20261120.csv"
    fields = list(report_rows[0].keys()) if report_rows else [
        "session_date",
        "trigger_timestamp",
        "index",
        "instrument_token",
        "symbol",
        "option_type",
        "score",
        "setup",
        "market_state",
        "setup_grade",
        "indicator_confirmations",
        "entry",
        "stop",
        "target_1",
        "target_2",
        "exit_reason",
        "exit_timestamp",
        "exit_premium",
        "points_captured",
        "max_premium_move",
        "reward_in_r",
        "risk_points",
        "t1_hit_before_stop",
        "t2_hit_before_stop",
    ]

    with open(output_file, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(report_rows)

    print(
        f"Saved {len(report_rows)} strict trigger episodes to {output_file}"
    )
    print(
        "Triggers found:",
        len(triggers),
        "| strict episodes:",
        len(report_rows),
        "| skipped invalid levels:",
        skipped,
    )


if __name__ == "__main__":
    main()
