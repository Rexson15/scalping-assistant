"""Replay historical one-minute candles through the paper adaptive trader."""

import argparse
import csv
from collections import defaultdict
from datetime import date, datetime, time as dt_time
from pathlib import Path
from xml.sax.saxutils import escape
from zipfile import ZIP_DEFLATED, ZipFile

from adaptive_paper import (
    DEFAULT_DAILY_LOSS_LIMIT_INR,
    AdaptivePaperScanner,
    PaperAdaptiveTrader,
)
from signal_monitor import CandleStore


BASE_DIR = Path(__file__).resolve().parent
CANDLE_DIR = BASE_DIR / "data" / "candles"


def _read_session_rows(
    file_path: Path,
    session_date: date,
) -> list[dict[str, str]]:
    with file_path.open("r", newline="", encoding="utf-8") as file:
        rows = [
            row
            for row in csv.DictReader(file)
            if row.get("timestamp", "").startswith(session_date.isoformat())
            and row.get("partial") != "1"
        ]
    if not rows:
        raise ValueError(
            f"No completed candles for {session_date} in {file_path}"
        )
    rows.sort(key=lambda row: row["timestamp"])
    return rows


def replay_session(
    session_date: date,
    data_file: Path,
    *,
    seed_file: Path | None = None,
    seed_through: dt_time | None = None,
    lots: int = 2,
    daily_loss_limit_inr: float | None = DEFAULT_DAILY_LOSS_LIMIT_INR,
    require_liquidity_sweep: bool = False,
    protect_at_t1: bool = False,
) -> tuple[list[dict[str, str]], dict[str, int | float | bool]]:
    if (seed_file is None) != (seed_through is None):
        raise ValueError("--seed-file and --seed-through must be used together")

    feed_rows = _read_session_rows(data_file, session_date)
    feed_by_timestamp: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in feed_rows:
        feed_by_timestamp[row["timestamp"]].append(row)

    if seed_through is None:
        selected_tokens = {
            row["instrument_token"]
            for row in feed_rows
            if row.get("instrument_token")
        }
        store = CandleStore([], selected_tokens=selected_tokens)
        first_timestamp = min(feed_by_timestamp)
        store.add_live_rows(feed_by_timestamp[first_timestamp])
        scanner_seeded_through = first_timestamp
    else:
        seed_source = seed_file or data_file
        seed_rows = _read_session_rows(seed_source, session_date)
        cutoff = datetime.combine(session_date, seed_through).isoformat(sep=" ")
        seed_rows = [row for row in seed_rows if row["timestamp"] <= cutoff]
        if not seed_rows:
            raise ValueError(
                f"No seed candles at or before {cutoff} in {seed_source}"
            )
        selected_tokens = {
            row["instrument_token"]
            for row in seed_rows
            if row.get("instrument_token")
        }
        store = CandleStore(seed_rows, selected_tokens=selected_tokens)
        startup_rows = [
            row
            for row in feed_rows
            if row["timestamp"] <= cutoff
            and row.get("instrument_token") in selected_tokens
        ]
        store.add_live_rows(startup_rows)
        scanner_seeded_through = cutoff

    scanner = AdaptivePaperScanner(
        require_liquidity_sweep=require_liquidity_sweep,
    )
    scanner.seed(store.snapshot())
    trader = PaperAdaptiveTrader(
        lots=lots,
        daily_loss_limit_inr=daily_loss_limit_inr,
        protect_at_t1=protect_at_t1,
    )

    signals_seen = 0
    entries_opened = 0
    entries_skipped = 0
    ignored_rows = 0
    for timestamp_text in sorted(feed_by_timestamp):
        if timestamp_text <= scanner_seeded_through:
            continue
        source_rows = feed_by_timestamp[timestamp_text]
        live_rows = [
            row
            for row in source_rows
            if row.get("instrument_token") in selected_tokens
        ]
        if not live_rows:
            ignored_rows += len(source_rows)
            continue

        _, ignored = store.add_live_rows(source_rows)
        ignored_rows += ignored
        snapshot = store.snapshot()
        minute_rows = [
            row
            for row in snapshot
            if row.get("timestamp") == timestamp_text
        ]
        for row in minute_rows:
            trader.process_bar(row)

        signal = scanner.scan(
            datetime.fromisoformat(timestamp_text),
            snapshot,
        )
        if signal is not None:
            signals_seen += 1
            if trader.open(signal):
                entries_opened += 1
            else:
                entries_skipped += 1

    trader.close_at_session_end()
    events = trader.drain_events()
    exits = [event for event in events if event["event"] == "PAPER_SELL"]
    gross_pnl = round(
        sum(float(event["pnl_inr"]) for event in exits),
        2,
    )
    winners = sum(float(event["pnl_inr"]) > 0 for event in exits)
    summary: dict[str, int | float | bool] = {
        "trades": len(exits),
        "winners": winners,
        "losers": len(exits) - winners,
        "gross_pnl_inr": gross_pnl,
        "signals_seen": signals_seen,
        "entries_opened": entries_opened,
        "entries_skipped": entries_skipped,
        "ignored_rows": ignored_rows,
        "daily_halted": trader.daily_halted,
    }
    return events, summary


def _default_data_file(session_date: date) -> Path:
    candidates = [
        CANDLE_DIR / f"today_1minute_{session_date:%Y%m%d}.csv",
        CANDLE_DIR / f"market_day_1minute_{session_date:%Y%m%d}.csv",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        "No candle file found. Expected one of: "
        + ", ".join(str(path) for path in candidates)
    )


def _parse_time(value: str) -> dt_time:
    try:
        return datetime.strptime(value, "%H:%M").time()
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "time must be in HH:MM format"
        ) from error


def _write_events(
    output_file: Path,
    events: list[dict[str, str]],
) -> None:
    with output_file.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=PaperAdaptiveTrader.EVENT_FIELDS,
        )
        writer.writeheader()
        writer.writerows(events)


def _write_events_xlsx(
    output_file: Path,
    events: list[dict[str, str]],
) -> None:
    fields = PaperAdaptiveTrader.EVENT_FIELDS
    last_row = len(events) + 1
    last_column = chr(ord("A") + len(fields) - 1)
    column_widths = [21, 20, 12, 24, 13, 12, 8, 13, 13, 13, 13, 16, 18, 16]
    numeric_fields = {
        "price",
        "stop",
        "target_1",
        "target_2",
        "points_captured",
        "pnl_inr",
    }

    worksheet_rows = []
    for row_number, event in enumerate(events, start=2):
        cells = []
        for column_number, field in enumerate(fields, start=1):
            reference = f"{chr(ord('A') + column_number - 1)}{row_number}"
            value = event.get(field, "")
            if field == "lots":
                cells.append(
                    f'<c r="{reference}" s="3"><v>{int(value)}</v></c>'
                )
            elif field in numeric_fields:
                if value:
                    cells.append(
                        f'<c r="{reference}" s="2"><v>{float(value):.2f}</v></c>'
                    )
                else:
                    cells.append(f'<c r="{reference}" s="2"/>')
            elif value:
                cells.append(
                    f'<c r="{reference}" t="inlineStr"><is><t>'
                    f"{escape(value)}</t></is></c>"
                )
            else:
                cells.append(f'<c r="{reference}"/>')
        worksheet_rows.append(
            f'<row r="{row_number}">{"".join(cells)}</row>'
        )

    header_cells = "".join(
        f'<c r="{chr(ord("A") + index)}1" s="1" t="inlineStr">'
        f"<is><t>{escape(field)}</t></is></c>"
        for index, field in enumerate(fields)
    )
    worksheet = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        f'<dimension ref="A1:{last_column}{last_row}"/>'
        '<sheetViews><sheetView workbookViewId="0">'
        '<pane ySplit="1" topLeftCell="A2" activePane="bottomLeft" state="frozen"/>'
        '<selection pane="bottomLeft" activeCell="A2" sqref="A2"/>'
        '</sheetView></sheetViews><sheetFormatPr defaultRowHeight="15"/>'
        '<cols>'
        + "".join(
            f'<col min="{index}" max="{index}" width="{width}" customWidth="1"/>'
            for index, width in enumerate(column_widths, start=1)
        )
        + "</cols><sheetData>"
        + f'<row r="1">{header_cells}</row>'
        + "".join(worksheet_rows)
        + f'</sheetData><autoFilter ref="A1:{last_column}{last_row}"/>'
        "</worksheet>"
    )
    content_types = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
        '<Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
        '<Override PartName="/xl/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>'
        "</Types>"
    )
    root_relationships = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>'
        "</Relationships>"
    )
    workbook = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        '<sheets><sheet name="Replay Events" sheetId="1" r:id="rId1"/></sheets>'
        "</workbook>"
    )
    workbook_relationships = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/>'
        '<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>'
        "</Relationships>"
    )
    styles = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        '<numFmts count="2"><numFmt numFmtId="164" formatCode="#,##0.00"/>'
        '<numFmt numFmtId="165" formatCode="#,##0"/></numFmts>'
        '<fonts count="2"><font><sz val="11"/><name val="Calibri"/></font>'
        '<font><b/><color rgb="FFFFFFFF"/><sz val="11"/><name val="Calibri"/></font></fonts>'
        '<fills count="3"><fill><patternFill patternType="none"/></fill>'
        '<fill><patternFill patternType="gray125"/></fill>'
        '<fill><patternFill patternType="solid"><fgColor rgb="FF1F4E78"/>'
        '<bgColor indexed="64"/></patternFill></fill></fills>'
        '<borders count="1"><border><left/><right/><top/><bottom/><diagonal/></border></borders>'
        '<cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>'
        '<cellXfs count="4"><xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/>'
        '<xf numFmtId="0" fontId="1" fillId="2" borderId="0" xfId="0" applyFont="1" applyFill="1"/>'
        '<xf numFmtId="164" fontId="0" fillId="0" borderId="0" xfId="0" applyNumberFormat="1"/>'
        '<xf numFmtId="165" fontId="0" fillId="0" borderId="0" xfId="0" applyNumberFormat="1"/>'
        '</cellXfs><cellStyles count="1"><cellStyle name="Normal" xfId="0" builtinId="0"/></cellStyles>'
        "</styleSheet>"
    )

    output_file.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(output_file, "w", ZIP_DEFLATED) as workbook_file:
        workbook_file.writestr("[Content_Types].xml", content_types)
        workbook_file.writestr("_rels/.rels", root_relationships)
        workbook_file.writestr("xl/workbook.xml", workbook)
        workbook_file.writestr(
            "xl/_rels/workbook.xml.rels",
            workbook_relationships,
        )
        workbook_file.writestr("xl/styles.xml", styles)
        workbook_file.writestr("xl/worksheets/sheet1.xml", worksheet)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session_date", type=date.fromisoformat)
    parser.add_argument(
        "--data-file",
        type=Path,
        help="Candle feed CSV; defaults to today's download, then market-day data.",
    )
    parser.add_argument(
        "--seed-file",
        type=Path,
        help="Optional backfill CSV used to initialize indicator history.",
    )
    parser.add_argument(
        "--seed-through",
        type=_parse_time,
        help="Seed through this local session time, e.g. 11:37; replay later feed rows.",
    )
    parser.add_argument("--lots", type=int, default=2)
    parser.add_argument(
        "--no-daily-loss-limit",
        action="store_true",
        help="Disable the default paper daily loss limit for this replay.",
    )
    parser.add_argument(
        "--require-liquidity-sweep",
        action="store_true",
        help="Require a liquidity sweep, reclaim, and structure break.",
    )
    parser.add_argument(
        "--protect-at-t1",
        action="store_true",
        help="Activate T1 protection on the next completed bar.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Output event CSV; a matching formatted .xlsx workbook is also written.",
    )
    args = parser.parse_args()

    if (args.seed_file is None) != (args.seed_through is None):
        parser.error("--seed-file and --seed-through must be supplied together")

    data_file = args.data_file or _default_data_file(args.session_date)
    if not data_file.exists():
        raise FileNotFoundError(data_file)
    if args.seed_file is not None and not args.seed_file.exists():
        raise FileNotFoundError(args.seed_file)

    daily_loss_limit = (
        None
        if args.no_daily_loss_limit
        else DEFAULT_DAILY_LOSS_LIMIT_INR
    )
    events, summary = replay_session(
        args.session_date,
        data_file,
        seed_file=args.seed_file,
        seed_through=args.seed_through,
        lots=args.lots,
        daily_loss_limit_inr=daily_loss_limit,
        require_liquidity_sweep=args.require_liquidity_sweep,
        protect_at_t1=args.protect_at_t1,
    )
    variant = "t1_protect" if args.protect_at_t1 else "baseline"
    if args.require_liquidity_sweep:
        variant += "_liquidity_sweep"
    if args.no_daily_loss_limit:
        variant += "_no_daily_limit"
    output_file = args.output or (
        CANDLE_DIR
        / f"adaptive_paper_replay_events_{args.session_date:%Y%m%d}_"
        f"{variant}.csv"
    )
    _write_events(output_file, events)
    excel_file = output_file.with_suffix(".xlsx")
    _write_events_xlsx(excel_file, events)

    print("Historical paper replay; no broker orders are submitted.")
    print(f"Session: {args.session_date}")
    print(f"Data: {data_file}")
    print(f"Seed: {args.seed_file or data_file}")
    print(f"Seed through: {args.seed_through or 'first available bar'}")
    print(f"Lots: {args.lots}")
    print(
        "Daily loss limit: "
        + ("disabled" if daily_loss_limit is None else f"INR {daily_loss_limit:.2f}")
    )
    print(
        "New-entry time filter: blocked 09:30-10:29 and 14:45 onward; "
        "open positions continue to normal exits."
    )
    print(f"T1 protection: {'ON' if args.protect_at_t1 else 'OFF'}")
    print(
        f"Trades: {summary['trades']} "
        f"({summary['winners']} winners, {summary['losers']} losers)"
    )
    print(f"Gross simulated P&L: INR {summary['gross_pnl_inr']:.2f}")
    print(
        f"Signals: {summary['signals_seen']}; "
        f"entries opened: {summary['entries_opened']}; "
        f"entries skipped: {summary['entries_skipped']}"
    )
    print(f"Daily loss halt reached: {summary['daily_halted']}")
    print(f"Events: {output_file}")
    print(f"Excel workbook: {excel_file}")


if __name__ == "__main__":
    main()
