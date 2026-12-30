from pathlib import Path

path = Path("candle_engine.py")
source = path.read_text(encoding="utf-8-sig")
lines = source.splitlines(keepends=True)

start = next(
    (i for i, line in enumerate(lines)
     if line.strip().startswith("def parse_date(")),
    None
)

end = next(
    (i for i, line in enumerate(lines)
     if start is not None and i > start
     and line.strip() == "token_metadata = {}"),
    None
)

if start is None or end is None:
    raise RuntimeError(
        "Could not find the parse_date function boundaries. File unchanged."
    )

replacement = """def parse_date(value):
    if isinstance(value, datetime):
        return value.date()

    if isinstance(value, date):
        return value

    if isinstance(value, str):
        value = value.strip()

        if not value:
            return None

        try:
            return date.fromisoformat(value[:10])
        except ValueError:
            return None

    return None


"""

new_source = "".join(lines[:start]) + replacement + "".join(lines[end:])
path.write_text(new_source, encoding="utf-8")

print("parse_date function replaced successfully.")
