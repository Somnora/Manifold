#!/usr/bin/env python3
"""Are the prices in gcp_catalog.py still the ones that Google publishes?

Google sells its prices through an API that wants a key, but its price pages
hold them for every region. This reads those pages and compares. No key, and
nothing is sent.

    cd backend && uv run python ../scripts/check-google-prices.py [--table] [folder]

--table prints the lines for gcp_catalog.py as Google has them now. A folder
holds pages that were fetched before (it is filled when it is empty).
"""

import html
import json
import re
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backend"))
from app.providers import gcp_catalog as ours  # noqa: E402

PAGES = "https://cloud.google.com/products/compute/pricing/"
HOME = ours.PRICE_BASIS_REGION
# The heading of the price without a commitment, in each of the three tables.
ON_DEMAND = re.compile(r"(Price|GPU price|Default ?\*?) \(USD\)")
REGION = re.compile(r"\(([a-z]+-[a-z]+\d+)\)$")


def page(name: str, folder: str | None) -> str:
    kept = Path(folder, name + ".html") if folder else None
    if kept and kept.exists():
        return kept.read_text(encoding="utf-8")
    request = urllib.request.Request(PAGES + name, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=120) as answer:
        text = answer.read().decode("utf-8")
    if kept:
        kept.write_text(text, encoding="utf-8")
    return text


def text_of(cell) -> str:
    found: list[str] = []

    def look(part) -> None:
        if isinstance(part, list):
            for inner in part:
                look(inner)
        elif isinstance(part, str):
            found.append(html.unescape(re.sub(r"<[^>]+>", " ", part)))

    look(cell)
    return " ".join(" ".join(found).split())


def cells(row) -> list[str]:
    while isinstance(row, list) and len(row) == 1:
        row = row[0]
    return [text_of(cell) for cell in row] if isinstance(row, list) else []


def tables(part):
    """(region, headings, rows) for each table of the page's data. A table
    stands there once for each region, by the hour and by the month."""
    if not isinstance(part, list):
        return
    if (len(part) > 2 and isinstance(part[1], list) and isinstance(part[2], str)
            and (region := REGION.search(part[2].strip()))):
        rows = [cells(row) for row in part[1]]
        yield region.group(1), cells(part[0]), rows
    for inner in part:
        yield from tables(inner)


def prices(text: str) -> dict[str, dict[str, float]]:
    """{machine or GPU: {region: dollars an hour}}"""
    found: dict[str, dict[str, float]] = {}
    for start in re.finditer(r"AF_initDataCallback\(\{key: '[^']+', hash: '\d+', data:", text):
        data, _ = json.JSONDecoder().raw_decode(text, start.end())
        for region, headings, rows in tables(data):
            column = next((i for i, cell in enumerate(headings) if ON_DEMAND.match(cell)), None)
            for row in rows if column is not None else []:
                price = (re.match(r"\$([\d.,]+) ?/ 1 hour$", row[column])
                         if len(row) > column else None)
                if price:
                    found.setdefault(row[0], {})[region] = float(price.group(1).replace(",", ""))
    return found


def main() -> int:
    options = [a for a in sys.argv[1:] if a.startswith("-")]
    folder = next((a for a in sys.argv[1:] if not a.startswith("-")), None)
    google = {**prices(page("general-purpose", folder)),
              **prices(page("accelerator-optimized", folder))}

    def costs(entry: ours.GCPShelfEntry) -> dict[str, int]:
        machine = google.get(entry.machine_type, {})
        if not entry.attach_count:
            return {r: round(p * 100) for r, p in machine.items()}
        gpu = google.get("NVIDIA T4", {})
        return {r: round((p + entry.attach_count * gpu[r]) * 100)
                for r, p in machine.items() if r in gpu}

    theirs = {entry.name: costs(entry) for entry in ours.SHELF}
    if "--table" in options:
        for region in sorted({r for name in ours.PRICED_BY_REGION for r in theirs[name]} - {HOME}):
            row = ", ".join(str(theirs[n].get(region)) for n in ours.PRICED_BY_REGION)
            print(f'    "{region}": ({row}),')
        return 0

    wrong = []
    for entry in ours.SHELF:
        if HOME not in theirs[entry.name]:
            wrong.append(f"{entry.name}: Google's page names no price for {HOME} any more")
        for region, cents in sorted(theirs[entry.name].items()):
            if ours.price_in(entry, region) != cents:
                wrong.append(f"{entry.name} in {region}: Google asks {cents} cents an hour, "
                             f"gcp_catalog.py has {ours.price_in(entry, region)}")
    known = sum(len(v) for v in theirs.values())
    print(f"{known} prices of {len(theirs)} machines read from Google's pages")
    for line in wrong:
        print("WRONG", line)
    if wrong:
        print("Take the lines of --table over into gcp_catalog.py, the prices for "
              f"{HOME} into its SHELF, and set PRICES_RECORDED to today.")
    return 1 if wrong else 0


if __name__ == "__main__":
    sys.exit(main())
