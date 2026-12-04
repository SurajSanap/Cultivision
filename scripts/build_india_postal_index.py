"""Build the compact PIN-to-district index from the GeoNames IN.zip export."""

import argparse
from collections import Counter, defaultdict
import csv
import gzip
import io
from pathlib import Path
from zipfile import ZipFile

OUTPUT = Path(__file__).resolve().parents[1] / "Data" / "india_postal_areas.csv.gz"


def build(source, output):
    areas = defaultdict(Counter)
    with ZipFile(source) as archive, archive.open("IN.txt") as data:
        rows = csv.reader(io.TextIOWrapper(data, encoding="utf-8"), delimiter="\t")
        for row in rows:
            code, state, district = (row[index].strip() for index in (1, 3, 5))
            if len(code) == 6 and code.isascii() and code.isdigit() and state and district:
                areas[code][district, state] += 1

    document = io.StringIO(newline="")
    table = csv.writer(document, lineterminator="\n")
    table.writerow(("pin", "district", "state"))
    for code, options in sorted(areas.items()):
        district, state = min(options, key=lambda option: (-options[option], option))
        table.writerow((code, district, state))
    output.write_bytes(gzip.compress(document.getvalue().encode("utf-8"), mtime=0))
    return len(areas)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="GeoNames IN.zip from https://download.geonames.org/export/zip/")
    args = parser.parse_args()
    print(f"Wrote {build(args.source, OUTPUT):,} PIN codes to {OUTPUT}")
