"""Fetch an explicitly licensed sample of iNaturalist pest observations."""

import argparse
import json
from pathlib import Path
from time import sleep

import requests

API = "https://api.inaturalist.org/v1"
TAXA = (
    ("aphids", "Aphidoidea", False), ("armyworm", "Spodoptera", True),
    ("beetle", "Coleoptera", False), ("bollworm", "Helicoverpa", True),
    ("earthworm", "Megascolecidae", False), ("grasshopper", "Acrididae", False),
    ("mites", "Acari", False), ("mosquito", "Culicidae", False),
    ("sawfly", "Tenthredinidae", False), ("stem borer", "Scirpophaga", True),
)
MEDIA_PREFIXES = (
    "https://inaturalist-open-data.s3.amazonaws.com/", "https://static.inaturalist.org/",
)
LICENSES = {"cc0", "cc-by"}


def get(session, endpoint, **parameters):
    response = session.get(f"{API}/{endpoint}", params=parameters, timeout=(5, 15))
    response.raise_for_status()
    return response.json()["results"]


def download(session, url, output):
    if not url.startswith(MEDIA_PREFIXES):
        return False
    sleep(.4)
    response = session.get(url, timeout=(5, 15))
    if not response.ok or not 0 < len(response.content) <= 1_500_000:
        return False
    output.write_bytes(response.content)
    return True


def collect(session, output, start, end, per_group, india, excluded):
    query = {
        "d1": start, "d2": end, "created_d2": end,
        "quality_grade": "research", "photos": "true",
        "photo_license": "cc0,cc-by", "per_page": 80, "order_by": "id", "order": "desc",
    }
    if india:
        places = get(session, "places/autocomplete", q="India")
        query["place_id"] = next(place["id"] for place in places if place["display_name"] == "India")
    terms = get(session, "controlled_terms")
    stage = next(term for term in terms if term["label"].lower() == "life stage")
    larva = next(value for value in stage["values"] if value["label"].lower() == "larva")

    records = []
    for label, taxon_name, larval in TAXA:
        taxa = get(session, "taxa", q=taxon_name, is_active="true")
        taxon = next((entry for entry in taxa if entry["name"] == taxon_name), None)
        if taxon is None:
            continue
        filters = dict(query, taxon_id=taxon["id"])
        if larval:
            filters.update(term_id=stage["id"], term_value_id=larva["id"])
        observers = set()
        for observation in get(session, "observations", **filters):
            observer = observation["user"]["id"]
            if observer in observers or observation["id"] in excluded:
                continue
            for photo in observation["photos"]:
                license_code = photo.get("license_code")
                if license_code not in LICENSES:
                    continue
                url = (photo.get("url") or "").replace("/square.", "/medium.")
                filename = f"{observation['id']}-{photo['id']}.jpg"
                if not download(session, url, output / filename):
                    continue
                records.append({
                    "label": label, "taxon": taxon_name, "observation": observation["id"],
                    "photo": photo["id"], "photo_url": url, "license": license_code,
                    "attribution": photo.get("attribution"), "date": observation.get("observed_on"),
                    "file": filename,
                })
                observers.add(observer)
                break
            if len(observers) >= per_group:
                break
        print(f"{label}: {len(observers)} photos", flush=True)
        (output / "manifest.json").write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--start")
    parser.add_argument("--end")
    parser.add_argument("--per-group", type=int, default=7)
    parser.add_argument("--india", action="store_true")
    parser.add_argument("--exclude", type=Path, action="append", default=[])
    parser.add_argument("--manifest", type=Path, help="Download only photos in an existing manifest")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with requests.Session() as session:
        session.headers["User-Agent"] = "Cultivision evaluation (github.com/SurajSanap/Cultivision)"
        if args.manifest:
            prior = json.loads(args.manifest.read_text(encoding="utf-8"))
            for photo in prior:
                if photo["license"] not in LICENSES or not download(session, photo["photo_url"], args.output / Path(photo["file"]).name):
                    raise RuntimeError(f"Could not download the licensed photo {photo['photo']}.")
            (args.output / "manifest.json").write_bytes(args.manifest.read_bytes())
        else:
            if not args.start or not args.end or not 1 <= args.per_group <= 20:
                parser.error("Provide --start, --end and 1–20 photos per group when collecting a new sample.")
            excluded = {
                item["observation"]
                for path in args.exclude
                for item in json.loads(path.read_text(encoding="utf-8"))
            }
            collect(session, args.output, args.start, args.end, args.per_group, args.india, excluded)
