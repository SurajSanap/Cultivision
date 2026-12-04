import csv
from dataclasses import dataclass
from datetime import date
from functools import cache, lru_cache
import gzip
import math
import os
from pathlib import Path
from time import monotonic
from urllib.parse import urlencode

import requests

GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
DEPLOYED_FORECAST_URL = "https://cultivision.chivalrous-canary-951.workers.dev/_providers/open-meteo/forecast"
POSTAL_INDEX = Path(__file__).resolve().parents[1] / "Data" / "india_postal_areas.csv.gz"
DAILY_FIELDS = (
    "temperature_2m_min",
    "temperature_2m_max",
    "precipitation_sum",
    "precipitation_probability_max",
    "wind_gusts_10m_max",
    "et0_fao_evapotranspiration",
)


class WeatherUnavailable(Exception):
    """A weather provider request or response failed."""


@dataclass(frozen=True)
class Place:
    label: str
    latitude: float
    longitude: float


@dataclass(frozen=True)
class ForecastDay:
    day: date
    low: float | None
    high: float | None
    precipitation: float | None
    precipitation_chance: float | None
    gusts: float | None
    reference_et: float | None


def coordinates(latitude, longitude):
    try:
        lat, lon = float(latitude), float(longitude)
    except (ValueError, TypeError):
        raise ValueError("Enter both latitude and longitude as decimal numbers.") from None
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        raise ValueError("Latitude must be between -90 and 90 and longitude between -180 and 180.")
    return round(lat, 4), round(lon, 4)


@lru_cache(maxsize=256)
def _fetch_json(url, _cache_window):
    # The window keeps a bounded cache fresh without retaining failed fetches.
    try:
        response = requests.get(url, headers={"Accept": "application/json"}, timeout=(3, 5))
        response.raise_for_status()
        data = response.json()
    except (requests.RequestException, ValueError) as exc:
        raise WeatherUnavailable("Open-Meteo request failed.") from exc
    if not isinstance(data, dict) or data.get("error"):
        raise WeatherUnavailable("Open-Meteo returned an invalid response.")
    return data


def _request(endpoint, **params):
    url = f"{endpoint}?{urlencode(params)}"
    return _fetch_json(url, int(monotonic() // 900))


@cache
def _postal_areas():
    with gzip.open(POSTAL_INDEX, "rt", encoding="utf-8", newline="") as file:
        return {row["pin"]: (row["district"], row["state"]) for row in csv.DictReader(file)}


def find_places(name, *, worldwide=False):
    if not worldwide and len(name) == 6 and name.isascii() and name.isdigit():
        area = _postal_areas().get(name)
        if not area:
            return []
        district, state = area
        candidates = find_places(f"{district}, {state}")
        return [
            Place(f"{place.label} · PIN {name} area forecast", place.latitude, place.longitude)
            for place in candidates[:1]
        ]
    params = {"name": name, "count": 6, "language": "en"}
    if not worldwide:
        params["countryCode"] = "IN"
    data = _request(GEOCODING_URL, **params)
    places = []
    try:
        for item in data.get("results", []):
            if not worldwide and item.get("country_code") != "IN":
                continue
            lat, lon = coordinates(item["latitude"], item["longitude"])
            parts = (item["name"], item.get("admin1"), item.get("country"))
            label = ", ".join(dict.fromkeys(part for part in parts if part))
            places.append(Place(label, lat, lon))
    except (KeyError, TypeError, ValueError) as exc:
        raise WeatherUnavailable("Open-Meteo returned invalid locations.") from exc
    return places


def _forecast_value(value):
    if value is None:
        return None
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError("Expected a finite forecast measurement.")
    return value


def fetch_forecast(latitude, longitude):
    default_endpoint = (
        DEPLOYED_FORECAST_URL if os.getenv("RENDER_EXTERNAL_HOSTNAME") == "cultivision.onrender.com" else FORECAST_URL
    )
    endpoint = os.getenv("CULTIVISION_FORECAST_URL") or default_endpoint
    data = _request(
        endpoint,
        latitude=latitude,
        longitude=longitude,
        daily=",".join(DAILY_FIELDS),
        temperature_unit="celsius",
        wind_speed_unit="kmh",
        precipitation_unit="mm",
        timezone="auto",
        forecast_days=7,
    )
    try:
        daily = data["daily"]
        days = [
            ForecastDay(date.fromisoformat(day), *map(_forecast_value, values))
            for day, *values in zip(daily["time"], *(daily[field] for field in DAILY_FIELDS), strict=True)
        ]
        timezone = data["timezone"]
        if len(days) != 7 or not isinstance(timezone, str) or not timezone:
            raise ValueError("Expected seven forecast days and a timezone.")
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise WeatherUnavailable("Open-Meteo returned an incomplete forecast.") from exc
    return days, timezone


def precipitation_total(days):
    amounts = [day.precipitation for day in days if day.precipitation is not None]
    return sum(amounts) if len(amounts) == len(days) else None
