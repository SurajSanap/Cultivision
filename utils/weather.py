from dataclasses import dataclass
from datetime import date
from functools import lru_cache
import math
from time import monotonic
from urllib.parse import urlencode

import requests

GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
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


def find_places(name):
    data = _request(GEOCODING_URL, name=name, count=6, language="en")
    places = []
    try:
        for item in data.get("results", []):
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
    data = _request(
        FORECAST_URL,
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
