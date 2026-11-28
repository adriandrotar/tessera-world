"""A real place's weather, read from Open-Meteo (free, no key). Only rain acts on the world; the rest (temperature,
wind, snow, clouds, storms) is read so the map can draw the real sky."""
import json
import urllib.request
from dataclasses import dataclass
from typing import Any

URL = ("https://api.open-meteo.com/v1/forecast?latitude={lat:.2f}&longitude={lon:.2f}"
       "&current=temperature_2m,precipitation,cloud_cover,snowfall,wind_speed_10m,wind_direction_10m,weather_code"
       "&timezone=auto")


class WeatherUnavailableError(RuntimeError):
    """The reading could not be fetched or understood; the world keeps its last weather."""


@dataclass(frozen=True)
class Reading:
    time: str  # local time at the place, as Open-Meteo gives it
    temperature_c: float
    precipitation_mm: float  # over the 15 minutes before the reading
    cloud_cover: float  # percent
    # For drawing only (older log lines lack them):
    snowfall_cm: float = 0.0
    wind_kmh: float = 0.0
    wind_from_deg: float = 0.0  # where the wind comes from, 0 = north
    code: int = 0  # WMO weather code: 45/48 fog, 51-67 drizzle/rain, 71-77 snow, 80-82 showers, 95-99 thunder

    @property
    def raining(self) -> bool:
        return self.precipitation_mm > 0.0


def parse(payload: dict[str, Any]) -> Reading:
    try:
        now = payload["current"]
        return Reading(str(now["time"]), float(now["temperature_2m"]), float(now["precipitation"]),
                       float(now["cloud_cover"]), float(now.get("snowfall") or 0.0),
                       float(now.get("wind_speed_10m") or 0.0), float(now.get("wind_direction_10m") or 0.0),
                       int(now.get("weather_code") or 0))
    except (KeyError, TypeError, ValueError) as error:
        raise WeatherUnavailableError(f"unexpected Open-Meteo reply: {error!r}") from error


@dataclass(frozen=True)
class Place:
    """Where a world takes its rain from."""
    lat: float
    lon: float
    label: str

    @classmethod
    def parse(cls, text: str) -> "Place":
        """'51.51,-0.13' or '51.51,-0.13,London'."""
        parts = [part.strip() for part in text.split(",")]
        if len(parts) not in (2, 3):
            raise ValueError(f"expected LAT,LON or LAT,LON,NAME, got {text!r}")
        lat, lon = float(parts[0]), float(parts[1])
        if not (-90 <= lat <= 90 and -180 <= lon <= 180):
            raise ValueError(f"latitude must be -90..90 and longitude -180..180, got {lat}, {lon}")
        return cls(lat, lon, parts[2] if len(parts) == 3 else f"{lat:.2f}, {lon:.2f}")


def fetch(place: Place, timeout_s: float) -> Reading:
    url = URL.format(lat=place.lat, lon=place.lon)
    request = urllib.request.Request(url, headers={"User-Agent": "tessera-world"})
    try:
        with urllib.request.urlopen(request, timeout=timeout_s) as response:
            payload = json.load(response)
    except (OSError, ValueError) as error:
        raise WeatherUnavailableError(f"could not read Open-Meteo: {error!r}") from error
    return parse(payload)
