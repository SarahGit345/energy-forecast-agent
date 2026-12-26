"""Download hourly historical weather for one country from the Open-Meteo archive (ERA5).

Run:  python -m forecast.weather_download

Why this file exists: the OPSD weather package has no wind speed in its latest
version, and the older version with wind speed stops in 2016. Open-Meteo serves
ERA5 reanalysis (a best estimate of past weather on a ~25 km grid) for free,
with no API key.

What it does:
1. For each of a handful of points spread over the country's wind regions,
   download hourly wind speed at 100 m (near turbine hub height), wind speed
   at 10 m, and 2 m temperature, in UTC.
2. Average the points into one country-level series per variable.
3. Save data/raw/weather_openmeteo_<C>.csv with OPSD-style column names
   (utc_timestamp, DE_windspeed_100m, ...) so data_loader.py can read it.

Simplification to know about: a plain average treats every point equally. A
better version would weight each point by the wind capacity installed near it
(most German capacity is in the north and offshore).
"""

from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

API_URL = "https://archive-api.open-meteo.com/v1/archive"
START_DATE = "2015-01-01"
END_DATE = "2020-09-30"  # the OPSD generation data ends here
VARIABLES = {  # Open-Meteo name -> our short name
    "wind_speed_100m": "windspeed_100m",
    "wind_speed_10m": "windspeed_10m",
    "temperature_2m": "temperature",
}

# (name, latitude, longitude). Chosen to cover the main wind regions, weighted
# towards the north where most turbines are, plus one offshore point per sea.
LOCATIONS = {
    "DE": [
        ("North Sea offshore", 54.3, 6.5),
        ("Baltic offshore", 54.6, 13.8),
        ("Schleswig-Holstein", 54.5, 9.5),
        ("Lower Saxony coast", 53.3, 7.8),
        ("Lower Saxony inland", 52.6, 9.5),
        ("Mecklenburg", 53.8, 12.5),
        ("Brandenburg", 52.5, 13.5),
        ("Saxony-Anhalt", 52.0, 11.6),
        ("North Rhine-Westphalia", 51.6, 7.5),
        ("Rhineland-Palatinate", 49.8, 7.5),
        ("Bavaria", 48.8, 11.5),
    ],
}

OUT_FILE = Path("data/raw/weather_openmeteo_{country}.csv")


def fetch_point(lat: float, lon: float, retries: int = 5) -> pd.DataFrame:
    """Download hourly weather for one point; returns a frame indexed by UTC time."""
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": START_DATE,
        "end_date": END_DATE,
        "hourly": ",".join(VARIABLES),
        "wind_speed_unit": "ms",
        "timezone": "GMT",
    }
    url = f"{API_URL}?{urllib.parse.urlencode(params)}"
    for attempt in range(1, retries + 1):
        try:
            with urllib.request.urlopen(url, timeout=120) as resp:
                hourly = json.load(resp)["hourly"]
            break
        except Exception as err:  # network blips: wait and retry
            if attempt == retries:
                raise
            print(f"  retry {attempt} after error: {err}")
            time.sleep(5 * attempt)

    df = pd.DataFrame(hourly)
    df["time"] = pd.to_datetime(df["time"], utc=True)
    return df.set_index("time").rename(columns=VARIABLES)


def download_country(country: str = "DE") -> Path:
    country = country.upper()
    if country not in LOCATIONS:
        raise SystemExit(f"No locations defined for {country}. Add some to LOCATIONS.")

    frames = []
    for name, lat, lon in LOCATIONS[country]:
        print(f"Downloading {name} ({lat}, {lon}) ...")
        frames.append(fetch_point(lat, lon))
        time.sleep(1)  # be polite to the free API

    # Average across points, hour by hour, separately for each variable.
    country_avg = pd.concat(frames).groupby(level=0).mean()
    country_avg = country_avg.add_prefix(f"{country}_")
    country_avg.index.name = "utc_timestamp"

    out = Path(str(OUT_FILE).format(country=country))
    out.parent.mkdir(parents=True, exist_ok=True)
    country_avg.to_csv(out, date_format="%Y-%m-%dT%H:%M:%SZ")
    print(f"\nSaved {len(country_avg):,} hourly rows "
          f"({country_avg.index.min()} -> {country_avg.index.max()}) to {out}")
    return out


if __name__ == "__main__":
    download_country("DE")
