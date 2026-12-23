"""Weather for many cities, from Open-Meteo. Free, no API key.

Meteorology is what actually moves pollution: wind disperses it, rain
scavenges it, and cold still nights trap it under an inversion. Past AQI alone
barely beats persistence, so this is where the real skill comes from.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

import numpy as np
import pandas as pd

GEOCODE = "https://geocoding-api.open-meteo.com/v1/search"
ARCHIVE = "https://archive-api.open-meteo.com/v1/archive"

# Only variables Open-Meteo documents for the daily archive endpoint.
DAILY = [
    "temperature_2m_max", "temperature_2m_min", "precipitation_sum",
    "wind_speed_10m_max", "wind_gusts_10m_max",
    "wind_direction_10m_dominant", "shortwave_radiation_sum",
]


def _get(url: str, tries: int = 3, pause: float = 1.5):
    for attempt in range(tries):
        try:
            with urlopen(url, timeout=90) as r:
                return json.load(r)
        except Exception as exc:                                  # noqa: BLE001
            if attempt == tries - 1:
                raise RuntimeError(f"request failed: {url[:90]}... ({exc})") from exc
            time.sleep(pause * (attempt + 1))


def geocode(cities, country="IN", cache="coords.csv") -> pd.DataFrame:
    """Look up latitude and longitude for each city name.

    Results are cached, because a Colab session that restarts should not
    re-query the service for cities it already resolved.
    """
    path = Path(cache)
    known = pd.read_csv(path).set_index("city") if path.exists() else pd.DataFrame()
    out, missing = {}, []

    for city in cities:
        if len(known) and city in known.index:
            out[city] = (known.loc[city, "lat"], known.loc[city, "lon"])
            continue
        res = _get(f"{GEOCODE}?" + urlencode(
            {"name": city, "count": 5, "countryCode": country, "language": "en"}))
        hits = [h for h in res.get("results", []) if h.get("country_code") == country]
        if not hits:
            missing.append(city)
            continue
        best = max(hits, key=lambda h: h.get("population", 0))   # the real city, not a village
        out[city] = (best["latitude"], best["longitude"])
        time.sleep(0.25)                                          # be polite to a free service

    if missing:
        print(f"could not geocode {len(missing)}: {', '.join(missing[:8])}")
    df = pd.DataFrame([(c, *ll) for c, ll in out.items()], columns=["city", "lat", "lon"])
    df.to_csv(path, index=False)
    return df.set_index("city")


def fetch_city(city, lat, lon, start, end) -> pd.DataFrame:
    """Daily weather for one point, as a frame indexed by date."""
    res = _get(f"{ARCHIVE}?" + urlencode({
        "latitude": round(lat, 3), "longitude": round(lon, 3),
        "start_date": pd.Timestamp(start).strftime("%Y-%m-%d"),
        "end_date": pd.Timestamp(end).strftime("%Y-%m-%d"),
        "daily": ",".join(DAILY), "timezone": "Asia/Kolkata",
    }))
    if "daily" not in res:
        raise RuntimeError(f"{city}: unexpected response {str(res)[:200]}")
    w = pd.DataFrame(res["daily"]).rename(columns={"time": "date"})
    w["date"] = pd.to_datetime(w["date"])
    w["city"] = city
    return w


def fetch_all(coords, start, end, cache="weather.parquet", pause=0.6) -> pd.DataFrame:
    """Weather for every city in `coords`, cached to one file.

    ERA5 lags real time by about five days, so `end` is pulled back a week.
    """
    path = Path(cache)
    if path.exists():
        w = pd.read_parquet(path)
        print(f"loaded cached weather: {len(w):,} city-days, {w.city.nunique()} cities")
        return w

    end = min(pd.Timestamp(end), pd.Timestamp.today() - pd.Timedelta(days=7))
    frames, failed = [], []
    for i, (city, row) in enumerate(coords.iterrows(), 1):
        try:
            frames.append(fetch_city(city, row.lat, row.lon, start, end))
        except Exception as exc:                                  # noqa: BLE001
            failed.append(f"{city} ({exc})")
        if i % 10 == 0:
            print(f"  {i}/{len(coords)} cities")
        time.sleep(pause)

    if failed:
        print(f"failed for {len(failed)}: {'; '.join(failed[:3])}")
    if not frames:
        raise RuntimeError("no weather fetched at all")
    w = pd.concat(frames, ignore_index=True)
    w.to_parquet(path)
    print(f"fetched {len(w):,} city-days for {w.city.nunique()} cities")
    return w


def derive(w: pd.DataFrame) -> pd.DataFrame:
    """Raw weather into the quantities that drive dispersion, per city."""
    out = []
    for city, g in w.groupby("city", sort=False):
        g = g.sort_values("date").set_index("date")
        d = pd.DataFrame(index=g.index)
        d["temp_mean"] = (g.temperature_2m_max + g.temperature_2m_min) / 2
        # A wide day-night swing means clear, still air: inversion weather.
        d["diurnal_range"] = g.temperature_2m_max - g.temperature_2m_min
        d["wind_max"] = g.wind_speed_10m_max
        d["gust_max"] = g.wind_gusts_10m_max
        d["rain"] = g.precipitation_sum
        d["radiation"] = g.shortwave_radiation_sum
        # Direction is circular, so 359 and 1 degrees must stay neighbours.
        rad = np.deg2rad(g.wind_direction_10m_dominant)
        d["wind_sin"], d["wind_cos"] = np.sin(rad), np.cos(rad)
        d["rain_3d"] = d.rain.rolling(3, min_periods=1).sum()
        d["wind_3d"] = d.wind_max.rolling(3, min_periods=1).mean()
        # Several still days running is when pollution piles up.
        d["calm_streak"] = (d.wind_max < d.wind_max.quantile(.25)).astype(int) \
                             .rolling(5, min_periods=1).sum()
        d["city"] = city
        out.append(d.reset_index(names="date"))
    return pd.concat(out, ignore_index=True)


WX = ["temp_mean", "diurnal_range", "wind_max", "gust_max", "rain", "radiation",
      "wind_sin", "wind_cos", "rain_3d", "wind_3d", "calm_streak"]


def attach(panel: pd.DataFrame, weather: pd.DataFrame, mode="forecast"):
    """Merge weather onto the panel and return (frame, weather column names).

    mode="lagged"   - yesterday's weather only. Assumes no forecast exists.
    mode="forecast" - tomorrow's weather treated as known. A real forecaster
                      does have a weather forecast, so this is fair, but it
                      assumes that forecast is perfect: an upper bound.

    Report both. The gap between them is the cost of imperfect weather forecasts.
    """
    if mode not in {"lagged", "forecast"}:
        raise ValueError("mode must be 'lagged' or 'forecast'")

    d = derive(weather).sort_values(["city", "date"])
    lagged = d.groupby("city", sort=False)[WX].shift(1)
    lagged.columns = [f"wx_{c}_lag1" for c in WX]
    d = pd.concat([d[["date", "city"]], lagged], axis=1)

    if mode == "forecast":
        same = derive(weather).sort_values(["city", "date"])
        d = d.merge(same[["date", "city"] + WX].rename(
            columns={c: f"wx_{c}" for c in WX}), on=["date", "city"], how="left")

    merged = panel.merge(d, on=["date", "city"], how="left")
    cols = [c for c in merged.columns if c.startswith("wx_")]
    return merged, cols
