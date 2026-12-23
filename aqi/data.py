"""Loading the CPCB bulletins and turning them into a modelling panel.

One rule governs this whole module: a feature for day D+1 may only use
information that existed at the end of day D. Every lag and rolling window is
shifted accordingly. Breaking that rule is how air quality projects end up
reporting 95% accuracy that means nothing.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

BULLETINS = ("https://raw.githubusercontent.com/urbanemissionsinfo/AQI_bulletins/"
             "main/data/Processed/AllIndiaBulletinsMaster2026_openrefined.csv")

HORIZONS = (1, 2, 3, 7)

FEATURES = [
    "lag1", "lag2", "lag3", "lag7", "lag14",
    "roll7", "roll30", "std7", "delta1", "delta7",
    "city_mean", "rel_level", "nat_mean", "nat_delta",
    "doy_sin", "doy_cos",
]


def load_bulletins(path: str = BULLETINS) -> pd.DataFrame:
    """Daily city AQI as published by the CPCB. One row per city per day."""
    d = pd.read_csv(path, parse_dates=["date"])
    return d[["date", "city", "aqi", "aqi_category", "prominent_pollutant", "no_stations"]]


def city_matrix(d: pd.DataFrame, min_days: int = 2000) -> pd.DataFrame:
    """Cities as columns, one row per calendar day, gaps kept as NaN.

    Reindexing to a complete date range matters. The bulletins skip days, and
    a lag taken on the raw rows would quietly reach further back than it claims.
    """
    counts = d.groupby("city").size()
    d = d[d.city.isin(counts[counts >= min_days].index)]
    w = d.pivot_table(index="date", columns="city", values="aqi")
    return w.reindex(pd.date_range(w.index.min(), w.index.max(), freq="D"))


def build_panel(w: pd.DataFrame, horizons=HORIZONS) -> pd.DataFrame:
    """Long panel: one row per city per day, every feature lagged.

    Rolling windows use a min_periods far below the window length. These series
    have gaps, and a strict window would throw away most of the record to buy
    very little.
    """
    national = w.mean(axis=1)
    doy = w.index.dayofyear
    frames = []

    for city in w.columns:
        s = w[city]
        f = pd.DataFrame(index=w.index)

        for lag in (1, 2, 3, 7, 14):
            f[f"lag{lag}"] = s.shift(lag)
        f["roll7"] = s.shift(1).rolling(7, min_periods=3).mean()
        f["roll30"] = s.shift(1).rolling(30, min_periods=10).mean()
        f["std7"] = s.shift(1).rolling(7, min_periods=3).std()
        f["delta1"] = s.shift(1) - s.shift(2)
        f["delta7"] = s.shift(1) - s.shift(8)

        # A pooled model needs to know that 150 is a bad day in Chennai and an
        # ordinary one in Delhi, so give it the city's own level and a ratio.
        f["city_mean"] = s.shift(1).expanding(30).mean()
        f["rel_level"] = s.shift(1) / f["city_mean"]

        # What the whole country is doing: catches festivals, harvest burning
        # and nationwide weather patterns without naming any of them.
        f["nat_mean"] = national.shift(1)
        f["nat_delta"] = national.shift(1) - national.shift(2)

        f["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
        f["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
        f["city"] = city

        for h in horizons:
            f[f"y{h}"] = s.shift(-(h - 1))   # h=1 is tomorrow, aligned on this row

        frames.append(f.reset_index(names="date"))

    panel = pd.concat(frames, ignore_index=True)
    return panel[panel.y1.notna() & panel.lag1.notna() & panel.roll30.notna()].copy()


def assert_no_leakage(panel: pd.DataFrame, w: pd.DataFrame, city: str = "Delhi") -> None:
    """Check that lag1 really is the previous day's value, not the same day's.

    Worth running once. A silent off-by-one here would invalidate every number
    in the project, and it is the easiest mistake in the world to make.
    """
    s = w[city]
    sub = panel[panel.city == city].set_index("date")
    probe = sub.dropna(subset=["lag1"]).index[50]
    expected = s.loc[probe - pd.Timedelta(days=1)]
    actual = sub.loc[probe, "lag1"]
    assert np.isclose(actual, expected), f"lag1 misaligned at {probe}"
    assert np.isclose(sub.loc[probe, "y1"], s.loc[probe]), f"y1 misaligned at {probe}"
    print(f"leakage check passed on {city}: lag1 is the previous day, y1 is the target day")
