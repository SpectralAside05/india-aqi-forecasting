"""Tests for the things that would silently invalidate every result.

The dangerous failures in a forecasting pipeline are not crashes. They are a
lag that is off by one day, or a target that leaks into its own features. Both
produce beautiful scores and mean nothing, so they are tested directly.
"""
import numpy as np
import pandas as pd
import pytest

from aqi import data, weather as wx


@pytest.fixture
def toy():
    """Three cities, a clean daily index, AQI values that encode their own date."""
    idx = pd.date_range("2020-01-01", periods=400, freq="D")
    frames = []
    for n, city in enumerate(["Alpha", "Beta", "Gamma"]):
        frames.append(pd.DataFrame({
            "date": idx, "city": city,
            # value = day number + city offset, so any misalignment is visible
            "aqi": np.arange(400, dtype=float) + 1000 * n,
        }))
    return pd.concat(frames, ignore_index=True)


def test_lag1_is_strictly_yesterday(toy):
    w = data.city_matrix(toy, min_days=100)
    p = data.build_panel(w)
    a = p[p.city == "Alpha"].set_index("date").sort_index()
    probe = a.index[100]
    assert a.loc[probe, "lag1"] == pytest.approx(a.loc[probe, "y1"] - 1)
    assert a.loc[probe, "lag7"] == pytest.approx(a.loc[probe, "y1"] - 7)


def test_target_never_appears_in_features(toy):
    """No feature may equal the target. That is the definition of leakage."""
    w = data.city_matrix(toy, min_days=100)
    p = data.build_panel(w)
    for col in data.FEATURES:
        same = np.isclose(p[col], p.y1, rtol=1e-9).mean()
        assert same < 0.5, f"{col} matches the target on {100*same:.0f}% of rows"


def test_cities_do_not_bleed_into_each_other(toy):
    """A lag for one city must never pick up another city's value."""
    w = data.city_matrix(toy, min_days=100)
    p = data.build_panel(w)
    for n, city in enumerate(["Alpha", "Beta", "Gamma"]):
        g = p[p.city == city]
        assert ((g.lag1 >= 1000 * n - 1) & (g.lag1 < 1000 * (n + 1))).all()


def test_horizons_point_further_into_the_future(toy):
    w = data.city_matrix(toy, min_days=100)
    p = data.build_panel(w)
    a = p[p.city == "Alpha"].set_index("date").sort_index()
    probe = a.index[100]
    assert a.loc[probe, "y2"] == pytest.approx(a.loc[probe, "y1"] + 1)
    assert a.loc[probe, "y7"] == pytest.approx(a.loc[probe, "y1"] + 6)


def test_gaps_in_the_calendar_do_not_shorten_a_lag(toy):
    """Drop a day, then check nothing silently reaches past the hole.

    build_panel drops rows whose lag1 is unknown, so the day after a gap should
    simply be absent. The failure this guards against is the opposite: keeping
    that row and filling lag1 with a two-day-old value, which would make the
    feature quietly mean something different from what its name says.
    """
    gap = pd.Timestamp("2020-03-01")
    holed = toy[~((toy.city == "Alpha") & (toy.date == gap))]
    w = data.city_matrix(holed, min_days=100)

    assert np.isnan(w.loc[gap, "Alpha"]), "the gap should survive reindexing as NaN"

    p = data.build_panel(w).set_index(["city", "date"])
    after = ("Alpha", gap + pd.Timedelta(days=1))
    if after in p.index:
        assert np.isnan(p.loc[after, "lag1"])          # kept, but honestly empty
    # otherwise the row was dropped, which is equally safe

    # the untouched city must be unaffected by its neighbour's gap
    assert not np.isnan(p.loc[("Beta", gap + pd.Timedelta(days=1)), "lag1"])


def test_no_row_survives_without_its_own_lag1(toy):
    """Every row that reaches the model must know yesterday's value."""
    w = data.city_matrix(toy, min_days=100)
    p = data.build_panel(w)
    assert p.lag1.notna().all()
    assert p.y1.notna().all()


def _toy_weather(cities, n=200):
    idx = pd.date_range("2020-01-01", periods=n, freq="D")
    rng = np.random.default_rng(0)
    return pd.concat([pd.DataFrame({
        "date": idx, "city": c,
        "temperature_2m_max": rng.uniform(25, 40, n),
        "temperature_2m_min": rng.uniform(5, 20, n),
        "precipitation_sum": rng.exponential(2, n),
        "wind_speed_10m_max": rng.uniform(2, 30, n),
        "wind_gusts_10m_max": rng.uniform(5, 50, n),
        "wind_direction_10m_dominant": rng.uniform(0, 360, n),
        "shortwave_radiation_sum": rng.uniform(5, 25, n),
    }) for c in cities], ignore_index=True)


def test_lagged_mode_adds_no_same_day_weather():
    cities = ["Alpha", "Beta"]
    raw = _toy_weather(cities)
    panel = pd.DataFrame({"date": list(raw.date.unique()) * 2,
                          "city": ["Alpha"] * 200 + ["Beta"] * 200})
    out, cols = wx.attach(panel, raw, mode="lagged")
    assert cols, "no weather columns attached"
    assert all(c.endswith("_lag1") for c in cols)


def test_weather_lag_is_per_city():
    cities = ["Alpha", "Beta"]
    raw = _toy_weather(cities)
    panel = pd.DataFrame({"date": list(raw.date.unique()) * 2,
                          "city": ["Alpha"] * 200 + ["Beta"] * 200})
    out, _ = wx.attach(panel, raw, mode="lagged")
    derived = wx.derive(raw)
    for city in cities:
        got = out[out.city == city].sort_values("date").reset_index(drop=True)
        want = derived[derived.city == city].sort_values("date").reset_index(drop=True)
        assert np.isnan(got.wx_temp_mean_lag1.iloc[0]), "first row must have no yesterday"
        assert got.wx_temp_mean_lag1.iloc[10] == pytest.approx(want.temp_mean.iloc[9])


def test_attach_rejects_an_unknown_mode():
    raw = _toy_weather(["Alpha"])
    panel = pd.DataFrame({"date": list(raw.date.unique()), "city": "Alpha"})
    with pytest.raises(ValueError):
        wx.attach(panel, raw, mode="whatever")
