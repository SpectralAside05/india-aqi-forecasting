# Forecasting air quality across 116 Indian cities

Using only what is known by tonight, how well can tomorrow's air quality index
be predicted, for any city in India?

## Why most air quality projects overstate their results

Search for "air quality prediction" and you will find notebooks reporting
accuracy above 95%. Nearly all of them predict *today's* AQI from *today's*
pollutant concentrations. India's AQI is calculated from those same
concentrations, so the model is handed the answer.

That is target leakage, not forecasting. Nothing here uses same-day
information, and a test asserts it.

The bar is **persistence**: assume tomorrow equals today. For daily AQI that is
a strong baseline, and a model that cannot beat it has learned nothing.

| Baseline (116 cities, all days) | MAE |
|---|---|
| Climatology (city day-of-year average) | 34.59 |
| **Persistence (tomorrow = today)** | **24.41** |

## Method

Evaluation is a **rolling-origin backtest**: train on everything before a
cut-off, test on the six months after it, then roll forward. Ten windows from
2022 to 2026. A random train/test split would let the model learn from days
that come after the ones it is scored on, which no forecaster ever gets.

Every result below is reported with both the mean error **and the number of
windows won**, because a model that wins on average while losing four windows
in ten is not dependable, and saying so is more useful than hiding it.

## Results

### One model for every city beats a model per city

| | Mean MAE (20 largest cities) |
|---|---|
| Persistence | 17.81 |
| One model trained per city | 19.13 |
| **One model pooled across 116 cities** | **16.81** |

Pooled wins in **all 20 cities**. Per-city models beat persistence in only
7 of 20 — individually each city has too little history, and the models overfit.
Pooling trades city-specific tuning for far more data, and the trade is worth it.

### Skill grows with the forecast horizon

| Horizon | Gain over persistence |
|---|---|
| 1 day | +6.0% |
| 2 days | +10.4% |
| 3 days | +12.4% |
| 7 days | +15.9% |

Persistence is hardest to beat one day out, because tomorrow usually resembles
today. Further ahead that assumption decays quickly while the model can still
use season and mean reversion.

### It transfers to cities it has never seen

Twenty-five cities were removed from training entirely, not merely from the
test window.

| | Gain over persistence |
|---|---|
| Cities in training | +6.0% |
| **Cities never seen** (13,796 rows, 25 cities) | **+5.7%** |

The gain barely drops. A city that comes online with no history can be served
by a model trained elsewhere.

### Prediction intervals are calibrated

An interval is only worth having if it means what it says.

| | |
|---|---|
| Nominal interval | 80% |
| **Actual coverage** | **81.9%** |
| Mean width | 50.2 AQI points |

It also widens when the situation is genuinely less predictable, which is what
an honest uncertainty estimate should do:

| Yesterday's pollution | Interval width |
|---|---|
| Cleanest quarter | 24 |
| Worst quarter | 88 |

### Early warning for severe days

For a health agency the question is not average error but whether tomorrow
crosses a threshold. That is a rare event, so accuracy is the wrong measure:
always predicting "no" would score well and warn nobody.

| Predicting AQI > 200 tomorrow | Average precision |
|---|---|
| No-skill base rate | 0.093 |
| Persistence | 0.570 |
| **Model** | **0.870** (AUC 0.979) |

The notebook prints a threshold table trading recall against false alarms.
Choosing a row is a judgement about the cost of a missed warning versus the
cost of crying wolf, and that argument is the real deliverable.

### Weather is where the skill comes from

Past AQI says where pollution is; weather says where it is going. On the 30
largest cities:

| Features | Gain over persistence | Windows won |
|---|---|---|
| AQI history only | +5.1% | 10 / 10 |
| **+ weather, lagged one day** | **+10.9%** | **10 / 10** |
| + weather, perfect next-day forecast | +14.3% | 10 / 10 |

Weather roughly doubles the gain, and 10 of the top 15 features by permutation
importance are weather variables.

The two modes:

- **lagged** — yesterday's weather only. Assumes no forecast exists.
- **forecast** — tomorrow's weather treated as known. A real forecaster does
  have a weather forecast, so this is fair, but it assumes that forecast is
  perfect, making it an upper bound.

A deployed system sits between the two.

**Guarding against a fake result.** Adding columns changes how a gradient
booster searches for splits, so a small apparent gain can appear from features
carrying no information at all. In testing, deliberately randomised weather
still "improved" MAE by 0.13 points on a single city.

The notebook therefore runs a **shuffled-weather control**: the weather rows
are shuffled, destroying the link to AQI while keeping the same columns and
distributions, and the backtest is repeated.

| | MAE |
|---|---|
| No weather | 19.29 |
| Shuffled weather | 19.30 |
| **Real weather** | **17.43** |

Shuffled weather is marginally *worse* than no weather, while real weather is
1.86 points better. The gain is genuine, not an artefact of adding columns.

## Data

- **AQI** — daily CPCB bulletins compiled by UrbanEmissions.info. 543,294
  city-days, 328 cities, May 2015 to October 2026. CC BY 4.0.
  Guttikunda, S. et al., *Air Quality Index for Indian Cities 2015-2023*,
  Zenodo, DOI 10.5281/zenodo.11146316.
  https://github.com/urbanemissionsinfo/AQI_bulletins
- **Weather** — Open-Meteo ERA5 archive and geocoding API. Free for
  non-commercial use, no API key.

After filtering to cities with at least 2,000 days and dropping rows without a
known previous day, **319,127 city-days across 116 cities** remain.

## Running it

```bash
pip install -r requirements.txt
pytest tests/ -q
jupyter notebook Air_Quality_Forecasting_India.ipynb
```

In Colab, upload the `aqi/` folder beside the notebook. Both datasets download
themselves. The weather fetch takes two to four minutes for 30 cities and is
cached to disk afterwards.

## Layout

```
aqi/data.py       loading, reshaping, feature building, leakage assertion
aqi/weather.py    geocoding and ERA5 weather, per-city lagging
aqi/evaluate.py   baselines, rolling-origin backtest, the six experiments
tests/            9 tests, aimed at the failures that would not crash
```

## What did not work

Lag features on a single city barely beat persistence. An earlier Delhi-only
version gained 4.4% and won only 7 of 10 windows. Adding 17 neighbouring cities
ranked second in permutation importance yet added almost nothing in the
backtest, because that information was already present in Delhi's own lag.

Importance and backtest gain answer different questions. Permutation importance
says what the model leans on; removing a block of features says what is
actually lost. With correlated features the two can disagree sharply, and the
backtest is the one that matters.

An earlier version also dropped every row where any neighbouring city was
missing a reading, silently discarding two-thirds of the record. Gradient
boosting handles NaN natively, so those rows are now kept.

## Limitations

- Bulletin AQI is a city-wide daily summary, so within-city variation is lost.
- The number of reporting stations changes over the years, which shifts what a
  city average means over time.
- Weather is one point per city, not a spatial field, so transported pollution
  is captured only indirectly.
- Nothing encodes stubble burning, Diwali, or local construction bans.
- ERA5 lags real time by about five days, so the most recent week is never
  covered.
