"""Backtesting, baselines and the experiments.

Two ideas run through this file.

First, a forecast is judged against the simplest alternative, not against zero.
Persistence - assume tomorrow equals today - is strong for air quality, and a
model that cannot beat it has learned nothing worth deploying.

Second, evaluation must respect time. A random train/test split lets a model
learn from days that come after the ones it is scored on, which no forecaster
ever gets.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import (HistGradientBoostingClassifier,
                              HistGradientBoostingRegressor)
from sklearn.inspection import permutation_importance
from sklearn.metrics import (average_precision_score, mean_absolute_error,
                             roc_auc_score)

CUT = pd.Timestamp("2025-01-01")


def regressor(**kw):
    p = dict(max_iter=400, learning_rate=0.05, random_state=0)
    p.update(kw)
    return HistGradientBoostingRegressor(**p)


def classifier(**kw):
    p = dict(max_iter=300, learning_rate=0.05, random_state=0)
    p.update(kw)
    return HistGradientBoostingClassifier(**p)


# ---------------------------------------------------------------- baselines

def baselines(panel, target="y1"):
    """Persistence and climatology, the two things any model must beat."""
    y = panel[target]
    pers = mean_absolute_error(y, panel.lag1)
    clim = panel.groupby([panel.city, panel.date.dt.dayofyear])[target].transform("mean")
    return {"persistence": pers, "climatology": mean_absolute_error(y, clim)}


# ---------------------------------------------------------------- backtest

def rolling_origin(panel, features, target="y1", start="2022-01-01", step_months=6):
    """Train on the past, test on the next window, roll forward, repeat."""
    edges = pd.date_range(start, panel.date.max(), freq=f"{step_months}MS")
    rows = []
    for cut in edges:
        end = cut + pd.DateOffset(months=step_months)
        tr = panel.date < cut
        te = (panel.date >= cut) & (panel.date < end)
        if te.sum() < 200 or tr.sum() < 2000:
            continue
        model = regressor().fit(panel.loc[tr, features], panel.loc[tr, target])
        pred = model.predict(panel.loc[te, features])
        rows.append({
            "window": f"{cut:%Y-%m}",
            "n_test": int(te.sum()),
            "persistence": mean_absolute_error(panel.loc[te, target], panel.loc[te, "lag1"]),
            "model": mean_absolute_error(panel.loc[te, target], pred),
        })
    out = pd.DataFrame(rows).set_index("window")
    out["gain_%"] = 100 * (out.persistence - out.model) / out.persistence
    return out


def summarise(bt, label=""):
    wins = int((bt.model < bt.persistence).sum())
    gain = 100 * (1 - bt.model.mean() / bt.persistence.mean())
    print(f"{label:<28} MAE {bt.model.mean():6.2f}  vs persistence "
          f"{bt.persistence.mean():6.2f}  {gain:+5.1f}%  wins {wins}/{len(bt)}")
    return {"label": label, "mae": bt.model.mean(), "gain": gain,
            "wins": wins, "windows": len(bt)}


# ---------------------------------------------------------------- controls

def shuffle_control(panel, features, wx_cols, target="y1", seed=0):
    """Does *shuffled* weather help as much as real weather?

    Adding columns changes how a gradient booster searches for splits, so a
    small apparent gain can appear from features carrying no information.
    A gain only counts if it clearly beats this control.
    """
    base = [c for c in features if c not in wx_cols]
    rng = np.random.default_rng(seed)
    fake = panel.copy()
    fake[wx_cols] = panel[wx_cols].to_numpy()[rng.permutation(len(panel))]

    r = {
        "no weather": rolling_origin(panel, base, target).model.mean(),
        "shuffled weather": rolling_origin(fake, features, target).model.mean(),
        "real weather": rolling_origin(panel, features, target).model.mean(),
    }
    artefact = r["no weather"] - r["shuffled weather"]
    genuine = r["no weather"] - r["real weather"]
    r["verdict"] = ("PASS: real weather beats shuffled by a clear margin"
                    if genuine > 3 * max(artefact, 0.05)
                    else "CAUTION: not clearly better than shuffled noise")
    r["artefact"], r["genuine"] = artefact, genuine
    return r


# ---------------------------------------------------------------- experiments

def pooled_vs_percity(panel, features, cities, cut=CUT, target="y1"):
    """One model for all cities, against one model per city."""
    tr = panel.date < cut
    pooled = regressor().fit(panel.loc[tr, features], panel.loc[tr, target])
    rows = []
    for city in cities:
        s = panel[panel.city == city]
        a, b = s.date < cut, s.date >= cut
        if b.sum() < 60 or a.sum() < 300:
            continue
        own = regressor().fit(s.loc[a, features], s.loc[a, target])
        rows.append({
            "city": city,
            "persistence": mean_absolute_error(s.loc[b, target], s.loc[b, "lag1"]),
            "per_city": mean_absolute_error(s.loc[b, target], own.predict(s.loc[b, features])),
            "pooled": mean_absolute_error(s.loc[b, target], pooled.predict(s.loc[b, features])),
        })
    return pd.DataFrame(rows).set_index("city")


def horizon_decay(panel, features, horizons=(1, 2, 3, 7), cut=CUT):
    """How fast does forecast skill fall away as the horizon grows?"""
    rows = []
    for h in horizons:
        col = f"y{h}"
        ok = panel[col].notna()
        tr, te = (panel.date < cut) & ok, (panel.date >= cut) & ok
        model = regressor().fit(panel.loc[tr, features], panel.loc[tr, col])
        pers = mean_absolute_error(panel.loc[te, col], panel.loc[te, "lag1"])
        mae = mean_absolute_error(panel.loc[te, col], model.predict(panel.loc[te, features]))
        rows.append({"horizon": f"{h}-day", "persistence": pers, "model": mae,
                     "gain_%": 100 * (pers - mae) / pers})
    return pd.DataFrame(rows).set_index("horizon")


def transfer_to_unseen(panel, features, n_held=25, cut=CUT, target="y1", seed=0):
    """Train with some cities hidden entirely, then forecast for them.

    This is the deployment question: can the model serve a city that had no
    history at training time?
    """
    rng = np.random.default_rng(seed)
    cities = np.array(sorted(panel.city.unique()))
    rng.shuffle(cities)
    held = set(cities[:n_held])

    seen = panel[~panel.city.isin(held)]
    model = regressor().fit(seen.loc[seen.date < cut, features],
                            seen.loc[seen.date < cut, target])
    rows = []
    for name, df in [("cities in training", seen[seen.date >= cut]),
                     ("cities never seen", panel[panel.city.isin(held) & (panel.date >= cut)])]:
        pers = mean_absolute_error(df[target], df.lag1)
        mae = mean_absolute_error(df[target], model.predict(df[features]))
        rows.append({"group": name, "n": len(df), "persistence": pers, "model": mae,
                     "gain_%": 100 * (pers - mae) / pers})
    return pd.DataFrame(rows).set_index("group"), sorted(held)


def prediction_intervals(panel, features, cut=CUT, target="y1", lo=0.1, hi=0.9):
    """Quantile models, then check whether the interval means what it says.

    An 80% interval that only covers 60% of outcomes is worse than no interval,
    because it invites false confidence.
    """
    tr, te = panel.date < cut, panel.date >= cut
    preds = {}
    for q in (lo, 0.5, hi):
        m = regressor(loss="quantile", quantile=q).fit(panel.loc[tr, features],
                                                       panel.loc[tr, target])
        preds[q] = m.predict(panel.loc[te, features])

    y = panel.loc[te, target].to_numpy()
    inside = (y >= preds[lo]) & (y <= preds[hi])
    width = preds[hi] - preds[lo]
    level = pd.qcut(panel.loc[te, "lag1"], 4,
                    labels=["cleanest", "moderate", "poor", "worst"])
    return {
        "nominal": hi - lo,
        "coverage": inside.mean(),
        "mean_width": width.mean(),
        "width_by_level": pd.Series(width).groupby(level.to_numpy()).mean(),
    }


def early_warning(panel, features, threshold=200, cut=CUT, target="y1"):
    """Predict tomorrow crossing an AQI threshold, and price the trade-off.

    Accuracy is useless for a rare event. Average precision against the base
    rate is the honest measure, and the threshold table is what an agency would
    actually argue about.
    """
    tr, te = panel.date < cut, panel.date >= cut
    y = (panel[target] > threshold).astype(int)
    clf = classifier().fit(panel.loc[tr, features], y[tr])
    prob = clf.predict_proba(panel.loc[te, features])[:, 1]

    rows = []
    for t in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
        flag = prob >= t
        tp = int((flag & (y[te] == 1)).sum())
        fp = int((flag & (y[te] == 0)).sum())
        fn = int((~flag & (y[te] == 1)).sum())
        rows.append({"alert_at": t,
                     "recall_%": 100 * tp / max(tp + fn, 1),
                     "precision_%": 100 * tp / max(tp + fp, 1),
                     "missed_days": fn, "false_alarms": fp})
    return {
        "base_rate": y[te].mean(),
        "persistence_ap": average_precision_score(y[te], (panel.loc[te, "lag1"] > threshold).astype(int)),
        "model_ap": average_precision_score(y[te], prob),
        "auc": roc_auc_score(y[te], prob),
        "thresholds": pd.DataFrame(rows).set_index("alert_at"),
    }


def importance(panel, features, cut=CUT, target="y1", n_repeats=5, sample=20000):
    """Permutation importance on held-out data.

    Correlated features make this misleading on its own: shuffling one of two
    features that move together overstates it. Read it next to the backtest,
    which measures what is actually lost when a block of features is removed.
    """
    tr, te = panel.date < cut, panel.date >= cut
    model = regressor().fit(panel.loc[tr, features], panel.loc[tr, target])
    sub = panel[te].sample(min(sample, int(te.sum())), random_state=0)
    r = permutation_importance(model, sub[features], sub[target], n_repeats=n_repeats,
                               random_state=0, scoring="neg_mean_absolute_error")
    return pd.Series(r.importances_mean, index=features).sort_values(ascending=False)
