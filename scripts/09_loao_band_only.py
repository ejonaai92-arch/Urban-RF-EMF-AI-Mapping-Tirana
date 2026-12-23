"""Revision round 2: leave-one-area-out with band predictors only (diagnoses MLR extrapolation through
coordinates / antenna height) and correlation between E_total and the corrected E_corr."""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from common import BANDS, DATA, RESULTS, load_dataset, metrics

d = load_dataset(); y = d.E_total.values
e = pd.read_csv(DATA / "point_spectral_summary.csv")
rows = []
for cols, name in ((BANDS, "7 bands"), (BANDS + ["Distance_to_nearest_antenna_m"], "7 bands + distance")):
    for mk, mn in ((LinearRegression, "MLR"),
                   (lambda: RandomForestRegressor(n_estimators=500, min_samples_leaf=2, random_state=42, n_jobs=-1), "RF")):
        oof = np.zeros(len(y))
        for s in ("MKA", "KT"):
            te = (d.Square == s).values
            oof[te] = mk().fit(d.loc[~te, cols].values, y[~te]).predict(d.loc[te, cols].values)
        rows.append(dict(Predictors=name, Model=mn, **metrics(y, oof)))
r = pd.DataFrame(rows); r.to_csv(RESULTS / "loao_band_only.csv", index=False, float_format="%.3f"); print(r.round(3))
print("r(E_total, E_corr) =", round(np.corrcoef(y, e.E_corr)[0, 1], 4))
