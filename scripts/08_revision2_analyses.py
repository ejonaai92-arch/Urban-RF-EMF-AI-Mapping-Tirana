"""Revision round 2 (Reviewer 1): predictor-target relationship, grouped / spatially blocked /
leave-one-area-out / leave-one-day-out validation, hotspot-threshold sensitivity, and sampling density
per 500 m x 500 m UTM grid cell (records vs unique locations vs measurement days/campaigns).
Run from the repository root: python scripts/08_revision2_analyses.py"""
import warnings
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupKFold, KFold
from common import BANDS, DATA, FEAT, RESULTS, SP, load_dataset, metrics

warnings.filterwarnings("ignore")
d = load_dataset()
meta = pd.read_csv(DATA / "point_metadata.csv")[["Point_ID", "Location_type"]]
d = d.merge(meta, on="Point_ID", how="left")
spec = pd.read_csv(DATA / "point_spectral_summary.csv")[["Point_ID", "E_corr"]]
d = d.merge(spec, on="Point_ID", how="left")
sp = pd.read_csv(DATA / "spectra_Eact_531bins.csv"); assert (sp.Point_ID.values == d.Point_ID.values).all()
F = sp.columns[1:].astype(float).values; P = sp.iloc[:, 1:].values ** 2
y = d.E_total.values
lines = []
def log(s=""):
    print(s); lines.append(s)

# ---------------------------------------------------------------- 1. location groups
for r in (3, 10):
    lab = np.empty(len(d), dtype=object)
    for sq in ("MKA", "KT"):
        m = (d.Square == sq).values
        lab[m] = [f"{sq}_{c}" for c in fcluster(linkage(d.loc[m, ["X", "Y"]].values, "complete"), r, "distance")]
    d[f"Loc{r}"] = lab
g10 = d.groupby("Loc10")
log(f"Location groups: {d.Loc3.nunique()} at 3 m tolerance, {d.Loc10.nunique()} at 10 m (complete linkage within square); "
    f"10-m groups visited on >1 day: {(g10.Date.nunique() > 1).sum()} ({g10.size()[g10.Date.nunique() > 1].sum()} records); "
    f"records per 10-m group: median {g10.size().median():.0f}, max {g10.size().max()}")

# ---------------------------------------------------------------- 2. sampling density per 500 m cell
d["cell"] = [f"E{int(x // 500) * 500}_N{int(yv // 500) * 500}" for x, yv in zip(d.X, d.Y)]
cells = d.groupby(["Square", "cell"]).agg(Records=("Point_ID", "size"), Unique_loc_3m=("Loc3", "nunique"),
                                         Location_groups_10m=("Loc10", "nunique"), Measurement_days=("Date", "nunique")).reset_index()
cells["Campaigns"] = 1
cells["Records_per_km2"] = cells.Records / 0.25
cells["Unique_loc_3m_per_km2"] = cells.Unique_loc_3m / 0.25
cells.to_csv(RESULTS / "sampling_density_500m_cells.csv", index=False, float_format="%.1f")
log("\nSampling density per 500 m x 500 m UTM 34N cell (origin at multiples of 500 m):\n" + cells.to_string(index=False))
tot = d.groupby("Square").agg(Records=("Point_ID", "size"), Unique_loc_3m=("Loc3", "nunique"), Groups10=("Loc10", "nunique"),
                              Days=("Date", "nunique"), Cells=("cell", "nunique"))
log(tot.to_string())

# ---------------------------------------------------------------- 3. predictor-target relationship
r7 = np.sqrt((d[BANDS] ** 2).sum(axis=1)).values
share7 = (r7 / y) ** 2
inb = np.zeros_like(F, bool)
for lo, hi in ((700, 790), (790, 860), (880, 960), (1710, 1880), (1920, 2170), (2500, 2690), (3300, 3800)):
    inb |= (F >= lo) & (F <= hi)
wifi = ((F >= 2400) & (F <= 2490)) | ((F >= 5150) & (F <= 5880))
other = ~inb & ~wifi
# noise floor as in script 11
quiet = ((F >= 1000) & (F <= 1400)) | ((F >= 2200) & (F <= 2380)) | ((F >= 2720) & (F <= 3280)) | ((F >= 3820) & (F <= 4900)) | (F >= 5900)
c = np.polyfit(np.log10(F[quiet]), np.log10(np.median(P[:, quiet], 0)), 1); N = 10 ** np.polyval(c, np.log10(F))
Ptot = P.sum(1)
rest = np.sqrt(np.clip(y ** 2 - r7 ** 2, 0, None))
d["E_rest"] = rest
log("\nPredictor-target relationship")
log(f"  bins: {inb.sum()} inside the seven band windows, {wifi.sum()} Wi-Fi (2.4/5 GHz), {other.sum()} other; total {len(F)}")
log(f"  share of E_total^2 inside the seven bands: median {np.median(share7):.3f} (range {share7.min():.3f}-{share7.max():.3f})")
log(f"  share in Wi-Fi bins: median {np.median(P[:, wifi].sum(1) / Ptot):.3f}; other bins: median {np.median(P[:, other].sum(1) / Ptot):.3f}")
log(f"  noise floor summed over all 531 bins: {N.sum():.2f} (V/m)^2 = {np.sqrt(N.sum()):.2f} V/m; noise share of E_total^2 median {np.median(N.sum() / Ptot):.3f}")
log(f"  noise floor summed over non-band bins: {N[~inb].sum():.2f} (V/m)^2; share of out-of-band power that is noise floor: median {np.median(N[~inb].sum() / P[:, ~inb].sum(1)):.3f}")
log(f"  out-of-band remainder E_rest = sqrt(E_total^2 - RSS7^2): mean {rest.mean():.2f} V/m, SD {rest.std():.2f}, CV {rest.std()/rest.mean():.2f}; "
    f"RSS7: mean {r7.mean():.2f}, SD {r7.std():.2f}, CV {r7.std()/r7.mean():.2f}")
log(f"  Pearson r(RSS7, E_total) = {np.corrcoef(r7, y)[0,1]:.3f}; r(E_rest, E_total) = {np.corrcoef(rest, y)[0,1]:.3f}; r(E_corr, E_total) = {np.corrcoef(d.E_corr, y)[0,1]:.3f}")
vy = np.var(y ** 2); log(f"  variance decomposition of E_total^2: var(RSS7^2)/var = {np.var(r7**2)/vy:.3f}, var(E_rest^2)/var = {np.var(rest**2)/vy:.3f}, "
                         f"2cov/var = {2*np.cov(r7**2, rest**2, ddof=0)[0,1]/vy:.3f}")
d["RSS7"] = r7

# ---------------------------------------------------------------- 4. validation protocols
def rf():
    return RandomForestRegressor(n_estimators=500, min_samples_leaf=2, max_depth=None, random_state=42, n_jobs=-1)

MODELS = {
    "RF (11 predictors)": (FEAT, rf),
    "MLR (11 predictors)": (FEAT, LinearRegression),
    "RF spatial-only (4)": (SP, rf),
    "RSS7 linear rescaling (1)": (["RSS7"], LinearRegression),
}

def splits(protocol, rep):
    n = len(d)
    if protocol == "Random 10-fold":
        return list(KFold(10, shuffle=True, random_state=rep).split(np.arange(n)))
    if protocol == "Grouped 10-fold (10-m location groups)":
        return list(GroupKFold(10, shuffle=True, random_state=rep).split(np.arange(n), groups=d.Loc10.values))
    if protocol.startswith("Spatially blocked"):
        b = 50 if "50" in protocol else 100
        off = np.random.default_rng(rep).uniform(0, b, 2)
        blk = [f"{s}_{int((x + off[0]) // b)}_{int((yy + off[1]) // b)}" for s, x, yy in zip(d.Square, d.X, d.Y)]
        return list(GroupKFold(10, shuffle=True, random_state=rep).split(np.arange(n), groups=blk))
    if protocol == "Leave-one-area-out":
        return [(np.where(d.Square != s)[0], np.where(d.Square == s)[0]) for s in ("MKA", "KT")]
    if protocol == "Leave-one-day-out":
        return [(np.where(d.Date != t)[0], np.where(d.Date == t)[0]) for t in sorted(d.Date.unique())]

PROTOCOLS = {"Random 10-fold": 5, "Grouped 10-fold (10-m location groups)": 5, "Spatially blocked 10-fold (50 m blocks)": 5,
             "Spatially blocked 10-fold (100 m blocks)": 5, "Leave-one-day-out": 1, "Leave-one-area-out": 1}
TARGETS = {"E_total": y, "E_corr": d.E_corr.values, "E_rest": rest}
EXTRA_TARGET_PROTOCOLS = {"Random 10-fold", "Spatially blocked 10-fold (50 m blocks)", "Leave-one-area-out"}
rows, loao_rows, oof_store = [], [], {}
for prot, nrep in PROTOCOLS.items():
    for tname, tv in TARGETS.items():
        if tname != "E_total" and prot not in EXTRA_TARGET_PROTOCOLS:
            continue
        for mname, (cols, mk) in MODELS.items():
            if tname != "E_total" and mname.startswith("RSS7"):
                continue
            if tname != "E_total" and "spatial" in mname:
                continue
            reps = []
            for rep in range(nrep):
                oof = np.full(len(d), np.nan)
                for tr, te in splits(prot, rep):
                    oof[te] = mk().fit(d.loc[tr, cols].values, tv[tr]).predict(d.loc[te, cols].values)
                reps.append(metrics(tv, oof))
                if tname == "E_total" and rep == 0:
                    oof_store[(prot, mname)] = oof
                if prot == "Leave-one-area-out":
                    for s in ("MKA", "KT"):
                        m = (d.Square == s).values
                        loao_rows.append(dict(Target=tname, Model=mname, Test_area=s, Train_area="KT" if s == "MKA" else "MKA",
                                              **metrics(tv[m], oof[m])))
            R = pd.DataFrame(reps)
            rows.append(dict(Target=tname, Protocol=prot, Model=mname, Repeats=nrep,
                             R2=R.R2.mean(), R2_sd=R.R2.std(ddof=0), MAE=R.MAE.mean(), RMSE=R.RMSE.mean(), Bias=R.Bias.mean()))
            print(rows[-1])
V = pd.DataFrame(rows); V.to_csv(RESULTS / "table6_spatial_validation.csv", index=False, float_format="%.3f")
L = pd.DataFrame(loao_rows); L.to_csv(RESULTS / "leave_one_area_out_by_area.csv", index=False, float_format="%.3f")
log("\nValidation protocols (pooled out-of-fold metrics, mean over repeats):\n" + V.round(3).to_string(index=False))
log("\nLeave-one-area-out, by test area:\n" + L.round(3).to_string(index=False))
# blocks per protocol (repeat 0) for reporting
for prot in ("Spatially blocked 10-fold (50 m blocks)", "Spatially blocked 10-fold (100 m blocks)"):
    b = 50 if "50" in prot else 100
    nb = len({f"{s}_{int(x // b)}_{int(yy // b)}" for s, x, yy in zip(d.Square, d.X, d.Y)})
    log(f"  {prot}: {nb} non-empty blocks (zero offset)")

# ---------------------------------------------------------------- 5. hotspot threshold sensitivity
def agree(true, pred, q):
    out = {}
    for s in ("KT", "MKA"):
        m = (d.Square == s).values
        mt, pt = true[m] >= np.percentile(true[m], q), pred[m] >= np.percentile(pred[m], q)
        tp, fp, fn = (mt & pt).sum(), (~mt & pt).sum(), (mt & ~pt).sum()
        k, n = mt.sum(), m.sum()
        etp = k * pt.sum() / n
        out[s] = (tp, fp, fn, tp / (tp + fp + fn), etp / (k + pt.sum() - etp))
    return out
# OOF kriging-only predictions (LOOCV, OK spherical) as a purely spatial comparator
from pykrige.ok import OrdinaryKriging
ok_pred = np.zeros(len(d)); rng = np.random.default_rng(0)
for s in ("KT", "MKA"):
    idx = np.where(d.Square == s)[0]
    X = d.X.values[idx] + rng.normal(0, .05, len(idx)); Y = d.Y.values[idx] + rng.normal(0, .05, len(idx)); z = y[idx]
    for j in range(len(idx)):
        m = np.arange(len(idx)) != j
        ok_pred[idx[j]] = OrdinaryKriging(X[m], Y[m], z[m], variogram_model="spherical", nlags=10).execute("points", [X[j]], [Y[j]])[0][0]
oof_ref = pd.read_csv(RESULTS / "oof_predictions_hotspots.csv").E_total_RF_OOF.values
comps = {"RF, random 10-fold OOF (as Table 4)": oof_ref,
         "RF, spatially blocked 50 m OOF": oof_store[("Spatially blocked 10-fold (50 m blocks)", "RF (11 predictors)")],
         "RF, grouped 10-m OOF": oof_store[("Grouped 10-fold (10-m location groups)", "RF (11 predictors)")],
         "MLR, spatially blocked 50 m OOF": oof_store[("Spatially blocked 10-fold (50 m blocks)", "MLR (11 predictors)")],
         "Ordinary kriging LOOCV (coordinates only)": ok_pred}
hs = []
for name, pr in comps.items():
    for q in (80, 85, 90):
        for s, (tp, fp, fn, j, j0) in agree(y, pr, q).items():
            hs.append(dict(Predictor=name, Percentile=q, Area=s, n_hot=tp + fn, TP=tp, FP=fp, FN=fn, Jaccard=j, Jaccard_chance=j0))
H = pd.DataFrame(hs); H.to_csv(RESULTS / "hotspot_threshold_sensitivity.csv", index=False, float_format="%.3f")
log("\nHotspot agreement vs threshold:\n" + H.round(3).to_string(index=False))
(RESULTS / "revision2_summary.txt").write_text("\n".join(lines) + "\n")
