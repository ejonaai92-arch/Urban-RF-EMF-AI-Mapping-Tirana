"""Revision round 2 (Reviewer 1, comment 3): sensitivity of the noise- and RBW-corrected field E_corr
(Section 2.2) to the highest noise-fit range (5.90-6.00 GHz), which overlaps the lower edge of the
European 6 GHz Wi-Fi band (5.945-6.425 GHz). Also reports r(E_corr, E_total) to four decimals and the
per-area density of unique measurement locations (Section 2.1).
Outputs: results/noise_fit_sensitivity.csv and results/noise_fit_sensitivity.txt"""
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial import ConvexHull
from common import DATA, RESULTS, load_dataset

d = load_dataset()
sp = pd.read_csv(DATA / "spectra_Eact_531bins.csv"); assert (sp.Point_ID.values == d.Point_ID.values).all()
F = sp.columns[1:].astype(float).values; P = sp.iloc[:, 1:].values ** 2
y = d.E_total.values
BASE = ((F >= 1000) & (F <= 1400)) | ((F >= 2200) & (F <= 2380)) | ((F >= 2720) & (F <= 3280)) | ((F >= 3820) & (F <= 4900))
VARIANTS = {"5.90-6.00 GHz (as in script 11)": BASE | (F >= 5900),
            "5.90-5.94 GHz": BASE | ((F >= 5900) & (F <= 5940)),
            "highest range omitted": BASE}


def e_corr(quiet):
    c = np.polyfit(np.log10(F[quiet]), np.log10(np.median(P[:, quiet], 0)), 1)
    N = 10 ** np.polyval(c, np.log10(F))
    return np.sqrt(0.5 * np.clip(P - N, 0, None).sum(1)), N


ref, _ = e_corr(VARIANTS["5.90-6.00 GHz (as in script 11)"])
rows = []
for name, q in VARIANTS.items():
    e, N = e_corr(q)
    rows.append(dict(Noise_fit_ranges=name, Fit_bins=int(q.sum()),
                     Noise_700MHz_Vm=N[0] ** .5, Noise_6GHz_Vm=N[-1] ** .5,
                     E_corr_mean=e.mean(), E_corr_mean_MKA=e[(d.Square == "MKA").values].mean(),
                     E_corr_mean_KT=e[(d.Square == "KT").values].mean(),
                     Diff_mean_vs_ref=e.mean() - ref.mean(), Diff_mean_pct=100 * (e.mean() / ref.mean() - 1),
                     Max_abs_diff_point=np.abs(e - ref).max(), r_with_E_total=np.corrcoef(e, y)[0, 1]))
T = pd.DataFrame(rows)
T.to_csv(RESULTS / "noise_fit_sensitivity.csv", index=False, float_format="%.4f")

lines = ["Noise-fit range sensitivity of E_corr (Section 2.2)", T.round(4).to_string(index=False), ""]
summ = pd.read_csv(DATA / "point_spectral_summary.csv")
lines.append(f"r(E_corr, E_total) with E_corr from point_spectral_summary.csv: {np.corrcoef(summ.E_corr, y)[0, 1]:.4f}")

# unique locations (records within 3 m merged) per hectare of the convex hull (Section 2.1)
lines.append("\nDensity per surveyed area (convex hull of the points):")
for sq in ("MKA", "KT"):
    g = d[d.Square == sq]
    xy = g[["X", "Y"]].values
    n_unique = len(np.unique(fcluster(linkage(xy, "complete"), 3, "distance")))
    ha = ConvexHull(xy).volume / 1e4
    lines.append(f"  {sq}: hull {ha:.2f} ha; {len(g)} records = {len(g)/ha:.1f} records/ha; "
                 f"{n_unique} unique locations (3 m) = {n_unique/ha:.1f} unique locations/ha")
(RESULTS / "noise_fit_sensitivity.txt").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
