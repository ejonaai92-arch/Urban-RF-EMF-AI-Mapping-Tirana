#!/usr/bin/env bash
# Reproduces all results and revised figures (v1.2.0). Run from the repository root: bash run_all.sh
set -euo pipefail
python scripts/00_base_stations.py
if [ -d data/raw_spectra ]; then
  python scripts/10_load_spectra.py      # raw Narda exports -> data/spectra_Eact_531bins.csv
else
  echo "data/raw_spectra not found: using the archived data/spectra_Eact_531bins.csv"
fi
python scripts/11_spectral_analysis.py   # corrected levels, uplink share, ICNIRP ratios
python scripts/12_point_metadata.py      # field sheets -> location type, session times
python scripts/01_validation.py          # Table 2, Table 5, bootstrap CIs (~5 min)
python scripts/02_oof_hotspots.py        # OOF predictions, Table 4
python scripts/03_interpolation_loocv.py # Table 3, variograms
python scripts/04_learning_curves.py     # Fig. 12 data
python scripts/05_daytype.py             # weekday/weekend analyses
python scripts/06_sampling_geometry.py   # spacing and density
python scripts/07_kriging_sd.py          # kriging standard deviation range
python scripts/08_revision2_analyses.py  # v1.2: Table 6, target decomposition, hotspot thresholds, 500 m cells (~10 min)
python scripts/09_loao_band_only.py      # v1.2: leave-one-area-out with band predictors only
python scripts/13_noise_fit_sensitivity.py # v1.2: noise-fit range sensitivity, r(E_corr, E_total), unique locations/ha
python scripts/20_figures.py             # Figs. 1, 3, 9-12
python scripts/21_figures_6_8.py         # Figs. 6-8 (single split)
