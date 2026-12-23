# Release v1.2.0

Accompanies the second revision of the manuscript *Random Forest Prediction of Urban Radiofrequency Electromagnetic Field Exposure from Multiband Field Measurements in Tirana* (Discover Applied Sciences), in response to Reviewer 1.

## Added
- `scripts/08_revision2_analyses.py`: location groups (3 m and 10 m), sampling density per 500 m × 500 m UTM 34N cell (records, unique locations, 10 m groups, measurement days, campaigns), decomposition of the target into the seven-band RSS and the out-of-band remainder, grouped / spatially blocked (50 m, 100 m) / leave-one-day-out / leave-one-area-out validation of Random Forest, MLR, spatial-only Random Forest and the band-RSS rescaling (Table 6), models with `E_corr` and `E_rest` as target, and hotspot-threshold sensitivity (P80/P85/P90) including a kriging-only comparator.
- `scripts/09_loao_band_only.py`: leave-one-area-out with band predictors only (diagnoses the MLR extrapolation through coordinates and antenna height).
- `scripts/13_noise_fit_sensitivity.py`: sensitivity of `E_corr` to the highest noise-fit range (5.90–6.00 GHz vs 5.90–5.94 GHz vs omitted), r(`E_corr`, `E_total`) to four decimals, and unique locations per hectare.
- `results/`: `table6_spatial_validation.csv`, `leave_one_area_out_by_area.csv`, `loao_band_only.csv`, `hotspot_threshold_sensitivity.csv`, `sampling_density_500m_cells.csv`, `revision2_summary.txt`, `noise_fit_sensitivity.csv`, `noise_fit_sensitivity.txt`.

## Fixed
- `run_all.sh` restored at the repository root (it had been removed together with duplicate files) and extended with scripts 08, 09 and 13; script 10 runs only if `data/raw_spectra/` is present.
- Field sheets moved from `data/data/field_sheets/` to `data/field_sheets/`, the path read by `12_point_metadata.py`.
- `README.md`: states that the raw Narda exports (`data/raw_spectra/`) are distributed only in the Zenodo archive and are not needed to reproduce the results; lists `docs/`.
- `docs/FILE_MANIFEST.txt` and `docs/SHA256_CHECKSUMS.json` updated to release v1.2.0 (new scripts and results added, checksums of changed files recomputed; the field sheets are listed under `data/field_sheets/`).

## Unchanged
- All data files and the scripts and results of v1.1.0.

## Verifying the files
```bash
python - <<'PY'
import hashlib, json, pathlib
c = json.load(open("docs/SHA256_CHECKSUMS.json"))
bad = [p for p, h in c.items() if pathlib.Path(p).exists() and hashlib.sha256(open(p, "rb").read()).hexdigest() != h]
absent = [p for p in c if not pathlib.Path(p).exists()]
print("mismatches:", bad); print("absent (raw spectra are in the Zenodo archive only):", len(absent))
PY
```
