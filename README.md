# WaPOR Downscaling to 100 m — Tunisia (S3 OLCI + MERIT)

End‑to‑end pipeline to export decadal **predictor stacks** from Google Earth Engine (GEE) and train a **RandomForest** downscaler that maps WaPOR **L1 AETI (300 m)** to **L2 AETI (100 m)** over **Tunisia**.

**Predictors**
- Sentinel‑3 **OLCI** (radiance bands `Oa06, Oa08, Oa11, Oa12, Oa17`) + `NDVI_olci`
- WaPOR **L1 AETI** decadal mean (`ETa300m`) — coarse ET predictor
- **MERIT DEM** + `Slope`, `Aspect`
- ESA **WorldCover v200** (`LC`) — categorical (one‑hot at model time)
- **CHIRPS** decadal precipitation **lag** (`CHIRPS10d_lag`)
- **ERA5‑Land** 2 m temperature mean (`ERA5_T2M_C`)

**Label**
- WaPOR **L2 AETI** decadal mean (`ETa100m`, mm/day).

---

## 1) Setup

```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Earth Engine auth (service account)
Set `EE_SERVICE_ACCOUNT_FILE` to your JSON key path (or pass `--service-account-file` CLI arg).

```bash
export EE_SERVICE_ACCOUNT_FILE="/path/to/key.json"
# Windows PowerShell:
# $env:EE_SERVICE_ACCOUNT_FILE="C:\path\to\key.json"
```

---

## 2) Export predictor stacks from GEE

Writes GeoTIFFs to `data/wapor_100m_local/TUNISIA` as `Tunisia_<YYYY-MM-DD>_stack_100m.tif`.

```bash
python src/export_tunisia_stacks.py   --out-base data/wapor_100m_local   --train-start 2018-01-01 --train-end 2020-01-01   --test-start  2022-01-01 --test-end  2022-12-11   --chirps-lag 1   --region-name Tunisia   --limit-train 0   --limit-test 0
```

Notes:
- OLCI is cast to **float** per‑image to avoid band type heterogeneity errors.
- LC keeps default (nearest) resampling; all continuous rasters use bilinear.
- CHIRPS uses a **lagged dekad** with a one‑dekad fallback.

---

## 3) Train RF and predict on test stacks

```bash
python src/rf_downscale.py train   --data-dir data/wapor_100m_local/TUNISIA   --train-start 2018-01-01 --train-end 2020-01-01   --test-start  2022-01-01 --test-end  2022-12-31   --score r2 --per-file-samples 2500 --n-iter 35 --cv-splits 5   --one-hot-lc   --out-dir data/wapor_100m_local/TUNISIA/outputs_rf100
```

This will:
- run forward feature selection + hyperparameter search,
- save `rf_downscale_100m.joblib` and `rf_downscale_100m_meta.json`,
- predict per test stack (full raster) → `preds/*.tif`,
- write quick PNG comparisons in `viz/`,
- write a CSV of **per‑date** spatial metrics (r, RMSE, MAE).

### Optional: temporal correlation across the domain

```bash
python src/rf_downscale.py eval-temporal   --pred-dir data/wapor_100m_local/TUNISIA/outputs_rf100/preds   --out data/wapor_100m_local/TUNISIA/outputs_rf100/temporal_r.json   --min-T 4 --save-r-map data/wapor_100m_local/TUNISIA/outputs_rf100/viz/temporal_r_map.tif
```

---

## 4) Repo layout

```
wapor-downscale-100m-tunisia/
├─ src/
│  ├─ export_tunisia_stacks.py   # GEE export via geedim
│  └─ rf_downscale.py            # Train / Predict / Eval
├─ notebooks/
│  └─ wapor_downscale_tunisia_100.ipynb   # your uploaded notebook (for reference)
├─ data/                          # outputs land here (ignored by git)
├─ requirements.txt
├─ README.md
├─ LICENSE
└─ .gitignore
```

---

## 5) Tips

- If you see `homogeneous image collection` errors, you’re likely missing the OLCI float cast — this repo already includes the fix.
- You can change the Tunisia rectangle in `export_tunisia_stacks.py` if needed.
- To make sampling **deterministic per file**, search for `deterministic_choice` in `rf_downscale.py` (commented snippet).

Happy downscaling 🚀
