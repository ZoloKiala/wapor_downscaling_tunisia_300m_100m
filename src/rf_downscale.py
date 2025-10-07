# -*- coding: utf-8 -*-
"""
RandomForest downscaling model @100 m for Tunisia stacks.
Subcommands:
  - train         : train RF with forward selection + CV; predict on test; write metrics
  - eval-temporal : compute temporal correlation (Fisher z-mean) across domain from pred/label files
"""

import os, re, json, glob, argparse, datetime as dt
import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window
from joblib import dump, load
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import RandomizedSearchCV, GroupKFold
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error, make_scorer

# ------------- Feature config -------------
RAW_BANDS = [
    "Oa06_radiance","Oa08_radiance","Oa11_radiance","Oa12_radiance","Oa17_radiance",
    "NDVI_olci","ETa300m","MERIT","Slope","Aspect","LC","CHIRPS10d_lag","ERA5_T2M_C"
]
DERIVED = {
    "NDVI_olci": ("Oa17_radiance","Oa08_radiance"),
}
SEASONAL = ["DAY_SIN","DAY_COS"]
LABEL_NAME = "LABEL"

# ------------- Utils -------------
def parse_date_from_filename(fp):
    base = os.path.basename(fp)
    m = re.search(r"_(\d{4}-\d{2}-\d{2})_stack(?:_100m)?\.tif$", base)
    if not m: return None, None
    ds = m.group(1)
    y, mth, d = map(int, ds.split("-"))
    doy = (dt.date(y, mth, d) - dt.date(y, 1, 1)).days + 1
    return ds, doy

def in_range(date_str, start, end, inclusive_end=False):
    if date_str is None: return False
    d  = dt.date.fromisoformat(date_str)
    ds = dt.date.fromisoformat(start)
    de = dt.date.fromisoformat(end)
    return (ds <= d <= de) if inclusive_end else (ds <= d < de)

def band_map(ds):
    desc = list(ds.descriptions or [])
    bm = {}
    for i in range(ds.count):
        name = desc[i] if i < len(desc) and desc[i] else None
        if name: bm[name] = i
    return bm

def read_label_band(ds, bm=None):
    bm = bm or band_map(ds)
    for cand in ("ETa100m","ETa20","ETa20m","AETI20","L3","b1","LABEL","label"):
        if cand in bm:
            return ds.read(bm[cand]+1).astype(np.float32)
    return ds.read(ds.count).astype(np.float32)

def list_stacks_by_split(data_dir, train_start, train_end, test_start, test_end):
    files = sorted(glob.glob(os.path.join(data_dir, "*_stack*.tif")))
    train, test = [], []
    for fp in files:
        ds, _ = parse_date_from_filename(fp)
        if in_range(ds, train_start, train_end, inclusive_end=False):
            train.append(fp)
        elif in_range(ds, test_start, test_end, inclusive_end=True):
            test.append(fp)
    print(f"Found stacks — train: {len(train)} | test: {len(test)}")
    return train, test

def compute_derived_from_arrays(arrs):
    out = {}
    eps = 1e-6
    has = arrs.keys()
    if "NDVI_olci" not in has and all(b in has for b in DERIVED["NDVI_olci"]):
        n, r = arrs["Oa17_radiance"], arrs["Oa08_radiance"]
        out["NDVI_olci"] = (n - r) / (n + r + eps)
    if "NDVI_olci" in arrs and "NDVI_olci" not in out:
        out["NDVI_olci"] = arrs["NDVI_olci"]
    return out

def _scorer(name):
    return make_scorer(r2_score) if name == "r2" else make_scorer(mean_absolute_error, greater_is_better=False)

def discover_lc_categories(train_files, max_files=5, cap_unique=20):
    cats = set()
    for fp in train_files[:max_files]:
        with rasterio.open(fp) as ds:
            bm = band_map(ds)
            if "LC" not in bm: continue
            a = ds.read(bm["LC"]+1)
        vals = np.unique(a[np.isfinite(a)])
        vals = vals[(vals >= 0)]
        if vals.size:
            cats.update(np.unique(vals.astype(np.int32)).tolist())
    return sorted(list(cats))[:cap_unique]

def expand_features_with_lc(base_features, lc_values, do_one_hot=True):
    if (not do_one_hot) or (not lc_values):
        return base_features[:]
    expanded = []
    for f in base_features:
        if f == "LC":
            for v in lc_values:
                expanded.append(f"LC_{v}")
        else:
            expanded.append(f)
    return expanded

# ------------- Sampling & matrices -------------
def sample_from_stack(path, feature_names, n=2000, lc_values=None):
    with rasterio.open(path) as ds:
        bm = band_map(ds)
        H, W = ds.height, ds.width
        label = read_label_band(ds, bm)
        nodata = ds.nodata
        mask = np.isfinite(label)
        if nodata is not None and np.isfinite(nodata):
            mask &= (label != nodata)

        need_raw = set()
        for f in feature_names:
            if f.startswith("LC_"):
                need_raw.add("LC")
                continue
            if f in RAW_BANDS and f not in ("LC", LABEL_NAME):
                need_raw.add(f)
            elif f in DERIVED:
                need_raw.update(DERIVED[f])
            elif f in ("DAY_SIN","DAY_COS"):
                pass
            elif f == "LC":
                need_raw.add("LC")

        arrs = {}
        for name in need_raw:
            if name in bm:
                arrs[name] = ds.read(bm[name]+1).astype(np.float32)

    derived = compute_derived_from_arrays(arrs)
    _, doy = parse_date_from_filename(path) or (None, None)
    day_sin = np.sin(2*np.pi*doy/365.0).astype(np.float32) if doy else None
    day_cos = np.cos(2*np.pi*doy/365.0).astype(np.float32) if doy else None

    for f in feature_names:
        if f.startswith("LC_"):
            if "LC" not in arrs: 
                return None, None
            mask &= np.isfinite(arrs["LC"])
        elif f in RAW_BANDS and f not in ("LC", LABEL_NAME):
            a = arrs.get(f, None)
            if a is None: return None, None
            mask &= np.isfinite(a)
            if nodata is not None and np.isfinite(nodata): mask &= (a != nodata)
        elif f in DERIVED or f == "NDVI_olci":
            a = derived.get(f, arrs.get(f, None))
            if a is None: return None, None
            mask &= np.isfinite(a)
        elif f in ("DAY_SIN","DAY_COS"):
            pass

    ys, xs = np.where(mask)
    if ys.size == 0:
        return None, None
    take = min(n, ys.size)
    sel = np.random.choice(ys.size, size=take, replace=False)
    ys, xs = ys[sel], xs[sel]

    cols = []
    for f in feature_names:
        if f.startswith("LC_"):
            code = int(f.split("_",1)[1])
            lc = arrs["LC"][ys, xs].astype(np.int32)
            cols.append((lc == code).astype(np.float32))
        elif f in RAW_BANDS and f not in ("LC", LABEL_NAME):
            cols.append(arrs[f][ys, xs])
        elif f in DERIVED or f == "NDVI_olci":
            cols.append((derived.get(f, arrs.get(f)))[ys, xs])
        elif f == "DAY_SIN":
            cols.append(np.full_like(ys, day_sin if day_sin is not None else 0.0, dtype=np.float32))
        elif f == "DAY_COS":
            cols.append(np.full_like(ys, day_cos if day_cos is not None else 1.0, dtype=np.float32))

    X = np.stack(cols, axis=1).astype(np.float32)
    y = label[ys, xs].astype(np.float32)
    return X, y

def build_training_matrix(train_files, feature_names, per_file_samples=2000, lc_values=None):
    Xs, ys, groups = [], [], []
    for gi, fp in enumerate(train_files):
        Xi, yi = sample_from_stack(fp, feature_names, n=per_file_samples, lc_values=lc_values)
        if Xi is None:
            print(f"skip (features unavailable or no valid pixels): {os.path.basename(fp)}")
            continue
        Xs.append(Xi); ys.append(yi); groups.append(np.full(len(yi), gi, dtype=np.int32))
    if not Xs:
        raise RuntimeError(f"No samples for features {feature_names}.")
    X = np.vstack(Xs); y = np.concatenate(ys); groups = np.concatenate(groups)
    print(f"Matrix for {feature_names}: X={X.shape}, files={len(np.unique(groups))}")
    return X, y, groups

# ------------- Tuning & selection -------------
def _score_wrapper(name):
    return make_scorer(r2_score) if name == "r2" else make_scorer(mean_absolute_error, greater_is_better=False)

def tune_rf_on_subset(train_files, feature_names, per_file_samples=2000,
                      n_iter=35, cv_splits=5, score="r2",
                      random_state=7, n_jobs=-1, lc_values=None):
    X, y, groups = build_training_matrix(train_files, feature_names, per_file_samples, lc_values)
    n_feats = X.shape[1]
    uniq_groups = len(np.unique(groups))
    splits = max(2, min(cv_splits, uniq_groups))
    if splits < 2:
        raise RuntimeError("Not enough distinct files/groups for CV.")

    param_distributions = {
        "n_estimators": np.arange(300, 1201, 100),
        "max_depth": [None] + list(np.arange(8, 41, 4)),
        "min_samples_split": np.arange(2, 11),
        "min_samples_leaf": np.arange(1, 9),
        "max_features": ["sqrt","log2"] + list(range(2, min(n_feats, 8)+1)) + list(np.linspace(0.5,1.0,6)),
        "bootstrap": [True],
        "max_samples": list(np.linspace(0.5, 1.0, 6)),
    }
    base = RandomForestRegressor(n_jobs=n_jobs, random_state=random_state)
    cv = GroupKFold(n_splits=splits)
    search = RandomizedSearchCV(
        estimator=base,
        param_distributions=param_distributions,
        n_iter=n_iter,
        scoring=_score_wrapper(score),
        cv=cv,
        random_state=random_state,
        verbose=2,
        n_jobs=n_jobs,
        refit=True
    )
    search.fit(X, y, groups=groups)
    return search.best_estimator_, float(search.best_score_), search.best_params_

def forward_feature_selection(train_files, available_features, lc_values=None,
                              score="r2", improve_tol=1e-4, per_file_samples=2000,
                              n_iter=35, cv_splits=5, random_state=7, n_jobs=-1):
    current = []
    remaining = [f for f in available_features if f != LABEL_NAME]
    best_model, best_score, best_params = None, -np.inf if score=="r2" else +np.inf, None
    log = []; step = 0
    while remaining:
        step += 1
        print(f"\nStep {step}: current={current or '∅'}; trying additions among {len(remaining)} features")
        candidates = []
        for f in remaining:
            subset = current + [f]
            try:
                model, s, params = tune_rf_on_subset(
                    train_files, subset, per_file_samples=per_file_samples,
                    n_iter=n_iter, cv_splits=cv_splits, score=score,
                    random_state=random_state, n_jobs=n_jobs, lc_values=lc_values
                )
                candidates.append((s, f, subset, model, params))
                print(f"  +{f}: {score}={s:.4f}")
            except RuntimeError as e:
                print(f"  +{f}: skipped ({e})")
                continue
        if not candidates:
            break
        s_best, f_best, subset_best, model_best, params_best = max(candidates, key=lambda t: t[0])
        improve = s_best - (best_score if best_model is not None else -np.inf)
        log.append({"features": subset_best, "score": float(s_best), "params": params_best, "step": step})
        if (best_model is None) or (improve > improve_tol):
            print(f"  ✓ accept +{f_best}: new best {score}={s_best:.4f}")
            current = subset_best
            remaining.remove(f_best)
            best_model, best_score, best_params = model_best, float(s_best), params_best
        else:
            print(f"  × stop (no improvement > {improve_tol})")
            break
    return {"best_features": current, "best_score": best_score, "best_model": best_model,
            "best_params": best_params, "log": log}

# ------------- Prediction & metrics -------------
def predict_stack_blockwise(fp_in, rf, feature_names, fp_out, chunk=1024, nodata=-9999.0):
    with rasterio.open(fp_in) as src:
        bm = band_map(src)
        H, W = src.height, src.width
        prof = src.profile.copy()
        out_prof = prof.copy()
        out_prof.update(count=1, dtype="float32", nodata=nodata, compress="deflate", predictor=3, tiled=True)

        _, doy = parse_date_from_filename(fp_in) or (None, None)
        day_sin = np.sin(2*np.pi*doy/365.0).astype(np.float32) if doy else 0.0
        day_cos = np.cos(2*np.pi*doy/365.0).astype(np.float32) if doy else 1.0

        with rasterio.open(fp_out, "w", **out_prof) as dst:
            for y0 in range(0, H, chunk):
                for x0 in range(0, W, chunk):
                    h0 = min(chunk, H - y0); w0 = min(chunk, W - x0)

                    needed_raw = set()
                    for f in feature_names:
                        if f.startswith("LC_"):
                            needed_raw.add("LC")
                        elif f in RAW_BANDS and f not in ("LC", LABEL_NAME):
                            needed_raw.add(f)
                        elif f in DERIVED:
                            needed_raw.update(DERIVED[f])

                    raw = {}
                    for name in needed_raw:
                        if name not in bm: continue
                        raw[name] = src.read(bm[name]+1, window=Window(x0, y0, w0, h0)).astype(np.float32)
                    if not raw:
                        dst.write(np.full((h0,w0), nodata, np.float32), 1, window=Window(x0, y0, w0, h0))
                        continue

                    derived = compute_derived_from_arrays(raw)

                    feats = []
                    for f in feature_names:
                        if f.startswith("LC_"):
                            code = int(f.split("_",1)[1])
                            a = raw.get("LC", None)
                            if a is None: feats=None; break
                            feats.append((a.astype(np.int32) == code).astype(np.float32))
                        elif f in RAW_BANDS and f not in ("LC", LABEL_NAME):
                            a = raw.get(f, None)
                            if a is None: feats=None; break
                            feats.append(a)
                        elif f in DERIVED or f == "NDVI_olci":
                            a = derived.get(f, raw.get(f, None))
                            if a is None: feats=None; break
                            feats.append(a)
                        elif f == "DAY_SIN":
                            feats.append(np.full((h0,w0), day_sin, dtype=np.float32))
                        elif f == "DAY_COS":
                            feats.append(np.full((h0,w0), day_cos, dtype=np.float32))
                    if feats is None:
                        dst.write(np.full((h0,w0), nodata, np.float32), 1, window=Window(x0, y0, w0, h0))
                        continue

                    block = np.stack(feats, axis=0)
                    X = np.moveaxis(block, 0, -1).reshape(-1, len(feature_names))
                    valid = np.isfinite(X).all(axis=1)
                    pred = np.full((X.shape[0],), np.nan, np.float32)
                    if valid.any():
                        pred[valid] = rf.predict(X[valid])
                    pred = pred.reshape(h0, w0)
                    dst.write(pred, 1, window=Window(x0, y0, w0, h0))
    print("Wrote prediction:", fp_out)

def per_date_spatial_metrics(pred_tif, stack_tif):
    with rasterio.open(pred_tif) as dp, rasterio.open(stack_tif) as ds:
        p = dp.read(1).astype(np.float64)
        bm = band_map(ds)
        lab = read_label_band(ds, bm).astype(np.float64)
        ndp, nds = dp.nodata, ds.nodata
    valid = np.isfinite(p) & np.isfinite(lab)
    if ndp is not None: valid &= (p != ndp)
    if nds is not None: valid &= (lab != nds)
    if not valid.any():
        return np.nan, np.nan, np.nan
    x = p[valid]; y = lab[valid]
    # Pearson r
    xmu, ymu = x.mean(), y.mean()
    xm, ym = x - xmu, y - ymu
    den = np.sqrt((xm*xm).sum() * (ym*ym).sum())
    r = (xm*ym).sum() / den if den > 0 else np.nan
    rmse = np.sqrt(mean_squared_error(y, x))
    mae  = mean_absolute_error(y, x)
    return float(r), float(rmse), float(mae)

def temporal_corr_average(pred_files, label_files, min_T=4, save_r_map=None):
    def _date_from_name(fp):
        m = re.search(r"_(\d{4}-\d{2}-\d{2})_stack(?:_100m)?\.tif$", os.path.basename(fp))
        return m.group(1) if m else None
    pdict = { _date_from_name(f): f for f in pred_files }
    ldict = { _date_from_name(f): f for f in label_files }
    dates = sorted(set(pdict) & set(ldict))
    if len(dates) < min_T:
        raise ValueError("Not enough overlapping dates between pred/label.")

    P, TGT = [], []
    ref_prof = None
    for d in dates:
        with rasterio.open(pdict[d]) as dp, rasterio.open(ldict[d]) as dl:
            p = dp.read(1).astype(np.float32); t = dl.read(1).astype(np.float32)
            if ref_prof is None: ref_prof = dp.profile
            mask = np.isfinite(p) & np.isfinite(t)
            if dp.nodata is not None: mask &= (p != dp.nodata)
            if dl.nodata is not None: mask &= (t != dl.nodata)
            p[~mask] = np.nan; t[~mask] = np.nan
            P.append(p); TGT.append(t)
    P   = np.stack(P, axis=0)
    TGT = np.stack(TGT, axis=0)

    valid_T = np.sum(np.isfinite(P) & np.isfinite(TGT), axis=0)
    ok = valid_T >= min_T

    Pm = np.nanmean(P, axis=0); Tm = np.nanmean(TGT, axis=0)
    Pzc = P - Pm; Tzc = TGT - Tm
    num = np.nansum(Pzc*Tzc, axis=0)
    den = np.sqrt(np.nansum(Pzc*Pzc, axis=0) * np.nansum(Tzc*Tzc, axis=0))
    rmap = np.full(Pm.shape, np.nan, np.float32)
    with np.errstate(invalid="ignore", divide="ignore"):
        rmap[den > 0] = (num/den)[den > 0]
    rmap[~ok] = np.nan

    vals = rmap[np.isfinite(rmap)]
    if vals.size == 0:
        return np.nan, np.nan, 0
    zmean = np.nanmean(np.arctanh(np.clip(vals, -0.999999, 0.999999)))
    r_bar = float(np.tanh(zmean))
    med_r = float(np.nanmedian(vals))

    if save_r_map:
        prof = ref_prof.copy()
        prof.update(count=1, dtype="float32", nodata=np.nan)
        with rasterio.open(save_r_map, "w", **prof) as dst:
            dst.write(rmap.astype(np.float32), 1)
    return r_bar, med_r, int(vals.size)

# ------------- CLI -------------
def main():
    ap = argparse.ArgumentParser(description="RandomForest downscaling @100 m for Tunisia")
    sub = ap.add_subparsers(dest="cmd", required=True)

    ap_train = sub.add_parser("train", help="Train RF and predict on test")
    ap_train.add_argument("--data-dir", type=str, required=True)
    ap_train.add_argument("--train-start", type=str, required=True)
    ap_train.add_argument("--train-end",   type=str, required=True)
    ap_train.add_argument("--test-start",  type=str, required=True)
    ap_train.add_argument("--test-end",    type=str, required=True)
    ap_train.add_argument("--out-dir",     type=str, required=True)
    ap_train.add_argument("--score", type=str, default="r2", choices=["r2","neg_mae"])
    ap_train.add_argument("--per-file-samples", type=int, default=2500)
    ap_train.add_argument("--n-iter", type=int, default=35)
    ap_train.add_argument("--cv-splits", type=int, default=5)
    ap_train.add_argument("--n-jobs", type=int, default=-1)
    ap_train.add_argument("--random-state", type=int, default=7)
    ap_train.add_argument("--one-hot-lc", action="store_true")

    ap_temporal = sub.add_parser("eval-temporal", help="Temporal correlation across domain")
    ap_temporal.add_argument("--pred-dir", type=str, required=True)
    ap_temporal.add_argument("--out", type=str, required=True)
    ap_temporal.add_argument("--min-T", type=int, default=4)
    ap_temporal.add_argument("--save-r-map", type=str, default=None)

    args = ap.parse_args()

    if args.cmd == "train":
        os.makedirs(args.out_dir, exist_ok=True)
        pred_dir = os.path.join(args.out_dir, "preds")
        viz_dir  = os.path.join(args.out_dir, "viz")
        os.makedirs(pred_dir, exist_ok=True)
        os.makedirs(viz_dir, exist_ok=True)

        # split
        train_files, test_files = list_stacks_by_split(args.data_dir, args.train_start, args.train_end, args.test_start, args.test_end)
        if not train_files:
            raise SystemExit("No training stacks in the given window.")

        # discover LC categories
        lc_values = discover_lc_categories(train_files) if args.one_hot_lc else []
        print("LC categories (train):", lc_values)

        # candidate pool
        with rasterio.open(train_files[0]) as ds0:
            bm0 = band_map(ds0)
            base_pool = []
            for b in RAW_BANDS:
                if b == "LC":
                    if "LC" in bm0: base_pool.append("LC")
                elif b in bm0:
                    base_pool.append(b)
        derivable = []
        if ("NDVI_olci" in base_pool) or all(r in base_pool for r in ("Oa17_radiance","Oa08_radiance")):
            derivable.append("NDVI_olci")
        pool_base = sorted(set(base_pool))
        for d in derivable:
            if d not in pool_base: pool_base.append(d)
        pool_base += SEASONAL
        available_features = expand_features_with_lc(pool_base, lc_values, do_one_hot=args.one_hot_lc)
        print("Initial candidate features:", available_features)

        sel = forward_feature_selection(
            train_files, available_features, lc_values=lc_values, score=args.score,
            improve_tol=1e-4, per_file_samples=args.per_file_samples,
            n_iter=args.n_iter, cv_splits=args.cv_splits, random_state=args.random_state, n_jobs=args.n_jobs
        )
        best_feats, best_score, rf_best, best_params = sel["best_features"], sel["best_score"], sel["best_model"], sel["best_params"]
        print("\n=== BEST SUBSET ===")
        print("Features:", best_feats)
        print(f"CV {args.score}: {best_score:.4f}")
        print("Params:", best_params)

        model_path = os.path.join(args.out_dir, "rf_downscale_100m.joblib")
        dump(rf_best, model_path)
        meta = {
            "selected_features": best_feats,
            "cv_score_name": args.score,
            "cv_score": best_score,
            "rf_params": best_params,
            "lc_values": lc_values,
            "dates": {"train":[args.train_start,args.train_end], "test":[args.test_start,args.test_end]},
            "per_file_samples": args.per_file_samples
        }
        with open(os.path.join(args.out_dir, "rf_downscale_100m_meta.json"), "w") as f:
            json.dump(meta, f, indent=2)
        print("Saved:", model_path)

        # Feature importance
        fi = pd.DataFrame({"feature": best_feats, "importance": rf_best.feature_importances_}).sort_values("importance", ascending=False)
        fi.to_csv(os.path.join(args.out_dir, "feature_importance.csv"), index=False)
        plt.figure(figsize=(7,4))
        plt.barh(fi["feature"], fi["importance"]); plt.gca().invert_yaxis()
        plt.xlabel("Importance"); plt.title("RF Feature Importance (selected subset)")
        plt.tight_layout(); plt.savefig(os.path.join(args.out_dir, "feature_importance.png"), dpi=150); plt.close()

        # Predict on test & compute metrics
        rows = []
        for fp in test_files:
            date_str, _ = parse_date_from_filename(fp)
            tag = date_str or os.path.splitext(os.path.basename(fp))[0]
            pred_fp = os.path.join(pred_dir, f"Tunisia_pred_{tag}_100m.tif")
            predict_stack_blockwise(fp, rf_best, best_feats, pred_fp, chunk=1024, nodata=-9999.0)
            # metrics (spatial per-date)
            r, rmse, mae = per_date_spatial_metrics(pred_fp, fp)
            rows.append({"date": tag, "r": r, "rmse_mm_day": rmse, "mae_mm_day": mae, "pred": pred_fp, "stack": fp})
        if rows:
            pd.DataFrame(rows).to_csv(os.path.join(args.out_dir, "spatial_metrics_per_date.csv"), index=False)
            print("Wrote metrics CSV.")

    elif args.cmd == "eval-temporal":
        pred_files = sorted(glob.glob(os.path.join(args.pred_dir, "Tunisia_pred_*_100m.tif")))
        # Assume label stacks located next to predictions by replacing prefix
        label_files = []
        for pf in pred_files:
            base = os.path.basename(pf)
            m = re.search(r"Tunisia_pred_(\d{4}-\d{2}-\d{2})_100m\.tif$", base)
            if not m: continue
            date = m.group(1)
            # expected stack file name
            stack = os.path.join(os.path.dirname(os.path.dirname(args.pred_dir)), f"Tunisia_{date}_stack_100m.tif")
            if os.path.exists(stack):
                label_files.append(stack)
        r_bar, med_r, npx = temporal_corr_average(pred_files, label_files, min_T=args.min_T, save_r_map=args.save_r_map)
        out = {"temporal_r_fisher_mean": r_bar, "temporal_r_median": med_r, "pixels_used": int(npx)}
        with open(args.out, "w") as f: json.dump(out, f, indent=2)
        print("Saved temporal metrics to", args.out)

if __name__ == "__main__":
    main()
