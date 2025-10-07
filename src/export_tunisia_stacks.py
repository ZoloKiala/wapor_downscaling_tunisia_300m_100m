# -*- coding: utf-8 -*-
"""
Export decadal predictor stacks for Tunisia at 100 m:
- S3 OLCI radiance bands + NDVI_olci
- WaPOR L1 AETI (ETa300m)
- MERIT DEM + Slope + Aspect
- ESA WorldCover (LC)
- CHIRPS decadal precipitation lag (CHIRPS10d_lag)
- ERA5-Land 2m temperature mean (ERA5_T2M_C)
Label (optional): WaPOR L2 AETI (ETa100m)

Outputs GeoTIFFs named: <region>_<YYYY-MM-DD>_stack_100m.tif
"""

import os
import argparse
import ee
import geedim  # noqa: F401

# -------- AUTH --------
def init_ee(service_account_file: str | None):
    if service_account_file is None:
        service_account_file = os.getenv("EE_SERVICE_ACCOUNT_FILE")
    if service_account_file:
        from google.oauth2 import service_account
        SCOPES = ["https://www.googleapis.com/auth/earthengine"]
        credentials = service_account.Credentials.from_service_account_file(service_account_file, scopes=SCOPES)
        ee.Initialize(credentials)
    else:
        ee.Authenticate()
        ee.Initialize()

# -------- CONSTANTS --------
OLCI = ee.ImageCollection("COPERNICUS/S3/OLCI")
L1_AETI_D = ee.ImageCollection("FAO/WAPOR/3/L1_AETI_D")
L2_AETI_D = ee.ImageCollection("FAO/WAPOR/3/L2_AETI_D")
DEM_MERIT = ee.Image("MERIT/DEM/v1_0_3").select("dem").rename("MERIT")
LANDCOVER = (
    ee.ImageCollection("ESA/WorldCover/v200")
      .filterDate("2021-01-01", "2022-01-01").first()
      .select("Map").rename("LC")
)
ERA5L  = ee.ImageCollection("ECMWF/ERA5_LAND/HOURLY")
CHIRPS = ee.ImageCollection("UCSB-CHG/CHIRPS/DAILY")

OLCI_BANDS = [
    "Oa06_radiance","Oa08_radiance","Oa11_radiance","Oa12_radiance","Oa17_radiance"
]

TUNISIA_RECT = ee.Geometry.Rectangle(
    [7.9599609, 34.3398438, 11.3906250, 37.3906250], proj="EPSG:4326", geodesic=False
)

def end_of_dekad_from_label_start(date):
    d = ee.Number(ee.Date(date).get("day"))
    is_third = d.gte(21)
    return ee.Date(ee.Algorithms.If(is_third, ee.Date(date).advance(1, "month"), ee.Date(date).advance(10, "day")))

def s3_olci_dekad_safe(start, end, region):
    """Median OLCI composite over the dekad with per-image float cast (homogeneous)."""
    coll0 = OLCI.filterBounds(region).filterDate(start, end)
    def _prepare(img):
        return img.select(OLCI_BANDS).toFloat()
    coll = coll0.map(_prepare)
    composed = ee.Image(ee.Algorithms.If(
        coll.size().gt(0),
        coll.median(),
        ee.Image.constant([0]*len(OLCI_BANDS)).rename(OLCI_BANDS).updateMask(ee.Image(0))
    ))
    return composed.resample("bilinear")

def l1_dekad_safe(start, end, region):
    coll = L1_AETI_D.filterBounds(region).filterDate(start, end)
    img  = coll.mean().select([0]).rename("ETa300m")
    img  = ee.Image(ee.Algorithms.If(coll.size().gt(0), img, ee.Image(0).rename("ETa300m").updateMask(ee.Image(0))))
    return img.resample("bilinear")

def chirps_sum_dekad_lag(start, end, region, lag_dekads=1):
    def window_sum(k):
        lag_start = ee.Date(start).advance(-10*k, "day")
        lag_end   = ee.Date(end).advance(-10*k, "day")
        coll = CHIRPS.filterBounds(region).filterDate(lag_start, lag_end).select("precipitation")
        return coll.size(), coll.sum().rename("CHIRPS10d_lag")
    size1, img1 = window_sum(lag_dekads)
    size2, img2 = window_sum(lag_dekads + 1)
    fallback = ee.Image(0).rename("CHIRPS10d_lag").updateMask(ee.Image(0))
    return ee.Image(ee.Algorithms.If(size1.gt(0), img1, ee.Algorithms.If(size2.gt(0), img2, fallback))).resample("bilinear")

def era5_t2m_mean_dekad(start, end, region):
    coll = ERA5L.filterBounds(region).filterDate(start, end).select("temperature_2m")
    imgK = ee.Image(ee.Algorithms.If(coll.size().gt(0), coll.mean(), ee.Image(0).rename("temperature_2m").updateMask(ee.Image(0))))
    t2mC = imgK.subtract(273.15).rename("ERA5_T2M_C")
    return t2mC.resample("bilinear")

def build_stack_for_label(label_img, region_fc, include_label=True, chirps_lag=1):
    lbl   = ee.Image(label_img).select([0]).rename("ETa100m")
    start = ee.Date(lbl.get("system:time_start"))
    end   = end_of_dekad_from_label_start(start)
    region = region_fc.geometry()

    olci  = s3_olci_dekad_safe(start, end, region)
    ndvi  = olci.normalizedDifference(["Oa17_radiance","Oa08_radiance"]).rename("NDVI_olci").resample("bilinear")
    l1    = l1_dekad_safe(start, end, region)
    prcp  = chirps_sum_dekad_lag(start, end, region, lag_dekads=chirps_lag)
    t2m   = era5_t2m_mean_dekad(start, end, region)

    slope = ee.Terrain.slope(DEM_MERIT).rename("Slope")
    aspect= ee.Terrain.aspect(DEM_MERIT).rename("Aspect")

    stack = (olci.addBands([ndvi, l1, DEM_MERIT, slope, aspect, LANDCOVER, prcp, t2m])
               .select(["Oa06_radiance","Oa08_radiance","Oa11_radiance","Oa12_radiance","Oa17_radiance",
                        "NDVI_olci","ETa300m","MERIT","Slope","Aspect","LC","CHIRPS10d_lag","ERA5_T2M_C"]))
    if include_label:
        stack = stack.addBands(lbl)
    return stack.toFloat(), start

def export_ic_locally_geedim(label_ic, region_fc, region_name, out_dir, include_label=True,
                             scale=100, dtype="float32", overwrite=False, limit=None, chirps_lag=1):
    ic = label_ic.sort("system:time_start")
    n  = ic.size().getInfo()
    if limit is not None and limit > 0: n = min(n, int(limit))
    lst = ic.toList(n)
    region = region_fc.geometry()
    print(f"Exporting {n} dekads → {out_dir} (scale={scale} m)")

    for i in range(n):
        lbl_img  = ee.Image(lst.get(i))
        stack, start = build_stack_for_label(lbl_img, region_fc, include_label=include_label, chirps_lag=chirps_lag)
        date_str = start.format("YYYY-MM-dd").getInfo()
        filename = f"{region_name}_{date_str}_stack_100m.tif"
        fpath    = os.path.join(out_dir, filename)

        if (not overwrite) and os.path.exists(fpath):
            print("• exists, skip:", filename); continue

        prep = stack.gd.prepareForExport(region=region, scale=scale, dtype=dtype)
        try:
            prep.gd.toGeoTIFF(fpath)
            print("✓ downloaded:", filename)
        except Exception as e:
            print("× failed:", filename, "→", e)

def main():
    ap = argparse.ArgumentParser(description="Export Tunisia predictor stacks at 100 m via geedim.")
    ap.add_argument("--service-account-file", type=str, default=None, help="Path to EE service account JSON (or set EE_SERVICE_ACCOUNT_FILE).")
    ap.add_argument("--out-base", type=str, default="data/wapor_100m_local", help="Base output directory.")
    ap.add_argument("--region-name", type=str, default="Tunisia", help="Region name prefix for filenames.")
    ap.add_argument("--train-start", type=str, required=True)
    ap.add_argument("--train-end",   type=str, required=True)
    ap.add_argument("--test-start",  type=str, required=True)
    ap.add_argument("--test-end",    type=str, required=True)
    ap.add_argument("--chirps-lag",  type=int, default=1, help="CHIRPS lag in dekads (10-day blocks).")
    ap.add_argument("--limit-train", type=int, default=0, help="Limit number of train dekads (0 = all).")
    ap.add_argument("--limit-test",  type=int, default=0, help="Limit number of test dekads (0 = all).")
    args = ap.parse_args()

    init_ee(args.service_account_file)

    out_base = os.path.abspath(args.out_base)
    out_tun  = os.path.join(out_base, "TUNISIA")
    os.makedirs(out_tun, exist_ok=True)

    BAIXO  = ee.FeatureCollection([ee.Feature(TUNISIA_RECT)])
    LAMEGO = BAIXO

    L2_TUN_TRAIN = L2_AETI_D.filterBounds(BAIXO ).filterDate(args.train_start, args.train_end)
    L2_TUN_TEST  = L2_AETI_D.filterBounds(LAMEGO).filterDate(args.test_start , args.test_end)

    print("Labels (L2 100 m) — train:", L2_TUN_TRAIN.size().getInfo(), "| test:", L2_TUN_TEST.size().getInfo())

    export_ic_locally_geedim(L2_TUN_TRAIN, BAIXO , args.region_name, out_tun, include_label=True,
                             scale=100, dtype="float32", overwrite=False, limit=(args.limit_train or None),
                             chirps_lag=args.chirps_lag)
    export_ic_locally_geedim(L2_TUN_TEST , LAMEGO, args.region_name, out_tun, include_label=True,
                             scale=100, dtype="float32", overwrite=False, limit=(args.limit_test or None),
                             chirps_lag=args.chirps_lag)

if __name__ == "__main__":
    main()
