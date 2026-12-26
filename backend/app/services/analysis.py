"""Precomputed raster clipping, MMU change detection, caching, and hectare stats."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from pyproj import Transformer
from rasterio.features import geometry_mask
from rasterio.windows import Window, from_bounds
from shapely.geometry import shape
from shapely.ops import transform as shapely_transform

from backend.app.core.config import Settings
from ml.config import ProjectConfig, load_config
from ml.metrics import apply_mmu_filter

DISCLAIMER_TEXT = (
    "LandShift reports visible land cover change only. It never claims legal "
    "ownership, property boundaries, land title, or encroachment."
)

ATTRIBUTIONS = [
    "Contains modified Copernicus Sentinel data [2019-2026].",
    "© ESA WorldCover project 2020-2021 / Contains modified Copernicus Sentinel data.",
    "Dynamic World (Google / World Resources Institute / National Geographic Society, CC-BY-4.0).",
]


def load_freeze_manifest(settings: Settings) -> dict[str, Any]:
    path = settings.artifacts_dir / "freeze_manifest.json"
    if not path.exists():
        raise FileNotFoundError(
            f"Frozen model manifest not found at {path}. Complete Phase 3 before running the API."
        )
    return json.loads(path.read_text(encoding="utf-8"))


def load_precompute_manifest(settings: Settings) -> dict[str, Any]:
    path = settings.data_dir / "manifest.json"
    if not path.exists():
        raise FileNotFoundError(f"Precompute manifest not found at {path}.")
    return json.loads(path.read_text(encoding="utf-8"))


def _read_window(path: Path, window: Window) -> tuple[np.ndarray, rasterio.Affine]:
    with rasterio.open(path) as src:
        data = src.read(window=window)
        tr = src.window_transform(window)
    return data, tr


def compute_job_analysis(
    cache_key: str,
    geometry_geojson: dict[str, Any],
    year_a: int,
    year_b: int,
    confidence_threshold: float,
    min_change_patch_ha: float,
    settings: Settings,
    pcfg: ProjectConfig | None = None,
    progress_cb=None,
) -> tuple[dict[str, Any], Path]:
    """Clip precomputed rasters to polygon, run MMU change detection, cache NPZ & return stats."""
    if pcfg is None:
        pcfg = load_config(settings.config_dir)
    freeze = load_freeze_manifest(settings)
    pre_manifest = load_precompute_manifest(settings)
    season = freeze["season"]
    classes = freeze["classes"]
    class_keys = [c["key"] for c in classes]
    k = len(classes)

    job_dir = settings.cache_dir / cache_key
    job_dir.mkdir(parents=True, exist_ok=True)
    npz_path = job_dir / "layers.npz"
    stats_path = job_dir / "stats.json"

    # Instant disk cache hit
    if npz_path.exists() and stats_path.exists():
        return json.loads(stats_path.read_text(encoding="utf-8")), job_dir

    if progress_cb:
        progress_cb(15, "clipping precomputed rasters")

    geom_wgs = shape(geometry_geojson)
    tr_to_metric = Transformer.from_crs("EPSG:4326", pcfg.aoi.crs_metric, always_xy=True)
    geom_metric = shapely_transform(tr_to_metric.transform, geom_wgs)

    maps_root = settings.maps_dir / "raw_dynamic_world_4class"
    s2_root = settings.data_dir / season

    with rasterio.open(maps_root / str(year_a) / "pred_class.tif") as ref:
        ref_bounds = geom_metric.bounds
        raw_win = from_bounds(*ref_bounds, transform=ref.transform)
        col_off = max(0, int(np.floor(raw_win.col_off)) - 2)
        row_off = max(0, int(np.floor(raw_win.row_off)) - 2)
        col_end = min(ref.width, int(np.ceil(raw_win.col_off + raw_win.width)) + 2)
        row_end = min(ref.height, int(np.ceil(raw_win.row_off + raw_win.height)) + 2)
        win = Window(col_off, row_off, col_end - col_off, row_end - row_off)
        crs_str = str(ref.crs)
        px_size_m = float(abs(ref.transform.a))

    cls_a, win_tr = _read_window(maps_root / str(year_a) / "pred_class.tif", win)
    conf_a, _ = _read_window(maps_root / str(year_a) / "pred_conf.tif", win)
    cls_b, _ = _read_window(maps_root / str(year_b) / "pred_class.tif", win)
    conf_b, _ = _read_window(maps_root / str(year_b) / "pred_conf.tif", win)
    nobs_a, _ = _read_window(s2_root / str(year_a) / "n_obs.tif", win)
    nobs_b, _ = _read_window(s2_root / str(year_b) / "n_obs.tif", win)
    # Prefer slim uint8 s2_rgb.tif (cloud bundle); fall back to 10-band float32 s2_bands.tif
    rgb_a_u8_path = s2_root / str(year_a) / "s2_rgb.tif"
    rgb_b_u8_path = s2_root / str(year_b) / "s2_rgb.tif"
    if rgb_a_u8_path.exists() and rgb_b_u8_path.exists():
        with rasterio.open(rgb_a_u8_path) as s2a:
            rgb_a = s2a.read([1, 2, 3], window=win)
        with rasterio.open(rgb_b_u8_path) as s2b:
            rgb_b = s2b.read([1, 2, 3], window=win)
        rgb_dtype = np.uint8
    else:
        # RGB bands only: B4 (band 3), B3 (band 2), B2 (band 1) in 1-based rasterio order
        with rasterio.open(s2_root / str(year_a) / "s2_bands.tif") as s2a:
            rgb_a = s2a.read([3, 2, 1], window=win)
        with rasterio.open(s2_root / str(year_b) / "s2_bands.tif") as s2b:
            rgb_b = s2b.read([3, 2, 1], window=win)
        rgb_dtype = np.float32

    c_a, cf_a = cls_a[0].astype(np.uint8), conf_a[0].astype(np.float32)
    c_b, cf_b = cls_b[0].astype(np.uint8), conf_b[0].astype(np.float32)
    no_a, no_b = nobs_a[0].astype(np.uint16), nobs_b[0].astype(np.uint16)

    inside = geometry_mask([geom_metric], out_shape=c_a.shape, transform=win_tr, invert=True)
    if not np.any(inside):
        raise ValueError("Selected polygon covers zero raster pixels at 10 m resolution.")

    if progress_cb:
        progress_cb(45, "applying confidence & minimum change patch filter")

    conf_chg = np.minimum(cf_a, cf_b).astype(np.float32)
    mmu = apply_mmu_filter(
        c_a, c_b, conf_chg, no_a, no_b,
        conf_threshold=confidence_threshold,
        min_change_patch_ha=min_change_patch_ha,
        pixel_size_m=int(round(px_size_m)),
        min_clear_obs=settings.min_clear_obs,
        connectivity=int(freeze.get("mmu_connectivity", 8)),
        ignore_value=255,
    )
    status = mmu["status"]  # 0=no_change, 1=kept_change, 2=below_mmu, 3=uncertain, 4=nodata

    if progress_cb:
        progress_cb(75, "computing hectare statistics & caching layers")

    px_ha = (px_size_m * px_size_m) / 10000.0
    total_px = int(inside.sum())
    total_ha = round(total_px * px_ha, 2)

    # Area reconciliation buckets (sum strictly to total_px == 100% of AOI)
    b_no_change = int(np.sum(inside & (status == 0)))
    b_changed = int(np.sum(inside & (status == 1)))
    b_below_mmu = int(np.sum(inside & (status == 2)))
    b_uncertain = int(np.sum(inside & (status == 3)))
    b_nodata = int(np.sum(inside & (status == 4)))

    # Confident transition matrix (status 0 + status 1) in hectares
    # Below-MMU pixels are explicitly excluded from confident gain/loss so they don't inflate noise.
    trans_ha = np.zeros((k, k), dtype=np.float64)
    stable_or_changed = inside & ((status == 0) | (status == 1))
    ys, xs = np.where(stable_or_changed)
    for ca_i, cb_i in zip(c_a[ys, xs], c_b[ys, xs]):
        if ca_i < k and cb_i < k:
            trans_ha[ca_i, cb_i] += px_ha

    # Per-class totals for Year A & Year B (over ALL valid-confident pixels vs full AOI valid)
    per_class = []
    for c in classes:
        cid = c["id"]
        area_a_all = round(float(np.sum(inside & (c_a == cid) & (no_a >= settings.min_clear_obs)) * px_ha), 2)
        area_b_all = round(float(np.sum(inside & (c_b == cid) & (no_b >= settings.min_clear_obs)) * px_ha), 2)
        gained = round(float(np.sum(trans_ha[:, cid]) - trans_ha[cid, cid]), 2)
        lost = round(float(np.sum(trans_ha[cid, :]) - trans_ha[cid, cid]), 2)
        net = round(gained - lost, 2)
        per_class.append(
            {
                "id": cid,
                "key": c["key"],
                "label": c["label"],
                "color": c["color"],
                "year_a_ha": area_a_all,
                "year_b_ha": area_b_all,
                "gained_ha": gained,
                "lost_ha": lost,
                "net_ha": net,
            }
        )

    # Top transitions (confident, post-MMU)
    transitions = []
    for i in range(k):
        for j in range(k):
            if i != j and trans_ha[i, j] > 0:
                transitions.append(
                    {
                        "from_key": classes[i]["key"],
                        "from_label": classes[i]["label"],
                        "to_key": classes[j]["key"],
                        "to_label": classes[j]["label"],
                        "area_ha": round(float(trans_ha[i, j]), 2),
                    }
                )
    transitions.sort(key=lambda t: t["area_ha"], reverse=True)

    # Pull scene metadata for both years
    yr_meta_map = {m["year"]: m for m in pre_manifest.get("yearly_metadata", [])}
    ma, mb = yr_meta_map.get(year_a, {}), yr_meta_map.get(year_b, {})

    # Save compact clipped raster cache for instant tiles & PDF rendering
    np.savez_compressed(
        npz_path,
        rgb_a=rgb_a.astype(rgb_dtype),
        rgb_b=rgb_b.astype(rgb_dtype),
        cls_a=c_a,
        cls_b=c_b,
        conf_chg=conf_chg,
        status=status,
        inside=inside.astype(np.uint8),
        transform=np.array(list(win_tr)[:6], dtype=np.float64),
        crs=np.array([crs_str]),
    )

    stats = {
        "cache_key": cache_key,
        "area_ha": total_ha,
        "pixel_size_m": int(round(px_size_m)),
        "total_pixels": total_px,
        "year_a": year_a,
        "year_b": year_b,
        "season": season,
        "model_version": freeze["model_version"],
        "scheme": freeze["scheme"],
        "confidence_threshold": confidence_threshold,
        "min_change_patch_ha": min_change_patch_ha,
        "mmu_connectivity": int(freeze.get("mmu_connectivity", 8)),
        "reconciliation": {
            "no_change_ha": round(b_no_change * px_ha, 2),
            "changed_confident_ha": round(b_changed * px_ha, 2),
            "below_mmu_ha": round(b_below_mmu * px_ha, 2),
            "uncertain_ha": round(b_uncertain * px_ha, 2),
            "nodata_ha": round(b_nodata * px_ha, 2),
            "total_ha": total_ha,
            "changed_confident_pct": round(100.0 * b_changed / max(1, total_px), 2),
            "uncertain_pct": round(100.0 * b_uncertain / max(1, total_px), 2),
            "below_mmu_pct": round(100.0 * b_below_mmu / max(1, total_px), 2),
            "nodata_pct": round(100.0 * b_nodata / max(1, total_px), 2),
        },
        "per_class": per_class,
        "transition_matrix_ha": [[round(float(v), 2) for v in row] for row in trans_ha],
        "class_keys": class_keys,
        "top_transitions": transitions,
        "imagery_meta": {
            "year_a": {
                "date_start": ma.get("date_start"),
                "date_end": ma.get("date_end"),
                "s2_scene_count": ma.get("s2_scene_count"),
                "dw_scene_count": ma.get("dw_scene_count"),
                "n_obs_median": ma.get("n_obs_median"),
                "n_obs_min": ma.get("n_obs_min"),
            },
            "year_b": {
                "date_start": mb.get("date_start"),
                "date_end": mb.get("date_end"),
                "s2_scene_count": mb.get("s2_scene_count"),
                "dw_scene_count": mb.get("dw_scene_count"),
                "n_obs_median": mb.get("n_obs_median"),
                "n_obs_min": mb.get("n_obs_min"),
            },
        },
        "metrics_label": freeze["metrics_label"],
        "validation_summary": freeze["validation_summary"],
        "known_limitations": freeze["known_limitations"],
        "attributions": ATTRIBUTIONS,
        "disclaimer": DISCLAIMER_TEXT,
    }
    stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats, job_dir
