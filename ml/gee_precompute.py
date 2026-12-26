"""Offline Google Earth Engine precomputation pipeline for LandShift (v1).

Downloads cloud-masked seasonal Sentinel-2 SR Harmonized composites, clear-observation
counts (n_obs), raw Dynamic World seasonal probabilities, and ESA WorldCover v100/v200
anchor maps for the configured Greater Noida AOI in EPSG:32643.

Run offline ONLY during Phase 2; the runtime FastAPI app never calls GEE.

Usage:
    python -m ml.gee_precompute --check-auth
    python -m ml.gee_precompute --years 2019 2020 2021 2022 2023 2024 2025 2026
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import io
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from ml.config import REPO_ROOT, ProjectConfig, load_config
from ml.features import (
    DW_PROB_BANDS,
    SPECTRAL_BANDS,
    aggregate_dynamic_world_probs,
    build_anchor_weak_labels,
    remap_worldcover,
)
from ml.split import (
    generate_blocks,
    rasterize_split_with_buffer,
    save_split_manifest,
    summarize_split_counts,
)


def _load_env_file(env_path: Path | None = None) -> None:
    """Load KEY=VALUE pairs from .env without overriding existing environment variables."""
    path = env_path or (REPO_ROOT / ".env")
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def init_earth_engine() -> str:
    """Initialize Earth Engine from environment variables (.env loaded) or cached OAuth credentials."""
    _load_env_file()
    try:
        import ee
    except ImportError as exc:
        raise SystemExit(
            "earthengine-api is not installed. Install ml/requirements.txt in a Python 3.11-3.13 venv."
        ) from exc

    project = os.environ.get("GEE_PROJECT") or os.environ.get("GOOGLE_CLOUD_PROJECT") or os.environ.get("EE_PROJECT")
    sa_key = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS")

    if not project:
        raise SystemExit(
            "GEE_PROJECT is not set. Set GEE_PROJECT=<your-gcp-project-id> in your shell or .env file "
            "(with Earth Engine API enabled) before running ml.gee_precompute."
        )

    if sa_key:
        key_path = Path(sa_key)
        if not key_path.exists():
            raise SystemExit(f"GOOGLE_APPLICATION_CREDENTIALS file not found: {key_path}")
        creds = ee.ServiceAccountCredentials(email=None, key_file=str(key_path))
        ee.Initialize(credentials=creds, project=project)
    else:
        try:
            ee.Initialize(project=project)
        except Exception as exc:
            raise SystemExit(
                f"Failed to initialize Earth Engine for project '{project}': {exc}\n"
                "Run `earthengine authenticate` or set GOOGLE_APPLICATION_CREDENTIALS."
            ) from exc
    return project


def get_aoi_bounds_metric(cfg: ProjectConfig) -> tuple[float, float, float, float]:
    """Compute pixel-aligned metric bounding box (xmin, ymin, xmax, ymax) in crs_metric."""
    from pyproj import Transformer

    b = cfg.aoi.bbox_wgs84
    tr = Transformer.from_crs("EPSG:4326", cfg.aoi.crs_metric, always_xy=True)
    corners = [
        (b["west"], b["south"]),
        (b["east"], b["south"]),
        (b["east"], b["north"]),
        (b["west"], b["north"]),
    ]
    xs, ys = zip(*(tr.transform(lon, lat) for lon, lat in corners))
    px = cfg.aoi.pixel_size_m
    xmin = float(np.floor(min(xs) / px) * px)
    ymin = float(np.floor(min(ys) / px) * px)
    xmax = float(np.ceil(max(xs) / px) * px)
    ymax = float(np.ceil(max(ys) / px) * px)
    return (xmin, ymin, xmax, ymax)


def _compute_pixels_tiled(
    image: Any,
    band_names: list[str],
    bounds_metric: tuple[float, float, float, float],
    crs: str,
    pixel_size_m: int,
    tile_size_px: int = 512,
    dtype: np.dtype = np.float32,
    max_retries: int = 4,
    max_workers: int = 3,
    label: str = "layer",
) -> np.ndarray:
    """Download an Earth Engine image in compressed tiled GEO_TIFF chunks via computePixels."""
    import ee
    from rasterio.io import MemoryFile

    xmin, ymin, xmax, ymax = bounds_metric
    width = int(round((xmax - xmin) / pixel_size_m))
    height = int(round((ymax - ymin) / pixel_size_m))
    out = np.zeros((height, width, len(band_names)), dtype=dtype)
    selected = image.select(band_names)

    tiles: list[tuple[int, int, int, int, float, float]] = []
    for row0 in range(0, height, tile_size_px):
        th = min(tile_size_px, height - row0)
        tile_ymax = ymax - row0 * pixel_size_m
        for col0 in range(0, width, tile_size_px):
            tw = min(tile_size_px, width - col0)
            tile_xmin = xmin + col0 * pixel_size_m
            tiles.append((row0, col0, th, tw, tile_xmin, tile_ymax))

    def _fetch_one(tile: tuple[int, int, int, int, float, float]) -> tuple[int, int, int, int, np.ndarray, int]:
        row0, col0, th, tw, tile_xmin, tile_ymax = tile
        request = {
            "expression": selected,
            "fileFormat": "GEO_TIFF",
            "grid": {
                "dimensions": {"width": tw, "height": th},
                "affineTransform": {
                    "scaleX": float(pixel_size_m),
                    "shearX": 0.0,
                    "translateX": float(tile_xmin),
                    "shearY": 0.0,
                    "scaleY": float(-pixel_size_m),
                    "translateY": float(tile_ymax),
                },
                "crsCode": crs,
            },
        }
        raw_bytes: bytes | None = None
        last_err: Exception | None = None
        for attempt in range(max_retries):
            try:
                raw_bytes = ee.data.computePixels(request)
                break
            except Exception as exc:
                last_err = exc
                wait = 2.0 ** (attempt + 1)
                print(f"    [retry {attempt + 1}/{max_retries}] {label} ({row0},{col0}) failed: {exc}; wait {wait:.0f}s")
                time.sleep(wait)
        if raw_bytes is None:
            raise RuntimeError(f"{label} tile ({row0},{col0}) failed after {max_retries} retries: {last_err}")
        with MemoryFile(raw_bytes) as mem:
            with mem.open() as src:
                arr = src.read()  # (C, H, W)
        return row0, col0, th, tw, np.transpose(arr, (1, 2, 0)).astype(dtype), len(raw_bytes)

    t0 = time.time()
    total_bytes = 0
    done = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        for row0, col0, th, tw, tile_arr, nbytes in pool.map(_fetch_one, tiles):
            out[row0 : row0 + th, col0 : col0 + tw, :] = tile_arr
            total_bytes += nbytes
            done += 1
    dt = time.time() - t0
    print(f"    [{label}] {done} tiles, {total_bytes / 1e6:.2f} MB in {dt:.1f}s")
    return out


def _write_geotiff(
    path: Path,
    array_hwc: np.ndarray,
    bounds_metric: tuple[float, float, float, float],
    crs: str,
    pixel_size_m: int,
    nodata: float | int | None = None,
    descriptions: list[str] | None = None,
) -> None:
    """Write a tiled, deflate-compressed GeoTIFF (COG-ready layout)."""
    import rasterio
    from rasterio.transform import from_origin

    path.parent.mkdir(parents=True, exist_ok=True)
    if array_hwc.ndim == 2:
        data = array_hwc[None, :, :]
    else:
        data = np.transpose(array_hwc, (2, 0, 1))
    count, height, width = data.shape
    xmin, _, _, ymax = bounds_metric
    transform = from_origin(xmin, ymax, pixel_size_m, pixel_size_m)

    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=height,
        width=width,
        count=count,
        dtype=data.dtype,
        crs=crs,
        transform=transform,
        nodata=nodata,
        tiled=True,
        blockxsize=256,
        blockysize=256,
        compress="DEFLATE",
        predictor=3 if np.issubdtype(data.dtype, np.floating) else 2,
    ) as dst:
        dst.write(data)
        if descriptions:
            for idx, desc in enumerate(descriptions, start=1):
                dst.set_band_description(idx, desc)


def _save_quicklook(
    out_path: Path,
    bands_hwc: np.ndarray,
    n_obs: np.ndarray,
    dw_class: np.ndarray,
    cfg: ProjectConfig,
    title: str,
) -> None:
    """Save a 3-panel PNG quicklook: True-color RGB, Clear Obs Count, Raw Dynamic World."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    out_path.parent.mkdir(parents=True, exist_ok=True)
    # RGB = B4, B3, B2
    rgb = np.stack([bands_hwc[..., 2], bands_hwc[..., 1], bands_hwc[..., 0]], axis=-1)
    rgb = np.clip(np.nan_to_num(rgb, nan=0.0) / 0.30, 0.0, 1.0)
    rgb = np.power(rgb, 1.0 / 1.15)

    colors = [c.color for c in cfg.classes.classes] + ["#CCCCCC"]
    cmap = ListedColormap(colors)
    dw_plot = np.where(dw_class < cfg.classes.num_classes, dw_class, cfg.classes.num_classes)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5.5), dpi=130)
    axes[0].imshow(rgb)
    axes[0].set_title(f"{title}\nSentinel-2 RGB (B4/B3/B2)")
    axes[0].axis("off")

    im_obs = axes[1].imshow(n_obs, cmap="viridis", vmin=0, vmax=max(8, int(np.percentile(n_obs, 98))))
    axes[1].set_title(f"Clear Obs Count (n_obs)\nmedian={np.median(n_obs):.1f}, min={int(np.min(n_obs))}")
    axes[1].axis("off")
    plt.colorbar(im_obs, ax=axes[1], fraction=0.046, pad=0.03)

    axes[2].imshow(dw_plot, cmap=cmap, vmin=0, vmax=cfg.classes.num_classes)
    axes[2].set_title("Raw Dynamic World (6 classes)")
    axes[2].axis("off")

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def precompute_year(
    year: int,
    season_key: str,
    cfg: ProjectConfig,
    bounds_metric: tuple[float, float, float, float],
    out_dir: Path,
    skip_existing: bool = False,
) -> dict[str, Any]:
    """Fetch and write precomputed rasters for a single year and season."""
    import ee

    season = cfg.seasons.get_season(season_key)
    mask_cfg = cfg.seasons.masking
    start_date = f"{year}-{season.start_mmdd}"
    end_date = f"{year}-{season.end_mmdd}"
    # EE filterDate end is exclusive; include the final calendar day
    end_dt_excl = (
        datetime.strptime(end_date, "%Y-%m-%d").replace(tzinfo=timezone.utc).toordinal() + 1
    )
    end_date_excl = datetime.fromordinal(end_dt_excl).strftime("%Y-%m-%d")

    yr_dir = out_dir / season_key / str(year)
    yr_dir.mkdir(parents=True, exist_ok=True)
    meta_path = yr_dir / "metadata.json"
    if skip_existing and meta_path.exists() and (yr_dir / "s2_bands.tif").exists():
        print(f"[skip] {year} ({season_key}) already exists at {yr_dir}")
        return json.loads(meta_path.read_text(encoding="utf-8"))

    print(f"[fetch] {year} ({season_key}): {start_date} .. {end_date}")
    b = cfg.aoi.bbox_wgs84
    aoi_ee = ee.Geometry.Rectangle([b["west"], b["south"], b["east"], b["north"]])

    s2_raw = (
        ee.ImageCollection(mask_cfg.s2_collection)
        .filterBounds(aoi_ee)
        .filterDate(start_date, end_date_excl)
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", mask_cfg.max_scene_cloud_pct))
    )
    scene_count = int(s2_raw.size().getInfo())
    if scene_count == 0:
        raise RuntimeError(f"Zero Sentinel-2 scenes found for {year} ({start_date}..{end_date}).")

    scene_ids = list(s2_raw.aggregate_array("system:index").getInfo())
    cloud_pcts = list(s2_raw.aggregate_array("CLOUDY_PIXEL_PERCENTAGE").getInfo())
    acq_times = list(s2_raw.aggregate_array("system:time_start").getInfo())
    acq_dates = sorted(
        {datetime.fromtimestamp(t / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d") for t in acq_times}
    )

    cs_plus = ee.ImageCollection(mask_cfg.cs_plus_collection)
    scl_exclude = list(mask_cfg.scl_exclude_classes)
    spectral_bands = list(SPECTRAL_BANDS)

    def _mask_s2(img: Any) -> Any:
        cs_ok = img.select(mask_cfg.cs_band).gte(mask_cfg.cs_clear_threshold)
        scl = img.select("SCL")
        scl_bad = ee.Image(0)
        for cls_code in scl_exclude:
            scl_bad = scl_bad.Or(scl.eq(cls_code))
        clear = cs_ok.And(scl_bad.Not())
        return img.select(spectral_bands).updateMask(clear)

    s2_masked = s2_raw.linkCollection(cs_plus, [mask_cfg.cs_band]).map(_mask_s2)
    # Transfer native integer reflectance DN as int16 (-32768 nodata) for ~5x faster transfer
    s2_median_int16 = s2_masked.median().round().toInt16().unmask(-32768)
    n_obs_img = s2_masked.select("B4").count().toUint16().unmask(0)

    print(f"  S2 scenes={scene_count} (unique dates={len(acq_dates)}, mean cloud={np.mean(cloud_pcts):.1f}%)")
    bands_dn = _compute_pixels_tiled(
        s2_median_int16,
        spectral_bands,
        bounds_metric,
        cfg.aoi.crs_metric,
        cfg.aoi.pixel_size_m,
        tile_size_px=mask_cfg.tile_size_px,
        dtype=np.int16,
        label=f"{year}_s2",
    )
    bands_arr = np.where(bands_dn <= -32760, np.nan, bands_dn.astype(np.float32) * mask_cfg.reflectance_scale)

    n_obs_arr = _compute_pixels_tiled(
        n_obs_img,
        ["B4"],
        bounds_metric,
        cfg.aoi.crs_metric,
        cfg.aoi.pixel_size_m,
        tile_size_px=1024,
        dtype=np.uint16,
        label=f"{year}_nobs",
    )[..., 0]

    # Mask pixels with insufficient clear observations as NaN in spectral composite
    low_obs = n_obs_arr < mask_cfg.min_clear_obs
    bands_arr[low_obs] = np.nan

    # Dynamic World seasonal mean probabilities scaled x10000 as int16 (0.0001 precision)
    dw_col = (
        ee.ImageCollection(mask_cfg.dynamic_world_collection)
        .filterBounds(aoi_ee)
        .filterDate(start_date, end_date_excl)
    )
    dw_scene_count = int(dw_col.size().getInfo())
    dw_mean_int16 = dw_col.select(list(DW_PROB_BANDS)).mean().multiply(10000.0).round().toInt16().unmask(-32768)
    dw_probs_i16 = _compute_pixels_tiled(
        dw_mean_int16,
        list(DW_PROB_BANDS),
        bounds_metric,
        cfg.aoi.crs_metric,
        cfg.aoi.pixel_size_m,
        tile_size_px=mask_cfg.tile_size_px,
        dtype=np.int16,
        label=f"{year}_dw",
    )
    dw_probs_raw = np.where(dw_probs_i16 <= -32760, np.nan, dw_probs_i16.astype(np.float32) / 10000.0)
    dw_probs6, dw_class, dw_conf = aggregate_dynamic_world_probs(dw_probs_raw, cfg.classes)
    dw_class[low_obs] = cfg.classes.ignore_value
    dw_conf[low_obs] = 0.0

    # Write core rasters
    s2_path = yr_dir / "s2_bands.tif"
    nobs_path = yr_dir / "n_obs.tif"
    dw_probs_path = yr_dir / "dw_probs6.tif"
    dw_class_path = yr_dir / "dw_class.tif"
    dw_conf_path = yr_dir / "dw_conf.tif"

    _write_geotiff(
        s2_path, bands_arr, bounds_metric, cfg.aoi.crs_metric, cfg.aoi.pixel_size_m,
        nodata=np.nan, descriptions=spectral_bands,
    )
    _write_geotiff(
        nobs_path, n_obs_arr, bounds_metric, cfg.aoi.crs_metric, cfg.aoi.pixel_size_m,
        nodata=0, descriptions=["clear_obs_count"],
    )
    _write_geotiff(
        dw_probs_path, dw_probs6, bounds_metric, cfg.aoi.crs_metric, cfg.aoi.pixel_size_m,
        nodata=0.0, descriptions=[c.key for c in cfg.classes.classes],
    )
    _write_geotiff(
        dw_class_path, dw_class, bounds_metric, cfg.aoi.crs_metric, cfg.aoi.pixel_size_m,
        nodata=cfg.classes.ignore_value, descriptions=["dw_class_6"],
    )
    _write_geotiff(
        dw_conf_path, dw_conf, bounds_metric, cfg.aoi.crs_metric, cfg.aoi.pixel_size_m,
        nodata=0.0, descriptions=["dw_confidence"],
    )

    # Anchor ESA WorldCover (2020 = v100, 2021 = v200)
    wc_asset = cfg.classes.anchor_worldcover_assets.get(year)
    anchor_stats: dict[str, Any] = {"worldcover_asset": wc_asset}
    if wc_asset:
        print(f"  Fetching anchor WorldCover: {wc_asset}")
        wc_img = ee.ImageCollection(wc_asset).first().select("Map").unmask(0).toUint8()
        wc_raw = _compute_pixels_tiled(
            wc_img,
            ["Map"],
            bounds_metric,
            cfg.aoi.crs_metric,
            cfg.aoi.pixel_size_m,
            tile_size_px=1024,
            dtype=np.uint8,
            label=f"{year}_wc",
        )[..., 0]
        wc_mapped = remap_worldcover(wc_raw, cfg.classes)
        weak_anchor = build_anchor_weak_labels(
            wc_mapped, dw_class, dw_conf, n_obs_arr, cfg.classes, mask_cfg.min_clear_obs
        )
        _write_geotiff(
            yr_dir / "worldcover_6.tif", wc_mapped, bounds_metric, cfg.aoi.crs_metric,
            cfg.aoi.pixel_size_m, nodata=cfg.classes.ignore_value, descriptions=["wc_class_6"],
        )
        _write_geotiff(
            yr_dir / "weak_labels_anchor.tif", weak_anchor, bounds_metric, cfg.aoi.crs_metric,
            cfg.aoi.pixel_size_m, nodata=cfg.classes.ignore_value, descriptions=["weak_anchor_6"],
        )
        anchor_counts = {
            c.key: int(np.sum(weak_anchor == c.id)) for c in cfg.classes.classes
        }
        anchor_stats["weak_label_pixels_by_class"] = anchor_counts
        anchor_stats["weak_label_total_pixels"] = int(sum(anchor_counts.values()))

    # Save quicklook PNG
    ql_path = yr_dir / f"quicklook_{year}.png"
    _save_quicklook(ql_path, bands_arr, n_obs_arr, dw_class, cfg, f"{cfg.aoi.display_name} — {year} ({season.label})")

    meta = {
        "year": year,
        "season": season_key,
        "date_start": start_date,
        "date_end": end_date,
        "crs_metric": cfg.aoi.crs_metric,
        "bounds_metric": list(bounds_metric),
        "pixel_size_m": cfg.aoi.pixel_size_m,
        "shape_hw": [int(n_obs_arr.shape[0]), int(n_obs_arr.shape[1])],
        "s2_collection": mask_cfg.s2_collection,
        "s2_scene_count": scene_count,
        "s2_unique_dates": acq_dates,
        "s2_scene_ids": scene_ids,
        "s2_mean_scene_cloud_pct": round(float(np.mean(cloud_pcts)), 2),
        "dw_scene_count": dw_scene_count,
        "cs_band": mask_cfg.cs_band,
        "cs_clear_threshold": mask_cfg.cs_clear_threshold,
        "scl_exclude_classes": list(mask_cfg.scl_exclude_classes),
        "min_clear_obs": mask_cfg.min_clear_obs,
        "n_obs_min": int(np.min(n_obs_arr)),
        "n_obs_median": float(np.median(n_obs_arr)),
        "n_obs_p95": float(np.percentile(n_obs_arr, 95)),
        "low_obs_pct": round(float(np.mean(low_obs) * 100.0), 3),
        "anchor": anchor_stats,
        "files_sha256": {
            "s2_bands.tif": _sha256(s2_path),
            "n_obs.tif": _sha256(nobs_path),
            "dw_probs6.tif": _sha256(dw_probs_path),
            "dw_class.tif": _sha256(dw_class_path),
            "dw_conf.tif": _sha256(dw_conf_path),
        },
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"  Done {year}: low_obs={meta['low_obs_pct']:.2f}%, n_obs_med={meta['n_obs_median']:.1f}, dw_scenes={dw_scene_count}")
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline GEE precomputation pipeline for LandShift v1")
    parser.add_argument("--check-auth", action="store_true", help="Verify Earth Engine auth and exit")
    parser.add_argument("--years", type=int, nargs="*", help="Years to precompute (default: config/seasons.yaml)")
    parser.add_argument("--season", type=str, default=None, help="Season key (default: config/seasons.yaml)")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "data" / "precomputed")
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()

    cfg = load_config()
    project = init_earth_engine()
    print(f"Earth Engine initialized successfully (project={project}).")
    if args.check_auth:
        return

    season_key = args.season or cfg.seasons.default_season
    years = args.years or list(cfg.seasons.years)
    bounds_metric = get_aoi_bounds_metric(cfg)
    print(f"AOI={cfg.aoi.display_name}, CRS={cfg.aoi.crs_metric}, bounds={bounds_metric}")

    # Generate and lock 3-way geographic split before touching data
    blocks = generate_blocks(
        bounds_metric=bounds_metric,
        block_size_m=cfg.aoi.split.block_size_m,
        ratios=cfg.aoi.split.ratios,
        seed=cfg.aoi.split.seed,
    )
    split_grid = rasterize_split_with_buffer(
        blocks=blocks,
        bounds_metric=bounds_metric,
        pixel_size_m=cfg.aoi.pixel_size_m,
        buffer_m=cfg.aoi.split.buffer_m,
    )
    splits_dir = REPO_ROOT / "data" / "splits"
    split_info = save_split_manifest(
        blocks=blocks,
        out_dir=splits_dir,
        bounds_metric=bounds_metric,
        crs_metric=cfg.aoi.crs_metric,
        pixel_size_m=cfg.aoi.pixel_size_m,
        buffer_m=cfg.aoi.split.buffer_m,
        block_size_m=cfg.aoi.split.block_size_m,
        seed=cfg.aoi.split.seed,
    )
    _write_geotiff(
        splits_dir / "split_grid.tif",
        split_grid,
        bounds_metric,
        cfg.aoi.crs_metric,
        cfg.aoi.pixel_size_m,
        nodata=-1,
        descriptions=["split_id_-1buf_0train_1val_2test"],
    )
    split_summary = summarize_split_counts(split_grid, cfg.aoi.pixel_size_m)
    print(f"Spatial split saved (test lock sha256={split_info['test_lock_sha256'][:12]}...): {split_summary}")

    results = []
    for y in years:
        meta = precompute_year(
            year=y,
            season_key=season_key,
            cfg=cfg,
            bounds_metric=bounds_metric,
            out_dir=args.out_dir,
            skip_existing=args.skip_existing,
        )
        results.append(meta)

    manifest = {
        "aoi": cfg.aoi.name,
        "display_name": cfg.aoi.display_name,
        "crs_metric": cfg.aoi.crs_metric,
        "bounds_metric": list(bounds_metric),
        "pixel_size_m": cfg.aoi.pixel_size_m,
        "season": season_key,
        "years": [r["year"] for r in results],
        "split_summary": split_summary,
        "test_lock_sha256": split_info["test_lock_sha256"],
        "attributions": [
            "Contains modified Copernicus Sentinel data [2019-2026].",
            "© ESA WorldCover project 2020-2021 / Contains modified Copernicus Sentinel data.",
            "Dynamic World (Google / World Resources Institute / National Geographic Society, CC-BY-4.0).",
        ],
        "disclaimer": (
            "LandShift reports visible land cover change only. It never claims legal "
            "ownership, property boundaries, title, or encroachment."
        ),
        "yearly_metadata": results,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Manifest written to {manifest_path}")


if __name__ == "__main__":
    main()
