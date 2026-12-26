"""Export paired two-year stratified hand-labelling validation pack (val & locked test).

Design guarantees:
- Samples strictly inside `val` and `test` geographic blocks (ZERO train/buffer points).
- Uses 6-class stratification (from anchor WC/DW when available) PLUS spectral-delta
  likely-change strata (|dNDBI|, |dNDVI|) — never uses RF or DW *change* predictions
  for sampling to avoid circular bias.
- Exports 4-panel chips (T1 RGB, T1 SWIR/NIR/Red, T2 RGB, T2 SWIR/NIR/Red) with a
  crosshair at the target pixel and a 150 m x 150 m context box (>2 ha for 0.5 ha MMU).
- SHA-256 locks the test site CSV so evaluation remains untouched until final test run.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from ml.config import REPO_ROOT, ProjectConfig, load_config
from ml.features import compute_indices
from ml.split import SPLIT_TEST, SPLIT_VAL, sha256_file, verify_point_isolation


def _load_tif(path: Path) -> tuple[np.ndarray, dict]:
    import rasterio

    with rasterio.open(path) as src:
        data = src.read()  # (C, H, W)
        profile = dict(src.profile)
        transform = src.transform
    return data, {"profile": profile, "transform": transform}


def _render_pair_chip(
    out_path: Path,
    bands_t1: np.ndarray,
    bands_t2: np.ndarray,
    row: int,
    col: int,
    year_t1: int,
    year_t2: int,
    site_id: str,
    half_win_px: int = 18,
    mmu_box_px: int = 15,
) -> None:
    """Save 4-panel chip: T1 RGB, T1 SWIR/NIR/Red, T2 RGB, T2 SWIR/NIR/Red."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.patches as patches
    import matplotlib.pyplot as plt

    h, w, _ = bands_t1.shape
    r0, r1 = max(0, row - half_win_px), min(h, row + half_win_px + 1)
    c0, c1 = max(0, col - half_win_px), min(w, col + half_win_px + 1)

    def _rgb(b: np.ndarray) -> np.ndarray:
        arr = np.stack([b[r0:r1, c0:c1, 2], b[r0:r1, c0:c1, 1], b[r0:r1, c0:c1, 0]], axis=-1)
        return np.clip(np.nan_to_num(arr, nan=0.0) / 0.30, 0.0, 1.0) ** (1.0 / 1.15)

    def _fcc(b: np.ndarray) -> np.ndarray:
        # SWIR1 (B11=8), NIR (B8=6), Red (B4=2) highlights built-up vs crop/bare/trees
        arr = np.stack([b[r0:r1, c0:c1, 8], b[r0:r1, c0:c1, 6], b[r0:r1, c0:c1, 2]], axis=-1)
        return np.clip(np.nan_to_num(arr, nan=0.0) / 0.40, 0.0, 1.0) ** (1.0 / 1.1)

    cr, cc = row - r0, col - c0
    half_box = mmu_box_px / 2.0

    panels = [
        (_rgb(bands_t1), f"{year_t1} True Color (RGB)"),
        (_fcc(bands_t1), f"{year_t1} False Color (SWIR/NIR/R)"),
        (_rgb(bands_t2), f"{year_t2} True Color (RGB)"),
        (_fcc(bands_t2), f"{year_t2} False Color (SWIR/NIR/R)"),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.6), dpi=120)
    for ax, (img, title) in zip(axes, panels):
        ax.imshow(img)
        ax.plot(cc, cr, marker="+", color="#00FFFF", markersize=14, markeredgewidth=1.8)
        rect = patches.Rectangle(
            (cc - half_box, cr - half_box),
            mmu_box_px,
            mmu_box_px,
            linewidth=1.0,
            edgecolor="#FFFF00",
            facecolor="none",
            linestyle="--",
        )
        ax.add_patch(rect)
        ax.set_title(title, fontsize=9)
        ax.axis("off")

    fig.suptitle(f"{site_id}  |  yellow box = 150m x 150m (~2.25 ha)  |  cross = target 10m pixel", fontsize=9)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def sample_split_sites(
    split_id: int,
    split_name: str,
    split_grid: np.ndarray,
    ref_strata: np.ndarray,
    valid_mask: np.ndarray,
    spec_change_score: np.ndarray,
    n_per_class: int,
    n_change_strata: int,
    cfg: ProjectConfig,
    seed: int,
) -> list[dict]:
    """Stratified sampling of target pixel (row, col) sites inside one split."""
    rng = np.random.default_rng(seed)
    eligible = (split_grid == split_id) & valid_mask
    chosen: set[tuple[int, int]] = set()
    rows_out: list[dict] = []

    # 1) Class strata (from anchor labels / DW static stratum)
    for cdef in cfg.classes.classes:
        ys, xs = np.where(eligible & (ref_strata == cdef.id))
        if len(ys) == 0:
            print(f"  [warn] {split_name}: 0 eligible pixels for class '{cdef.key}'")
            continue
        k = min(n_per_class, len(ys))
        picks = rng.choice(len(ys), size=k, replace=False)
        for pi in picks:
            rc = (int(ys[pi]), int(xs[pi]))
            if rc not in chosen:
                chosen.add(rc)
                rows_out.append({"row": rc[0], "col": rc[1], "stratum": f"class_{cdef.key}"})

    # 2) Spectral-delta likely-change stratum (top 5% |dNDBI| + |dNDVI|, model-agnostic)
    scores = spec_change_score[eligible]
    if len(scores) > 0:
        thresh = float(np.nanpercentile(scores, 95))
        ys, xs = np.where(eligible & (spec_change_score >= thresh))
        k = min(n_change_strata, len(ys))
        if k > 0:
            picks = rng.choice(len(ys), size=k, replace=False)
            for pi in picks:
                rc = (int(ys[pi]), int(xs[pi]))
                if rc not in chosen:
                    chosen.add(rc)
                    rows_out.append({"row": rc[0], "col": rc[1], "stratum": "spectral_change_top5pct"})

    rng.shuffle(rows_out)
    for i, item in enumerate(rows_out, start=1):
        item["site_id"] = f"{split_name.upper()}_{i:04d}"
        item["split"] = split_name
    return rows_out


def main() -> None:
    parser = argparse.ArgumentParser(description="Export paired two-year validation pack (val & locked test)")
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data" / "precomputed")
    parser.add_argument("--splits-dir", type=Path, default=REPO_ROOT / "data" / "splits")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "data" / "validation")
    parser.add_argument("--season", type=str, default=None)
    parser.add_argument("--year-t1", type=int, default=None)
    parser.add_argument("--year-t2", type=int, default=None)
    parser.add_argument("--n-per-class", type=int, default=25)
    parser.add_argument("--n-change", type=int, default=50)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    cfg = load_config()
    season = args.season or cfg.seasons.default_season
    y1, y2 = (args.year_t1, args.year_t2) if (args.year_t1 and args.year_t2) else cfg.seasons.paired_validation_years
    d1 = args.data_dir / season / str(y1)
    d2 = args.data_dir / season / str(y2)

    s2_1, info1 = _load_tif(d1 / "s2_bands.tif")
    s2_2, _ = _load_tif(d2 / "s2_bands.tif")
    nobs_1, _ = _load_tif(d1 / "n_obs.tif")
    nobs_2, _ = _load_tif(d2 / "n_obs.tif")
    split_arr, _ = _load_tif(args.splits_dir / "split_grid.tif")
    split_grid = split_arr[0].astype(np.int8)

    wc_path = d1 / "worldcover_6.tif"
    if wc_path.exists():
        ref_arr, _ = _load_tif(wc_path)
    else:
        ref_arr, _ = _load_tif(d1 / "dw_class.tif")
    ref_strata = ref_arr[0].astype(np.uint8)

    b1 = np.transpose(s2_1, (1, 2, 0)).astype(np.float32)
    b2 = np.transpose(s2_2, (1, 2, 0)).astype(np.float32)
    idx1 = compute_indices(b1)  # NDVI=0, NDBI=3
    idx2 = compute_indices(b2)
    spec_change = np.abs(idx2[..., 0] - idx1[..., 0]) + np.abs(idx2[..., 3] - idx1[..., 3])

    min_obs = cfg.seasons.masking.min_clear_obs
    valid_mask = (
        (nobs_1[0] >= min_obs)
        & (nobs_2[0] >= min_obs)
        & np.all(np.isfinite(b1), axis=-1)
        & np.all(np.isfinite(b2), axis=-1)
    )

    from pyproj import Transformer

    transform = info1["transform"]
    to_wgs = Transformer.from_crs(cfg.aoi.crs_metric, "EPSG:4326", always_xy=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    coords_by_split: dict[str, np.ndarray] = {}

    for split_name, split_id, offset in [("val", SPLIT_VAL, 0), ("test", SPLIT_TEST, 1000)]:
        sites = sample_split_sites(
            split_id=split_id,
            split_name=split_name,
            split_grid=split_grid,
            ref_strata=ref_strata,
            valid_mask=valid_mask,
            spec_change_score=spec_change,
            n_per_class=args.n_per_class,
            n_change_strata=args.n_change,
            cfg=cfg,
            seed=args.seed + offset,
        )
        metric_xy = []
        geojson_features = []
        csv_rows = []
        chips_dir = args.out_dir / "chips" / split_name

        for s in sites:
            x, y = transform * (s["col"] + 0.5, s["row"] + 0.5)
            lon, lat = to_wgs.transform(x, y)
            metric_xy.append([x, y])
            chip_rel = f"chips/{split_name}/{s['site_id']}.png"
            _render_pair_chip(
                args.out_dir / chip_rel, b1, b2, s["row"], s["col"], y1, y2, s["site_id"]
            )
            csv_rows.append(
                {
                    "site_id": s["site_id"],
                    "split": split_name,
                    "stratum": s["stratum"],
                    "row": s["row"],
                    "col": s["col"],
                    "x_m": round(x, 2),
                    "y_m": round(y, 2),
                    "lon": round(lon, 6),
                    "lat": round(lat, 6),
                    "year_t1": y1,
                    "year_t2": y2,
                    "label_t1": "",
                    "label_t2": "",
                    "confidence_human": "",
                    "chip_path": chip_rel,
                    "notes": "",
                }
            )
            geojson_features.append(
                {
                    "type": "Feature",
                    "geometry": {"type": "Point", "coordinates": [round(lon, 6), round(lat, 6)]},
                    "properties": {
                        "site_id": s["site_id"],
                        "split": split_name,
                        "stratum": s["stratum"],
                        "year_t1": y1,
                        "year_t2": y2,
                        "chip_path": chip_rel,
                    },
                }
            )

        coords_by_split[split_name] = np.array(metric_xy, dtype=np.float64)
        csv_name = f"{split_name}_sites_locked.csv" if split_name == "test" else f"{split_name}_sites.csv"
        gj_name = f"{split_name}_sites_locked.geojson" if split_name == "test" else f"{split_name}_sites.geojson"
        csv_path = args.out_dir / csv_name
        gj_path = args.out_dir / gj_name

        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(csv_rows[0].keys()) if csv_rows else [])
            writer.writeheader()
            writer.writerows(csv_rows)

        gj_path.write_text(
            json.dumps({"type": "FeatureCollection", "features": geojson_features}, indent=2),
            encoding="utf-8",
        )
        print(f"Exported {len(csv_rows)} paired {split_name} sites -> {csv_path}")

        if split_name == "test":
            lock_hash = sha256_file(gj_path)
            (args.out_dir / "test_sites_locked.sha256").write_text(f"{lock_hash}  {gj_name}\n", encoding="utf-8")
            print(f"Locked test geometry SHA-256: {lock_hash}")

    ok, min_dist = verify_point_isolation(coords_by_split, min_buffer_m=float(cfg.aoi.split.buffer_m))
    if not ok:
        raise RuntimeError(f"Spatial leakage detected! min val/test distance={min_dist:.1f}m < {cfg.aoi.split.buffer_m}m")
    print(f"Isolation verified: minimum val <-> test separation = {min_dist:.1f} m (>= {cfg.aoi.split.buffer_m} m).")


if __name__ == "__main__":
    main()
