"""Create a slim, self-contained cloud runtime bundle (no training files, no GEE secrets).

Shrinks Greater Noida 2019-2026 runtime rasters from ~2.1 GB down to ~130 MB by
converting 10-band float32 s2_bands.tif into visually identical 3-band uint8
deflate-compressed s2_rgb.tif (pre-stretched B4/B3/B2 matching tiles.py & pdf_report.py).
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import rasterio

REPO_ROOT = Path(__file__).resolve().parent.parent


def _export_rgb_u8(src_s2: Path, dst_rgb: Path) -> None:
    dst_rgb.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(src_s2) as src:
        rgb = src.read([3, 2, 1]).astype(np.float32)  # B4, B3, B2
        profile = dict(src.profile)

    stretched = np.clip(np.nan_to_num(rgb, nan=0.0) / 0.30, 0.0, 1.0) ** (1.0 / 1.15)
    u8 = np.round(stretched * 255.0).astype(np.uint8)

    profile.update(
        count=3,
        dtype="uint8",
        nodata=None,
        tiled=True,
        blockxsize=256,
        blockysize=256,
        compress="JPEG",
        jpeg_quality=88,
        photometric="YCBCR",
    )
    # Remove floating-point predictor incompatible with JPEG/uint8
    profile.pop("predictor", None)
    with rasterio.open(dst_rgb, "w", **profile) as dst:
        dst.write(u8)
        dst.set_band_description(1, "red_u8")
        dst.set_band_description(2, "green_u8")
        dst.set_band_description(3, "blue_u8")


def main() -> None:
    out = REPO_ROOT / "deploy_bundle"
    if out.exists():
        shutil.rmtree(out)

    # 1. Copy frozen manifest only (skip 464 MB artifacts/models/)
    (out / "artifacts").mkdir(parents=True, exist_ok=True)
    shutil.copy2(REPO_ROOT / "artifacts" / "freeze_manifest.json", out / "artifacts" / "freeze_manifest.json")

    # 2. Copy precompute manifest + slim RGB + n_obs for every year
    pre_src = REPO_ROOT / "data" / "precomputed"
    pre_dst = out / "data" / "precomputed"
    pre_dst.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((pre_src / "manifest.json").read_text(encoding="utf-8"))
    shutil.copy2(pre_src / "manifest.json", pre_dst / "manifest.json")

    season = manifest["season"]
    for yr in manifest["years"]:
        yd_src = pre_src / season / str(yr)
        yd_dst = pre_dst / season / str(yr)
        yd_dst.mkdir(parents=True, exist_ok=True)
        _export_rgb_u8(yd_src / "s2_bands.tif", yd_dst / "s2_rgb.tif")
        shutil.copy2(yd_src / "n_obs.tif", yd_dst / "n_obs.tif")
        mb = (yd_dst / "s2_rgb.tif").stat().st_size / 1e6
        print(f"[rgb] {yr}: s2_rgb.tif = {mb:.2f} MB")

    # 3. Copy exported 4-class winning maps
    maps_src = REPO_ROOT / "data" / "maps" / "raw_dynamic_world_4class"
    maps_dst = out / "data" / "maps" / "raw_dynamic_world_4class"
    shutil.copytree(maps_src, maps_dst)

    # Size summary + largest single file check (GitHub limit = 100 MB)
    files = [p for p in out.rglob("*") if p.is_file()]
    total_mb = sum(p.stat().st_size for p in files) / (1024 * 1024)
    largest = max(files, key=lambda p: p.stat().st_size)
    largest_mb = largest.stat().st_size / (1024 * 1024)
    print(f"\nBundle ready: {out}")
    print(f"Total files : {len(files)}")
    print(f"Total size  : {total_mb:.2f} MB")
    print(f"Largest file: {largest.relative_to(out)} ({largest_mb:.2f} MB)")


if __name__ == "__main__":
    main()
