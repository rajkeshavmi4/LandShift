"""Web Mercator (EPSG:3857) 256x256 PNG tile renderer from cached analysis NPZ."""

from __future__ import annotations

import io
import math
from pathlib import Path

import numpy as np
from PIL import Image
from rasterio.transform import Affine, from_bounds
from rasterio.warp import Resampling, reproject

TILE_SIZE = 256
WEB_MERCATOR_EXTENT = 20037508.342789244

# 4-class RGBA palette: water, vegetation, built_up, bare_land
CLASS_COLORS_4 = {
    0: (43, 131, 186, 225),   # water
    1: (44, 160, 44, 215),    # vegetation
    2: (215, 25, 28, 225),    # built_up
    3: (184, 155, 116, 225),  # bare_land
}

# Destination-class color for confident change pixels (status == 1)
CHANGE_TO_COLORS = {
    0: (56, 189, 248, 240),   # -> water (cyan-blue)
    1: (74, 222, 128, 235),   # -> vegetation (bright green)
    2: (239, 68, 68, 245),    # -> built_up (vivid red)
    3: (245, 158, 11, 240),   # -> bare_land (amber)
}


def _tile_bounds_3857(z: int, x: int, y: int) -> tuple[float, float, float, float]:
    n = 2.0 ** z
    world = 2.0 * WEB_MERCATOR_EXTENT
    tile_w = world / n
    minx = -WEB_MERCATOR_EXTENT + x * tile_w
    maxx = minx + tile_w
    maxy = WEB_MERCATOR_EXTENT - y * tile_w
    miny = maxy - tile_w
    return (minx, miny, maxx, maxy)


def _blank_tile_png() -> bytes:
    buf = io.BytesIO()
    Image.new("RGBA", (TILE_SIZE, TILE_SIZE), (0, 0, 0, 0)).save(buf, format="PNG")
    return buf.getvalue()


def _reproject_band(
    src: np.ndarray,
    src_transform: Affine,
    src_crs: str,
    dst_transform: Affine,
    resampling: Resampling,
    src_nodata,
    dst_nodata,
) -> np.ndarray:
    dst = np.full((TILE_SIZE, TILE_SIZE), dst_nodata, dtype=src.dtype)
    reproject(
        source=src,
        destination=dst,
        src_transform=src_transform,
        src_crs=src_crs,
        dst_transform=dst_transform,
        dst_crs="EPSG:3857",
        resampling=resampling,
        src_nodata=src_nodata,
        dst_nodata=dst_nodata,
    )
    return dst


VALID_LAYERS = {"rgb_a", "rgb_b", "class_a", "class_b", "change", "confidence", "uncertain", "below_mmu"}


def render_tile_png(cache_dir: Path, layer: str, z: int, x: int, y: int) -> bytes:
    """Render a 256x256 RGBA PNG tile for the requested layer."""
    if layer not in VALID_LAYERS:
        raise ValueError(f"Unknown layer '{layer}'. Valid: {sorted(VALID_LAYERS)}")
    if not (0 <= z <= 22):
        return _blank_tile_png()
    max_idx = (1 << z) - 1
    if not (0 <= x <= max_idx and 0 <= y <= max_idx):
        return _blank_tile_png()

    npz_path = cache_dir / "layers.npz"
    if not npz_path.exists():
        return _blank_tile_png()

    data = np.load(npz_path, allow_pickle=False)
    tr_vals = data["transform"]
    src_tr = Affine(*tr_vals)
    src_crs = str(data["crs"][0])
    inside = data["inside"].astype(np.uint8)

    bounds = _tile_bounds_3857(z, x, y)
    dst_tr = from_bounds(*bounds, TILE_SIZE, TILE_SIZE)

    mask_tile = _reproject_band(inside, src_tr, src_crs, dst_tr, Resampling.nearest, 0, 0) > 0
    if not np.any(mask_tile):
        return _blank_tile_png()

    rgba = np.zeros((TILE_SIZE, TILE_SIZE, 4), dtype=np.uint8)

    if layer in ("rgb_a", "rgb_b"):
        rgb = data[layer]  # (3, H, W)
        out_rgb = np.zeros((TILE_SIZE, TILE_SIZE, 3), dtype=np.uint8)
        is_u8 = rgb.dtype == np.uint8
        for ch in range(3):
            if is_u8:
                b = _reproject_band(rgb[ch], src_tr, src_crs, dst_tr, Resampling.bilinear, 0, 0)
                out_rgb[..., ch] = b
            else:
                b = _reproject_band(rgb[ch].astype(np.float32), src_tr, src_crs, dst_tr, Resampling.bilinear, np.nan, np.nan)
                norm = np.clip(np.nan_to_num(b, nan=0.0) / 0.30, 0.0, 1.0) ** (1.0 / 1.15)
                out_rgb[..., ch] = (norm * 255.0).astype(np.uint8)
        rgba[..., :3] = out_rgb
        rgba[..., 3] = np.where(mask_tile, 255, 0).astype(np.uint8)

    elif layer in ("class_a", "class_b"):
        arr = data["cls_a" if layer == "class_a" else "cls_b"].astype(np.uint8)
        tile = _reproject_band(arr, src_tr, src_crs, dst_tr, Resampling.nearest, 255, 255)
        for cid, col in CLASS_COLORS_4.items():
            m = mask_tile & (tile == cid)
            rgba[m] = col

    elif layer == "change":
        status = _reproject_band(data["status"].astype(np.uint8), src_tr, src_crs, dst_tr, Resampling.nearest, 4, 4)
        cls_b = _reproject_band(data["cls_b"].astype(np.uint8), src_tr, src_crs, dst_tr, Resampling.nearest, 255, 255)
        changed = mask_tile & (status == 1)
        for cid, col in CHANGE_TO_COLORS.items():
            m = changed & (cls_b == cid)
            rgba[m] = col

    elif layer == "confidence":
        cf = _reproject_band(data["conf_chg"].astype(np.float32), src_tr, src_crs, dst_tr, Resampling.bilinear, -1.0, -1.0)
        v = np.clip(np.nan_to_num(cf, nan=0.0), 0.0, 1.0)
        # Red (low confidence) -> Yellow -> Emerald (high confidence)
        r = np.where(v < 0.5, 235, 235 - (v - 0.5) * 2.0 * 190)
        g = np.where(v < 0.5, 70 + v * 2.0 * 150, 220)
        b = np.full_like(v, 60)
        rgba[..., 0] = np.clip(r, 0, 255).astype(np.uint8)
        rgba[..., 1] = np.clip(g, 0, 255).astype(np.uint8)
        rgba[..., 2] = np.clip(b, 0, 255).astype(np.uint8)
        rgba[..., 3] = np.where(mask_tile & (cf >= 0), 210, 0).astype(np.uint8)

    elif layer == "uncertain":
        status = _reproject_band(data["status"].astype(np.uint8), src_tr, src_crs, dst_tr, Resampling.nearest, 4, 4)
        m = mask_tile & (status == 3)
        rgba[m] = (217, 70, 239, 175)  # vivid magenta semi-transparent

    elif layer == "below_mmu":
        status = _reproject_band(data["status"].astype(np.uint8), src_tr, src_crs, dst_tr, Resampling.nearest, 4, 4)
        m = mask_tile & (status == 2)
        rgba[m] = (148, 163, 184, 180)  # slate gray for filtered < 0.5 ha patches

    buf = io.BytesIO()
    Image.fromarray(rgba, mode="RGBA").save(buf, format="PNG")
    return buf.getvalue()
