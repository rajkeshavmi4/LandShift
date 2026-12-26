"""Deterministic 3-way geographic block split with buffer isolation and test lock."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

# Integer codes for split raster
SPLIT_BUFFER = -1
SPLIT_TRAIN = 0
SPLIT_VAL = 1
SPLIT_TEST = 2

SPLIT_NAME_TO_ID = {"buffer": SPLIT_BUFFER, "train": SPLIT_TRAIN, "val": SPLIT_VAL, "test": SPLIT_TEST}
SPLIT_ID_TO_NAME = {v: k for k, v in SPLIT_NAME_TO_ID.items()}


@dataclass(frozen=True)
class SpatialBlock:
    block_id: str
    row: int
    col: int
    xmin: float
    ymin: float
    xmax: float
    ymax: float
    split: str


def generate_blocks(
    bounds_metric: tuple[float, float, float, float],
    block_size_m: int = 2000,
    ratios: dict[str, float] | None = None,
    seed: int = 42,
) -> list[SpatialBlock]:
    """Tile a projected bounding box into spatial blocks and assign train/val/test."""
    if ratios is None:
        ratios = {"train": 0.60, "val": 0.20, "test": 0.20}
    if abs(sum(ratios.values()) - 1.0) > 1e-6:
        raise ValueError(f"Ratios must sum to 1.0, got {ratios}")

    xmin, ymin, xmax, ymax = bounds_metric
    n_cols = int(np.ceil((xmax - xmin) / block_size_m))
    n_rows = int(np.ceil((ymax - ymin) / block_size_m))
    if n_cols * n_rows < 5:
        raise ValueError(f"Too few blocks ({n_cols * n_rows}) for 3-way geographic split.")

    raw_blocks: list[tuple[int, int, float, float, float, float]] = []
    for r in range(n_rows):
        y0 = ymin + r * block_size_m
        y1 = min(ymax, y0 + block_size_m)
        for c in range(n_cols):
            x0 = xmin + c * block_size_m
            x1 = min(xmax, x0 + block_size_m)
            raw_blocks.append((r, c, x0, y0, x1, y1))

    n_total = len(raw_blocks)
    n_test = max(1, int(round(n_total * ratios["test"])))
    n_val = max(1, int(round(n_total * ratios["val"])))
    n_train = n_total - n_test - n_val
    if n_train < 1:
        raise ValueError("Train split would be empty; reduce val/test ratios or block size.")

    rng = np.random.default_rng(seed)
    order = rng.permutation(n_total)
    assignments = np.full(n_total, "", dtype=object)
    assignments[order[:n_test]] = "test"
    assignments[order[n_test : n_test + n_val]] = "val"
    assignments[order[n_test + n_val :]] = "train"

    blocks: list[SpatialBlock] = []
    for idx, (r, c, x0, y0, x1, y1) in enumerate(raw_blocks):
        blocks.append(
            SpatialBlock(
                block_id=f"B_{r:02d}_{c:02d}",
                row=r,
                col=c,
                xmin=float(x0),
                ymin=float(y0),
                xmax=float(x1),
                ymax=float(y1),
                split=str(assignments[idx]),
            )
        )
    return blocks


def rasterize_split_with_buffer(
    blocks: list[SpatialBlock],
    bounds_metric: tuple[float, float, float, float],
    pixel_size_m: int = 10,
    buffer_m: int = 200,
) -> np.ndarray:
    """Rasterize blocks into (H, W) int8 split map with >= buffer_m gap across splits.

    Any pixel strictly closer than buffer_m / 2 to a block belonging to a
    *different* split is marked SPLIT_BUFFER (-1), ensuring every pair of
    pixels in different splits is separated by at least buffer_m meters.
    """
    xmin, ymin, xmax, ymax = bounds_metric
    width = int(np.ceil((xmax - xmin) / pixel_size_m))
    height = int(np.ceil((ymax - ymin) / pixel_size_m))

    # Top-down north-up pixel centers
    xs = xmin + (np.arange(width, dtype=np.float64) + 0.5) * pixel_size_m
    ys = ymax - (np.arange(height, dtype=np.float64) + 0.5) * pixel_size_m

    grid = np.full((height, width), SPLIT_BUFFER, dtype=np.int8)
    for b in blocks:
        col_mask = (xs >= b.xmin) & (xs < b.xmax)
        row_mask = (ys >= b.ymin) & (ys < b.ymax)
        sid = SPLIT_NAME_TO_ID[b.split]
        grid[np.ix_(row_mask, col_mask)] = sid

    if buffer_m > 0:
        half_buf_px = int(np.ceil((buffer_m / 2.0) / pixel_size_m))
        if half_buf_px > 0:
            # Mark any pixel whose neighborhood within half_buf_px contains a different split ID
            from scipy.ndimage import maximum_filter, minimum_filter

            # Replace buffer with extreme values only when comparing existing splits
            size = 2 * half_buf_px + 1
            # Compute circular distance kernel so buffer holds accurately along diagonals
            yy, xx = np.ogrid[-half_buf_px : half_buf_px + 1, -half_buf_px : half_buf_px + 1]
            # Add +0.5 pixel safety margin so discrete Euclidean distance >= buffer_m
            footprint = (yy * yy + xx * xx) <= (half_buf_px + 0.5) ** 2

            valid = grid >= 0
            g_min = minimum_filter(np.where(valid, grid, 99), footprint=footprint, mode="nearest")
            g_max = maximum_filter(np.where(valid, grid, -99), footprint=footprint, mode="nearest")
            boundary = valid & (g_min != g_max)
            grid[boundary] = SPLIT_BUFFER

    return grid


def verify_point_isolation(
    coords_by_split: dict[str, np.ndarray],
    min_buffer_m: float,
) -> tuple[bool, float]:
    """Check minimum pairwise Euclidean distance across distinct splits.

    Args:
        coords_by_split: mapping split name -> (N, 2) array of metric (x, y) coords.
        min_buffer_m: required minimum separation between splits.

    Returns:
        (passed, min_observed_distance_m)
    """
    from scipy.spatial import cKDTree

    split_names = [k for k, v in coords_by_split.items() if len(v) > 0]
    min_dist = float("inf")
    for i in range(len(split_names)):
        for j in range(i + 1, len(split_names)):
            a = np.asarray(coords_by_split[split_names[i]], dtype=np.float64)
            b = np.asarray(coords_by_split[split_names[j]], dtype=np.float64)
            tree = cKDTree(b)
            dists, _ = tree.query(a, k=1)
            pair_min = float(np.min(dists))
            if pair_min < min_dist:
                min_dist = pair_min
    return (min_dist >= min_buffer_m, min_dist)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def save_split_manifest(
    blocks: list[SpatialBlock],
    out_dir: Path,
    bounds_metric: tuple[float, float, float, float],
    crs_metric: str,
    pixel_size_m: int,
    buffer_m: int,
    block_size_m: int,
    seed: int,
) -> dict[str, str]:
    """Persist block definitions and SHA-256 lock hash for the test split."""
    out_dir.mkdir(parents=True, exist_ok=True)
    all_path = out_dir / "blocks.json"
    test_path = out_dir / "test_blocks_locked.json"
    lock_path = out_dir / "test_blocks_locked.sha256"

    payload = {
        "crs_metric": crs_metric,
        "bounds_metric": list(bounds_metric),
        "pixel_size_m": pixel_size_m,
        "block_size_m": block_size_m,
        "buffer_m": buffer_m,
        "seed": seed,
        "blocks": [asdict(b) for b in blocks],
    }
    all_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    test_blocks = [asdict(b) for b in blocks if b.split == "test"]
    test_payload = {
        "crs_metric": crs_metric,
        "seed": seed,
        "buffer_m": buffer_m,
        "warning": "STRICTLY LOCKED TEST SPLIT. Never use for tuning, thresholds, or model choice.",
        "blocks": test_blocks,
    }
    test_path.write_text(json.dumps(test_payload, indent=2), encoding="utf-8")
    digest = sha256_file(test_path)
    lock_path.write_text(f"{digest}  {test_path.name}\n", encoding="utf-8")
    return {
        "blocks_json": str(all_path),
        "test_blocks_json": str(test_path),
        "test_lock_sha256": digest,
    }


def verify_test_lock(test_path: Path, lock_path: Path) -> bool:
    """Verify the locked test file has not been modified since creation."""
    if not test_path.exists() or not lock_path.exists():
        raise FileNotFoundError(f"Missing locked test file or checksum: {test_path}, {lock_path}")
    expected = lock_path.read_text(encoding="utf-8").strip().split()[0]
    actual = sha256_file(test_path)
    return actual == expected


def summarize_split_counts(split_grid: np.ndarray, pixel_size_m: int = 10) -> dict[str, dict[str, float]]:
    """Summarize pixel count and area (ha) per split."""
    px_ha = (pixel_size_m * pixel_size_m) / 10000.0
    out: dict[str, dict[str, float]] = {}
    for name, sid in SPLIT_NAME_TO_ID.items():
        cnt = int(np.sum(split_grid == sid))
        out[name] = {"pixels": cnt, "area_ha": round(cnt * px_ha, 2)}
    return out


def assign_points_to_split(
    xs: Iterable[float],
    ys: Iterable[float],
    split_grid: np.ndarray,
    bounds_metric: tuple[float, float, float, float],
    pixel_size_m: int = 10,
) -> list[str]:
    """Lookup split name for metric (x, y) coordinates."""
    xmin, ymin, xmax, ymax = bounds_metric
    height, width = split_grid.shape
    results: list[str] = []
    for x, y in zip(xs, ys):
        col = int((x - xmin) // pixel_size_m)
        row = int((ymax - y) // pixel_size_m)
        if 0 <= row < height and 0 <= col < width:
            results.append(SPLIT_ID_TO_NAME[int(split_grid[row, col])])
        else:
            results.append("buffer")
    return results
