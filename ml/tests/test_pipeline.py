"""Unit tests for Phase 2 pipeline logic (configs, features, class maps, split isolation, lock)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from ml.config import load_config
from ml.features import (
    FEATURE_NAMES,
    SPECTRAL_BANDS,
    aggregate_dynamic_world_probs,
    build_anchor_weak_labels,
    build_feature_stack,
    compute_indices,
    remap_worldcover,
)
from ml.split import (
    SPLIT_BUFFER,
    SPLIT_TEST,
    SPLIT_TRAIN,
    SPLIT_VAL,
    assign_points_to_split,
    generate_blocks,
    rasterize_split_with_buffer,
    save_split_manifest,
    verify_point_isolation,
    verify_test_lock,
)


def test_config_loads_six_classes_and_spring_season() -> None:
    cfg = load_config()
    assert cfg.classes.num_classes == 6
    keys = [c.key for c in cfg.classes.classes]
    assert keys == ["water", "trees", "other_vegetation", "cropland", "built_up", "bare_land"]
    assert cfg.seasons.default_season == "spring_rabi"
    season = cfg.seasons.get_season()
    assert season.start_mmdd == "02-15"
    assert season.end_mmdd == "03-31"
    assert cfg.aoi.min_change_patch_ha == pytest.approx(0.5)
    assert cfg.aoi.crs_metric == "EPSG:32643"


def test_worldcover_remapping_includes_other_veg_and_excludes_wetland() -> None:
    cfg = load_config()
    raw = np.array([80, 10, 20, 30, 40, 50, 60, 70, 90, 95, 100, 0], dtype=np.uint8)
    mapped = remap_worldcover(raw, cfg.classes)
    expected = np.array([0, 1, 2, 2, 3, 4, 5, 255, 255, 255, 255, 255], dtype=np.uint8)
    np.testing.assert_array_equal(mapped, expected)


def test_dynamic_world_prob_aggregation_and_renormalization() -> None:
    cfg = load_config()
    # [water, trees, grass, flooded_veg, crops, shrub, built, bare, snow]
    p = np.array(
        [
            [0.0, 0.0, 0.30, 0.20, 0.10, 0.30, 0.10, 0.0, 0.0],  # grass+shrub=0.60, kept_sum=0.80 -> 0.75
            [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],       # 100% excluded -> ignore
            [np.nan, 0.1, 0.1, 0.0, 0.1, 0.1, 0.5, 0.1, 0.0],    # NaN -> ignore
        ],
        dtype=np.float32,
    )
    probs6, cls, conf = aggregate_dynamic_world_probs(p, cfg.classes)
    assert probs6.shape == (3, 6)
    assert cls[0] == 2  # other_vegetation
    assert conf[0] == pytest.approx(0.75, abs=1e-5)
    assert np.sum(probs6[0]) == pytest.approx(1.0, abs=1e-5)
    assert cls[1] == 255 and conf[1] == 0.0
    assert cls[2] == 255 and conf[2] == 0.0


def test_spectral_indices_and_feature_stack_shapes() -> None:
    assert len(FEATURE_NAMES) == 16
    assert len(SPECTRAL_BANDS) == 10
    bands = np.array(
        [
            # B2, B3, B4, B5, B6, B7, B8, B8A, B11, B12
            [0.05, 0.08, 0.04, 0.09, 0.25, 0.30, 0.45, 0.44, 0.15, 0.08],  # vegetation
            [0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00],  # zero divide safety
            [0.10, 0.12, 0.15, 0.17, 0.18, 0.19, 0.18, 0.18, 0.32, 0.28],  # built/bare
        ],
        dtype=np.float32,
    )
    idx = compute_indices(bands)
    assert idx.shape == (3, 6)
    assert idx[0, 0] > 0.7  # NDVI high for vegetation
    assert idx[2, 3] > 0.2  # NDBI positive for built/bare
    assert np.isnan(idx[1, 0])  # safe NaN for 0/0
    stack = build_feature_stack(bands)
    assert stack.shape == (3, 16)
    assert np.all(np.isfinite(idx[0]))


def test_anchor_weak_labels_require_agreement_and_confidence() -> None:
    cfg = load_config()
    wc = np.array([3, 3, 3, 4], dtype=np.uint8)
    dw = np.array([3, 4, 3, 4], dtype=np.uint8)
    conf = np.array([0.80, 0.90, 0.50, 0.85], dtype=np.float32)
    n_obs = np.array([3, 3, 3, 1], dtype=np.uint16)
    out = build_anchor_weak_labels(wc, dw, conf, n_obs, cfg.classes, min_clear_obs=2)
    np.testing.assert_array_equal(out, np.array([3, 255, 255, 255], dtype=np.uint8))


def test_geographic_split_enforces_200m_buffer_isolation() -> None:
    # 10 km x 10 km synthetic projected box, 1 km blocks, 200 m buffer, 50 m pixels (fast)
    bounds = (0.0, 0.0, 10000.0, 10000.0)
    blocks = generate_blocks(bounds, block_size_m=2000, ratios={"train": 0.6, "val": 0.2, "test": 0.2}, seed=42)
    grid = rasterize_split_with_buffer(blocks, bounds, pixel_size_m=20, buffer_m=200)

    assert np.any(grid == SPLIT_TRAIN)
    assert np.any(grid == SPLIT_VAL)
    assert np.any(grid == SPLIT_TEST)
    assert np.any(grid == SPLIT_BUFFER)

    # Verify minimum pairwise Euclidean distance across every pair of splits >= 200 m
    rng = np.random.default_rng(7)
    coords = {}
    for name, sid in [("train", SPLIT_TRAIN), ("val", SPLIT_VAL), ("test", SPLIT_TEST)]:
        rr, cc = np.where(grid == sid)
        # Subsample to keep test quick while retaining boundary pixels
        boundary_pick = rng.choice(len(rr), size=min(len(rr), 2500), replace=False)
        rr, cc = rr[boundary_pick], cc[boundary_pick]
        xs = bounds[0] + (cc + 0.5) * 20.0
        ys = bounds[3] - (rr + 0.5) * 20.0
        coords[name] = np.column_stack([xs, ys])

    ok, min_dist = verify_point_isolation(coords, min_buffer_m=200.0)
    assert ok, f"Splits leaked across buffer! min_dist={min_dist:.1f}m"
    assert min_dist >= 200.0

    # Verify assign_points_to_split matches grid lookup
    sample_names = assign_points_to_split(coords["test"][:5, 0], coords["test"][:5, 1], grid, bounds, pixel_size_m=20)
    assert sample_names == ["test"] * 5


def test_locked_test_manifest_detects_tampering(tmp_path: Path) -> None:
    bounds = (0.0, 0.0, 10000.0, 10000.0)
    blocks = generate_blocks(bounds, block_size_m=2000, seed=42)
    info = save_split_manifest(
        blocks=blocks,
        out_dir=tmp_path,
        bounds_metric=bounds,
        crs_metric="EPSG:32643",
        pixel_size_m=10,
        buffer_m=200,
        block_size_m=2000,
        seed=42,
    )
    test_path = Path(info["test_blocks_json"])
    lock_path = tmp_path / "test_blocks_locked.sha256"
    assert verify_test_lock(test_path, lock_path) is True

    test_path.write_text(test_path.read_text(encoding="utf-8") + "\n ", encoding="utf-8")
    assert verify_test_lock(test_path, lock_path) is False
