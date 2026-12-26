"""Unit tests for Phase 3 metrics, Horvitz-Thompson weights, and 0.5 ha MMU filter."""

from __future__ import annotations

import numpy as np
import pytest

from ml.metrics import (
    apply_mmu_filter,
    compute_change_metrics,
    compute_overlap_adjusted_weights,
    compute_static_metrics,
)


def test_mmu_filter_keeps_50px_patch_and_drops_49px_patch() -> None:
    t1 = np.full((30, 30), 3, dtype=np.uint8)  # cropland
    t2 = t1.copy()
    # Patch A: 50 pixels (0.50 ha) -> MUST BE KEPT
    t2[1:6, 1:11] = 4  # 5 x 10 = 50 px
    # Patch B: 49 pixels (0.49 ha) -> MUST BE BELOW_MMU
    t2[15:22, 15:22] = 4  # 7 x 7 = 49 px

    conf = np.full((30, 30), 0.90, dtype=np.float32)
    n_obs = np.full((30, 30), 5, dtype=np.uint16)

    res = apply_mmu_filter(
        t1, t2, conf, n_obs, n_obs, conf_threshold=0.60, min_change_patch_ha=0.5, pixel_size_m=10
    )
    assert int(res["raw_change"].sum()) == 99
    assert int(res["kept_change"].sum()) == 50
    assert int(res["below_mmu"].sum()) == 49
    assert np.all(res["kept_change"][1:6, 1:11])
    assert np.all(res["below_mmu"][15:22, 15:22])


def test_mmu_filter_marks_uncertain_and_nodata_separately() -> None:
    t1 = np.zeros((10, 10), dtype=np.uint8)
    t2 = np.ones((10, 10), dtype=np.uint8)
    conf = np.full((10, 10), 0.85, dtype=np.float32)
    conf[0, :] = 0.40  # uncertain row
    n1 = np.full((10, 10), 4, dtype=np.uint16)
    n2 = np.full((10, 10), 4, dtype=np.uint16)
    n2[1, :] = 1  # nodata row

    res = apply_mmu_filter(t1, t2, conf, n1, n2, conf_threshold=0.60, min_change_patch_ha=0.5)
    assert int(res["nodata"].sum()) == 10
    assert int(res["uncertain"].sum()) == 10
    assert int(res["kept_change"].sum()) == 80


def test_overlap_adjusted_weights_exact() -> None:
    rows = [
        {"stratum": "class_water", "_wc_class_key": "water", "_in_top5": False},
        {"stratum": "class_water", "_wc_class_key": "water", "_in_top5": True},
        {"stratum": "spectral_change_top5pct", "_wc_class_key": "cropland", "_in_top5": True},
    ]
    w = compute_overlap_adjusted_weights(
        strata_rows=rows,
        class_pop_counts={"water": 100, "cropland": 1000},
        top5_pop_count=51,
        top5_overlap_with_class=1,
    )
    # Row 0: p1 = 2/100 = 0.02 -> w = 50
    assert w[0] == pytest.approx(50.0)
    # Row 1: p1 = 0.02, p2 = 1/50 = 0.02 -> pi = 0.02 + 0.98 * 0.02 = 0.0396
    assert w[1] == pytest.approx(1.0 / 0.0396)
    # Row 2: p1 = 0, p2 = 0.02 -> w = 50
    assert w[2] == pytest.approx(50.0)


def test_static_and_change_metrics_weighted() -> None:
    keys = ["a", "b"]
    yt = np.array([0, 0, 1])
    yp = np.array([0, 1, 1])
    w = np.array([10.0, 1.0, 10.0])
    s = compute_static_metrics(yt, yp, keys, sample_weights=w)
    assert s["overall_accuracy"] == pytest.approx(20.0 / 21.0)
    assert s["n_eval"] == 3
    assert s["confusion_matrix_counts"] == [[1, 1], [0, 1]]

    c = compute_change_metrics(np.array([True, False, True]), np.array([True, True, False]), sample_weights=w)
    assert c["precision"] == pytest.approx(10.0 / 11.0)
    assert c["recall"] == pytest.approx(10.0 / 20.0)
    assert c["counts"] == {"tp": 1, "fp": 1, "fn": 1, "tn": 0}
