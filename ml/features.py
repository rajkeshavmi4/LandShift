"""Spectral feature engineering and 6-class label remapping for LandShift."""

from __future__ import annotations

import numpy as np

from ml.config import ClassesConfig

SPECTRAL_BANDS = ("B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12")
SPECTRAL_INDICES = ("NDVI", "NDWI", "MNDWI", "NDBI", "BSI", "EVI")
FEATURE_NAMES = SPECTRAL_BANDS + SPECTRAL_INDICES

DW_PROB_BANDS = (
    "water",
    "trees",
    "grass",
    "flooded_vegetation",
    "crops",
    "shrub_and_scrub",
    "built",
    "bare",
    "snow_and_ice",
)

# Map Dynamic World probability band indices (0..8) -> target class ID (0..5) or None (excluded)
DW_BAND_TO_CLASS = {
    0: 0,     # water -> water
    1: 1,     # trees -> trees
    2: 2,     # grass -> other_vegetation
    3: None,  # flooded_vegetation -> excluded
    4: 3,     # crops -> cropland
    5: 2,     # shrub_and_scrub -> other_vegetation
    6: 4,     # built -> built_up
    7: 5,     # bare -> bare_land
    8: None,  # snow_and_ice -> excluded
}


def _safe_norm_diff(a: np.ndarray, b: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Compute (a - b) / (a + b) safely, returning NaN where denominator ~ 0 or inputs invalid."""
    num = a - b
    den = a + b
    out = np.full(a.shape, np.nan, dtype=np.float32)
    valid = np.isfinite(a) & np.isfinite(b) & (np.abs(den) > eps)
    np.divide(num, den, out=out, where=valid)
    return np.clip(out, -1.0, 1.0, out=out, where=valid)


def compute_indices(bands: np.ndarray) -> np.ndarray:
    """Compute 6 spectral indices from 10 scaled reflectance bands.

    Args:
        bands: float array of shape (..., 10) ordered as SPECTRAL_BANDS.

    Returns:
        float32 array of shape (..., 6) ordered as SPECTRAL_INDICES.
    """
    if bands.shape[-1] != len(SPECTRAL_BANDS):
        raise ValueError(f"Expected {len(SPECTRAL_BANDS)} bands, got {bands.shape[-1]}")

    b = np.asarray(bands, dtype=np.float32)
    idx = {name: i for i, name in enumerate(SPECTRAL_BANDS)}
    b2 = b[..., idx["B2"]]
    b3 = b[..., idx["B3"]]
    b4 = b[..., idx["B4"]]
    b8 = b[..., idx["B8"]]
    b11 = b[..., idx["B11"]]

    ndvi = _safe_norm_diff(b8, b4)
    ndwi = _safe_norm_diff(b3, b8)
    mndwi = _safe_norm_diff(b3, b11)
    ndbi = _safe_norm_diff(b11, b8)

    # Bare Soil Index: ((B11 + B4) - (B8 + B2)) / ((B11 + B4) + (B8 + B2))
    bsi = _safe_norm_diff(b11 + b4, b8 + b2)

    # Enhanced Vegetation Index: 2.5 * (B8 - B4) / (B8 + 6*B4 - 7.5*B2 + 1)
    evi_num = 2.5 * (b8 - b4)
    evi_den = b8 + 6.0 * b4 - 7.5 * b2 + 1.0
    evi = np.full(b8.shape, np.nan, dtype=np.float32)
    evi_valid = np.isfinite(b8) & np.isfinite(b4) & np.isfinite(b2) & (np.abs(evi_den) > 1e-4)
    np.divide(evi_num, evi_den, out=evi, where=evi_valid)
    np.clip(evi, -2.0, 2.0, out=evi, where=evi_valid)

    return np.stack([ndvi, ndwi, mndwi, ndbi, bsi, evi], axis=-1).astype(np.float32)


def build_feature_stack(bands: np.ndarray) -> np.ndarray:
    """Concatenate 10 reflectance bands and 6 spectral indices into 16 features."""
    b = np.asarray(bands, dtype=np.float32)
    indices = compute_indices(b)
    return np.concatenate([b, indices], axis=-1).astype(np.float32)


def remap_worldcover(raw_map: np.ndarray, cfg: ClassesConfig) -> np.ndarray:
    """Remap ESA WorldCover integer codes to LandShift 6-class IDs (or ignore_value)."""
    raw = np.asarray(raw_map)
    out = np.full(raw.shape, cfg.ignore_value, dtype=np.uint8)
    for cdef in cfg.classes:
        for code in cdef.worldcover_codes:
            out[raw == code] = np.uint8(cdef.id)
    return out


def aggregate_dynamic_world_probs(
    dw_probs: np.ndarray,
    cfg: ClassesConfig,
    min_sum: float = 1e-4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Aggregate 9-band Dynamic World probabilities into 6 LandShift classes.

    Excludes flooded_vegetation (3) and snow_and_ice (8), sums grass (2) +
    shrub_and_scrub (5) into other_vegetation (2), and renormalizes so kept
    class probabilities sum to 1.0 per valid pixel.

    Args:
        dw_probs: float array of shape (..., 9) ordered as DW_PROB_BANDS.
        cfg: ClassesConfig.
        min_sum: minimum unnormalized probability sum over kept classes.

    Returns:
        probs6: float32 array of shape (..., 6)
        pred_class: uint8 array of shape (...) with 0..5 or cfg.ignore_value
        confidence: float32 array of shape (...) with max class prob (0.0 if invalid)
    """
    if dw_probs.shape[-1] != len(DW_PROB_BANDS):
        raise ValueError(f"Expected {len(DW_PROB_BANDS)} DW probability bands, got {dw_probs.shape[-1]}")

    p9 = np.asarray(dw_probs, dtype=np.float32)
    out_shape = p9.shape[:-1]
    probs6 = np.zeros(out_shape + (cfg.num_classes,), dtype=np.float32)

    valid_input = np.all(np.isfinite(p9), axis=-1)
    safe_p9 = np.where(valid_input[..., None], np.clip(p9, 0.0, 1.0), 0.0)

    for dw_idx, target_id in DW_BAND_TO_CLASS.items():
        if target_id is not None:
            probs6[..., target_id] += safe_p9[..., dw_idx]

    total = np.sum(probs6, axis=-1)
    valid = valid_input & (total > min_sum)

    norm_probs = np.zeros_like(probs6, dtype=np.float32)
    np.divide(probs6, total[..., None], out=norm_probs, where=valid[..., None])

    pred_class = np.full(out_shape, cfg.ignore_value, dtype=np.uint8)
    confidence = np.zeros(out_shape, dtype=np.float32)

    if np.any(valid):
        pred_class[valid] = np.argmax(norm_probs[valid], axis=-1).astype(np.uint8)
        confidence[valid] = np.max(norm_probs[valid], axis=-1).astype(np.float32)

    return norm_probs, pred_class, confidence


def build_anchor_weak_labels(
    wc_mapped: np.ndarray,
    dw_class: np.ndarray,
    dw_conf: np.ndarray,
    n_obs: np.ndarray,
    cfg: ClassesConfig,
    min_clear_obs: int,
) -> np.ndarray:
    """Build strict weak-label raster requiring WC/DW agreement and high DW confidence."""
    out = np.full(wc_mapped.shape, cfg.ignore_value, dtype=np.uint8)
    valid = (
        (n_obs >= min_clear_obs)
        & (wc_mapped != cfg.ignore_value)
        & (dw_class != cfg.ignore_value)
        & (dw_conf >= cfg.min_dw_confidence_anchor)
    )
    if cfg.require_wc_dw_agreement:
        valid &= wc_mapped == dw_class
    out[valid] = wc_mapped[valid].astype(np.uint8)
    return out
