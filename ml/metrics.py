"""Evaluation metrics, Horvitz-Thompson sampling weights, and 0.5 ha MMU filter."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import label as cc_label


def compute_overlap_adjusted_weights(
    strata_rows: list[dict],
    class_pop_counts: dict[str, int],
    top5_pop_count: int,
    top5_overlap_with_class: int,
) -> np.ndarray:
    """Compute exact inverse-inclusion-probability weights w_i = 1 / pi_i.

    Matches export_validation.py's two-stage sampling without replacement:
      Stage 1: sample n_c pixels from each class_c stratum (size N_c).
      Stage 2: sample n_chg pixels from remaining eligible top-5% spectral-delta pixels
               (size N_top5 - k_overlap).

    Args:
        strata_rows: rows from CSV containing 'stratum' and '_in_top5' bool flag.
        class_pop_counts: {class_key: N_c} inside split's eligible domain.
        top5_pop_count: total eligible pixels in top-5% spectral-delta set (N_top5).
        top5_overlap_with_class: number of Stage-1 chosen pixels that fell in top-5%.

    Returns:
        float64 array of weights w_i matching len(strata_rows).
    """
    n_by_class: dict[str, int] = {}
    n_chg = 0
    for r in strata_rows:
        st = r["stratum"]
        if st.startswith("class_"):
            ck = st.replace("class_", "", 1)
            n_by_class[ck] = n_by_class.get(ck, 0) + 1
        elif st == "spectral_change_top5pct":
            n_chg += 1

    rem_top5 = max(1, top5_pop_count - top5_overlap_with_class)
    p_stage2 = min(1.0, n_chg / rem_top5) if n_chg > 0 else 0.0

    weights = np.zeros(len(strata_rows), dtype=np.float64)
    for i, r in enumerate(strata_rows):
        ck = r["_wc_class_key"]
        n_c = n_by_class.get(ck, 0)
        N_c = max(1, class_pop_counts.get(ck, 0))
        p_stage1 = min(1.0, n_c / N_c) if n_c > 0 else 0.0
        if r.get("_in_top5", False):
            pi_i = p_stage1 + (1.0 - p_stage1) * p_stage2
        else:
            pi_i = p_stage1
        weights[i] = (1.0 / pi_i) if pi_i > 0 else 0.0
    return weights


def apply_mmu_filter(
    class_t1: np.ndarray,
    class_t2: np.ndarray,
    conf_change: np.ndarray,
    n_obs_t1: np.ndarray,
    n_obs_t2: np.ndarray,
    conf_threshold: float,
    min_change_patch_ha: float = 0.5,
    pixel_size_m: int = 10,
    min_clear_obs: int = 2,
    connectivity: int = 8,
    ignore_value: int = 255,
) -> dict[str, np.ndarray]:
    """Classify pixels into nodata, uncertain, no_change, below_mmu, or confident transition.

    Returns dict of boolean/uint8 masks:
      status codes:
        0 = no_change
        1 = changed_confident (passed MMU)
        2 = below_mmu (confident change patch smaller than min_change_patch_ha)
        3 = uncertain (conf_change < conf_threshold or class ignore)
        4 = nodata (insufficient clear observations)
    """
    px_ha = (pixel_size_m * pixel_size_m) / 10000.0
    min_px = int(np.ceil(min_change_patch_ha / px_ha))

    nodata = (n_obs_t1 < min_clear_obs) | (n_obs_t2 < min_clear_obs)
    ignored = (class_t1 == ignore_value) | (class_t2 == ignore_value)
    uncertain = (~nodata) & (ignored | (conf_change < conf_threshold))

    valid_conf = (~nodata) & (~uncertain)
    raw_change = valid_conf & (class_t1 != class_t2)

    struct = np.ones((3, 3), dtype=np.int8) if connectivity == 8 else np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.int8)

    # Filter connected components PER transition pair (c1 -> c2)
    kept_change = np.zeros_like(raw_change, dtype=bool)
    below_mmu = np.zeros_like(raw_change, dtype=bool)

    if min_px <= 1:
        kept_change = raw_change.copy()
    elif np.any(raw_change):
        # Encode unique transition pairs cleanly (uint16: c1 * 256 + c2)
        trans_code = np.where(
            raw_change,
            class_t1.astype(np.int32) * 256 + class_t2.astype(np.int32),
            -1,
        )
        for code in np.unique(trans_code):
            if code < 0:
                continue
            mask = trans_code == code
            labels, num = cc_label(mask, structure=struct)
            if num == 0:
                continue
            counts = np.bincount(labels.ravel())
            keep_ids = counts >= min_px
            keep_ids[0] = False
            pass_mask = keep_ids[labels]
            kept_change |= pass_mask
            below_mmu |= mask & (~pass_mask)

    status = np.zeros(class_t1.shape, dtype=np.uint8)
    status[nodata] = 4
    status[uncertain] = 3
    status[below_mmu] = 2
    status[kept_change] = 1

    return {
        "status": status,
        "raw_change": raw_change,
        "kept_change": kept_change,
        "below_mmu": below_mmu,
        "uncertain": uncertain,
        "nodata": nodata,
    }


def _safe_div(a: float, b: float) -> float | None:
    return float(a / b) if b > 0 else None


def compute_static_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_keys: list[str],
    sample_weights: np.ndarray | None = None,
) -> dict:
    """Compute per-class Precision, Recall, F1, IoU, support, Macro-F1, mIoU, OA, and CM."""
    k = len(class_keys)
    y_t = np.asarray(y_true, dtype=np.int64)
    y_p = np.asarray(y_pred, dtype=np.int64)
    w = np.ones(len(y_t), dtype=np.float64) if sample_weights is None else np.asarray(sample_weights, dtype=np.float64)

    cm = np.zeros((k, k), dtype=np.float64)
    cm_counts = np.zeros((k, k), dtype=np.int64)
    for t, p, wi in zip(y_t, y_p, w):
        if 0 <= t < k and 0 <= p < k:
            cm[t, p] += wi
            cm_counts[t, p] += 1

    per_class = {}
    f1s, ious, supports_w = [], [], []
    for c in range(k):
        tp = float(cm[c, c])
        fp = float(cm[:, c].sum() - tp)
        fn = float(cm[c, :].sum() - tp)
        prec = _safe_div(tp, tp + fp)
        rec = _safe_div(tp, tp + fn)
        f1 = _safe_div(2 * tp, 2 * tp + fp + fn)
        iou = _safe_div(tp, tp + fp + fn)
        sup_n = int(cm_counts[c, :].sum())
        sup_w = float(cm[c, :].sum())
        per_class[class_keys[c]] = {
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "iou": iou,
            "support_n": sup_n,
            "support_weight": sup_w,
        }
        if sup_n > 0:
            f1s.append(f1 if f1 is not None else 0.0)
            ious.append(iou if iou is not None else 0.0)
            supports_w.append(sup_w)

    total_w = float(cm.sum())
    oa = _safe_div(float(np.trace(cm)), total_w)
    macro_f1 = float(np.mean(f1s)) if f1s else None
    miou = float(np.mean(ious)) if ious else None
    weighted_f1 = (
        float(np.average(f1s, weights=supports_w)) if (f1s and sum(supports_w) > 0) else None
    )

    return {
        "n_eval": int(cm_counts.sum()),
        "overall_accuracy": oa,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "miou": miou,
        "per_class": per_class,
        "confusion_matrix_counts": cm_counts.tolist(),
        "confusion_matrix_weighted": cm.tolist(),
    }


def compute_change_metrics(
    true_changed: np.ndarray,
    pred_changed: np.ndarray,
    sample_weights: np.ndarray | None = None,
) -> dict:
    """Binary change detection Precision, Recall, F1, and TP/FP/FN/TN counts + weights."""
    yt = np.asarray(true_changed, dtype=bool)
    yp = np.asarray(pred_changed, dtype=bool)
    w = np.ones(len(yt), dtype=np.float64) if sample_weights is None else np.asarray(sample_weights, dtype=np.float64)

    tp_m = yt & yp
    fp_m = (~yt) & yp
    fn_m = yt & (~yp)
    tn_m = (~yt) & (~yp)

    tp_w, fp_w, fn_w, tn_w = float(w[tp_m].sum()), float(w[fp_m].sum()), float(w[fn_m].sum()), float(w[tn_m].sum())
    return {
        "n_eval": int(len(yt)),
        "true_change_n": int(yt.sum()),
        "pred_change_n": int(yp.sum()),
        "counts": {"tp": int(tp_m.sum()), "fp": int(fp_m.sum()), "fn": int(fn_m.sum()), "tn": int(tn_m.sum())},
        "weights": {"tp": tp_w, "fp": fp_w, "fn": fn_w, "tn": tn_w},
        "precision": _safe_div(tp_w, tp_w + fp_w),
        "recall": _safe_div(tp_w, tp_w + fn_w),
        "f1": _safe_div(2 * tp_w, 2 * tp_w + fp_w + fn_w),
    }
