"""Evaluate Random Forest candidates vs. raw Dynamic World strictly on `val_sites.csv`.

Hard guarantees:
- NEVER opens or reads test_sites_locked.csv or test_blocks_locked.json.
- Computes EXACT overlap-adjusted Horvitz-Thompson sampling weights (w_i = 1 / pi_i).
- Reports BOTH area-weighted (design-unbiased) AND unweighted sample metrics + counts.
- Reports static per-class F1/IoU/CM for 2020 and 2025, AND binary/per-transition change
  Precision/Recall/F1 both RAW and post-0.5 ha MMU filter!
- Sweeps confidence threshold tau strictly on `val`.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import rasterio

from ml.config import REPO_ROOT, ProjectConfig, load_config
from ml.features import build_feature_stack, compute_indices
from ml.metrics import (
    apply_mmu_filter,
    compute_change_metrics,
    compute_overlap_adjusted_weights,
    compute_static_metrics,
)
from ml.split import SPLIT_VAL


def _load_val_rows_and_weights(
    val_csv: Path,
    b1: np.ndarray,
    b2: np.ndarray,
    n1: np.ndarray,
    n2: np.ndarray,
    wc_2020: np.ndarray,
    split_grid: np.ndarray,
    cfg: ProjectConfig,
) -> tuple[list[dict[str, Any]], np.ndarray, dict[str, Any]]:
    with val_csv.open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))

    # Safety assertion: NEVER accidentally point at test CSV
    assert all(r["split"] == "val" for r in rows), "eval_val.py only accepts split='val'!"

    idx1 = compute_indices(b1)
    idx2 = compute_indices(b2)
    spec_delta = np.abs(idx2[..., 0] - idx1[..., 0]) + np.abs(idx2[..., 3] - idx1[..., 3])
    min_obs = cfg.seasons.masking.min_clear_obs
    eligible = (
        (split_grid == SPLIT_VAL)
        & (n1 >= min_obs)
        & (n2 >= min_obs)
        & np.all(np.isfinite(b1), axis=-1)
        & np.all(np.isfinite(b2), axis=-1)
    )
    thresh95 = float(np.nanpercentile(spec_delta[eligible], 95))
    top5_mask = eligible & (spec_delta >= thresh95)

    id_to_key = cfg.classes.keys_by_id
    class_pop = {c.key: int((eligible & (wc_2020 == c.id)).sum()) for c in cfg.classes.classes}
    top5_pop = int(top5_mask.sum())

    enriched = []
    stage1_in_top5 = 0
    for r in rows:
        rr, cc = int(r["row"]), int(r["col"])
        in_top5 = bool(top5_mask[rr, cc])
        wc_id = int(wc_2020[rr, cc])
        if r["stratum"].startswith("class_") and in_top5:
            stage1_in_top5 += 1
        item = dict(r)
        item["_in_top5"] = in_top5
        item["_wc_class_key"] = id_to_key.get(wc_id, "ignore")
        enriched.append(item)

    weights = compute_overlap_adjusted_weights(
        strata_rows=enriched,
        class_pop_counts=class_pop,
        top5_pop_count=top5_pop,
        top5_overlap_with_class=stage1_in_top5,
    )
    weight_meta = {
        "eligible_pixels": int(eligible.sum()),
        "class_pop_counts": class_pop,
        "top5_pop_count": top5_pop,
        "top5_threshold": round(thresh95, 4),
        "stage1_overlap_in_top5": stage1_in_top5,
        "weight_min": round(float(weights.min()), 2),
        "weight_median": round(float(np.median(weights)), 2),
        "weight_max": round(float(weights.max()), 2),
        "weight_sum": round(float(weights.sum()), 1),
    }
    return enriched, weights, weight_meta


def _predict_rf_full_grid(model: Any, bands_hwc: np.ndarray, valid_mask: np.ndarray, batch_size: int = 200000) -> tuple[np.ndarray, np.ndarray]:
    """Predict 6-class map and max probability confidence across the full raster."""
    h, w, _ = bands_hwc.shape
    pred = np.full((h, w), 255, dtype=np.uint8)
    conf = np.zeros((h, w), dtype=np.float32)

    feats = build_feature_stack(bands_hwc)
    ok = valid_mask & np.all(np.isfinite(feats), axis=-1)
    rr, cc = np.where(ok)
    if len(rr) == 0:
        return pred, conf

    X = feats[rr, cc, :]
    out_cls = np.empty(len(rr), dtype=np.uint8)
    out_conf = np.empty(len(rr), dtype=np.float32)
    classes_arr = np.asarray(model.classes_, dtype=np.uint8)

    for start in range(0, len(rr), batch_size):
        end = min(len(rr), start + batch_size)
        probs = model.predict_proba(X[start:end])
        best_idx = np.argmax(probs, axis=1)
        out_cls[start:end] = classes_arr[best_idx]
        out_conf[start:end] = probs[np.arange(len(best_idx)), best_idx].astype(np.float32)

    pred[rr, cc] = out_cls
    conf[rr, cc] = out_conf
    return pred, conf


def evaluate_predictions_on_sites(
    model_name: str,
    pred_t1: np.ndarray,
    conf_t1: np.ndarray,
    pred_t2: np.ndarray,
    conf_t2: np.ndarray,
    n1: np.ndarray,
    n2: np.ndarray,
    rows: list[dict[str, Any]],
    weights: np.ndarray,
    cfg: ProjectConfig,
    conf_thresholds: list[float],
    mmu_ha: float = 0.5,
) -> dict[str, Any]:
    """Compute complete static + change (raw & MMU) + confidence sweep metrics."""
    class_keys = [c.key for c in cfg.classes.classes]
    key_to_id = {k: i for i, k in enumerate(class_keys)}

    rr = np.array([int(r["row"]) for r in rows], dtype=np.int64)
    cc = np.array([int(r["col"]) for r in rows], dtype=np.int64)

    yt1_str = [r["label_t1"].strip() for r in rows]
    yt2_str = [r["label_t2"].strip() for r in rows]
    m_t1 = np.array([s in key_to_id for s in yt1_str], dtype=bool)
    m_t2 = np.array([s in key_to_id for s in yt2_str], dtype=bool)
    m_both = m_t1 & m_t2

    yt1 = np.array([key_to_id.get(s, 255) for s in yt1_str], dtype=np.int64)
    yt2 = np.array([key_to_id.get(s, 255) for s in yt2_str], dtype=np.int64)
    yp1 = pred_t1[rr, cc].astype(np.int64)
    yp2 = pred_t2[rr, cc].astype(np.int64)
    c_chg_full = np.minimum(conf_t1, conf_t2)
    c_chg = c_chg_full[rr, cc]

    static_t1_w = compute_static_metrics(yt1[m_t1], yp1[m_t1], class_keys, sample_weights=weights[m_t1])
    static_t1_u = compute_static_metrics(yt1[m_t1], yp1[m_t1], class_keys, sample_weights=None)
    static_t2_w = compute_static_metrics(yt2[m_t2], yp2[m_t2], class_keys, sample_weights=weights[m_t2])
    static_t2_u = compute_static_metrics(yt2[m_t2], yp2[m_t2], class_keys, sample_weights=None)

    true_changed = (yt1 != yt2)[m_both]
    w_both = weights[m_both]
    pred_changed_raw = (yp1 != yp2)[m_both]

    chg_raw_w = compute_change_metrics(true_changed, pred_changed_raw, sample_weights=w_both)
    chg_raw_u = compute_change_metrics(true_changed, pred_changed_raw, sample_weights=None)

    # Full-grid MMU filter at tau=0.0 (to isolate pure 0.5 ha MMU effect vs confidence threshold)
    mmu0 = apply_mmu_filter(
        pred_t1, pred_t2, c_chg_full, n1, n2,
        conf_threshold=0.0,
        min_change_patch_ha=mmu_ha,
        pixel_size_m=cfg.aoi.pixel_size_m,
        min_clear_obs=cfg.seasons.masking.min_clear_obs,
        connectivity=cfg.aoi.mmu_connectivity,
    )
    pred_changed_mmu0 = mmu0["kept_change"][rr[m_both], cc[m_both]]
    chg_mmu0_w = compute_change_metrics(true_changed, pred_changed_mmu0, sample_weights=w_both)
    chg_mmu0_u = compute_change_metrics(true_changed, pred_changed_mmu0, sample_weights=None)

    # Per-transition precision/recall for top human transitions (unweighted counts + weighted P/R)
    trans_stats = {}
    true_trans_pairs = [f"{class_keys[t1]}->{class_keys[t2]}" for t1, t2 in zip(yt1[m_both], yt2[m_both]) if t1 != t2]
    for pair, cnt in Counter(true_trans_pairs).most_common(6):
        k1_s, k2_s = pair.split("->")
        k1, k2 = key_to_id[k1_s], key_to_id[k2_s]
        yt_p = (yt1[m_both] == k1) & (yt2[m_both] == k2)
        yp_p = (yp1[m_both] == k1) & (yp2[m_both] == k2)
        trans_stats[pair] = {
            "weighted": compute_change_metrics(yt_p, yp_p, sample_weights=w_both),
            "unweighted": compute_change_metrics(yt_p, yp_p, sample_weights=None),
        }

    # Confidence threshold sweep (with MMU applied at each tau!)
    sweep = []
    for tau in conf_thresholds:
        mmu_t = apply_mmu_filter(
            pred_t1, pred_t2, c_chg_full, n1, n2,
            conf_threshold=tau,
            min_change_patch_ha=mmu_ha,
            pixel_size_m=cfg.aoi.pixel_size_m,
            min_clear_obs=cfg.seasons.masking.min_clear_obs,
            connectivity=cfg.aoi.mmu_connectivity,
        )
        unc_m = mmu_t["uncertain"][rr[m_both], cc[m_both]]
        kept_m = mmu_t["kept_change"][rr[m_both], cc[m_both]]
        conf_idx = ~unc_m
        # Two views: (a) abstaining on uncertain (metrics on confident sites only),
        # (b) treating uncertain as "no reported change" over all 188 sites
        cm_abst_w = compute_change_metrics(true_changed[conf_idx], kept_m[conf_idx], sample_weights=w_both[conf_idx]) if np.any(conf_idx) else None
        cm_abst_u = compute_change_metrics(true_changed[conf_idx], kept_m[conf_idx], sample_weights=None) if np.any(conf_idx) else None
        cm_all_u = compute_change_metrics(true_changed, kept_m, sample_weights=None)
        cm_all_w = compute_change_metrics(true_changed, kept_m, sample_weights=w_both)
        sweep.append(
            {
                "tau": tau,
                "uncertain_n": int(unc_m.sum()),
                "uncertain_pct": round(float(np.mean(unc_m) * 100.0), 1),
                "confident_n": int(conf_idx.sum()),
                "change_confident_only_weighted": cm_abst_w,
                "change_confident_only_unweighted": cm_abst_u,
                "change_all_sites_weighted": cm_all_w,
                "change_all_sites_unweighted": cm_all_u,
            }
        )

    mean_macro_f1_w = 0.5 * ((static_t1_w["macro_f1"] or 0.0) + (static_t2_w["macro_f1"] or 0.0))
    mean_miou_w = 0.5 * ((static_t1_w["miou"] or 0.0) + (static_t2_w["miou"] or 0.0))
    mean_macro_f1_u = 0.5 * ((static_t1_u["macro_f1"] or 0.0) + (static_t2_u["macro_f1"] or 0.0))
    mean_miou_u = 0.5 * ((static_t1_u["miou"] or 0.0) + (static_t2_u["miou"] or 0.0))

    return {
        "model_name": model_name,
        "summary": {
            "mean_macro_f1_weighted": round(mean_macro_f1_w, 4),
            "mean_miou_weighted": round(mean_miou_w, 4),
            "mean_macro_f1_unweighted": round(mean_macro_f1_u, 4),
            "mean_miou_unweighted": round(mean_miou_u, 4),
            "t1_oa_weighted": static_t1_w["overall_accuracy"],
            "t2_oa_weighted": static_t2_w["overall_accuracy"],
            "t1_oa_unweighted": static_t1_u["overall_accuracy"],
            "t2_oa_unweighted": static_t2_u["overall_accuracy"],
            "change_raw_precision_w": chg_raw_w["precision"],
            "change_raw_recall_w": chg_raw_w["recall"],
            "change_raw_f1_w": chg_raw_w["f1"],
            "change_raw_precision_u": chg_raw_u["precision"],
            "change_raw_recall_u": chg_raw_u["recall"],
            "change_raw_f1_u": chg_raw_u["f1"],
            "change_mmu05_precision_w": chg_mmu0_w["precision"],
            "change_mmu05_recall_w": chg_mmu0_w["recall"],
            "change_mmu05_f1_w": chg_mmu0_w["f1"],
            "change_mmu05_precision_u": chg_mmu0_u["precision"],
            "change_mmu05_recall_u": chg_mmu0_u["recall"],
            "change_mmu05_f1_u": chg_mmu0_u["f1"],
        },
        "static_2020_weighted": static_t1_w,
        "static_2020_unweighted": static_t1_u,
        "static_2025_weighted": static_t2_w,
        "static_2025_unweighted": static_t2_u,
        "change_raw_weighted": chg_raw_w,
        "change_raw_unweighted": chg_raw_u,
        "change_mmu05_weighted": chg_mmu0_w,
        "change_mmu05_unweighted": chg_mmu0_u,
        "per_transition": trans_stats,
        "confidence_sweep": sweep,
    }


def _fmt(val: float | None) -> str:
    return f"{val:.3f}" if val is not None else "  n/a"


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate RF candidates vs raw Dynamic World on val_sites.csv ONLY")
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data" / "precomputed")
    parser.add_argument("--splits-dir", type=Path, default=REPO_ROOT / "data" / "splits")
    parser.add_argument("--val-csv", type=Path, default=REPO_ROOT / "data" / "validation" / "val_sites.csv")
    parser.add_argument("--models-dir", type=Path, default=REPO_ROOT / "artifacts" / "models")
    parser.add_argument("--out-json", type=Path, default=REPO_ROOT / "artifacts" / "val_comparison.json")
    parser.add_argument("--season", type=str, default=None)
    args = parser.parse_args()

    cfg = load_config()
    season = args.season or cfg.seasons.default_season
    y1, y2 = cfg.seasons.paired_validation_years
    d1, d2 = args.data_dir / season / str(y1), args.data_dir / season / str(y2)

    b1 = np.transpose(rasterio.open(d1 / "s2_bands.tif").read(), (1, 2, 0)).astype(np.float32)
    b2 = np.transpose(rasterio.open(d2 / "s2_bands.tif").read(), (1, 2, 0)).astype(np.float32)
    n1 = rasterio.open(d1 / "n_obs.tif").read(1)
    n2 = rasterio.open(d2 / "n_obs.tif").read(1)
    wc_2020 = rasterio.open(d1 / "worldcover_6.tif").read(1)
    split_grid = rasterio.open(args.splits_dir / "split_grid.tif").read(1).astype(np.int8)

    rows, weights, weight_meta = _load_val_rows_and_weights(
        args.val_csv, b1, b2, n1, n2, wc_2020, split_grid, cfg
    )
    print(f"Loaded {len(rows)} val sites (test split NOT touched). Weights meta: {weight_meta}")

    taus = [0.0, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70]
    results = []

    # 1) Raw Dynamic World baseline
    dw1_cls = rasterio.open(d1 / "dw_class.tif").read(1)
    dw1_conf = rasterio.open(d1 / "dw_conf.tif").read(1)
    dw2_cls = rasterio.open(d2 / "dw_class.tif").read(1)
    dw2_conf = rasterio.open(d2 / "dw_conf.tif").read(1)
    dw_res = evaluate_predictions_on_sites(
        "raw_dynamic_world", dw1_cls, dw1_conf, dw2_cls, dw2_conf, n1, n2, rows, weights, cfg, taus
    )
    results.append(dw_res)

    # 2) All trained RF candidates
    valid1 = (n1 >= cfg.seasons.masking.min_clear_obs) & np.all(np.isfinite(b1), axis=-1)
    valid2 = (n2 >= cfg.seasons.masking.min_clear_obs) & np.all(np.isfinite(b2), axis=-1)

    cand_list = json.loads((args.models_dir / "rf_candidates.json").read_text(encoding="utf-8"))
    for cinfo in cand_list:
        bundle = joblib.load(cinfo["path"])
        p1, cf1 = _predict_rf_full_grid(bundle["model"], b1, valid1)
        p2, cf2 = _predict_rf_full_grid(bundle["model"], b2, valid2)
        res = evaluate_predictions_on_sites(
            cinfo["name"], p1, cf1, p2, cf2, n1, n2, rows, weights, cfg, taus
        )
        results.append(res)

    print("\n=== VAL COMPARISON (WEIGHTED / AREA-UNBIASED) ===")
    print(f"{'Model':<30s} {'mF1':>6} {'mIoU':>6} {'OA20':>6} {'OA25':>6} {'ChgP':>6} {'ChgR':>6} {'ChgF1':>6} {'MMU_F1':>7}")
    for r in results:
        s = r["summary"]
        print(
            f"{r['model_name']:<30s} {s['mean_macro_f1_weighted']:>6.3f} {s['mean_miou_weighted']:>6.3f} "
            f"{_fmt(s['t1_oa_weighted']):>6} {_fmt(s['t2_oa_weighted']):>6} "
            f"{_fmt(s['change_raw_precision_w']):>6} {_fmt(s['change_raw_recall_w']):>6} "
            f"{_fmt(s['change_raw_f1_w']):>6} {_fmt(s['change_mmu05_f1_w']):>7}"
        )

    print("\n=== VAL COMPARISON (UNWEIGHTED SAMPLE) ===")
    print(f"{'Model':<30s} {'mF1':>6} {'mIoU':>6} {'OA20':>6} {'OA25':>6} {'ChgP':>6} {'ChgR':>6} {'ChgF1':>6} {'MMU_F1':>7}")
    for r in results:
        s = r["summary"]
        print(
            f"{r['model_name']:<30s} {s['mean_macro_f1_unweighted']:>6.3f} {s['mean_miou_unweighted']:>6.3f} "
            f"{_fmt(s['t1_oa_unweighted']):>6} {_fmt(s['t2_oa_unweighted']):>6} "
            f"{_fmt(s['change_raw_precision_u']):>6} {_fmt(s['change_raw_recall_u']):>6} "
            f"{_fmt(s['change_raw_f1_u']):>6} {_fmt(s['change_mmu05_f1_u']):>7}"
        )

    out_payload = {
        "split": "val",
        "paired_years": [y1, y2],
        "season": season,
        "mmu_ha": cfg.aoi.min_change_patch_ha,
        "weight_meta": weight_meta,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "models": results,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    print(f"\nSaved full val comparison -> {args.out_json}")


if __name__ == "__main__":
    main()
