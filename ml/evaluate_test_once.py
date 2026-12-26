"""One-shot evaluation on the STRICTLY LOCKED `test` set.

Refuses to run unless:
  1. artifacts/freeze_manifest.json exists (model + tau + MMU frozen from val ONLY)
  2. data/validation/test_sites_locked.geojson matches test_sites_locked.sha256
  3. artifacts/test_evaluated_once.lock does NOT exist yet

Evaluates the frozen winning model (plus raw Dynamic World side-by-side for
transparency, WITHOUT altering the frozen model choice) and writes a permanent lock.
"""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import rasterio

from ml.config import REPO_ROOT, load_config
from ml.eval_val import _fmt, _predict_rf_full_grid, evaluate_predictions_on_sites
from ml.features import compute_indices
from ml.metrics import compute_overlap_adjusted_weights
from ml.split import SPLIT_TEST, sha256_file, verify_test_lock


def main() -> None:
    parser = argparse.ArgumentParser(description="ONE-SHOT evaluation on strictly locked test set")
    parser.add_argument("--freeze-manifest", type=Path, default=REPO_ROOT / "artifacts" / "freeze_manifest.json")
    parser.add_argument("--lock-out", type=Path, default=REPO_ROOT / "artifacts" / "test_evaluated_once.lock")
    parser.add_argument("--out-json", type=Path, default=REPO_ROOT / "artifacts" / "test_eval_final.json")
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data" / "precomputed")
    parser.add_argument("--splits-dir", type=Path, default=REPO_ROOT / "data" / "splits")
    parser.add_argument("--test-csv", type=Path, default=REPO_ROOT / "data" / "validation" / "test_sites_locked.csv")
    parser.add_argument("--test-geojson", type=Path, default=REPO_ROOT / "data" / "validation" / "test_sites_locked.geojson")
    parser.add_argument("--test-sha", type=Path, default=REPO_ROOT / "data" / "validation" / "test_sites_locked.sha256")
    args = parser.parse_args()

    if not args.freeze_manifest.exists():
        raise SystemExit(f"REFUSED: {args.freeze_manifest} does not exist. Freeze model & thresholds on `val` first.")
    if args.lock_out.exists():
        raise SystemExit(f"REFUSED: {args.lock_out} already exists. Test set has ALREADY been evaluated once.")
    if not verify_test_lock(args.test_geojson, args.test_sha):
        raise SystemExit("REFUSED: test_sites_locked.geojson SHA-256 verification failed!")

    freeze = json.loads(args.freeze_manifest.read_text(encoding="utf-8"))
    cfg = load_config()
    season = freeze["season"]
    y1, y2 = freeze["paired_years"]
    tau_frozen = float(freeze["confidence_threshold"])
    mmu_ha = float(freeze["min_change_patch_ha"])
    winner_name = freeze["selected_model"]
    winner_path = freeze.get("selected_model_path")

    with args.test_csv.open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert all(r["split"] == "test" for r in rows)
    complete = [r for r in rows if r.get("label_t1", "").strip() and r.get("label_t2", "").strip()]
    if len(complete) < len(rows):
        raise SystemExit(
            f"REFUSED: test CSV is only {len(complete)}/{len(rows)} labelled. Finish labelling all test sites first."
        )

    d1, d2 = args.data_dir / season / str(y1), args.data_dir / season / str(y2)
    b1 = np.transpose(rasterio.open(d1 / "s2_bands.tif").read(), (1, 2, 0)).astype(np.float32)
    b2 = np.transpose(rasterio.open(d2 / "s2_bands.tif").read(), (1, 2, 0)).astype(np.float32)
    n1 = rasterio.open(d1 / "n_obs.tif").read(1)
    n2 = rasterio.open(d2 / "n_obs.tif").read(1)
    wc_2020 = rasterio.open(d1 / "worldcover_6.tif").read(1)
    split_grid = rasterio.open(args.splits_dir / "split_grid.tif").read(1).astype(np.int8)

    idx1, idx2 = compute_indices(b1), compute_indices(b2)
    spec_delta = np.abs(idx2[..., 0] - idx1[..., 0]) + np.abs(idx2[..., 3] - idx1[..., 3])
    eligible = (
        (split_grid == SPLIT_TEST)
        & (n1 >= cfg.seasons.masking.min_clear_obs)
        & (n2 >= cfg.seasons.masking.min_clear_obs)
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
        if r["stratum"].startswith("class_") and in_top5:
            stage1_in_top5 += 1
        item = dict(r)
        item["_in_top5"] = in_top5
        item["_wc_class_key"] = id_to_key.get(int(wc_2020[rr, cc]), "ignore")
        enriched.append(item)

    weights = compute_overlap_adjusted_weights(enriched, class_pop, top5_pop, stage1_in_top5)

    # Evaluate raw Dynamic World + frozen winner (if different)
    dw1_c, dw1_cf = rasterio.open(d1 / "dw_class.tif").read(1), rasterio.open(d1 / "dw_conf.tif").read(1)
    dw2_c, dw2_cf = rasterio.open(d2 / "dw_class.tif").read(1), rasterio.open(d2 / "dw_conf.tif").read(1)
    dw_eval = evaluate_predictions_on_sites(
        "raw_dynamic_world", dw1_c, dw1_cf, dw2_c, dw2_cf, n1, n2, enriched, weights, cfg, [0.0, tau_frozen], mmu_ha
    )

    evals = {"raw_dynamic_world": dw_eval}
    if winner_name != "raw_dynamic_world":
        bundle = joblib.load(winner_path)
        valid1 = (n1 >= cfg.seasons.masking.min_clear_obs) & np.all(np.isfinite(b1), axis=-1)
        valid2 = (n2 >= cfg.seasons.masking.min_clear_obs) & np.all(np.isfinite(b2), axis=-1)
        p1, cf1 = _predict_rf_full_grid(bundle["model"], b1, valid1)
        p2, cf2 = _predict_rf_full_grid(bundle["model"], b2, valid2)
        evals[winner_name] = evaluate_predictions_on_sites(
            winner_name, p1, cf1, p2, cf2, n1, n2, enriched, weights, cfg, [0.0, tau_frozen], mmu_ha
        )

    out_payload = {
        "split": "test_locked_once",
        "frozen_manifest": freeze,
        "test_geojson_sha256": sha256_file(args.test_geojson),
        "test_csv_sha256": sha256_file(args.test_csv),
        "weight_meta": {
            "eligible_pixels": int(eligible.sum()),
            "class_pop_counts": class_pop,
            "top5_pop_count": top5_pop,
            "top5_threshold": round(thresh95, 4),
            "stage1_overlap_in_top5": stage1_in_top5,
        },
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "results": evals,
    }
    args.out_json.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    args.lock_out.write_text(
        json.dumps(
            {
                "evaluated_at_utc": out_payload["evaluated_at_utc"],
                "out_json_sha256": sha256_file(args.out_json),
                "selected_model": winner_name,
                "confidence_threshold": tau_frozen,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"ONE-SHOT TEST COMPLETE. Lock written to {args.lock_out}")
    for name, r in evals.items():
        s = r["summary"]
        print(
            f"  {name:<28s} w_mF1={s['mean_macro_f1_weighted']:.3f} w_mIoU={s['mean_miou_weighted']:.3f} "
            f"w_ChgF1={_fmt(s['change_raw_f1_w'])} u_ChgF1={_fmt(s['change_raw_f1_u'])}"
        )


if __name__ == "__main__":
    main()
