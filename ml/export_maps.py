"""Export versioned 2019-2026 class/confidence COGs for the frozen winning model."""

from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import rasterio

from ml.config import REPO_ROOT, load_config
from ml.eval_val import _predict_rf_full_grid


def main() -> None:
    parser = argparse.ArgumentParser(description="Export yearly maps (2019-2026) for frozen winning model")
    parser.add_argument("--freeze-manifest", type=Path, default=REPO_ROOT / "artifacts" / "freeze_manifest.json")
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data" / "precomputed")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "data" / "maps")
    args = parser.parse_args()

    freeze = json.loads(args.freeze_manifest.read_text(encoding="utf-8"))
    cfg = load_config()
    season = freeze["season"]
    model_name = freeze["selected_model"]
    model_path = freeze.get("selected_model_path")

    model = None
    if model_name != "raw_dynamic_world":
        model = joblib.load(model_path)["model"]

    ver_dir = args.out_dir / model_name
    ver_dir.mkdir(parents=True, exist_ok=True)
    exported_years = []

    for yr in cfg.seasons.years:
        ydir = args.data_dir / season / str(yr)
        out_yr = ver_dir / str(yr)
        out_yr.mkdir(parents=True, exist_ok=True)

        with rasterio.open(ydir / "s2_bands.tif") as src:
            profile = dict(src.profile)
            s2 = np.transpose(src.read(), (1, 2, 0)).astype(np.float32)
        n_obs = rasterio.open(ydir / "n_obs.tif").read(1)

        if model is None:
            shutil.copy2(ydir / "dw_class.tif", out_yr / "pred_class.tif")
            shutil.copy2(ydir / "dw_conf.tif", out_yr / "pred_conf.tif")
        else:
            valid = (n_obs >= cfg.seasons.masking.min_clear_obs) & np.all(np.isfinite(s2), axis=-1)
            pred_cls, pred_conf = _predict_rf_full_grid(model, s2, valid)
            cls_prof = dict(profile, count=1, dtype="uint8", nodata=cfg.classes.ignore_value, compress="DEFLATE", predictor=2)
            cf_prof = dict(profile, count=1, dtype="float32", nodata=0.0, compress="DEFLATE", predictor=3)
            with rasterio.open(out_yr / "pred_class.tif", "w", **cls_prof) as dst:
                dst.write(pred_cls, 1)
                dst.set_band_description(1, f"{model_name}_class_6")
            with rasterio.open(out_yr / "pred_conf.tif", "w", **cf_prof) as dst:
                dst.write(pred_conf, 1)
                dst.set_band_description(1, f"{model_name}_confidence")

        exported_years.append(yr)
        print(f"[exported] {model_name} -> {out_yr}")

    meta = {
        "model_name": model_name,
        "season": season,
        "years": exported_years,
        "confidence_threshold": freeze["confidence_threshold"],
        "min_change_patch_ha": freeze["min_change_patch_ha"],
        "exported_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    (ver_dir / "maps_manifest.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Exported {len(exported_years)} yearly maps for {model_name}.")


if __name__ == "__main__":
    main()
