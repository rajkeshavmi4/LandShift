"""Train Random Forest candidates strictly on `train` geographic blocks (weak labels only).

Hard guarantees:
- NEVER loads val_sites.csv or test_sites_locked.csv.
- Asserts zero pixels from val, test, or buffer blocks enter training.
- Rebuilds WC==DW agreement weak labels locally (no GEE calls needed).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import rasterio
from sklearn.ensemble import RandomForestClassifier

from ml.config import REPO_ROOT, ProjectConfig, load_config
from ml.features import FEATURE_NAMES, build_feature_stack
from ml.split import SPLIT_TRAIN


def _load_anchor_samples(
    year: int,
    data_dir: Path,
    season: str,
    split_grid: np.ndarray,
    cfg: ProjectConfig,
    max_per_class: int,
    min_dw_conf: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """Sample class-balanced (X, y) from WC==DW agreement pixels inside SPLIT_TRAIN only."""
    ydir = data_dir / season / str(year)
    s2 = np.transpose(rasterio.open(ydir / "s2_bands.tif").read(), (1, 2, 0)).astype(np.float32)
    wc = rasterio.open(ydir / "worldcover_6.tif").read(1)
    dw = rasterio.open(ydir / "dw_class.tif").read(1)
    conf = rasterio.open(ydir / "dw_conf.tif").read(1)
    n_obs = rasterio.open(ydir / "n_obs.tif").read(1)

    min_obs = cfg.seasons.masking.min_clear_obs
    train_mask = split_grid == SPLIT_TRAIN
    valid_feats = np.all(np.isfinite(s2), axis=-1)
    agree_mask = (
        train_mask
        & valid_feats
        & (n_obs >= min_obs)
        & (wc != cfg.classes.ignore_value)
        & (dw != cfg.classes.ignore_value)
        & (wc == dw)
        & (conf >= min_dw_conf)
    )

    feats = build_feature_stack(s2)  # (H, W, 16)
    xs_list, ys_list = [], []
    counts: dict[str, int] = {}

    for cdef in cfg.classes.classes:
        rr, cc = np.where(agree_mask & (wc == cdef.id))
        if len(rr) == 0:
            counts[cdef.key] = 0
            continue
        # Double-check zero non-train leakage
        assert np.all(split_grid[rr, cc] == SPLIT_TRAIN), "Leakage into training sample!"
        k = min(max_per_class, len(rr))
        picks = rng.choice(len(rr), size=k, replace=False)
        rr_p, cc_p = rr[picks], cc[picks]
        x_cls = feats[rr_p, cc_p, :]
        ok = np.all(np.isfinite(x_cls), axis=-1)
        x_cls = x_cls[ok]
        y_cls = np.full(len(x_cls), cdef.id, dtype=np.uint8)
        xs_list.append(x_cls)
        ys_list.append(y_cls)
        counts[cdef.key] = int(len(x_cls))

    return np.concatenate(xs_list, axis=0), np.concatenate(ys_list, axis=0), counts


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Random Forest candidates on TRAIN blocks only")
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data" / "precomputed")
    parser.add_argument("--splits-dir", type=Path, default=REPO_ROOT / "data" / "splits")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "artifacts" / "models")
    parser.add_argument("--season", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cfg = load_config()
    season = args.season or cfg.seasons.default_season
    split_grid = rasterio.open(args.splits_dir / "split_grid.tif").read(1).astype(np.int8)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Train a clean grid of principled RF candidates (all strictly on TRAIN weak labels)
    candidates: list[dict[str, Any]] = [
        {
            "name": "rf_anchor2020_2021_d20_bal",
            "years": [2020, 2021],
            "max_per_class_per_year": 25000,
            "min_dw_conf": 0.0,
            "rf_params": {"n_estimators": 200, "max_depth": 20, "min_samples_leaf": 5, "class_weight": "balanced_subsample"},
        },
        {
            "name": "rf_anchor2020_2021_d16_unw",
            "years": [2020, 2021],
            "max_per_class_per_year": 25000,
            "min_dw_conf": 0.0,
            "rf_params": {"n_estimators": 200, "max_depth": 16, "min_samples_leaf": 8, "class_weight": None},
        },
        {
            "name": "rf_anchor2020_2021_d24_leaf3",
            "years": [2020, 2021],
            "max_per_class_per_year": 30000,
            "min_dw_conf": 0.0,
            "rf_params": {"n_estimators": 250, "max_depth": 24, "min_samples_leaf": 3, "class_weight": "balanced_subsample"},
        },
        {
            "name": "rf_anchor2020_only_d20_bal",
            "years": [2020],
            "max_per_class_per_year": 35000,
            "min_dw_conf": 0.0,
            "rf_params": {"n_estimators": 200, "max_depth": 20, "min_samples_leaf": 5, "class_weight": "balanced_subsample"},
        },
    ]

    summary = []
    for idx, cand in enumerate(candidates):
        rng = np.random.default_rng(args.seed + idx)
        t0 = time.time()
        xs_all, ys_all = [], []
        counts_by_year = {}
        for yr in cand["years"]:
            xy, yy, cnts = _load_anchor_samples(
                year=yr,
                data_dir=args.data_dir,
                season=season,
                split_grid=split_grid,
                cfg=cfg,
                max_per_class=cand["max_per_class_per_year"],
                min_dw_conf=cand["min_dw_conf"],
                rng=rng,
            )
            xs_all.append(xy)
            ys_all.append(yy)
            counts_by_year[str(yr)] = cnts

        X_train = np.concatenate(xs_all, axis=0)
        y_train = np.concatenate(ys_all, axis=0)

        clf = RandomForestClassifier(
            **cand["rf_params"],
            n_jobs=-1,
            random_state=args.seed,
            max_features="sqrt",
        )
        clf.fit(X_train, y_train)
        dt = time.time() - t0

        out_path = args.out_dir / f"{cand['name']}.joblib"
        joblib.dump(
            {
                "name": cand["name"],
                "model": clf,
                "feature_names": list(FEATURE_NAMES),
                "class_keys": [c.key for c in cfg.classes.classes],
                "train_years": cand["years"],
                "train_counts_by_year": counts_by_year,
                "total_train_samples": int(len(y_train)),
                "rf_params": cand["rf_params"],
            },
            out_path,
            compress=3,
        )

        # Feature importances (top 6)
        imps = sorted(zip(FEATURE_NAMES, clf.feature_importances_), key=lambda t: t[1], reverse=True)
        print(f"[trained] {cand['name']}: n={len(y_train)}, time={dt:.1f}s, counts={counts_by_year}")
        print(f"          top features: {[(k, round(float(v), 3)) for k, v in imps[:6]]}")
        summary.append(
            {
                "name": cand["name"],
                "path": str(out_path),
                "total_train_samples": int(len(y_train)),
                "train_counts_by_year": counts_by_year,
                "train_time_s": round(dt, 2),
                "rf_params": cand["rf_params"],
                "top_features": [{"feature": k, "importance": round(float(v), 4)} for k, v in imps],
            }
        )

    manifest_path = args.out_dir / "rf_candidates.json"
    manifest_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved {len(summary)} RF candidates -> {manifest_path}")


if __name__ == "__main__":
    main()
