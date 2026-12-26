"""Typed configuration loader for LandShift YAML configs."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_DIR = REPO_ROOT / "config"


@dataclass(frozen=True)
class ClassDef:
    id: int
    key: str
    label: str
    color: str
    description: str
    worldcover_codes: tuple[int, ...]
    dynamicworld_codes: tuple[int, ...]


@dataclass(frozen=True)
class ClassesConfig:
    ignore_value: int
    nodata_value: int
    classes: tuple[ClassDef, ...]
    excluded_worldcover_codes: tuple[int, ...]
    excluded_dynamicworld_codes: tuple[int, ...]
    require_wc_dw_agreement: bool
    min_dw_confidence_anchor: float
    min_dw_confidence_other: float
    anchor_worldcover_assets: dict[int, str]

    @property
    def num_classes(self) -> int:
        return len(self.classes)

    @property
    def labels_by_id(self) -> dict[int, str]:
        return {c.id: c.label for c in self.classes}

    @property
    def keys_by_id(self) -> dict[int, str]:
        return {c.id: c.key for c in self.classes}

    @property
    def colors_by_id(self) -> dict[int, str]:
        return {c.id: c.color for c in self.classes}


@dataclass(frozen=True)
class SplitConfig:
    block_size_m: int
    buffer_m: int
    seed: int
    ratios: dict[str, float]


@dataclass(frozen=True)
class AOIConfig:
    name: str
    display_name: str
    country: str
    bbox_wgs84: dict[str, float]
    boundary_geojson: str | None
    crs_metric: str
    pixel_size_m: int
    min_area_ha: float
    max_area_ha: float
    min_change_patch_ha: float
    mmu_connectivity: int
    default_conf_threshold: float
    split: SplitConfig


@dataclass(frozen=True)
class SeasonDef:
    key: str
    label: str
    start_mmdd: str
    end_mmdd: str
    rationale: str


@dataclass(frozen=True)
class MaskingConfig:
    s2_collection: str
    cs_plus_collection: str
    dynamic_world_collection: str
    cs_band: str
    cs_clear_threshold: float
    scl_exclude_classes: tuple[int, ...]
    reflectance_scale: float
    min_clear_obs: int
    max_scene_cloud_pct: int
    bands_10m: tuple[str, ...]
    bands_20m: tuple[str, ...]
    tile_size_px: int

    @property
    def all_spectral_bands(self) -> tuple[str, ...]:
        ordered = ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12"]
        available = set(self.bands_10m) | set(self.bands_20m)
        return tuple(b for b in ordered if b in available)


@dataclass(frozen=True)
class SeasonsConfig:
    default_season: str
    years: tuple[int, ...]
    paired_validation_years: tuple[int, int]
    seasons: dict[str, SeasonDef]
    masking: MaskingConfig

    def get_season(self, key: str | None = None) -> SeasonDef:
        k = key or self.default_season
        if k not in self.seasons:
            raise ValueError(f"Unknown season '{k}'. Available: {sorted(self.seasons)}")
        return self.seasons[k]


@dataclass(frozen=True)
class ProjectConfig:
    aoi: AOIConfig
    classes: ClassesConfig
    seasons: SeasonsConfig


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Config file must contain a YAML mapping: {path}")
    return data


def load_config(config_dir: Path | str = DEFAULT_CONFIG_DIR) -> ProjectConfig:
    cdir = Path(config_dir)
    aoi_raw = _load_yaml(cdir / "aoi.yaml")
    cls_raw = _load_yaml(cdir / "classes.yaml")
    sea_raw = _load_yaml(cdir / "seasons.yaml")

    split_raw = aoi_raw["split"]
    ratios = {k: float(v) for k, v in split_raw["ratios"].items()}
    if abs(sum(ratios.values()) - 1.0) > 1e-6:
        raise ValueError(f"Split ratios must sum to 1.0, got {ratios}")

    aoi = AOIConfig(
        name=aoi_raw["name"],
        display_name=aoi_raw["display_name"],
        country=aoi_raw["country"],
        bbox_wgs84={k: float(v) for k, v in aoi_raw["bbox_wgs84"].items()},
        boundary_geojson=aoi_raw.get("boundary_geojson"),
        crs_metric=aoi_raw["crs_metric"],
        pixel_size_m=int(aoi_raw["pixel_size_m"]),
        min_area_ha=float(aoi_raw["min_area_ha"]),
        max_area_ha=float(aoi_raw["max_area_ha"]),
        min_change_patch_ha=float(aoi_raw["min_change_patch_ha"]),
        mmu_connectivity=int(aoi_raw.get("mmu_connectivity", 8)),
        default_conf_threshold=float(aoi_raw["default_conf_threshold"]),
        split=SplitConfig(
            block_size_m=int(split_raw["block_size_m"]),
            buffer_m=int(split_raw["buffer_m"]),
            seed=int(split_raw["seed"]),
            ratios=ratios,
        ),
    )

    class_defs = tuple(
        ClassDef(
            id=int(item["id"]),
            key=str(item["key"]),
            label=str(item["label"]),
            color=str(item["color"]),
            description=str(item["description"]),
            worldcover_codes=tuple(int(c) for c in item["worldcover_codes"]),
            dynamicworld_codes=tuple(int(c) for c in item["dynamicworld_codes"]),
        )
        for item in cls_raw["classes"]
    )
    expected_ids = list(range(len(class_defs)))
    if [c.id for c in class_defs] != expected_ids:
        raise ValueError(f"Class IDs must be contiguous starting at 0, got {[c.id for c in class_defs]}")

    wl_raw = cls_raw["weak_labels"]
    classes = ClassesConfig(
        ignore_value=int(cls_raw["ignore_value"]),
        nodata_value=int(cls_raw["nodata_value"]),
        classes=class_defs,
        excluded_worldcover_codes=tuple(int(c) for c in cls_raw["excluded"]["worldcover_codes"]),
        excluded_dynamicworld_codes=tuple(int(c) for c in cls_raw["excluded"]["dynamicworld_codes"]),
        require_wc_dw_agreement=bool(wl_raw["require_wc_dw_agreement"]),
        min_dw_confidence_anchor=float(wl_raw["min_dw_confidence_anchor"]),
        min_dw_confidence_other=float(wl_raw["min_dw_confidence_other"]),
        anchor_worldcover_assets={int(k): str(v) for k, v in wl_raw["anchor_worldcover_assets"].items()},
    )

    season_defs = {
        k: SeasonDef(
            key=k,
            label=str(v["label"]),
            start_mmdd=str(v["start_mmdd"]),
            end_mmdd=str(v["end_mmdd"]),
            rationale=str(v["rationale"]),
        )
        for k, v in sea_raw["seasons"].items()
    }
    m_raw = sea_raw["masking"]
    masking = MaskingConfig(
        s2_collection=str(m_raw["s2_collection"]),
        cs_plus_collection=str(m_raw["cs_plus_collection"]),
        dynamic_world_collection=str(m_raw["dynamic_world_collection"]),
        cs_band=str(m_raw["cs_band"]),
        cs_clear_threshold=float(m_raw["cs_clear_threshold"]),
        scl_exclude_classes=tuple(int(c) for c in m_raw["scl_exclude_classes"]),
        reflectance_scale=float(m_raw["reflectance_scale"]),
        min_clear_obs=int(m_raw["min_clear_obs"]),
        max_scene_cloud_pct=int(m_raw["max_scene_cloud_pct"]),
        bands_10m=tuple(str(b) for b in m_raw["bands_10m"]),
        bands_20m=tuple(str(b) for b in m_raw["bands_20m"]),
        tile_size_px=int(m_raw.get("tile_size_px", 512)),
    )
    pv = tuple(int(y) for y in sea_raw["paired_validation_years"])
    if len(pv) != 2 or pv[0] == pv[1]:
        raise ValueError(f"paired_validation_years must have 2 distinct years, got {pv}")

    seasons = SeasonsConfig(
        default_season=str(sea_raw["default_season"]),
        years=tuple(int(y) for y in sea_raw["years"]),
        paired_validation_years=(pv[0], pv[1]),
        seasons=season_defs,
        masking=masking,
    )
    seasons.get_season()  # Validate default season exists

    return ProjectConfig(aoi=aoi, classes=classes, seasons=seasons)
