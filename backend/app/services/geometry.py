"""Geometry validation & strict AOI containment checks in WGS84 and metric CRS."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any

from pyproj import Transformer
from shapely.geometry import MultiPolygon, Polygon, mapping, shape
from shapely.ops import transform as shapely_transform
from shapely.validation import make_valid

from backend.app.core.config import Settings
from ml.config import ProjectConfig


class AreaValidationError(ValueError):
    """Raised when a user-supplied GeoJSON area fails validation or leaves the v1 AOI."""


@dataclass(frozen=True)
class ValidatedArea:
    geom_wgs84: Polygon | MultiPolygon
    geojson_wgs84: dict[str, Any]
    area_ha: float
    vertex_count: int
    warnings: list[str]
    wkb_hash: str


def _extract_geometry(raw: dict[str, Any]) -> dict[str, Any]:
    gtype = raw.get("type")
    if gtype == "Feature":
        geom = raw.get("geometry")
        if not isinstance(geom, dict):
            raise AreaValidationError("GeoJSON Feature is missing a valid geometry object.")
        return geom
    if gtype == "FeatureCollection":
        features = raw.get("features")
        if not isinstance(features, list) or len(features) != 1:
            raise AreaValidationError(
                "FeatureCollection must contain exactly 1 Polygon or MultiPolygon feature."
            )
        geom = features[0].get("geometry")
        if not isinstance(geom, dict):
            raise AreaValidationError("GeoJSON FeatureCollection item is missing a valid geometry.")
        return geom
    if gtype in ("Polygon", "MultiPolygon"):
        return raw
    raise AreaValidationError(
        f"Unsupported GeoJSON type '{gtype}'. Provide a Polygon, MultiPolygon, Feature, or single-feature FeatureCollection."
    )


def _count_vertices(geom: Polygon | MultiPolygon) -> int:
    if isinstance(geom, Polygon):
        return len(geom.exterior.coords) + sum(len(r.coords) for r in geom.interiors)
    return sum(_count_vertices(p) for p in geom.geoms)


def get_default_aoi_polygon(pcfg: ProjectConfig) -> Polygon:
    b = pcfg.aoi.bbox_wgs84
    return Polygon(
        [
            (b["west"], b["south"]),
            (b["east"], b["south"]),
            (b["east"], b["north"]),
            (b["west"], b["north"]),
            (b["west"], b["south"]),
        ]
    )


def validate_area_geojson(
    raw_geojson: dict[str, Any],
    pcfg: ProjectConfig,
    settings: Settings,
) -> ValidatedArea:
    """Validate GeoJSON geometry, enforce strict AOI containment, and compute metric area (ha)."""
    geom_dict = _extract_geometry(raw_geojson)
    warnings: list[str] = []

    try:
        geom = shape(geom_dict)
    except Exception as exc:
        raise AreaValidationError(f"Could not parse GeoJSON geometry: {exc}") from exc

    if geom.is_empty:
        raise AreaValidationError("Geometry is empty.")

    if not geom.is_valid:
        repaired = make_valid(geom)
        if isinstance(repaired, (Polygon, MultiPolygon)):
            geom = repaired
            warnings.append("Minor self-intersection was automatically repaired.")
        else:
            # Extract polygonal parts if GeometryCollection
            polys = [g for g in getattr(repaired, "geoms", []) if isinstance(g, (Polygon, MultiPolygon)) and not g.is_empty]
            if not polys:
                raise AreaValidationError("Geometry is invalid and could not be repaired into a Polygon.")
            geom = polys[0] if len(polys) == 1 else MultiPolygon(
                [p for g in polys for p in (g.geoms if isinstance(g, MultiPolygon) else [g])]
            )
            warnings.append("Minor self-intersection was automatically repaired.")

    if not isinstance(geom, (Polygon, MultiPolygon)):
        raise AreaValidationError(f"Geometry must be Polygon or MultiPolygon, got {geom.geom_type}.")

    # Check WGS84 lon/lat bounds sanity
    minx, miny, maxx, maxy = geom.bounds
    if not (-180.0 <= minx <= maxx <= 180.0 and -90.0 <= miny <= maxy <= 90.0):
        raise AreaValidationError(
            "Coordinates appear outside WGS84 (EPSG:4326) lon/lat range. Please supply WGS84 GeoJSON."
        )

    vcount = _count_vertices(geom)
    if vcount > settings.max_vertices:
        raise AreaValidationError(
            f"Geometry has {vcount} vertices, exceeding the limit of {settings.max_vertices}."
        )

    # Strict AOI containment check (tiny epsilon buffer for floating-point edge clicks)
    aoi_poly = get_default_aoi_polygon(pcfg)
    if not aoi_poly.buffer(1e-6).contains(geom):
        raise AreaValidationError(
            f"Selected area extends outside the precomputed v1 coverage boundary ({pcfg.aoi.display_name}). "
            "Draw or upload a polygon strictly within the dashed boundary on the map."
        )

    # Exact metric area in configured UTM CRS (EPSG:32643)
    tr = Transformer.from_crs("EPSG:4326", pcfg.aoi.crs_metric, always_xy=True)
    geom_metric = shapely_transform(tr.transform, geom)
    area_ha = float(geom_metric.area / 10000.0)

    if area_ha < settings.min_area_ha:
        raise AreaValidationError(
            f"Selected area is {area_ha:.2f} ha, below the minimum of {settings.min_area_ha:.1f} ha."
        )
    if area_ha > settings.max_area_ha:
        raise AreaValidationError(
            f"Selected area is {area_ha:.1f} ha, exceeding the maximum of {settings.max_area_ha:.0f} ha."
        )

    # Canonical normalized GeoJSON & deterministic WKB hash
    norm_geom = geom.normalize()
    norm_dict = mapping(norm_geom)
    wkb_hash = hashlib.sha256(norm_geom.wkb).hexdigest()

    return ValidatedArea(
        geom_wgs84=norm_geom,
        geojson_wgs84=norm_dict,
        area_ha=round(area_ha, 2),
        vertex_count=vcount,
        warnings=warnings,
        wkb_hash=wkb_hash,
    )


def build_cache_key(
    wkb_hash: str,
    year_a: int,
    year_b: int,
    season: str,
    model_version: str,
    confidence_threshold: float,
    min_change_patch_ha: float,
) -> str:
    raw = json.dumps(
        {
            "wkb": wkb_hash,
            "ya": int(year_a),
            "yb": int(year_b),
            "season": season,
            "model": model_version,
            "tau": round(float(confidence_threshold), 4),
            "mmu_ha": round(float(min_change_patch_ha), 4),
        },
        sort_keys=True,
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()
