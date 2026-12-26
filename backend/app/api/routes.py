"""Versioned REST API endpoints (/api/v1) for LandShift."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Request, Response
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field, model_validator
from sqlalchemy import text

from backend.app.core.config import get_settings
from backend.app.db.models import AnalysisJob, get_session
from backend.app.services.analysis import (
    ATTRIBUTIONS,
    DISCLAIMER_TEXT,
    load_freeze_manifest,
    load_precompute_manifest,
)
from backend.app.services.geometry import (
    AreaValidationError,
    build_cache_key,
    get_default_aoi_polygon,
    validate_area_geojson,
)
from backend.app.services.pdf_report import generate_pdf_report
from backend.app.services.tiles import VALID_LAYERS, render_tile_png
from ml.config import load_config

router = APIRouter(prefix="/api/v1")


class AreaValidateRequest(BaseModel):
    geometry: dict[str, Any] = Field(..., description="GeoJSON Polygon, MultiPolygon, Feature, or single-feature FeatureCollection (WGS84).")


class CreateJobRequest(BaseModel):
    geometry: dict[str, Any]
    year_a: int = Field(..., ge=2019, le=2026)
    year_b: int = Field(..., ge=2019, le=2026)
    confidence_threshold: float | None = Field(default=None, ge=0.0, le=0.99)
    min_change_patch_ha: float | None = Field(default=None, ge=0.0, le=50.0)

    @model_validator(mode="after")
    def _distinct_years(self) -> "CreateJobRequest":
        if self.year_a == self.year_b:
            raise ValueError("year_a and year_b must be different.")
        return self


@router.get("/health")
def health() -> dict[str, Any]:
    settings = get_settings()
    db_ok = False
    try:
        with get_session() as db:
            db.execute(text("SELECT 1"))
            db_ok = True
    except Exception:
        db_ok = False

    freeze_ok = (settings.artifacts_dir / "freeze_manifest.json").exists()
    manifest_ok = (settings.data_dir / "manifest.json").exists()
    status = "ok" if (db_ok and freeze_ok and manifest_ok) else "degraded"
    return {
        "status": status,
        "db_ready": db_ok,
        "db_backend": "postgis" if settings.is_postgres else "sqlite_local",
        "freeze_manifest_ready": freeze_ok,
        "precomputed_maps_ready": manifest_ok,
        "live_gee_enabled": False,
        "disclaimer": DISCLAIMER_TEXT,
    }


@router.get("/config")
def get_config_endpoint() -> dict[str, Any]:
    settings = get_settings()
    pcfg = load_config(settings.config_dir)
    freeze = load_freeze_manifest(settings)
    pre = load_precompute_manifest(settings)
    aoi_poly = get_default_aoi_polygon(pcfg)
    from shapely.geometry import mapping

    return {
        "aoi": {
            "name": pcfg.aoi.name,
            "display_name": pcfg.aoi.display_name,
            "bbox_wgs84": pcfg.aoi.bbox_wgs84,
            "crs_metric": pcfg.aoi.crs_metric,
            "boundary_geojson": mapping(aoi_poly),
            "query_restricted_to_aoi": True,
        },
        "years": freeze["years"],
        "season": freeze["season"],
        "season_label": pcfg.seasons.get_season(freeze["season"]).label,
        "classes": freeze["classes"],
        "model_version": freeze["model_version"],
        "scheme": freeze["scheme"],
        "limits": {
            "min_area_ha": settings.min_area_ha,
            "max_area_ha": settings.max_area_ha,
            "max_vertices": settings.max_vertices,
            "default_conf_threshold": freeze["confidence_threshold"],
            "default_min_change_patch_ha": freeze["min_change_patch_ha"],
            "mmu_connectivity": freeze.get("mmu_connectivity", 8),
        },
        "metrics_label": freeze["metrics_label"],
        "validation_summary": freeze["validation_summary"],
        "test_status": freeze["test_status"],
        "known_limitations": freeze["known_limitations"],
        "attributions": ATTRIBUTIONS,
        "disclaimer": DISCLAIMER_TEXT,
        "yearly_clarity": [
            {
                "year": m["year"],
                "date_start": m["date_start"],
                "date_end": m["date_end"],
                "s2_scene_count": m["s2_scene_count"],
                "dw_scene_count": m["dw_scene_count"],
                "n_obs_median": m["n_obs_median"],
                "low_obs_pct": m["low_obs_pct"],
            }
            for m in pre.get("yearly_metadata", [])
        ],
    }


@router.post("/areas/validate")
def validate_area(req: AreaValidateRequest) -> dict[str, Any]:
    settings = get_settings()
    pcfg = load_config(settings.config_dir)
    try:
        v = validate_area_geojson(req.geometry, pcfg, settings)
    except AreaValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {
        "valid": True,
        "area_ha": v.area_ha,
        "vertex_count": v.vertex_count,
        "warnings": v.warnings,
        "normalized_geojson": v.geojson_wgs84,
    }


def _serialize_job(job: AnalysisJob) -> dict[str, Any]:
    return {
        "job_id": job.id,
        "cache_key": job.cache_key,
        "status": job.status,
        "progress": job.progress,
        "stage": job.stage,
        "cache_hit": job.cache_hit,
        "year_a": job.year_a,
        "year_b": job.year_b,
        "season": job.season,
        "model_version": job.model_version,
        "confidence_threshold": job.confidence_threshold,
        "min_change_patch_ha": job.min_change_patch_ha,
        "area_ha": job.area_ha,
        "error_message": job.error_message,
        "created_at": job.created_at.isoformat() if job.created_at else None,
        "completed_at": job.completed_at.isoformat() if job.completed_at else None,
    }


@router.post("/jobs")
def create_job(req: CreateJobRequest, request: Request) -> JSONResponse:
    settings = get_settings()
    pcfg = load_config(settings.config_dir)
    freeze = load_freeze_manifest(settings)

    allowed_years = set(freeze["years"])
    if req.year_a not in allowed_years or req.year_b not in allowed_years:
        raise HTTPException(
            status_code=422,
            detail=f"Years must be in precomputed range {sorted(allowed_years)}.",
        )

    try:
        validated = validate_area_geojson(req.geometry, pcfg, settings)
    except AreaValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    tau = float(req.confidence_threshold if req.confidence_threshold is not None else freeze["confidence_threshold"])
    mmu_ha = float(req.min_change_patch_ha if req.min_change_patch_ha is not None else freeze["min_change_patch_ha"])
    cache_key = build_cache_key(
        validated.wkb_hash, req.year_a, req.year_b, freeze["season"], freeze["model_version"], tau, mmu_ha
    )

    with get_session() as db:
        existing = (
            db.query(AnalysisJob)
            .filter(AnalysisJob.cache_key == cache_key, AnalysisJob.status == "completed")
            .order_by(AnalysisJob.completed_at.desc())
            .first()
        )
        if existing and existing.cache_path and (Path(existing.cache_path) / "layers.npz").exists():
            clone_payload = _serialize_job(existing)
            clone_payload["cache_hit"] = True
            return JSONResponse(status_code=200, content=clone_payload)

        job = AnalysisJob(
            id=str(uuid.uuid4()),
            cache_key=cache_key,
            status="queued",
            progress=0,
            stage="queued",
            year_a=req.year_a,
            year_b=req.year_b,
            season=freeze["season"],
            model_version=freeze["model_version"],
            confidence_threshold=tau,
            min_change_patch_ha=mmu_ha,
            geometry_geojson=json.dumps(validated.geojson_wgs84),
            area_ha=validated.area_ha,
            cache_hit=False,
        )
        db.add(job)
        db.commit()
        db.refresh(job)
        payload = _serialize_job(job)

    runner = request.app.state.job_runner
    runner.submit(
        job_id=payload["job_id"],
        cache_key=cache_key,
        geometry_geojson=validated.geojson_wgs84,
        year_a=req.year_a,
        year_b=req.year_b,
        confidence_threshold=tau,
        min_change_patch_ha=mmu_ha,
        settings=settings,
    )
    return JSONResponse(status_code=202, content=payload)


@router.get("/jobs/{job_id}")
def get_job(job_id: str) -> dict[str, Any]:
    with get_session() as db:
        job = db.get(AnalysisJob, job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
        return _serialize_job(job)


@router.get("/jobs/{job_id}/stats")
def get_job_stats(job_id: str) -> dict[str, Any]:
    with get_session() as db:
        job = db.get(AnalysisJob, job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
        if job.status != "completed" or not job.stats_json:
            raise HTTPException(status_code=409, detail=f"Job is '{job.status}', stats not ready yet.")
        stats = json.loads(job.stats_json)
        stats["job_id"] = job.id
        stats["cache_hit"] = job.cache_hit
        return stats


@router.get("/jobs/{job_id}/tiles/{layer}/{z}/{x}/{y}.png")
def get_job_tile(job_id: str, layer: str, z: int, x: int, y: int) -> Response:
    if layer not in VALID_LAYERS:
        raise HTTPException(status_code=404, detail=f"Unknown layer '{layer}'. Valid: {sorted(VALID_LAYERS)}")
    with get_session() as db:
        job = db.get(AnalysisJob, job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
        if job.status != "completed" or not job.cache_path:
            raise HTTPException(status_code=409, detail=f"Job is '{job.status}', tiles not ready yet.")
        cache_dir = Path(job.cache_path)

    png = render_tile_png(cache_dir, layer, z, x, y)
    return Response(
        content=png,
        media_type="image/png",
        headers={"Cache-Control": "public, max-age=3600"},
    )


@router.get("/jobs/{job_id}/report.pdf")
def get_job_report(job_id: str) -> FileResponse:
    with get_session() as db:
        job = db.get(AnalysisJob, job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
        if job.status != "completed" or not job.cache_path or not job.stats_json:
            raise HTTPException(status_code=409, detail=f"Job is '{job.status}', report not ready yet.")
        cache_dir = Path(job.cache_path)
        stats = json.loads(job.stats_json)

    pdf_path = generate_pdf_report(cache_dir, stats)
    filename = f"landshift_{stats['year_a']}_{stats['year_b']}_{job_id[:8]}.pdf"
    return FileResponse(
        path=str(pdf_path),
        media_type="application/pdf",
        filename=filename,
    )
