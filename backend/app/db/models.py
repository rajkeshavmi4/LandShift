"""SQLAlchemy database session, PostGIS-aware models, and Alembic helper."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import Boolean, DateTime, Float, Integer, String, Text, create_engine, text
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker

from backend.app.core.config import get_settings


class Base(DeclarativeBase):
    pass


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _geom_column_type(is_postgres: bool) -> Any:
    if is_postgres:
        from geoalchemy2 import Geometry

        return Geometry(geometry_type="MULTIPOLYGON", srid=4326)
    return Text


class AOIBoundary(Base):
    """Stores the precomputed AOI boundary polygon (WGS84) in PostGIS/DB."""

    __tablename__ = "aoi_boundaries"

    name: Mapped[str] = mapped_column(String(80), primary_key=True)
    display_name: Mapped[str] = mapped_column(String(200), nullable=False)
    crs_metric: Mapped[str] = mapped_column(String(32), nullable=False)
    geojson: Mapped[str] = mapped_column(Text, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, onupdate=_utcnow)


class AnalysisJob(Base):
    """Persistent job & deterministic cache record for LandShift analysis runs."""

    __tablename__ = "analysis_jobs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    cache_key: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    status: Mapped[str] = mapped_column(String(20), index=True, nullable=False, default="queued")
    progress: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    stage: Mapped[str] = mapped_column(String(120), nullable=False, default="queued")

    year_a: Mapped[int] = mapped_column(Integer, nullable=False)
    year_b: Mapped[int] = mapped_column(Integer, nullable=False)
    season: Mapped[str] = mapped_column(String(40), nullable=False)
    model_version: Mapped[str] = mapped_column(String(80), nullable=False)
    confidence_threshold: Mapped[float] = mapped_column(Float, nullable=False)
    min_change_patch_ha: Mapped[float] = mapped_column(Float, nullable=False)

    geometry_geojson: Mapped[str] = mapped_column(Text, nullable=False)
    area_ha: Mapped[float] = mapped_column(Float, nullable=False)
    cache_hit: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)

    stats_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    cache_path: Mapped[str | None] = mapped_column(String(500), nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, onupdate=_utcnow, nullable=False)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


_engine = None
_SessionLocal = None


def get_engine():
    global _engine, _SessionLocal
    if _engine is None:
        settings = get_settings()
        connect_args = {"check_same_thread": False} if settings.database_url.startswith("sqlite") else {}
        if settings.database_url.startswith("sqlite"):
            # Ensure parent directory exists
            db_path = settings.database_url.replace("sqlite:///", "", 1)
            if db_path and db_path != ":memory:":
                from pathlib import Path

                Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        _engine = create_engine(settings.database_url, pool_pre_ping=True, connect_args=connect_args)
        _SessionLocal = sessionmaker(bind=_engine, autocommit=False, autoflush=False, expire_on_commit=False)
    return _engine


def reset_engine_for_tests(database_url: str) -> None:
    global _engine, _SessionLocal
    if _engine is not None:
        _engine.dispose()
    connect_args = {"check_same_thread": False} if database_url.startswith("sqlite") else {}
    _engine = create_engine(database_url, pool_pre_ping=True, connect_args=connect_args)
    _SessionLocal = sessionmaker(bind=_engine, autocommit=False, autoflush=False, expire_on_commit=False)


def get_session() -> Session:
    if _SessionLocal is None:
        get_engine()
    return _SessionLocal()


def init_db() -> None:
    """Create tables and mark any orphaned `running` jobs from a prior crash as failed."""
    engine = get_engine()
    if engine.dialect.name == "postgresql":
        with engine.begin() as conn:
            conn.execute(text("CREATE EXTENSION IF NOT EXISTS postgis"))
    Base.metadata.create_all(bind=engine)
    with get_session() as db:
        orphans = (
            db.query(AnalysisJob)
            .filter(AnalysisJob.status.in_(("queued", "running")))
            .all()
        )
        for job in orphans:
            job.status = "failed"
            job.stage = "interrupted"
            job.error_message = "Job was interrupted by a server restart. Please re-submit."
            job.updated_at = _utcnow()
        if orphans:
            db.commit()
