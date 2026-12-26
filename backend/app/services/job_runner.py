"""Bounded in-process background job runner backed by SQLAlchemy/PostGIS."""

from __future__ import annotations

import concurrent.futures
import json
import logging
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from backend.app.core.config import Settings
from backend.app.db.models import AnalysisJob, get_session
from backend.app.services.analysis import compute_job_analysis

logger = logging.getLogger("landshift.jobs")


class JobRunner:
    def __init__(self, max_workers: int = 2) -> None:
        self._lock = threading.Lock()
        self._max_workers = max(1, max_workers)
        self._executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=self._max_workers, thread_name_prefix="landshift-job"
        )

    def submit(
        self,
        job_id: str,
        cache_key: str,
        geometry_geojson: dict[str, Any],
        year_a: int,
        year_b: int,
        confidence_threshold: float,
        min_change_patch_ha: float,
        settings: Settings,
    ) -> concurrent.futures.Future:
        return self._executor.submit(
            self._run_one,
            job_id,
            cache_key,
            geometry_geojson,
            year_a,
            year_b,
            confidence_threshold,
            min_change_patch_ha,
            settings,
        )

    def _update(self, job_id: str, **fields: Any) -> None:
        with get_session() as db:
            job = db.get(AnalysisJob, job_id)
            if job is None:
                return
            for k, v in fields.items():
                setattr(job, k, v)
            job.updated_at = datetime.now(timezone.utc)
            db.commit()

    def _run_one(
        self,
        job_id: str,
        cache_key: str,
        geometry_geojson: dict[str, Any],
        year_a: int,
        year_b: int,
        confidence_threshold: float,
        min_change_patch_ha: float,
        settings: Settings,
    ) -> None:
        try:
            self._update(job_id, status="running", progress=5, stage="starting")

            def _prog(pct: int, msg: str) -> None:
                self._update(job_id, progress=pct, stage=msg)

            stats, job_dir = compute_job_analysis(
                cache_key=cache_key,
                geometry_geojson=geometry_geojson,
                year_a=year_a,
                year_b=year_b,
                confidence_threshold=confidence_threshold,
                min_change_patch_ha=min_change_patch_ha,
                settings=settings,
                progress_cb=_prog,
            )
            self._update(
                job_id,
                status="completed",
                progress=100,
                stage="completed",
                stats_json=json.dumps(stats),
                cache_path=str(job_dir),
                completed_at=datetime.now(timezone.utc),
            )
            logger.info("Job completed", extra={"job_id": job_id})
        except Exception as exc:
            logger.exception("Job failed", extra={"job_id": job_id})
            self._update(
                job_id,
                status="failed",
                stage="failed",
                error_message=str(exc),
            )

    def shutdown(self) -> None:
        self._executor.shutdown(wait=True, cancel_futures=False)
