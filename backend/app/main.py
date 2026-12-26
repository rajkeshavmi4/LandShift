"""FastAPI application factory for LandShift (v1)."""

from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.app.api.routes import router as v1_router
from backend.app.core.config import (
    configure_logging,
    get_settings,
    new_request_id,
    rate_limiter,
)
from backend.app.db.models import init_db
from backend.app.services.job_runner import JobRunner

logger = logging.getLogger("landshift.api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    configure_logging(settings.log_level)
    settings.cache_dir.mkdir(parents=True, exist_ok=True)
    init_db()
    runner = JobRunner(max_workers=settings.max_concurrent_jobs)
    app.state.job_runner = runner
    logger.info("LandShift API started (v1, precomputed maps, no live GEE/Celery/Redis)")
    yield
    runner.shutdown()
    logger.info("LandShift API stopped")


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title="LandShift API",
        version="1.0.0",
        description="Visible land cover change detection for Greater Noida, India (precomputed v1).",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def request_context_and_rate_limit(request: Request, call_next):
        req_id = request.headers.get("X-Request-ID") or new_request_id()
        request.state.request_id = req_id
        client_ip = request.client.host if request.client else "unknown"
        t0 = time.perf_counter()

        # Rate limit by endpoint tier (skip CORS preflight & health probe)
        path = request.url.path
        if request.method != "OPTIONS" and path != "/api/v1/health":
            is_job_post = request.method == "POST" and path == "/api/v1/jobs"
            bucket = "jobs_post" if is_job_post else "reads"
            limit = settings.rate_limit_jobs_per_min if is_job_post else settings.rate_limit_reads_per_min
            allowed, retry_after = rate_limiter.allow(client_ip, bucket, limit)
            if not allowed:
                return JSONResponse(
                    status_code=429,
                    headers={"Retry-After": str(retry_after), "X-Request-ID": req_id},
                    content={
                        "error": {
                            "code": "rate_limited",
                            "message": f"Rate limit exceeded ({limit}/min). Retry in {retry_after}s.",
                            "request_id": req_id,
                        }
                    },
                )

        response = await call_next(request)
        duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        response.headers["X-Request-ID"] = req_id
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        logger.info(
            "request",
            extra={
                "request_id": req_id,
                "method": request.method,
                "path": path,
                "status": response.status_code,
                "duration_ms": duration_ms,
                "client_ip": client_ip,
            },
        )
        return response

    @app.exception_handler(HTTPException)
    async def http_exc_handler(request: Request, exc: HTTPException):
        req_id = getattr(request.state, "request_id", new_request_id())
        return JSONResponse(
            status_code=exc.status_code,
            content={"error": {"code": f"http_{exc.status_code}", "message": str(exc.detail), "request_id": req_id}},
        )

    @app.exception_handler(RequestValidationError)
    async def validation_exc_handler(request: Request, exc: RequestValidationError):
        req_id = getattr(request.state, "request_id", new_request_id())
        return JSONResponse(
            status_code=422,
            content={"error": {"code": "validation_error", "message": str(exc.errors()), "request_id": req_id}},
        )

    @app.exception_handler(Exception)
    async def unhandled_exc_handler(request: Request, exc: Exception):
        req_id = getattr(request.state, "request_id", new_request_id())
        logger.exception("Unhandled error", extra={"request_id": req_id})
        return JSONResponse(
            status_code=500,
            content={"error": {"code": "internal_error", "message": "Internal server error.", "request_id": req_id}},
        )

    app.include_router(v1_router)
    return app


app = create_app()
