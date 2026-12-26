"""Real integration tests for LandShift FastAPI backend (uses real precomputed Greater Noida COGs)."""

from __future__ import annotations

import math
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.app.core.config import get_settings, rate_limiter
from backend.app.db.models import reset_engine_for_tests
from backend.app.main import create_app


# Valid ~3 km x 3 km rectangle inside Greater Noida AOI (77.42..77.58, 28.38..28.62)
SAMPLE_POLY = {
    "type": "Polygon",
    "coordinates": [
        [
            [77.47, 28.47],
            [77.50, 28.47],
            [77.50, 28.50],
            [77.47, 28.50],
            [77.47, 28.47],
        ]
    ],
}


def _lonlat_to_tile(lon: float, lat: float, z: int) -> tuple[int, int]:
    n = 2 ** z
    x = int((lon + 180.0) / 360.0 * n)
    lat_r = math.radians(lat)
    y = int((1.0 - math.asinh(math.tan(lat_r)) / math.pi) / 2.0 * n)
    return x, y


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    db_url = f"sqlite:///{(tmp_path / 'test.db').as_posix()}"
    monkeypatch.setenv("DATABASE_URL", db_url)
    monkeypatch.setenv("CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("RATE_LIMIT_JOBS_PER_MIN", "15")
    get_settings.cache_clear()
    rate_limiter.reset()
    reset_engine_for_tests(db_url)
    app = create_app()
    with TestClient(app) as tc:
        yield tc
    get_settings.cache_clear()


def test_health_and_config(client: TestClient) -> None:
    rh = client.get("/api/v1/health")
    assert rh.status_code == 200
    h = rh.json()
    assert h["status"] == "ok"
    assert h["live_gee_enabled"] is False
    assert h["freeze_manifest_ready"] is True

    rc = client.get("/api/v1/config")
    assert rc.status_code == 200
    c = rc.json()
    assert c["model_version"] == "raw_dynamic_world_4class_v1"
    assert c["metrics_label"] == "validation, used for model selection, not an independent test"
    assert c["test_status"] == "UNOPENED_AND_UNEVALUATED"
    assert len(c["classes"]) == 4
    assert c["years"] == [2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026]
    assert "never claims legal ownership" in c["disclaimer"].lower()


def test_area_validation_rejects_outside_and_too_small(client: TestClient) -> None:
    ok = client.post("/api/v1/areas/validate", json={"geometry": SAMPLE_POLY})
    assert ok.status_code == 200
    assert ok.json()["valid"] is True
    assert 800.0 <= ok.json()["area_ha"] <= 1200.0

    # Outside Greater Noida AOI
    outside = {
        "type": "Polygon",
        "coordinates": [[[77.10, 28.50], [77.15, 28.50], [77.15, 28.55], [77.10, 28.55], [77.10, 28.50]]],
    }
    r_out = client.post("/api/v1/areas/validate", json={"geometry": outside})
    assert r_out.status_code == 422
    assert "outside" in r_out.json()["error"]["message"].lower()

    # Too small (< 1 ha)
    tiny = {
        "type": "Polygon",
        "coordinates": [[[77.48, 28.48], [77.4804, 28.48], [77.4804, 28.4804], [77.48, 28.4804], [77.48, 28.48]]],
    }
    r_tiny = client.post("/api/v1/areas/validate", json={"geometry": tiny})
    assert r_tiny.status_code == 422
    assert "minimum" in r_tiny.json()["error"]["message"].lower()


def test_full_job_cache_tiles_and_pdf_report(client: TestClient) -> None:
    r1 = client.post(
        "/api/v1/jobs",
        json={"geometry": SAMPLE_POLY, "year_a": 2020, "year_b": 2025, "confidence_threshold": 0.40, "min_change_patch_ha": 0.5},
    )
    assert r1.status_code == 202
    job_id = r1.json()["job_id"]

    # Poll until completed
    status = "queued"
    for _ in range(60):
        rp = client.get(f"/api/v1/jobs/{job_id}")
        assert rp.status_code == 200
        status = rp.json()["status"]
        if status in ("completed", "failed"):
            break
        time.sleep(0.25)
    assert status == "completed", f"Job did not complete cleanly: {rp.json()}"

    # Cache hit on identical request
    r2 = client.post(
        "/api/v1/jobs",
        json={"geometry": SAMPLE_POLY, "year_a": 2020, "year_b": 2025, "confidence_threshold": 0.40, "min_change_patch_ha": 0.5},
    )
    assert r2.status_code == 200
    assert r2.json()["cache_hit"] is True
    assert r2.json()["job_id"] == job_id

    # Verify stats & exact 100% hectare reconciliation
    rs = client.get(f"/api/v1/jobs/{job_id}/stats")
    assert rs.status_code == 200
    st = rs.json()
    rec = st["reconciliation"]
    sum_ha = (
        rec["no_change_ha"]
        + rec["changed_confident_ha"]
        + rec["below_mmu_ha"]
        + rec["uncertain_ha"]
        + rec["nodata_ha"]
    )
    assert sum_ha == pytest.approx(rec["total_ha"], abs=0.05)
    assert st["metrics_label"] == "validation, used for model selection, not an independent test"

    # Verify real PNG tiles for every layer
    tx, ty = _lonlat_to_tile(77.485, 28.485, 13)
    for layer in ("rgb_a", "rgb_b", "class_a", "class_b", "change", "confidence", "uncertain", "below_mmu"):
        rt = client.get(f"/api/v1/jobs/{job_id}/tiles/{layer}/13/{tx}/{ty}.png")
        assert rt.status_code == 200
        assert rt.headers["content-type"] == "image/png"
        assert rt.content[:8] == b"\x89PNG\r\n\x1a\n"

    # Verify real PDF generation
    rpdf = client.get(f"/api/v1/jobs/{job_id}/report.pdf")
    assert rpdf.status_code == 200
    assert rpdf.headers["content-type"] == "application/pdf"
    assert rpdf.content[:4] == b"%PDF"
    assert len(rpdf.content) > 20000


def test_rate_limiting_returns_429(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db_url = f"sqlite:///{(tmp_path / 'rl.db').as_posix()}"
    monkeypatch.setenv("DATABASE_URL", db_url)
    monkeypatch.setenv("CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("RATE_LIMIT_JOBS_PER_MIN", "2")
    get_settings.cache_clear()
    rate_limiter.reset()
    reset_engine_for_tests(db_url)
    with TestClient(create_app()) as tc:
        # First 2 allowed (validation fails cleanly with 422 same-year, still counted)
        for _ in range(2):
            r = tc.post("/api/v1/jobs", json={"geometry": SAMPLE_POLY, "year_a": 2020, "year_b": 2020})
            assert r.status_code == 422
        r3 = tc.post("/api/v1/jobs", json={"geometry": SAMPLE_POLY, "year_a": 2020, "year_b": 2020})
        assert r3.status_code == 429
        assert r3.json()["error"]["code"] == "rate_limited"
    get_settings.cache_clear()
