# LandShift

Web app showing **visible land cover change** over time for **Greater Noida, India** (configurable AOI) using real Sentinel-2 surface reflectance and Dynamic World satellite data (`2019–2026`, `Feb 15 – Mar 31`).

> **Disclaimer:** LandShift reports **visible land cover change only**. It never claims legal ownership, property boundaries, land title, or encroachment.

## Architecture (v1)
- **Offline data pipeline (`ml/`):** Precomputed yearly Sentinel-2 SR Harmonized + Cloud Score+ + `SCL` composites, clear-observation counts (`n_obs`), ESA WorldCover `v100`/`v200`, and Dynamic World V1 probabilities (`EPSG:32643`, `10 m` grid, `0.000%` low-obs holes across all 8 years).
- **Runtime API (`backend/`):** FastAPI + PostGIS/SQLAlchemy + Alembic, bounded in-process background job runner, deterministic disk/DB caching, Web Mercator PNG tile renderer, ReportLab PDF report generator, rate limiting, structured JSON logs. **No Celery, Redis, or live GEE calls in v1.**
- **Frontend (`frontend/`):** React + Vite + TypeScript + MapLibre GL JS (darkened OSM basemap, no API key), polygon draw & GeoJSON upload restricted to Greater Noida AOI, synchronized before/after swipe slider, change/uncertain/below-MMU overlays, hectare gain/loss charts, 4×4 matrix, PDF download.

## Frozen Model & Validation Status
- **Selected model:** `raw_dynamic_world_4class_v1` (`water`, probability-summed `vegetation`, `built_up`, `bare_land`), **`τ = 0.40`**, **`MMU = 0.5 ha` (8-conn)**.
- **Metrics (`validation, used for model selection, not an independent test`):**
  - Weighted Mean Macro-F1: **`0.530`**, Mean mIoU: **`0.415`**
  - Unweighted OA: **`0.782`** (2020) / **`0.608`** (2025)
  - Post-0.5 ha MMU change F1 (`τ = 0.40`, `4.8%` uncertain): **`0.423`** weighted (`P=0.386, R=0.468`) / **`0.333`** unweighted
  - Known limitation: `bare_land` F1 = **`0.000`** on `val` (Dynamic World merges cleared/bare plots into `built_up` or `vegetation`).
- **Locked test set:** **`UNOPENED_AND_UNEVALUATED`** (`data/validation/test_sites_locked.geojson`, SHA-256 verified).

## Quickstart (Local)
```powershell
# 1. Start API (using local precomputed maps + SQLite dev DB)
$env:DATABASE_URL="sqlite:///data/landshift_local.db"
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000

# 2. Start Frontend
cd frontend
npx vite --host 127.0.0.1 --port 5173
```

## Quickstart (Docker Compose / PostGIS)
```bash
cp .env.example .env  # edit passwords & CORS_ORIGINS
docker compose -f docker-compose.yml -f docker-compose.prod.yml up -d --build
```
See [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md), [docs/DATA_LICENSES.md](docs/DATA_LICENSES.md), and [docs/LABELING_GUIDE.md](docs/LABELING_GUIDE.md).

## Data Attributions
- Contains modified Copernicus Sentinel data [2019–2026].
- © ESA WorldCover project 2020–2021 / Contains modified Copernicus Sentinel data.
- Dynamic World (Google / World Resources Institute / National Geographic Society, CC-BY-4.0).
