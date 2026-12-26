# LandShift Deployment Guide (v1)

LandShift v1 runs **fully offline at runtime** using precomputed yearly rasters (`2019–2026`, `Feb 15 – Mar 31`) for Greater Noida, India. **No Celery, Redis, or Google Earth Engine credentials are mounted in production containers.**

## 1. Host Prerequisites
- Linux VM (recommended: **2–4 vCPU, 8 GB RAM, 30 GB SSD**).
- Docker Engine ≥ 24 with Docker Compose v2 (`docker compose`).
- TLS termination proxy (Caddy, Nginx + Certbot, or cloud load balancer).

## 2. Prepare Runtime Data Artifacts
Transfer the offline precomputed directories from your workstation (these are excluded from git):
```text
config/                             # committed in repo
artifacts/freeze_manifest.json      # frozen model choice & val summary
data/precomputed/                   # manifest.json + 2019..2026 s2_bands.tif & n_obs.tif
data/maps/raw_dynamic_world_4class/ # 2019..2026 pred_class.tif & pred_conf.tif
```
Verify **no** secrets exist in the deployment bundle:
- Do **not** copy `.env` from dev if it contains `GEE_PROJECT` or service-account keys.
- Do **not** copy `secrets/` or `~/.config/earthengine/credentials`.

## 3. Configure Environment Variables
```bash
cp .env.example .env
```
Set strong values in `.env`:
- `POSTGRES_DB=landshift`
- `POSTGRES_USER=landshift`
- `POSTGRES_PASSWORD=<strong-random-password>`
- `LANDSHIFT_ENV=production`
- `CORS_ORIGINS=https://your-domain.example`
- `MIN_AREA_HA=1.0`, `MAX_AREA_HA=25000.0`
- `DEFAULT_CONF_THRESHOLD=0.40`, `MIN_CHANGE_PATCH_HA=0.5`
- `RATE_LIMIT_JOBS_PER_MIN=15`, `RATE_LIMIT_READS_PER_MIN=240`

## 4. Launch Stack
```bash
docker compose -f docker-compose.yml -f docker-compose.prod.yml up -d --build
```
Startup runs `alembic upgrade head` automatically against PostGIS (`postgis/postgis:16-3.4-alpine`), initializes the DB schema, and marks any interrupted jobs as `failed`.

Verify health:
```bash
curl -fsS http://127.0.0.1/healthz
docker compose exec api curl -fsS http://127.0.0.1:8000/api/v1/health
```
Confirm `"live_gee_enabled": false`, `"db_backend": "postgis"`, and `"status": "ok"`.

## 5. Backups & Maintenance
- **PostGIS backup:**
  ```bash
  docker compose exec -T postgres pg_dump -U "$POSTGRES_USER" "$POSTGRES_DB" | gzip > backup_$(date +%F).sql.gz
  ```
- **Cache pruning:** Clipped `.npz` layers and PDFs live in the `jobcache` Docker volume (`/app/data/cache`). Recomputed deterministically on demand, so old directories can safely be pruned via cron (`find ... -mtime +30 -delete`).
- **Logs:** Structured JSON emitted to stdout (`request_id`, `job_id`, `duration_ms`, `status`). Ship via Docker log driver or vector/fluent-bit.

## 6. Scaling Note (Beyond v1)
Single-worker FastAPI uses an in-process sliding-window rate limiter and bounded `ThreadPoolExecutor`. Before running multiple API replicas, move job execution and rate limiting to a shared backend (e.g., Postgres advisory queue / Redis).

## 7. Compliance Checklist
- [ ] Visible-change-only disclaimer remains prominent in UI and PDF reports.
- [ ] Copernicus Sentinel-2, ESA WorldCover (CC-BY-4.0), and Dynamic World (CC-BY-4.0) attributions are intact.
- [ ] Model metrics in UI/PDF remain labelled `"validation, used for model selection, not an independent test"` until a locked independent test evaluation is performed.
- [ ] No GEE credentials or noncommercial API calls run inside the production stack.
