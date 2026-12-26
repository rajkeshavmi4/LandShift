# Deploying LandShift — Option 1 (Netlify Frontend + Cloud Docker Backend)

Your app stays live **24/7 even when your laptop is off**.

- **Frontend (`frontend/dist`, 1.02 MB):** Hosted on **Netlify** (free, HTTPS, global CDN).
- **Backend (`Dockerfile.cloud` + `deploy_bundle/`, 108 MB total, max file 11.8 MB):** Hosted on **Render** (free or \$7/mo always-warm), **Railway**, **Fly.io**, or **Hugging Face Spaces (Docker)**.
- **No secrets needed in production:** Zero Earth Engine credentials, zero Celery, zero Redis.

---

## Step 1 — Push to GitHub

Open PowerShell in `c:\Users\Keshav & Sonali\Downloads\CodeBuild 2.0`:

```powershell
git init
git branch -M main
git add .
git status   # DOUBLE-CHECK: .env, secrets/, data/precomputed/, artifacts/models/ MUST NOT appear!
git commit -m "LandShift v1 ready for Netlify + cloud deploy"
```

Create a new empty repository on GitHub (e.g. `landshift`), then push:

```powershell
git remote add origin https://github.com/<your-username>/landshift.git
git push -u origin main
```

---

## Step 2 — Deploy the Backend API (Render Blueprint)

1. Go to [render.com](https://render.com) → sign in with GitHub.
2. Click **New → Blueprint** → select your `landshift` repo.
   - Render auto-detects [render.yaml](file:///render.yaml) and [Dockerfile.cloud](file:///Dockerfile.cloud).
3. When prompted for **`CORS_ORIGINS`**, enter `*` temporarily (you will tighten this to your exact Netlify URL in Step 4).
4. Click **Apply** and wait ~3–4 minutes for the Docker build.
5. Copy your backend URL, e.g. `https://landshift-api.onrender.com`.
6. Verify it in a browser: `https://landshift-api.onrender.com/api/v1/health` → should return `"status": "ok"` and `"live_gee_enabled": false`.

> **Free tier note:** Render's free plan sleeps after ~15 min of inactivity (first request takes ~30–60s to wake). Upgrade to Render Starter (~\$7/mo) or Railway/Fly.io for instant always-warm responses.

---

## Step 3 — Deploy the Frontend on Netlify

1. Go to [app.netlify.com](https://app.netlify.com) → **Add new site → Import an existing project → GitHub** → select `landshift`.
2. Netlify auto-reads [netlify.toml](file:///netlify.toml) (`base = frontend`, `command = npm run build`, `publish = dist`).
3. Click **Add environment variables** before deploying:
   - Key: `VITE_API_BASE`
   - Value: `https://landshift-api.onrender.com` *(your Step 2 backend URL, **no trailing slash**)*
4. Click **Deploy site**.
5. Copy your live Netlify URL, e.g. `https://landshift-gnoida.netlify.app`.

---

## Step 4 — Lock Down CORS (Important!)

1. Go back to **Render → `landshift-api` → Environment**.
2. Set `CORS_ORIGINS` to your exact Netlify URL (no trailing slash):
   ```text
   https://landshift-gnoida.netlify.app
   ```
3. Save (Render auto-restarts in ~15 seconds).

---

## Step 5 — Verify Live

Open your Netlify URL and confirm:
- Persistent amber **visible land cover change only** disclaimer is shown.
- **Use Sample Area → Analyze Land Change** completes, showing real `2020 ↔ 2025` RGB swipe tiles, hectare stats, and **Download PDF Report**.
- **Quality** tab shows `validation, used for model selection, not an independent test` and `UNOPENED_AND_UNEVALUATED`.
- Turn off your laptop Wi-Fi / check from your phone — it stays live 24/7!

## Alternative Backend Hosts (same `Dockerfile.cloud`)
- **Railway:** New Project → Deploy from GitHub → detects `Dockerfile.cloud` → set `CORS_ORIGINS` & `PORT`.
- **Hugging Face Spaces:** New Space → SDK: **Docker** → push repo containing `Dockerfile.cloud` (renamed to `Dockerfile`).
