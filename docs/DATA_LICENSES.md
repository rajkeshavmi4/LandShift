# Data Sources, Licences & Quotas

Last verified: 2026-12-24.

## 1. Sentinel-2 Level-2A Surface Reflectance (Harmonized)
- **Earth Engine Asset:** `COPERNICUS/S2_SR_HARMONIZED`
- **Licence:** Copernicus full, free, and open data policy (commercial and noncommercial use allowed).
- **Required Attribution:** *"Contains modified Copernicus Sentinel data [Year]."*
- **No endorsement:** Do not imply European Union, ESA, or EUMETSAT endorsement.
- **Technical Notes:** Post-January 2022 processing baseline shift is already harmonized. Reflectance scale factor is `0.0001`. 10 m bands: `B2, B3, B4, B8`; 20 m bands: `B5, B6, B7, B8A, B11, B12`.

## 2. Cloud Score+ (V1)
- **Earth Engine Asset:** `GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED`
- **Availability:** 2015-06-27 onwards.
- **Usage:** Linked to Sentinel-2 SR via `.linkCollection()` on `system:index`. We use `cs_cdf >= 0.60` combined with Sentinel-2 `SCL` exclusion of classes `[3, 8, 9, 10]` to suppress residual clouds, shadows, cirrus, and winter haze.

## 3. ESA WorldCover (v100 / v200)
- **Earth Engine Assets:** `ESA/WorldCover/v100` (2020), `ESA/WorldCover/v200` (2021).
- **Note:** No `v300` exists; WorldCover is used strictly as 2020/2021 weak-label anchor data.
- **Licence:** CC-BY-4.0.
- **Required Attribution:** *"© ESA WorldCover project [2020/2021] / Contains modified Copernicus Sentinel data [2020/2021]."*

## 4. Google Dynamic World (V1)
- **Earth Engine Asset:** `GOOGLE/DYNAMICWORLD/V1`
- **Availability:** 2015 onwards, per-scene 10 m probabilities (9 classes).
- **Licence:** CC-BY-4.0.
- **Required Attribution:** Acknowledge Google, World Resources Institute (WRI), and National Geographic Society.

## 5. Google Earth Engine Service Terms & Quotas
- **Noncommercial Eligibility:** Academic, nonprofit, news media, and individual noncommercial use only (subject to annual reverification; commercial deliverables require a paid Google Cloud billing plan).
- **Noncommercial Quota Tiers (April 2026):** Community (`150 EECU-hours/month`, default), Contributor (up to `1,000`), Partner (up to `100,000`).
- **REST `computePixels` Limits:** `48 MB` uncompressed per request, `32,000 px` max dimension, `1,024` bands max. LandShift v1 tiles downloads at `512 × 512` px (well under limit) and runs GEE strictly offline during Phase 2.

## 6. Disclaimer
LandShift reports **visible land cover change only**. It does not verify legal ownership, cadastral boundaries, land title, or encroachment.
