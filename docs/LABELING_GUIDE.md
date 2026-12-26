# Paired Two-Year Hand-Labelling Guide

This guide explains how to label the exported `val` and `test` validation packs so we can measure:
- Static per-class F1, IoU, and 6×6 confusion matrices for both years
- **Change precision, change recall, and change F1** (raw and after the 0.5 ha minimum change patch filter)

> **Important integrity rule:** Label `val_sites.csv` and `test_sites_locked.csv` strictly from visible imagery (**before** looking at any Random Forest or Dynamic World maps). Do **not** alter `test_sites_locked.geojson` — it is SHA-256 locked for one-shot final evaluation.

## Files Created by `ml.export_validation`
- `data/validation/val_sites.csv` + `val_sites.geojson` — validation set (used for tuning, thresholds, and RF vs. raw Dynamic World choice)
- `data/validation/test_sites_locked.csv` + `test_sites_locked.geojson` — strictly locked test set (evaluated **once** after model freeze)
- `data/validation/chips/<split>/<site_id>.png` — 4-panel imagery chip per site:
  1. **Year T1 True Color (`B4/B3/B2`)**
  2. **Year T1 False Color (`SWIR1/NIR/Red`)** — vegetation shows bright green; built-up/concrete shows magenta/purple; bare soil shows tan/pink; water shows dark blue/black
  3. **Year T2 True Color**
  4. **Year T2 False Color**
  - **Cyan crosshair (`+`)** marks the exact 10 m target pixel to label.
  - **Yellow dashed box** shows `150 m × 150 m` (~2.25 ha) surrounding context.

## Allowed Labels (`label_t1` and `label_t2`)

Use the exact lowercase `key` string:

| Key | Visual Cues in Feb 15 – Mar 31 Sentinel-2 Chips |
| :--- | :--- |
| `water` | Dark blue/black flat surface in both RGB and SWIR/NIR/Red (rivers, ponds, canals, reservoirs). |
| `trees` | Dark green textured canopy, orchards, dense parks, avenue tree belts; strong NIR (bright green in FCC) with irregular shadow texture. |
| `other_vegetation` | Open grass, lawns, parks without dense canopy, scrub, shrubland; smooth pale-green/olive tone, less structured than agricultural parcels. |
| `cropland` | Distinct rectangular farm plots/fields; active Rabi crops appear bright uniform green (Feb–Mar) or freshly tilled/harvested plot pattern inside clear field boundaries. |
| `built_up` | Buildings, industrial roofs, paved roads, concrete lots, parking; geometric linear edges, grey/white/blue roofs in RGB, bright magenta/cyan-grey in SWIR/NIR/Red. |
| `bare_land` | Exposed soil, cleared plots, sand, dry riverbeds, unpaved earthworks before construction; smooth tan/brown/bright sandy tone in RGB, pale pink/peach in FCC, no crop rows or roofs. |
| `unsure` | Genuinely mixed 10 m boundary pixel (e.g., 50/50 road & tree) or hazy/unresolvable pixel. Excluded from hard metrics and counted transparently. |

## Recommended Workflow
1. Open `val_sites.csv` (or load `val_sites.geojson` in QGIS alongside high-res basemap imagery for visual context if verifying historical dates carefully).
2. Inspect each `chips/val/VAL_XXXX.png` chip and fill:
   - `label_t1`: class at `year_t1`
   - `label_t2`: class at `year_t2`
   - `confidence_human`: `high`, `medium`, or `low`
   - `notes`: optional short note (e.g., `"new warehouse built"`, `"mixed road edge"`)
3. Repeat for `test_sites_locked.csv` (`chips/test/TEST_XXXX.png`).
4. Double-check spelling: only the 7 strings above are accepted by the evaluation script.
