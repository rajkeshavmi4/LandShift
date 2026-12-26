"""Blind local web UI for paired two-year LandShift hand-labelling.

Design guarantees:
- Shows BOTH years side-by-side (2020 & 2025 RGB + SWIR/NIR/Red 4-panel chip).
- NEVER exposes model predictions, Dynamic World, WorldCover, or sampling strata.
- Supports all 6 classes + 'unsure', human confidence, notes, Undo, and auto-Resume.
- Atomically persists every edit directly to CSV (never touches locked GeoJSONs).
- Defaults strictly to `val`; refuses to auto-load `test` unless explicitly selected.

Run:
    .\.venv\Scripts\python.exe tools\label_ui.py --port 8765
"""

from __future__ import annotations

import argparse
import csv
import json
import mimetypes
import os
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

REPO_ROOT = Path(__file__).resolve().parent.parent
VAL_DIR = REPO_ROOT / "data" / "validation"

ALLOWED_LABELS = [
    ("water", "1", "Water", "#2B83BA"),
    ("trees", "2", "Trees", "#1B7837"),
    ("other_vegetation", "3", "Other veg (grass/shrub)", "#A6D96A"),
    ("cropland", "4", "Cropland", "#E6AB02"),
    ("built_up", "5", "Built-up", "#D7191C"),
    ("bare_land", "6", "Bare land", "#B89B74"),
    ("unsure", "7", "Unsure / mixed", "#7A7A7A"),
]
ALLOWED_LABEL_KEYS = {k for k, _, _, _ in ALLOWED_LABELS}
ALLOWED_CONF = {"", "high", "medium", "low"}

SPLIT_FILES = {
    "val": VAL_DIR / "val_sites.csv",
    "test": VAL_DIR / "test_sites_locked.csv",
}

_FILE_LOCK = threading.Lock()


def _read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)
    return fieldnames, rows


def _write_csv_atomic(path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def _blind_site_payload(row: dict[str, str]) -> dict[str, str]:
    """Strip stratum, coordinates, and any non-imagery cues so labelling is 100% blind."""
    return {
        "site_id": row["site_id"],
        "year_t1": row["year_t1"],
        "year_t2": row["year_t2"],
        "chip_url": "/" + row["chip_path"].replace("\\", "/"),
        "label_t1": row.get("label_t1", ""),
        "label_t2": row.get("label_t2", ""),
        "confidence_human": row.get("confidence_human", ""),
        "notes": row.get("notes", ""),
    }


HTML_PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>LandShift — Blind Validation Labelling</title>
<style>
  :root {
    --bg: #0f1419; --card: #171e26; --border: #2a3441; --text: #e8eef5;
    --muted: #93a1b2; --accent: #38bdf8; --warn: #f59e0b; --ok: #22c55e;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: system-ui, -apple-system, Segoe UI, sans-serif; background: var(--bg); color: var(--text); }
  header {
    display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 12px;
    padding: 12px 20px; background: var(--card); border-bottom: 1px solid var(--border);
  }
  .brand { font-weight: 700; font-size: 16px; display: flex; align-items: center; gap: 10px; }
  .pill { font-size: 11px; padding: 3px 8px; border-radius: 999px; background: #1e293b; color: var(--accent); border: 1px solid var(--border); }
  .pill.blind { color: var(--ok); }
  .controls { display: flex; align-items: center; gap: 10px; font-size: 13px; }
  select, button, input[type=text] {
    background: #10161d; color: var(--text); border: 1px solid var(--border);
    border-radius: 6px; padding: 6px 10px; font-size: 13px;
  }
  button { cursor: pointer; transition: 0.12s; }
  button:hover:not(:disabled) { border-color: var(--accent); background: #1c2631; }
  button:disabled { opacity: 0.45; cursor: not-allowed; }
  main { max-width: 1320px; margin: 16px auto; padding: 0 16px 32px; }
  .banner {
    display: none; margin-bottom: 12px; padding: 10px 14px; border-radius: 8px;
    border: 1px solid #92400e; background: #2b1e08; color: #fde68a; font-size: 13px;
  }
  .progress-wrap { background: var(--card); border: 1px solid var(--border); border-radius: 8px; padding: 10px 14px; margin-bottom: 12px; }
  .progress-top { display: flex; justify-content: space-between; font-size: 13px; margin-bottom: 6px; }
  .bar { height: 8px; background: #0b0f14; border-radius: 999px; overflow: hidden; }
  .bar > div { height: 100%; background: linear-gradient(90deg, #38bdf8, #22c55e); transition: width 0.2s; }
  .chip-card { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 12px; margin-bottom: 12px; text-align: center; }
  .chip-card img { width: 100%; max-height: 460px; object-fit: contain; border-radius: 6px; background: #000; }
  .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
  @media (max-width: 860px) { .grid { grid-template-columns: 1fr; } }
  .panel { background: var(--card); border: 2px solid var(--border); border-radius: 10px; padding: 12px; }
  .panel.active { border-color: var(--accent); box-shadow: 0 0 0 1px rgba(56,189,248,0.25); }
  .panel h3 { margin: 0 0 10px; font-size: 14px; display: flex; justify-content: space-between; align-items: center; }
  .cls-grid { display: grid; grid-template-columns: repeat(2, 1fr); gap: 8px; }
  .cls-btn {
    display: flex; align-items: center; gap: 8px; text-align: left; padding: 9px 10px;
    border-radius: 7px; border: 1px solid var(--border); background: #10161d; color: var(--text); font-size: 13px;
  }
  .cls-btn.selected { border-color: #fff; background: #263547; font-weight: 600; }
  .swatch { width: 14px; height: 14px; border-radius: 3px; flex-shrink: 0; border: 1px solid rgba(255,255,255,0.25); }
  .kbd { margin-left: auto; font-family: monospace; font-size: 11px; color: var(--muted); background: #0b0f14; padding: 1px 5px; border-radius: 4px; }
  .footer-bar {
    margin-top: 12px; background: var(--card); border: 1px solid var(--border); border-radius: 10px;
    padding: 12px; display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px;
  }
  .meta-group { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
  .primary { background: #0284c7; border-color: #38bdf8; color: #fff; font-weight: 600; }
  .primary:hover:not(:disabled) { background: #0369a1; }
  .status { font-size: 12px; color: var(--muted); margin-top: 8px; text-align: center; }
  .shortcuts { font-size: 12px; color: var(--muted); margin-top: 10px; line-height: 1.5; text-align: center; }
  .done-box { display: none; background: #0c2618; border: 1px solid #166534; color: #bbf7d0; padding: 12px; border-radius: 8px; margin-bottom: 12px; font-size: 13px; }
</style>
</head>
<body>
<header>
  <div class="brand">
    <span>LandShift Labelling</span>
    <span class="pill blind">BLIND MODE — no model / DW / WC / strata shown</span>
  </div>
  <div class="controls">
    <label>Split:
      <select id="splitSel">
        <option value="val">val (200 sites — label FIRST)</option>
        <option value="test">test (200 locked sites)</option>
      </select>
    </label>
    <label>Filter:
      <select id="filterSel">
        <option value="all">All sites</option>
        <option value="unlabelled">Unlabelled only</option>
      </select>
    </label>
    <button id="undoBtn" disabled>Undo (Z)</button>
  </div>
</header>

<main>
  <div id="testBanner" class="banner">
    <strong>Locked test split selected.</strong> Only label these sites blindly from visible imagery. Do not evaluate or tune on this split.
  </div>
  <div id="doneBox" class="done-box"></div>

  <div class="progress-wrap">
    <div class="progress-top">
      <span id="siteTitle">Loading...</span>
      <span id="progressText">0 / 0 labelled</span>
    </div>
    <div class="bar"><div id="progressBar" style="width:0%"></div></div>
  </div>

  <div class="chip-card">
    <img id="chipImg" alt="Paired satellite imagery chip" />
  </div>

  <div class="grid">
    <div id="panelT1" class="panel active" onclick="setActiveYear(1)">
      <h3>
        <span id="titleT1">Year 1</span>
        <span id="valT1" class="pill">—</span>
      </h3>
      <div id="btnsT1" class="cls-grid"></div>
    </div>
    <div id="panelT2" class="panel" onclick="setActiveYear(2)">
      <h3>
        <span id="titleT2">Year 2</span>
        <span>
          <button type="button" onclick="event.stopPropagation(); sameAsT1();" style="padding:3px 8px;font-size:11px;margin-right:6px;">Same as T1 (S)</button>
          <span id="valT2" class="pill">—</span>
        </span>
      </h3>
      <div id="btnsT2" class="cls-grid"></div>
    </div>
  </div>

  <div class="footer-bar">
    <div class="meta-group">
      <label style="font-size:12px;color:var(--muted);">Confidence:
        <select id="confSel">
          <option value="">(optional)</option>
          <option value="high">high</option>
          <option value="medium">medium</option>
          <option value="low">low</option>
        </select>
      </label>
      <input id="notesInput" type="text" placeholder="Optional note (e.g. new warehouse, mixed edge)" style="width:280px;" />
    </div>
    <div class="meta-group">
      <button id="prevBtn">&larr; Prev</button>
      <button id="nextBtn">Next &rarr;</button>
      <button id="saveBtn" class="primary">Save &amp; Next (Enter)</button>
    </div>
  </div>
  <div id="statusMsg" class="status">Auto-saves directly to CSV on every selection.</div>
  <div class="shortcuts">
    Keys: <b>1–7</b> assign active year (auto-advances 2020 &rarr; 2025 &rarr; save &amp; next) &nbsp;|&nbsp;
    <b>S</b> same as T1 &nbsp;|&nbsp; <b>Tab</b> switch year &nbsp;|&nbsp;
    <b>Z</b> undo last save &nbsp;|&nbsp; <b>&larr;/&rarr;</b> navigate &nbsp;|&nbsp;
    <b>H/M/L</b> confidence &nbsp;|&nbsp; <b>Enter</b> save &amp; next
  </div>
</main>

<script>
let CLASSES = [];
let sites = [];
let idx = 0;
let activeYear = 1;
let undoStack = [];
let currentSplit = 'val';
let draft = { label_t1: '', label_t2: '', confidence_human: '', notes: '' };

function isLabelled(s) { return !!(s.label_t1 && s.label_t2); }

async function loadSplit(split) {
  currentSplit = split;
  document.getElementById('testBanner').style.display = (split === 'test') ? 'block' : 'none';
  const res = await fetch(`/api/sites?split=${encodeURIComponent(split)}`);
  const data = await res.json();
  CLASSES = data.classes;
  sites = data.sites;
  undoStack = [];
  updateUndoBtn();
  buildClassButtons();
  // Auto-resume at first unlabelled site
  const firstUn = sites.findIndex(s => !isLabelled(s));
  idx = firstUn >= 0 ? firstUn : 0;
  render();
}

function buildClassButtons() {
  for (const yr of [1, 2]) {
    const host = document.getElementById(yr === 1 ? 'btnsT1' : 'btnsT2');
    host.innerHTML = '';
    for (const c of CLASSES) {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'cls-btn';
      btn.dataset.key = c.key;
      btn.innerHTML = `<span class="swatch" style="background:${c.color}"></span><span>${c.label}</span><span class="kbd">${c.hotkey}</span>`;
      btn.onclick = (e) => { e.stopPropagation(); pickLabel(yr, c.key); };
      host.appendChild(btn);
    }
  }
}

function setActiveYear(yr) {
  activeYear = yr;
  document.getElementById('panelT1').classList.toggle('active', yr === 1);
  document.getElementById('panelT2').classList.toggle('active', yr === 2);
}

function updateUndoBtn() {
  document.getElementById('undoBtn').disabled = undoStack.length === 0;
}

function render() {
  if (!sites.length) return;
  const s = sites[idx];
  draft = {
    label_t1: s.label_t1 || '',
    label_t2: s.label_t2 || '',
    confidence_human: s.confidence_human || '',
    notes: s.notes || '',
  };
  const labelledCount = sites.filter(isLabelled).length;
  const pct = (100 * labelledCount / sites.length).toFixed(1);
  document.getElementById('progressText').textContent = `${labelledCount} / ${sites.length} labelled (${pct}%)`;
  document.getElementById('progressBar').style.width = `${pct}%`;
  document.getElementById('siteTitle').textContent = `${s.site_id}  (${idx + 1} of ${sites.length})`;
  document.getElementById('chipImg').src = s.chip_url;
  document.getElementById('titleT1').textContent = `${s.year_t1} (Left pair)`;
  document.getElementById('titleT2').textContent = `${s.year_t2} (Right pair)`;
  document.getElementById('confSel').value = draft.confidence_human;
  document.getElementById('notesInput').value = draft.notes;
  document.getElementById('prevBtn').disabled = idx === 0;
  document.getElementById('nextBtn').disabled = idx === sites.length - 1;
  const doneBox = document.getElementById('doneBox');
  if (labelledCount === sites.length) {
    doneBox.style.display = 'block';
    doneBox.textContent = `All ${sites.length} ${currentSplit} sites are labelled and saved to CSV!`;
  } else {
    doneBox.style.display = 'none';
  }
  syncSelectionUI();
  setActiveYear(draft.label_t1 && !draft.label_t2 ? 2 : 1);
}

function syncSelectionUI() {
  document.getElementById('valT1').textContent = draft.label_t1 || '—';
  document.getElementById('valT2').textContent = draft.label_t2 || '—';
  document.querySelectorAll('#btnsT1 .cls-btn').forEach(b => b.classList.toggle('selected', b.dataset.key === draft.label_t1));
  document.querySelectorAll('#btnsT2 .cls-btn').forEach(b => b.classList.toggle('selected', b.dataset.key === draft.label_t2));
}

async function pickLabel(yr, key) {
  if (yr === 1) {
    draft.label_t1 = key;
    syncSelectionUI();
    setActiveYear(2);
    await saveCurrent(false);
  } else {
    draft.label_t2 = key;
    syncSelectionUI();
    if (draft.label_t1 && draft.label_t2) {
      await saveCurrent(true);
    } else {
      await saveCurrent(false);
    }
  }
}

async function sameAsT1() {
  if (!draft.label_t1) return;
  draft.label_t2 = draft.label_t1;
  syncSelectionUI();
  await saveCurrent(true);
}

async function saveCurrent(advance) {
  const s = sites[idx];
  const prevState = {
    idx, site_id: s.site_id,
    label_t1: s.label_t1, label_t2: s.label_t2,
    confidence_human: s.confidence_human, notes: s.notes,
  };
  draft.confidence_human = document.getElementById('confSel').value;
  draft.notes = document.getElementById('notesInput').value.trim();

  const res = await fetch('/api/save', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ split: currentSplit, site_id: s.site_id, ...draft }),
  });
  const out = await res.json();
  if (!res.ok) {
    document.getElementById('statusMsg').textContent = `Save failed: ${out.error}`;
    return;
  }
  undoStack.push(prevState);
  if (undoStack.length > 100) undoStack.shift();
  updateUndoBtn();

  Object.assign(s, draft);
  document.getElementById('statusMsg').textContent = `Saved ${s.site_id} (${s.label_t1 || '—'} -> ${s.label_t2 || '—'}) to CSV.`;
  if (advance) {
    moveNext();
  } else {
    const labelledCount = sites.filter(isLabelled).length;
    document.getElementById('progressText').textContent = `${labelledCount} / ${sites.length} labelled (${(100 * labelledCount / sites.length).toFixed(1)}%)`;
    document.getElementById('progressBar').style.width = `${(100 * labelledCount / sites.length).toFixed(1)}%`;
  }
}

async function undoLast() {
  if (!undoStack.length) return;
  const prev = undoStack.pop();
  updateUndoBtn();
  const res = await fetch('/api/save', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      split: currentSplit, site_id: prev.site_id,
      label_t1: prev.label_t1, label_t2: prev.label_t2,
      confidence_human: prev.confidence_human, notes: prev.notes,
    }),
  });
  if (res.ok) {
    Object.assign(sites[prev.idx], {
      label_t1: prev.label_t1, label_t2: prev.label_t2,
      confidence_human: prev.confidence_human, notes: prev.notes,
    });
    idx = prev.idx;
    render();
    document.getElementById('statusMsg').textContent = `Undid edit on ${prev.site_id}.`;
  }
}

function moveNext() {
  const onlyUn = document.getElementById('filterSel').value === 'unlabelled';
  if (onlyUn) {
    for (let i = idx + 1; i < sites.length; i++) {
      if (!isLabelled(sites[i])) { idx = i; render(); return; }
    }
    for (let i = 0; i < idx; i++) {
      if (!isLabelled(sites[i])) { idx = i; render(); return; }
    }
  }
  if (idx < sites.length - 1) idx++;
  render();
}

function movePrev() {
  if (idx > 0) idx--;
  render();
}

document.getElementById('splitSel').onchange = (e) => loadSplit(e.target.value);
document.getElementById('prevBtn').onclick = movePrev;
document.getElementById('nextBtn').onclick = moveNext;
document.getElementById('saveBtn').onclick = () => saveCurrent(true);
document.getElementById('undoBtn').onclick = undoLast;
document.getElementById('confSel').onchange = () => saveCurrent(false);

document.addEventListener('keydown', (e) => {
  if (e.target.tagName === 'INPUT' || e.target.tagName === 'SELECT') return;
  const k = e.key.toLowerCase();
  const c = CLASSES.find(x => x.hotkey === k);
  if (c) { e.preventDefault(); pickLabel(activeYear, c.key); return; }
  if (k === 's') { e.preventDefault(); sameAsT1(); return; }
  if (k === 'z') { e.preventDefault(); undoLast(); return; }
  if (k === 'tab') { e.preventDefault(); setActiveYear(activeYear === 1 ? 2 : 1); return; }
  if (k === 'arrowright') { e.preventDefault(); moveNext(); return; }
  if (k === 'arrowleft') { e.preventDefault(); movePrev(); return; }
  if (k === 'enter') { e.preventDefault(); saveCurrent(true); return; }
  if (k === 'h') { document.getElementById('confSel').value = 'high'; saveCurrent(false); }
  if (k === 'm') { document.getElementById('confSel').value = 'medium'; saveCurrent(false); }
  if (k === 'l') { document.getElementById('confSel').value = 'low'; saveCurrent(false); }
});

loadSplit('val');
</script>
</body>
</html>
"""


class LabelHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args) -> None:
        return  # Quiet console

    def _send_json(self, code: int, payload: dict) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path in ("/", "/index.html"):
            body = HTML_PAGE.encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if parsed.path == "/api/sites":
            qs = parse_qs(parsed.query)
            split = qs.get("split", ["val"])[0]
            if split not in SPLIT_FILES:
                self._send_json(400, {"error": "Invalid split; expected 'val' or 'test'."})
                return
            csv_path = SPLIT_FILES[split]
            if not csv_path.exists():
                self._send_json(404, {"error": f"CSV not found: {csv_path}"})
                return
            with _FILE_LOCK:
                _, rows = _read_csv(csv_path)
            payload = {
                "split": split,
                "classes": [
                    {"key": k, "hotkey": hk, "label": lbl, "color": col}
                    for k, hk, lbl, col in ALLOWED_LABELS
                ],
                "sites": [_blind_site_payload(r) for r in rows],
            }
            self._send_json(200, payload)
            return

        if parsed.path.startswith("/chips/"):
            rel = parsed.path.lstrip("/")
            full = (VAL_DIR / rel).resolve()
            if not str(full).startswith(str((VAL_DIR / "chips").resolve())) or not full.is_file():
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            ctype, _ = mimetypes.guess_type(str(full))
            data = full.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", ctype or "application/octet-stream")
            self.send_header("Cache-Control", "public, max-age=86400")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return

        self.send_error(HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path != "/api/save":
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0 or length > 65536:
            self._send_json(400, {"error": "Invalid body size."})
            return
        try:
            body = json.loads(self.rfile.read(length).decode("utf-8"))
        except json.JSONDecodeError:
            self._send_json(400, {"error": "Invalid JSON."})
            return

        split = str(body.get("split", ""))
        site_id = str(body.get("site_id", ""))
        l1 = str(body.get("label_t1", "")).strip()
        l2 = str(body.get("label_t2", "")).strip()
        conf = str(body.get("confidence_human", "")).strip()
        notes = str(body.get("notes", "")).strip()[:500]

        if split not in SPLIT_FILES:
            self._send_json(400, {"error": "Invalid split."})
            return
        if l1 and l1 not in ALLOWED_LABEL_KEYS:
            self._send_json(400, {"error": f"Invalid label_t1: {l1}"})
            return
        if l2 and l2 not in ALLOWED_LABEL_KEYS:
            self._send_json(400, {"error": f"Invalid label_t2: {l2}"})
            return
        if conf not in ALLOWED_CONF:
            self._send_json(400, {"error": f"Invalid confidence_human: {conf}"})
            return

        csv_path = SPLIT_FILES[split]
        with _FILE_LOCK:
            fieldnames, rows = _read_csv(csv_path)
            found = False
            for r in rows:
                if r["site_id"] == site_id:
                    r["label_t1"] = l1
                    r["label_t2"] = l2
                    r["confidence_human"] = conf
                    r["notes"] = notes
                    found = True
                    break
            if not found:
                self._send_json(404, {"error": f"Unknown site_id: {site_id}"})
                return
            _write_csv_atomic(csv_path, fieldnames, rows)

        self._send_json(200, {"ok": True, "site_id": site_id})


def main() -> None:
    parser = argparse.ArgumentParser(description="Start blind local LandShift labelling UI")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--open-browser", action="store_true")
    args = parser.parse_args()

    server = ThreadingHTTPServer((args.host, args.port), LabelHandler)
    url = f"http://{args.host}:{args.port}/"
    print(f"LandShift blind labelling UI running at {url}")
    if args.open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
