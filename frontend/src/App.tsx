import { useEffect, useRef, useState } from 'react';
import {
  Upload, Pencil, AlertCircle, Play, Layers, BarChart3, ShieldCheck,
  SlidersHorizontal, Download, Sparkles, CheckCircle2,
} from 'lucide-react';
import { createJob, fetchConfig, fetchJob, fetchJobStats, reportPdfUrl, validateArea } from './api';
import MapCompare from './components/MapCompare';
import StatsPanel from './components/StatsPanel';
import type { AppConfig, CompareMode, GeoJSONPolygon, JobStats, JobStatus, OverlayState } from './types';

type SidebarTab = 'setup' | 'results' | 'quality';

const SAMPLE_POLYGON: GeoJSONPolygon = {
  type: 'Polygon',
  coordinates: [
    [
      [77.46, 28.45],
      [77.52, 28.45],
      [77.52, 28.51],
      [77.46, 28.51],
      [77.46, 28.45],
    ],
  ],
};

const YEAR_PRESETS: [number, number][] = [
  [2019, 2026],
  [2020, 2025],
  [2022, 2026],
];

export default function App() {
  const [config, setConfig] = useState<AppConfig | null>(null);
  const [loadErr, setLoadErr] = useState<string | null>(null);
  const [tab, setTab] = useState<SidebarTab>('setup');

  const [selectedPolygon, setSelectedPolygon] = useState<GeoJSONPolygon | null>(null);
  const [areaHa, setAreaHa] = useState<number | null>(null);
  const [vertexCount, setVertexCount] = useState<number | null>(null);
  const [areaMsg, setAreaMsg] = useState<{ kind: 'ok' | 'err' | 'info'; text: string } | null>(null);

  const [drawingMode, setDrawingMode] = useState(false);
  const [draftCoords, setDraftCoords] = useState<[number, number][]>([]);

  const [yearA, setYearA] = useState(2020);
  const [yearB, setYearB] = useState(2025);
  const [confThreshold, setConfThreshold] = useState(0.40);
  const [mmuHa, setMmuHa] = useState(0.5);

  const [job, setJob] = useState<JobStatus | null>(null);
  const [stats, setStats] = useState<JobStats | null>(null);
  const [jobErr, setJobErr] = useState<string | null>(null);
  const pollRef = useRef<number | null>(null);

  const [compareMode, setCompareMode] = useState<CompareMode>('rgb');
  const [overlays, setOverlays] = useState<OverlayState>({
    change: true,
    uncertain: true,
    belowMmu: false,
    confidence: false,
  });

  useEffect(() => {
    fetchConfig()
      .then((c) => {
        setConfig(c);
        setConfThreshold(c.limits.default_conf_threshold);
        setMmuHa(c.limits.default_min_change_patch_ha);
      })
      .catch((e) => setLoadErr(e instanceof Error ? e.message : String(e)));
    return () => {
      if (pollRef.current) window.clearInterval(pollRef.current);
    };
  }, []);

  async function validateAndSet(raw: unknown, label: string) {
    setAreaMsg({ kind: 'info', text: 'Validating geometry against Greater Noida AOI...' });
    try {
      const res = await validateArea(raw);
      setSelectedPolygon(res.normalized_geojson);
      setAreaHa(res.area_ha);
      setVertexCount(res.vertex_count);
      const warn = res.warnings.length ? ` (${res.warnings.join(' ')})` : '';
      setAreaMsg({ kind: 'ok', text: `${label}: ${res.area_ha.toFixed(2)} ha valid${warn}` });
      setDrawingMode(false);
      setDraftCoords([]);
    } catch (e) {
      setAreaHa(null);
      setVertexCount(null);
      setAreaMsg({ kind: 'err', text: e instanceof Error ? e.message : 'Invalid geometry' });
    }
  }

  async function handleFinishDraw() {
    if (draftCoords.length < 3) {
      setAreaMsg({ kind: 'err', text: 'Add at least 3 vertices to close a polygon.' });
      return;
    }
    await validateAndSet({ type: 'Polygon', coordinates: [[...draftCoords, draftCoords[0]]] }, 'Drawn polygon');
  }

  async function handleFileUpload(file: File | undefined) {
    if (!file) return;
    try {
      const parsed = JSON.parse(await file.text());
      await validateAndSet(parsed, file.name);
    } catch {
      setAreaMsg({ kind: 'err', text: 'Could not parse uploaded file as valid GeoJSON.' });
    }
  }

  async function handleAnalyze() {
    if (!selectedPolygon) return;
    if (yearA === yearB) {
      setJobErr('Please choose two different years.');
      return;
    }
    if (pollRef.current) window.clearInterval(pollRef.current);
    setJobErr(null);
    setStats(null);
    try {
      const created = await createJob({
        geometry: selectedPolygon,
        year_a: yearA,
        year_b: yearB,
        confidence_threshold: confThreshold,
        min_change_patch_ha: mmuHa,
      });
      setJob(created);
      if (created.status === 'completed') {
        const st = await fetchJobStats(created.job_id);
        setStats(st);
        setTab('results');
        return;
      }
      pollRef.current = window.setInterval(async () => {
        try {
          const cur = await fetchJob(created.job_id);
          setJob(cur);
          if (cur.status === 'completed') {
            if (pollRef.current) window.clearInterval(pollRef.current);
            const st = await fetchJobStats(cur.job_id);
            setStats(st);
            setTab('results');
          } else if (cur.status === 'failed') {
            if (pollRef.current) window.clearInterval(pollRef.current);
            setJobErr(cur.error_message || 'Analysis job failed.');
          }
        } catch (err) {
          if (pollRef.current) window.clearInterval(pollRef.current);
          setJobErr(err instanceof Error ? err.message : 'Polling failed.');
        }
      }, 320);
    } catch (e) {
      setJobErr(e instanceof Error ? e.message : 'Failed to start analysis.');
    }
  }

  const toggleOverlay = (key: keyof OverlayState) =>
    setOverlays((o) => ({ ...o, [key]: !o[key] }));

  if (loadErr) {
    return (
      <div style={{ padding: 28, maxWidth: 500, margin: '80px auto' }} className="card">
        <h2 style={{ margin: '0 0 8px' }}>Cannot connect to LandShift API</h2>
        <div className="msg err">{loadErr}</div>
        <p className="helper" style={{ marginTop: 10 }}>
          Start FastAPI on port 8000: <code>uvicorn backend.app.main:app --port 8000</code>
        </p>
      </div>
    );
  }

  if (!config) {
    return <div style={{ padding: 32, color: 'var(--muted)' }}>Loading LandShift…</div>;
  }

  const running = job?.status === 'queued' || job?.status === 'running';
  const vs = config.validation_summary;
  const chg = vs.change_at_frozen_tau;

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand-row">
          <div className="brand-mark">LS</div>
          <div className="brand-text">
            <span className="brand-title">LandShift</span>
            <span className="brand-sub">{config.aoi.display_name} · {config.season_label}</span>
          </div>
        </div>
        <div className="brand-row">
          <span className="pill accent hide-sm">{config.model_version}</span>
          <span className="pill ok">
            <span className="dot-live" />
            Precomputed · {config.years[0]}–{config.years[config.years.length - 1]}
          </span>
        </div>
      </header>

      <div className="disclaimer-bar">
        <AlertCircle size={14} style={{ flexShrink: 0 }} />
        <span>
          <strong>Visible land cover change only.</strong> Never establishes legal ownership, property boundaries, land title, or encroachment.
        </span>
      </div>

      <div className="workspace">
        <aside className="sidebar">
          <div className="tab-bar" role="tablist">
            <button type="button" role="tab" className={`tab-btn ${tab === 'setup' ? 'active' : ''}`} onClick={() => setTab('setup')}>
              <SlidersHorizontal size={13} /> Analyze
            </button>
            <button type="button" role="tab" className={`tab-btn ${tab === 'results' ? 'active' : ''}`} disabled={!stats} onClick={() => setTab('results')}>
              <BarChart3 size={13} /> Results
              {stats && <span className="tab-badge">✓</span>}
            </button>
            <button type="button" role="tab" className={`tab-btn ${tab === 'quality' ? 'active' : ''}`} onClick={() => setTab('quality')}>
              <ShieldCheck size={13} /> Quality
            </button>
          </div>

          <div className="sidebar-scroll">
            {tab === 'setup' && (
              <>
                <div className="card">
                  <div className="card-head">
                    <h3 className="card-title"><span className="step-num">1</span> Area of Interest</h3>
                    {areaHa !== null && (
                      <button
                        type="button"
                        className="ghost"
                        onClick={() => { setSelectedPolygon(null); setAreaHa(null); setVertexCount(null); setAreaMsg(null); setStats(null); setJob(null); }}
                      >
                        Clear
                      </button>
                    )}
                  </div>
                  <div className="action-grid" style={{ marginBottom: 8 }}>
                    <button
                      type="button"
                      className={drawingMode ? 'active' : ''}
                      onClick={() => { setDrawingMode((v) => !v); setDraftCoords([]); }}
                    >
                      <Pencil size={13} /> {drawingMode ? 'Drawing…' : 'Draw Polygon'}
                    </button>
                    <label className="file-btn">
                      <Upload size={13} /> Upload GeoJSON
                      <input type="file" accept=".geojson,.json" onChange={(e) => handleFileUpload(e.target.files?.[0])} />
                    </label>
                  </div>
                  <button
                    type="button"
                    style={{ width: '100%' }}
                    onClick={() => validateAndSet(SAMPLE_POLYGON, 'Central Greater Noida')}
                  >
                    <Sparkles size={13} style={{ color: 'var(--accent)' }} /> Use Sample Area (Central Greater Noida)
                  </button>
                  {areaMsg && (
                    <div className={`msg ${areaMsg.kind}`}>
                      {areaMsg.kind === 'ok' && <CheckCircle2 size={14} style={{ flexShrink: 0, marginTop: 1 }} />}
                      <span>{areaMsg.text}{vertexCount !== null && areaMsg.kind === 'ok' ? ` · ${vertexCount} vertices` : ''}</span>
                    </div>
                  )}
                </div>

                <div className="card">
                  <div className="card-head">
                    <h3 className="card-title"><span className="step-num">2</span> Years &amp; Filters</h3>
                  </div>

                  <div className="preset-row">
                    {YEAR_PRESETS.map(([a, b]) => (
                      <button
                        key={`${a}-${b}`}
                        type="button"
                        className={`chip tnum ${yearA === a && yearB === b ? 'active' : ''}`}
                        onClick={() => { setYearA(a); setYearB(b); }}
                      >
                        {a} → {b}
                      </button>
                    ))}
                  </div>

                  <div className="field-grid">
                    <label className="field">
                      Before (Year A)
                      <select value={yearA} onChange={(e) => setYearA(Number(e.target.value))}>
                        {config.years.map((y) => <option key={y} value={y}>{y}</option>)}
                      </select>
                    </label>
                    <label className="field">
                      After (Year B)
                      <select value={yearB} onChange={(e) => setYearB(Number(e.target.value))}>
                        {config.years.map((y) => <option key={y} value={y}>{y}</option>)}
                      </select>
                    </label>
                  </div>

                  <label className="field" style={{ marginBottom: 11 }}>
                    <div className="slider-head">
                      <span>Confidence threshold (τ)</span>
                      <span className="slider-val tnum">{confThreshold.toFixed(2)}</span>
                    </div>
                    <input type="range" min={0} max={0.8} step={0.05} value={confThreshold} onChange={(e) => setConfThreshold(Number(e.target.value))} />
                    <span className="helper">Pixels with min(conf) &lt; τ are flagged as uncertain.</span>
                  </label>

                  <label className="field" style={{ marginBottom: 12 }}>
                    <div className="slider-head">
                      <span>Min change patch (MMU)</span>
                      <span className="slider-val tnum">{mmuHa.toFixed(1)} ha</span>
                    </div>
                    <input type="range" min={0} max={5} step={0.1} value={mmuHa} onChange={(e) => setMmuHa(Number(e.target.value))} />
                    <span className="helper">Filters isolated speckles smaller than {Math.round(mmuHa * 100)} px (8-connected).</span>
                  </label>

                  <button type="button" className="primary" disabled={!selectedPolygon || running || yearA === yearB} onClick={handleAnalyze}>
                    <Play size={14} />
                    {running ? `Processing (${job?.progress ?? 0}%)…` : 'Analyze Land Change'}
                  </button>
                  {running && job && (
                    <>
                      <div className="helper" style={{ marginTop: 6 }}>{job.stage}</div>
                      <div className="progress-bar"><div style={{ width: `${job.progress}%` }} /></div>
                    </>
                  )}
                  {jobErr && <div className="msg err">{jobErr}</div>}
                </div>

                {stats && (
                  <div className="card">
                    <div className="card-head">
                      <h3 className="card-title"><Layers size={12} /> Active Map Layers</h3>
                    </div>
                    <div className="seg-pair">
                      <button type="button" className={compareMode === 'rgb' ? 'active' : ''} onClick={() => setCompareMode('rgb')}>
                        RGB Swipe
                      </button>
                      <button type="button" className={compareMode === 'class' ? 'active' : ''} onClick={() => setCompareMode('class')}>
                        4-Class Swipe
                      </button>
                    </div>
                    <div className="toggle-list">
                      <label className="toggle-item">
                        <input type="checkbox" checked={overlays.change} onChange={() => toggleOverlay('change')} />
                        <span>Confident change (≥ {stats.min_change_patch_ha} ha)</span>
                      </label>
                      <label className="toggle-item">
                        <input type="checkbox" checked={overlays.uncertain} onChange={() => toggleOverlay('uncertain')} />
                        <span className="swatch" style={{ background: '#d946ef' }} />
                        <span>Uncertain mask (conf &lt; τ)</span>
                      </label>
                      <label className="toggle-item">
                        <input type="checkbox" checked={overlays.belowMmu} onChange={() => toggleOverlay('belowMmu')} />
                        <span className="swatch" style={{ background: '#94a3b8' }} />
                        <span>Filtered patches (&lt; MMU)</span>
                      </label>
                      <label className="toggle-item">
                        <input type="checkbox" checked={overlays.confidence} onChange={() => toggleOverlay('confidence')} />
                        <span>Confidence heatmap</span>
                      </label>
                    </div>
                  </div>
                )}
              </>
            )}

            {tab === 'results' && stats && <StatsPanel stats={stats} />}

            {tab === 'quality' && (
              <>
                <div className="card">
                  <div className="card-head">
                    <h3 className="card-title">Model Validation</h3>
                    <span className="pill warn">{config.scheme}</span>
                  </div>
                  <div className="msg warn" style={{ marginTop: 0 }}>
                    <AlertCircle size={14} style={{ flexShrink: 0, marginTop: 1 }} />
                    <span>
                      Numbers are <strong>{config.metrics_label}</strong>.<br />
                      Locked test set: <strong>{config.test_status}</strong>.
                    </span>
                  </div>
                  <div className="metric-grid tnum">
                    <div className="metric-chip">
                      <div className="v">{vs.mean_macro_f1_weighted.toFixed(3)}</div>
                      <div className="k">Weighted Mean mF1</div>
                    </div>
                    <div className="metric-chip">
                      <div className="v">{vs.mean_miou_weighted.toFixed(3)}</div>
                      <div className="k">Weighted Mean mIoU</div>
                    </div>
                    <div className="metric-chip">
                      <div className="v">{vs.oa_2020_unweighted.toFixed(3)} / {vs.oa_2025_unweighted.toFixed(3)}</div>
                      <div className="k">OA 2020 / 2025 (u)</div>
                    </div>
                    <div className="metric-chip">
                      <div className="v">{chg.all_w.f1.toFixed(3)} / {chg.all_u.f1.toFixed(3)}</div>
                      <div className="k">Change F1 (w / u, τ={chg.tau.toFixed(2)})</div>
                    </div>
                  </div>
                  <div className="helper">Active version: <code>{config.model_version}</code></div>
                </div>

                <div className="card">
                  <div className="card-head">
                    <h3 className="card-title">Known Limitations</h3>
                  </div>
                  <ul className="lim-list" style={{ marginTop: 0 }}>
                    {config.known_limitations.map((lim, i) => <li key={i}>{lim}</li>)}
                  </ul>
                </div>

                <div className="card">
                  <div className="card-head">
                    <h3 className="card-title">Data Attributions</h3>
                  </div>
                  <ul className="lim-list" style={{ marginTop: 0 }}>
                    {config.attributions.map((a, i) => <li key={i}>{a}</li>)}
                  </ul>
                </div>
              </>
            )}
          </div>

          {stats && tab === 'results' && (
            <div className="sidebar-footer">
              <a className="primary-btn" href={reportPdfUrl(stats.job_id)} download>
                <Download size={15} /> Download PDF Report
              </a>
            </div>
          )}
        </aside>

        <MapCompare
          config={config}
          selectedPolygon={selectedPolygon}
          drawingMode={drawingMode}
          draftCoords={draftCoords}
          onAddDraftPoint={(pt) => setDraftCoords((c) => [...c, pt])}
          onFinishDraw={handleFinishDraw}
          onUndoDraw={() => setDraftCoords((c) => c.slice(0, -1))}
          onCancelDraw={() => { setDrawingMode(false); setDraftCoords([]); }}
          jobId={stats ? stats.job_id : null}
          yearA={yearA}
          yearB={yearB}
          compareMode={compareMode}
          onCompareModeChange={setCompareMode}
          overlays={overlays}
          onToggleOverlay={toggleOverlay}
        />
      </div>
    </div>
  );
}
