import { useEffect, useRef, useState } from 'react';
import maplibregl, { type Map as MLMap, type GeoJSONSource } from 'maplibre-gl';
import { MoveHorizontal, Check, Undo2, X } from 'lucide-react';
import { tileUrl } from '../api';
import type { AppConfig, CompareMode, GeoJSONPolygon, OverlayState } from '../types';

interface Props {
  config: AppConfig;
  selectedPolygon: GeoJSONPolygon | null;
  drawingMode: boolean;
  draftCoords: [number, number][];
  onAddDraftPoint: (lngLat: [number, number]) => void;
  onFinishDraw: () => void;
  onUndoDraw: () => void;
  onCancelDraw: () => void;
  jobId: string | null;
  yearA: number;
  yearB: number;
  compareMode: CompareMode;
  onCompareModeChange: (mode: CompareMode) => void;
  overlays: OverlayState;
  onToggleOverlay: (key: keyof OverlayState) => void;
}

const DARK_STYLE: maplibregl.StyleSpecification = {
  version: 8,
  sources: {
    basemap: {
      type: 'raster',
      tiles: ['https://tile.openstreetmap.org/{z}/{x}/{y}.png'],
      tileSize: 256,
      attribution: '© OpenStreetMap contributors',
    },
  },
  layers: [
    {
      id: 'basemap',
      type: 'raster',
      source: 'basemap',
      paint: {
        'raster-saturation': -0.75,
        'raster-brightness-max': 0.50,
        'raster-contrast': 0.18,
      },
    },
  ],
};

function makeDraftGeoJSON(coords: [number, number][]) {
  if (coords.length === 0) {
    return { type: 'FeatureCollection' as const, features: [] };
  }
  const features: GeoJSON.Feature[] = coords.map((c, i) => ({
    type: 'Feature',
    properties: { idx: i },
    geometry: { type: 'Point', coordinates: c },
  }));
  if (coords.length >= 2) {
    features.push({
      type: 'Feature',
      properties: {},
      geometry: { type: 'LineString', coordinates: coords },
    });
  }
  if (coords.length >= 3) {
    features.push({
      type: 'Feature',
      properties: {},
      geometry: { type: 'Polygon', coordinates: [[...coords, coords[0]]] },
    });
  }
  return { type: 'FeatureCollection' as const, features };
}

function fitToGeoJSON(map: MLMap, geom: GeoJSONPolygon) {
  let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
  const walk = (arr: unknown) => {
    if (Array.isArray(arr) && typeof arr[0] === 'number' && typeof arr[1] === 'number') {
      const [x, y] = arr as [number, number];
      minX = Math.min(minX, x); minY = Math.min(minY, y);
      maxX = Math.max(maxX, x); maxY = Math.max(maxY, y);
    } else if (Array.isArray(arr)) {
      arr.forEach(walk);
    }
  };
  walk(geom.coordinates);
  if (Number.isFinite(minX)) {
    map.fitBounds([[minX, minY], [maxX, maxY]], { padding: { top: 64, bottom: 78, left: 48, right: 64 }, duration: 520 });
  }
}

export default function MapCompare({
  config,
  selectedPolygon,
  drawingMode,
  draftCoords,
  onAddDraftPoint,
  onFinishDraw,
  onUndoDraw,
  onCancelDraw,
  jobId,
  yearA,
  yearB,
  compareMode,
  onCompareModeChange,
  overlays,
  onToggleOverlay,
}: Props) {
  const stageRef = useRef<HTMLDivElement>(null);
  const leftRef = useRef<HTMLDivElement>(null);
  const rightRef = useRef<HTMLDivElement>(null);
  const mapARef = useRef<MLMap | null>(null);
  const mapBRef = useRef<MLMap | null>(null);
  const [sliderPct, setSliderPct] = useState(50);
  const draggingRef = useRef(false);
  const drawModeRef = useRef(drawingMode);
  const onAddRef = useRef(onAddDraftPoint);

  drawModeRef.current = drawingMode;
  onAddRef.current = onAddDraftPoint;

  useEffect(() => {
    if (!leftRef.current || !rightRef.current || mapARef.current) return;
    const b = config.aoi.bbox_wgs84;
    const center: [number, number] = [(b.west + b.east) / 2, (b.south + b.north) / 2];

    const mapA = new maplibregl.Map({
      container: leftRef.current, style: DARK_STYLE, center, zoom: 11.1, attributionControl: false,
    });
    const mapB = new maplibregl.Map({
      container: rightRef.current, style: DARK_STYLE, center, zoom: 11.1, attributionControl: false,
    });
    mapB.addControl(new maplibregl.NavigationControl({ showCompass: false }), 'top-right');

    let syncing = false;
    const sync = (src: MLMap, dst: MLMap) => {
      if (syncing) return;
      syncing = true;
      dst.jumpTo({ center: src.getCenter(), zoom: src.getZoom(), bearing: src.getBearing(), pitch: src.getPitch() });
      syncing = false;
    };
    mapA.on('move', () => sync(mapA, mapB));
    mapB.on('move', () => sync(mapB, mapA));

    const addVectors = (m: MLMap) => {
      m.addSource('aoi-boundary', {
        type: 'geojson',
        data: { type: 'Feature', properties: {}, geometry: config.aoi.boundary_geojson },
      });
      m.addLayer({
        id: 'aoi-boundary-line',
        type: 'line',
        source: 'aoi-boundary',
        paint: { 'line-color': '#38bdf8', 'line-width': 2, 'line-dasharray': [4, 3], 'line-opacity': 0.85 },
      });

      m.addSource('user-poly', { type: 'geojson', data: { type: 'FeatureCollection', features: [] } });
      m.addLayer({ id: 'user-poly-fill', type: 'fill', source: 'user-poly', paint: { 'fill-color': '#38bdf8', 'fill-opacity': 0.08 } });
      m.addLayer({ id: 'user-poly-line', type: 'line', source: 'user-poly', paint: { 'line-color': '#f8fafc', 'line-width': 2.2 } });

      m.addSource('draft-poly', { type: 'geojson', data: { type: 'FeatureCollection', features: [] } });
      m.addLayer({ id: 'draft-fill', type: 'fill', source: 'draft-poly', filter: ['==', '$type', 'Polygon'], paint: { 'fill-color': '#38bdf8', 'fill-opacity': 0.18 } });
      m.addLayer({ id: 'draft-line', type: 'line', source: 'draft-poly', filter: ['==', '$type', 'LineString'], paint: { 'line-color': '#38bdf8', 'line-width': 2.2 } });
      m.addLayer({
        id: 'draft-pts', type: 'circle', source: 'draft-poly', filter: ['==', '$type', 'Point'],
        paint: { 'circle-radius': 5, 'circle-color': '#ffffff', 'circle-stroke-width': 2, 'circle-stroke-color': '#0284c7' },
      });
    };

    mapA.on('load', () => addVectors(mapA));
    mapB.on('load', () => addVectors(mapB));

    const handleClick = (e: maplibregl.MapMouseEvent) => {
      if (drawModeRef.current) {
        onAddRef.current([Number(e.lngLat.lng.toFixed(6)), Number(e.lngLat.lat.toFixed(6))]);
      }
    };
    mapA.on('click', handleClick);
    mapB.on('click', handleClick);

    mapARef.current = mapA;
    mapBRef.current = mapB;
    return () => {
      mapA.remove(); mapB.remove();
      mapARef.current = null; mapBRef.current = null;
    };
  }, [config]);

  useEffect(() => {
    for (const m of [mapARef.current, mapBRef.current]) {
      if (m) m.getCanvas().style.cursor = drawingMode ? 'crosshair' : '';
    }
  }, [drawingMode]);

  useEffect(() => {
    for (const m of [mapARef.current, mapBRef.current]) {
      if (!m || !m.isStyleLoaded()) continue;
      const src = m.getSource('user-poly') as GeoJSONSource | undefined;
      if (!src) continue;
      src.setData(selectedPolygon ? { type: 'Feature', properties: {}, geometry: selectedPolygon } : { type: 'FeatureCollection', features: [] });
    }
    if (selectedPolygon && mapARef.current) fitToGeoJSON(mapARef.current, selectedPolygon);
  }, [selectedPolygon]);

  useEffect(() => {
    const gj = makeDraftGeoJSON(draftCoords);
    for (const m of [mapARef.current, mapBRef.current]) {
      if (!m || !m.isStyleLoaded()) continue;
      const src = m.getSource('draft-poly') as GeoJSONSource | undefined;
      if (src) src.setData(gj);
    }
  }, [draftCoords]);

  useEffect(() => {
    const applyLayers = (m: MLMap, side: 'A' | 'B') => {
      if (!m.isStyleLoaded()) return;
      for (const id of ['ls-base', 'ls-conf', 'ls-change', 'ls-below-mmu', 'ls-uncertain']) {
        if (m.getLayer(id)) m.removeLayer(id);
        if (m.getSource(id)) m.removeSource(id);
      }
      if (!jobId) return;

      const beforeId = m.getLayer('user-poly-line') ? 'user-poly-line' : undefined;
      const addRaster = (id: string, layerKey: string, opacity = 1.0) => {
        m.addSource(id, { type: 'raster', tiles: [tileUrl(jobId, layerKey)], tileSize: 256, minzoom: 9, maxzoom: 17 });
        m.addLayer({ id, type: 'raster', source: id, paint: { 'raster-opacity': opacity } }, beforeId);
      };

      const baseLayer = compareMode === 'rgb' ? (side === 'A' ? 'rgb_a' : 'rgb_b') : (side === 'A' ? 'class_a' : 'class_b');
      addRaster('ls-base', baseLayer, compareMode === 'rgb' ? 1.0 : 0.88);
      if (overlays.confidence) addRaster('ls-conf', 'confidence', 0.8);
      if (overlays.change) addRaster('ls-change', 'change', 0.92);
      if (overlays.belowMmu) addRaster('ls-below-mmu', 'below_mmu', 0.85);
      if (overlays.uncertain) addRaster('ls-uncertain', 'uncertain', 0.85);
    };

    const mA = mapARef.current;
    const mB = mapBRef.current;
    if (mA) mA.isStyleLoaded() ? applyLayers(mA, 'A') : mA.once('load', () => applyLayers(mA, 'A'));
    if (mB) mB.isStyleLoaded() ? applyLayers(mB, 'B') : mB.once('load', () => applyLayers(mB, 'B'));
  }, [jobId, compareMode, overlays]);

  useEffect(() => {
    const onMove = (e: MouseEvent | TouchEvent) => {
      if (!draggingRef.current || !stageRef.current) return;
      const rect = stageRef.current.getBoundingClientRect();
      const clientX = 'touches' in e ? e.touches[0].clientX : e.clientX;
      setSliderPct(Math.max(4, Math.min(96, ((clientX - rect.left) / rect.width) * 100)));
    };
    const onUp = () => { draggingRef.current = false; };
    window.addEventListener('mousemove', onMove);
    window.addEventListener('touchmove', onMove);
    window.addEventListener('mouseup', onUp);
    window.addEventListener('touchend', onUp);
    return () => {
      window.removeEventListener('mousemove', onMove);
      window.removeEventListener('touchmove', onMove);
      window.removeEventListener('mouseup', onUp);
      window.removeEventListener('touchend', onUp);
    };
  }, []);

  return (
    <div ref={stageRef} className="map-stage">
      <div ref={leftRef} className="map-layer" />
      <div
        ref={rightRef}
        className="map-layer"
        style={{ clipPath: jobId ? `inset(0 0 0 ${sliderPct}%)` : 'inset(0 0 0 100%)' }}
      />

      {jobId && (
        <>
          <div className="map-tag left tnum">
            {yearA} · {compareMode === 'rgb' ? 'Satellite RGB' : '4-class Map'}
          </div>
          <div className="map-tag right tnum">
            {yearB} · {compareMode === 'rgb' ? 'Satellite RGB' : '4-class Map'}
          </div>
          <div
            className="swipe-handle"
            style={{ left: `${sliderPct}%` }}
            onMouseDown={() => { draggingRef.current = true; }}
            onTouchStart={() => { draggingRef.current = true; }}
            role="slider"
            aria-label="Before and after comparison slider"
            aria-valuemin={0}
            aria-valuemax={100}
            aria-valuenow={Math.round(sliderPct)}
          >
            <div className="swipe-knob"><MoveHorizontal size={17} /></div>
          </div>

          {/* Quick floating layer dock */}
          <div className="map-dock" role="toolbar" aria-label="Map layer controls">
            <button type="button" className={`dock-btn ${compareMode === 'rgb' ? 'active' : ''}`} onClick={() => onCompareModeChange('rgb')}>
              RGB
            </button>
            <button type="button" className={`dock-btn ${compareMode === 'class' ? 'active' : ''}`} onClick={() => onCompareModeChange('class')}>
              Classes
            </button>
            <div className="dock-sep" />
            <button type="button" className={`dock-btn ${overlays.change ? 'active' : ''}`} onClick={() => onToggleOverlay('change')}>
              Change
            </button>
            <button type="button" className={`dock-btn ${overlays.uncertain ? 'active' : ''}`} onClick={() => onToggleOverlay('uncertain')}>
              Uncertain
            </button>
            <button type="button" className={`dock-btn ${overlays.belowMmu ? 'active' : ''}`} onClick={() => onToggleOverlay('belowMmu')}>
              &lt; MMU
            </button>
          </div>
        </>
      )}

      {/* Floating drawing toolbar */}
      {drawingMode && (
        <div className="draw-hud">
          <span className="tnum">Click inside boundary · {draftCoords.length} pts</span>
          <button type="button" className="dock-btn active" onClick={onFinishDraw} disabled={draftCoords.length < 3}>
            <Check size={13} /> Finish
          </button>
          <button type="button" className="dock-btn" onClick={onUndoDraw} disabled={!draftCoords.length}>
            <Undo2 size={13} /> Undo
          </button>
          <button type="button" className="dock-btn" onClick={onCancelDraw}>
            <X size={13} /> Cancel
          </button>
        </div>
      )}

      {/* Empty-state helper */}
      {!jobId && !drawingMode && (
        <div className="empty-hint">
          <strong>Start exploring Greater Noida</strong>
          Draw a polygon inside the dashed boundary, upload a GeoJSON file, or click <b>Sample Area</b> to compare 2019–2026 satellite imagery.
        </div>
      )}

      {/* Legend */}
      <div className="map-legend-float">
        <div className="legend-title">Legend</div>
        <div className="legend-row">
          <span className="swatch" style={{ background: 'transparent', border: '1.5px dashed #38bdf8' }} />
          <span>Greater Noida AOI</span>
        </div>
        {config.classes.map((c) => (
          <div key={c.key} className="legend-row">
            <span className="swatch" style={{ background: c.color }} />
            <span>{c.label}</span>
          </div>
        ))}
        {jobId && overlays.uncertain && (
          <div className="legend-row">
            <span className="swatch" style={{ background: '#d946ef' }} />
            <span>Uncertain (conf &lt; τ)</span>
          </div>
        )}
        {jobId && overlays.belowMmu && (
          <div className="legend-row">
            <span className="swatch" style={{ background: '#94a3b8' }} />
            <span>Filtered (&lt; MMU)</span>
          </div>
        )}
      </div>
    </div>
  );
}
