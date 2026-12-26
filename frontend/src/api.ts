import type { AppConfig, AreaValidationResponse, GeoJSONPolygon, JobStats, JobStatus } from './types';

const API_ORIGIN = (import.meta.env.VITE_API_BASE || '').replace(/\/+$/, '');
const API_BASE = `${API_ORIGIN}/api/v1`;

async function parseError(res: Response): Promise<string> {
  try {
    const body = await res.json();
    if (body?.error?.message) return String(body.error.message);
    if (body?.detail) return String(body.detail);
  } catch {
    // ignore JSON error
  }
  return `Request failed (${res.status})`;
}

export async function fetchConfig(): Promise<AppConfig> {
  const res = await fetch(`${API_BASE}/config`);
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function validateArea(geometry: unknown): Promise<AreaValidationResponse> {
  const res = await fetch(`${API_BASE}/areas/validate`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ geometry }),
  });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function createJob(params: {
  geometry: GeoJSONPolygon;
  year_a: number;
  year_b: number;
  confidence_threshold: number;
  min_change_patch_ha: number;
}): Promise<JobStatus> {
  const res = await fetch(`${API_BASE}/jobs`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(params),
  });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function fetchJob(jobId: string): Promise<JobStatus> {
  const res = await fetch(`${API_BASE}/jobs/${encodeURIComponent(jobId)}`);
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function fetchJobStats(jobId: string): Promise<JobStats> {
  const res = await fetch(`${API_BASE}/jobs/${encodeURIComponent(jobId)}/stats`);
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export function tileUrl(jobId: string, layer: string): string {
  return `${API_BASE}/jobs/${encodeURIComponent(jobId)}/tiles/${layer}/{z}/{x}/{y}.png`;
}

export function reportPdfUrl(jobId: string): string {
  return `${API_BASE}/jobs/${encodeURIComponent(jobId)}/report.pdf`;
}
