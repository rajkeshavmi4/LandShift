import { describe, expect, it } from 'vitest';
import { reportPdfUrl, tileUrl } from './api';

describe('API URL builders', () => {
  it('builds tile URLs with encoded job ID', () => {
    expect(tileUrl('abc-123', 'change')).toBe('/api/v1/jobs/abc-123/tiles/change/{z}/{x}/{y}.png');
  });

  it('builds PDF report URL', () => {
    expect(reportPdfUrl('abc-123')).toBe('/api/v1/jobs/abc-123/report.pdf');
  });
});
