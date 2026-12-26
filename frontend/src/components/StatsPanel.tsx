import { useState } from 'react';
import { ArrowRight, ChevronDown, ChevronUp } from 'lucide-react';
import type { JobStats } from '../types';

interface Props {
  stats: JobStats;
}

export default function StatsPanel({ stats }: Props) {
  const [showMatrix, setShowMatrix] = useState(false);
  const rec = stats.reconciliation;
  const total = Math.max(0.01, rec.total_ha);
  const maxClassHa = Math.max(1, ...stats.per_class.flatMap((c) => [c.year_a_ha, c.year_b_ha]));
  const maxMatrixVal = Math.max(1, ...stats.transition_matrix_ha.flat());

  const pctStable = (rec.no_change_ha / total) * 100;
  const pctChg = rec.changed_confident_pct;
  const pctMmu = rec.below_mmu_pct;
  const pctUnc = rec.uncertain_pct;

  const classColorByKey = Object.fromEntries(stats.per_class.map((c) => [c.key, c.color]));

  return (
    <>
      <div className="card">
        <div className="card-head">
          <h3 className="card-title tnum">Overview · {stats.year_a} → {stats.year_b}</h3>
          {stats.cache_hit && <span className="pill ok">Cached</span>}
        </div>
        <div className="kpi-grid">
          <div className="kpi">
            <div className="kpi-val tnum">{rec.total_ha.toFixed(1)} ha</div>
            <div className="kpi-lbl">Analyzed AOI</div>
          </div>
          <div className="kpi">
            <div className="kpi-val tnum" style={{ color: '#f87171' }}>{rec.changed_confident_ha.toFixed(1)} ha</div>
            <div className="kpi-lbl tnum">Changed ({pctChg.toFixed(1)}%)</div>
          </div>
          <div className="kpi">
            <div className="kpi-val tnum" style={{ color: '#e879f9' }}>{rec.uncertain_ha.toFixed(1)} ha</div>
            <div className="kpi-lbl tnum">Uncertain ({pctUnc.toFixed(1)}%)</div>
          </div>
          <div className="kpi">
            <div className="kpi-val tnum" style={{ color: '#cbd5e1' }}>{rec.below_mmu_ha.toFixed(1)} ha</div>
            <div className="kpi-lbl tnum">Filtered &lt;{stats.min_change_patch_ha} ha ({pctMmu.toFixed(1)}%)</div>
          </div>
        </div>

        {/* Area reconciliation stacked bar */}
        <div className="recon-bar" title="100% AOI area accounting">
          <div style={{ width: `${pctStable}%`, background: '#334155' }} />
          <div style={{ width: `${pctChg}%`, background: '#ef4444' }} />
          <div style={{ width: `${pctMmu}%`, background: '#94a3b8' }} />
          <div style={{ width: `${pctUnc}%`, background: '#d946ef' }} />
        </div>
        <div className="recon-legend tnum">
          <span className="recon-dot"><span className="swatch" style={{ width: 8, height: 8, background: '#334155' }} />Stable {pctStable.toFixed(1)}%</span>
          <span className="recon-dot"><span className="swatch" style={{ width: 8, height: 8, background: '#ef4444' }} />Changed {pctChg.toFixed(1)}%</span>
          <span className="recon-dot"><span className="swatch" style={{ width: 8, height: 8, background: '#94a3b8' }} />&lt;MMU {pctMmu.toFixed(1)}%</span>
          <span className="recon-dot"><span className="swatch" style={{ width: 8, height: 8, background: '#d946ef' }} />Uncertain {pctUnc.toFixed(1)}%</span>
        </div>
      </div>

      <div className="card">
        <div className="card-head">
          <h3 className="card-title">Area by Class (ha)</h3>
          <span className="pill tnum">EPSG:32643</span>
        </div>
        {stats.per_class.map((c) => (
          <div className="bar-row" key={c.key}>
            <div className="bar-head">
              <span style={{ display: 'inline-flex', alignItems: 'center', gap: 6, fontWeight: 500 }}>
                <span className="swatch" style={{ width: 9, height: 9, background: c.color }} />
                {c.label}
              </span>
              <span className={`tnum ${c.net_ha >= 0 ? 'pos' : 'neg'}`}>
                {c.net_ha >= 0 ? '+' : ''}{c.net_ha.toFixed(1)} ha
              </span>
            </div>
            <div className="bar-dual">
              <div className="bar-track" title={`${stats.year_a}: ${c.year_a_ha.toFixed(2)} ha`}>
                <div className="bar-fill" style={{ width: `${Math.max(1.5, (c.year_a_ha / maxClassHa) * 100)}%`, background: c.color, opacity: 0.42 }} />
              </div>
              <div className="bar-track" title={`${stats.year_b}: ${c.year_b_ha.toFixed(2)} ha`}>
                <div className="bar-fill" style={{ width: `${Math.max(1.5, (c.year_b_ha / maxClassHa) * 100)}%`, background: c.color }} />
              </div>
            </div>
          </div>
        ))}
        <div className="helper tnum" style={{ marginBottom: 10 }}>
          Light bar = {stats.year_a} &nbsp;·&nbsp; Solid bar = {stats.year_b}
        </div>

        <table className="stats-tbl tnum">
          <thead>
            <tr>
              <th>Class</th>
              <th>{stats.year_a}</th>
              <th>{stats.year_b}</th>
              <th>Gain</th>
              <th>Loss</th>
            </tr>
          </thead>
          <tbody>
            {stats.per_class.map((c) => (
              <tr key={c.key}>
                <td>{c.label}</td>
                <td>{c.year_a_ha.toFixed(1)}</td>
                <td>{c.year_b_ha.toFixed(1)}</td>
                <td className="pos">+{c.gained_ha.toFixed(1)}</td>
                <td className="neg">-{c.lost_ha.toFixed(1)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <div className="card">
        <div className="card-head">
          <h3 className="card-title">Top Confident Transitions</h3>
          <span className="pill tnum">≥ {stats.min_change_patch_ha} ha</span>
        </div>
        {stats.top_transitions.slice(0, 6).map((t, i) => (
          <div className="trans-row" key={i}>
            <span className="trans-flow">
              <span className="swatch" style={{ width: 9, height: 9, background: classColorByKey[t.from_key] }} />
              <span>{t.from_label}</span>
              <ArrowRight size={12} style={{ color: 'var(--muted)' }} />
              <span className="swatch" style={{ width: 9, height: 9, background: classColorByKey[t.to_key] }} />
              <span>{t.to_label}</span>
            </span>
            <span className="trans-ha tnum">{t.area_ha.toFixed(1)} ha</span>
          </div>
        ))}
        {stats.top_transitions.length === 0 && (
          <div className="helper">No confident transitions above {stats.min_change_patch_ha} ha.</div>
        )}

        <button
          type="button"
          style={{ width: '100%', marginTop: 8, justifyContent: 'space-between' }}
          onClick={() => setShowMatrix((v) => !v)}
        >
          <span>4×4 Transition Matrix (ha)</span>
          {showMatrix ? <ChevronUp size={14} /> : <ChevronDown size={14} />}
        </button>

        {showMatrix && (
          <table className="stats-tbl tnum" style={{ marginTop: 8 }}>
            <thead>
              <tr>
                <th>From \ To</th>
                {stats.per_class.map((c) => <th key={c.key}>{c.label.slice(0, 5)}</th>)}
              </tr>
            </thead>
            <tbody>
              {stats.per_class.map((c, i) => (
                <tr key={c.key}>
                  <td>{c.label}</td>
                  {stats.transition_matrix_ha[i].map((v, j) => {
                    const alpha = v > 0 ? Math.min(0.45, 0.08 + (v / maxMatrixVal) * 0.45) : 0;
                    const bg = i === j
                      ? `rgba(56, 189, 248, ${alpha * 0.6})`
                      : `rgba(248, 113, 113, ${alpha})`;
                    return (
                      <td key={j} style={{ background: bg, opacity: v === 0 ? 0.35 : 1, borderRadius: 3 }}>
                        {v.toFixed(1)}
                      </td>
                    );
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>
    </>
  );
}
