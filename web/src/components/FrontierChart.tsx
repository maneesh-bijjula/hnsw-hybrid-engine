import type { FrontierPoint } from '../types';

export function FrontierChart({ points }: { points: FrontierPoint[] }) {
  if (points.length === 0) {
    return null;
  }
  const w = 880;
  const h = 340;
  const padL = 62;
  const padR = 36;
  const padT = 26;
  const padB = 48;
  const pw = w - padL - padR;
  const ph = h - padT - padB;

  const logMin = Math.log10(Math.max(100, Math.min(...points.map((p) => p.qps)) * 0.78));
  const logMax = Math.log10(Math.max(100, Math.max(...points.map((p) => p.qps)) * 1.25));
  const minRec = Math.max(0, Math.min(...points.map((p) => p.recall_at_10)) - 5);
  const maxRec = 101.5;

  const xOf = (qps: number) => padL + ((Math.log10(Math.max(100, qps)) - logMin) / Math.max(0.1, logMax - logMin)) * pw;
  const yOf = (rec: number) => padT + ph - ((rec - minRec) / Math.max(1, maxRec - minRec)) * ph;

  const sorted = [...points].sort((a, b) => a.qps - b.qps);
  const pathD = sorted.map((p, i) => `${i === 0 ? 'M' : 'L'} ${xOf(p.qps).toFixed(1)} ${yOf(p.recall_at_10).toFixed(1)}`).join(' ');

  return (
    <div className="rounded-xl border border-slate-800 bg-[#060a12] p-3">
      <svg viewBox={`0 0 ${w} ${h}`} className="w-full" role="img" aria-label="Recall@10 versus QPS Pareto frontier curve">
        {/* Horizontal grid */}
        {[0, 0.25, 0.5, 0.75, 1].map((t) => {
          const y = padT + ph * (1 - t);
          const rec = minRec + (maxRec - minRec) * t;
          return (
            <g key={t}>
              <line x1={padL} y1={y} x2={w - padR} y2={y} stroke="#1e293b" strokeDasharray="3 4" />
              <text x={padL - 8} y={y + 4} textAnchor="end" fill="#94a3b8" fontSize={10.5} fontFamily="ui-monospace,monospace">
                {rec.toFixed(0)}%
              </text>
            </g>
          );
        })}

        {/* Vertical log-scale grid */}
        {[0, 0.25, 0.5, 0.75, 1].map((t) => {
          const x = padL + pw * t;
          const q = Math.pow(10, logMin + (logMax - logMin) * t);
          return (
            <g key={t}>
              <line x1={x} y1={padT} x2={x} y2={h - padB} stroke="#1e293b" strokeDasharray="3 4" />
              <text x={x} y={h - padB + 18} textAnchor="middle" fill="#94a3b8" fontSize={10.5} fontFamily="ui-monospace,monospace">
                {Math.round(q).toLocaleString()}
              </text>
            </g>
          );
        })}

        <text x={padL + pw / 2} y={h - 10} textAnchor="middle" fill="#cbd5e1" fontSize={11.5} fontFamily="ui-monospace,monospace">
          Throughput (QPS, log scale · higher is better →)
        </text>
        <text transform={`translate(16, ${padT + ph / 2}) rotate(-90)`} textAnchor="middle" fill="#cbd5e1" fontSize={11.5} fontFamily="ui-monospace,monospace">
          Recall@10 vs Exact Oracle (%)
        </text>

        <path d={pathD} fill="none" stroke="#34d399" strokeWidth={2.5} />

        {points.map((p) => {
          const cx = xOf(p.qps);
          const cy = yOf(p.recall_at_10);
          const below = p.ef_search === 32 || p.ef_search === 128;
          return (
            <g key={p.ef_search}>
              <title>{`ef=${p.ef_search}: Recall@10=${p.recall_at_10.toFixed(1)}% · ${Math.round(p.qps)} QPS · p95=${p.p95_us.toFixed(0)}µs`}</title>
              <circle cx={cx} cy={cy} r={7} fill="#064e3b" stroke="#34d399" strokeWidth={2.2} />
              <text x={cx} y={below ? cy + 21 : cy - 12} textAnchor="middle" fill="#e2e8f0" fontSize={10.5} fontFamily="ui-monospace,monospace" fontWeight={700}>
                ef={p.ef_search}
              </text>
            </g>
          );
        })}
      </svg>
    </div>
  );
}
