import type { PcaProjection } from '../types';

const CAT_COLORS: Record<string, string> = {
  consensus: '#38bdf8',
  storage: '#fbbf24',
  authz: '#f472b6',
  inference: '#a78bfa',
  database: '#2dd4bf',
  payments: '#fb923c',
  streaming: '#60a5fa',
  search: '#34d399',
};

export function PcaMap({ data }: { data: PcaProjection }) {
  const w = 960;
  const h = 440;
  const pad = 42;
  const sx = (x: number) => pad + ((x + 1.05) / 2.1) * (w - pad * 2);
  const sy = (y: number) => pad + ((1.05 - y) / 2.1) * (h - pad * 2);
  const qx = sx(data.query_x);
  const qy = sy(data.query_y);

  const retrieved = data.points.filter((p) => p.retrieved_rank !== null);

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap gap-3 text-[11px] text-slate-300">
        {Object.entries(CAT_COLORS).map(([cat, col]) => (
          <span key={cat} className="inline-flex items-center gap-1.5 font-mono">
            <span className="h-2.5 w-2.5 rounded-full" style={{ backgroundColor: col }} />
            {cat}
          </span>
        ))}
        <span className="ml-auto inline-flex items-center gap-1.5 font-mono text-white">
          <span className="text-sm leading-none text-amber-300">★</span> live query
        </span>
      </div>

      <div className="rounded-xl border border-slate-800 bg-[#060a12] p-3">
        <svg viewBox={`0 0 ${w} ${h}`} className="w-full" role="img" aria-label="2D PCA projection of semantic clusters and retrieved neighbors">
          <line x1={pad} y1={h / 2} x2={w - pad} y2={h / 2} stroke="#1e293b" strokeDasharray="3 4" />
          <line x1={w / 2} y1={pad} x2={w / 2} y2={h - pad} stroke="#1e293b" strokeDasharray="3 4" />

          {/* Rays connecting query star to retrieved neighbors */}
          {retrieved.map((p) => (
            <line
              key={`ray-${p.doc_id}`}
              x1={qx}
              y1={qy}
              x2={sx(p.x)}
              y2={sy(p.y)}
              stroke="#34d399"
              strokeWidth={1.1}
              strokeDasharray="4 3"
              opacity={0.55}
            />
          ))}

          {/* Background cluster points */}
          {data.points
            .filter((p) => p.retrieved_rank === null)
            .map((p) => (
              <circle
                key={p.doc_id}
                cx={sx(p.x)}
                cy={sy(p.y)}
                r={3.5}
                fill={CAT_COLORS[p.category] ?? '#94a3b8'}
                opacity={0.52}
              >
                <title>{`#${p.doc_id} ${p.code_token} (${p.category})`}</title>
              </circle>
            ))}

          {/* Highlighted retrieved top-K neighbors */}
          {retrieved.map((p) => (
            <g key={`hit-${p.doc_id}`}>
              <title>{`Rank #${p.retrieved_rank} · ${p.code_token} (${p.category})`}</title>
              <circle
                cx={sx(p.x)}
                cy={sy(p.y)}
                r={8.5}
                fill="#064e3b"
                stroke="#34d399"
                strokeWidth={2}
              />
              <text
                x={sx(p.x)}
                y={sy(p.y) + 3.2}
                textAnchor="middle"
                fill="#ecfdf5"
                fontSize={9}
                fontFamily="ui-monospace,monospace"
                fontWeight={700}
              >
                {p.retrieved_rank}
              </text>
            </g>
          ))}

          {/* Query star */}
          <g transform={`translate(${qx}, ${qy})`}>
            <circle r={12} fill="rgba(251,191,36,0.18)" stroke="#fbbf24" strokeWidth={1.5} />
            <text y={4.5} textAnchor="middle" fill="#fde047" fontSize={14} fontWeight={700}>
              ★
            </text>
          </g>
          <text x={qx + 15} y={qy + 4} fill="#fef08a" fontSize={10.5} fontFamily="ui-monospace,monospace" fontWeight={700}>
            QUERY
          </text>
        </svg>
      </div>
    </div>
  );
}
