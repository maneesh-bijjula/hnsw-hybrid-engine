import type { TraceStep } from '../types';

export function TraversalViz({
  steps,
  layers,
  maxLayer,
}: {
  steps: TraceStep[];
  layers: number[];
  maxLayer: number;
}) {
  const numLayers = Math.max(maxLayer + 1, layers.length, 1);
  const layerOrder = Array.from({ length: numLayers }, (_, i) => numLayers - 1 - i);
  const w = 1040;
  const bandH = 82;
  const topPad = 24;
  const h = topPad + numLayers * bandH + 24;

  // Group steps per layer, capping visual nodes per layer for crisp spacing.
  const byLayer = new Map<number, TraceStep[]>();
  for (const s of steps) {
    const arr = byLayer.get(s.layer) ?? [];
    if (arr.length < 10) arr.push(s);
    byLayer.set(s.layer, arr);
  }

  const coords: Array<{ x: number; y: number; step: TraceStep }> = [];
  for (const l of layerOrder) {
    const rowIdx = numLayers - 1 - l;
    const cy = topPad + rowIdx * bandH + bandH / 2;
    const row = byLayer.get(l) ?? [];
    const span = Math.max(row.length, 1);
    row.forEach((s, idx) => {
      const cx = 190 + (span === 1 ? 380 : (idx / (span - 1)) * 760);
      coords.push({ x: cx, y: cy, step: s });
    });
  }

  // Link consecutive steps along the greedy descent.
  const links: Array<{ x1: number; y1: number; x2: number; y2: number; drop: boolean }> = [];
  for (let i = 1; i < coords.length; i++) {
    links.push({
      x1: coords[i - 1].x,
      y1: coords[i - 1].y,
      x2: coords[i].x,
      y2: coords[i].y,
      drop: coords[i - 1].step.layer !== coords[i].step.layer,
    });
  }

  return (
    <div className="overflow-x-auto rounded-xl border border-slate-800 bg-[#060a12] p-3">
      <svg viewBox={`0 0 ${w} ${h}`} className="w-full min-w-[780px]" role="img" aria-label="HNSW multi-layer greedy search traversal">
        <defs>
          <marker id="arr-cyan" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
            <path d="M 0 1 L 10 5 L 0 9 z" fill="#38bdf8" />
          </marker>
          <marker id="arr-em" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
            <path d="M 0 1 L 10 5 L 0 9 z" fill="#34d399" />
          </marker>
        </defs>

        {layerOrder.map((l, rowIdx) => {
          const y = topPad + rowIdx * bandH;
          const count = layers[l] ?? 0;
          return (
            <g key={l}>
              <rect x={16} y={y + 8} width={w - 32} height={bandH - 16} rx={12} fill={l === 0 ? 'rgba(16,185,129,0.06)' : 'rgba(56,189,248,0.04)'} stroke={l === 0 ? 'rgba(16,185,129,0.25)' : 'rgba(148,163,184,0.16)'} />
              <text x={32} y={y + 38} fill={l === 0 ? '#6ee7b7' : '#7dd3fc'} fontSize={12} fontFamily="ui-monospace,monospace" fontWeight={700}>
                LAYER {l} {l === numLayers - 1 ? '(ENTRY)' : l === 0 ? '(BASE)' : ''}
              </text>
              <text x={32} y={y + 55} fill="#94a3b8" fontSize={10} fontFamily="ui-monospace,monospace">
                {count.toLocaleString()} nodes
              </text>
            </g>
          );
        })}

        {links.map((lk, idx) => (
          <line
            key={idx}
            x1={lk.x1}
            y1={lk.y1}
            x2={lk.x2}
            y2={lk.y2}
            stroke={lk.drop ? '#38bdf8' : '#34d399'}
            strokeWidth={lk.drop ? 1.8 : 1.5}
            strokeDasharray={lk.drop ? '5 4' : undefined}
            markerEnd={lk.drop ? 'url(#arr-cyan)' : 'url(#arr-em)'}
            opacity={0.75}
          />
        ))}

        {coords.map((c, idx) => {
          const isFirst = idx === 0;
          const isL0 = c.step.layer === 0;
          return (
            <g key={`${c.step.layer}-${c.step.node_id}-${idx}`}>
              <title>{`node:${c.step.node_id} (${c.step.code_token}) dist=${c.step.distance.toFixed(4)} cat=${c.step.category}`}</title>
              <rect
                x={c.x - 42}
                y={c.y - 20}
                width={84}
                height={40}
                rx={9}
                fill={isFirst ? '#0c4a6e' : isL0 ? '#064e3b' : '#0f172a'}
                stroke={isFirst ? '#38bdf8' : isL0 ? '#34d399' : '#64748b'}
                strokeWidth={isFirst ? 2 : 1.2}
              />
              <text x={c.x} y={c.y - 3} textAnchor="middle" fill="#f8fafc" fontSize={10.5} fontFamily="ui-monospace,monospace" fontWeight={700}>
                #{c.step.node_id}
              </text>
              <text x={c.x} y={c.y + 11} textAnchor="middle" fill="#94a3b8" fontSize={9.2} fontFamily="ui-monospace,monospace">
                d={c.step.distance.toFixed(2)}
              </text>
            </g>
          );
        })}
      </svg>
    </div>
  );
}
