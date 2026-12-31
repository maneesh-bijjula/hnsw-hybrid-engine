import { useCallback, useEffect, useState } from 'react';
import {
  Activity,
  Award,
  CheckCircle2,
  Cpu,
  Database,
  Gauge,
  HelpCircle,
  Layers,
  Network,
  Plus,
  RefreshCw,
  ScatterChart,
  Search,
  ShieldCheck,
  Sliders,
  Sparkles,
  Trash2,
  XCircle,
} from 'lucide-react';
import { FrontierChart } from './components/FrontierChart';
import { PcaMap } from './components/PcaMap';
import { TraversalViz } from './components/TraversalViz';
import type {
  DocItem,
  EvalReport,
  ExplainReport,
  FrontierResponse,
  OverviewData,
  PcaProjection,
  QuantResponse,
  SearchResponse,
  TuneReport,
} from './types';

type Tab = 'arena' | 'traversal' | 'pca' | 'frontier' | 'quant' | 'autotune' | 'evals' | 'corpus';

const PRESET_QUERIES = [
  { label: 'Exact ID: ERR-4091-ZK', query: 'ERR-4091-ZK', tenant: '', cat: '' },
  { label: 'Exact ID + Intent', query: 'INC-8824-LSM durability crash recovery', tenant: 'acme', cat: '' },
  { label: 'Paraphrase: Payments', query: 'invoice billing stripe money', tenant: '', cat: '' },
  { label: 'Paraphrase: LLM Infra', query: 'model prompt gpu gateway', tenant: '', cat: '' },
  { label: 'Pre-Filter: Globex CVE', query: 'CVE-2026-9104 cross tenant filter', tenant: 'globex', cat: 'authz' },
];

async function api<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(path, {
    ...init,
    headers: { 'Content-Type': 'application/json', ...(init?.headers ?? {}) },
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new Error((data as { error?: string }).error || `HTTP ${res.status}`);
  }
  return data as T;
}

export default function App() {
  const [tab, setTab] = useState<Tab>('arena');
  const [overview, setOverview] = useState<OverviewData | null>(null);
  const [searchRes, setSearchRes] = useState<SearchResponse | null>(null);
  const [frontier, setFrontier] = useState<FrontierResponse | null>(null);
  const [quant, setQuant] = useState<QuantResponse | null>(null);
  const [evals, setEvals] = useState<EvalReport | null>(null);
  const [docs, setDocs] = useState<DocItem[]>([]);
  const [promText, setPromText] = useState('');
  const [busy, setBusy] = useState(false);
  const [toast, setToast] = useState<{ kind: 'ok' | 'err'; msg: string } | null>(null);

  // Query state
  const [query, setQuery] = useState('ERR-4091-ZK');
  const [tenantFilter, setTenantFilter] = useState('');
  const [catFilter, setCatFilter] = useState('');
  const [fusionMode, setFusionMode] = useState<'dbsf' | 'rrf'>('dbsf');
  const [useSharded, setUseSharded] = useState(true);
  const [useRerank, setUseRerank] = useState(true);
  const [efSearch, setEfSearch] = useState(64);
  const [alpha, setAlpha] = useState(0.5);
  const [kRrf, setKRrf] = useState(60);
  const [explainRep, setExplainRep] = useState<ExplainReport | null>(null);
  const [pcaData, setPcaData] = useState<PcaProjection | null>(null);
  const [targetRecall, setTargetRecall] = useState(95);
  const [maxP95Us, setMaxP95Us] = useState(250);
  const [tuneRep, setTuneRep] = useState<TuneReport | null>(null);

  // Upsert state
  const [newTitle, setNewTitle] = useState('');
  const [newBody, setNewBody] = useState('');
  const [newTenant, setNewTenant] = useState('acme');
  const [newCat, setNewCat] = useState('search');
  const [newCode, setNewCode] = useState('EXP-2026-01');
  const [snapInfo, setSnapInfo] = useState<{ bytes: number; crc32c: string; verified: boolean; docs: number; edges: number } | null>(null);
  const [compactInfo, setCompactInfo] = useState<{ docs_before: number; docs_after: number; tombstones_reclaimed: number; duration_ms: number; crc32c: string | null } | null>(null);

  const flash = useCallback((kind: 'ok' | 'err', msg: string) => {
    setToast({ kind, msg });
    window.setTimeout(() => setToast((p) => (p?.msg === msg ? null : p)), 4500);
  }, []);

  const refreshAll = useCallback(async () => {
    try {
      const [ov, fr, qt, ev, dl, pca, tr] = await Promise.all([
        api<OverviewData>('/api/overview'),
        api<FrontierResponse>('/api/v1/frontier'),
        api<QuantResponse>('/api/v1/quant-compare'),
        api<EvalReport>('/api/v1/evals'),
        api<{ items: DocItem[] }>('/api/v1/documents?limit=15'),
        api<PcaProjection>('/api/v1/pca', { method: 'POST', body: JSON.stringify({ query }) }),
        api<TuneReport>('/api/v1/autotune', { method: 'POST', body: JSON.stringify({ target_recall_pct: targetRecall, max_p95_us: maxP95Us }) }),
      ]);
      setOverview(ov);
      setFrontier(fr);
      setQuant(qt);
      setEvals(ev);
      setDocs(dl.items ?? []);
      setPcaData(pca);
      setTuneRep(tr);
      const mr = await fetch('/metrics');
      if (mr.ok) setPromText(await mr.text());
    } catch (err) {
      flash('err', err instanceof Error ? err.message : 'Failed to load engine state');
    }
  }, [flash, query, targetRecall, maxP95Us]);

  const runSearch = useCallback(
    async (override?: { query: string; tenant: string; cat: string; mode?: 'dbsf' | 'rrf'; sharded?: boolean; rerank?: boolean }) => {
      const q = (override?.query ?? query).trim();
      if (!q) return;
      setBusy(true);
      try {
        const res = await api<SearchResponse>('/api/v1/search', {
          method: 'POST',
          body: JSON.stringify({
            query: q,
            fusion_mode: override?.mode ?? fusionMode,
            sharded: override?.sharded ?? useSharded,
            rerank: override?.rerank ?? useRerank,
            k: 6,
            ef_search: efSearch,
            k_rrf: kRrf,
            alpha,
            tenant_id: (override?.tenant ?? tenantFilter) || undefined,
            category: (override?.cat ?? catFilter) || undefined,
          }),
        });
        setSearchRes(res);
      } catch (err) {
        flash('err', err instanceof Error ? err.message : 'Search failed');
      } finally {
        setBusy(false);
      }
    },
    [query, tenantFilter, catFilter, fusionMode, useSharded, useRerank, efSearch, kRrf, alpha, flash],
  );

  const runExplain = useCallback(
    async (docId: number) => {
      try {
        const rep = await api<ExplainReport>('/api/v1/explain', {
          method: 'POST',
          body: JSON.stringify({
            query,
            doc_id: docId,
            fusion_mode: fusionMode,
            alpha,
            k_rrf: kRrf,
            tenant_id: tenantFilter || undefined,
            category: catFilter || undefined,
          }),
        });
        setExplainRep(rep);
      } catch (err) {
        flash('err', err instanceof Error ? err.message : 'Explain failed');
      }
    },
    [query, fusionMode, alpha, kRrf, tenantFilter, catFilter, flash],
  );

  useEffect(() => {
    void refreshAll();
  }, [refreshAll]);

  useEffect(() => {
    if (overview && !searchRes) {
      void runSearch(PRESET_QUERIES[0]);
    }
  }, [overview, searchRes, runSearch]);

  const bestRecall = frontier?.points.reduce((a, b) => (b.recall_at_10 > a.recall_at_10 ? b : a), frontier.points[0]);

  return (
    <div className="mx-auto min-h-screen max-w-[1380px] px-5 py-6 text-slate-100">
      {/* Header */}
      <header className="mb-5 flex flex-wrap items-center justify-between gap-4 border-b border-slate-800/80 pb-4">
        <div className="flex items-center gap-3">
          <div className="flex h-10 w-10 items-center justify-center rounded-xl border border-emerald-500/30 bg-emerald-500/10 text-emerald-300">
            <Network className="h-5 w-5" />
          </div>
          <div>
            <h1 className="text-lg font-semibold tracking-tight text-white">HNSW Hybrid Engine</h1>
            <p className="text-xs text-slate-400">
              Zero-dependency Rust · HNSW Algorithm 4 + Okapi BM25 + RRF Fusion · Recall@10 vs QPS Pareto Frontier
            </p>
          </div>
        </div>
        <div className="flex items-center gap-2">
          <span className="rounded-full border border-emerald-500/30 bg-emerald-500/10 px-3 py-1 font-mono text-xs text-emerald-300">
            0 external crates
          </span>
          <span className="rounded-full border border-slate-700 bg-slate-900 px-3 py-1 font-mono text-xs text-slate-300">
            v{overview?.version ?? '1.0.0'} · {overview?.dim ?? 64}d · M={overview?.m ?? 16}
          </span>
          <button
            type="button"
            onClick={() => void refreshAll()}
            className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-900 px-3 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-800"
          >
            <RefreshCw className="h-3.5 w-3.5" /> Refresh
          </button>
        </div>
      </header>

      {toast && (
        <div
          className={`mb-4 flex items-center gap-2 rounded-xl border px-4 py-2 text-xs ${
            toast.kind === 'ok'
              ? 'border-emerald-500/30 bg-emerald-500/10 text-emerald-200'
              : 'border-rose-500/30 bg-rose-500/10 text-rose-200'
          }`}
        >
          {toast.kind === 'ok' ? <CheckCircle2 className="h-4 w-4" /> : <XCircle className="h-4 w-4" />}
          {toast.msg}
        </div>
      )}

      {/* KPI Strip */}
      <section className="mb-5 grid grid-cols-2 gap-3 md:grid-cols-6">
        <Kpi label="Indexed Docs" value={(overview?.docs_live ?? 0).toLocaleString()} sub={`${overview?.tombstones ?? 0} tombstones · WAL ${overview?.wal_records ?? 0}`} />
        <Kpi label="Graph Edges" value={(overview?.edges ?? 0).toLocaleString()} sub={`${overview?.layers.length ?? 0} HNSW layers`} accent="text-sky-300" />
        <Kpi label="Peak Recall@10" value={bestRecall ? `${bestRecall.recall_at_10.toFixed(1)}%` : '—'} sub="vs exact oracle" accent="text-emerald-300" />
        <Kpi label="DBSF / RRF MRR" value={evals ? `${evals.dbsf.mrr_at_10.toFixed(3)}` : '—'} sub={`RRF ${evals?.hybrid.mrr_at_10.toFixed(2) ?? '—'} · Vec ${evals?.vector.mrr_at_10.toFixed(2) ?? '—'}`} accent="text-amber-300" />
        <Kpi label="SQ8 / PQ / BQ" value={`${overview?.sq8_kb?.toFixed(0) ?? '—'}/${overview?.pq_kb?.toFixed(0) ?? '—'}/${overview?.bq_kb?.toFixed(0) ?? '—'} KB`} sub="4× / 32× / 31× vs FP32" accent="text-cyan-300" />
        <Kpi label="Build Time" value={`${(overview?.build_time_ms ?? 0).toFixed(0)} ms`} sub={`${overview?.shards ?? 4} shards · ${overview?.metric ?? 'cosine'}`} />
      </section>

      {/* Tabs */}
      <nav role="tablist" className="mb-5 flex gap-1 overflow-x-auto rounded-xl border border-slate-800/80 bg-slate-900/60 p-1">
        {(
          [
            ['arena', 'Arena', Search],
            ['traversal', 'Traversal', Network],
            ['pca', 'PCA Map', ScatterChart],
            ['frontier', 'Frontier', Gauge],
            ['quant', 'Quant (4-Way)', Cpu],
            ['autotune', 'Auto-Tuner', Sliders],
            ['evals', 'Evals (4-Way)', Award],
            ['corpus', 'Corpus & WAL', Database],
          ] as const
        ).map(([id, label, Icon]) => (
          <button
            key={id}
            role="tab"
            type="button"
            aria-selected={tab === id}
            onClick={() => setTab(id)}
            className={`inline-flex cursor-pointer items-center gap-1.5 whitespace-nowrap rounded-lg px-3 py-2 text-[11.5px] font-medium transition ${
              tab === id ? 'bg-emerald-500/15 text-emerald-200 ring-1 ring-emerald-500/30' : 'text-slate-400 hover:bg-slate-800/70 hover:text-slate-200'
            }`}
          >
            <Icon className="h-3.5 w-3.5" />
            {label}
          </button>
        ))}
      </nav>

      {/* 1. Hybrid Search Arena */}
      {tab === 'arena' && (
        <div className="space-y-4">
          <div className="space-y-3 rounded-2xl border border-slate-800/80 bg-slate-900/60 p-4">
            <div className="flex flex-wrap gap-1.5">
              {PRESET_QUERIES.map((p) => (
                <button
                  key={p.label}
                  type="button"
                  onClick={() => {
                    setQuery(p.query);
                    setTenantFilter(p.tenant);
                    setCatFilter(p.cat);
                    void runSearch(p);
                  }}
                  className="cursor-pointer rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1 text-[11px] text-slate-300 hover:border-emerald-500/40 hover:text-emerald-200"
                >
                  {p.label}
                </button>
              ))}
            </div>
            <div className="grid gap-3 md:grid-cols-12">
              <div className="md:col-span-5">
                <label className="block space-y-1 text-[11px] text-slate-400">
                  <span>Query (free text or exact ticket ID)</span>
                  <input
                    value={query}
                    onChange={(e) => setQuery(e.target.value)}
                    onKeyDown={(e) => e.key === 'Enter' && void runSearch()}
                    className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 font-mono text-xs text-white focus:border-emerald-500 focus:outline-none"
                  />
                </label>
              </div>
              <div className="md:col-span-2">
                <label className="block space-y-1 text-[11px] text-slate-400">
                  <span>Tenant</span>
                  <select value={tenantFilter} onChange={(e) => setTenantFilter(e.target.value)} className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2 py-2 font-mono text-xs text-white">
                    <option value="">All tenants</option>
                    <option value="acme">acme</option>
                    <option value="globex">globex</option>
                    <option value="initech">initech</option>
                  </select>
                </label>
              </div>
              <div className="md:col-span-2">
                <label className="block space-y-1 text-[11px] text-slate-400">
                  <span>Category</span>
                  <select value={catFilter} onChange={(e) => setCatFilter(e.target.value)} className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2 py-2 font-mono text-xs text-white">
                    <option value="">All topics</option>
                    {['consensus', 'storage', 'authz', 'inference', 'database', 'payments', 'streaming', 'search'].map((c) => (
                      <option key={c} value={c}>{c}</option>
                    ))}
                  </select>
                </label>
              </div>
              <div className="md:col-span-1">
                <label className="block space-y-1 text-[11px] text-slate-400">
                  <span>ef={efSearch}</span>
                  <input type="range" min={16} max={256} step={16} value={efSearch} onChange={(e) => setEfSearch(Number(e.target.value))} className="mt-2 w-full accent-emerald-400" />
                </label>
              </div>
              <div className="flex items-end md:col-span-2">
                <button
                  type="button"
                  disabled={busy}
                  onClick={() => void runSearch()}
                  className="inline-flex w-full cursor-pointer items-center justify-center gap-1.5 rounded-lg bg-emerald-500 px-3 py-2 text-xs font-semibold text-slate-950 hover:bg-emerald-400 disabled:opacity-50"
                >
                  <Search className="h-3.5 w-3.5" /> Run Arena
                </button>
              </div>
            </div>
            {searchRes && (
              <div className="flex flex-wrap items-center gap-2 pt-1 font-mono text-[10.5px] text-slate-300">
                <span className="rounded bg-slate-950 px-2 py-0.5 text-emerald-300">{searchRes.latency_us} µs</span>
                <span className="rounded bg-slate-950 px-2 py-0.5 text-sky-300">strategy: {searchRes.filter_strategy} ({searchRes.selectivity_pct.toFixed(1)}%)</span>
                <span className="rounded bg-slate-950 px-2 py-0.5 text-cyan-300">{searchRes.trace.distance_computations} dist evals ({searchRes.dist_evals_saved_pct.toFixed(1)}% saved vs brute-force)</span>
                <span className="rounded bg-amber-500/15 px-2 py-0.5 text-amber-300">mode={searchRes.fusion_mode.toUpperCase()} · α={alpha.toFixed(2)} · {searchRes.rescued_count} rescued</span>
                {searchRes.sharded && searchRes.shard_latencies_us && (
                  <span className="inline-flex items-center gap-1 rounded bg-sky-500/15 px-2 py-0.5 text-sky-300">
                    <Layers className="h-3 w-3" /> shards=[{searchRes.shard_latencies_us.join(',')}µs] skew={searchRes.skew_ratio?.toFixed(2)}×
                  </span>
                )}
                <div className="ml-auto flex items-center gap-1.5">
                  <button
                    type="button"
                    onClick={() => {
                      const next = !useSharded;
                      setUseSharded(next);
                      void runSearch({ query, tenant: tenantFilter, cat: catFilter, sharded: next });
                    }}
                    className={`cursor-pointer rounded border px-2 py-0.5 text-[10px] ${
                      useSharded ? 'border-sky-500/50 bg-sky-500/20 text-sky-200' : 'border-slate-700 bg-slate-950 text-slate-400'
                    }`}
                  >
                    4-Shard
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      const next = !useRerank;
                      setUseRerank(next);
                      void runSearch({ query, tenant: tenantFilter, cat: catFilter, rerank: next });
                    }}
                    className={`cursor-pointer rounded border px-2 py-0.5 text-[10px] ${
                      useRerank ? 'border-amber-500/50 bg-amber-500/20 text-amber-200' : 'border-slate-700 bg-slate-950 text-slate-400'
                    }`}
                  >
                    Re-Rank
                  </button>
                  {(['dbsf', 'rrf'] as const).map((m) => (
                    <button
                      key={m}
                      type="button"
                      onClick={() => {
                        setFusionMode(m);
                        void runSearch({ query, tenant: tenantFilter, cat: catFilter, mode: m });
                      }}
                      className={`cursor-pointer rounded border px-2 py-0.5 text-[10px] uppercase ${
                        fusionMode === m ? 'border-emerald-500/50 bg-emerald-500/20 text-emerald-200' : 'border-slate-700 bg-slate-950 text-slate-400'
                      }`}
                    >
                      {m}
                    </button>
                  ))}
                  <input type="range" min={0} max={1} step={0.1} value={alpha} onChange={(e) => setAlpha(Number(e.target.value))} className="w-20 accent-amber-400" title="Vector weight alpha" />
                  <button type="button" onClick={() => setKRrf(kRrf === 60 ? 20 : 60)} className="cursor-pointer rounded border border-slate-700 bg-slate-950 px-2 py-0.5 text-[10px] hover:border-amber-400">
                    k={kRrf}
                  </button>
                </div>
              </div>
            )}
          </div>

          {searchRes && (
            <div className="grid gap-4 lg:grid-cols-3">
              {/* BM25 */}
              <div className="space-y-2.5 rounded-2xl border border-slate-800/80 bg-slate-900/60 p-4">
                <div className="flex items-center justify-between">
                  <h2 className="text-xs font-semibold uppercase tracking-wide text-amber-300">Okapi BM25 (Lexical)</h2>
                  <span className="font-mono text-[10px] text-slate-400">{searchRes.bm25_hits.length} hits</span>
                </div>
                {searchRes.bm25_hits.length === 0 ? (
                  <div className="rounded-xl border border-dashed border-slate-700 bg-slate-950/60 p-5 text-center text-xs text-slate-400">
                    Zero literal term matches — classic vocabulary gap!
                  </div>
                ) : (
                  searchRes.bm25_hits.map((h) => (
                    <div key={h.doc.id} className="rounded-xl border border-slate-800 bg-[#060a12] p-3 text-xs">
                      <div className="flex items-center justify-between font-mono text-[10px]">
                        <span className="text-amber-300">#{h.rank} · {h.doc.code_token}</span>
                        <span className="text-slate-400">score {h.score.toFixed(2)}</span>
                      </div>
                      <div className="mt-1 font-medium text-slate-100">{h.doc.title}</div>
                      <div className="mt-1 flex flex-wrap gap-1 font-mono text-[9.5px]">
                        <span className="rounded bg-slate-800 px-1.5 py-0.5 text-slate-300">{h.doc.tenant_id}</span>
                        {h.matched_terms.slice(0, 3).map((t) => (
                          <span key={t} className="rounded bg-amber-500/15 px-1.5 py-0.5 text-amber-300">{t}</span>
                        ))}
                      </div>
                    </div>
                  ))
                )}
              </div>

              {/* HNSW Vector */}
              <div className="space-y-2.5 rounded-2xl border border-slate-800/80 bg-slate-900/60 p-4">
                <div className="flex items-center justify-between">
                  <h2 className="text-xs font-semibold uppercase tracking-wide text-sky-300">HNSW Vector (Semantic)</h2>
                  <span className="font-mono text-[10px] text-slate-400">{searchRes.trace.hops} upper hops</span>
                </div>
                {searchRes.vector_hits.map((h) => (
                  <div key={h.doc.id} className="rounded-xl border border-slate-800 bg-[#060a12] p-3 text-xs">
                    <div className="flex items-center justify-between font-mono text-[10px]">
                      <span className="text-sky-300">#{h.rank} · {h.doc.code_token}</span>
                      <span className="text-slate-400">cos {h.similarity.toFixed(3)}</span>
                    </div>
                    <div className="mt-1 font-medium text-slate-100">{h.doc.title}</div>
                    <div className="mt-1 flex gap-1 font-mono text-[9.5px]">
                      <span className="rounded bg-slate-800 px-1.5 py-0.5 text-slate-300">{h.doc.tenant_id}</span>
                      <span className="rounded bg-sky-500/15 px-1.5 py-0.5 text-sky-300">{h.doc.category}</span>
                    </div>
                  </div>
                ))}
              </div>

              {/* Fused Hybrid (DBSF / RRF) */}
              <div className="space-y-2.5 rounded-2xl border border-emerald-500/30 bg-slate-900/60 p-4">
                <div className="flex items-center justify-between">
                  <h2 className="inline-flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wide text-emerald-300">
                    <Sparkles className="h-3.5 w-3.5" /> {searchRes.fusion_mode.toUpperCase()} Hybrid (Fused)
                  </h2>
                  <span className="font-mono text-[10px] text-emerald-400">
                    {searchRes.fusion_mode === 'dbsf' ? 'μ±3σ' : `k=${searchRes.k_rrf}`}
                  </span>
                </div>
                {searchRes.rrf_hits.map((h) => (
                  <div key={h.doc.id} className={`rounded-xl border p-3 text-xs ${h.rescued_by_hybrid ? 'border-emerald-500/40 bg-emerald-950/20' : 'border-slate-800 bg-[#060a12]'}`}>
                    <div className="flex items-center justify-between font-mono text-[10px]">
                      <span className="font-bold text-emerald-300">#{h.rank} · {h.doc.code_token}</span>
                      <span className="text-slate-300">{searchRes.fusion_mode} {h.rrf_score.toFixed(4)}</span>
                    </div>
                    <div className="mt-1 font-medium text-white">{h.doc.title}</div>
                    <div className="mt-1.5 flex flex-wrap items-center gap-1.5 font-mono text-[9.5px]">
                      <span className="rounded bg-amber-500/15 px-1.5 py-0.5 text-amber-300">
                        BM25: {h.bm25_rank ? `#${h.bm25_rank}` : '—'}
                      </span>
                      <span className="rounded bg-sky-500/15 px-1.5 py-0.5 text-sky-300">
                        HNSW: {h.hnsw_rank ? `#${h.hnsw_rank}` : '—'}
                      </span>
                      {h.rescued_by_hybrid && (
                        <span className="rounded bg-emerald-500/20 px-1.5 py-0.5 text-emerald-200">rescued</span>
                      )}
                      {h.rerank_signals?.map((sig) => (
                        <span key={sig} className="rounded bg-cyan-500/15 px-1.5 py-0.5 text-cyan-200">{sig}</span>
                      ))}
                      <button
                        type="button"
                        onClick={() => void runExplain(h.doc.id)}
                        className="ml-auto inline-flex cursor-pointer items-center gap-0.5 rounded border border-slate-700 bg-slate-900 px-1.5 py-0.5 text-slate-300 hover:border-cyan-400 hover:text-cyan-200"
                      >
                        <HelpCircle className="h-2.5 w-2.5" /> Explain
                      </button>
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}

          {explainRep && (
            <div className="rounded-2xl border border-cyan-500/30 bg-slate-900/70 p-4 space-y-2.5">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="text-xs font-semibold text-cyan-200">
                  Rank Attribution &amp; Counterfactual Sensitivity — <span className="font-mono text-white">{explainRep.code_token}</span>
                </div>
                <button type="button" onClick={() => setExplainRep(null)} className="cursor-pointer text-[11px] text-slate-400 hover:text-white">
                  Dismiss
                </button>
              </div>
              <div className="text-xs text-slate-200">{explainRep.summary}</div>
              <div className="grid gap-3 md:grid-cols-4 font-mono text-[11px]">
                <div className="rounded-lg border border-slate-800 bg-[#060a12] p-2.5">
                  <div className="text-[10px] text-slate-400">BM25 Contribution</div>
                  <div className="text-amber-300">rank {explainRep.bm25_rank ? `#${explainRep.bm25_rank}` : '—'} · score {explainRep.bm25_score.toFixed(2)}</div>
                </div>
                <div className="rounded-lg border border-slate-800 bg-[#060a12] p-2.5">
                  <div className="text-[10px] text-slate-400">HNSW Vector</div>
                  <div className="text-sky-300">rank {explainRep.hnsw_rank ? `#${explainRep.hnsw_rank}` : '—'} · cos {explainRep.cosine_sim.toFixed(3)}</div>
                </div>
                <div className="rounded-lg border border-slate-800 bg-[#060a12] p-2.5">
                  <div className="text-[10px] text-slate-400">Flip-to-#1 α</div>
                  <div className="text-emerald-300">{explainRep.flip_to_rank1_alpha !== null ? `α = ${explainRep.flip_to_rank1_alpha.toFixed(2)}` : 'none in [0,1]'}</div>
                </div>
                <div className="rounded-lg border border-slate-800 bg-[#060a12] p-2.5">
                  <div className="text-[10px] text-slate-400">Top Topic Subspace</div>
                  <div className="text-cyan-300">
                    {explainRep.topic_contribs[0] ? `${explainRep.topic_contribs[0].topic} (${explainRep.topic_contribs[0].share_pct.toFixed(0)}%)` : '—'}
                  </div>
                </div>
              </div>
            </div>
          )}
        </div>
      )}

      {/* 2. Graph Traversal Lab */}
      {tab === 'traversal' && searchRes && (
        <div className="space-y-4 rounded-2xl border border-slate-800/80 bg-slate-900/60 p-5">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <h2 className="text-sm font-semibold text-white">Multi-Layer HNSW Greedy Traversal Trace</h2>
              <p className="text-xs text-slate-400">
                Active query: <span className="font-mono text-emerald-300">{searchRes.query}</span> · entry node #{searchRes.trace.entry_point} → greedy descent across {searchRes.trace.layers_visited} layers.
              </p>
            </div>
            <div className="flex gap-2 font-mono text-xs">
              <span className="rounded-lg border border-slate-700 bg-slate-950 px-3 py-1.5 text-sky-300">hops: {searchRes.trace.hops}</span>
              <span className="rounded-lg border border-slate-700 bg-slate-950 px-3 py-1.5 text-emerald-300">evals saved: {searchRes.dist_evals_saved_pct.toFixed(1)}%</span>
            </div>
          </div>
          <TraversalViz steps={searchRes.trace.path} layers={overview?.layers ?? []} maxLayer={searchRes.trace.max_layer} />
          <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
            {(overview?.layers ?? []).map((cnt, lvl) => (
              <Kpi key={lvl} label={`Layer ${lvl} Nodes`} value={cnt.toLocaleString()} sub={lvl === 0 ? 'full navigable base' : 'express skip layer'} accent={lvl === 0 ? 'text-emerald-300' : 'text-sky-300'} />
            ))}
          </div>
        </div>
      )}

      {/* 3. Recall@10 vs QPS Frontier */}
      {tab === 'frontier' && frontier && (
        <div className="space-y-4">
          <div className="rounded-2xl border border-slate-800/80 bg-slate-900/60 p-5 space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <h2 className="text-sm font-semibold text-white">Recall@10 vs QPS Pareto Frontier (vs Exact Brute-Force Oracle)</h2>
                <p className="text-xs text-slate-400">
                  Live sweep of <span className="font-mono">ef_search ∈ &#123;8, 16, 32, 64, 128, 256&#125;</span> across {frontier.docs_live.toLocaleString()} indexed vectors (M={frontier.m}, {frontier.metric}).
                </p>
              </div>
              <button type="button" onClick={() => void refreshAll()} className="cursor-pointer rounded-lg border border-slate-700 bg-slate-950 px-3 py-1.5 text-xs text-emerald-300 hover:bg-slate-800">
                Re-Sweep Frontier
              </button>
            </div>
            <FrontierChart points={frontier.points} />
          </div>
          <div className="overflow-x-auto rounded-2xl border border-slate-800/80 bg-slate-900/60">
            <table className="w-full text-left text-xs">
              <thead className="bg-slate-950 font-mono text-[11px] text-slate-400">
                <tr>
                  <th className="px-4 py-2.5">ef_search</th>
                  <th className="px-4 py-2.5">Recall@10</th>
                  <th className="px-4 py-2.5">QPS</th>
                  <th className="px-4 py-2.5">p50 (µs)</th>
                  <th className="px-4 py-2.5">p95 (µs)</th>
                  <th className="px-4 py-2.5">p99 (µs)</th>
                  <th className="px-4 py-2.5">Avg Dist Evals</th>
                  <th className="px-4 py-2.5">Saved vs Brute-Force</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/80 font-mono text-[11px]">
                {frontier.points.map((p) => (
                  <tr key={p.ef_search}>
                    <td className="px-4 py-2 text-cyan-300">ef={p.ef_search}</td>
                    <td className="px-4 py-2 text-emerald-300 font-semibold">{p.recall_at_10.toFixed(1)}%</td>
                    <td className="px-4 py-2 text-white">{Math.round(p.qps).toLocaleString()}</td>
                    <td className="px-4 py-2 text-slate-300">{p.p50_us.toFixed(0)}</td>
                    <td className="px-4 py-2 text-slate-300">{p.p95_us.toFixed(0)}</td>
                    <td className="px-4 py-2 text-slate-300">{p.p99_us.toFixed(0)}</td>
                    <td className="px-4 py-2 text-slate-400">{p.avg_dist_evals.toFixed(0)}</td>
                    <td className="px-4 py-2 text-amber-300">{p.dist_saved_pct.toFixed(1)}%</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* 2b. 2D PCA Semantic Cluster Map */}
      {tab === 'pca' && pcaData && (
        <div className="space-y-4 rounded-2xl border border-slate-800/80 bg-slate-900/60 p-5">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <h2 className="text-sm font-semibold text-white">2D Semantic Neighborhood Projection (Pure-Rust Power-Iteration PCA)</h2>
              <p className="text-xs text-slate-400">
                Top-2 principal components of 64-dim covariance matrix plotting {pcaData.points.length} documents across 8 clusters, query <span className="font-mono text-amber-300">{pcaData.query}</span>, and top-10 retrieved neighbors.
              </p>
            </div>
            <button
              type="button"
              onClick={async () => {
                try {
                  const res = await api<PcaProjection>('/api/v1/pca', { method: 'POST', body: JSON.stringify({ query }) });
                  setPcaData(res);
                } catch (err) {
                  flash('err', err instanceof Error ? err.message : 'PCA failed');
                }
              }}
              className="cursor-pointer rounded-lg border border-slate-700 bg-slate-950 px-3 py-1.5 text-xs text-emerald-300 hover:bg-slate-800"
            >
              Project Active Query
            </button>
          </div>
          <PcaMap data={pcaData} />
        </div>
      )}

      {/* 3b. Quantization Lab (4-Way: FP32 vs SQ8 vs PQ8x256 ADC vs BQ POPCNT) */}
      {tab === 'quant' && quant && (
        <div className="space-y-4">
          <div className="rounded-2xl border border-slate-800/80 bg-slate-900/60 p-5 space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <h2 className="text-sm font-semibold text-white">4-Way Vector Quantization Lab: FP32 vs SQ8 vs PQ8×256 ADC vs BQ POPCNT</h2>
                <p className="text-xs text-slate-400">
                  Measured live against exact FP32 oracle across {quant.docs_live.toLocaleString()} vectors ({quant.dim} dims). SQ8, PQ8×256 (k-means ADC LUT), and BQ (POPCNT) re-rank top candidates in FP32.
                </p>
              </div>
              <button type="button" onClick={() => void refreshAll()} className="cursor-pointer rounded-lg border border-slate-700 bg-slate-950 px-3 py-1.5 text-xs text-cyan-300 hover:bg-slate-800">
                Re-Run Benchmark
              </button>
            </div>
            <div className="grid gap-3 md:grid-cols-4">
              {quant.rows.map((r, i) => (
                <div key={r.mode} className={`rounded-2xl border p-4 space-y-3 ${i === 2 ? 'border-emerald-500/40 bg-emerald-950/15' : i === 3 ? 'border-cyan-500/40 bg-cyan-950/15' : i === 1 ? 'border-amber-500/35 bg-amber-950/10' : 'border-slate-800 bg-[#060a12]'}`}>
                  <div className="flex items-start justify-between gap-2">
                    <span className="text-[11.5px] font-semibold text-white">{r.mode}</span>
                    <span className="whitespace-nowrap rounded-full bg-slate-900 px-2 py-0.5 font-mono text-[9.5px] text-amber-300">{r.compression_ratio.toFixed(1)}×</span>
                  </div>
                  <div className="grid grid-cols-2 gap-2.5 font-mono">
                    <div>
                      <div className="text-[9.5px] text-slate-400">Recall@10</div>
                      <div className="text-lg font-bold text-emerald-300">{r.recall_at_10.toFixed(1)}%</div>
                    </div>
                    <div>
                      <div className="text-[9.5px] text-slate-400">Vector RAM</div>
                      <div className="text-lg font-bold text-cyan-300">{(r.vector_bytes / 1024).toFixed(1)} KB</div>
                    </div>
                    <div>
                      <div className="text-[9.5px] text-slate-400">Avg Latency</div>
                      <div className="text-xs text-white">{r.avg_latency_us.toFixed(0)} µs</div>
                    </div>
                    <div>
                      <div className="text-[9.5px] text-slate-400">QPS</div>
                      <div className="text-xs text-white">{Math.round(r.qps).toLocaleString()}</div>
                    </div>
                  </div>
                  <div className="h-1.5 w-full overflow-hidden rounded-full bg-slate-800">
                    <div
                      className={`h-full rounded-full ${i === 2 ? 'bg-emerald-400' : i === 3 ? 'bg-cyan-400' : i === 1 ? 'bg-amber-400' : 'bg-slate-400'}`}
                      style={{ width: `${Math.max(4, Math.min(100, 100 / r.compression_ratio))}%` }}
                    />
                  </div>
                </div>
              ))}
            </div>
          </div>
        </div>
      )}

      {/* 3c. Empirical SLA Auto-Tuner */}
      {tab === 'autotune' && (
        <div className="space-y-4">
          <div className="grid gap-4 rounded-2xl border border-slate-800/80 bg-slate-900/60 p-5 md:grid-cols-12">
            <div className="md:col-span-5">
              <h2 className="text-sm font-semibold text-white">Empirical SLA Auto-Tuner</h2>
              <p className="text-xs text-slate-400">Solves for the lowest-RAM <span className="font-mono text-slate-200">(quant, ef/rescore)</span> configuration satisfying your Recall@10 and p95 latency SLA.</p>
            </div>
            <label className="block space-y-1 text-[11px] text-slate-400 md:col-span-2">
              <span>Target Recall@10 (%)</span>
              <input type="number" min={50} max={100} value={targetRecall} onChange={(e) => setTargetRecall(Number(e.target.value))} className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 font-mono text-xs text-white" />
            </label>
            <label className="block space-y-1 text-[11px] text-slate-400 md:col-span-2">
              <span>Max p95 (µs)</span>
              <input type="number" min={10} max={5000} value={maxP95Us} onChange={(e) => setMaxP95Us(Number(e.target.value))} className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 font-mono text-xs text-white" />
            </label>
            <div className="flex items-end md:col-span-3">
              <button
                type="button"
                disabled={busy}
                onClick={async () => {
                  setBusy(true);
                  try {
                    const rep = await api<TuneReport>('/api/v1/autotune', {
                      method: 'POST',
                      body: JSON.stringify({ target_recall_pct: targetRecall, max_p95_us: maxP95Us }),
                    });
                    setTuneRep(rep);
                    flash(rep.sla_met ? 'ok' : 'err', `Recommended: ${rep.recommended.quant} (${rep.recommended.compression_ratio.toFixed(1)}× smaller, ${rep.recommended.recall_at_10.toFixed(1)}% Recall).`);
                  } catch (err) {
                    flash('err', err instanceof Error ? err.message : 'Auto-tune failed');
                  } finally {
                    setBusy(false);
                  }
                }}
                className="w-full cursor-pointer rounded-lg bg-emerald-500 px-3 py-2 text-xs font-semibold text-slate-950 hover:bg-emerald-400"
              >
                Solve Optimal Config
              </button>
            </div>
          </div>

          {tuneRep && (
            <>
              <div className={`grid gap-4 rounded-2xl border p-4 md:grid-cols-12 ${tuneRep.sla_met ? 'border-emerald-500/40 bg-emerald-950/15' : 'border-amber-500/40 bg-amber-950/15'}`}>
                <div className="md:col-span-7 space-y-1">
                  <div className="text-xs font-semibold uppercase tracking-wide text-emerald-300">
                    {tuneRep.sla_met ? 'Pareto-Optimal Minimum-RAM Winner (SLA Met)' : 'Closest Feasible Config (Relax SLA)'}
                  </div>
                  <div className="font-mono text-lg font-bold text-white">
                    {tuneRep.recommended.quant.toUpperCase()} · {tuneRep.recommended.compression_ratio.toFixed(1)}× smaller · {tuneRep.recommended.recall_at_10.toFixed(1)}% Recall@10 · p95 {tuneRep.recommended.p95_us.toFixed(0)} µs
                  </div>
                </div>
                <pre className="md:col-span-5 overflow-auto rounded-lg border border-slate-800 bg-[#060a12] p-2.5 font-mono text-[10px] text-cyan-200">
{JSON.stringify({ quant: tuneRep.recommended.quant, fusion_mode: tuneRep.recommended_fusion, ef_search: tuneRep.recommended.ef_search, rescore_k: tuneRep.recommended.rescore_k }, null, 2)}
                </pre>
              </div>
              <div className="overflow-x-auto rounded-2xl border border-slate-800/80 bg-slate-900/60">
                <table className="w-full text-left font-mono text-[11px]">
                  <thead className="bg-slate-950 text-slate-400">
                    <tr>
                      <th className="px-4 py-2">Quant</th>
                      <th className="px-4 py-2">Param</th>
                      <th className="px-4 py-2">Vector RAM</th>
                      <th className="px-4 py-2">Compression</th>
                      <th className="px-4 py-2">Recall@10</th>
                      <th className="px-4 py-2">p95 (µs)</th>
                      <th className="px-4 py-2">SLA</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/80">
                    {tuneRep.candidates.map((c, idx) => (
                      <tr key={idx} className={c.quant === tuneRep.recommended.quant && c.ef_search === tuneRep.recommended.ef_search && c.rescore_k === tuneRep.recommended.rescore_k ? 'bg-emerald-950/20' : ''}>
                        <td className="px-4 py-2 text-white">{c.quant}</td>
                        <td className="px-4 py-2 text-cyan-300">{c.ef_search > 0 ? `ef=${c.ef_search}` : `rescore=${c.rescore_k}`}</td>
                        <td className="px-4 py-2 text-slate-300">{(c.vector_bytes / 1024).toFixed(1)} KB</td>
                        <td className="px-4 py-2 text-amber-300">{c.compression_ratio.toFixed(1)}×</td>
                        <td className="px-4 py-2 text-emerald-300">{c.recall_at_10.toFixed(1)}%</td>
                        <td className="px-4 py-2 text-slate-200">{c.p95_us.toFixed(0)}</td>
                        <td className="px-4 py-2">
                          <span className={`rounded-full px-2 py-0.5 text-[9.5px] ${c.meets_sla ? 'bg-emerald-500/15 text-emerald-300' : 'bg-rose-500/15 text-rose-300'}`}>
                            {c.meets_sla ? 'PASS' : 'MISS'}
                          </span>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </>
          )}
        </div>
      )}

      {/* 4. IR Eval Scorecard (4-Way) */}
      {tab === 'evals' && evals && (
        <div className="space-y-4">
          <div className="grid gap-3 md:grid-cols-4">
            <MethodCard title="Okapi BM25 Only" accent="text-amber-300" scores={evals.bm25} note="Strong on exact IDs, weak on paraphrases" />
            <MethodCard title="HNSW Vector Only" accent="text-sky-300" scores={evals.vector} note="Strong on paraphrases, blind to rare IDs" />
            <MethodCard title="RRF Hybrid (k=60)" accent="text-cyan-300" scores={evals.hybrid} note="Rank-only fusion across mixed queries" />
            <MethodCard title="DBSF Hybrid (μ±3σ)" accent="text-emerald-300" scores={evals.dbsf} note="Preserves magnitude gaps (CVE-2026-9104 #1)" highlight />
          </div>
          <div className="overflow-x-auto rounded-2xl border border-slate-800/80 bg-slate-900/60">
            <table className="w-full text-left text-xs">
              <thead className="bg-slate-950 text-[11px] text-slate-400">
                <tr>
                  <th className="px-3.5 py-2.5">ID / Type</th>
                  <th className="px-3.5 py-2.5">Query</th>
                  <th className="px-3.5 py-2.5">BM25 MRR</th>
                  <th className="px-3.5 py-2.5">Vec MRR</th>
                  <th className="px-3.5 py-2.5">RRF MRR</th>
                  <th className="px-3.5 py-2.5">DBSF MRR</th>
                  <th className="px-3.5 py-2.5">Winner</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/80 text-[11px]">
                {evals.cases.map((c) => (
                  <tr key={c.id}>
                    <td className="whitespace-nowrap px-3.5 py-2 font-mono">
                      <span className="text-cyan-300">{c.id}</span>
                      <span className={`ml-1.5 rounded px-1.5 py-0.5 text-[9.5px] ${
                        c.kind === 'lexical_id' ? 'bg-amber-500/15 text-amber-300' : c.kind === 'semantic' ? 'bg-sky-500/15 text-sky-300' : 'bg-emerald-500/15 text-emerald-300'
                      }`}>{c.kind}</span>
                    </td>
                    <td className="px-3.5 py-2">
                      <div className="font-mono text-white">{c.query}{c.tenant_id ? ` [tenant=${c.tenant_id}]` : ''}</div>
                      <div className="text-[10px] text-slate-400">{c.rationale}</div>
                    </td>
                    <td className="px-3.5 py-2 font-mono text-amber-200">{c.bm25_mrr.toFixed(3)}</td>
                    <td className="px-3.5 py-2 font-mono text-sky-200">{c.vec_mrr.toFixed(3)}</td>
                    <td className="px-3.5 py-2 font-mono text-cyan-200">{c.hybrid_mrr.toFixed(3)}</td>
                    <td className="px-3.5 py-2 font-mono font-bold text-emerald-300">{c.dbsf_mrr.toFixed(3)}</td>
                    <td className="px-3.5 py-2 font-mono uppercase text-[10px]">
                      <span className="rounded-full bg-emerald-500/15 px-2 py-0.5 text-emerald-300">{c.winner}</span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* 5. Corpus & CRC32C Persistence */}
      {tab === 'corpus' && (
        <div className="grid gap-5 lg:grid-cols-12">
          <div className="space-y-4 lg:col-span-7">
            <div className="rounded-2xl border border-slate-800/80 bg-slate-900/60 p-4 space-y-3">
              <h2 className="text-sm font-semibold text-white">Upsert Live Document (Indexes HNSW + BM25)</h2>
              <div className="grid gap-2.5 md:grid-cols-3 text-xs">
                <input placeholder="Title" value={newTitle} onChange={(e) => setNewTitle(e.target.value)} className="md:col-span-2 rounded-lg border border-slate-700 bg-slate-950 px-3 py-1.5 text-white" />
                <input placeholder="Code (e.g. EXP-01)" value={newCode} onChange={(e) => setNewCode(e.target.value)} className="rounded-lg border border-slate-700 bg-slate-950 px-3 py-1.5 font-mono text-white" />
                <input placeholder="Body text" value={newBody} onChange={(e) => setNewBody(e.target.value)} className="md:col-span-2 rounded-lg border border-slate-700 bg-slate-950 px-3 py-1.5 text-white" />
                <div className="flex gap-2">
                  <select value={newTenant} onChange={(e) => setNewTenant(e.target.value)} className="w-1/2 rounded-lg border border-slate-700 bg-slate-950 px-2 py-1.5 font-mono text-xs text-white">
                    <option value="acme">acme</option>
                    <option value="globex">globex</option>
                    <option value="initech">initech</option>
                  </select>
                  <select value={newCat} onChange={(e) => setNewCat(e.target.value)} className="w-1/2 rounded-lg border border-slate-700 bg-slate-950 px-2 py-1.5 font-mono text-xs text-white">
                    <option value="search">search</option>
                    <option value="storage">storage</option>
                    <option value="authz">authz</option>
                  </select>
                </div>
              </div>
              <button
                type="button"
                disabled={busy}
                onClick={async () => {
                  setBusy(true);
                  try {
                    await api('/api/v1/documents', {
                      method: 'POST',
                      body: JSON.stringify({ title: newTitle, body: newBody, tenant_id: newTenant, category: newCat, code_token: newCode, year: 2026 }),
                    });
                    setNewTitle('');
                    setNewBody('');
                    flash('ok', `Indexed ${newCode} into live HNSW + BM25.`);
                    await refreshAll();
                  } catch (err) {
                    flash('err', err instanceof Error ? err.message : 'Upsert failed');
                  } finally {
                    setBusy(false);
                  }
                }}
                className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg bg-emerald-500 px-3 py-1.5 text-xs font-semibold text-slate-950 hover:bg-emerald-400"
              >
                <Plus className="h-3.5 w-3.5" /> Upsert Document
              </button>
            </div>

            <div className="overflow-x-auto rounded-2xl border border-slate-800/80 bg-slate-900/60">
              <table className="w-full text-left text-[11px]">
                <thead className="bg-slate-950 text-slate-400">
                  <tr>
                    <th className="px-3 py-2">Code</th>
                    <th className="px-3 py-2">Title</th>
                    <th className="px-3 py-2">Tenant / Topic</th>
                    <th className="px-3 py-2 text-right">Tombstone</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/80">
                  {docs.map((d) => (
                    <tr key={d.id}>
                      <td className="whitespace-nowrap px-3 py-2 font-mono text-cyan-300">{d.code_token}</td>
                      <td className="px-3 py-2 text-slate-200">{d.title}</td>
                      <td className="whitespace-nowrap px-3 py-2 font-mono text-slate-400">{d.tenant_id} · {d.category}</td>
                      <td className="px-3 py-2 text-right">
                        <button
                          type="button"
                          onClick={async () => {
                            try {
                              await api(`/api/v1/documents/${d.id}`, { method: 'DELETE' });
                              flash('ok', `Soft-deleted doc:${d.id} (tombstone set).`);
                              await refreshAll();
                            } catch (err) {
                              flash('err', err instanceof Error ? err.message : 'Delete failed');
                            }
                          }}
                          className="inline-flex cursor-pointer items-center gap-1 rounded border border-slate-700 bg-slate-800 px-2 py-0.5 text-[10px] text-rose-300 hover:bg-rose-500/20"
                        >
                          <Trash2 className="h-3 w-3" /> Delete
                        </button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          <div className="space-y-4 lg:col-span-5">
            <div className="rounded-2xl border border-slate-800/80 bg-slate-900/60 p-4 space-y-3">
              <div className="flex items-center justify-between">
                <h2 className="inline-flex items-center gap-1.5 text-sm font-semibold text-white">
                  <ShieldCheck className="h-4 w-4 text-emerald-300" /> Atomic CRC32C Binary Snapshot
                </h2>
                <div className="flex gap-2">
                  <button
                    type="button"
                    disabled={busy}
                    onClick={async () => {
                      setBusy(true);
                      try {
                        const res = await api<{ bytes: number; crc32c: string; verified: boolean; docs: number; edges: number }>('/api/v1/snapshot', { method: 'POST', body: '{}' });
                        setSnapInfo(res);
                        flash('ok', `Snapshot verified (${res.crc32c}, ${(res.bytes / 1024).toFixed(1)} KB).`);
                        await refreshAll();
                      } catch (err) {
                        flash('err', err instanceof Error ? err.message : 'Snapshot failed');
                      } finally {
                        setBusy(false);
                      }
                    }}
                    className="cursor-pointer rounded-lg bg-cyan-500 px-3 py-1.5 text-xs font-semibold text-slate-950 hover:bg-cyan-400"
                  >
                    Save &amp; Verify
                  </button>
                  <button
                    type="button"
                    disabled={busy}
                    onClick={async () => {
                      setBusy(true);
                      try {
                        const res = await api<{ docs_before: number; docs_after: number; tombstones_reclaimed: number; duration_ms: number; crc32c: string | null }>('/api/v1/compact', { method: 'POST', body: '{}' });
                        setCompactInfo(res);
                        flash('ok', `Compacted index in ${res.duration_ms.toFixed(0)} ms — reclaimed ${res.tombstones_reclaimed} tombstone(s), WAL truncated.`);
                        await refreshAll();
                      } catch (err) {
                        flash('err', err instanceof Error ? err.message : 'Compaction failed');
                      } finally {
                        setBusy(false);
                      }
                    }}
                    className="cursor-pointer rounded-lg border border-amber-500/40 bg-amber-500/15 px-3 py-1.5 text-xs font-semibold text-amber-200 hover:bg-amber-500/25"
                  >
                    Compact &amp; Truncate WAL
                  </button>
                </div>
              </div>
              {compactInfo && (
                <div className="rounded-xl border border-amber-500/30 bg-[#060a12] p-2.5 font-mono text-[10.5px] text-amber-200">
                  Compacted: {compactInfo.docs_before} → {compactInfo.docs_after} live · reclaimed {compactInfo.tombstones_reclaimed} tombstone(s) · {compactInfo.duration_ms.toFixed(1)} ms
                </div>
              )}
              {snapInfo ? (
                <div className="rounded-xl border border-emerald-500/30 bg-[#060a12] p-3 font-mono text-[11px] space-y-1">
                  <div className="flex justify-between"><span className="text-slate-400">Integrity</span><span className="text-emerald-300 font-bold">{snapInfo.verified ? 'CRC32C PASS' : 'FAIL'}</span></div>
                  <div className="flex justify-between"><span className="text-slate-400">Checksum</span><span className="text-cyan-300">{snapInfo.crc32c}</span></div>
                  <div className="flex justify-between"><span className="text-slate-400">Size</span><span className="text-white">{(snapInfo.bytes / 1024).toFixed(1)} KB</span></div>
                  <div className="flex justify-between"><span className="text-slate-400">Graph</span><span className="text-slate-300">{snapInfo.docs} docs · {snapInfo.edges.toLocaleString()} edges</span></div>
                </div>
              ) : (
                <div className="rounded-xl border border-dashed border-slate-700 bg-slate-950/60 p-4 text-center text-xs text-slate-400">
                  Writes temp file → <span className="font-mono">fsync</span> → atomic rename → reloads &amp; verifies CRC32C Castagnoli trailer.
                </div>
              )}
            </div>

            <div className="rounded-2xl border border-slate-800/80 bg-slate-900/60 p-4 space-y-2">
              <h2 className="inline-flex items-center gap-1.5 text-sm font-semibold text-white">
                <Activity className="h-4 w-4 text-emerald-300" /> Prometheus Exposition (<span className="font-mono">/metrics</span>)
              </h2>
              <pre className="max-h-[340px] overflow-auto rounded-xl border border-slate-800 bg-[#060a12] p-3 font-mono text-[10px] text-emerald-200">
                {promText || 'Loading…'}
              </pre>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

function Kpi({ label, value, sub, accent = 'text-white' }: { label: string; value: string; sub?: string; accent?: string }) {
  return (
    <div className="rounded-xl border border-slate-800/80 bg-slate-900/60 p-3.5">
      <div className="text-[11px] text-slate-400">{label}</div>
      <div className={`mt-1 font-mono text-lg font-bold ${accent}`}>{value}</div>
      {sub && <div className="mt-0.5 text-[10px] text-slate-500">{sub}</div>}
    </div>
  );
}

function MethodCard({
  title,
  accent,
  scores,
  note,
  highlight,
}: {
  title: string;
  accent: string;
  scores: { recall_at_10: number; mrr_at_10: number; ndcg_at_10: number };
  note: string;
  highlight?: boolean;
}) {
  return (
    <div className={`rounded-2xl border p-4 ${highlight ? 'border-emerald-500/40 bg-emerald-950/15' : 'border-slate-800/80 bg-slate-900/60'}`}>
      <div className={`text-xs font-semibold uppercase tracking-wide ${accent}`}>{title}</div>
      <div className="mt-2 grid grid-cols-3 gap-2 font-mono">
        <div>
          <div className="text-[10px] text-slate-400">MRR@10</div>
          <div className="text-lg font-bold text-white">{scores.mrr_at_10.toFixed(3)}</div>
        </div>
        <div>
          <div className="text-[10px] text-slate-400">nDCG@10</div>
          <div className="text-lg font-bold text-white">{scores.ndcg_at_10.toFixed(3)}</div>
        </div>
        <div>
          <div className="text-[10px] text-slate-400">Recall@10</div>
          <div className="text-lg font-bold text-white">{scores.recall_at_10.toFixed(1)}%</div>
        </div>
      </div>
      <div className="mt-2 text-[11px] text-slate-400">{note}</div>
    </div>
  );
}
