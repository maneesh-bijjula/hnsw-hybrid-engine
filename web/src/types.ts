export interface DocItem {
  id: number;
  external_id: string;
  title: string;
  body: string;
  tenant_id: string;
  category: string;
  year: number;
  code_token: string;
}

export interface OverviewData {
  version: string;
  docs_live: number;
  docs_total: number;
  tombstones: number;
  dim: number;
  m: number;
  ef_construction: number;
  metric: string;
  edges: number;
  terms: number;
  memory_mb: number;
  build_time_ms: number;
  layers: number[];
  last_crc32c: string | null;
  wal_records?: number;
  compactions_total?: number;
  sq8_kb?: number;
  pq_kb?: number;
  bq_kb?: number;
  shards?: number;
  searches_total: number;
  prefilter_fallbacks: number;
}

export interface TraceStep {
  layer: number;
  node_id: number;
  distance: number;
  category: string;
  code_token: string;
}

export interface SearchResponse {
  query: string;
  fusion_mode: 'rrf' | 'dbsf' | string;
  k: number;
  ef_search: number;
  k_rrf: number;
  alpha: number;
  filter_strategy: string;
  selectivity_pct: number;
  latency_us: number;
  dist_evals_saved_pct: number;
  rescued_count: number;
  sharded?: boolean;
  shard_latencies_us?: number[];
  skew_ratio?: number;
  reranked?: boolean;
  bm25_hits: Array<{ rank: number; score: number; matched_terms: string[]; doc: DocItem }>;
  vector_hits: Array<{ rank: number; distance: number; similarity: number; doc: DocItem }>;
  rrf_hits: Array<{
    rank: number;
    rrf_score: number;
    bm25_rank: number | null;
    hnsw_rank: number | null;
    rescued_by_hybrid: boolean;
    rerank_signals?: string[];
    matched_terms: string[];
    doc: DocItem;
  }>;
  trace: {
    entry_point: number | null;
    max_layer: number;
    hops: number;
    distance_computations: number;
    layers_visited: number;
    path: TraceStep[];
  };
}

export interface FrontierPoint {
  ef_search: number;
  recall_at_10: number;
  p50_us: number;
  p95_us: number;
  p99_us: number;
  qps: number;
  avg_dist_evals: number;
  dist_saved_pct: number;
}

export interface FrontierResponse {
  metric: string;
  docs_live: number;
  m: number;
  points: FrontierPoint[];
}

export interface EvalMethodScores {
  recall_at_10: number;
  mrr_at_10: number;
  ndcg_at_10: number;
}

export interface EvalCase {
  id: string;
  kind: 'lexical_id' | 'semantic' | 'hybrid' | string;
  query: string;
  tenant_id: string | null;
  rationale: string;
  bm25_recall: number;
  vec_recall: number;
  hybrid_recall: number;
  bm25_mrr: number;
  vec_mrr: number;
  hybrid_mrr: number;
  dbsf_mrr: number;
  winner: string;
}

export interface EvalReport {
  bm25: EvalMethodScores;
  vector: EvalMethodScores;
  hybrid: EvalMethodScores;
  dbsf: EvalMethodScores;
  cases: EvalCase[];
}

export interface QuantRow {
  mode: string;
  bits_per_dim: number;
  vector_bytes: number;
  compression_ratio: number;
  recall_at_10: number;
  avg_latency_us: number;
  qps: number;
}

export interface QuantResponse {
  dim: number;
  docs_live: number;
  rows: QuantRow[];
}

export interface ExplainReport {
  doc_id: number;
  code_token: string;
  title: string;
  query: string;
  fusion_mode: string;
  current_rank: number | null;
  current_alpha: number;
  bm25_rank: number | null;
  bm25_score: number;
  hnsw_rank: number | null;
  cosine_sim: number;
  fused_score: number;
  matched_terms: string[];
  flip_to_rank1_alpha: number | null;
  summary: string;
  topic_contribs: Array<{ topic: string; dot_contrib: number; share_pct: number }>;
}

export interface TuneCandidate {
  quant: string;
  ef_search: number;
  rescore_k: number;
  vector_bytes: number;
  compression_ratio: number;
  recall_at_10: number;
  p95_us: number;
  meets_sla: boolean;
}

export interface TuneReport {
  target_recall_pct: number;
  max_p95_us: number;
  sla_met: boolean;
  recommended_fusion: string;
  recommended: TuneCandidate;
  candidates: TuneCandidate[];
}

export interface PcaProjection {
  query: string;
  query_x: number;
  query_y: number;
  points: Array<{
    doc_id: number;
    x: number;
    y: number;
    category: string;
    code_token: string;
    retrieved_rank: number | null;
  }>;
}
