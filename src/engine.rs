//! Unified hybrid search engine combining HNSW, Okapi BM25, RRF fusion,
//! adaptive metadata filtering, frontier benchmarking, and eval scoring.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use crate::bm25::Bm25Index;
use crate::corpus::{
    build_seed_corpus, encode_text, topic_centroids, Document, EvalQuerySpec, DIM,
};
use crate::hnsw::{HnswConfig, HnswIndex, Metric, SearchTrace};
use crate::hybrid::{distribution_score_fusion, reciprocal_rank_fusion, FusedHit};
use crate::persistence::{load_snapshot, save_snapshot, SnapshotStats};
use crate::pq::PqIndex;
use crate::quant::{BqIndex, Sq8Index};
use crate::rerank::rerank_candidates;
use crate::rng::Rng;
use crate::shard::{ShardedIndex, SHARD_COUNT};
use crate::wal::{append_wal, replay_wal, truncate_wal, WalEntry};

pub const VERSION: &str = "3.0.0";

#[derive(Clone, Debug, Default)]
pub struct SearchFilter {
    pub tenant_id: Option<String>,
    pub category: Option<String>,
    pub min_year: Option<u16>,
}

impl SearchFilter {
    pub fn is_empty(&self) -> bool {
        self.tenant_id.is_none() && self.category.is_none() && self.min_year.is_none()
    }

    pub fn matches(&self, doc: &Document) -> bool {
        if let Some(ref t) = self.tenant_id {
            if !t.is_empty() && &doc.tenant_id != t {
                return false;
            }
        }
        if let Some(ref c) = self.category {
            if !c.is_empty() && &doc.category != c {
                return false;
            }
        }
        if let Some(y) = self.min_year {
            if doc.year < y {
                return false;
            }
        }
        true
    }
}

#[derive(Clone, Debug)]
pub struct ArenaResponse {
    pub query: String,
    pub fusion_mode: String,
    pub k: usize,
    pub ef_search: usize,
    pub k_rrf: f32,
    pub alpha_vec: f32,
    pub filter_strategy: &'static str,
    pub selectivity_pct: f32,
    pub latency_us: u64,
    pub bm25_hits: Vec<(usize, f32, Vec<String>)>,
    pub vector_hits: Vec<(usize, f32)>,
    pub rrf_hits: Vec<FusedHit>,
    pub trace: SearchTrace,
    pub dist_evals_saved_pct: f32,
    pub rescued_count: usize,
    pub sharded: bool,
    pub shard_latencies_us: Vec<u64>,
    pub skew_ratio: f32,
    pub reranked: bool,
    pub rerank_signals: Vec<Vec<&'static str>>,
}

#[derive(Clone, Debug)]
pub struct QuantRow {
    pub mode: &'static str,
    pub bits_per_dim: u8,
    pub vector_bytes: usize,
    pub compression_ratio: f32,
    pub recall_at_10: f32,
    pub avg_latency_us: f32,
    pub qps: f32,
}

#[derive(Clone, Debug)]
pub struct CompactStats {
    pub docs_before: usize,
    pub docs_after: usize,
    pub tombstones_reclaimed: usize,
    pub edges_after: usize,
    pub crc32c: Option<String>,
    pub duration_ms: f64,
}

#[derive(Clone, Debug)]
pub struct FrontierPoint {
    pub ef_search: usize,
    pub recall_at_10: f32,
    pub p50_us: f32,
    pub p95_us: f32,
    pub p99_us: f32,
    pub qps: f32,
    pub avg_dist_evals: f32,
    pub dist_saved_pct: f32,
}

#[derive(Clone, Debug)]
pub struct EvalMethodScores {
    pub recall_at_10: f32,
    pub mrr_at_10: f32,
    pub ndcg_at_10: f32,
}

#[derive(Clone, Debug)]
pub struct EvalCaseResult {
    pub id: &'static str,
    pub kind: &'static str,
    pub query: &'static str,
    pub tenant_id: Option<&'static str>,
    pub rationale: &'static str,
    pub bm25_recall: f32,
    pub vec_recall: f32,
    pub hybrid_recall: f32,
    pub bm25_mrr: f32,
    pub vec_mrr: f32,
    pub hybrid_mrr: f32,
    pub dbsf_mrr: f32,
    pub winner: &'static str,
}

#[derive(Clone, Debug)]
pub struct EvalReport {
    pub bm25: EvalMethodScores,
    pub vector: EvalMethodScores,
    pub hybrid: EvalMethodScores,
    pub dbsf: EvalMethodScores,
    pub cases: Vec<EvalCaseResult>,
}

pub struct Metrics {
    pub searches_total: AtomicU64,
    pub upserts_total: AtomicU64,
    pub deletes_total: AtomicU64,
    pub prefilter_fallback_total: AtomicU64,
    pub snapshots_saved_total: AtomicU64,
    pub compactions_total: AtomicU64,
    pub wal_records_appended: AtomicU64,
    pub total_latency_us: AtomicU64,
    pub total_dist_evals: AtomicU64,
}

impl Default for Metrics {
    fn default() -> Self {
        Self {
            searches_total: AtomicU64::new(0),
            upserts_total: AtomicU64::new(0),
            deletes_total: AtomicU64::new(0),
            prefilter_fallback_total: AtomicU64::new(0),
            snapshots_saved_total: AtomicU64::new(0),
            compactions_total: AtomicU64::new(0),
            wal_records_appended: AtomicU64::new(0),
            total_latency_us: AtomicU64::new(0),
            total_dist_evals: AtomicU64::new(0),
        }
    }
}

pub struct HybridEngine {
    pub hnsw: HnswIndex,
    pub sq8: Sq8Index,
    pub pq: PqIndex,
    pub bq: BqIndex,
    pub sharded: ShardedIndex,
    pub bm25: Bm25Index,
    pub docs: Vec<Document>,
    pub ext_to_id: HashMap<String, usize>,
    pub centroids: Vec<[f32; DIM]>,
    pub eval_specs: Vec<EvalQuerySpec>,
    pub build_time_ms: f64,
    pub last_crc32c: Option<String>,
    pub wal_path: Option<PathBuf>,
    pub wal_truncated_tail: usize,
    pub metrics: Metrics,
}

impl HybridEngine {
    pub fn build_seeded(count: usize) -> Self {
        let t0 = Instant::now();
        let (docs, vecs, eval_specs) = build_seed_corpus(count);
        let centroids = topic_centroids();
        let cfg = HnswConfig::new(DIM, 16, 128, Metric::Cosine, 0x7777_4242_1337);
        let mut hnsw = HnswIndex::new(cfg);
        let mut bm25 = Bm25Index::default();
        let mut ext_to_id = HashMap::with_capacity(docs.len());

        for (doc, vec) in docs.iter().zip(vecs.iter()) {
            let id = hnsw.insert(vec).expect("valid seed vector");
            debug_assert_eq!(id, doc.id);
            bm25.add_document(
                doc.id,
                &format!("{} {} {}", doc.title, doc.body, doc.code_token),
            );
            ext_to_id.insert(doc.external_id.clone(), doc.id);
        }

        let sq8 = Sq8Index::build(&hnsw);
        let pq = PqIndex::build(&hnsw, 8, 256, 5);
        let bq = BqIndex::build(&hnsw);
        let sharded = ShardedIndex::build(DIM, &docs, &hnsw);
        let build_time_ms = t0.elapsed().as_secs_f64() * 1000.0;
        Self {
            hnsw,
            sq8,
            pq,
            bq,
            sharded,
            bm25,
            docs,
            ext_to_id,
            centroids,
            eval_specs,
            build_time_ms,
            last_crc32c: None,
            wal_path: None,
            wal_truncated_tail: 0,
            metrics: Metrics::default(),
        }
    }

    pub fn attach_and_replay_wal(&mut self, path: PathBuf) -> Result<usize, String> {
        let res = replay_wal(&path)?;
        self.wal_truncated_tail = res.truncated_tail_bytes;
        let replayed = res.entries.len();
        self.wal_path = None;
        for entry in res.entries {
            match entry {
                WalEntry::Upsert {
                    title,
                    body,
                    tenant_id,
                    category,
                    year,
                    code_token,
                } => {
                    let _ =
                        self.upsert_document(title, body, tenant_id, category, year, code_token);
                }
                WalEntry::Delete { id_or_ext } => {
                    let _ = self.delete_document(&id_or_ext);
                }
            }
        }
        self.wal_path = Some(path);
        self.metrics
            .wal_records_appended
            .store(replayed as u64, Ordering::Relaxed);
        Ok(replayed)
    }

    pub fn search_arena(
        &self,
        query: &str,
        k: usize,
        ef_search: usize,
        k_rrf: f32,
        alpha_vec: f32,
        filter: &SearchFilter,
    ) -> Result<ArenaResponse, String> {
        self.search_arena_mode(query, "rrf", k, ef_search, k_rrf, alpha_vec, filter)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn search_arena_mode(
        &self,
        query: &str,
        fusion_mode: &str,
        k: usize,
        ef_search: usize,
        k_rrf: f32,
        alpha_vec: f32,
        filter: &SearchFilter,
    ) -> Result<ArenaResponse, String> {
        self.search_arena_v3(
            query,
            fusion_mode,
            false,
            false,
            k,
            ef_search,
            k_rrf,
            alpha_vec,
            filter,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn search_arena_v3(
        &self,
        query: &str,
        fusion_mode: &str,
        use_sharded: bool,
        use_rerank: bool,
        k: usize,
        ef_search: usize,
        k_rrf: f32,
        alpha_vec: f32,
        filter: &SearchFilter,
    ) -> Result<ArenaResponse, String> {
        let t0 = Instant::now();
        let k = k.clamp(1, 50);
        let pool_k = (k * 4).max(40);
        let qvec = encode_text(query, &self.centroids);

        let total_live = self.hnsw.live_count().max(1);
        let matching_count = if filter.is_empty() {
            total_live
        } else {
            self.docs
                .iter()
                .filter(|d| !self.hnsw.deleted[d.id] && filter.matches(d))
                .count()
        };
        let selectivity = matching_count as f32 / total_live as f32;

        // Smart adaptive execution: switch to exact pre-filtered scan below 5% selectivity
        // so HNSW doesn't waste hops scanning discarded subgraphs.
        let use_prefilter = !filter.is_empty() && selectivity < 0.05;
        let filter_strategy = if filter.is_empty() {
            "unfiltered_hnsw"
        } else if use_prefilter {
            self.metrics
                .prefilter_fallback_total
                .fetch_add(1, Ordering::Relaxed);
            "exact_prefilter"
        } else {
            "hnsw_filtered"
        };

        let mut shard_lats = Vec::new();
        let mut skew_ratio = 1.0f32;
        let docs_ref = &self.docs;
        let (vec_res, bm25_pool) = if use_sharded && !use_prefilter {
            let sg = self
                .sharded
                .scatter_gather(query, &qvec, pool_k, ef_search, |id| {
                    !self.hnsw.deleted[id] && filter.matches(&docs_ref[id])
                });
            shard_lats = sg.shard_latencies_us;
            skew_ratio = sg.skew_ratio;
            let trace = SearchTrace {
                entry_point: self.hnsw.entry_point,
                max_layer: self.hnsw.max_layer,
                hops: SHARD_COUNT,
                distance_computations: (pool_k * SHARD_COUNT).min(total_live),
                layers_visited: self.hnsw.max_layer + 1,
                path: sg
                    .vec_hits
                    .iter()
                    .take(12)
                    .map(|&(id, dist)| crate::hnsw::TraceStep {
                        layer: 0,
                        node_id: id,
                        distance: dist,
                    })
                    .collect(),
            };
            (
                crate::hnsw::SearchResult {
                    hits: sg.vec_hits,
                    trace,
                },
                sg.bm25_hits,
            )
        } else {
            let vr = if use_prefilter {
                let exact = self
                    .hnsw
                    .exact_search(&qvec, pool_k, |id| filter.matches(&docs_ref[id]))?;
                let trace = SearchTrace {
                    entry_point: self.hnsw.entry_point,
                    max_layer: self.hnsw.max_layer,
                    hops: 0,
                    distance_computations: matching_count,
                    layers_visited: 1,
                    path: exact
                        .iter()
                        .take(12)
                        .map(|&(id, dist)| crate::hnsw::TraceStep {
                            layer: 0,
                            node_id: id,
                            distance: dist,
                        })
                        .collect(),
                };
                crate::hnsw::SearchResult { hits: exact, trace }
            } else {
                self.hnsw.search_filtered(
                    &qvec,
                    pool_k,
                    ef_search.max(pool_k),
                    |id| filter.matches(&docs_ref[id]),
                    true,
                )?
            };
            let bp = self
                .bm25
                .search(query, pool_k, |id| filter.matches(&docs_ref[id]));
            (vr, bp)
        };
        let mode_norm = if fusion_mode.eq_ignore_ascii_case("dbsf") {
            "dbsf"
        } else {
            "rrf"
        };
        let fused_pool = if mode_norm == "dbsf" {
            distribution_score_fusion(&bm25_pool, &vec_res.hits, alpha_vec, (k * 3).max(20))
        } else {
            reciprocal_rank_fusion(&bm25_pool, &vec_res.hits, k_rrf, alpha_vec, (k * 3).max(20))
        };
        let (rrf_hits, rerank_signals) = if use_rerank {
            let rr = rerank_candidates(query, &fused_pool, &self.docs, k);
            let sigs = rr.iter().map(|r| r.signals.clone()).collect();
            let hits = rr
                .into_iter()
                .map(|mut r| {
                    r.hit.rrf_score = r.final_score;
                    r.hit
                })
                .collect();
            (hits, sigs)
        } else {
            let hits: Vec<FusedHit> = fused_pool.into_iter().take(k).collect();
            let sigs = vec![Vec::new(); hits.len()];
            (hits, sigs)
        };
        let rescued_count = rrf_hits.iter().filter(|h| h.rescued_by_hybrid).count();

        let latency_us = t0.elapsed().as_micros() as u64;
        self.metrics.searches_total.fetch_add(1, Ordering::Relaxed);
        self.metrics
            .total_latency_us
            .fetch_add(latency_us, Ordering::Relaxed);
        self.metrics.total_dist_evals.fetch_add(
            vec_res.trace.distance_computations as u64,
            Ordering::Relaxed,
        );

        let dist_saved = (1.0 - (vec_res.trace.distance_computations as f32 / total_live as f32))
            .max(0.0)
            * 100.0;

        Ok(ArenaResponse {
            query: query.to_string(),
            fusion_mode: mode_norm.to_string(),
            k,
            ef_search,
            k_rrf,
            alpha_vec,
            filter_strategy,
            selectivity_pct: selectivity * 100.0,
            latency_us,
            bm25_hits: bm25_pool
                .into_iter()
                .take(k)
                .map(|h| (h.doc_id, h.score, h.matched_terms))
                .collect(),
            vector_hits: vec_res.hits.into_iter().take(k).collect(),
            rrf_hits,
            trace: vec_res.trace,
            dist_evals_saved_pct: dist_saved,
            rescued_count,
            sharded: use_sharded && !use_prefilter,
            shard_latencies_us: shard_lats,
            skew_ratio,
            reranked: use_rerank,
            rerank_signals,
        })
    }

    pub fn upsert_document(
        &mut self,
        title: String,
        body: String,
        tenant_id: String,
        category: String,
        year: u16,
        code_token: String,
    ) -> Result<Document, String> {
        if title.trim().is_empty() || body.trim().is_empty() {
            return Err("title and body are required".to_string());
        }
        let text = format!("{title} {body} {code_token}");
        let vec = encode_text(&text, &self.centroids);
        let id = self.hnsw.insert(&vec)?;
        let ext_id = format!("doc:{:04}", id);
        let tenant_id = if tenant_id.trim().is_empty() {
            "acme".to_string()
        } else {
            tenant_id
        };
        let category = if category.trim().is_empty() {
            "search".to_string()
        } else {
            category
        };
        let year = if year == 0 { 2026 } else { year };

        if let Some(ref wp) = self.wal_path {
            append_wal(
                wp,
                &WalEntry::Upsert {
                    title: title.clone(),
                    body: body.clone(),
                    tenant_id: tenant_id.clone(),
                    category: category.clone(),
                    year,
                    code_token: code_token.clone(),
                },
            )?;
            self.metrics
                .wal_records_appended
                .fetch_add(1, Ordering::Relaxed);
        }

        let doc = Document {
            id,
            external_id: ext_id.clone(),
            title,
            body,
            tenant_id,
            category,
            year,
            code_token,
        };
        self.bm25.add_document(id, &text);
        self.docs.push(doc.clone());
        self.ext_to_id.insert(ext_id, id);
        self.sq8 = Sq8Index::build(&self.hnsw);
        self.pq = PqIndex::build(&self.hnsw, 8, 256, 5);
        self.bq = BqIndex::build(&self.hnsw);
        self.sharded = ShardedIndex::build(DIM, &self.docs, &self.hnsw);
        self.metrics.upserts_total.fetch_add(1, Ordering::Relaxed);
        Ok(doc)
    }

    pub fn delete_document(&mut self, id_or_ext: &str) -> Result<usize, String> {
        let id = if let Ok(n) = id_or_ext.parse::<usize>() {
            n
        } else if let Some(&n) = self.ext_to_id.get(id_or_ext) {
            n
        } else {
            return Err(format!("document '{id_or_ext}' not found"));
        };
        if !self.hnsw.mark_deleted(id) {
            return Err(format!(
                "document '{id_or_ext}' already deleted or not found"
            ));
        }
        if let Some(ref wp) = self.wal_path {
            append_wal(
                wp,
                &WalEntry::Delete {
                    id_or_ext: id_or_ext.to_string(),
                },
            )?;
            self.metrics
                .wal_records_appended
                .fetch_add(1, Ordering::Relaxed);
        }
        self.bm25.mark_deleted(id);
        self.metrics.deletes_total.fetch_add(1, Ordering::Relaxed);
        Ok(id)
    }

    /// Online tombstone compaction: rebuilds HNSW + BM25 + SQ8 + BQ dropping deleted nodes,
    /// atomically writes a CRC32C snapshot if `snap_path` is provided, and truncates WAL.
    pub fn compact_index(&mut self, snap_path: Option<&Path>) -> Result<CompactStats, String> {
        let t0 = Instant::now();
        let docs_before = self.docs.len();
        let tombstones_reclaimed = self.hnsw.tombstones();
        let cfg = self.hnsw.config.clone();
        let mut new_hnsw = HnswIndex::new(cfg);
        let mut new_bm25 = Bm25Index::default();
        let mut new_docs = Vec::with_capacity(self.hnsw.live_count());
        let mut new_ext = HashMap::with_capacity(self.hnsw.live_count());

        for doc in &self.docs {
            if self.hnsw.deleted[doc.id] {
                continue;
            }
            let vec = self.hnsw.vector(doc.id).to_vec();
            let new_id = new_hnsw.insert(&vec)?;
            let mut cloned = doc.clone();
            cloned.id = new_id;
            new_bm25.add_document(
                new_id,
                &format!("{} {} {}", cloned.title, cloned.body, cloned.code_token),
            );
            new_ext.insert(cloned.external_id.clone(), new_id);
            new_docs.push(cloned);
        }

        self.sq8 = Sq8Index::build(&new_hnsw);
        self.pq = PqIndex::build(&new_hnsw, 8, 256, 5);
        self.bq = BqIndex::build(&new_hnsw);
        self.sharded = ShardedIndex::build(DIM, &new_docs, &new_hnsw);
        self.hnsw = new_hnsw;
        self.bm25 = new_bm25;
        self.docs = new_docs;
        self.ext_to_id = new_ext;

        let mut crc_opt = None;
        if let Some(sp) = snap_path {
            let stats = save_snapshot(sp, &self.hnsw, &self.docs)?;
            self.last_crc32c = Some(stats.crc32c_hex.clone());
            crc_opt = Some(stats.crc32c_hex);
            self.metrics
                .snapshots_saved_total
                .fetch_add(1, Ordering::Relaxed);
        }
        if let Some(ref wp) = self.wal_path {
            truncate_wal(wp)?;
            self.metrics
                .wal_records_appended
                .store(0, Ordering::Relaxed);
        }
        self.metrics
            .compactions_total
            .fetch_add(1, Ordering::Relaxed);

        Ok(CompactStats {
            docs_before,
            docs_after: self.docs.len(),
            tombstones_reclaimed,
            edges_after: self.hnsw.edge_count(),
            crc32c: crc_opt,
            duration_ms: t0.elapsed().as_secs_f64() * 1000.0,
        })
    }

    /// 3-way quantization benchmark comparing FP32, SQ8 (4x), and BQ+Rescore (32x).
    pub fn quant_compare(&self) -> Vec<QuantRow> {
        let mut rng = Rng::from_seed(0x4444_beef_cafe);
        let n_q = 30usize;
        let k = 10usize;
        let mut queries = Vec::with_capacity(n_q);
        for _ in 0..n_q {
            let ti = rng.gen_range_usize(self.centroids.len());
            let mut q = self.centroids[ti];
            for x in &mut q {
                *x += rng.next_gaussian() * 0.25;
            }
            queries.push(q.to_vec());
        }

        let truth: Vec<HashSet<usize>> = queries
            .iter()
            .map(|q| {
                self.hnsw
                    .exact_search(q, k, |_| true)
                    .unwrap_or_default()
                    .into_iter()
                    .map(|(id, _)| id)
                    .collect()
            })
            .collect();

        let fp32_bytes = self.hnsw.vectors.len() * 4;
        let sq8_bytes = self.sq8.memory_bytes();
        let pq_bytes = self.pq.memory_bytes();
        let bq_bytes = self.bq.memory_bytes();

        type SearchFn<'a> = &'a dyn Fn(&[f32]) -> Vec<(usize, f32)>;
        let measure = |mode: &'static str, bits: u8, bytes: usize, f: SearchFn<'_>| -> QuantRow {
            let mut recall_sum = 0.0f32;
            let t0 = Instant::now();
            for (qi, q) in queries.iter().enumerate() {
                let res = f(q);
                let hits = res.iter().filter(|(id, _)| truth[qi].contains(id)).count();
                recall_sum += hits as f32 / truth[qi].len().max(1) as f32;
            }
            let elapsed_s = t0.elapsed().as_secs_f32().max(1e-6);
            QuantRow {
                mode,
                bits_per_dim: bits,
                vector_bytes: bytes,
                compression_ratio: fp32_bytes as f32 / bytes.max(1) as f32,
                recall_at_10: (recall_sum / n_q as f32) * 100.0,
                avg_latency_us: (elapsed_s * 1_000_000.0) / n_q as f32,
                qps: n_q as f32 / elapsed_s,
            }
        };

        vec![
            measure("FP32 Exact HNSW (ef=128)", 32, fp32_bytes, &|q| {
                self.hnsw
                    .search(q, k, 128)
                    .map(|r| r.hits)
                    .unwrap_or_default()
            }),
            measure("SQ8 Int8 + FP32 Rescore (4x)", 8, sq8_bytes, &|q| {
                self.sq8.search_rescored(&self.hnsw, q, k, 40)
            }),
            measure("PQ8x256 ADC + Rescore (32x)", 1, pq_bytes, &|q| {
                self.pq.search_rescored(&self.hnsw, q, k, 80)
            }),
            measure("BQ 1-Bit POPCNT + Rescore (32x)", 1, bq_bytes, &|q| {
                self.bq.search_rescored(&self.hnsw, q, k, 200)
            }),
        ]
    }

    pub fn save_snapshot_to(&mut self, path: &Path) -> Result<SnapshotStats, String> {
        let stats = save_snapshot(path, &self.hnsw, &self.docs)?;
        self.last_crc32c = Some(stats.crc32c_hex.clone());
        self.metrics
            .snapshots_saved_total
            .fetch_add(1, Ordering::Relaxed);
        Ok(stats)
    }

    pub fn verify_snapshot_at(&mut self, path: &Path) -> Result<(usize, usize, String), String> {
        let (idx, docs, crc) = load_snapshot(path)?;
        self.last_crc32c = Some(crc.clone());
        Ok((docs.len(), idx.edge_count(), crc))
    }

    /// Sweeps ef_search in {8, 16, 32, 64, 128, 256} against exact brute-force oracle.
    pub fn frontier_sweep(&self) -> Vec<FrontierPoint> {
        let ef_values = [8usize, 16, 32, 64, 128, 256];
        let mut rng = Rng::from_seed(0x9999_f00d_cafe);
        let n_queries = 40usize;
        let k = 10usize;
        let live = self.hnsw.live_count().max(1);

        let mut queries = Vec::with_capacity(n_queries);
        for _ in 0..n_queries {
            let ti = rng.gen_range_usize(self.centroids.len());
            let mut q = self.centroids[ti];
            for x in &mut q {
                *x += rng.next_gaussian() * 0.28;
            }
            queries.push(q.to_vec());
        }

        let ground_truth: Vec<HashSet<usize>> = queries
            .iter()
            .map(|q| {
                self.hnsw
                    .exact_search(q, k, |_| true)
                    .unwrap_or_default()
                    .into_iter()
                    .map(|(id, _)| id)
                    .collect()
            })
            .collect();

        let mut points = Vec::with_capacity(ef_values.len());
        for &ef in &ef_values {
            let _ = self.hnsw.search(&queries[0], k, ef);
            let mut pass_qps = Vec::with_capacity(3);
            let mut lats = Vec::with_capacity(n_queries);
            let mut recall_sum = 0.0f32;
            let mut evals_sum = 0usize;

            for pass in 0..3 {
                let t_sweep = Instant::now();
                let mut cur_evals = 0usize;
                let mut cur_recall = 0.0f32;
                let mut cur_lats = Vec::with_capacity(n_queries);
                for (qi, q) in queries.iter().enumerate() {
                    let t0 = Instant::now();
                    let res = self.hnsw.search(q, k, ef).expect("search ok");
                    cur_lats.push(t0.elapsed().as_nanos() as f32 / 1000.0);
                    cur_evals += res.trace.distance_computations;
                    let hits: usize = res
                        .hits
                        .iter()
                        .filter(|(id, _)| ground_truth[qi].contains(id))
                        .count();
                    cur_recall += hits as f32 / ground_truth[qi].len().max(1) as f32;
                }
                let elapsed_s = t_sweep.elapsed().as_secs_f32().max(1e-6);
                pass_qps.push(n_queries as f32 / elapsed_s);
                if pass == 0 {
                    lats = cur_lats;
                    recall_sum = cur_recall;
                    evals_sum = cur_evals;
                }
            }
            pass_qps.sort_by(|a, b| a.total_cmp(b));
            let median_qps = pass_qps[1];
            lats.sort_by(|a, b| a.total_cmp(b));
            let avg_evals = evals_sum as f32 / n_queries as f32;
            let saved = (1.0 - avg_evals / live as f32).max(0.0) * 100.0;

            points.push(FrontierPoint {
                ef_search: ef,
                recall_at_10: (recall_sum / n_queries as f32) * 100.0,
                p50_us: pct(&lats, 50.0),
                p95_us: pct(&lats, 95.0),
                p99_us: pct(&lats, 99.0),
                qps: median_qps,
                avg_dist_evals: avg_evals,
                dist_saved_pct: saved,
            });
        }
        points
    }

    /// Runs the 12-query evaluation suite comparing BM25, HNSW Vector, and RRF Hybrid.
    pub fn run_eval_suite(&self) -> EvalReport {
        let k = 10usize;
        let pool_k = 40usize;
        let (mut b_r, mut b_m, mut b_n) = (0.0f32, 0.0f32, 0.0f32);
        let (mut v_r, mut v_m, mut v_n) = (0.0f32, 0.0f32, 0.0f32);
        let (mut h_r, mut h_m, mut h_n) = (0.0f32, 0.0f32, 0.0f32);
        let (mut d_r, mut d_m, mut d_n) = (0.0f32, 0.0f32, 0.0f32);
        let mut cases = Vec::with_capacity(self.eval_specs.len());

        for spec in &self.eval_specs {
            let filter = SearchFilter {
                tenant_id: spec.tenant_id.map(|s| s.to_string()),
                ..Default::default()
            };
            let docs_ref = &self.docs;
            let qvec = encode_text(spec.query, &self.centroids);
            let bm25_pool = self
                .bm25
                .search(spec.query, pool_k, |id| filter.matches(&docs_ref[id]));
            let vec_pool = self
                .hnsw
                .search_filtered(
                    &qvec,
                    pool_k,
                    128,
                    |id| filter.matches(&docs_ref[id]),
                    false,
                )
                .map(|r| r.hits)
                .unwrap_or_default();
            let hyb = reciprocal_rank_fusion(&bm25_pool, &vec_pool, 60.0, 0.5, k);
            let dbsf_res = distribution_score_fusion(&bm25_pool, &vec_pool, 0.5, k);

            let rel: HashSet<usize> = spec.relevant_ids.iter().copied().collect();
            let bm25_ids: Vec<usize> = bm25_pool.iter().take(k).map(|h| h.doc_id).collect();
            let vec_ids: Vec<usize> = vec_pool.iter().take(k).map(|&(id, _)| id).collect();
            let hyb_ids: Vec<usize> = hyb.iter().take(k).map(|h| h.doc_id).collect();
            let dbsf_ids: Vec<usize> = dbsf_res.iter().take(k).map(|h| h.doc_id).collect();

            let (br, bm, bn) = ir_metrics(&bm25_ids, &rel, k);
            let (vr, vm, vn) = ir_metrics(&vec_ids, &rel, k);
            let (hr, hm, hn) = ir_metrics(&hyb_ids, &rel, k);
            let (dr, dm, dn) = ir_metrics(&dbsf_ids, &rel, k);

            b_r += br;
            b_m += bm;
            b_n += bn;
            v_r += vr;
            v_m += vm;
            v_n += vn;
            h_r += hr;
            h_m += hm;
            h_n += hn;
            d_r += dr;
            d_m += dm;
            d_n += dn;

            let winner = if dm >= bm && dm >= vm && dm >= hm {
                "dbsf"
            } else if hm >= bm && hm >= vm {
                "hybrid"
            } else if bm > vm {
                "bm25"
            } else {
                "vector"
            };

            cases.push(EvalCaseResult {
                id: spec.id,
                kind: spec.kind,
                query: spec.query,
                tenant_id: spec.tenant_id,
                rationale: spec.rationale,
                bm25_recall: br * 100.0,
                vec_recall: vr * 100.0,
                hybrid_recall: hr * 100.0,
                bm25_mrr: bm,
                vec_mrr: vm,
                hybrid_mrr: hm,
                dbsf_mrr: dm,
                winner,
            });
        }

        let n = self.eval_specs.len().max(1) as f32;
        EvalReport {
            bm25: EvalMethodScores {
                recall_at_10: (b_r / n) * 100.0,
                mrr_at_10: b_m / n,
                ndcg_at_10: b_n / n,
            },
            vector: EvalMethodScores {
                recall_at_10: (v_r / n) * 100.0,
                mrr_at_10: v_m / n,
                ndcg_at_10: v_n / n,
            },
            hybrid: EvalMethodScores {
                recall_at_10: (h_r / n) * 100.0,
                mrr_at_10: h_m / n,
                ndcg_at_10: h_n / n,
            },
            dbsf: EvalMethodScores {
                recall_at_10: (d_r / n) * 100.0,
                mrr_at_10: d_m / n,
                ndcg_at_10: d_n / n,
            },
            cases,
        }
    }
}

fn ir_metrics(ranked: &[usize], rel: &HashSet<usize>, k: usize) -> (f32, f32, f32) {
    if rel.is_empty() {
        return (0.0, 0.0, 0.0);
    }
    let denom = rel.len().min(k) as f32;
    let mut hits = 0usize;
    let mut mrr = 0.0f32;
    let mut dcg = 0.0f32;
    for (idx, id) in ranked.iter().take(k).enumerate() {
        if rel.contains(id) {
            hits += 1;
            if mrr == 0.0 {
                mrr = 1.0 / (idx + 1) as f32;
            }
            dcg += 1.0 / ((idx + 2) as f32).log2();
        }
    }
    let mut idcg = 0.0f32;
    for i in 0..rel.len().min(k) {
        idcg += 1.0 / ((i + 2) as f32).log2();
    }
    (
        hits as f32 / denom,
        mrr,
        if idcg > 0.0 { dcg / idcg } else { 0.0 },
    )
}

fn pct(sorted: &[f32], p: f32) -> f32 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((p / 100.0) * (sorted.len() - 1) as f32).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}
