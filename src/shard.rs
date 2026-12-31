//! 4-shard parallel scatter-gather HNSW+BM25 index using zero-dependency `std::thread::scope`.

use std::thread;
use std::time::Instant;

use crate::bm25::{Bm25Hit, Bm25Index};
use crate::corpus::Document;
use crate::hnsw::{HnswConfig, HnswIndex, Metric};

pub const SHARD_COUNT: usize = 4;

pub struct Shard {
    pub hnsw: HnswIndex,
    pub bm25: Bm25Index,
    pub local_to_global: Vec<usize>,
}

pub struct ShardedIndex {
    pub shards: Vec<Shard>,
}

pub struct ScatterGatherResult {
    pub vec_hits: Vec<(usize, f32)>,
    pub bm25_hits: Vec<Bm25Hit>,
    pub shard_latencies_us: Vec<u64>,
    pub skew_ratio: f32,
}

impl ShardedIndex {
    pub fn build(dim: usize, docs: &[Document], vectors: &HnswIndex) -> Self {
        let mut shards: Vec<Shard> = (0..SHARD_COUNT)
            .map(|s| Shard {
                hnsw: HnswIndex::new(HnswConfig::new(
                    dim,
                    16,
                    128,
                    Metric::Cosine,
                    0x5555_0000 + s as u64,
                )),
                bm25: Bm25Index::default(),
                local_to_global: Vec::new(),
            })
            .collect();

        for doc in docs {
            if vectors.deleted[doc.id] {
                continue;
            }
            let sid = doc.id % SHARD_COUNT;
            let sh = &mut shards[sid];
            let local_id = sh.hnsw.insert(vectors.vector(doc.id)).expect("valid vec");
            sh.bm25.add_document(
                local_id,
                &format!("{} {} {}", doc.title, doc.body, doc.code_token),
            );
            sh.local_to_global.push(doc.id);
        }

        Self { shards }
    }

    /// Executes parallel fan-out search across all 4 shards via `std::thread::scope`,
    /// merges vector & BM25 pools into global top-K, and reports per-shard latency + skew.
    pub fn scatter_gather<F>(
        &self,
        query: &str,
        qvec: &[f32],
        pool_k: usize,
        ef_search: usize,
        matches_global: F,
    ) -> ScatterGatherResult
    where
        F: Fn(usize) -> bool + Sync,
    {
        type ShardOutput = (Vec<(usize, f32)>, Vec<Bm25Hit>, u64);
        let per_shard: Vec<ShardOutput> = thread::scope(|s| {
            let handles: Vec<_> = self
                .shards
                .iter()
                .map(|sh| {
                    let match_ref = &matches_global;
                    s.spawn(move || {
                        let t0 = Instant::now();
                        let v_hits = sh
                            .hnsw
                            .search_filtered(
                                qvec,
                                pool_k,
                                ef_search.max(pool_k),
                                |lid| match_ref(sh.local_to_global[lid]),
                                false,
                            )
                            .map(|r| {
                                r.hits
                                    .into_iter()
                                    .map(|(lid, d)| (sh.local_to_global[lid], d))
                                    .collect::<Vec<_>>()
                            })
                            .unwrap_or_default();
                        let b_hits = sh
                            .bm25
                            .search(query, pool_k, |lid| match_ref(sh.local_to_global[lid]))
                            .into_iter()
                            .map(|mut h| {
                                h.doc_id = sh.local_to_global[h.doc_id];
                                h
                            })
                            .collect::<Vec<_>>();
                        (v_hits, b_hits, t0.elapsed().as_micros() as u64)
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });

        let mut vec_hits = Vec::with_capacity(pool_k * SHARD_COUNT);
        let mut bm25_hits = Vec::with_capacity(pool_k * SHARD_COUNT);
        let mut shard_latencies_us = Vec::with_capacity(SHARD_COUNT);

        for (v, b, lat) in per_shard {
            vec_hits.extend(v);
            bm25_hits.extend(b);
            shard_latencies_us.push(lat);
        }

        vec_hits.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
        vec_hits.truncate(pool_k);

        bm25_hits.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| a.doc_id.cmp(&b.doc_id))
        });
        bm25_hits.truncate(pool_k);

        let max_lat = shard_latencies_us.iter().copied().max().unwrap_or(0) as f32;
        let mean_lat =
            (shard_latencies_us.iter().sum::<u64>() as f32 / SHARD_COUNT as f32).max(1.0);
        let skew_ratio = (max_lat / mean_lat).max(1.0);

        ScatterGatherResult {
            vec_hits,
            bm25_hits,
            shard_latencies_us,
            skew_ratio,
        }
    }
}
