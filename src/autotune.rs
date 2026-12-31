//! Empirical SLA Auto-Tuner: evaluates (quantization x ef_search) against live
//! exact-oracle Recall@10 and p95 latency, selecting the minimum-RAM feasible config.

use std::collections::HashSet;
use std::time::Instant;

use crate::corpus::DIM;
use crate::engine::HybridEngine;
use crate::rng::Rng;

#[derive(Clone, Debug)]
pub struct TuneCandidate {
    pub quant: &'static str,
    pub ef_search: usize,
    pub rescore_k: usize,
    pub vector_bytes: usize,
    pub compression_ratio: f32,
    pub recall_at_10: f32,
    pub p95_us: f32,
    pub meets_sla: bool,
}

#[derive(Clone, Debug)]
pub struct TuneReport {
    pub target_recall_pct: f32,
    pub max_p95_us: f32,
    pub sla_met: bool,
    pub recommended: TuneCandidate,
    pub recommended_fusion: &'static str,
    pub candidates: Vec<TuneCandidate>,
}

pub fn autotune(eng: &HybridEngine, target_recall_pct: f32, max_p95_us: f32) -> TuneReport {
    let mut rng = Rng::from_seed(0x8888_aaaa_bbbb);
    let n_q = 24usize;
    let k = 10usize;
    let mut queries = Vec::with_capacity(n_q);
    for _ in 0..n_q {
        let ti = rng.gen_range_usize(eng.centroids.len());
        let mut q = eng.centroids[ti];
        for x in &mut q {
            *x += rng.next_gaussian() * 0.25;
        }
        queries.push(q.to_vec());
    }
    let truth: Vec<HashSet<usize>> = queries
        .iter()
        .map(|q| {
            eng.hnsw
                .exact_search(q, k, |_| true)
                .unwrap_or_default()
                .into_iter()
                .map(|(id, _)| id)
                .collect()
        })
        .collect();

    let fp32_bytes = eng.hnsw.vectors.len() * 4;
    let mut cands = Vec::new();

    type Runner<'a> = &'a dyn Fn(&[f32]) -> Vec<(usize, f32)>;
    let mut eval_one = |quant: &'static str, ef: usize, rk: usize, bytes: usize, f: Runner<'_>| {
        let mut lats = Vec::with_capacity(n_q);
        let mut rec = 0.0f32;
        for (qi, q) in queries.iter().enumerate() {
            let t0 = Instant::now();
            let hits = f(q);
            lats.push(t0.elapsed().as_nanos() as f32 / 1000.0);
            let m = hits.iter().filter(|(id, _)| truth[qi].contains(id)).count();
            rec += m as f32 / truth[qi].len().max(1) as f32;
        }
        lats.sort_by(|a, b| a.total_cmp(b));
        let p95 = lats[((lats.len() - 1) as f32 * 0.95).round() as usize];
        let recall = (rec / n_q as f32) * 100.0;
        let meets = recall >= target_recall_pct && p95 <= max_p95_us;
        cands.push(TuneCandidate {
            quant,
            ef_search: ef,
            rescore_k: rk,
            vector_bytes: bytes,
            compression_ratio: fp32_bytes as f32 / bytes.max(1) as f32,
            recall_at_10: recall,
            p95_us: p95,
            meets_sla: meets,
        });
    };

    for ef in [16usize, 32, 64, 128] {
        eval_one("fp32", ef, 0, fp32_bytes, &|q| {
            eng.hnsw
                .search(q, k, ef)
                .map(|r| r.hits)
                .unwrap_or_default()
        });
    }
    for rk in [20usize, 40, 80] {
        eval_one("sq8", 0, rk, eng.sq8.memory_bytes(), &|q| {
            eng.sq8.search_rescored(&eng.hnsw, q, k, rk)
        });
    }
    for rk in [40usize, 100, 200] {
        eval_one("pq8x256", 0, rk, eng.pq.memory_bytes(), &|q| {
            eng.pq.search_rescored(&eng.hnsw, q, k, rk)
        });
    }
    for rk in [80usize, 200] {
        eval_one("bq", 0, rk, eng.bq.memory_bytes(), &|q| {
            eng.bq.search_rescored(&eng.hnsw, q, k, rk)
        });
    }

    // Prefer lowest-RAM SLA-meeting candidate; otherwise pick highest Recall@10 then lowest p95.
    let feasible: Vec<&TuneCandidate> = cands.iter().filter(|c| c.meets_sla).collect();
    let (sla_met, recommended) = if !feasible.is_empty() {
        let best = feasible
            .into_iter()
            .min_by(|a, b| {
                a.vector_bytes
                    .cmp(&b.vector_bytes)
                    .then_with(|| a.p95_us.total_cmp(&b.p95_us))
            })
            .unwrap()
            .clone();
        (true, best)
    } else {
        let best = cands
            .iter()
            .max_by(|a, b| {
                a.recall_at_10
                    .total_cmp(&b.recall_at_10)
                    .then_with(|| b.p95_us.total_cmp(&a.p95_us))
            })
            .unwrap()
            .clone();
        (false, best)
    };

    TuneReport {
        target_recall_pct,
        max_p95_us,
        sla_met,
        recommended,
        recommended_fusion: "dbsf",
        candidates: cands,
    }
}

#[allow(dead_code)]
const _DIM_CHECK: usize = DIM;
