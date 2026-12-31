//! Reciprocal Rank Fusion (RRF) combining sparse Okapi BM25 and dense HNSW rankings.

use std::collections::HashMap;

use crate::bm25::Bm25Hit;

#[derive(Clone, Debug)]
pub struct FusedHit {
    pub doc_id: usize,
    pub rrf_score: f32,
    pub bm25_rank: Option<usize>,
    pub hnsw_rank: Option<usize>,
    pub bm25_score: Option<f32>,
    pub vector_distance: Option<f32>,
    pub matched_terms: Vec<String>,
    pub rescued_by_hybrid: bool,
}

/// Fuses BM25 and HNSW ranked lists using RRF:
///   score(d) = w_bm25 / (k_rrf + rank_bm25(d)) + w_vec / (k_rrf + rank_vec(d))
/// Ranks are 1-indexed per Cormack, Clarke & Buettcher (SIGIR 2009).
pub fn reciprocal_rank_fusion(
    bm25_hits: &[Bm25Hit],
    vec_hits: &[(usize, f32)],
    k_rrf: f32,
    alpha_vec: f32,
    limit: usize,
) -> Vec<FusedHit> {
    let k = k_rrf.max(1.0);
    let w_vec = alpha_vec.clamp(0.0, 1.0);
    let w_bm25 = 1.0 - w_vec;

    let mut map: HashMap<usize, FusedHit> = HashMap::new();

    for (idx, h) in bm25_hits.iter().enumerate() {
        let rank = idx + 1;
        let entry = map.entry(h.doc_id).or_insert(FusedHit {
            doc_id: h.doc_id,
            rrf_score: 0.0,
            bm25_rank: None,
            hnsw_rank: None,
            bm25_score: None,
            vector_distance: None,
            matched_terms: Vec::new(),
            rescued_by_hybrid: false,
        });
        entry.bm25_rank = Some(rank);
        entry.bm25_score = Some(h.score);
        entry.matched_terms = h.matched_terms.clone();
        entry.rrf_score += w_bm25 / (k + rank as f32);
    }

    for (idx, &(doc_id, dist)) in vec_hits.iter().enumerate() {
        let rank = idx + 1;
        let entry = map.entry(doc_id).or_insert(FusedHit {
            doc_id,
            rrf_score: 0.0,
            bm25_rank: None,
            hnsw_rank: None,
            bm25_score: None,
            vector_distance: None,
            matched_terms: Vec::new(),
            rescued_by_hybrid: false,
        });
        entry.hnsw_rank = Some(rank);
        entry.vector_distance = Some(dist);
        entry.rrf_score += w_vec / (k + rank as f32);
    }

    let mut out: Vec<FusedHit> = map.into_values().collect();
    out.sort_by(|a, b| {
        b.rrf_score
            .total_cmp(&a.rrf_score)
            .then_with(|| {
                let ab = a.bm25_score.unwrap_or(0.0);
                let bb = b.bm25_score.unwrap_or(0.0);
                bb.total_cmp(&ab)
            })
            .then_with(|| a.doc_id.cmp(&b.doc_id))
    });
    out.truncate(limit);

    // Flag items promoted into top-limit that either pure list ranked worse than limit (or missed completely).
    for (idx, item) in out.iter_mut().enumerate() {
        let rrf_rank = idx + 1;
        let missed_vec = item.hnsw_rank.map(|r| r > limit).unwrap_or(true);
        let missed_bm25 = item.bm25_rank.map(|r| r > limit).unwrap_or(true);
        if rrf_rank <= limit && (missed_vec || missed_bm25) {
            item.rescued_by_hybrid = true;
        }
    }

    out
}
