//! Rank-attribution Explain debugger, counterfactual alpha sensitivity solver,
//! and pure-Rust 2-component power-iteration PCA projection for 2D cluster visualization.

use crate::corpus::{encode_text, DIM, TOPICS};
use crate::engine::{HybridEngine, SearchFilter};
use crate::hybrid::{distribution_score_fusion, reciprocal_rank_fusion};

#[derive(Clone, Debug)]
pub struct TopicContribution {
    pub topic: &'static str,
    pub dot_contrib: f32,
    pub share_pct: f32,
}

#[derive(Clone, Debug)]
pub struct ExplainReport {
    pub doc_id: usize,
    pub code_token: String,
    pub title: String,
    pub query: String,
    pub fusion_mode: String,
    pub current_rank: Option<usize>,
    pub current_alpha: f32,
    pub bm25_rank: Option<usize>,
    pub bm25_score: f32,
    pub hnsw_rank: Option<usize>,
    pub cosine_sim: f32,
    pub fused_score: f32,
    pub matched_terms: Vec<String>,
    pub topic_contribs: Vec<TopicContribution>,
    pub flip_to_rank1_alpha: Option<f32>,
    pub summary: String,
}

#[derive(Clone, Debug)]
pub struct PcaPoint {
    pub doc_id: usize,
    pub x: f32,
    pub y: f32,
    pub category: String,
    pub code_token: String,
    pub retrieved_rank: Option<usize>,
}

#[derive(Clone, Debug)]
pub struct PcaProjection {
    pub query_x: f32,
    pub query_y: f32,
    pub points: Vec<PcaPoint>,
}

pub fn explain_rank(
    eng: &HybridEngine,
    query: &str,
    doc_id: usize,
    fusion_mode: &str,
    alpha: f32,
    k_rrf: f32,
    filter: &SearchFilter,
) -> Result<ExplainReport, String> {
    if doc_id >= eng.docs.len() || eng.hnsw.deleted[doc_id] {
        return Err(format!("document id {doc_id} not found or deleted"));
    }
    let docs_ref = &eng.docs;
    let qvec = encode_text(query, &eng.centroids);
    let dvec = eng.hnsw.vector(doc_id);
    let pool_k = 40;

    let bm25_pool = eng
        .bm25
        .search(query, pool_k, |id| filter.matches(&docs_ref[id]));
    let vec_pool = eng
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

    let bm25_pos = bm25_pool.iter().position(|h| h.doc_id == doc_id);
    let bm25_score = bm25_pos.map(|i| bm25_pool[i].score).unwrap_or(0.0);
    let matched_terms = bm25_pos
        .map(|i| bm25_pool[i].matched_terms.clone())
        .unwrap_or_default();
    let vec_pos = vec_pool.iter().position(|&(id, _)| id == doc_id);
    let cosine_sim = 1.0 - eng.hnsw.distance(&qvec, dvec);

    let is_dbsf = fusion_mode.eq_ignore_ascii_case("dbsf");
    let fuse = |a: f32| {
        if is_dbsf {
            distribution_score_fusion(&bm25_pool, &vec_pool, a, 20)
        } else {
            reciprocal_rank_fusion(&bm25_pool, &vec_pool, k_rrf, a, 20)
        }
    };

    let current_list = fuse(alpha);
    let cur_pos = current_list.iter().position(|h| h.doc_id == doc_id);
    let fused_score = cur_pos.map(|i| current_list[i].rrf_score).unwrap_or(0.0);

    // Per-topic 8-dim subspace contribution to the cosine dot product.
    let mut raw_topics = Vec::with_capacity(TOPICS.len());
    let mut total_pos = 0.0f32;
    for (ti, tdef) in TOPICS.iter().enumerate() {
        let off = ti * 8;
        let mut dot = 0.0f32;
        for d in off..(off + 8).min(DIM) {
            dot += qvec[d] * dvec[d];
        }
        if dot > 0.0 {
            total_pos += dot;
        }
        raw_topics.push((tdef.category, dot));
    }
    let mut topic_contribs: Vec<TopicContribution> = raw_topics
        .into_iter()
        .map(|(topic, dot)| TopicContribution {
            topic,
            dot_contrib: dot,
            share_pct: if total_pos > 1e-6 && dot > 0.0 {
                (dot / total_pos) * 100.0
            } else {
                0.0
            },
        })
        .collect();
    topic_contribs.sort_by(|a, b| b.dot_contrib.total_cmp(&a.dot_contrib));
    topic_contribs.truncate(4);

    // Counterfactual sensitivity sweep: find alpha closest to current that promotes doc_id to #1.
    let mut flip_alpha: Option<f32> = None;
    let mut best_dist = f32::INFINITY;
    for step in 0..=20 {
        let cand_a = step as f32 * 0.05;
        let list = fuse(cand_a);
        if list.first().map(|h| h.doc_id) == Some(doc_id) {
            let d = (cand_a - alpha).abs();
            if d < best_dist {
                best_dist = d;
                flip_alpha = Some(cand_a);
            }
        }
    }

    let doc = &eng.docs[doc_id];
    let summary = match (cur_pos, flip_alpha) {
        (Some(0), _) => format!(
            "{} already ranks #1 at alpha={:.2} ({}).",
            doc.code_token,
            alpha,
            fusion_mode.to_ascii_uppercase()
        ),
        (Some(r), Some(fa)) => format!(
            "{} ranks #{} at alpha={:.2}; shifting vector weight to alpha={:.2} promotes it to #1.",
            doc.code_token,
            r + 1,
            alpha,
            fa
        ),
        (Some(r), None) => format!(
            "{} ranks #{} at alpha={:.2}; no alpha in [0,1] reaches #1 alone without phrase/title reranking.",
            doc.code_token,
            r + 1,
            alpha
        ),
        (None, Some(fa)) => format!(
            "{} is outside top-20 at alpha={:.2}; alpha={:.2} flips it to #1.",
            doc.code_token, alpha, fa
        ),
        (None, None) => format!(
            "{} is outside top-20 across all alpha values for this query.",
            doc.code_token
        ),
    };

    Ok(ExplainReport {
        doc_id,
        code_token: doc.code_token.clone(),
        title: doc.title.clone(),
        query: query.to_string(),
        fusion_mode: fusion_mode.to_ascii_lowercase(),
        current_rank: cur_pos.map(|i| i + 1),
        current_alpha: alpha,
        bm25_rank: bm25_pos.map(|i| i + 1),
        bm25_score,
        hnsw_rank: vec_pos.map(|i| i + 1),
        cosine_sim,
        fused_score,
        matched_terms,
        topic_contribs,
        flip_to_rank1_alpha: flip_alpha,
        summary,
    })
}

/// Deterministic 2-component PCA (power iteration + Hotelling deflation) projecting
/// sampled documents, top retrieved neighbors, and the live query into [-1, 1]^2.
pub fn compute_pca_2d(
    eng: &HybridEngine,
    query_vec: &[f32],
    retrieved_ids: &[usize],
    max_samples: usize,
) -> PcaProjection {
    let dim = eng.hnsw.config.dim;
    let live: Vec<usize> = eng
        .hnsw
        .deleted
        .iter()
        .enumerate()
        .filter_map(|(id, &del)| if !del { Some(id) } else { None })
        .collect();
    let stride = (live.len() / max_samples.max(32)).max(1);
    let mut sample_ids: Vec<usize> = live
        .iter()
        .copied()
        .step_by(stride)
        .take(max_samples)
        .collect();
    for &rid in retrieved_ids {
        if rid < eng.docs.len() && !eng.hnsw.deleted[rid] && !sample_ids.contains(&rid) {
            sample_ids.push(rid);
        }
    }

    let n = sample_ids.len().max(1);
    let mut mean = vec![0.0f32; dim];
    for &id in &sample_ids {
        let v = eng.hnsw.vector(id);
        for d in 0..dim {
            mean[d] += v[d];
        }
    }
    for m in &mut mean {
        *m /= n as f32;
    }

    // Centered sample matrix.
    let centered: Vec<Vec<f32>> = sample_ids
        .iter()
        .map(|&id| {
            let v = eng.hnsw.vector(id);
            (0..dim).map(|d| v[d] - mean[d]).collect()
        })
        .collect();

    let pc1 = power_iteration(&centered, dim, None);
    let pc2 = power_iteration(&centered, dim, Some(&pc1));

    let dot = |a: &[f32], b: &[f32]| -> f32 { a.iter().zip(b.iter()).map(|(x, y)| x * y).sum() };

    let mut coords: Vec<(f32, f32)> = centered
        .iter()
        .map(|v| (dot(v, &pc1), dot(v, &pc2)))
        .collect();
    let q_centered: Vec<f32> = (0..dim).map(|d| query_vec[d] - mean[d]).collect();
    let qraw = (dot(&q_centered, &pc1), dot(&q_centered, &pc2));

    let mut max_abs = 1e-4f32;
    for &(x, y) in &coords {
        max_abs = max_abs.max(x.abs()).max(y.abs());
    }
    max_abs = max_abs.max(qraw.0.abs()).max(qraw.1.abs());

    let mut points = Vec::with_capacity(sample_ids.len());
    for (idx, (x, y)) in coords.drain(..).enumerate() {
        let id = sample_ids[idx];
        let retrieved_rank = retrieved_ids.iter().position(|&r| r == id).map(|p| p + 1);
        points.push(PcaPoint {
            doc_id: id,
            x: x / max_abs,
            y: y / max_abs,
            category: eng.docs[id].category.clone(),
            code_token: eng.docs[id].code_token.clone(),
            retrieved_rank,
        });
    }

    PcaProjection {
        query_x: qraw.0 / max_abs,
        query_y: qraw.1 / max_abs,
        points,
    }
}

fn power_iteration(centered: &[Vec<f32>], dim: usize, orth: Option<&[f32]>) -> Vec<f32> {
    let mut v: Vec<f32> = (0..dim)
        .map(|d| {
            ((d as f32 + 1.0) * 0.73).sin()
                + if orth.is_some() {
                    (d as f32 * 0.41).cos()
                } else {
                    0.0
                }
        })
        .collect();
    normalize_in_place(&mut v);

    let mut next = vec![0.0f32; dim];
    for _ in 0..24 {
        next.fill(0.0);
        // next = X^T (X v)
        for row in centered {
            let proj: f32 = row.iter().zip(v.iter()).map(|(a, b)| a * b).sum();
            for d in 0..dim {
                next[d] += row[d] * proj;
            }
        }
        if let Some(u) = orth {
            let proj: f32 = next.iter().zip(u.iter()).map(|(a, b)| a * b).sum();
            for d in 0..dim {
                next[d] -= proj * u[d];
            }
        }
        normalize_in_place(&mut next);
        v.copy_from_slice(&next);
    }
    v
}

fn normalize_in_place(v: &mut [f32]) {
    let n = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-8);
    for x in v {
        *x /= n;
    }
}
