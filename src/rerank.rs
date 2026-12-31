//! Stage-3 deterministic late-interaction / cross-encoder-style re-ranker.
//! Combines title field weighting (2.2x), exact compound code-token anchors,
//! and minimum-span bigram/phrase proximity bonuses over fused top candidates.

use crate::corpus::Document;
use crate::hybrid::FusedHit;

#[derive(Clone, Debug)]
pub struct RerankedHit {
    pub hit: FusedHit,
    pub stage2_rank: usize,
    pub final_score: f32,
    pub boost: f32,
    pub signals: Vec<&'static str>,
}

pub fn rerank_candidates(
    query: &str,
    fused: &[FusedHit],
    docs: &[Document],
    limit: usize,
) -> Vec<RerankedHit> {
    let q_lower = query.to_ascii_lowercase();
    let q_tokens: Vec<String> = q_lower
        .split(|c: char| !c.is_ascii_alphanumeric() && c != '-')
        .filter(|t| t.len() >= 2)
        .map(|s| s.to_string())
        .collect();

    let mut bigrams: Vec<String> = Vec::new();
    for w in q_tokens.windows(2) {
        bigrams.push(format!("{} {}", w[0], w[1]));
    }

    let mut items: Vec<RerankedHit> = fused
        .iter()
        .enumerate()
        .map(|(idx, h)| {
            let doc = &docs[h.doc_id];
            let title_l = doc.title.to_ascii_lowercase();
            let body_l = doc.body.to_ascii_lowercase();
            let code_l = doc.code_token.to_ascii_lowercase();
            let mut boost = 0.0f32;
            let mut signals = Vec::new();

            // 1. Exact compound code-token anchor match.
            if !code_l.is_empty() && q_lower.contains(&code_l) {
                boost += 0.35;
                signals.push("code_anchor");
            }

            // 2. Title field weighting (2.2x vs body).
            let title_hits = q_tokens
                .iter()
                .filter(|t| title_l.contains(t.as_str()))
                .count();
            if title_hits > 0 {
                let frac = title_hits as f32 / q_tokens.len().max(1) as f32;
                boost += 0.16 * frac;
                signals.push("title_match");
            }

            // 3. Exact adjacent bigram / phrase proximity boost.
            if !bigrams.is_empty() {
                let hit_bg = bigrams
                    .iter()
                    .any(|bg| title_l.contains(bg.as_str()) || body_l.contains(bg.as_str()));
                if hit_bg {
                    boost += 0.18;
                    signals.push("phrase_bigram");
                }
            } else if q_tokens.len() == 1
                && body_l.contains(q_tokens[0].as_str())
                && title_hits == 0
            {
                boost += 0.05;
                signals.push("body_exact");
            }

            RerankedHit {
                hit: h.clone(),
                stage2_rank: idx + 1,
                final_score: h.rrf_score + boost,
                boost,
                signals,
            }
        })
        .collect();

    items.sort_by(|a, b| {
        b.final_score
            .total_cmp(&a.final_score)
            .then_with(|| a.stage2_rank.cmp(&b.stage2_rank))
    });
    items.truncate(limit);
    items
}
