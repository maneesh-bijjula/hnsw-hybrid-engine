//! Clean-room Okapi BM25 inverted index with deterministic tokenization and highlight extraction.

use std::collections::{HashMap, HashSet};

const STOPWORDS: &[&str] = &[
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "from", "has", "have", "in",
    "into", "is", "it", "its", "of", "on", "or", "such", "that", "the", "their", "then", "there",
    "these", "they", "this", "to", "was", "will", "with",
];

#[derive(Clone, Debug)]
pub struct Bm25Hit {
    pub doc_id: usize,
    pub score: f32,
    pub matched_terms: Vec<String>,
}

#[derive(Clone, Debug)]
pub struct Bm25Index {
    k1: f32,
    b: f32,
    stopwords: HashSet<&'static str>,
    doc_lens: Vec<usize>,
    deleted: Vec<bool>,
    live_docs: usize,
    total_len: usize,
    /// term -> list of (doc_id, term_freq)
    postings: HashMap<String, Vec<(usize, u32)>>,
}

impl Default for Bm25Index {
    fn default() -> Self {
        Self::new(1.2, 0.75)
    }
}

impl Bm25Index {
    pub fn new(k1: f32, b: f32) -> Self {
        Self {
            k1,
            b,
            stopwords: STOPWORDS.iter().copied().collect(),
            doc_lens: Vec::new(),
            deleted: Vec::new(),
            live_docs: 0,
            total_len: 0,
            postings: HashMap::new(),
        }
    }

    pub fn tokenize(&self, text: &str) -> Vec<String> {
        let mut tokens = Vec::new();
        let mut cur = String::new();
        let flush = |buf: &mut String, out: &mut Vec<String>, sw: &HashSet<&'static str>| {
            if buf.is_empty() {
                return;
            }
            let raw = buf.to_ascii_lowercase();
            buf.clear();
            // Preserve hyphenated error/incident IDs (e.g., "err-4091-zk") as atomic tokens
            // and skip pure numeric sub-parts (e.g., "2026") so years don't pollute exact-ID lookups.
            if raw.contains('-') {
                let parts: Vec<&str> = raw.split('-').filter(|p| !p.is_empty()).collect();
                if parts.len() >= 2 {
                    out.push(raw.clone());
                }
                for p in parts {
                    let is_pure_digits = p.chars().all(|c| c.is_ascii_digit());
                    if p.len() >= 2 && !is_pure_digits && !sw.contains(p) {
                        out.push(stem_light(p));
                    }
                }
            } else if raw.len() >= 2 && !sw.contains(raw.as_str()) {
                out.push(stem_light(&raw));
            }
        };

        for ch in text.chars() {
            if ch.is_ascii_alphanumeric() || ch == '-' || ch == '_' {
                cur.push(ch);
            } else {
                flush(&mut cur, &mut tokens, &self.stopwords);
            }
        }
        flush(&mut cur, &mut tokens, &self.stopwords);
        tokens
    }

    pub fn add_document(&mut self, doc_id: usize, text: &str) {
        while self.doc_lens.len() <= doc_id {
            self.doc_lens.push(0);
            self.deleted.push(true);
        }
        let tokens = self.tokenize(text);
        let len = tokens.len();
        if self.deleted[doc_id] {
            self.deleted[doc_id] = false;
            self.live_docs += 1;
        } else {
            self.total_len = self.total_len.saturating_sub(self.doc_lens[doc_id]);
        }
        self.doc_lens[doc_id] = len;
        self.total_len += len;

        let mut tf: HashMap<String, u32> = HashMap::new();
        for tok in tokens {
            *tf.entry(tok).or_insert(0) += 1;
        }
        for (term, freq) in tf {
            self.postings.entry(term).or_default().push((doc_id, freq));
        }
    }

    pub fn mark_deleted(&mut self, doc_id: usize) {
        if doc_id < self.deleted.len() && !self.deleted[doc_id] {
            self.deleted[doc_id] = true;
            self.live_docs = self.live_docs.saturating_sub(1);
            self.total_len = self.total_len.saturating_sub(self.doc_lens[doc_id]);
        }
    }

    pub fn search<F>(&self, query: &str, k: usize, mut filter: F) -> Vec<Bm25Hit>
    where
        F: FnMut(usize) -> bool,
    {
        if k == 0 || self.live_docs == 0 {
            return Vec::new();
        }
        let mut q_terms = self.tokenize(query);
        q_terms.sort();
        q_terms.dedup();
        if q_terms.is_empty() {
            return Vec::new();
        }

        let avgdl = (self.total_len as f32 / self.live_docs as f32).max(1.0);
        let n = self.live_docs as f32;
        let mut scores: HashMap<usize, (f32, Vec<String>)> = HashMap::new();

        for term in q_terms {
            let Some(list) = self.postings.get(&term) else {
                continue;
            };
            let df = list.iter().filter(|(id, _)| !self.deleted[*id]).count() as f32;
            if df == 0.0 {
                continue;
            }
            let idf = ((n - df + 0.5) / (df + 0.5) + 1.0).ln();
            for &(doc_id, freq) in list {
                if self.deleted[doc_id] || !filter(doc_id) {
                    continue;
                }
                let f = freq as f32;
                let dl = self.doc_lens[doc_id] as f32;
                let denom = f + self.k1 * (1.0 - self.b + self.b * (dl / avgdl));
                let term_score = idf * (f * (self.k1 + 1.0)) / denom.max(1e-6);
                let entry = scores.entry(doc_id).or_insert((0.0, Vec::new()));
                entry.0 += term_score;
                entry.1.push(term.clone());
            }
        }

        let mut hits: Vec<Bm25Hit> = scores
            .into_iter()
            .map(|(doc_id, (score, matched_terms))| Bm25Hit {
                doc_id,
                score,
                matched_terms,
            })
            .collect();
        hits.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| a.doc_id.cmp(&b.doc_id))
        });
        hits.truncate(k);
        hits
    }

    pub fn term_count(&self) -> usize {
        self.postings.len()
    }
}

fn stem_light(word: &str) -> String {
    let w = word.trim_matches(|c: char| c == '-' || c == '_');
    if w.len() > 5 && w.ends_with("ing") {
        w[..w.len() - 3].to_string()
    } else if w.len() > 4 && (w.ends_with("ed") || w.ends_with("es")) {
        w[..w.len() - 2].to_string()
    } else if w.len() > 3 && w.ends_with('s') && !w.ends_with("ss") {
        w[..w.len() - 1].to_string()
    } else {
        w.to_string()
    }
}
