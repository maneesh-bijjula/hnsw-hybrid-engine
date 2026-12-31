//! Vector quantization engines (zero dependencies):
//! - SQ8: per-dimension min/max affine uint8 quantization (4x RAM reduction)
//! - BQ: 1-bit sign-packed u64 Hamming codes with hardware POPCNT (32x RAM reduction)
//!
//! Both support asymmetric FP32 top-R re-scoring to recover Recall@10.

use std::cmp::Ordering;

use crate::hnsw::HnswIndex;

#[derive(Clone, Debug)]
struct OrdDist {
    dist: f32,
    id: usize,
}
impl PartialEq for OrdDist {
    fn eq(&self, other: &Self) -> bool {
        self.id == other.id && self.dist.to_bits() == other.dist.to_bits()
    }
}
impl Eq for OrdDist {}
impl Ord for OrdDist {
    fn cmp(&self, other: &Self) -> Ordering {
        self.dist
            .total_cmp(&other.dist)
            .then_with(|| self.id.cmp(&other.id))
    }
}
impl PartialOrd for OrdDist {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Scalar Quantization (8-bit unsigned affine per dimension: 4x smaller than f32).
#[derive(Clone, Debug)]
pub struct Sq8Index {
    pub dim: usize,
    mins: Vec<f32>,
    scales: Vec<f32>,
    pub codes: Vec<u8>,
}

impl Sq8Index {
    pub fn build(hnsw: &HnswIndex) -> Self {
        let dim = hnsw.config.dim;
        let n = hnsw.len();
        let mut mins = vec![f32::INFINITY; dim];
        let mut maxs = vec![f32::NEG_INFINITY; dim];

        for id in 0..n {
            let v = hnsw.vector(id);
            for d in 0..dim {
                if v[d] < mins[d] {
                    mins[d] = v[d];
                }
                if v[d] > maxs[d] {
                    maxs[d] = v[d];
                }
            }
        }

        let mut scales = vec![1.0f32; dim];
        for d in 0..dim {
            if !mins[d].is_finite() {
                mins[d] = 0.0;
                maxs[d] = 1.0;
            }
            let span = (maxs[d] - mins[d]).max(1e-6);
            scales[d] = span / 255.0;
        }

        let mut codes = Vec::with_capacity(n * dim);
        for id in 0..n {
            let v = hnsw.vector(id);
            for d in 0..dim {
                let q = ((v[d] - mins[d]) / scales[d]).round().clamp(0.0, 255.0) as u8;
                codes.push(q);
            }
        }

        Self {
            dim,
            mins,
            scales,
            codes,
        }
    }

    pub fn memory_bytes(&self) -> usize {
        self.codes.len() + (self.mins.len() + self.scales.len()) * 4
    }

    #[inline]
    pub fn approx_cosine_dist(&self, query: &[f32], id: usize) -> f32 {
        let off = id * self.dim;
        let code = &self.codes[off..off + self.dim];
        let mut dot = 0.0f32;
        for d in 0..self.dim {
            let recon = self.mins[d] + (code[d] as f32) * self.scales[d];
            dot += query[d] * recon;
        }
        1.0 - dot
    }

    /// Scans SQ8 quantized codes, then re-scores top `rescore_k` candidates with exact FP32.
    pub fn search_rescored(
        &self,
        hnsw: &HnswIndex,
        query: &[f32],
        k: usize,
        rescore_k: usize,
    ) -> Vec<(usize, f32)> {
        let n = hnsw.len();
        let mut approx = Vec::with_capacity(n);
        for (id, &del) in hnsw.deleted.iter().enumerate().take(n) {
            if del {
                continue;
            }
            approx.push(OrdDist {
                dist: self.approx_cosine_dist(query, id),
                id,
            });
        }
        let rk = rescore_k.max(k).min(approx.len());
        if rk < approx.len() {
            approx.select_nth_unstable(rk);
            approx.truncate(rk);
        }
        for item in &mut approx {
            item.dist = hnsw.distance(query, hnsw.vector(item.id));
        }
        approx.sort();
        approx.truncate(k);
        approx.into_iter().map(|o| (o.id, o.dist)).collect()
    }
}

/// Binary Quantization (1-bit sign packed into u64 words: 32x smaller than f32!).
#[derive(Clone, Debug)]
pub struct BqIndex {
    pub dim: usize,
    pub words_per_vec: usize,
    pub means: Vec<f32>,
    pub codes: Vec<u64>,
}

impl BqIndex {
    pub fn build(hnsw: &HnswIndex) -> Self {
        let dim = hnsw.config.dim;
        let words_per_vec = dim.div_ceil(64);
        let n = hnsw.len();

        // Center around per-dimension mean before sign thresholding (greatly improves BQ accuracy).
        let mut means = vec![0.0f32; dim];
        let mut count = 0usize;
        for id in 0..n {
            if hnsw.deleted[id] {
                continue;
            }
            let v = hnsw.vector(id);
            for d in 0..dim {
                means[d] += v[d];
            }
            count += 1;
        }
        if count > 0 {
            for m in &mut means {
                *m /= count as f32;
            }
        }

        let mut codes = vec![0u64; n * words_per_vec];
        for id in 0..n {
            let v = hnsw.vector(id);
            let base = id * words_per_vec;
            for d in 0..dim {
                if v[d] >= means[d] {
                    codes[base + (d / 64)] |= 1u64 << (d % 64);
                }
            }
        }

        Self {
            dim,
            words_per_vec,
            means,
            codes,
        }
    }

    pub fn memory_bytes(&self) -> usize {
        self.codes.len() * 8 + self.means.len() * 4
    }

    fn encode_query(&self, query: &[f32]) -> Vec<u64> {
        let mut out = vec![0u64; self.words_per_vec];
        for d in 0..self.dim {
            if query[d] >= self.means[d] {
                out[d / 64] |= 1u64 << (d % 64);
            }
        }
        out
    }

    #[inline]
    pub fn hamming_dist(&self, q_bits: &[u64], id: usize) -> u32 {
        let base = id * self.words_per_vec;
        let mut dist = 0u32;
        for w in 0..self.words_per_vec {
            dist += (q_bits[w] ^ self.codes[base + w]).count_ones();
        }
        dist
    }

    /// Hardware POPCNT Hamming scan followed by exact FP32 top-`rescore_k` re-ranking.
    pub fn search_rescored(
        &self,
        hnsw: &HnswIndex,
        query: &[f32],
        k: usize,
        rescore_k: usize,
    ) -> Vec<(usize, f32)> {
        let q_bits = self.encode_query(query);
        let n = hnsw.len();
        let mut cands = Vec::with_capacity(n);
        for (id, &del) in hnsw.deleted.iter().enumerate().take(n) {
            if del {
                continue;
            }
            cands.push((self.hamming_dist(&q_bits, id), id));
        }
        let rk = rescore_k.max(k).min(cands.len());
        if rk < cands.len() {
            cands.select_nth_unstable_by_key(rk, |x| x.0);
            cands.truncate(rk);
        }
        let mut rescored: Vec<OrdDist> = cands
            .into_iter()
            .map(|(_, id)| OrdDist {
                dist: hnsw.distance(query, hnsw.vector(id)),
                id,
            })
            .collect();
        rescored.sort();
        rescored.truncate(k);
        rescored.into_iter().map(|o| (o.id, o.dist)).collect()
    }
}
