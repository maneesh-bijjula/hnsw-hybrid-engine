//! Product Quantization (PQ8x256): splits vectors into M=8 subspaces, learns K=256
//! centroids per subspace via deterministic Lloyd k-means, stores 1-byte codes per subspace
//! (8 bytes/vector = 32x RAM reduction for 64d FP32), and scores queries using Asymmetric
//! Distance Computation (ADC) lookup tables + optional FP32 top-R re-scoring.

use std::cmp::Ordering;

use crate::hnsw::HnswIndex;
use crate::rng::Rng;

const MAX_K_CENT: usize = 256;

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

#[derive(Clone, Debug)]
pub struct PqIndex {
    pub dim: usize,
    pub m_sub: usize,
    pub sub_dim: usize,
    pub k_cent: usize,
    /// Flat codebooks: [m * k_cent * sub_dim ..].
    pub codebooks: Vec<f32>,
    /// Flat quantized codes: [id * m_sub + m] -> centroid index (u8).
    pub codes: Vec<u8>,
}

impl PqIndex {
    pub fn build(hnsw: &HnswIndex, m_sub: usize, k_cent: usize, iters: usize) -> Self {
        let dim = hnsw.config.dim;
        let m_sub = if dim.is_multiple_of(m_sub) { m_sub } else { 1 };
        let sub_dim = dim / m_sub;
        let n = hnsw.len();
        let k_cent = k_cent.clamp(2, MAX_K_CENT).min(n.max(2));
        let mut rng = Rng::from_seed(0x9090_c0de_f00d);

        // Collect live training indices (cap at 512 for fast deterministic centroid training).
        let live_ids: Vec<usize> = hnsw
            .deleted
            .iter()
            .enumerate()
            .filter_map(|(i, &d)| if !d { Some(i) } else { None })
            .collect();
        let train_ids: Vec<usize> = if live_ids.len() <= 512 {
            live_ids.clone()
        } else {
            let step = live_ids.len() as f64 / 512.0;
            (0..512)
                .map(|i| live_ids[((i as f64) * step) as usize % live_ids.len()])
                .collect()
        };

        let mut codebooks = vec![0.0f32; m_sub * k_cent * sub_dim];
        let mut codes = vec![0u8; n * m_sub];

        if train_ids.is_empty() {
            return Self {
                dim,
                m_sub,
                sub_dim,
                k_cent,
                codebooks,
                codes,
            };
        }

        for m in 0..m_sub {
            let d_off = m * sub_dim;
            let cb_base = m * k_cent * sub_dim;

            // Initialize centroids deterministically by strided sampling from training vectors.
            for c in 0..k_cent {
                let src_id =
                    train_ids[(c * 13 + rng.gen_range_usize(train_ids.len())) % train_ids.len()];
                let sv = &hnsw.vector(src_id)[d_off..d_off + sub_dim];
                codebooks[cb_base + c * sub_dim..cb_base + (c + 1) * sub_dim].copy_from_slice(sv);
            }

            let mut sums = vec![0.0f32; k_cent * sub_dim];
            let mut counts = vec![0usize; k_cent];

            for _ in 0..iters.max(1) {
                sums.fill(0.0);
                counts.fill(0);
                for &tid in &train_ids {
                    let sv = &hnsw.vector(tid)[d_off..d_off + sub_dim];
                    let best_c = nearest_centroid(
                        sv,
                        &codebooks[cb_base..cb_base + k_cent * sub_dim],
                        k_cent,
                        sub_dim,
                    );
                    counts[best_c] += 1;
                    let s_off = best_c * sub_dim;
                    for d in 0..sub_dim {
                        sums[s_off + d] += sv[d];
                    }
                }
                for (c, &cnt) in counts.iter().enumerate() {
                    if cnt > 0 {
                        let inv = 1.0 / cnt as f32;
                        let c_off = cb_base + c * sub_dim;
                        let s_off = c * sub_dim;
                        for d in 0..sub_dim {
                            codebooks[c_off + d] = sums[s_off + d] * inv;
                        }
                    }
                }
            }

            // Encode all vectors against finalized subspace codebook.
            let cb = &codebooks[cb_base..cb_base + k_cent * sub_dim];
            for id in 0..n {
                let sv = &hnsw.vector(id)[d_off..d_off + sub_dim];
                codes[id * m_sub + m] = nearest_centroid(sv, cb, k_cent, sub_dim) as u8;
            }
        }

        Self {
            dim,
            m_sub,
            sub_dim,
            k_cent,
            codebooks,
            codes,
        }
    }

    pub fn memory_bytes(&self) -> usize {
        // Quantized vector payload codes (codebook overhead is shared & negligible at scale).
        self.codes.len()
    }

    pub fn total_bytes_with_codebooks(&self) -> usize {
        self.codes.len() + self.codebooks.len() * 4
    }

    /// Precomputes the M x K Asymmetric Distance Computation (ADC) lookup table for query.
    #[inline]
    pub fn build_adc_table(&self, query: &[f32]) -> Vec<f32> {
        let mut lut = vec![0.0f32; self.m_sub * self.k_cent];
        for m in 0..self.m_sub {
            let qsub = &query[m * self.sub_dim..(m + 1) * self.sub_dim];
            let cb_base = m * self.k_cent * self.sub_dim;
            let lut_base = m * self.k_cent;
            for c in 0..self.k_cent {
                let cent =
                    &self.codebooks[cb_base + c * self.sub_dim..cb_base + (c + 1) * self.sub_dim];
                let mut sq = 0.0f32;
                for d in 0..self.sub_dim {
                    let diff = qsub[d] - cent[d];
                    sq += diff * diff;
                }
                lut[lut_base + c] = sq;
            }
        }
        lut
    }

    #[inline]
    pub fn adc_dist(&self, lut: &[f32], id: usize) -> f32 {
        let base = id * self.m_sub;
        let mut sum = 0.0f32;
        for m in 0..self.m_sub {
            sum += lut[m * self.k_cent + (self.codes[base + m] as usize)];
        }
        sum
    }

    /// ADC scan using precomputed LUT, followed by exact FP32 top-`rescore_k` re-ranking.
    pub fn search_rescored(
        &self,
        hnsw: &HnswIndex,
        query: &[f32],
        k: usize,
        rescore_k: usize,
    ) -> Vec<(usize, f32)> {
        let lut = self.build_adc_table(query);
        let n = hnsw.len();
        let mut cands = Vec::with_capacity(n);
        for (id, &del) in hnsw.deleted.iter().enumerate().take(n) {
            if del {
                continue;
            }
            cands.push(OrdDist {
                dist: self.adc_dist(&lut, id),
                id,
            });
        }
        let rk = rescore_k.max(k).min(cands.len());
        if rk < cands.len() {
            cands.select_nth_unstable(rk);
            cands.truncate(rk);
        }
        for item in &mut cands {
            item.dist = hnsw.distance(query, hnsw.vector(item.id));
        }
        cands.sort();
        cands.truncate(k);
        cands.into_iter().map(|o| (o.id, o.dist)).collect()
    }
}

#[inline]
fn nearest_centroid(subvec: &[f32], cb: &[f32], k_cent: usize, sub_dim: usize) -> usize {
    let mut best_c = 0usize;
    let mut best_d = f32::INFINITY;
    for c in 0..k_cent {
        let cent = &cb[c * sub_dim..(c + 1) * sub_dim];
        let mut sq = 0.0f32;
        for d in 0..sub_dim {
            let diff = subvec[d] - cent[d];
            sq += diff * diff;
        }
        if sq < best_d {
            best_d = sq;
            best_c = c;
        }
    }
    best_c
}
