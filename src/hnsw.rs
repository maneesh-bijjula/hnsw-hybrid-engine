//! Clean-room HNSW (Malkov & Yashunin 2018) with Algorithm 4 diversity heuristic,
//! soft-delete tombstones, exact brute-force oracle, and per-query traversal traces.

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashSet};

use crate::rng::Rng;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Metric {
    Cosine,
    L2,
    Dot,
}

impl Metric {
    pub fn as_str(&self) -> &'static str {
        match self {
            Metric::Cosine => "cosine",
            Metric::L2 => "l2",
            Metric::Dot => "dot",
        }
    }

    pub fn parse(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "l2" | "euclidean" => Metric::L2,
            "dot" | "ip" => Metric::Dot,
            _ => Metric::Cosine,
        }
    }

    pub fn code(&self) -> u8 {
        match self {
            Metric::Cosine => 0,
            Metric::L2 => 1,
            Metric::Dot => 2,
        }
    }

    pub fn from_code(c: u8) -> Self {
        match c {
            1 => Metric::L2,
            2 => Metric::Dot,
            _ => Metric::Cosine,
        }
    }
}

#[derive(Clone, Debug)]
pub struct HnswConfig {
    pub dim: usize,
    pub m: usize,
    pub m_max0: usize,
    pub ef_construction: usize,
    pub metric: Metric,
    pub seed: u64,
}

impl HnswConfig {
    pub fn new(dim: usize, m: usize, ef_construction: usize, metric: Metric, seed: u64) -> Self {
        let m = m.max(4);
        Self {
            dim,
            m,
            m_max0: m * 2,
            ef_construction: ef_construction.max(m * 2),
            metric,
            seed,
        }
    }
}

#[derive(Clone, Debug)]
pub struct TraceStep {
    pub layer: usize,
    pub node_id: usize,
    pub distance: f32,
}

#[derive(Clone, Debug)]
pub struct SearchTrace {
    pub entry_point: Option<usize>,
    pub max_layer: usize,
    pub hops: usize,
    pub distance_computations: usize,
    pub layers_visited: usize,
    pub path: Vec<TraceStep>,
}

#[derive(Clone, Debug)]
pub struct SearchResult {
    pub hits: Vec<(usize, f32)>,
    pub trace: SearchTrace,
}

#[derive(Clone, Copy)]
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

#[derive(Clone, Copy)]
struct RevOrdDist(OrdDist);

impl PartialEq for RevOrdDist {
    fn eq(&self, other: &Self) -> bool {
        self.0 == other.0
    }
}
impl Eq for RevOrdDist {}
impl Ord for RevOrdDist {
    fn cmp(&self, other: &Self) -> Ordering {
        other.0.cmp(&self.0)
    }
}
impl PartialOrd for RevOrdDist {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

#[derive(Clone, Debug)]
pub struct HnswIndex {
    pub config: HnswConfig,
    level_mult: f64,
    rng: Rng,
    /// Flat row-major storage: vector i lives at [i*dim .. (i+1)*dim].
    pub vectors: Vec<f32>,
    /// Per-node level and adjacency lists: neighbors[id][layer].
    pub levels: Vec<usize>,
    pub neighbors: Vec<Vec<Vec<usize>>>,
    pub deleted: Vec<bool>,
    pub entry_point: Option<usize>,
    pub max_layer: usize,
    live_count: usize,
}

impl HnswIndex {
    pub fn new(config: HnswConfig) -> Self {
        let level_mult = 1.0 / (config.m as f64).ln();
        let rng = Rng::from_seed(config.seed);
        Self {
            config,
            level_mult,
            rng,
            vectors: Vec::new(),
            levels: Vec::new(),
            neighbors: Vec::new(),
            deleted: Vec::new(),
            entry_point: None,
            max_layer: 0,
            live_count: 0,
        }
    }

    pub fn from_raw(
        config: HnswConfig,
        vectors: Vec<f32>,
        levels: Vec<usize>,
        neighbors: Vec<Vec<Vec<usize>>>,
        deleted: Vec<bool>,
        entry_point: Option<usize>,
        max_layer: usize,
    ) -> Self {
        let level_mult = 1.0 / (config.m as f64).ln();
        let live_count = deleted.iter().filter(|&&d| !d).count();
        Self {
            rng: Rng::from_seed(config.seed.wrapping_add(levels.len() as u64)),
            config,
            level_mult,
            vectors,
            levels,
            neighbors,
            deleted,
            entry_point,
            max_layer,
            live_count,
        }
    }

    pub fn len(&self) -> usize {
        self.levels.len()
    }

    pub fn is_empty(&self) -> bool {
        self.levels.is_empty()
    }

    pub fn live_count(&self) -> usize {
        self.live_count
    }

    pub fn tombstones(&self) -> usize {
        self.levels.len().saturating_sub(self.live_count)
    }

    pub fn vector(&self, id: usize) -> &[f32] {
        let d = self.config.dim;
        &self.vectors[id * d..(id + 1) * d]
    }

    pub fn layer_counts(&self) -> Vec<usize> {
        let mut counts = vec![0usize; self.max_layer + 1];
        for (i, &lvl) in self.levels.iter().enumerate() {
            if !self.deleted[i] {
                for cnt in counts.iter_mut().take(lvl.min(self.max_layer) + 1) {
                    *cnt += 1;
                }
            }
        }
        counts
    }

    pub fn edge_count(&self) -> usize {
        self.neighbors
            .iter()
            .flat_map(|layers| layers.iter())
            .map(|adj| adj.len())
            .sum()
    }

    pub fn memory_bytes_approx(&self) -> usize {
        self.vectors.len() * 4
            + self.edge_count() * std::mem::size_of::<usize>()
            + self.deleted.len()
    }

    #[inline]
    pub fn distance(&self, a: &[f32], b: &[f32]) -> f32 {
        distance_kernel(a, b, self.config.metric)
    }

    fn random_level(&mut self) -> usize {
        let u = self.rng.next_f64_pos();
        ((-u.ln()) * self.level_mult).floor() as usize
    }

    /// Inserts a vector and returns its internal node ID.
    pub fn insert(&mut self, vec: &[f32]) -> Result<usize, String> {
        if vec.len() != self.config.dim {
            return Err(format!(
                "vector dimension mismatch: expected {}, got {}",
                self.config.dim,
                vec.len()
            ));
        }
        if vec.iter().any(|x| !x.is_finite()) {
            return Err("vector contains non-finite value".to_string());
        }

        let id = self.levels.len();
        let level = self.random_level().min(12);

        if matches!(self.config.metric, Metric::Cosine) {
            let norm = l2_norm(vec);
            if norm > 1e-12 {
                let inv = 1.0 / norm;
                self.vectors.extend(vec.iter().map(|v| v * inv));
            } else {
                self.vectors.extend_from_slice(vec);
            }
        } else {
            self.vectors.extend_from_slice(vec);
        }

        self.levels.push(level);
        self.neighbors.push(vec![Vec::new(); level + 1]);
        self.deleted.push(false);
        self.live_count += 1;

        let Some(mut curr_obj) = self.entry_point else {
            self.entry_point = Some(id);
            self.max_layer = level;
            return Ok(id);
        };

        let dim = self.config.dim;
        let query = self.vectors[id * dim..(id + 1) * dim].to_vec();
        let mut curr_dist = self.distance(&query, self.vector(curr_obj));
        let top_layer = self.max_layer;

        // Phase 1: greedy descent on upper layers down to level + 1.
        if top_layer > level {
            for lc in ((level + 1)..=top_layer).rev() {
                let mut changed = true;
                while changed {
                    changed = false;
                    if lc < self.neighbors[curr_obj].len() {
                        for &nb in &self.neighbors[curr_obj][lc] {
                            let d = self.distance(&query, self.vector(nb));
                            if d < curr_dist {
                                curr_dist = d;
                                curr_obj = nb;
                                changed = true;
                            }
                        }
                    }
                }
            }
        }

        // Phase 2: beam search + Algorithm 4 diversity-heuristic linking on [0..=min(level, top_layer)].
        let start_lc = level.min(top_layer);
        for lc in (0..=start_lc).rev() {
            let ef = self.config.ef_construction;
            let (candidates, _) = self.search_layer_raw(&query, curr_obj, ef, lc, false);
            let m_max = if lc == 0 {
                self.config.m_max0
            } else {
                self.config.m
            };
            let selected = self.select_neighbors_heuristic(&query, &candidates, m_max);
            self.neighbors[id][lc] = selected.clone();

            for nb in selected {
                if lc >= self.neighbors[nb].len() {
                    continue;
                }
                if !self.neighbors[nb][lc].contains(&id) {
                    self.neighbors[nb][lc].push(id);
                }
                if self.neighbors[nb][lc].len() > m_max {
                    let nb_vec = self.vector(nb).to_vec();
                    let mut nb_cands: Vec<OrdDist> = self.neighbors[nb][lc]
                        .iter()
                        .map(|&other| OrdDist {
                            dist: self.distance(&nb_vec, self.vector(other)),
                            id: other,
                        })
                        .collect();
                    nb_cands.sort();
                    let pruned = self.select_neighbors_heuristic(&nb_vec, &nb_cands, m_max);
                    self.neighbors[nb][lc] = pruned;
                }
            }
            if let Some(best) = candidates.first() {
                curr_obj = best.id;
            }
        }

        if level > self.max_layer {
            self.max_layer = level;
            self.entry_point = Some(id);
        }
        Ok(id)
    }

    /// Soft-deletes a vector via tombstone flag (keeps graph navigable for concurrent/historical paths).
    pub fn mark_deleted(&mut self, id: usize) -> bool {
        if id < self.deleted.len() && !self.deleted[id] {
            self.deleted[id] = true;
            self.live_count = self.live_count.saturating_sub(1);
            true
        } else {
            false
        }
    }

    /// Algorithm 4 (Malkov & Yashunin 2018): keeps diverse neighbors closer to q than to
    /// any already-selected neighbor, preventing graph fragmentation across dense clusters.
    fn select_neighbors_heuristic(
        &self,
        _query: &[f32],
        candidates: &[OrdDist],
        m: usize,
    ) -> Vec<usize> {
        let mut selected: Vec<usize> = Vec::with_capacity(m);
        let mut discarded: Vec<OrdDist> = Vec::new();

        for &cand in candidates {
            if selected.len() >= m {
                break;
            }
            let cand_vec = self.vector(cand.id);
            let mut good = true;
            for &sel_id in &selected {
                let d_to_sel = self.distance(cand_vec, self.vector(sel_id));
                if d_to_sel < cand.dist {
                    good = false;
                    break;
                }
            }
            if good {
                selected.push(cand.id);
            } else {
                discarded.push(cand);
            }
        }

        // Backfill remaining slots with closest discarded neighbors (keepPrunedConnections = true).
        for cand in discarded {
            if selected.len() >= m {
                break;
            }
            selected.push(cand.id);
        }
        selected
    }

    fn normalize_query(&self, raw: &[f32]) -> Result<Vec<f32>, String> {
        if raw.len() != self.config.dim {
            return Err(format!(
                "query dim mismatch: expected {}, got {}",
                self.config.dim,
                raw.len()
            ));
        }
        if matches!(self.config.metric, Metric::Cosine) {
            let norm = l2_norm(raw);
            if norm > 1e-12 {
                let inv = 1.0 / norm;
                return Ok(raw.iter().map(|v| v * inv).collect());
            }
        }
        Ok(raw.to_vec())
    }

    fn search_layer_raw(
        &self,
        query: &[f32],
        entry: usize,
        ef: usize,
        layer: usize,
        record_dist_count: bool,
    ) -> (Vec<OrdDist>, usize) {
        let mut visited: HashSet<usize> = HashSet::with_capacity(ef * 2 + 16);
        let mut candidates: BinaryHeap<RevOrdDist> = BinaryHeap::new();
        let mut results: BinaryHeap<OrdDist> = BinaryHeap::new();

        let d0 = self.distance(query, self.vector(entry));
        let mut dist_evals = if record_dist_count { 1 } else { 0 };
        let start = OrdDist {
            dist: d0,
            id: entry,
        };
        visited.insert(entry);
        candidates.push(RevOrdDist(start));
        results.push(start);

        while let Some(RevOrdDist(curr)) = candidates.pop() {
            let worst_dist = results.peek().map(|x| x.dist).unwrap_or(f32::INFINITY);
            if curr.dist > worst_dist && results.len() >= ef {
                break;
            }
            if layer >= self.neighbors[curr.id].len() {
                continue;
            }
            for &nb in &self.neighbors[curr.id][layer] {
                if !visited.insert(nb) {
                    continue;
                }
                let d = self.distance(query, self.vector(nb));
                dist_evals += 1;
                let worst = results.peek().map(|x| x.dist).unwrap_or(f32::INFINITY);
                if d < worst || results.len() < ef {
                    let item = OrdDist { dist: d, id: nb };
                    candidates.push(RevOrdDist(item));
                    results.push(item);
                    if results.len() > ef {
                        results.pop();
                    }
                }
            }
        }

        let mut sorted: Vec<OrdDist> = results.into_vec();
        sorted.sort();
        (sorted, dist_evals)
    }

    pub fn search(
        &self,
        raw_query: &[f32],
        k: usize,
        ef_search: usize,
    ) -> Result<SearchResult, String> {
        self.search_filtered(raw_query, k, ef_search, |_| true, false)
    }

    pub fn search_filtered<F>(
        &self,
        raw_query: &[f32],
        k: usize,
        ef_search: usize,
        mut filter: F,
        capture_trace: bool,
    ) -> Result<SearchResult, String>
    where
        F: FnMut(usize) -> bool,
    {
        let query = self.normalize_query(raw_query)?;
        let Some(mut curr_obj) = self.entry_point else {
            return Ok(SearchResult {
                hits: Vec::new(),
                trace: SearchTrace {
                    entry_point: None,
                    max_layer: 0,
                    hops: 0,
                    distance_computations: 0,
                    layers_visited: 0,
                    path: Vec::new(),
                },
            });
        };

        let mut curr_dist = self.distance(&query, self.vector(curr_obj));
        let mut dist_evals = 1usize;
        let mut hops = 0usize;
        let mut layers_visited = 0usize;
        let mut path = Vec::new();
        let entry_point = curr_obj;

        if capture_trace {
            path.push(TraceStep {
                layer: self.max_layer,
                node_id: curr_obj,
                distance: curr_dist,
            });
        }

        for lc in (1..=self.max_layer).rev() {
            layers_visited += 1;
            let mut changed = true;
            while changed {
                changed = false;
                if lc < self.neighbors[curr_obj].len() {
                    for &nb in &self.neighbors[curr_obj][lc] {
                        let d = self.distance(&query, self.vector(nb));
                        dist_evals += 1;
                        if d < curr_dist {
                            curr_dist = d;
                            curr_obj = nb;
                            hops += 1;
                            changed = true;
                            if capture_trace && path.len() < 48 {
                                path.push(TraceStep {
                                    layer: lc,
                                    node_id: nb,
                                    distance: d,
                                });
                            }
                        }
                    }
                }
            }
        }

        layers_visited += 1;
        let ef = ef_search.max(k).max(8);
        let (layer0, l0_evals) = self.search_layer_raw(&query, curr_obj, ef, 0, true);
        dist_evals += l0_evals;

        let mut hits = Vec::with_capacity(k);
        for item in layer0 {
            if !self.deleted[item.id] && filter(item.id) {
                if capture_trace && path.len() < 64 {
                    path.push(TraceStep {
                        layer: 0,
                        node_id: item.id,
                        distance: item.dist,
                    });
                }
                hits.push((item.id, item.dist));
                if hits.len() >= k {
                    break;
                }
            }
        }

        Ok(SearchResult {
            hits,
            trace: SearchTrace {
                entry_point: Some(entry_point),
                max_layer: self.max_layer,
                hops,
                distance_computations: dist_evals,
                layers_visited,
                path,
            },
        })
    }

    /// Ground-truth brute-force oracle for exact Recall@K calculation and selective pre-filtering.
    pub fn exact_search<F>(
        &self,
        raw_query: &[f32],
        k: usize,
        mut filter: F,
    ) -> Result<Vec<(usize, f32)>, String>
    where
        F: FnMut(usize) -> bool,
    {
        let query = self.normalize_query(raw_query)?;
        let mut all: Vec<OrdDist> = Vec::with_capacity(self.live_count);
        for id in 0..self.levels.len() {
            if self.deleted[id] || !filter(id) {
                continue;
            }
            all.push(OrdDist {
                dist: self.distance(&query, self.vector(id)),
                id,
            });
        }
        all.sort();
        all.truncate(k);
        Ok(all.into_iter().map(|o| (o.id, o.dist)).collect())
    }
}

#[inline]
pub fn l2_norm(v: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for &x in v {
        sum += x * x;
    }
    sum.sqrt()
}

/// 8-wide unrolled distance kernel friendly to LLVM auto-vectorization (NEON / AVX2).
#[inline]
pub fn distance_kernel(a: &[f32], b: &[f32], metric: Metric) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let n = a.len();
    match metric {
        Metric::Cosine | Metric::Dot => {
            let mut s0 = 0.0f32;
            let mut s1 = 0.0f32;
            let mut s2 = 0.0f32;
            let mut s3 = 0.0f32;
            let chunks = n / 8;
            for c in 0..chunks {
                let i = c * 8;
                s0 += a[i] * b[i] + a[i + 4] * b[i + 4];
                s1 += a[i + 1] * b[i + 1] + a[i + 5] * b[i + 5];
                s2 += a[i + 2] * b[i + 2] + a[i + 6] * b[i + 6];
                s3 += a[i + 3] * b[i + 3] + a[i + 7] * b[i + 7];
            }
            let mut dot = (s0 + s1) + (s2 + s3);
            for i in (chunks * 8)..n {
                dot += a[i] * b[i];
            }
            1.0 - dot
        }
        Metric::L2 => {
            let mut s0 = 0.0f32;
            let mut s1 = 0.0f32;
            let mut s2 = 0.0f32;
            let mut s3 = 0.0f32;
            let chunks = n / 8;
            for c in 0..chunks {
                let i = c * 8;
                let d0 = a[i] - b[i];
                let d1 = a[i + 1] - b[i + 1];
                let d2 = a[i + 2] - b[i + 2];
                let d3 = a[i + 3] - b[i + 3];
                let d4 = a[i + 4] - b[i + 4];
                let d5 = a[i + 5] - b[i + 5];
                let d6 = a[i + 6] - b[i + 6];
                let d7 = a[i + 7] - b[i + 7];
                s0 += d0 * d0 + d4 * d4;
                s1 += d1 * d1 + d5 * d5;
                s2 += d2 * d2 + d6 * d6;
                s3 += d3 * d3 + d7 * d7;
            }
            let mut sum = (s0 + s1) + (s2 + s3);
            for i in (chunks * 8)..n {
                let d = a[i] - b[i];
                sum += d * d;
            }
            sum
        }
    }
}
