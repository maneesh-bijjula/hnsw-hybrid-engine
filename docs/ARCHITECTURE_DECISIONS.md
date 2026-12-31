# Architecture Decision Records (ADRs)

## ADR-001: Zero-Dependency Pure-Rust Core (`std` Only)
- **Decision:** Implement HNSW, Okapi BM25, RRF fusion, CRC32C, strict JSON parsing/serialization, deterministic PRNG (`xoshiro256**`), and the HTTP/1.1 keep-alive server with **zero external runtime crates**.
- **Why:** Eliminates supply-chain CVE surface (`cargo audit` clean), shrinks release binaries to ~1–2 MB, compiles cleanly from cold cache in seconds, and demonstrates genuine systems mastery over abstractions.

## ADR-002: HNSW Algorithm 4 Diversity Heuristic Over Naive Closest-K
- **Decision:** Implement `select_neighbors_heuristic` (Algorithm 4 from Malkov & Yashunin 2018) with `keepPrunedConnections = true` during graph insertion and pruning.
- **Why:** On clustered corpora (like multi-topic technical docs), naive closest-K linking traps every node inside its own cluster and disconnects long-range bridges; the diversity heuristic preserves cross-cluster reachability and high Recall@10 at low `ef_search`.

## ADR-003: Reciprocal Rank Fusion (RRF) Over Raw Score Blending
- **Decision:** Combine Okapi BM25 and HNSW dense rankings via rank-based RRF (`w_bm25 / (k + r_bm25) + w_vec / (k + r_vec)`, default `k = 60`, `α = 0.5`), breaking exact ties on BM25 score.
- **Why:** Cosine similarities (`[0, 1]`) and unbounded BM25 scores (`[0, ~25]`) sit on incompatible, query-dependent scales; RRF requires zero corpus-wide calibration while rescuing exact error/incident IDs (`ERR-4091-ZK`, `INC-8824-LSM`) that dense embeddings blur.

## ADR-004: Smart Adaptive Metadata Filtering (`<5%` Pre-Filter Fallback)
- **Decision:** Compute filter selectivity against live documents; when selectivity drops below `5%`, bypass HNSW traversal and run an exact brute-force scan restricted strictly to matching IDs (`exact_prefilter`), otherwise run filtered HNSW beam search with over-fetch.
- **Why:** Selective filters (`tenant_id + category + year`) degrade graph search because most neighbors are discarded, inflating hops while hurting recall. Exact scanning over `<5%` subsets is faster and guarantees 100% recall with zero cross-tenant leakage.

## ADR-005: Soft-Delete Tombstones & Exact Brute-Force Recall Oracle
- **Decision:** Mark deleted documents with tombstone flags across both HNSW and BM25 instead of mutating adjacency lists mid-flight, and ship `exact_search` inside the core library so every Recall@10 figure is measured live against ground truth.
- **Why:** Keeps graph navigation intact for concurrent readers and ensures frontier metrics are empirically verified rather than hardcoded estimates.

## ADR-006: Atomic Versioned Binary Snapshots with CRC32C Castagnoli Trailers
- **Decision:** Persist vectors, adjacency lists, and UTF-8 document records in a little-endian binary format protected by a CRC32C trailer, written via `tmp → fsync → rename` with strict length sanity bounds before allocation.
- **Why:** Protects against torn writes, silent bit rot (tested via explicit 1-bit flip rejection), and crafted length OOM attacks during snapshot reload.

## ADR-007: Scalar (`SQ8`) & Binary (`BQ` POPCNT) Quantization with FP32 Re-Scoring
- **Decision:** Maintain per-dimension min/max affine `SQ8` (`uint8`, `4×` RAM reduction) and mean-centered `BQ` (1-bit packed `u64` Hamming with hardware `POPCNT`, `32×` RAM reduction) alongside `FP32`. Both scan compressed codes first, then re-rank top-`R` candidates with exact `FP32` vectors (`R=40` for `SQ8`, `R=200` for `BQ`).
- **Why:** Real production vector databases trade memory bandwidth for recall via quantization + oversampled re-scoring. Empirical testing also surfaces honest information-theory limits: on 64-dim embeddings, `SQ8` preserves `>= 95%` Recall@10 while `BQ` needs larger oversampling (`R=200`) than on 768–1536d embeddings.

## ADR-008: Distribution-Based Score Fusion (`DBSF`) & Exact-ID Sub-Token Hygiene
- **Decision:** Add Qdrant-style `DBSF` (`(s - (μ - 3σ)) / 6σ` with single/tied-hit `1.0` normalization) alongside `RRF` (`k=60`), and stop emitting pure-digit sub-parts (like `"2026"` from `"CVE-2026-9104"`) in the BM25 tokenizer.
- **Why:** Live `v1.0.0` auditing caught `CVE-2026-9104` losing under pure RRF (`score=37.57` vs year-collision `1.58`) because rank-only fusion discards score magnitude. Combining sub-token hygiene with `DBSF` elevated 12-query `MRR@10` from `0.875` → **`0.958`** (`Recall@10 = 97.5%`).

## ADR-009: Crash-Safe Append-Only `CRC32C` WAL & Online Tombstone Compaction
- **Decision:** Frame every live `UPSERT` and `DELETE` mutation in an append-only WAL (`[len][op][payload][crc32c]`, `sync_data()`), replay cleanly on startup while discarding torn or corrupt tail bytes, and expose `POST /api/v1/compact` to rebuild compact HNSW/BM25/SQ8/BQ indices, write an atomic CRC32C snapshot, and truncate the WAL.
- **Why:** Keeps live mutations durable between snapshots without rewriting the full index on every write, and guarantees tombstone buildup never permanently degrades graph navigation.

## ADR-010: Product Quantization (`PQ8×256` ADC) Completing the 4-Way Frontier
- **Decision:** Partition 64-dim vectors into 8 subspaces × 256 learned centroids (`u8` codes = `8` bytes/vec, **`32.0×` compression**), precompute an `8×256` Asymmetric Distance Computation (`ADC`) LUT per query (`8` lookups + `7` adds/vector), and re-score top-80 candidates with FP32.
- **Why:** Benchmarks empirically prove why production systems adopt PQ over raw binary hashing at lower dimensions: in nearly identical RAM (`12.5 KB` vs `12.8 KB`), `PQ8×256` hits **`93.5%` Recall@10** vs `86.0%` for `BQ` POPCNT.

## ADR-011: 4-Shard Parallel Scatter-Gather (`std::thread::scope`) & Stage-3 Re-Ranking
- **Decision:** Partition documents across 4 independent HNSW+BM25 shards queried in parallel via zero-cost scoped threads (`shard_latencies_us` + `skew_ratio` reported per query), followed by an optional deterministic Stage-3 re-ranker (`code_anchor`, `title_match`, `phrase_bigram`).
- **Why:** Delivers realistic multi-stage RAG retrieval (`Recall → Fusion → Re-Rank`) and exposes real fan-out/fan-in tail-latency skew without adding async runtime dependencies.

## ADR-012: Rank-Attribution `Explain`, Power-Iteration 2D PCA & Empirical SLA Auto-Tuner
- **Decision:** Provide exact counterfactual `α` sensitivity (`POST /api/v1/explain`), 2-component covariance PCA (`POST /api/v1/pca`), and a live SLA solver (`POST /api/v1/autotune`) recommending the minimum-RAM `(quant, ef/rescore)` config meeting `(target_recall_pct, max_p95_us)`.
- **Why:** Operationalizing hybrid search requires explainable ranking failures, visual cluster sanity checks, and empirical SLA tuning rather than manual guesswork.
