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
