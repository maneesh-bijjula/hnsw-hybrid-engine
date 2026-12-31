# HNSW Hybrid Engine

A **zero-dependency pure-Rust** (`std` only, **1.0 MB** server / **534 KB** CLI) 3-stage hybrid vector & lexical retrieval engine combining **HNSW** (Malkov & Yashunin 2018, **Algorithm 4 diversity heuristic**), **4-shard parallel scatter-gather** (`std::thread::scope`), **4-way vector quantization** (`FP32` / `SQ8 4×` / **`PQ8×256 ADC 32×`** / `BQ POPCNT 31.4×`), **Okapi BM25**, **DBSF & RRF fusion**, a **Stage-3 proximity/field re-ranker**, **Rank-Attribution `Explain` + counterfactual `α` solver**, pure-Rust **2D PCA cluster map**, **empirical SLA Auto-Tuner**, **crash-safe `CRC32C` WAL**, online **tombstone compaction**, and a **React 19 / TypeScript / Tailwind** console.

**[Open Live Demo →](https://hnsw-hybrid-engine.onrender.com)**

![HNSW Hybrid Engine v3.0.0 search arena showing 4-shard parallel scatter-gather latency breakdown, Stage-3 re-rank signals, DBSF/RRF toggle, and Explain button for ERR-4091-ZK](docs/screenshots/console.png)

## Architecture

```mermaid
flowchart TD
    Caller["Client / API Request"] --> HTTP["Zero-Dep HTTP/1.1 Keep-Alive Server (std::net)"]
    HTTP --> Guard["Constant-Time Admin Key · CORS · 1 MiB Body Bound"]
    Guard --> Filter["Adaptive Selectivity Router (<5% → Exact Pre-Filter)"]
    Filter --> Shards["4-Shard Parallel Scatter-Gather (std::thread::scope)"]
    Shards --> HNSW["HNSW Multi-Layer Graph · Algorithm 4 Diversity Heuristic"]
    Shards --> BM25["Okapi BM25 Inverted Index · Compound-ID Tokenizer"]
    HNSW --> Fusion["Stage 2 · DBSF (μ±3σ) & RRF (k=60) Hybrid Fusion"]
    BM25 --> Fusion
    Fusion --> Rerank["Stage 3 · Code Anchor · Title 2.2× · Phrase Bigram Re-Ranker"]
    HNSW --> Quant["4-Way Quantization · FP32 · SQ8 (4×) · PQ8×256 ADC (32×) · BQ (31.4×)"]
    HNSW --> Labs["Explain + Counterfactual α · 2D PCA · SLA Auto-Tuner"]
    HNSW --> WAL["Crash-Safe CRC32C WAL · Tombstone Compaction · Snapshots"]
    HTTP --> UI["React 19 Console · 8 Interactive Views"]
```

## Console Walkthrough

| 4-Way Vector Quantization (`FP32` / `SQ8` / `PQ8×256` / `BQ`) | 2D PCA Semantic Neighborhood Map |
| :---: | :---: |
| ![4-way vector quantization benchmark comparing FP32 400 KB, SQ8 100.5 KB 100% Recall, PQ8x256 ADC 12.5 KB 32x smaller, and BQ POPCNT 12.8 KB](docs/screenshots/quant.png) | ![Pure-Rust 2-component power-iteration PCA scatter plot showing 8 semantic clusters, live query star, and top-10 retrieved neighbors connected by dashed rays](docs/screenshots/pca.png) |

| Empirical SLA Auto-Tuner (`target_recall` × `max_p95`) | 4-Way IR Eval Scorecard (`BM25` vs `Vec` vs `RRF` vs `DBSF`) |
| :---: | :---: |
| ![SLA Auto-Tuner solving for minimum-RAM quantization config meeting Recall@10 and p95 latency targets with copyable JSON and full candidate SLA table](docs/screenshots/autotune.png) | ![4-way 12-query information retrieval benchmark showing BM25 MRR 0.667, Vector MRR 0.833, RRF MRR 0.917, and DBSF MRR 0.958 with Recall@10 97.5%](docs/screenshots/evals.png) |

| Recall@10 vs QPS Pareto Frontier (Log Scale) | Multi-Layer HNSW Greedy Traversal Trace |
| :---: | :---: |
| ![Interactive SVG log-scale Pareto frontier curve sweeping ef_search from 8 to 256 against an exact brute-force oracle with QPS, p50/p95/p99 latency, and distance evaluations saved](docs/screenshots/frontier.png) | ![SVG multi-layer HNSW graph descent showing Layer 2 entry point jumping down to Layer 1 and Layer 0 base nodes with hop count and distance evaluations saved](docs/screenshots/traversal.png) |

| Corpus, WAL & Compaction Console |
| :---: |
| ![Document upsert/tombstone management alongside atomic CRC32C binary snapshot verification, Compact & Truncate WAL action, and Prometheus exposition](docs/screenshots/snapshot.png) |

## Key Engineering Highlights

- **Zero External Runtime Crates (`Cargo.toml`):** Pure Rust `std` implementation — custom HTTP/1.1 keep-alive server (`src/http.rs`), strict depth-bounded JSON parser/serializer (`src/json.rs`), Castagnoli CRC32C (`src/crc.rs`), and deterministic `xoshiro256**` PRNG (`src/rng.rs`). Compiles into a **`787 KB`** stripped-free release binary with zero third-party supply-chain CVEs.
- **HNSW Graph with Algorithm 4 Diversity Heuristic (`src/hnsw.rs`):** Implements `select_neighbors_heuristic` with `keepPrunedConnections = true` to preserve long-range inter-cluster bridges, **8-wide unrolled Cosine / Dot / L2 kernels**, soft-delete tombstones, an **exact brute-force oracle (`exact_search`)**, and per-query descent traces (`hops`, `distance_computations`, `path`).
- **Okapi BM25 Inverted Index (`src/bm25.rs`):** Preserves hyphenated identifiers (`ERR-4091-ZK`, `INC-8824-LSM`, `CVE-2026-9104`) as both atomic tokens and sub-tokens, caches document lengths and postings, and returns matched highlight terms.
- **Scalar (`SQ8`) & Binary (`BQ` POPCNT) Quantization (`src/quant.rs`):** Per-dimension affine `SQ8` (`4.0×` smaller, **`100.0%` Recall@10**, **`11,101 QPS`**) and mean-centered 1-bit `BQ` (`31.4×` smaller, hardware `count_ones()` Hamming scan + FP32 rescore, **`84.0%` Recall@10**, **`91,001 QPS`**).
- **DBSF & RRF Hybrid Fusion (`src/hybrid.rs`):** Supports both rank-based `RRF` (`k=60`) and magnitude-preserving Qdrant-style `DBSF` (`μ±3σ` normalization with single/tied-hit `1.0` handling) plus pure-digit sub-token hygiene in `src/bm25.rs` so `CVE-2026-9104` never loses to `year=2026` noise.
- **Crash-Safe Append-Only `CRC32C` WAL & Compaction (`src/wal.rs`, `POST /api/v1/compact`):** Frames every `UPSERT`/`DELETE` with `[len][op][payload][crc32c]` + `sync_data()`, cleanly truncates torn/corrupted tails on replay, rebuilds compact HNSW/BM25/SQ8/BQ indices dropping tombstones, saves an atomic snapshot, and truncates the WAL.
- **Adaptive Metadata Filtering (`src/engine.rs`):** Enforces `tenant_id`, `category`, and `min_year` filters with `< 5%` selectivity auto-switching to `exact_prefilter` (faster + 100% recall on narrow subsets) and zero cross-tenant leakage.
- **Atomic CRC32C Binary Snapshots (`src/persistence.rs`):** Versioned little-endian format written via `tmp → fsync → rename` with strict allocation sanity checks and Castagnoli CRC32C trailer verified against explicit 1-bit flip corruption tests.

- **Product Quantization (`PQ8×256` ADC, `src/pq.rs`):** Learns 8 subspaces × 256 centroids via deterministic Lloyd k-means (`u8` codes = `8` bytes/vec = **`32.0×` compression**), precomputes an `8×256` ADC lookup table per query, and re-scores top-80 candidates with FP32 (**`93.5%` Recall@10**, **`66,436 QPS`** — beating `BQ` by `+7.5%` Recall in *less* RAM).
- **4-Shard Parallel Scatter-Gather (`src/shard.rs`):** Zero-crate fan-out/fan-in using `std::thread::scope` across 4 lock-independent HNSW+BM25 shards, exposing per-shard latency (`shard_latencies_us`) and tail `skew_ratio`.
- **Stage-3 Proximity & Field Re-Ranker (`src/rerank.rs`):** Deterministic post-fusion re-ranker boosting `code_anchor`, title field matches (`2.2×`), and exact adjacent `phrase_bigram` proximity over top fused candidates.
- **Rank-Attribution `Explain`, 2D PCA & SLA Auto-Tuner (`src/explain.rs`, `src/autotune.rs`):** Computes per-term BM25 scores, topic-subspace dot contributions, counterfactual flip-to-#1 `α` sensitivity, power-iteration 2D PCA scatter coordinates, and minimum-RAM SLA-optimal `(quant, ef/rescore)` configurations.
- **Standalone CLI & Cross-Platform Release Binaries (`src/bin/cli.rs`, `.github/workflows/release.yml`):** `hnsw-cli` (`534 KB`) benchmarks arbitrary `--dim/--n/--m/--ef` corpora; tagged releases attach `.tar.gz` + `.sha256` binaries for `darwin-arm64` and `linux-x86_64`.

## Standalone CLI Benchmark (`hnsw-cli v3.0.0`, Apple M3 `--release`)

| Mode | Vector RAM | Compression | Recall@10 | Avg Latency (µs) | QPS |
| --- | ---: | ---: | ---: | ---: | ---: |
| `FP32` HNSW (`ef=64`) | `400.0 KB` | `1.0×` | **`99.8%`** | `53` | `18,836` |
| `SQ8` + FP32 Rescore (`40`) | `100.5 KB` | **`4.0×`** | **`100.0%`** | `41` | `24,247` |
| `PQ8×256` ADC + Rescore (`80`) | **`12.5 KB`** | **`32.0×`** | **`93.5%`** | **`15`** | **`66,436`** |
| `BQ` POPCNT + Rescore (`200`) | `12.8 KB` | `31.4×` | `86.0%` | **`11`** | **`94,600`** |

## Live TCP Loadtest & 4-Way IR Eval (`hnsw-loadtest`)

Measured locally on Apple M3 (`darwin/arm64`, Rust `1.101.0` `--release`, `1,600` docs × `64`-dim, `M=16`, `0` errors across all requests):

| Scenario (Live TCP, 1,600 docs × 64-dim) | Concurrency | Requests | RPS | p50 (ms) | p95 (ms) | p99 (ms) | Errors |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `GET /healthz` | `c=16` | `n=400` | **`19,525`** | `0.72` | `1.13` | `1.42` | `0` |
| Hybrid DBSF Search (unfiltered) | `c=16` | `n=400` | **`17,621`** | `0.86` | `1.27` | `1.48` | `0` |
| Hybrid DBSF Search (tenant pre-filter) | `c=16` | `n=400` | **`32,243`** | `0.48` | `0.65` | `0.72` | `0` |
| Hybrid DBSF 4-Shard + Stage-3 Re-Rank | `c=8` | `n=240` | **`11,853`** | `0.66` | `0.88` | `0.96` | `0` |
| `POST /api/v1/explain` (attribution + `α`) | `c=8` | `n=240` | **`10,585`** | `0.73` | `1.07` | `1.58` | `0` |
| `POST /api/v1/pca` (2D power-iteration) | `c=4` | `n=80` | **`4,529`** | `0.84` | `1.17` | `1.24` | `0` |
| `GET /api/v1/evals` (4-way IR suite) | `c=8` | `n=120` | **`3,379`** | `1.84` | `3.72` | `4.07` | `0` |
| `GET /api/v1/quant-compare` (4-way) | `c=4` | `n=40` | **`612`** | `6.36` | `7.09` | `7.69` | `0` |
| `GET /api/v1/frontier` (`ef=8..256` median) | `c=4` | `n=20` | **`87`** | `45.93` | `46.64` | `46.64` | `0` |

**12-Query IR Benchmark (4 exact-ID + 4 semantic + 4 mixed queries):**
- **Okapi BM25 Only:** `MRR@10 = 0.667` · `Recall@10 = 59.2%`
- **HNSW Vector Only:** `MRR@10 = 0.833` · `Recall@10 = 83.3%`
- **RRF Hybrid (`k=60`, `α=0.5`):** `MRR@10 = 0.917` · `Recall@10 = 87.5%`
- **DBSF Hybrid (`μ±3σ`, `α=0.5`):** **`MRR@10 = 0.958` · `nDCG@10 = 0.971` · `Recall@10 = 97.5%`**

## Production Artifacts & Engineering Decisions

- **Architecture Decision Records:** [docs/ARCHITECTURE_DECISIONS.md](docs/ARCHITECTURE_DECISIONS.md) (12 ADRs covering zero-dep Rust, Algorithm 4 heuristic, RRF, `<5%` pre-filter fallback, tombstones + exact oracle, CRC32C snapshots, `SQ8`/`BQ` quantization, `DBSF` vs `RRF`, crash-safe WAL + compaction, `PQ8×256` ADC, 4-shard scatter-gather + Stage-3 re-ranking, and `Explain`/PCA/SLA Auto-Tuner).
- **OpenAPI 3.1 Spec:** [api/openapi.yaml](api/openapi.yaml) documenting all 12 routes including `explain`, `autotune`, `pca`, 4-way `quant-compare`, and `compact`.
- **Observability:** [Grafana dashboard](deploy/observability/grafana-dashboard.json) and [Prometheus alerts](deploy/observability/prometheus-alerts.yml).
- **CI & Container Delivery:** GitHub Actions runs `cargo clippy --all-targets -- -D warnings`, `cargo test --release`, live TCP `hnsw-loadtest`, React typecheck/build, and multi-stage Alpine Docker publishing to **GHCR**.

## Run Locally

```bash
git clone https://github.com/maneesh-bijjula/hnsw-hybrid-engine.git
cd hnsw-hybrid-engine
cd web && npm install && npm run build && cd ..
cargo run --release --bin hnsw-server
```

Open http://localhost:8095 for the hybrid search console.

## Verification

```bash
cargo clippy --all-targets -- -D warnings
cargo test --release
cargo run --release --bin hnsw-loadtest
cd web && npm run typecheck && npm run build
```

## License

MIT — see [LICENSE](LICENSE).
