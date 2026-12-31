# HNSW Hybrid Engine

A **zero-dependency pure-Rust** (`std` only, **877 KB** release binary) hybrid vector & lexical retrieval engine combining **HNSW** (Malkov & Yashunin 2018, **Algorithm 4 diversity heuristic**), **Scalar Quantization (`SQ8` 4×)**, **Binary Quantization (`BQ` 1-bit `POPCNT` 32×)**, **Okapi BM25**, **Reciprocal Rank Fusion (`RRF`)** & **Distribution-Based Score Fusion (`DBSF`, `μ±3σ`)**, adaptive selective metadata pre-filtering, **crash-safe append-only `CRC32C` WAL**, online **tombstone compaction**, atomic **CRC32C binary snapshots**, and a **React 19 / TypeScript / Tailwind** frontier console.

Compares sparse lexical (`BM25`), dense semantic (`HNSW`), rank-based (`RRF`), and magnitude-preserving (`DBSF`) fusion side by side — proving why hybrid fusion rescues exact ticket/error identifiers (`ERR-4091-ZK`, `INC-8824-LSM`, `CVE-2026-9104`) that dense embeddings blur while preserving paraphrase recall that BM25 misses.

**[Open Live Demo →](https://hnsw-hybrid-engine.onrender.com)**

![HNSW Hybrid Engine v2.0.0 search arena comparing Okapi BM25, HNSW Vector, and DBSF Hybrid results side by side for ERR-4091-ZK with rescued badge, DBSF/RRF toggle, adaptive filter telemetry, and latency in microseconds](docs/screenshots/console.png)

## Architecture

```mermaid
flowchart TD
    Caller["Client / API Request"] --> HTTP["Zero-Dep HTTP/1.1 Keep-Alive Server (std::net)"]
    HTTP --> Guard["Constant-Time Admin Key · CORS · 1 MiB Body Bound"]
    Guard --> Filter["Adaptive Selectivity Router (<5% → Exact Pre-Filter)"]
    Filter --> HNSW["HNSW Multi-Layer Graph · Algorithm 4 Diversity Heuristic"]
    Filter --> BM25["Okapi BM25 Inverted Index · Compound-ID Tokenizer"]
    HNSW --> Fusion["DBSF (μ±3σ) & RRF (k=60) Hybrid Fusion"]
    BM25 --> Fusion
    HNSW --> Quant["Quantization Lab · SQ8 (4×) & BQ POPCNT (32×) + FP32 Rescore"]
    HNSW --> Oracle["Exact Brute-Force Oracle (Recall@10 vs QPS Frontier)"]
    HNSW --> WAL["Crash-Safe CRC32C WAL · Tombstone Compaction · Snapshots"]
    HTTP --> Metrics["Prometheus /metrics · 4-Way 12-Query IR Eval Scorecard"]
    HTTP --> UI["React 19 Console · Arena · Traversal · Frontier · Quant · Evals"]
```

## Console Walkthrough

| Vector Quantization Lab (`FP32` vs `SQ8 4×` vs `BQ 32×`) | 4-Way IR Eval Scorecard (`BM25` vs `Vec` vs `RRF` vs `DBSF`) |
| :---: | :---: |
| ![Live vector quantization benchmark showing FP32 400 KB 100% Recall, SQ8 100.5 KB 100% Recall at 2.4x higher QPS, and BQ 1-bit POPCNT 12.8 KB 31.4x compression at 84% Recall and 91,001 QPS](docs/screenshots/quant.png) | ![4-way 12-query information retrieval benchmark showing BM25 MRR 0.667, Vector MRR 0.833, RRF MRR 0.917, and DBSF MRR 0.958 with Recall@10 97.5%](docs/screenshots/evals.png) |

| Multi-Layer HNSW Greedy Traversal Trace | Recall@10 vs QPS Pareto Frontier (Log Scale) |
| :---: | :---: |
| ![SVG multi-layer HNSW graph descent showing Layer 2 entry point jumping down to Layer 1 and Layer 0 base nodes with hop count and distance evaluations saved](docs/screenshots/traversal.png) | ![Interactive SVG log-scale Pareto frontier curve sweeping ef_search from 8 to 256 against an exact brute-force oracle with QPS, p50/p95/p99 latency, and distance evaluations saved](docs/screenshots/frontier.png) |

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

## Live TCP Loadtest & 4-Way IR Eval (`hnsw-loadtest`)

Measured locally on Apple M3 (`darwin/arm64`, Rust `1.101.0` `--release`, `1,600` docs × `64`-dim, `M=16`, `0` errors across all requests):

| Scenario (Live TCP, 1,600 docs × 64-dim) | Concurrency | Requests | RPS | p50 (ms) | p95 (ms) | p99 (ms) | Errors |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `GET /healthz` | `c=16` | `n=400` | **`18,872`** | `0.74` | `1.13` | `1.43` | `0` |
| Hybrid DBSF Search (unfiltered) | `c=16` | `n=400` | **`19,111`** | `0.81` | `1.13` | `1.23` | `0` |
| Hybrid DBSF Search (tenant pre-filter) | `c=16` | `n=400` | **`30,718`** | `0.50` | `0.69` | `0.75` | `0` |
| `GET /api/v1/evals` (4-way IR suite) | `c=8` | `n=120` | **`3,386`** | `1.92` | `3.54` | `3.79` | `0` |
| `GET /api/v1/quant-compare` (FP32/SQ8/BQ) | `c=4` | `n=40` | **`668`** | `5.89` | `6.24` | `6.32` | `0` |
| `GET /api/v1/frontier` (`ef=8..256` median) | `c=4` | `n=20` | **`86`** | `46.27` | `47.24` | `47.24` | `0` |

**12-Query IR Benchmark (4 exact-ID + 4 semantic + 4 mixed queries):**
- **Okapi BM25 Only:** `MRR@10 = 0.667` · `Recall@10 = 59.2%`
- **HNSW Vector Only:** `MRR@10 = 0.833` · `Recall@10 = 83.3%`
- **RRF Hybrid (`k=60`, `α=0.5`):** `MRR@10 = 0.917` · `Recall@10 = 87.5%`
- **DBSF Hybrid (`μ±3σ`, `α=0.5`):** **`MRR@10 = 0.958` · `nDCG@10 = 0.971` · `Recall@10 = 97.5%`**

## Production Artifacts & Engineering Decisions

- **Architecture Decision Records:** [docs/ARCHITECTURE_DECISIONS.md](docs/ARCHITECTURE_DECISIONS.md) (9 ADRs covering zero-dep Rust, Algorithm 4 heuristic, RRF, `<5%` pre-filter fallback, tombstones + exact oracle, CRC32C binary snapshots, `SQ8`/`BQ` quantization + FP32 re-score, `DBSF` vs `RRF` + sub-token hygiene, and crash-safe WAL + compaction).
- **OpenAPI 3.1 Spec:** [api/openapi.yaml](api/openapi.yaml) documenting health, metrics, `search` (`dbsf`/`rrf`), documents, `quant-compare`, `compact`, `frontier`, `evals`, and `snapshot` endpoints.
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
