# HNSW Hybrid Engine

A **zero-dependency pure-Rust** (`std` only, **787 KB** release binary) hybrid vector & lexical retrieval engine combining **HNSW** (Malkov & Yashunin 2018, **Algorithm 4 diversity heuristic**), **Okapi BM25**, **Reciprocal Rank Fusion (RRF)**, adaptive selective metadata pre-filtering, atomic **CRC32C binary snapshots**, and a **React 19 / TypeScript / Tailwind** frontier console.

Compares sparse lexical (`BM25`), dense semantic (`HNSW`), and fused (`RRF Hybrid`) rankings side by side — proving why hybrid fusion rescues exact ticket/error identifiers (`ERR-4091-ZK`, `INC-8824-LSM`, `CVE-2026-9104`) that dense embeddings blur while preserving paraphrase recall that BM25 misses.

**[Open Live Demo →](https://hnsw-hybrid-engine.onrender.com)**

![HNSW Hybrid Engine search arena comparing Okapi BM25, HNSW Vector, and RRF Hybrid results side by side for ERR-4091-ZK with rescued badge, adaptive filter telemetry, and latency in microseconds](docs/screenshots/console.png)

## Architecture

```mermaid
flowchart TD
    Caller["Client / API Request"] --> HTTP["Zero-Dep HTTP/1.1 Keep-Alive Server (std::net)"]
    HTTP --> Guard["Constant-Time Admin Key · CORS · 1 MiB Body Bound"]
    Guard --> Filter["Adaptive Selectivity Router (<5% → Exact Pre-Filter)"]
    Filter --> HNSW["HNSW Multi-Layer Graph · Algorithm 4 Diversity Heuristic"]
    Filter --> BM25["Okapi BM25 Inverted Index · Hyphenated ID Tokenizer"]
    HNSW --> RRF["Reciprocal Rank Fusion (k=60, tunable alpha)"]
    BM25 --> RRF
    HNSW --> Oracle["Exact Brute-Force Oracle (Recall@10 vs QPS Frontier)"]
    HNSW --> Snap["Atomic Binary Snapshot · fsync + Rename + CRC32C Trailer"]
    HTTP --> Metrics["Prometheus /metrics · 12-Query IR Eval Scorecard"]
    HTTP --> UI["React 19 Console · Arena · Traversal · Frontier · Evals"]
```

## Console Walkthrough

| Multi-Layer HNSW Greedy Traversal Trace | Recall@10 vs QPS Pareto Frontier |
| :---: | :---: |
| ![SVG multi-layer HNSW graph descent showing Layer 2 entry point jumping down to Layer 1 and Layer 0 base nodes with hop count and distance evaluations saved](docs/screenshots/traversal.png) | ![Interactive SVG Pareto frontier curve sweeping ef_search from 8 to 256 against an exact brute-force oracle with QPS, p50/p95/p99 latency, and distance evaluations saved](docs/screenshots/frontier.png) |

| 12-Query IR Eval Scorecard (`BM25` vs `Vector` vs `RRF`) | Live Corpus & CRC32C Binary Snapshot |
| :---: | :---: |
| ![12-query information retrieval benchmark comparing Okapi BM25, HNSW Vector, and RRF Hybrid on Recall@10, MRR@10, and nDCG@10 across exact-ID, semantic, and hybrid queries](docs/screenshots/evals.png) | ![Document upsert/tombstone management alongside atomic CRC32C binary snapshot save and reload verification plus Prometheus exposition](docs/screenshots/snapshot.png) |

## Key Engineering Highlights

- **Zero External Runtime Crates (`Cargo.toml`):** Pure Rust `std` implementation — custom HTTP/1.1 keep-alive server (`src/http.rs`), strict depth-bounded JSON parser/serializer (`src/json.rs`), Castagnoli CRC32C (`src/crc.rs`), and deterministic `xoshiro256**` PRNG (`src/rng.rs`). Compiles into a **`787 KB`** stripped-free release binary with zero third-party supply-chain CVEs.
- **HNSW Graph with Algorithm 4 Diversity Heuristic (`src/hnsw.rs`):** Implements `select_neighbors_heuristic` with `keepPrunedConnections = true` to preserve long-range inter-cluster bridges, **8-wide unrolled Cosine / Dot / L2 kernels**, soft-delete tombstones, an **exact brute-force oracle (`exact_search`)**, and per-query descent traces (`hops`, `distance_computations`, `path`).
- **Okapi BM25 Inverted Index (`src/bm25.rs`):** Preserves hyphenated identifiers (`ERR-4091-ZK`, `INC-8824-LSM`, `CVE-2026-9104`) as both atomic tokens and sub-tokens, caches document lengths and postings, and returns matched highlight terms.
- **Reciprocal Rank Fusion (`src/hybrid.rs`):** Rank-based RRF (`w_bm25 / (k + r_bm25) + w_vec / (k + r_vec)`, default `k = 60`, tunable `α`) with deterministic BM25 tie-breaking and `rescued_by_hybrid` promotion flags.
- **Adaptive Metadata Filtering (`src/engine.rs`):** Enforces `tenant_id`, `category`, and `min_year` filters with `< 5%` selectivity auto-switching to `exact_prefilter` (faster + 100% recall on narrow subsets) and zero cross-tenant leakage.
- **Atomic CRC32C Binary Snapshots (`src/persistence.rs`):** Versioned little-endian format written via `tmp → fsync → rename` with strict allocation sanity checks and Castagnoli CRC32C trailer verified against explicit 1-bit flip corruption tests.

## Live TCP Loadtest & 12-Query IR Eval (`hnsw-loadtest`)

Measured locally on Apple M3 (`darwin/arm64`, Rust `1.101.0` `--release`, `1,600` docs × `64`-dim, `M=16`, `0` errors across all requests):

| Scenario (Live TCP, 1,600 docs × 64-dim) | Concurrency | Requests | RPS | p50 (ms) | p95 (ms) | p99 (ms) | Errors |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `GET /healthz` | `c=16` | `n=400` | **`19,891`** | `0.77` | `1.00` | `1.25` | `0` |
| Hybrid RRF Search (unfiltered) | `c=16` | `n=400` | **`14,735`** | `1.06` | `1.41` | `1.62` | `0` |
| Hybrid RRF Search (tenant pre-filter) | `c=16` | `n=400` | **`19,708`** | `0.79` | `1.18` | `1.43` | `0` |
| `GET /api/v1/evals` (12-query IR suite) | `c=8` | `n=120` | **`3,001`** | `2.42` | `4.24` | `4.67` | `0` |
| `GET /api/v1/frontier` (`ef=8..256` sweep) | `c=4` | `n=40` | **`235`** | `16.90` | `17.45` | `17.52` | `0` |

**12-Query IR Benchmark (4 exact-ID + 4 semantic + 4 mixed queries):**
- **Okapi BM25 Only:** `MRR@10 = 0.667` · `Recall@10 = 59.2%`
- **HNSW Vector Only:** `MRR@10 = 0.833` · `Recall@10 = 83.3%`
- **RRF Hybrid (`k=60`, `α=0.5`):** **`MRR@10 = 0.875` · `Recall@10 = 87.5%`** (strictly outperforms both)

## Production Artifacts & Engineering Decisions

- **Architecture Decision Records:** [docs/ARCHITECTURE_DECISIONS.md](docs/ARCHITECTURE_DECISIONS.md) (6 ADRs covering zero-dep Rust, Algorithm 4 heuristic, RRF vs score blending, `<5%` pre-filter fallback, tombstones + exact oracle, and CRC32C binary snapshots).
- **OpenAPI 3.1 Spec:** [api/openapi.yaml](api/openapi.yaml) documenting health, metrics, search, documents, frontier, evals, and snapshot endpoints.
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
