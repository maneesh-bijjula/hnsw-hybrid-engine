//! Deterministic multi-tenant engineering corpus (1,600 docs x 64-dim embeddings),
//! lexical-semantic query encoder, and 12 ground-truth hybrid eval queries.

use crate::hnsw::l2_norm;
use crate::rng::Rng;

pub const DIM: usize = 64;
pub const SEED_DOCS: usize = 1600;

#[derive(Clone, Debug)]
pub struct Document {
    pub id: usize,
    pub external_id: String,
    pub title: String,
    pub body: String,
    pub tenant_id: String,
    pub category: String,
    pub year: u16,
    pub code_token: String,
}

#[derive(Clone, Debug)]
pub struct EvalQuerySpec {
    pub id: &'static str,
    pub kind: &'static str, // "lexical_id" | "semantic" | "hybrid"
    pub query: &'static str,
    pub tenant_id: Option<&'static str>,
    pub relevant_ids: Vec<usize>,
    pub rationale: &'static str,
}

pub struct TopicDef {
    pub category: &'static str,
    pub keywords: &'static [&'static str],
    pub title_templates: &'static [&'static str],
    pub body_templates: &'static [&'static str],
}

pub const TOPICS: &[TopicDef] = &[
    TopicDef {
        category: "consensus",
        keywords: &["raft", "leader", "election", "quorum", "term", "split-brain", "log", "heartbeat"],
        title_templates: &[
            "Raft leader election storm under asymmetric packet loss",
            "Pre-vote extension prevents disruptive quorum term bumps",
            "Log replication stall after follower snapshot transfer",
        ],
        body_templates: &[
            "Mitigated split-brain election loops by tuning randomized heartbeat jitter and enabling pre-vote quorum checks across three zones.",
            "Follower caught up via chunked InstallSnapshot RPC while preserving linearizable read-index leases during failover.",
        ],
    },
    TopicDef {
        category: "storage",
        keywords: &["lsm", "sstable", "compaction", "wal", "bloom", "memtable", "fsync", "write-amp"],
        title_templates: &[
            "LSM compaction stall caused by level-zero SSTable backlog",
            "Bloom filter false-positive spike on cold point lookups",
            "WAL recovery checksum guard for truncated batch headers",
        ],
        body_templates: &[
            "Reduced tail write-amplification by switching leveled compaction pacing and adding CRC32C trailers on every SSTable block.",
            "Validated MVCC tombstone visibility windows and fsync ordering before atomic MANIFEST rename on crash replay.",
        ],
    },
    TopicDef {
        category: "authz",
        keywords: &["zanzibar", "rebac", "zookie", "caveat", "mfa", "cidr", "exclusion", "tenant"],
        title_templates: &[
            "Zanzibar Zookie fence eliminates stale post-revoke allows",
            "Fail-closed ABAC caveat enforcement for corporate CIDR and MFA",
            "Cycle-safe arrow traversal in nested enterprise group graphs",
        ],
        body_templates: &[
            "Blocked New-Enemy authorization races using monotonic MVCC revision tokens inside context-hashed decision cache keys.",
            "Explicit exclusion tuples (#banned, #embargo) override transitive folder inheritance with recursive proof traces.",
        ],
    },
    TopicDef {
        category: "inference",
        keywords: &["llm", "kv-cache", "quantization", "latency", "ttft", "routing", "semantic", "failover"],
        title_templates: &[
            "Semantic cache threshold tuning cuts LLM token spend",
            "Circuit-breaker failover on upstream HTTP 429 and 500 bursts",
            "KV-cache fragmentation drives p99 time-to-first-token spikes",
        ],
        body_templates: &[
            "Combined exact prompt hash and embedding similarity caching with atomic per-tenant budget caps and deterministic trace IDs.",
            "Dynamic routing drained saturated GPU replicas while keeping tail decoding latency below SLA under burst traffic.",
        ],
    },
    TopicDef {
        category: "database",
        keywords: &["postgres", "mvcc", "vacuum", "index", "lock", "deadlock", "isolation", "btree"],
        title_templates: &[
            "PostgreSQL MVCC bloat triggers autovacuum wraparound alert",
            "Serializable snapshot retry loop under hot account contention",
            "Covering B-tree index removes heap fetch on tenant lookup",
        ],
        body_templates: &[
            "Replaced read-modify-write races with SELECT FOR UPDATE row locks and bounded exponential backoff on 40001 serialization failures.",
            "Dropped p95 query latency by aligning partial index predicates with active non-deleted rows.",
        ],
    },
    TopicDef {
        category: "payments",
        keywords: &["ledger", "reconciliation", "double-entry", "outbox", "idempotency", "settlement", "chargeback", "hmac"],
        title_templates: &[
            "Transactional outbox prevents dual-write ledger drift",
            "Idempotency key replay protection during gateway timeout",
            "Multi-currency settlement break traced to FX rounding",
        ],
        body_templates: &[
            "Enforced balanced debit-credit invariants inside one atomic DB transaction and HMAC-signed every downstream webhook delivery.",
            "Dead-lettered persistently failing callbacks after three retries with safe replay tooling for ops teams.",
        ],
    },
    TopicDef {
        category: "streaming",
        keywords: &["kafka", "consumer", "watermark", "backpressure", "partition", "rebalance", "checkpoint", "lag"],
        title_templates: &[
            "Consumer group rebalance storm stalls payment ingestion",
            "Event-time watermark lag spikes from skewed partition key",
            "Backpressure shedding protects downstream sink under replay",
        ],
        body_templates: &[
            "Migrated to cooperative sticky assignors and salted hot partition keys to balance throughput across worker pods.",
            "Committed offsets only after durable idempotent batch flushes, eliminating duplicate side effects on pod restart.",
        ],
    },
    TopicDef {
        category: "search",
        keywords: &["hnsw", "bm25", "rrf", "recall", "embedding", "vector", "quantization", "inverted"],
        title_templates: &[
            "HNSW heuristic pruning preserves recall on clustered vectors",
            "RRF hybrid fusion rescues exact error codes missed by dense search",
            "Filtered vector search switches to pre-filter below 5% selectivity",
        ],
        body_templates: &[
            "Measured Recall@10 vs QPS Pareto curves across ef_search values against an exact brute-force oracle on cosine distance.",
            "Combining Okapi BM25 inverted postings with HNSW graph hops consistently beats either retriever alone on mixed queries.",
        ],
    },
];

/// Returns unit-length cluster centroid vectors (8 topics x 64 dims).
pub fn topic_centroids() -> Vec<[f32; DIM]> {
    let mut rng = Rng::from_seed(0x5eed_c0de_1234_5678);
    let mut centroids = Vec::with_capacity(TOPICS.len());
    for t in 0..TOPICS.len() {
        let mut v = [0.0f32; DIM];
        // Give each topic a clean orthogonal block (8 dims per topic) plus mild cross-correlation.
        let base = t * 8;
        for x in &mut v {
            *x = rng.next_gaussian() * 0.08;
        }
        for x in v.iter_mut().skip(base).take(8) {
            *x += 1.35 + rng.next_f64() as f32 * 0.25;
        }
        let norm = l2_norm(&v).max(1e-6);
        for x in &mut v {
            *x /= norm;
        }
        centroids.push(v);
    }
    centroids
}

/// Deterministic zero-API encoder mapping free text into the 64-dim semantic space.
pub fn encode_text(text: &str, centroids: &[[f32; DIM]]) -> Vec<f32> {
    let lower = text.to_ascii_lowercase();
    let mut v = [0.0f32; DIM];
    let mut topic_hits = 0usize;

    for (ti, topic) in TOPICS.iter().enumerate() {
        let mut hits = 0.0f32;
        if lower.contains(topic.category) {
            hits += 2.2;
        }
        for kw in topic.keywords {
            if lower.contains(kw) {
                hits += 1.4;
            }
        }
        if hits > 0.0 {
            topic_hits += 1;
            for d in 0..DIM {
                v[d] += centroids[ti][d] * hits;
            }
        }
    }

    // Add light paraphrase synonyms so semantic queries align even without exact keywords.
    let synonyms: &[(&[&str], usize)] = &[
        (
            &[
                "split brain",
                "failover",
                "consensus",
                "election",
                "node crash",
            ],
            0,
        ),
        (
            &["disk", "write stall", "durability", "crash recovery", "sst"],
            1,
        ),
        (
            &[
                "permission",
                "access control",
                "revoke",
                "authorization",
                "security",
                "role",
            ],
            2,
        ),
        (&["model", "prompt", "gpu", "token", "proxy", "gateway"], 3),
        (
            &["sql", "transaction", "vacuum", "query slow", "contention"],
            4,
        ),
        (
            &["invoice", "webhook", "stripe", "billing", "audit", "money"],
            5,
        ),
        (&["queue", "stream", "event", "consumer lag", "broker"], 6),
        (
            &[
                "retrieval",
                "rag",
                "nearest",
                "ranking",
                "similarity",
                "hybrid",
            ],
            7,
        ),
    ];
    for &(phrases, ti) in synonyms {
        for p in phrases {
            if lower.contains(p) {
                topic_hits += 1;
                for d in 0..DIM {
                    v[d] += centroids[ti][d] * 1.1;
                }
            }
        }
    }

    // Mild lexical hash projection (keeps distinct queries separated cleanly inside a topic).
    for token in lower.split(|c: char| !c.is_ascii_alphanumeric() && c != '-') {
        if token.len() < 2 {
            continue;
        }
        let h = fnv1a(token.as_bytes());
        let bucket = (h as usize) % DIM;
        let sign = if (h >> 32) & 1 == 0 { 1.0 } else { -1.0 };
        let w = if topic_hits == 0 { 0.45 } else { 0.05 };
        v[bucket] += sign * w;
    }

    let norm = l2_norm(&v);
    if norm > 1e-8 {
        for x in &mut v {
            *x /= norm;
        }
    } else {
        v[0] = 1.0;
    }
    v.to_vec()
}

fn fnv1a(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

pub fn build_seed_corpus(count: usize) -> (Vec<Document>, Vec<Vec<f32>>, Vec<EvalQuerySpec>) {
    let centroids = topic_centroids();
    let mut rng = Rng::from_seed(0x2026_1230_abcd_ef01);
    let tenants = ["acme", "globex", "initech"];

    let mut docs = Vec::with_capacity(count);
    let mut vecs = Vec::with_capacity(count);

    for i in 0..count {
        let ti = i % TOPICS.len();
        let topic = &TOPICS[ti];
        let tenant = tenants[(i / 7) % tenants.len()];
        let year = 2022 + ((i / 13) % 5) as u16;
        let code_token = format!(
            "INC-{:04}-{}",
            1000 + i,
            topic.category[..3].to_ascii_uppercase()
        );
        let title_base = topic.title_templates[(i / TOPICS.len()) % topic.title_templates.len()];
        let body_base = topic.body_templates[(i / (TOPICS.len() * 2)) % topic.body_templates.len()];
        let kw1 = topic.keywords[rng.gen_range_usize(topic.keywords.len())];
        let kw2 = topic.keywords[rng.gen_range_usize(topic.keywords.len())];

        let title = format!("[{code_token}] {title_base} ({tenant})");
        let body = format!("{body_base} Primary signals: {kw1}, {kw2}. Reference ticket {code_token} tracked in {year}.");

        // Perturbed embedding around topic centroid so clustered HNSW topology is realistic!
        let mut v = centroids[ti];
        for x in &mut v {
            *x += rng.next_gaussian() * 0.24;
        }
        let norm = l2_norm(&v).max(1e-6);
        for x in &mut v {
            *x /= norm;
        }

        docs.push(Document {
            id: i,
            external_id: format!("doc:{:04}", i),
            title,
            body,
            tenant_id: tenant.to_string(),
            category: topic.category.to_string(),
            year,
            code_token,
        });
        vecs.push(v.to_vec());
    }

    // Plant 4 crisp spotlight documents showcasing exact ID codes, paraphrase rescue, and mixed fusion!
    let anchors: &[(usize, &str, &str, &str, &str, &str, u16)] = &[
        (
            0,
            "ERR-4091-ZK",
            "acme",
            "authz",
            "Post-revocation stale cache race ERR-4091-ZK in multi-region edge",
            "Authorization edge nodes served cached ALLOW after tuple delete until Zookie consistency fencing enforced monotonic revision checks for ERR-4091-ZK.",
            2026,
        ),
        (
            1,
            "INC-8824-LSM",
            "acme",
            "storage",
            "Truncated WAL batch recovery OOM INC-8824-LSM under replay",
            "Added strict payload bounds validation before reserving batch vectors and CRC32C trailer checks on SSTable flush to resolve INC-8824-LSM.",
            2026,
        ),
        (
            2,
            "CVE-2026-9104",
            "globex",
            "authz",
            "Cross-tenant filter bypass CVE-2026-9104 during arrow expansion",
            "Tenant predicate moved into core lookup index and decision cache key to prevent privilege leakage under CVE-2026-9104.",
            2026,
        ),
        (
            3,
            "ADR-0042-RRF",
            "acme",
            "search",
            "Reciprocal Rank Fusion benchmark ADR-0042-RRF for technical RAG",
            "Hybrid Okapi BM25 plus HNSW graph search with k=60 fusion rescues rare ticket identifiers while retaining semantic paraphrase recall per ADR-0042-RRF.",
            2026,
        ),
    ];

    for &(idx, code, tenant, cat, title, body, year) in anchors {
        if idx < docs.len() {
            let ti = TOPICS.iter().position(|t| t.category == cat).unwrap_or(0);
            let mut v = centroids[ti];
            for x in &mut v {
                *x += rng.next_gaussian() * 0.06;
            }
            let norm = l2_norm(&v).max(1e-6);
            for x in &mut v {
                *x /= norm;
            }
            docs[idx] = Document {
                id: idx,
                external_id: format!("doc:{:04}", idx),
                title: title.to_string(),
                body: body.to_string(),
                tenant_id: tenant.to_string(),
                category: cat.to_string(),
                year,
                code_token: code.to_string(),
            };
            vecs[idx] = v.to_vec();
        }
    }

    // Build 12 deterministic ground-truth eval queries spanning lexical exact IDs, semantics, and mixed queries.
    let by_cat = |cat: &str| -> Vec<usize> {
        docs.iter()
            .filter(|d| d.category == cat)
            .map(|d| d.id)
            .collect()
    };

    let evals = vec![
        EvalQuerySpec {
            id: "Q01",
            kind: "lexical_id",
            query: "ERR-4091-ZK",
            tenant_id: None,
            relevant_ids: vec![0],
            rationale: "Exact ticket identifier buried inside authz cluster (pure vectors cannot distinguish it).",
        },
        EvalQuerySpec {
            id: "Q02",
            kind: "lexical_id",
            query: "INC-8824-LSM",
            tenant_id: None,
            relevant_ids: vec![1],
            rationale: "Exact WAL incident code inside dense storage cluster.",
        },
        EvalQuerySpec {
            id: "Q03",
            kind: "lexical_id",
            query: "CVE-2026-9104",
            tenant_id: None,
            relevant_ids: vec![2],
            rationale: "Exact security advisory ID scoped to globex tenant.",
        },
        EvalQuerySpec {
            id: "Q04",
            kind: "lexical_id",
            query: "ADR-0042-RRF",
            tenant_id: None,
            relevant_ids: vec![3],
            rationale: "Exact architecture decision reference inside search cluster.",
        },
        EvalQuerySpec {
            id: "Q05",
            kind: "semantic",
            query: "node crash consensus failover",
            tenant_id: None,
            relevant_ids: by_cat("consensus"),
            rationale: "Paraphrase targeting consensus/Raft cluster with low literal overlap.",
        },
        EvalQuerySpec {
            id: "Q06",
            kind: "semantic",
            query: "disk durability write stall",
            tenant_id: None,
            relevant_ids: by_cat("storage"),
            rationale: "Semantic paraphrase of LSM compaction and WAL recovery.",
        },
        EvalQuerySpec {
            id: "Q07",
            kind: "semantic",
            query: "permission role access control security",
            tenant_id: None,
            relevant_ids: by_cat("authz"),
            rationale: "Semantic query matching Zanzibar ReBAC docs without naming Zanzibar.",
        },
        EvalQuerySpec {
            id: "Q08",
            kind: "semantic",
            query: "rag nearest similarity ranking",
            tenant_id: None,
            relevant_ids: by_cat("search"),
            rationale: "Semantic retrieval query matching HNSW/BM25/RRF cluster.",
        },
        EvalQuerySpec {
            id: "Q09",
            kind: "hybrid",
            query: "ERR-4091-ZK stale revoke access control",
            tenant_id: Some("acme"),
            relevant_ids: vec![0],
            rationale: "Exact ID + semantic authz intent + tenant filter.",
        },
        EvalQuerySpec {
            id: "Q10",
            kind: "hybrid",
            query: "INC-8824-LSM durability crash recovery",
            tenant_id: Some("acme"),
            relevant_ids: vec![1],
            rationale: "Exact incident code + storage paraphrase.",
        },
        EvalQuerySpec {
            id: "Q11",
            kind: "hybrid",
            query: "invoice billing stripe money",
            tenant_id: None,
            relevant_ids: by_cat("payments"),
            rationale: "Paraphrase targeting payments cluster with zero literal overlap.",
        },
        EvalQuerySpec {
            id: "Q12",
            kind: "hybrid",
            query: "model prompt gpu gateway",
            tenant_id: None,
            relevant_ids: by_cat("inference"),
            rationale: "Semantic paraphrase targeting LLM inference cluster.",
        },
    ];

    (docs, vecs, evals)
}
