//! Zero-dependency HTTP/1.1 server with REST API, Prometheus metrics, CORS allowlist,
//! optional constant-time admin key, bounded bodies, request IDs, and static SPA serving.

use std::collections::BTreeMap;
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use crate::engine::{ArenaResponse, HybridEngine, SearchFilter, VERSION};
use crate::json::Json;

const MAX_BODY_BYTES: usize = 1 << 20; // 1 MiB

#[derive(Clone)]
pub struct ServerConfig {
    pub port: u16,
    pub admin_key: String,
    pub allowed_origins: Vec<String>,
    pub snapshot_path: PathBuf,
    pub web_dir: Option<PathBuf>,
    pub access_log: bool,
}

pub struct AppState {
    pub engine: RwLock<HybridEngine>,
    pub cfg: ServerConfig,
    pub req_seq: AtomicU64,
    pub http_requests_total: AtomicU64,
}

pub fn serve(state: Arc<AppState>) -> std::io::Result<()> {
    let addr = format!("0.0.0.0:{}", state.cfg.port);
    let listener = TcpListener::bind(&addr)?;
    eprintln!(
        "hnsw-hybrid-engine v{} listening on http://{} (docs={}, web={})",
        VERSION,
        addr,
        state.engine.read().unwrap().hnsw.live_count(),
        state.cfg.web_dir.is_some()
    );

    for stream in listener.incoming() {
        match stream {
            Ok(conn) => {
                let st = Arc::clone(&state);
                thread::spawn(move || {
                    let _ = conn.set_read_timeout(Some(Duration::from_secs(10)));
                    let _ = conn.set_write_timeout(Some(Duration::from_secs(10)));
                    let _ = handle_connection(conn, &st);
                });
            }
            Err(e) => {
                eprintln!("accept error: {e}");
            }
        }
    }
    Ok(())
}

pub fn handle_connection(mut stream: TcpStream, state: &AppState) -> std::io::Result<()> {
    // Support HTTP/1.1 keep-alive (up to 64 requests per socket).
    for _ in 0..64 {
        let mut reader = BufReader::new(stream.try_clone()?);
        let mut req_line = String::new();
        let n = reader.read_line(&mut req_line)?;
        if n == 0 {
            return Ok(());
        }
        let parts: Vec<&str> = req_line.split_whitespace().collect();
        if parts.len() < 2 {
            write_json_resp(
                &mut stream,
                400,
                "Bad Request",
                r#"{"error":"malformed request line"}"#,
                "req-0",
                None,
            )?;
            return Ok(());
        }
        let method = parts[0].to_string();
        let target = parts[1].to_string();
        let (path, query_str) = match target.split_once('?') {
            Some((p, q)) => (p.to_string(), q.to_string()),
            None => (target, String::new()),
        };

        let mut headers = BTreeMap::new();
        let mut content_len = 0usize;
        let mut keep_alive = !req_line.contains("HTTP/1.0");
        loop {
            let mut line = String::new();
            let hn = reader.read_line(&mut line)?;
            if hn == 0 || line == "\r\n" || line == "\n" {
                break;
            }
            if let Some((k, v)) = line.split_once(':') {
                let kl = k.trim().to_ascii_lowercase();
                let vt = v.trim().to_string();
                if kl == "content-length" {
                    content_len = vt.parse::<usize>().unwrap_or(0);
                } else if kl == "connection" && vt.eq_ignore_ascii_case("close") {
                    keep_alive = false;
                }
                headers.insert(kl, vt);
            }
        }

        let seq = state.req_seq.fetch_add(1, Ordering::Relaxed) + 1;
        state.http_requests_total.fetch_add(1, Ordering::Relaxed);
        let req_id = headers
            .get("x-request-id")
            .cloned()
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| format!("req-{seq}"));

        if content_len > MAX_BODY_BYTES {
            write_json_resp(
                &mut stream,
                413,
                "Payload Too Large",
                r#"{"error":"request body exceeds 1 MiB limit"}"#,
                &req_id,
                None,
            )?;
            return Ok(());
        }

        let mut body = vec![0u8; content_len];
        if content_len > 0 {
            reader.read_exact(&mut body)?;
        }

        let started = Instant::now();
        let origin = headers.get("origin").map(|s| s.as_str());
        let cors_origin = match origin {
            Some(o) if state.cfg.allowed_origins.iter().any(|a| a == o) => Some(o),
            _ => None,
        };

        if method == "OPTIONS" {
            let status = if origin.is_some() && cors_origin.is_none() {
                403
            } else {
                204
            };
            write_raw_resp(
                &mut stream,
                status,
                if status == 204 {
                    "No Content"
                } else {
                    "Forbidden"
                },
                "text/plain",
                &[],
                &req_id,
                cors_origin,
                keep_alive,
            )?;
            if !keep_alive {
                return Ok(());
            }
            continue;
        }

        let (status, reason, ctype, payload) =
            route(state, &method, &path, &query_str, &headers, &body);
        write_raw_resp(
            &mut stream,
            status,
            reason,
            ctype,
            &payload,
            &req_id,
            cors_origin,
            keep_alive,
        )?;

        if state.cfg.access_log && path != "/healthz" {
            let dur_ms = started.elapsed().as_secs_f64() * 1000.0;
            let ts = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_secs();
            eprintln!(
                "{{\"ts\":{},\"request_id\":\"{}\",\"method\":\"{}\",\"path\":\"{}\",\"status\":{},\"duration_ms\":{:.3}}}",
                ts, req_id, method, norm_path(&path), status, dur_ms
            );
        }

        if !keep_alive {
            return Ok(());
        }
    }
    Ok(())
}

fn norm_path(p: &str) -> &str {
    if p.starts_with("/api/v1/documents/") {
        "/api/v1/documents/:id"
    } else if p.starts_with("/assets/") {
        "/assets/*"
    } else {
        p
    }
}

fn check_admin(state: &AppState, headers: &BTreeMap<String, String>) -> bool {
    if state.cfg.admin_key.is_empty() {
        return true;
    }
    let cand = headers
        .get("x-admin-key")
        .cloned()
        .or_else(|| {
            headers.get("authorization").and_then(|a| {
                a.strip_prefix("Bearer ")
                    .or_else(|| a.strip_prefix("bearer "))
                    .map(|s| s.trim().to_string())
            })
        })
        .unwrap_or_default();
    const_time_eq(cand.as_bytes(), state.cfg.admin_key.as_bytes())
}

fn const_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

fn route(
    state: &AppState,
    method: &str,
    path: &str,
    query_str: &str,
    headers: &BTreeMap<String, String>,
    body: &[u8],
) -> (u16, &'static str, &'static str, Vec<u8>) {
    match (method, path) {
        ("GET", "/healthz") => {
            let eng = state.engine.read().unwrap();
            let mut m = BTreeMap::new();
            m.insert("status".into(), Json::Str("ok".into()));
            m.insert("version".into(), Json::Str(VERSION.into()));
            m.insert("engine".into(), Json::Str("hnsw-bm25-rrf".into()));
            m.insert("docs_live".into(), Json::Num(eng.hnsw.live_count() as f64));
            m.insert("tombstones".into(), Json::Num(eng.hnsw.tombstones() as f64));
            m.insert("dim".into(), Json::Num(eng.hnsw.config.dim as f64));
            m.insert("layers".into(), Json::Num((eng.hnsw.max_layer + 1) as f64));
            m.insert("edges".into(), Json::Num(eng.hnsw.edge_count() as f64));
            m.insert("zero_deps".into(), Json::Bool(true));
            ok_json(Json::Obj(m))
        }
        ("GET", "/metrics") => {
            if !check_admin(state, headers) {
                return err_json(401, "Unauthorized", "admin API key required");
            }
            let eng = state.engine.read().unwrap();
            let searches = eng.metrics.searches_total.load(Ordering::Relaxed);
            let upserts = eng.metrics.upserts_total.load(Ordering::Relaxed);
            let deletes = eng.metrics.deletes_total.load(Ordering::Relaxed);
            let prefilters = eng.metrics.prefilter_fallback_total.load(Ordering::Relaxed);
            let snaps = eng.metrics.snapshots_saved_total.load(Ordering::Relaxed);
            let comps = eng.metrics.compactions_total.load(Ordering::Relaxed);
            let wal_recs = eng.metrics.wal_records_appended.load(Ordering::Relaxed);
            let lat_us = eng.metrics.total_latency_us.load(Ordering::Relaxed);
            let dists = eng.metrics.total_dist_evals.load(Ordering::Relaxed);
            let http_tot = state.http_requests_total.load(Ordering::Relaxed);
            let text = format!(
                "# HELP hhe_docs_live Live indexed documents.\n# TYPE hhe_docs_live gauge\nhhe_docs_live {}\n\
# HELP hhe_docs_tombstones Soft-deleted tombstones awaiting compaction.\n# TYPE hhe_docs_tombstones gauge\nhhe_docs_tombstones {}\n\
# HELP hhe_hnsw_edges Directed graph edges across all layers.\n# TYPE hhe_hnsw_edges gauge\nhhe_hnsw_edges {}\n\
# HELP hhe_memory_bytes Approximate raw vector + adjacency memory bytes.\n# TYPE hhe_memory_bytes gauge\nhhe_memory_bytes {}\n\
# HELP hhe_sq8_bytes Scalar-quantized SQ8 vector bytes (4x compression).\n# TYPE hhe_sq8_bytes gauge\nhhe_sq8_bytes {}\n\
# HELP hhe_pq_bytes Product-quantized PQ8x256 code bytes (32x compression).\n# TYPE hhe_pq_bytes gauge\nhhe_pq_bytes {}\n\
# HELP hhe_bq_bytes Binary-quantized BQ vector bytes (32x compression).\n# TYPE hhe_bq_bytes gauge\nhhe_bq_bytes {}\n\
# HELP hhe_shards Parallel scatter-gather shards.\n# TYPE hhe_shards gauge\nhhe_shards {}\n\
# HELP hhe_wal_records Pending WAL records since last compaction.\n# TYPE hhe_wal_records gauge\nhhe_wal_records {}\n\
# HELP hhe_compactions_total Completed tombstone compactions.\n# TYPE hhe_compactions_total counter\nhhe_compactions_total {}\n\
# HELP hhe_searches_total Total hybrid/vector/BM25 searches.\n# TYPE hhe_searches_total counter\nhhe_searches_total {}\n\
# HELP hhe_prefilter_fallbacks_total Selective (<5%) queries routed to exact pre-filter scan.\n# TYPE hhe_prefilter_fallbacks_total counter\nhhe_prefilter_fallbacks_total {}\n\
# HELP hhe_upserts_total Live document upserts.\n# TYPE hhe_upserts_total counter\nhhe_upserts_total {}\n\
# HELP hhe_deletes_total Soft deletes.\n# TYPE hhe_deletes_total counter\nhhe_deletes_total {}\n\
# HELP hhe_snapshots_saved_total Atomic CRC32C snapshots written.\n# TYPE hhe_snapshots_saved_total counter\nhhe_snapshots_saved_total {}\n\
# HELP hhe_search_latency_microseconds_sum Cumulative search latency.\n# TYPE hhe_search_latency_microseconds_sum counter\nhhe_search_latency_microseconds_sum {}\n\
# HELP hhe_distance_evaluations_total Cumulative vector distance evaluations.\n# TYPE hhe_distance_evaluations_total counter\nhhe_distance_evaluations_total {}\n\
# HELP hhe_http_requests_total Total HTTP requests handled.\n# TYPE hhe_http_requests_total counter\nhhe_http_requests_total {}\n",
                eng.hnsw.live_count(),
                eng.hnsw.tombstones(),
                eng.hnsw.edge_count(),
                eng.hnsw.memory_bytes_approx(),
                eng.sq8.memory_bytes(),
                eng.pq.memory_bytes(),
                eng.bq.memory_bytes(),
                eng.sharded.shards.len(),
                wal_recs,
                comps,
                searches,
                prefilters,
                upserts,
                deletes,
                snaps,
                lat_us,
                dists,
                http_tot
            );
            (
                200,
                "OK",
                "text/plain; version=0.0.4; charset=utf-8",
                text.into_bytes(),
            )
        }
        ("GET", "/api/overview") => {
            let eng = state.engine.read().unwrap();
            let mut m = BTreeMap::new();
            m.insert("version".into(), Json::Str(VERSION.into()));
            m.insert("docs_live".into(), Json::Num(eng.hnsw.live_count() as f64));
            m.insert("docs_total".into(), Json::Num(eng.docs.len() as f64));
            m.insert("tombstones".into(), Json::Num(eng.hnsw.tombstones() as f64));
            m.insert("dim".into(), Json::Num(eng.hnsw.config.dim as f64));
            m.insert("m".into(), Json::Num(eng.hnsw.config.m as f64));
            m.insert(
                "ef_construction".into(),
                Json::Num(eng.hnsw.config.ef_construction as f64),
            );
            m.insert(
                "metric".into(),
                Json::Str(eng.hnsw.config.metric.as_str().into()),
            );
            m.insert("edges".into(), Json::Num(eng.hnsw.edge_count() as f64));
            m.insert("terms".into(), Json::Num(eng.bm25.term_count() as f64));
            m.insert(
                "memory_mb".into(),
                Json::Num(eng.hnsw.memory_bytes_approx() as f64 / (1024.0 * 1024.0)),
            );
            m.insert("build_time_ms".into(), Json::Num(eng.build_time_ms));
            m.insert(
                "layers".into(),
                Json::Arr(
                    eng.hnsw
                        .layer_counts()
                        .into_iter()
                        .map(|c| Json::Num(c as f64))
                        .collect(),
                ),
            );
            m.insert(
                "last_crc32c".into(),
                eng.last_crc32c.clone().map(Json::Str).unwrap_or(Json::Null),
            );
            m.insert(
                "wal_records".into(),
                Json::Num(eng.metrics.wal_records_appended.load(Ordering::Relaxed) as f64),
            );
            m.insert(
                "compactions_total".into(),
                Json::Num(eng.metrics.compactions_total.load(Ordering::Relaxed) as f64),
            );
            m.insert(
                "sq8_kb".into(),
                Json::Num(eng.sq8.memory_bytes() as f64 / 1024.0),
            );
            m.insert(
                "pq_kb".into(),
                Json::Num(eng.pq.memory_bytes() as f64 / 1024.0),
            );
            m.insert(
                "bq_kb".into(),
                Json::Num(eng.bq.memory_bytes() as f64 / 1024.0),
            );
            m.insert("shards".into(), Json::Num(eng.sharded.shards.len() as f64));
            m.insert(
                "searches_total".into(),
                Json::Num(eng.metrics.searches_total.load(Ordering::Relaxed) as f64),
            );
            m.insert(
                "prefilter_fallbacks".into(),
                Json::Num(eng.metrics.prefilter_fallback_total.load(Ordering::Relaxed) as f64),
            );
            ok_json(Json::Obj(m))
        }
        ("POST", "/api/v1/search") => {
            let body_str = match std::str::from_utf8(body) {
                Ok(s) => s,
                Err(_) => return err_json(400, "Bad Request", "invalid UTF-8 body"),
            };
            let json = match Json::parse(body_str) {
                Ok(j) => j,
                Err(e) => return err_json(400, "Bad Request", &e),
            };
            let query = json
                .get("query")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .trim();
            if query.is_empty() {
                return err_json(400, "Bad Request", "query is required");
            }
            let k = json.get("k").and_then(|v| v.as_usize()).unwrap_or(8);
            let ef = json
                .get("ef_search")
                .and_then(|v| v.as_usize())
                .unwrap_or(64);
            let k_rrf = json.get("k_rrf").and_then(|v| v.as_f64()).unwrap_or(60.0) as f32;
            let alpha = json.get("alpha").and_then(|v| v.as_f64()).unwrap_or(0.5) as f32;
            let fusion_mode = json
                .get("fusion_mode")
                .and_then(|v| v.as_str())
                .unwrap_or("dbsf");
            let use_sharded = json
                .get("sharded")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            let use_rerank = json
                .get("rerank")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            let filter = SearchFilter {
                tenant_id: json
                    .get("tenant_id")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty())
                    .map(|s| s.to_string()),
                category: json
                    .get("category")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty())
                    .map(|s| s.to_string()),
                min_year: json
                    .get("min_year")
                    .and_then(|v| v.as_usize())
                    .filter(|&y| y > 0)
                    .map(|y| y as u16),
            };
            let eng = state.engine.read().unwrap();
            match eng.search_arena_v3(
                query,
                fusion_mode,
                use_sharded,
                use_rerank,
                k,
                ef,
                k_rrf,
                alpha,
                &filter,
            ) {
                Ok(resp) => ok_json(arena_to_json(&eng, &resp)),
                Err(e) => err_json(400, "Bad Request", &e),
            }
        }
        ("GET", "/api/v1/documents") => {
            let limit = parse_query_param(query_str, "limit")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(20)
                .clamp(1, 100);
            let eng = state.engine.read().unwrap();
            let mut items = Vec::new();
            for d in eng.docs.iter().rev() {
                if eng.hnsw.deleted[d.id] {
                    continue;
                }
                items.push(doc_to_json(d));
                if items.len() >= limit {
                    break;
                }
            }
            let mut m = BTreeMap::new();
            m.insert("items".into(), Json::Arr(items));
            m.insert("live_count".into(), Json::Num(eng.hnsw.live_count() as f64));
            m.insert("tombstones".into(), Json::Num(eng.hnsw.tombstones() as f64));
            ok_json(Json::Obj(m))
        }
        ("POST", "/api/v1/documents") => {
            if !check_admin(state, headers) {
                return err_json(401, "Unauthorized", "admin API key required");
            }
            let body_str = match std::str::from_utf8(body) {
                Ok(s) => s,
                Err(_) => return err_json(400, "Bad Request", "invalid UTF-8 body"),
            };
            let json = match Json::parse(body_str) {
                Ok(j) => j,
                Err(e) => return err_json(400, "Bad Request", &e),
            };
            let title = json
                .get("title")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            let text_body = json
                .get("body")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            let tenant = json
                .get("tenant_id")
                .and_then(|v| v.as_str())
                .unwrap_or("acme")
                .to_string();
            let cat = json
                .get("category")
                .and_then(|v| v.as_str())
                .unwrap_or("search")
                .to_string();
            let year = json.get("year").and_then(|v| v.as_usize()).unwrap_or(2026) as u16;
            let code = json
                .get("code_token")
                .and_then(|v| v.as_str())
                .unwrap_or("CUSTOM")
                .to_string();

            let mut eng = state.engine.write().unwrap();
            match eng.upsert_document(title, text_body, tenant, cat, year, code) {
                Ok(doc) => {
                    let mut m = BTreeMap::new();
                    m.insert("document".into(), doc_to_json(&doc));
                    m.insert("docs_live".into(), Json::Num(eng.hnsw.live_count() as f64));
                    (
                        201,
                        "Created",
                        "application/json",
                        Json::Obj(m).stringify().into_bytes(),
                    )
                }
                Err(e) => err_json(400, "Bad Request", &e),
            }
        }
        ("DELETE", p) if p.starts_with("/api/v1/documents/") => {
            if !check_admin(state, headers) {
                return err_json(401, "Unauthorized", "admin API key required");
            }
            let id_str = p.trim_start_matches("/api/v1/documents/");
            let mut eng = state.engine.write().unwrap();
            match eng.delete_document(id_str) {
                Ok(id) => {
                    let mut m = BTreeMap::new();
                    m.insert("deleted".into(), Json::Bool(true));
                    m.insert("id".into(), Json::Num(id as f64));
                    m.insert("tombstones".into(), Json::Num(eng.hnsw.tombstones() as f64));
                    ok_json(Json::Obj(m))
                }
                Err(e) => err_json(404, "Not Found", &e),
            }
        }
        ("GET", "/api/v1/frontier") => {
            let eng = state.engine.read().unwrap();
            let pts = eng.frontier_sweep();
            let arr = pts
                .into_iter()
                .map(|p| {
                    let mut m = BTreeMap::new();
                    m.insert("ef_search".into(), Json::Num(p.ef_search as f64));
                    m.insert("recall_at_10".into(), Json::Num(p.recall_at_10 as f64));
                    m.insert("p50_us".into(), Json::Num(p.p50_us as f64));
                    m.insert("p95_us".into(), Json::Num(p.p95_us as f64));
                    m.insert("p99_us".into(), Json::Num(p.p99_us as f64));
                    m.insert("qps".into(), Json::Num(p.qps as f64));
                    m.insert("avg_dist_evals".into(), Json::Num(p.avg_dist_evals as f64));
                    m.insert("dist_saved_pct".into(), Json::Num(p.dist_saved_pct as f64));
                    Json::Obj(m)
                })
                .collect();
            let mut root = BTreeMap::new();
            root.insert(
                "metric".into(),
                Json::Str(eng.hnsw.config.metric.as_str().into()),
            );
            root.insert("docs_live".into(), Json::Num(eng.hnsw.live_count() as f64));
            root.insert("m".into(), Json::Num(eng.hnsw.config.m as f64));
            root.insert("points".into(), Json::Arr(arr));
            ok_json(Json::Obj(root))
        }
        ("GET", "/api/v1/evals") => {
            let eng = state.engine.read().unwrap();
            let rep = eng.run_eval_suite();
            let method_json = |ms: &crate::engine::EvalMethodScores| {
                let mut m = BTreeMap::new();
                m.insert("recall_at_10".into(), Json::Num(ms.recall_at_10 as f64));
                m.insert("mrr_at_10".into(), Json::Num(ms.mrr_at_10 as f64));
                m.insert("ndcg_at_10".into(), Json::Num(ms.ndcg_at_10 as f64));
                Json::Obj(m)
            };
            let cases = rep
                .cases
                .into_iter()
                .map(|c| {
                    let mut m = BTreeMap::new();
                    m.insert("id".into(), Json::Str(c.id.into()));
                    m.insert("kind".into(), Json::Str(c.kind.into()));
                    m.insert("query".into(), Json::Str(c.query.into()));
                    m.insert(
                        "tenant_id".into(),
                        c.tenant_id
                            .map(|s| Json::Str(s.into()))
                            .unwrap_or(Json::Null),
                    );
                    m.insert("rationale".into(), Json::Str(c.rationale.into()));
                    m.insert("bm25_recall".into(), Json::Num(c.bm25_recall as f64));
                    m.insert("vec_recall".into(), Json::Num(c.vec_recall as f64));
                    m.insert("hybrid_recall".into(), Json::Num(c.hybrid_recall as f64));
                    m.insert("bm25_mrr".into(), Json::Num(c.bm25_mrr as f64));
                    m.insert("vec_mrr".into(), Json::Num(c.vec_mrr as f64));
                    m.insert("hybrid_mrr".into(), Json::Num(c.hybrid_mrr as f64));
                    m.insert("dbsf_mrr".into(), Json::Num(c.dbsf_mrr as f64));
                    m.insert("winner".into(), Json::Str(c.winner.into()));
                    Json::Obj(m)
                })
                .collect();
            let mut root = BTreeMap::new();
            root.insert("bm25".into(), method_json(&rep.bm25));
            root.insert("vector".into(), method_json(&rep.vector));
            root.insert("hybrid".into(), method_json(&rep.hybrid));
            root.insert("dbsf".into(), method_json(&rep.dbsf));
            root.insert("cases".into(), Json::Arr(cases));
            ok_json(Json::Obj(root))
        }
        ("GET", "/api/v1/quant-compare") => {
            let eng = state.engine.read().unwrap();
            let rows = eng
                .quant_compare()
                .into_iter()
                .map(|r| {
                    let mut m = BTreeMap::new();
                    m.insert("mode".into(), Json::Str(r.mode.into()));
                    m.insert("bits_per_dim".into(), Json::Num(r.bits_per_dim as f64));
                    m.insert("vector_bytes".into(), Json::Num(r.vector_bytes as f64));
                    m.insert(
                        "compression_ratio".into(),
                        Json::Num(r.compression_ratio as f64),
                    );
                    m.insert("recall_at_10".into(), Json::Num(r.recall_at_10 as f64));
                    m.insert("avg_latency_us".into(), Json::Num(r.avg_latency_us as f64));
                    m.insert("qps".into(), Json::Num(r.qps as f64));
                    Json::Obj(m)
                })
                .collect();
            let mut root = BTreeMap::new();
            root.insert("dim".into(), Json::Num(eng.hnsw.config.dim as f64));
            root.insert("docs_live".into(), Json::Num(eng.hnsw.live_count() as f64));
            root.insert("rows".into(), Json::Arr(rows));
            ok_json(Json::Obj(root))
        }
        ("POST", "/api/v1/explain") => {
            let body_str = match std::str::from_utf8(body) {
                Ok(s) => s,
                Err(_) => return err_json(400, "Bad Request", "invalid UTF-8 body"),
            };
            let json = match Json::parse(body_str) {
                Ok(j) => j,
                Err(e) => return err_json(400, "Bad Request", &e),
            };
            let query = json
                .get("query")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .trim();
            let doc_id = json.get("doc_id").and_then(|v| v.as_usize()).unwrap_or(0);
            let mode = json
                .get("fusion_mode")
                .and_then(|v| v.as_str())
                .unwrap_or("dbsf");
            let alpha = json.get("alpha").and_then(|v| v.as_f64()).unwrap_or(0.5) as f32;
            let k_rrf = json.get("k_rrf").and_then(|v| v.as_f64()).unwrap_or(60.0) as f32;
            if query.is_empty() {
                return err_json(400, "Bad Request", "query is required");
            }
            let filter = SearchFilter {
                tenant_id: json
                    .get("tenant_id")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty())
                    .map(|s| s.to_string()),
                category: json
                    .get("category")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty())
                    .map(|s| s.to_string()),
                min_year: json
                    .get("min_year")
                    .and_then(|v| v.as_usize())
                    .filter(|&y| y > 0)
                    .map(|y| y as u16),
            };
            let eng = state.engine.read().unwrap();
            match crate::explain::explain_rank(&eng, query, doc_id, mode, alpha, k_rrf, &filter) {
                Ok(rep) => {
                    let mut m = BTreeMap::new();
                    m.insert("doc_id".into(), Json::Num(rep.doc_id as f64));
                    m.insert("code_token".into(), Json::Str(rep.code_token));
                    m.insert("title".into(), Json::Str(rep.title));
                    m.insert("query".into(), Json::Str(rep.query));
                    m.insert("fusion_mode".into(), Json::Str(rep.fusion_mode));
                    m.insert(
                        "current_rank".into(),
                        rep.current_rank
                            .map(|r| Json::Num(r as f64))
                            .unwrap_or(Json::Null),
                    );
                    m.insert("current_alpha".into(), Json::Num(rep.current_alpha as f64));
                    m.insert(
                        "bm25_rank".into(),
                        rep.bm25_rank
                            .map(|r| Json::Num(r as f64))
                            .unwrap_or(Json::Null),
                    );
                    m.insert("bm25_score".into(), Json::Num(rep.bm25_score as f64));
                    m.insert(
                        "hnsw_rank".into(),
                        rep.hnsw_rank
                            .map(|r| Json::Num(r as f64))
                            .unwrap_or(Json::Null),
                    );
                    m.insert("cosine_sim".into(), Json::Num(rep.cosine_sim as f64));
                    m.insert("fused_score".into(), Json::Num(rep.fused_score as f64));
                    m.insert(
                        "matched_terms".into(),
                        Json::Arr(rep.matched_terms.into_iter().map(Json::Str).collect()),
                    );
                    m.insert(
                        "flip_to_rank1_alpha".into(),
                        rep.flip_to_rank1_alpha
                            .map(|a| Json::Num(a as f64))
                            .unwrap_or(Json::Null),
                    );
                    m.insert("summary".into(), Json::Str(rep.summary));
                    m.insert(
                        "topic_contribs".into(),
                        Json::Arr(
                            rep.topic_contribs
                                .into_iter()
                                .map(|tc| {
                                    let mut tm = BTreeMap::new();
                                    tm.insert("topic".into(), Json::Str(tc.topic.into()));
                                    tm.insert(
                                        "dot_contrib".into(),
                                        Json::Num(tc.dot_contrib as f64),
                                    );
                                    tm.insert("share_pct".into(), Json::Num(tc.share_pct as f64));
                                    Json::Obj(tm)
                                })
                                .collect(),
                        ),
                    );
                    ok_json(Json::Obj(m))
                }
                Err(e) => err_json(404, "Not Found", &e),
            }
        }
        ("POST", "/api/v1/autotune") => {
            let body_str = std::str::from_utf8(body).unwrap_or("{}");
            let json = Json::parse(body_str).unwrap_or(Json::Obj(BTreeMap::new()));
            let target_recall = json
                .get("target_recall_pct")
                .and_then(|v| v.as_f64())
                .unwrap_or(95.0) as f32;
            let max_p95 = json
                .get("max_p95_us")
                .and_then(|v| v.as_f64())
                .unwrap_or(250.0) as f32;
            let eng = state.engine.read().unwrap();
            let rep = crate::autotune::autotune(&eng, target_recall, max_p95);
            let cand_json = |c: &crate::autotune::TuneCandidate| {
                let mut m = BTreeMap::new();
                m.insert("quant".into(), Json::Str(c.quant.into()));
                m.insert("ef_search".into(), Json::Num(c.ef_search as f64));
                m.insert("rescore_k".into(), Json::Num(c.rescore_k as f64));
                m.insert("vector_bytes".into(), Json::Num(c.vector_bytes as f64));
                m.insert(
                    "compression_ratio".into(),
                    Json::Num(c.compression_ratio as f64),
                );
                m.insert("recall_at_10".into(), Json::Num(c.recall_at_10 as f64));
                m.insert("p95_us".into(), Json::Num(c.p95_us as f64));
                m.insert("meets_sla".into(), Json::Bool(c.meets_sla));
                Json::Obj(m)
            };
            let mut root = BTreeMap::new();
            root.insert(
                "target_recall_pct".into(),
                Json::Num(rep.target_recall_pct as f64),
            );
            root.insert("max_p95_us".into(), Json::Num(rep.max_p95_us as f64));
            root.insert("sla_met".into(), Json::Bool(rep.sla_met));
            root.insert(
                "recommended_fusion".into(),
                Json::Str(rep.recommended_fusion.into()),
            );
            root.insert("recommended".into(), cand_json(&rep.recommended));
            root.insert(
                "candidates".into(),
                Json::Arr(rep.candidates.iter().map(cand_json).collect()),
            );
            ok_json(Json::Obj(root))
        }
        ("POST", "/api/v1/pca") => {
            let body_str = std::str::from_utf8(body).unwrap_or("{}");
            let json = Json::parse(body_str).unwrap_or(Json::Obj(BTreeMap::new()));
            let query = json
                .get("query")
                .and_then(|v| v.as_str())
                .unwrap_or("ERR-4091-ZK");
            let eng = state.engine.read().unwrap();
            let qvec = crate::corpus::encode_text(query, &eng.centroids);
            let top = eng
                .search_arena_mode(query, "dbsf", 10, 64, 60.0, 0.5, &SearchFilter::default())
                .ok();
            let retrieved: Vec<usize> = top
                .map(|t| t.rrf_hits.into_iter().map(|h| h.doc_id).collect())
                .unwrap_or_default();
            let proj = crate::explain::compute_pca_2d(&eng, &qvec, &retrieved, 240);
            let mut root = BTreeMap::new();
            root.insert("query".into(), Json::Str(query.into()));
            root.insert("query_x".into(), Json::Num(proj.query_x as f64));
            root.insert("query_y".into(), Json::Num(proj.query_y as f64));
            root.insert(
                "points".into(),
                Json::Arr(
                    proj.points
                        .into_iter()
                        .map(|p| {
                            let mut pm = BTreeMap::new();
                            pm.insert("doc_id".into(), Json::Num(p.doc_id as f64));
                            pm.insert("x".into(), Json::Num(p.x as f64));
                            pm.insert("y".into(), Json::Num(p.y as f64));
                            pm.insert("category".into(), Json::Str(p.category));
                            pm.insert("code_token".into(), Json::Str(p.code_token));
                            pm.insert(
                                "retrieved_rank".into(),
                                p.retrieved_rank
                                    .map(|r| Json::Num(r as f64))
                                    .unwrap_or(Json::Null),
                            );
                            Json::Obj(pm)
                        })
                        .collect(),
                ),
            );
            ok_json(Json::Obj(root))
        }
        ("POST", "/api/v1/compact") => {
            if !check_admin(state, headers) {
                return err_json(401, "Unauthorized", "admin API key required");
            }
            let sp = state.cfg.snapshot_path.clone();
            let mut eng = state.engine.write().unwrap();
            match eng.compact_index(Some(&sp)) {
                Ok(stats) => {
                    let mut m = BTreeMap::new();
                    m.insert("docs_before".into(), Json::Num(stats.docs_before as f64));
                    m.insert("docs_after".into(), Json::Num(stats.docs_after as f64));
                    m.insert(
                        "tombstones_reclaimed".into(),
                        Json::Num(stats.tombstones_reclaimed as f64),
                    );
                    m.insert("edges_after".into(), Json::Num(stats.edges_after as f64));
                    m.insert("duration_ms".into(), Json::Num(stats.duration_ms));
                    m.insert(
                        "crc32c".into(),
                        stats.crc32c.map(Json::Str).unwrap_or(Json::Null),
                    );
                    ok_json(Json::Obj(m))
                }
                Err(e) => err_json(500, "Internal Server Error", &e),
            }
        }
        ("POST", "/api/v1/snapshot") => {
            if !check_admin(state, headers) {
                return err_json(401, "Unauthorized", "admin API key required");
            }
            let snap_path = state.cfg.snapshot_path.clone();
            let mut eng = state.engine.write().unwrap();
            match eng.save_snapshot_to(&snap_path) {
                Ok(stats) => match eng.verify_snapshot_at(&snap_path) {
                    Ok((vdocs, vedges, crc)) => {
                        let mut m = BTreeMap::new();
                        m.insert(
                            "verified".into(),
                            Json::Bool(vdocs == stats.docs && vedges == stats.edges),
                        );
                        m.insert("bytes".into(), Json::Num(stats.bytes as f64));
                        m.insert("docs".into(), Json::Num(stats.docs as f64));
                        m.insert("edges".into(), Json::Num(stats.edges as f64));
                        m.insert("crc32c".into(), Json::Str(crc));
                        m.insert("path".into(), Json::Str(snap_path.display().to_string()));
                        ok_json(Json::Obj(m))
                    }
                    Err(e) => err_json(500, "Internal Server Error", &e),
                },
                Err(e) => err_json(500, "Internal Server Error", &e),
            }
        }
        ("GET", p) if !p.starts_with("/api/") => {
            if let Some(ref web_dir) = state.cfg.web_dir {
                return serve_static(web_dir, p);
            }
            err_json(404, "Not Found", "static console not built")
        }
        _ => err_json(404, "Not Found", "route not found"),
    }
}

fn serve_static(web_dir: &Path, req_path: &str) -> (u16, &'static str, &'static str, Vec<u8>) {
    let rel = req_path.trim_start_matches('/');
    if rel.contains("..") {
        return err_json(400, "Bad Request", "invalid path");
    }
    let candidate = if rel.is_empty() {
        web_dir.join("index.html")
    } else {
        web_dir.join(rel)
    };
    let path = if candidate.is_file() {
        candidate
    } else {
        web_dir.join("index.html")
    };
    match fs::read(&path) {
        Ok(bytes) => (200, "OK", mime_for(&path), bytes),
        Err(_) => err_json(404, "Not Found", "asset not found"),
    }
}

fn mime_for(path: &Path) -> &'static str {
    match path.extension().and_then(|e| e.to_str()).unwrap_or("") {
        "html" => "text/html; charset=utf-8",
        "js" | "mjs" => "application/javascript; charset=utf-8",
        "css" => "text/css; charset=utf-8",
        "svg" => "image/svg+xml",
        "png" => "image/png",
        "json" => "application/json",
        "woff2" => "font/woff2",
        _ => "application/octet-stream",
    }
}

fn doc_to_json(d: &crate::corpus::Document) -> Json {
    let mut m = BTreeMap::new();
    m.insert("id".into(), Json::Num(d.id as f64));
    m.insert("external_id".into(), Json::Str(d.external_id.clone()));
    m.insert("title".into(), Json::Str(d.title.clone()));
    m.insert("body".into(), Json::Str(d.body.clone()));
    m.insert("tenant_id".into(), Json::Str(d.tenant_id.clone()));
    m.insert("category".into(), Json::Str(d.category.clone()));
    m.insert("year".into(), Json::Num(d.year as f64));
    m.insert("code_token".into(), Json::Str(d.code_token.clone()));
    Json::Obj(m)
}

fn arena_to_json(eng: &HybridEngine, resp: &ArenaResponse) -> Json {
    let mut root = BTreeMap::new();
    root.insert("query".into(), Json::Str(resp.query.clone()));
    root.insert("fusion_mode".into(), Json::Str(resp.fusion_mode.clone()));
    root.insert("k".into(), Json::Num(resp.k as f64));
    root.insert("ef_search".into(), Json::Num(resp.ef_search as f64));
    root.insert("k_rrf".into(), Json::Num(resp.k_rrf as f64));
    root.insert("alpha".into(), Json::Num(resp.alpha_vec as f64));
    root.insert(
        "filter_strategy".into(),
        Json::Str(resp.filter_strategy.into()),
    );
    root.insert(
        "selectivity_pct".into(),
        Json::Num(resp.selectivity_pct as f64),
    );
    root.insert("latency_us".into(), Json::Num(resp.latency_us as f64));
    root.insert(
        "dist_evals_saved_pct".into(),
        Json::Num(resp.dist_evals_saved_pct as f64),
    );
    root.insert("rescued_count".into(), Json::Num(resp.rescued_count as f64));
    root.insert("sharded".into(), Json::Bool(resp.sharded));
    root.insert(
        "shard_latencies_us".into(),
        Json::Arr(
            resp.shard_latencies_us
                .iter()
                .map(|&u| Json::Num(u as f64))
                .collect(),
        ),
    );
    root.insert("skew_ratio".into(), Json::Num(resp.skew_ratio as f64));
    root.insert("reranked".into(), Json::Bool(resp.reranked));

    let bm25_arr = resp
        .bm25_hits
        .iter()
        .enumerate()
        .map(|(idx, (id, score, terms))| {
            let mut m = BTreeMap::new();
            m.insert("rank".into(), Json::Num((idx + 1) as f64));
            m.insert("score".into(), Json::Num(*score as f64));
            m.insert(
                "matched_terms".into(),
                Json::Arr(terms.iter().map(|t| Json::Str(t.clone())).collect()),
            );
            m.insert("doc".into(), doc_to_json(&eng.docs[*id]));
            Json::Obj(m)
        })
        .collect();
    root.insert("bm25_hits".into(), Json::Arr(bm25_arr));

    let vec_arr = resp
        .vector_hits
        .iter()
        .enumerate()
        .map(|(idx, (id, dist))| {
            let mut m = BTreeMap::new();
            m.insert("rank".into(), Json::Num((idx + 1) as f64));
            m.insert("distance".into(), Json::Num(*dist as f64));
            m.insert("similarity".into(), Json::Num((1.0 - *dist) as f64));
            m.insert("doc".into(), doc_to_json(&eng.docs[*id]));
            Json::Obj(m)
        })
        .collect();
    root.insert("vector_hits".into(), Json::Arr(vec_arr));

    let rrf_arr = resp
        .rrf_hits
        .iter()
        .enumerate()
        .map(|(idx, h)| {
            let mut m = BTreeMap::new();
            m.insert("rank".into(), Json::Num((idx + 1) as f64));
            m.insert("rrf_score".into(), Json::Num(h.rrf_score as f64));
            m.insert(
                "bm25_rank".into(),
                h.bm25_rank
                    .map(|r| Json::Num(r as f64))
                    .unwrap_or(Json::Null),
            );
            m.insert(
                "hnsw_rank".into(),
                h.hnsw_rank
                    .map(|r| Json::Num(r as f64))
                    .unwrap_or(Json::Null),
            );
            m.insert("rescued_by_hybrid".into(), Json::Bool(h.rescued_by_hybrid));
            let sigs = resp
                .rerank_signals
                .get(idx)
                .map(|v| {
                    v.iter()
                        .map(|&s| Json::Str(s.to_string()))
                        .collect::<Vec<_>>()
                })
                .unwrap_or_default();
            m.insert("rerank_signals".into(), Json::Arr(sigs));
            m.insert(
                "matched_terms".into(),
                Json::Arr(
                    h.matched_terms
                        .iter()
                        .map(|t| Json::Str(t.clone()))
                        .collect(),
                ),
            );
            m.insert("doc".into(), doc_to_json(&eng.docs[h.doc_id]));
            Json::Obj(m)
        })
        .collect();
    root.insert("rrf_hits".into(), Json::Arr(rrf_arr));

    let mut tr = BTreeMap::new();
    tr.insert(
        "entry_point".into(),
        resp.trace
            .entry_point
            .map(|x| Json::Num(x as f64))
            .unwrap_or(Json::Null),
    );
    tr.insert("max_layer".into(), Json::Num(resp.trace.max_layer as f64));
    tr.insert("hops".into(), Json::Num(resp.trace.hops as f64));
    tr.insert(
        "distance_computations".into(),
        Json::Num(resp.trace.distance_computations as f64),
    );
    tr.insert(
        "layers_visited".into(),
        Json::Num(resp.trace.layers_visited as f64),
    );
    let steps = resp
        .trace
        .path
        .iter()
        .map(|s| {
            let mut sm = BTreeMap::new();
            sm.insert("layer".into(), Json::Num(s.layer as f64));
            sm.insert("node_id".into(), Json::Num(s.node_id as f64));
            sm.insert("distance".into(), Json::Num(s.distance as f64));
            sm.insert(
                "category".into(),
                Json::Str(eng.docs[s.node_id].category.clone()),
            );
            sm.insert(
                "code_token".into(),
                Json::Str(eng.docs[s.node_id].code_token.clone()),
            );
            Json::Obj(sm)
        })
        .collect();
    tr.insert("path".into(), Json::Arr(steps));
    root.insert("trace".into(), Json::Obj(tr));

    Json::Obj(root)
}

fn parse_query_param<'a>(qs: &'a str, key: &str) -> Option<&'a str> {
    for pair in qs.split('&') {
        if let Some((k, v)) = pair.split_once('=') {
            if k == key {
                return Some(v);
            }
        }
    }
    None
}

fn ok_json(val: Json) -> (u16, &'static str, &'static str, Vec<u8>) {
    (200, "OK", "application/json", val.stringify().into_bytes())
}

fn err_json(
    code: u16,
    reason: &'static str,
    msg: &str,
) -> (u16, &'static str, &'static str, Vec<u8>) {
    let mut m = BTreeMap::new();
    m.insert("error".into(), Json::Str(msg.to_string()));
    (
        code,
        reason,
        "application/json",
        Json::Obj(m).stringify().into_bytes(),
    )
}

fn write_json_resp(
    stream: &mut TcpStream,
    code: u16,
    reason: &str,
    body: &str,
    req_id: &str,
    cors: Option<&str>,
) -> std::io::Result<()> {
    write_raw_resp(
        stream,
        code,
        reason,
        "application/json",
        body.as_bytes(),
        req_id,
        cors,
        false,
    )
}

#[allow(clippy::too_many_arguments)]
fn write_raw_resp(
    stream: &mut TcpStream,
    code: u16,
    reason: &str,
    ctype: &str,
    body: &[u8],
    req_id: &str,
    cors: Option<&str>,
    keep_alive: bool,
) -> std::io::Result<()> {
    let mut hdr = format!(
        "HTTP/1.1 {} {}\r\nContent-Type: {}\r\nContent-Length: {}\r\nX-Request-Id: {}\r\nConnection: {}\r\n",
        code,
        reason,
        ctype,
        body.len(),
        req_id,
        if keep_alive { "keep-alive" } else { "close" }
    );
    if let Some(o) = cors {
        hdr.push_str(&format!(
            "Access-Control-Allow-Origin: {}\r\nVary: Origin\r\nAccess-Control-Allow-Methods: GET, POST, DELETE, OPTIONS\r\nAccess-Control-Allow-Headers: Content-Type, Authorization, X-Admin-Key, X-Request-Id\r\n",
            o
        ));
    }
    hdr.push_str("\r\n");
    stream.write_all(hdr.as_bytes())?;
    if !body.is_empty() {
        stream.write_all(body)?;
    }
    stream.flush()
}
