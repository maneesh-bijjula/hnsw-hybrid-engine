//! Live loopback TCP HTTP loadtest binary (zero external crates).

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, RwLock};
use std::thread;
use std::time::{Duration, Instant};

use hnsw_hybrid_engine::corpus::SEED_DOCS;
use hnsw_hybrid_engine::engine::HybridEngine;
use hnsw_hybrid_engine::http::{handle_connection, AppState, ServerConfig};

fn bench_http(
    name: &str,
    addr: &str,
    method: &str,
    path: &str,
    body: &str,
    total: usize,
    conc: usize,
) {
    let idx = Arc::new(AtomicUsize::new(0));
    let errs = Arc::new(AtomicUsize::new(0));
    let lats = Arc::new(std::sync::Mutex::new(Vec::with_capacity(total)));
    let req_raw = if body.is_empty() {
        format!("{method} {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
    } else {
        format!(
            "{method} {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        )
    };

    let t_start = Instant::now();
    let mut handles = Vec::new();
    for _ in 0..conc {
        let idx = Arc::clone(&idx);
        let errs = Arc::clone(&errs);
        let lats = Arc::clone(&lats);
        let addr = addr.to_string();
        let req_raw = req_raw.clone();
        handles.push(thread::spawn(move || loop {
            let i = idx.fetch_add(1, Ordering::Relaxed);
            if i >= total {
                break;
            }
            let t0 = Instant::now();
            let ok = match TcpStream::connect(&addr) {
                Ok(mut s) => {
                    let _ = s.set_read_timeout(Some(Duration::from_secs(5)));
                    if s.write_all(req_raw.as_bytes()).is_ok() {
                        let mut resp = Vec::with_capacity(4096);
                        if s.read_to_end(&mut resp).is_ok() {
                            resp.starts_with(b"HTTP/1.1 200")
                        } else {
                            false
                        }
                    } else {
                        false
                    }
                }
                Err(_) => false,
            };
            if !ok {
                errs.fetch_add(1, Ordering::Relaxed);
            }
            lats.lock()
                .unwrap()
                .push(t0.elapsed().as_secs_f64() * 1000.0);
        }));
    }
    for h in handles {
        let _ = h.join();
    }
    let elapsed = t_start.elapsed().as_secs_f64().max(1e-6);
    let mut v = lats.lock().unwrap().clone();
    v.sort_by(|a, b| a.total_cmp(b));
    let pct = |p: f64| -> f64 {
        let i = ((p / 100.0) * (v.len().saturating_sub(1)) as f64) as usize;
        v.get(i).copied().unwrap_or(0.0)
    };
    println!(
        "| {name} | `c={conc}` | `n={total}` | **{:.0}** | {:.2} | {:.2} | {:.2} | {} |",
        total as f64 / elapsed,
        pct(50.0),
        pct(95.0),
        pct(99.0),
        errs.load(Ordering::Relaxed)
    );
}

fn main() {
    let engine = HybridEngine::build_seeded(SEED_DOCS);
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral port");
    let addr = listener.local_addr().unwrap().to_string();

    let state = Arc::new(AppState {
        engine: RwLock::new(engine),
        cfg: ServerConfig {
            port: 0,
            admin_key: String::new(),
            allowed_origins: Vec::new(),
            snapshot_path: PathBuf::from("/tmp/hhe-lt.hnsw"),
            web_dir: None,
            access_log: false,
        },
        req_seq: Default::default(),
        http_requests_total: Default::default(),
    });

    let srv_state = Arc::clone(&state);
    thread::spawn(move || {
        for conn in listener.incoming().flatten() {
            let st = Arc::clone(&srv_state);
            thread::spawn(move || {
                let _ = handle_connection(conn, &st);
            });
        }
    });
    thread::sleep(Duration::from_millis(50));

    println!("| Scenario (Live TCP, 1,600 docs × 64-dim) | Concurrency | Requests | RPS | p50 (ms) | p95 (ms) | p99 (ms) | Errors |");
    println!("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |");
    bench_http("GET /healthz", &addr, "GET", "/healthz", "", 400, 16);
    bench_http(
        "Hybrid DBSF Search (unfiltered)",
        &addr,
        "POST",
        "/api/v1/search",
        r#"{"query":"ERR-4091-ZK stale revoke access control","fusion_mode":"dbsf","k":8,"ef_search":64}"#,
        400,
        16,
    );
    bench_http(
        "Hybrid DBSF Search (tenant pre-filter)",
        &addr,
        "POST",
        "/api/v1/search",
        r#"{"query":"CVE-2026-9104","fusion_mode":"dbsf","tenant_id":"globex","category":"authz","min_year":2026,"k":8}"#,
        400,
        16,
    );
    bench_http(
        "GET /api/v1/evals (4-way IR suite)",
        &addr,
        "GET",
        "/api/v1/evals",
        "",
        120,
        8,
    );
    bench_http(
        "Hybrid DBSF 4-Shard + Rerank",
        &addr,
        "POST",
        "/api/v1/search",
        r#"{"query":"ERR-4091-ZK stale revoke access control","fusion_mode":"dbsf","sharded":true,"rerank":true,"k":8,"ef_search":64}"#,
        240,
        8,
    );
    bench_http(
        "POST /api/v1/explain (attribution+α)",
        &addr,
        "POST",
        "/api/v1/explain",
        r#"{"query":"ERR-4091-ZK stale revoke","doc_id":0,"fusion_mode":"dbsf","alpha":0.5}"#,
        240,
        8,
    );
    bench_http(
        "POST /api/v1/pca (2D power-iter)",
        &addr,
        "POST",
        "/api/v1/pca",
        r#"{"query":"ERR-4091-ZK"}"#,
        80,
        4,
    );
    bench_http(
        "GET /api/v1/quant-compare (4-way)",
        &addr,
        "GET",
        "/api/v1/quant-compare",
        "",
        40,
        4,
    );
    bench_http(
        "GET /api/v1/frontier (ef=8..256 median)",
        &addr,
        "GET",
        "/api/v1/frontier",
        "",
        20,
        4,
    );

    let rep = state.engine.read().unwrap().run_eval_suite();
    println!(
        "\n12-Query Eval Summary -> BM25 MRR={:.3} (R@10={:.1}%) | Vector MRR={:.3} (R@10={:.1}%) | RRF MRR={:.3} (R@10={:.1}%) | DBSF MRR={:.3} (R@10={:.1}%)",
        rep.bm25.mrr_at_10, rep.bm25.recall_at_10, rep.vector.mrr_at_10, rep.vector.recall_at_10, rep.hybrid.mrr_at_10, rep.hybrid.recall_at_10, rep.dbsf.mrr_at_10, rep.dbsf.recall_at_10
    );
    let _ = std::fs::remove_file("/tmp/hhe-lt.hnsw");
}
