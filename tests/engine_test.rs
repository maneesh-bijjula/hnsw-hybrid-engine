use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::{Arc, RwLock};
use std::thread;
use std::time::Duration;

use hnsw_hybrid_engine::corpus::{encode_text, SEED_DOCS};
use hnsw_hybrid_engine::engine::{HybridEngine, SearchFilter};
use hnsw_hybrid_engine::hnsw::{HnswConfig, HnswIndex, Metric};
use hnsw_hybrid_engine::http::{handle_connection, AppState, ServerConfig};
use hnsw_hybrid_engine::json::Json;
use hnsw_hybrid_engine::persistence::{
    decode_snapshot, encode_snapshot, load_snapshot, save_snapshot,
};
use hnsw_hybrid_engine::rng::Rng;

#[test]
fn hnsw_recall_against_exact_oracle_cosine_and_l2() {
    for metric in [Metric::Cosine, Metric::L2] {
        let mut rng = Rng::from_seed(0xabc123);
        let dim = 32;
        let n = 400;
        let mut idx = HnswIndex::new(HnswConfig::new(dim, 16, 128, metric, 42));
        for _ in 0..n {
            let v: Vec<f32> = (0..dim).map(|_| rng.next_gaussian()).collect();
            idx.insert(&v).unwrap();
        }
        let mut hits = 0usize;
        let mut total = 0usize;
        for _ in 0..25 {
            let q: Vec<f32> = (0..dim).map(|_| rng.next_gaussian()).collect();
            let truth: Vec<usize> = idx
                .exact_search(&q, 10, |_| true)
                .unwrap()
                .into_iter()
                .map(|(i, _)| i)
                .collect();
            let approx = idx.search(&q, 10, 128).unwrap();
            for (id, _) in approx.hits {
                if truth.contains(&id) {
                    hits += 1;
                }
            }
            total += truth.len();
        }
        let recall = hits as f32 / total as f32;
        assert!(
            recall >= 0.90,
            "expected >= 90% recall for {:?}, got {:.3}",
            metric,
            recall
        );
    }
}

#[test]
fn hybrid_eval_suite_and_exact_id_rescue() {
    let eng = HybridEngine::build_seeded(SEED_DOCS);
    let rep = eng.run_eval_suite();
    assert_eq!(rep.cases.len(), 12);
    // Exact error ID "ERR-4091-ZK" must hit doc 0 at rank 1 in hybrid arena!
    let arena = eng
        .search_arena("ERR-4091-ZK", 8, 64, 60.0, 0.5, &SearchFilter::default())
        .unwrap();
    assert_eq!(arena.rrf_hits[0].doc_id, 0);
    assert!(
        rep.hybrid.mrr_at_10 >= rep.bm25.mrr_at_10 && rep.hybrid.mrr_at_10 >= rep.vector.mrr_at_10,
        "expected hybrid MRR ({:.3}) >= bm25 ({:.3}) and vector ({:.3})",
        rep.hybrid.mrr_at_10,
        rep.bm25.mrr_at_10,
        rep.vector.mrr_at_10
    );
}

#[test]
fn selective_prefilter_and_tenant_isolation() {
    let eng = HybridEngine::build_seeded(SEED_DOCS);
    // Narrow tenant+category+min_year triggers exact_prefilter or strictly enforces tenant_id.
    let filter = SearchFilter {
        tenant_id: Some("globex".to_string()),
        category: Some("authz".to_string()),
        min_year: Some(2026),
    };
    let res = eng
        .search_arena(
            "CVE-2026-9104 cross tenant filter",
            8,
            64,
            60.0,
            0.5,
            &filter,
        )
        .unwrap();
    assert_eq!(res.filter_strategy, "exact_prefilter");
    assert!(!res.rrf_hits.is_empty());
    for h in &res.rrf_hits {
        assert_eq!(eng.docs[h.doc_id].tenant_id, "globex");
        assert_eq!(eng.docs[h.doc_id].category, "authz");
        assert!(eng.docs[h.doc_id].year >= 2026);
    }
    assert_eq!(res.rrf_hits[0].doc_id, 2);
}

#[test]
fn tombstone_delete_hides_doc_across_vector_and_bm25() {
    let mut eng = HybridEngine::build_seeded(200);
    let id = eng.delete_document("doc:0000").unwrap();
    assert_eq!(id, 0);
    let res = eng
        .search_arena("ERR-4091-ZK", 10, 64, 60.0, 0.5, &SearchFilter::default())
        .unwrap();
    assert!(res.rrf_hits.iter().all(|h| h.doc_id != 0));
    assert!(res.bm25_hits.iter().all(|(d, _, _)| *d != 0));
    assert!(res.vector_hits.iter().all(|(d, _)| *d != 0));
    assert_eq!(eng.hnsw.tombstones(), 1);
}

#[test]
fn snapshot_roundtrip_and_crc32c_bit_flip_detection() {
    let eng = HybridEngine::build_seeded(160);
    let mut bytes = encode_snapshot(&eng.hnsw, &eng.docs);
    let (loaded, docs, _crc) = decode_snapshot(&bytes).unwrap();
    assert_eq!(loaded.live_count(), eng.hnsw.live_count());
    assert_eq!(docs.len(), eng.docs.len());

    let q = encode_text("ERR-4091-ZK revoke", &eng.centroids);
    let r_orig = eng.hnsw.search(&q, 5, 64).unwrap();
    let r_load = loaded.search(&q, 5, 64).unwrap();
    assert_eq!(r_orig.hits[0].0, r_load.hits[0].0);

    // Flip 1 single bit in the body -> CRC32C must reject!
    bytes[50] ^= 0x01;
    let err = decode_snapshot(&bytes).unwrap_err();
    assert!(err.contains("CRC32C mismatch"), "unexpected error: {err}");

    // Save/load via atomic filesystem rename.
    let tmp = std::env::temp_dir().join(format!("hhe-snap-{}.hnsw", std::process::id()));
    let stats = save_snapshot(&tmp, &eng.hnsw, &eng.docs).unwrap();
    let (fs_idx, fs_docs, _) = load_snapshot(&tmp).unwrap();
    assert_eq!(fs_docs.len(), stats.docs);
    assert_eq!(fs_idx.edge_count(), stats.edges);
    let _ = std::fs::remove_file(&tmp);
}

#[test]
fn json_parser_strictness_and_depth_guard() {
    let parsed =
        Json::parse(r#"{"msg":"hello \"world\" \u0041","nums":[1,-2.5,3e2],"ok":true,"nil":null}"#)
            .unwrap();
    assert_eq!(
        parsed.get("msg").unwrap().as_str().unwrap(),
        "hello \"world\" A"
    );
    assert!(parsed.get("ok").unwrap().as_bool().unwrap());
    assert!(Json::parse(r#"{"a":1} trailing"#).is_err());

    let mut deep = String::new();
    for _ in 0..40 {
        deep.push('[');
    }
    for _ in 0..40 {
        deep.push(']');
    }
    assert!(Json::parse(&deep).is_err());
}

#[test]
fn http_api_auth_and_metrics_end_to_end() {
    let eng = HybridEngine::build_seeded(120);
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap().to_string();
    let state = Arc::new(AppState {
        engine: RwLock::new(eng),
        cfg: ServerConfig {
            port: 0,
            admin_key: "secret-key".to_string(),
            allowed_origins: vec!["http://localhost:5173".to_string()],
            snapshot_path: PathBuf::from("/tmp/hhe-http-test.hnsw"),
            web_dir: None,
            access_log: false,
        },
        req_seq: Default::default(),
        http_requests_total: Default::default(),
    });
    let st_srv = Arc::clone(&state);
    thread::spawn(move || {
        for conn in listener.incoming().take(5).flatten() {
            let st = Arc::clone(&st_srv);
            let _ = handle_connection(conn, &st);
        }
    });
    thread::sleep(Duration::from_millis(30));

    let send = |raw: &str| -> String {
        let mut s = TcpStream::connect(&addr).unwrap();
        s.write_all(raw.as_bytes()).unwrap();
        let mut out = String::new();
        s.read_to_string(&mut out).unwrap();
        out
    };

    let hz = send("GET /healthz HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
    assert!(hz.starts_with("HTTP/1.1 200 OK"), "{hz}");
    assert!(hz.contains("\"version\":\"2.0.0\""));

    let unauth = send("GET /metrics HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
    assert!(unauth.starts_with("HTTP/1.1 401"), "{unauth}");

    let auth = send("GET /metrics HTTP/1.1\r\nHost: localhost\r\nX-Admin-Key: secret-key\r\nConnection: close\r\n\r\n");
    assert!(
        auth.starts_with("HTTP/1.1 200 OK") && auth.contains("hhe_docs_live 120"),
        "{auth}"
    );

    let body = r#"{"query":"ERR-4091-ZK","k":5,"ef_search":64}"#;
    let sr = send(&format!(
        "POST /api/v1/search HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        body.len(),
        body
    ));
    assert!(
        sr.starts_with("HTTP/1.1 200 OK") && sr.contains("ERR-4091-ZK"),
        "{sr}"
    );

    let upsert = r#"{"title":"Custom Rust Note","body":"Zero-dep HNSW indexing test","tenant_id":"acme","category":"search","code_token":"CST-001"}"#;
    let cr = send(&format!(
        "POST /api/v1/documents HTTP/1.1\r\nHost: localhost\r\nX-Admin-Key: secret-key\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        upsert.len(),
        upsert
    ));
    assert!(cr.starts_with("HTTP/1.1 201 Created"), "{cr}");
}
