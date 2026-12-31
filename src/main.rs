use std::env;
use std::path::PathBuf;
use std::sync::{Arc, RwLock};

use hnsw_hybrid_engine::corpus::SEED_DOCS;
use hnsw_hybrid_engine::engine::HybridEngine;
use hnsw_hybrid_engine::http::{serve, AppState, ServerConfig};

fn main() {
    let port = env::var("HHE_PORT")
        .or_else(|_| env::var("PORT"))
        .ok()
        .and_then(|s| s.parse::<u16>().ok())
        .unwrap_or(8095);

    let admin_key = env::var("HHE_ADMIN_KEY")
        .unwrap_or_default()
        .trim()
        .to_string();
    let allowed_origins = env::var("HHE_ALLOWED_ORIGINS")
        .unwrap_or_default()
        .split(',')
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect();

    let snapshot_path = PathBuf::from(
        env::var("HHE_SNAPSHOT_PATH").unwrap_or_else(|_| "data/index.hnsw".to_string()),
    );
    let wal_path = snapshot_path.with_extension("wal");

    let web_dir = ["web/dist", "../web/dist", "/app/web/dist"]
        .iter()
        .map(PathBuf::from)
        .find(|p| p.is_dir());

    let doc_count = env::var("HHE_SEED_DOCS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(SEED_DOCS)
        .clamp(64, 20_000);

    let mut engine = HybridEngine::build_seeded(doc_count);
    match engine.attach_and_replay_wal(wal_path.clone()) {
        Ok(n) if n > 0 => eprintln!("replayed {n} WAL record(s) from {}", wal_path.display()),
        Ok(_) => {}
        Err(e) => eprintln!("warning: WAL replay skipped: {e}"),
    }
    eprintln!(
        "built HNSW+BM25 index: docs={} dim={} edges={} layers={} build_ms={:.1}",
        engine.hnsw.live_count(),
        engine.hnsw.config.dim,
        engine.hnsw.edge_count(),
        engine.hnsw.max_layer + 1,
        engine.build_time_ms
    );

    let state = Arc::new(AppState {
        engine: RwLock::new(engine),
        cfg: ServerConfig {
            port,
            admin_key,
            allowed_origins,
            snapshot_path,
            web_dir,
            access_log: true,
        },
        req_seq: Default::default(),
        http_requests_total: Default::default(),
    });

    if let Err(e) = serve(state) {
        eprintln!("server exited with error: {e}");
        std::process::exit(1);
    }
}
