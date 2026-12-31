use hnsw_hybrid_engine::autotune::autotune;
use hnsw_hybrid_engine::corpus::{encode_text, SEED_DOCS};
use hnsw_hybrid_engine::engine::{HybridEngine, SearchFilter};
use hnsw_hybrid_engine::explain::{compute_pca_2d, explain_rank};

#[test]
fn pq8x256_adc_achieves_32x_compression_and_strong_recall() {
    let eng = HybridEngine::build_seeded(SEED_DOCS);
    let rows = eng.quant_compare();
    assert_eq!(rows.len(), 4);
    let pq = &rows[2];
    assert!(
        pq.compression_ratio >= 30.0,
        "expected PQ8x256 >= 30x compression, got {:.2}x",
        pq.compression_ratio
    );
    assert!(
        pq.recall_at_10 >= 80.0,
        "expected PQ8x256 ADC+rescore Recall@10 >= 80%, got {:.1}%",
        pq.recall_at_10
    );
}

#[test]
fn sharded_parallel_scatter_gather_and_stage3_rerank() {
    let eng = HybridEngine::build_seeded(SEED_DOCS);
    let res = eng
        .search_arena_v3(
            "ERR-4091-ZK stale cache",
            "dbsf",
            true,
            true,
            6,
            64,
            60.0,
            0.5,
            &SearchFilter::default(),
        )
        .unwrap();
    assert!(res.sharded);
    assert_eq!(res.shard_latencies_us.len(), 4);
    assert!(res.skew_ratio >= 1.0);
    assert!(res.reranked);
    assert_eq!(res.rrf_hits[0].doc_id, 0);
    assert!(res.rerank_signals[0].contains(&"code_anchor"));
}

#[test]
fn explain_rank_attribution_and_pca_2d_projection() {
    let eng = HybridEngine::build_seeded(SEED_DOCS);
    let rep = explain_rank(
        &eng,
        "ERR-4091-ZK stale revoke",
        0,
        "dbsf",
        0.5,
        60.0,
        &SearchFilter::default(),
    )
    .unwrap();
    assert_eq!(rep.current_rank, Some(1));
    assert!(rep.bm25_score > 10.0);
    assert!(!rep.topic_contribs.is_empty());
    assert!(rep.summary.contains("#1"));

    let qvec = encode_text("ERR-4091-ZK stale revoke", &eng.centroids);
    let pca = compute_pca_2d(&eng, &qvec, &[0, 1, 2], 160);
    assert!(pca.query_x.abs() <= 1.01 && pca.query_y.abs() <= 1.01);
    assert!(pca.points.len() >= 160);
    assert!(pca
        .points
        .iter()
        .any(|p| p.doc_id == 0 && p.retrieved_rank == Some(1)));
}

#[test]
fn autotune_selects_min_ram_sla_config() {
    let eng = HybridEngine::build_seeded(SEED_DOCS);
    let rep = autotune(&eng, 95.0, 2000.0);
    assert!(rep.sla_met);
    assert!(rep.recommended.recall_at_10 >= 95.0);
    assert!(rep.candidates.len() >= 10);
}
