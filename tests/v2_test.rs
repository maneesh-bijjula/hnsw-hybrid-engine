use std::fs::OpenOptions;
use std::io::Write;

use hnsw_hybrid_engine::corpus::SEED_DOCS;
use hnsw_hybrid_engine::engine::{HybridEngine, SearchFilter};
use hnsw_hybrid_engine::wal::{append_wal, replay_wal, WalEntry};

#[test]
fn cve_2026_9104_ranks_first_with_bm25_fix_and_dbsf() {
    let eng = HybridEngine::build_seeded(SEED_DOCS);
    let filter = SearchFilter {
        tenant_id: Some("globex".to_string()),
        category: Some("authz".to_string()),
        min_year: Some(2026),
    };
    for mode in ["rrf", "dbsf"] {
        let res = eng
            .search_arena_mode("CVE-2026-9104", mode, 5, 64, 60.0, 0.5, &filter)
            .unwrap();
        assert_eq!(res.filter_strategy, "exact_prefilter");
        assert_eq!(
            res.rrf_hits[0].doc_id,
            2,
            "expected CVE-2026-9104 (doc 2) at #1 for mode={mode}, got {:?}",
            res.rrf_hits
                .iter()
                .map(|h| (h.doc_id, eng.docs[h.doc_id].code_token.clone(), h.rrf_score))
                .collect::<Vec<_>>()
        );
    }

    let rep = eng.run_eval_suite();
    assert!(
        rep.dbsf.mrr_at_10 >= rep.bm25.mrr_at_10 && rep.dbsf.mrr_at_10 >= rep.vector.mrr_at_10,
        "expected DBSF MRR ({:.3}) >= BM25 ({:.3}) and Vector ({:.3})",
        rep.dbsf.mrr_at_10,
        rep.bm25.mrr_at_10,
        rep.vector.mrr_at_10
    );
}

#[test]
fn sq8_and_bq_quantization_compression_and_recall() {
    let eng = HybridEngine::build_seeded(SEED_DOCS);
    let rows = eng.quant_compare();
    assert_eq!(rows.len(), 3);
    let sq8 = &rows[1];
    let bq = &rows[2];

    assert!(
        sq8.compression_ratio >= 3.8,
        "expected SQ8 >= 3.8x compression, got {:.2}x",
        sq8.compression_ratio
    );
    assert!(
        sq8.recall_at_10 >= 95.0,
        "expected SQ8+rescore Recall@10 >= 95%, got {:.1}%",
        sq8.recall_at_10
    );
    assert!(
        bq.compression_ratio >= 24.0,
        "expected BQ >= 24x compression, got {:.2}x",
        bq.compression_ratio
    );
    assert!(
        bq.recall_at_10 >= 70.0,
        "expected BQ+rescore(200) Recall@10 >= 70%, got {:.1}%",
        bq.recall_at_10
    );
}

#[test]
fn wal_replay_recovers_committed_and_skips_torn_or_corrupt_tail() {
    let wal_path = std::env::temp_dir().join(format!("hhe-v2-{}.wal", std::process::id()));
    let _ = std::fs::remove_file(&wal_path);

    let mut eng = HybridEngine::build_seeded(120);
    eng.attach_and_replay_wal(wal_path.clone()).unwrap();
    let added = eng
        .upsert_document(
            "WAL durability test".into(),
            "Crash-safe append-only log recovery verification".into(),
            "acme".into(),
            "storage".into(),
            2026,
            "WAL-9001".into(),
        )
        .unwrap();
    eng.delete_document("doc:0000").unwrap();

    // Append a valid record, then corrupt its tail byte (simulating torn disk write!).
    let before_len = std::fs::metadata(&wal_path).unwrap().len();
    append_wal(
        &wal_path,
        &WalEntry::Delete {
            id_or_ext: "doc:0001".into(),
        },
    )
    .unwrap();
    let mut raw = std::fs::read(&wal_path).unwrap();
    *raw.last_mut().unwrap() ^= 0xff;
    std::fs::write(&wal_path, &raw).unwrap();

    // Also append 5 random truncated bytes.
    let mut f = OpenOptions::new().append(true).open(&wal_path).unwrap();
    f.write_all(&[0xde, 0xad, 0xbe, 0xef, 0x01]).unwrap();
    drop(f);

    let rep = replay_wal(&wal_path).unwrap();
    assert_eq!(
        rep.entries.len(),
        2,
        "only the 2 uncorrupted records should replay"
    );
    assert!(rep.truncated_tail_bytes > (raw.len() as u64 - before_len) as usize);

    // Replay into a fresh engine -> added doc exists, doc:0000 deleted, doc:0001 still alive!
    let mut fresh = HybridEngine::build_seeded(120);
    let count = fresh.attach_and_replay_wal(wal_path.clone()).unwrap();
    assert_eq!(count, 2);
    assert!(fresh.hnsw.deleted[0]);
    assert!(!fresh.hnsw.deleted[1]);
    assert!(fresh.docs.iter().any(|d| d.code_token == added.code_token));

    // Compact -> reclaims tombstone, resets WAL to 0 bytes, saves CRC32C snapshot!
    let snap_path = std::env::temp_dir().join(format!("hhe-v2-{}.hnsw", std::process::id()));
    let cstats = fresh.compact_index(Some(&snap_path)).unwrap();
    assert_eq!(cstats.tombstones_reclaimed, 1);
    assert_eq!(fresh.hnsw.tombstones(), 0);
    assert_eq!(std::fs::metadata(&wal_path).unwrap().len(), 0);
    assert!(cstats.crc32c.unwrap().starts_with("0x"));

    let _ = std::fs::remove_file(&wal_path);
    let _ = std::fs::remove_file(&snap_path);
}
