//! Standalone zero-dependency benchmark CLI (`hnsw-cli`).
//! Usage: hnsw-cli [--dim 64] [--n 2000] [--m 16] [--ef 64]

use std::collections::HashSet;
use std::env;
use std::time::Instant;

use hnsw_hybrid_engine::hnsw::{l2_norm, HnswConfig, HnswIndex, Metric};
use hnsw_hybrid_engine::pq::PqIndex;
use hnsw_hybrid_engine::quant::{BqIndex, Sq8Index};
use hnsw_hybrid_engine::rng::Rng;

fn arg_val(args: &[String], flag: &str, default: usize) -> usize {
    args.windows(2)
        .find(|w| w[0] == flag)
        .and_then(|w| w[1].parse::<usize>().ok())
        .unwrap_or(default)
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let dim = arg_val(&args, "--dim", 64).clamp(8, 512);
    let n = arg_val(&args, "--n", 1600).clamp(64, 50_000);
    let m = arg_val(&args, "--m", 16).clamp(4, 64);
    let ef = arg_val(&args, "--ef", 64).clamp(8, 512);
    let n_q = 40usize;
    let k = 10usize;

    let mut rng = Rng::from_seed(0x1337_cafe_babe);
    let n_clusters = 8usize;
    let mut centroids = Vec::with_capacity(n_clusters);
    for _ in 0..n_clusters {
        let mut c: Vec<f32> = (0..dim).map(|_| rng.next_gaussian()).collect();
        let norm = l2_norm(&c).max(1e-6);
        for x in &mut c {
            *x /= norm;
        }
        centroids.push(c);
    }

    let t_build = Instant::now();
    let mut hnsw = HnswIndex::new(HnswConfig::new(dim, m, 128, Metric::Cosine, 42));
    for i in 0..n {
        let mut v = centroids[i % n_clusters].clone();
        for x in &mut v {
            *x += rng.next_gaussian() * 0.25;
        }
        hnsw.insert(&v).expect("insert ok");
    }
    let build_ms = t_build.elapsed().as_secs_f64() * 1000.0;

    let sq8 = Sq8Index::build(&hnsw);
    let pq = PqIndex::build(&hnsw, 8, 256, 6);
    let bq = BqIndex::build(&hnsw);

    let mut queries = Vec::with_capacity(n_q);
    for _ in 0..n_q {
        let mut q = centroids[rng.gen_range_usize(n_clusters)].clone();
        for x in &mut q {
            *x += rng.next_gaussian() * 0.25;
        }
        queries.push(q);
    }
    let truth: Vec<HashSet<usize>> = queries
        .iter()
        .map(|q| {
            hnsw.exact_search(q, k, |_| true)
                .unwrap()
                .into_iter()
                .map(|(i, _)| i)
                .collect()
        })
        .collect();

    let fp32_bytes = hnsw.vectors.len() * 4;
    println!(
        "# hnsw-cli v3.0.0 Benchmark (n={n}, dim={dim}, M={m}, ef={ef}, build={build_ms:.1}ms)\n"
    );
    println!("| Mode | Vector RAM | Compression | Recall@10 | Avg Latency (µs) | QPS |");
    println!("| --- | ---: | ---: | ---: | ---: | ---: |");

    type BenchFn<'a> = &'a dyn Fn(&[f32]) -> Vec<(usize, f32)>;
    let report = |name: &str, bytes: usize, f: BenchFn<'_>| {
        let t0 = Instant::now();
        let mut rec = 0.0f32;
        for (qi, q) in queries.iter().enumerate() {
            let hits = f(q);
            let matched = hits.iter().filter(|(id, _)| truth[qi].contains(id)).count();
            rec += matched as f32 / truth[qi].len().max(1) as f32;
        }
        let secs = t0.elapsed().as_secs_f64().max(1e-6);
        println!(
            "| {name} | {:.1} KB | {:.1}× | {:.1}% | {:.0} | {:.0} |",
            bytes as f64 / 1024.0,
            fp32_bytes as f64 / bytes.max(1) as f64,
            (rec / n_q as f32) * 100.0,
            (secs * 1e6) / n_q as f64,
            n_q as f64 / secs
        );
    };

    report("FP32 HNSW", fp32_bytes, &|q| {
        hnsw.search(q, k, ef).unwrap().hits
    });
    report("SQ8 + FP32 Rescore (40)", sq8.memory_bytes(), &|q| {
        sq8.search_rescored(&hnsw, q, k, 40)
    });
    report("PQ8x256 ADC + Rescore (80)", pq.memory_bytes(), &|q| {
        pq.search_rescored(&hnsw, q, k, 80)
    });
    report("BQ POPCNT + Rescore (200)", bq.memory_bytes(), &|q| {
        bq.search_rescored(&hnsw, q, k, 200)
    });
}
