//! Atomic versioned binary snapshot format with CRC32C Castagnoli integrity trailer.
//!
//! Layout:
//!   [0..4]   magic "HNSW"
//!   [4..8]   format version (u32 LE = 1)
//!   [8..12]  dim (u32 LE)
//!   [12..16] M (u32 LE)
//!   [16..20] ef_construction (u32 LE)
//!   [20]     metric code (u8)
//!   [21]     has_entry (u8)
//!   [22..26] entry_point (u32 LE)
//!   [26..30] max_layer (u32 LE)
//!   [30..34] doc_count (u32 LE)
//!   [body]   vectors (f32 LE) + graph adjacency lists + UTF-8 document records
//!   [last 4] CRC32C (u32 LE) over everything before the trailer

use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::Path;

use crate::corpus::Document;
use crate::crc::crc32c;
use crate::hnsw::{HnswConfig, HnswIndex, Metric};

const MAGIC: &[u8; 4] = b"HNSW";
const VERSION: u32 = 1;

pub struct SnapshotStats {
    pub bytes: usize,
    pub crc32c_hex: String,
    pub docs: usize,
    pub edges: usize,
}

pub fn save_snapshot(
    path: &Path,
    index: &HnswIndex,
    docs: &[Document],
) -> Result<SnapshotStats, String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| format!("create dir: {e}"))?;
        }
    }
    let bytes = encode_snapshot(index, docs);
    let crc = u32::from_le_bytes(bytes[bytes.len() - 4..].try_into().unwrap());

    let tmp_path = path.with_extension("tmp");
    {
        let mut f = File::create(&tmp_path).map_err(|e| format!("create temp snapshot: {e}"))?;
        f.write_all(&bytes)
            .map_err(|e| format!("write snapshot: {e}"))?;
        f.sync_all().map_err(|e| format!("fsync snapshot: {e}"))?;
    }
    fs::rename(&tmp_path, path).map_err(|e| format!("rename snapshot: {e}"))?;

    Ok(SnapshotStats {
        bytes: bytes.len(),
        crc32c_hex: format!("0x{:08x}", crc),
        docs: docs.len(),
        edges: index.edge_count(),
    })
}

pub fn load_snapshot(path: &Path) -> Result<(HnswIndex, Vec<Document>, String), String> {
    let mut bytes = Vec::new();
    let mut f = File::open(path).map_err(|e| format!("open snapshot: {e}"))?;
    f.read_to_end(&mut bytes)
        .map_err(|e| format!("read snapshot: {e}"))?;
    decode_snapshot(&bytes)
}

pub fn encode_snapshot(index: &HnswIndex, docs: &[Document]) -> Vec<u8> {
    let mut buf = Vec::with_capacity(index.memory_bytes_approx() + docs.len() * 200 + 64);
    buf.extend_from_slice(MAGIC);
    push_u32(&mut buf, VERSION);
    push_u32(&mut buf, index.config.dim as u32);
    push_u32(&mut buf, index.config.m as u32);
    push_u32(&mut buf, index.config.ef_construction as u32);
    buf.push(index.config.metric.code());
    match index.entry_point {
        Some(ep) => {
            buf.push(1);
            push_u32(&mut buf, ep as u32);
        }
        None => {
            buf.push(0);
            push_u32(&mut buf, 0);
        }
    }
    push_u32(&mut buf, index.max_layer as u32);
    push_u32(&mut buf, docs.len() as u32);

    // Vectors
    push_u32(&mut buf, index.vectors.len() as u32);
    for &x in &index.vectors {
        buf.extend_from_slice(&x.to_le_bytes());
    }

    // Graph nodes & adjacency lists
    push_u32(&mut buf, index.levels.len() as u32);
    for i in 0..index.levels.len() {
        buf.push(if index.deleted[i] { 1 } else { 0 });
        buf.push(index.levels[i] as u8);
        for layer in &index.neighbors[i] {
            push_u32(&mut buf, layer.len() as u32);
            for &nb in layer {
                push_u32(&mut buf, nb as u32);
            }
        }
    }

    // Document payloads
    for d in docs {
        push_str(&mut buf, &d.external_id);
        push_str(&mut buf, &d.title);
        push_str(&mut buf, &d.body);
        push_str(&mut buf, &d.tenant_id);
        push_str(&mut buf, &d.category);
        buf.extend_from_slice(&d.year.to_le_bytes());
        push_str(&mut buf, &d.code_token);
    }

    let crc = crc32c(&buf);
    push_u32(&mut buf, crc);
    buf
}

pub fn decode_snapshot(bytes: &[u8]) -> Result<(HnswIndex, Vec<Document>, String), String> {
    if bytes.len() < 38 {
        return Err("snapshot truncated (< 38 bytes)".to_string());
    }
    let body = &bytes[..bytes.len() - 4];
    let expected_crc = u32::from_le_bytes(bytes[bytes.len() - 4..].try_into().unwrap());
    let actual_crc = crc32c(body);
    if expected_crc != actual_crc {
        return Err(format!(
            "CRC32C mismatch: expected 0x{:08x}, computed 0x{:08x} (snapshot corrupted)",
            expected_crc, actual_crc
        ));
    }

    let mut r = Reader { data: body, pos: 0 };
    if r.take(4)? != MAGIC {
        return Err("invalid snapshot magic".to_string());
    }
    let ver = r.read_u32()?;
    if ver != VERSION {
        return Err(format!("unsupported snapshot version {ver}"));
    }
    let dim = r.read_u32()? as usize;
    let m = r.read_u32()? as usize;
    let ef_c = r.read_u32()? as usize;
    let metric = Metric::from_code(r.read_u8()?);
    let has_entry = r.read_u8()? == 1;
    let ep_val = r.read_u32()? as usize;
    let max_layer = r.read_u32()? as usize;
    let doc_count = r.read_u32()? as usize;

    let vec_len = r.read_u32()? as usize;
    if vec_len > 64_000_000 {
        return Err("snapshot vector section exceeds sanity bound".to_string());
    }
    let mut vectors = Vec::with_capacity(vec_len);
    for _ in 0..vec_len {
        let b = r.take(4)?;
        vectors.push(f32::from_le_bytes(b.try_into().unwrap()));
    }

    let node_count = r.read_u32()? as usize;
    let mut levels = Vec::with_capacity(node_count);
    let mut deleted = Vec::with_capacity(node_count);
    let mut neighbors = Vec::with_capacity(node_count);
    for _ in 0..node_count {
        deleted.push(r.read_u8()? == 1);
        let lvl = r.read_u8()? as usize;
        levels.push(lvl);
        let mut layers = Vec::with_capacity(lvl + 1);
        for _ in 0..=lvl {
            let deg = r.read_u32()? as usize;
            if deg > 4096 {
                return Err("snapshot adjacency degree exceeds sanity bound".to_string());
            }
            let mut adj = Vec::with_capacity(deg);
            for _ in 0..deg {
                adj.push(r.read_u32()? as usize);
            }
            layers.push(adj);
        }
        neighbors.push(layers);
    }

    let mut docs = Vec::with_capacity(doc_count);
    for id in 0..doc_count {
        let external_id = r.read_str()?;
        let title = r.read_str()?;
        let body = r.read_str()?;
        let tenant_id = r.read_str()?;
        let category = r.read_str()?;
        let yb = r.take(2)?;
        let year = u16::from_le_bytes(yb.try_into().unwrap());
        let code_token = r.read_str()?;
        docs.push(Document {
            id,
            external_id,
            title,
            body,
            tenant_id,
            category,
            year,
            code_token,
        });
    }

    let cfg = HnswConfig::new(dim, m, ef_c, metric, 42);
    let entry_point = if has_entry { Some(ep_val) } else { None };
    let idx = HnswIndex::from_raw(
        cfg,
        vectors,
        levels,
        neighbors,
        deleted,
        entry_point,
        max_layer,
    );
    Ok((idx, docs, format!("0x{:08x}", actual_crc)))
}

fn push_u32(buf: &mut Vec<u8>, v: u32) {
    buf.extend_from_slice(&v.to_le_bytes());
}

fn push_str(buf: &mut Vec<u8>, s: &str) {
    push_u32(buf, s.len() as u32);
    buf.extend_from_slice(s.as_bytes());
}

struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        if self.pos + n > self.data.len() {
            return Err("unexpected EOF in snapshot".to_string());
        }
        let s = &self.data[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }

    fn read_u8(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }

    fn read_u32(&mut self) -> Result<u32, String> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes(b.try_into().unwrap()))
    }

    fn read_str(&mut self) -> Result<String, String> {
        let n = self.read_u32()? as usize;
        if n > 1_048_576 {
            return Err("snapshot string exceeds 1MB bound".to_string());
        }
        let b = self.take(n)?;
        String::from_utf8(b.to_vec()).map_err(|_| "invalid UTF-8 in snapshot".to_string())
    }
}
