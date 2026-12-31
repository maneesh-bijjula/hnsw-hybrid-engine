//! Crash-safe append-only Write-Ahead Log (WAL) with CRC32C Castagnoli framing.
//!
//! Record layout:
//!   [len: u32 LE]       byte length of (op + payload)
//!   [op: u8]            1 = UPSERT, 2 = DELETE
//!   [payload: len-1]    UTF-8 encoded mutation fields
//!   [crc32c: u32 LE]    Castagnoli CRC32C over (op + payload)
//!
//! Torn or corrupted tail records are cleanly detected and skipped/truncated on replay.

use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::Path;

use crate::crc::crc32c;

const OP_UPSERT: u8 = 1;
const OP_DELETE: u8 = 2;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WalEntry {
    Upsert {
        title: String,
        body: String,
        tenant_id: String,
        category: String,
        year: u16,
        code_token: String,
    },
    Delete {
        id_or_ext: String,
    },
}

pub struct WalReplayResult {
    pub entries: Vec<WalEntry>,
    pub truncated_tail_bytes: usize,
}

pub fn append_wal(path: &Path, entry: &WalEntry) -> Result<usize, String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| format!("create wal dir: {e}"))?;
        }
    }
    let mut payload = Vec::with_capacity(256);
    match entry {
        WalEntry::Upsert {
            title,
            body,
            tenant_id,
            category,
            year,
            code_token,
        } => {
            payload.push(OP_UPSERT);
            push_str(&mut payload, title);
            push_str(&mut payload, body);
            push_str(&mut payload, tenant_id);
            push_str(&mut payload, category);
            payload.extend_from_slice(&year.to_le_bytes());
            push_str(&mut payload, code_token);
        }
        WalEntry::Delete { id_or_ext } => {
            payload.push(OP_DELETE);
            push_str(&mut payload, id_or_ext);
        }
    }

    let crc = crc32c(&payload);
    let mut frame = Vec::with_capacity(payload.len() + 8);
    frame.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    frame.extend_from_slice(&payload);
    frame.extend_from_slice(&crc.to_le_bytes());

    let mut f = OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .map_err(|e| format!("open wal: {e}"))?;
    f.write_all(&frame).map_err(|e| format!("write wal: {e}"))?;
    f.sync_data().map_err(|e| format!("fsync wal: {e}"))?;
    Ok(frame.len())
}

pub fn replay_wal(path: &Path) -> Result<WalReplayResult, String> {
    if !path.exists() {
        return Ok(WalReplayResult {
            entries: Vec::new(),
            truncated_tail_bytes: 0,
        });
    }
    let mut data = Vec::new();
    let mut f = File::open(path).map_err(|e| format!("open wal: {e}"))?;
    f.read_to_end(&mut data)
        .map_err(|e| format!("read wal: {e}"))?;

    let mut entries = Vec::new();
    let mut pos = 0usize;
    let mut valid_end = 0usize;

    while pos + 4 <= data.len() {
        let len = u32::from_le_bytes(data[pos..pos + 4].try_into().unwrap()) as usize;
        if len == 0 || len > 1_048_576 || pos + 4 + len + 4 > data.len() {
            // Torn or oversized tail record: stop cleanly at valid_end.
            break;
        }
        let payload = &data[pos + 4..pos + 4 + len];
        let expected_crc =
            u32::from_le_bytes(data[pos + 4 + len..pos + 4 + len + 4].try_into().unwrap());
        if crc32c(payload) != expected_crc {
            // Corrupted tail checksum: halt replay cleanly.
            break;
        }
        match decode_entry(payload) {
            Ok(e) => {
                entries.push(e);
                pos += 4 + len + 4;
                valid_end = pos;
            }
            Err(_) => break,
        }
    }

    let truncated_tail_bytes = data.len().saturating_sub(valid_end);
    Ok(WalReplayResult {
        entries,
        truncated_tail_bytes,
    })
}

pub fn truncate_wal(path: &Path) -> Result<(), String> {
    if path.exists() {
        let f = File::create(path).map_err(|e| format!("truncate wal: {e}"))?;
        f.sync_all().map_err(|e| format!("fsync wal: {e}"))?;
    }
    Ok(())
}

fn push_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u32).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

fn read_str(data: &[u8], pos: &mut usize) -> Result<String, String> {
    if *pos + 4 > data.len() {
        return Err("truncated wal string len".to_string());
    }
    let n = u32::from_le_bytes(data[*pos..*pos + 4].try_into().unwrap()) as usize;
    *pos += 4;
    if *pos + n > data.len() {
        return Err("truncated wal string bytes".to_string());
    }
    let s = std::str::from_utf8(&data[*pos..*pos + n])
        .map_err(|_| "invalid wal utf8".to_string())?
        .to_string();
    *pos += n;
    Ok(s)
}

fn decode_entry(payload: &[u8]) -> Result<WalEntry, String> {
    if payload.is_empty() {
        return Err("empty wal payload".to_string());
    }
    let op = payload[0];
    let mut pos = 1usize;
    match op {
        OP_UPSERT => {
            let title = read_str(payload, &mut pos)?;
            let body = read_str(payload, &mut pos)?;
            let tenant_id = read_str(payload, &mut pos)?;
            let category = read_str(payload, &mut pos)?;
            if pos + 2 > payload.len() {
                return Err("truncated wal year".to_string());
            }
            let year = u16::from_le_bytes(payload[pos..pos + 2].try_into().unwrap());
            pos += 2;
            let code_token = read_str(payload, &mut pos)?;
            Ok(WalEntry::Upsert {
                title,
                body,
                tenant_id,
                category,
                year,
                code_token,
            })
        }
        OP_DELETE => Ok(WalEntry::Delete {
            id_or_ext: read_str(payload, &mut pos)?,
        }),
        _ => Err(format!("unknown wal opcode {op}")),
    }
}
