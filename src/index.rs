use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Instant, UNIX_EPOCH};

use crate::bm25::Bm25Index;
use crate::chunker::chunk_document;
use crate::embed::{EMBED_DIM, embed_text};
use crate::text::fnv1a_64;

const MAGIC: &[u8; 4] = b"RLRG";
const FORMAT_VERSION: u32 = 1;

#[derive(Debug, Clone)]
pub struct FileEntry {
    pub path: String,
    pub mtime_secs: u64,
    pub mtime_nanos: u32,
    pub file_size: u64,
}

#[derive(Debug, Clone)]
pub struct ChunkEntry {
    pub file_id: u32,
    pub start_line: u32,
    pub end_line: u32,
    pub text: String,
    pub embedding: [f32; EMBED_DIM],
}

#[derive(Debug, Clone, Default)]
pub struct IndexStats {
    pub added: usize,
    pub updated: usize,
    pub unchanged: usize,
    pub removed: usize,
    pub skipped_non_utf8: usize,
    pub total_files: usize,
    pub total_chunks: usize,
    pub elapsed_ms: f64,
}

#[derive(Debug, Clone)]
pub struct RagIndex {
    pub chunk_lines: usize,
    pub overlap: usize,
    pub files: Vec<FileEntry>,
    pub chunks: Vec<ChunkEntry>,
    pub bm25: Bm25Index,
}

impl RagIndex {
    pub fn new(chunk_lines: usize, overlap: usize) -> Self {
        Self {
            chunk_lines,
            overlap,
            files: Vec::new(),
            chunks: Vec::new(),
            bm25: Bm25Index::default(),
        }
    }

    pub fn rebuild_bm25(&mut self) {
        let refs: Vec<&str> = self.chunks.iter().map(|c| c.text.as_str()).collect();
        self.bm25 = Bm25Index::build(&refs);
    }

    pub fn update_from_paths(&mut self, discovered_paths: &[PathBuf]) -> IndexStats {
        let t0 = Instant::now();
        let mut stats = IndexStats::default();

        // Map existing files -> (FileEntry, Vec<ChunkEntry>)
        let mut old_chunks_by_file: HashMap<u32, Vec<ChunkEntry>> = HashMap::new();
        for c in std::mem::take(&mut self.chunks) {
            old_chunks_by_file.entry(c.file_id).or_default().push(c);
        }
        let mut old_by_path: HashMap<String, (FileEntry, Vec<ChunkEntry>)> = HashMap::new();
        for (idx, f) in std::mem::take(&mut self.files).into_iter().enumerate() {
            let cs = old_chunks_by_file.remove(&(idx as u32)).unwrap_or_default();
            old_by_path.insert(f.path.clone(), (f, cs));
        }

        let mut seen_paths = HashSet::with_capacity(discovered_paths.len());
        let mut new_files = Vec::with_capacity(discovered_paths.len());
        let mut new_chunks = Vec::new();

        for path in discovered_paths {
            let norm_path = normalize_path_str(path);
            if !seen_paths.insert(norm_path.clone()) {
                continue;
            }
            let Ok(meta) = fs::metadata(path) else {
                continue;
            };
            let file_size = meta.len();
            let (mtime_secs, mtime_nanos) = meta
                .modified()
                .ok()
                .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                .map(|d| (d.as_secs(), d.subsec_nanos()))
                .unwrap_or((0, 0));

            if let Some((old_entry, old_cs)) = old_by_path.remove(&norm_path) {
                if old_entry.mtime_secs == mtime_secs
                    && old_entry.mtime_nanos == mtime_nanos
                    && old_entry.file_size == file_size
                {
                    let file_id = new_files.len() as u32;
                    new_files.push(old_entry);
                    for mut c in old_cs {
                        c.file_id = file_id;
                        new_chunks.push(c);
                    }
                    stats.unchanged += 1;
                    continue;
                }
                if let Ok(content) = fs::read_to_string(path) {
                    let file_id = new_files.len() as u32;
                    new_files.push(FileEntry {
                        path: norm_path,
                        mtime_secs,
                        mtime_nanos,
                        file_size,
                    });
                    append_file_chunks(
                        file_id,
                        &content,
                        self.chunk_lines,
                        self.overlap,
                        &mut new_chunks,
                    );
                    stats.updated += 1;
                } else {
                    stats.skipped_non_utf8 += 1;
                }
                continue;
            }

            if let Ok(content) = fs::read_to_string(path) {
                let file_id = new_files.len() as u32;
                new_files.push(FileEntry {
                    path: norm_path,
                    mtime_secs,
                    mtime_nanos,
                    file_size,
                });
                append_file_chunks(
                    file_id,
                    &content,
                    self.chunk_lines,
                    self.overlap,
                    &mut new_chunks,
                );
                stats.added += 1;
            } else {
                stats.skipped_non_utf8 += 1;
            }
        }

        stats.removed = old_by_path.len();
        self.files = new_files;
        self.chunks = new_chunks;
        self.rebuild_bm25();

        stats.total_files = self.files.len();
        stats.total_chunks = self.chunks.len();
        stats.elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        stats
    }

    pub fn save_to_bytes(&self) -> Vec<u8> {
        let mut payload = Vec::with_capacity(self.chunks.len() * (EMBED_DIM * 4 + 128));
        push_u32(&mut payload, self.chunk_lines as u32);
        push_u32(&mut payload, self.overlap as u32);
        push_u32(&mut payload, self.files.len() as u32);
        for f in &self.files {
            push_str(&mut payload, &f.path);
            push_u64(&mut payload, f.mtime_secs);
            push_u32(&mut payload, f.mtime_nanos);
            push_u64(&mut payload, f.file_size);
        }
        push_u32(&mut payload, self.chunks.len() as u32);
        for c in &self.chunks {
            push_u32(&mut payload, c.file_id);
            push_u32(&mut payload, c.start_line);
            push_u32(&mut payload, c.end_line);
            push_str(&mut payload, &c.text);
            for &v in &c.embedding {
                payload.extend_from_slice(&v.to_le_bytes());
            }
        }

        let checksum = fnv1a_64(&payload);
        let mut out = Vec::with_capacity(16 + payload.len());
        out.extend_from_slice(MAGIC);
        push_u32(&mut out, FORMAT_VERSION);
        push_u64(&mut out, checksum);
        out.extend_from_slice(&payload);
        out
    }

    pub fn load_from_bytes(data: &[u8]) -> Result<Self, String> {
        if data.len() < 16 {
            return Err("index file truncated (<16 bytes)".to_string());
        }
        if &data[0..4] != MAGIC {
            return Err("invalid index magic (expected RLRG)".to_string());
        }
        let version = read_u32_at(data, 4)?;
        if version != FORMAT_VERSION {
            return Err(format!("unsupported index version: {version}"));
        }
        let expected_sum = read_u64_at(data, 8)?;
        let payload = &data[16..];
        let actual_sum = fnv1a_64(payload);
        if actual_sum != expected_sum {
            return Err(format!(
                "index checksum mismatch: expected {expected_sum:016x}, got {actual_sum:016x}"
            ));
        }

        let mut pos = 0usize;
        let chunk_lines = read_u32(payload, &mut pos)? as usize;
        let overlap = read_u32(payload, &mut pos)? as usize;
        let num_files = read_u32(payload, &mut pos)? as usize;
        let max_files = payload.len() / 24 + 1;
        let mut files = Vec::with_capacity(num_files.min(max_files));
        for _ in 0..num_files {
            let path = read_str(payload, &mut pos)?;
            let mtime_secs = read_u64(payload, &mut pos)?;
            let mtime_nanos = read_u32(payload, &mut pos)?;
            let file_size = read_u64(payload, &mut pos)?;
            files.push(FileEntry {
                path,
                mtime_secs,
                mtime_nanos,
                file_size,
            });
        }
        let num_chunks = read_u32(payload, &mut pos)? as usize;
        let min_chunk_bytes = 16 + EMBED_DIM * 4;
        let max_chunks = payload.len() / min_chunk_bytes + 1;
        let mut chunks = Vec::with_capacity(num_chunks.min(max_chunks));
        for _ in 0..num_chunks {
            let file_id = read_u32(payload, &mut pos)?;
            if (file_id as usize) >= files.len() {
                return Err(format!(
                    "corrupt index: chunk file_id {file_id} out of bounds (files={})",
                    files.len()
                ));
            }
            let start_line = read_u32(payload, &mut pos)?;
            let end_line = read_u32(payload, &mut pos)?;
            let text = read_str(payload, &mut pos)?;
            let mut embedding = [0.0f32; EMBED_DIM];
            for slot in &mut embedding {
                *slot = read_f32(payload, &mut pos)?;
            }
            chunks.push(ChunkEntry {
                file_id,
                start_line,
                end_line,
                text,
                embedding,
            });
        }
        if pos != payload.len() {
            return Err(format!(
                "corrupt index: unexpected trailing bytes (parsed={pos}, total={})",
                payload.len()
            ));
        }

        let mut idx = Self {
            chunk_lines,
            overlap,
            files,
            chunks,
            bm25: Bm25Index::default(),
        };
        idx.rebuild_bm25();
        Ok(idx)
    }

    pub fn save_to_path(&self, path: &Path) -> Result<(), String> {
        let bytes = self.save_to_bytes();
        fs::write(path, bytes).map_err(|e| format!("failed to write index {}: {e}", path.display()))
    }

    pub fn load_from_path(path: &Path) -> Result<Self, String> {
        let bytes = fs::read(path).map_err(|e| format!("failed to read index {}: {e}", path.display()))?;
        Self::load_from_bytes(&bytes)
    }
}

fn append_file_chunks(
    file_id: u32,
    content: &str,
    chunk_lines: usize,
    overlap: usize,
    out: &mut Vec<ChunkEntry>,
) {
    for ch in chunk_document(content, chunk_lines, overlap) {
        let embedding = embed_text(&ch.text);
        out.push(ChunkEntry {
            file_id,
            start_line: ch.start_line as u32,
            end_line: ch.end_line as u32,
            text: ch.text,
            embedding,
        });
    }
}

fn normalize_path_str(path: &Path) -> String {
    let abs = fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    let s = abs.to_string_lossy().replace('\\', "/");
    s.strip_prefix("//?/").unwrap_or(&s).to_string()
}

fn push_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn push_u64(out: &mut Vec<u8>, v: u64) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn push_str(out: &mut Vec<u8>, s: &str) {
    push_u32(out, s.len() as u32);
    out.extend_from_slice(s.as_bytes());
}

fn read_u32_at(data: &[u8], offset: usize) -> Result<u32, String> {
    let slice = data
        .get(offset..offset + 4)
        .ok_or("unexpected EOF reading u32")?;
    Ok(u32::from_le_bytes(slice.try_into().unwrap()))
}

fn read_u64_at(data: &[u8], offset: usize) -> Result<u64, String> {
    let slice = data
        .get(offset..offset + 8)
        .ok_or("unexpected EOF reading u64")?;
    Ok(u64::from_le_bytes(slice.try_into().unwrap()))
}

fn read_u32(data: &[u8], pos: &mut usize) -> Result<u32, String> {
    let v = read_u32_at(data, *pos)?;
    *pos += 4;
    Ok(v)
}

fn read_u64(data: &[u8], pos: &mut usize) -> Result<u64, String> {
    let v = read_u64_at(data, *pos)?;
    *pos += 8;
    Ok(v)
}

fn read_f32(data: &[u8], pos: &mut usize) -> Result<f32, String> {
    let slice = data
        .get(*pos..*pos + 4)
        .ok_or("unexpected EOF reading f32")?;
    *pos += 4;
    Ok(f32::from_le_bytes(slice.try_into().unwrap()))
}

fn read_str(data: &[u8], pos: &mut usize) -> Result<String, String> {
    let len = read_u32(data, pos)? as usize;
    let slice = data
        .get(*pos..*pos + len)
        .ok_or("unexpected EOF reading string")?;
    *pos += len;
    String::from_utf8(slice.to_vec()).map_err(|e| format!("invalid UTF-8 in index: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn unique_tmp_dir(name: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("rs_local_rag_{name}_{nanos}"));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn incremental_update_and_binary_checksum_roundtrip() {
        let dir = unique_tmp_dir("incr");
        let f1 = dir.join("a.rs");
        let f2 = dir.join("b.md");
        fs::write(&f1, "pub fn alpha() { println!(\"homoglyph spoofing\"); }\n").unwrap();
        fs::write(&f2, "# Notes\nTurkish token fertility and BPE merges.\n").unwrap();

        let mut idx = RagIndex::new(36, 6);
        let s1 = idx.update_from_paths(&[f1.clone(), f2.clone()]);
        assert_eq!(s1.added, 2);
        assert_eq!(s1.unchanged, 0);

        // Second pass skips unchanged files
        let s2 = idx.update_from_paths(&[f1.clone(), f2.clone()]);
        assert_eq!(s2.unchanged, 2);
        assert_eq!(s2.added, 0);
        assert_eq!(s2.updated, 0);

        // Delete f2 and verify removal
        let s3 = idx.update_from_paths(std::slice::from_ref(&f1));
        assert_eq!(s3.removed, 1);
        assert_eq!(s3.unchanged, 1);

        // Binary roundtrip & tamper detection
        let bytes = idx.save_to_bytes();
        let loaded = RagIndex::load_from_bytes(&bytes).expect("valid reload");
        assert_eq!(loaded.files.len(), 1);
        assert_eq!(loaded.chunks.len(), idx.chunks.len());

        let mut tampered = bytes;
        let last = tampered.len() - 1;
        tampered[last] ^= 0xFF;
        assert!(RagIndex::load_from_bytes(&tampered).is_err());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn detects_same_second_same_size_edit_via_mtime_nanos() {
        let dir = unique_tmp_dir("subsec");
        let f = dir.join("same_size.rs");
        fs::write(&f, "pub fn alpha_token_one() {}\n").unwrap();

        let mut idx = RagIndex::new(36, 6);
        let s1 = idx.update_from_paths(std::slice::from_ref(&f));
        assert_eq!(s1.added, 1);

        // Immediately rewrite same byte length within the same second
        std::thread::sleep(std::time::Duration::from_millis(20));
        fs::write(&f, "pub fn omega_token_two() {}\n").unwrap();
        let s2 = idx.update_from_paths(std::slice::from_ref(&f));
        assert_eq!(s2.updated, 1, "expected same-second same-size edit to reindex");
        assert!(idx.chunks[0].text.contains("omega_token_two"));

        let _ = fs::remove_dir_all(&dir);
    }
}
