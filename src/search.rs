use std::collections::{HashMap, HashSet};

use crate::embed::{cosine_similarity, embed_text};
use crate::index::RagIndex;
use crate::text::tokenize;

pub const RRF_K: f32 = 60.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SearchMode {
    Hybrid,
    Bm25,
    Vector,
}

impl SearchMode {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "hybrid" => Ok(Self::Hybrid),
            "bm25" | "lexical" => Ok(Self::Bm25),
            "vector" | "semantic" => Ok(Self::Vector),
            other => Err(format!("invalid search mode: {other} (expected hybrid|bm25|vector)")),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Hybrid => "hybrid",
            Self::Bm25 => "bm25",
            Self::Vector => "vector",
        }
    }
}

#[derive(Debug, Clone)]
pub struct SearchHit {
    pub path: String,
    pub start_line: u32,
    pub end_line: u32,
    pub score: f32,
    pub bm25_score: f32,
    pub vector_score: f32,
    pub snippet: String,
}

pub fn search_index(
    index: &RagIndex,
    query: &str,
    top_k: usize,
    mode: SearchMode,
) -> Vec<SearchHit> {
    if index.chunks.is_empty() || query.trim().is_empty() || top_k == 0 {
        return Vec::new();
    }

    let bm25_ranked = index.bm25.score_all(query);
    let q_vec = embed_text(query);
    let mut vec_ranked: Vec<(usize, f32)> = index
        .chunks
        .iter()
        .enumerate()
        .map(|(i, c)| (i, cosine_similarity(&q_vec, &c.embedding)))
        .filter(|&(_, s)| s > 0.01)
        .collect();
    vec_ranked.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.0.cmp(&b.0))
    });

    let bm25_map: HashMap<usize, f32> = bm25_ranked.iter().copied().collect();
    let vec_map: HashMap<usize, f32> = vec_ranked.iter().copied().collect();

    let combined: Vec<(usize, f32)> = match mode {
        SearchMode::Bm25 => bm25_ranked,
        SearchMode::Vector => vec_ranked,
        SearchMode::Hybrid => {
            let mut rrf: HashMap<usize, f32> = HashMap::new();
            for (rank, &(doc_id, _)) in bm25_ranked.iter().take(100).enumerate() {
                *rrf.entry(doc_id).or_insert(0.0) += 1.0 / (RRF_K + rank as f32 + 1.0);
            }
            for (rank, &(doc_id, _)) in vec_ranked.iter().take(100).enumerate() {
                *rrf.entry(doc_id).or_insert(0.0) += 1.0 / (RRF_K + rank as f32 + 1.0);
            }
            let mut list: Vec<(usize, f32)> = rrf.into_iter().collect();
            list.sort_by(|a, b| {
                b.1.partial_cmp(&a.1)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| a.0.cmp(&b.0))
            });
            list
        }
    };

    let q_tokens = tokenize(query);
    combined
        .into_iter()
        .take(top_k)
        .map(|(doc_id, score)| {
            let chunk = &index.chunks[doc_id];
            let path = index
                .files
                .get(chunk.file_id as usize)
                .map(|f| f.path.clone())
                .unwrap_or_default();
            SearchHit {
                path,
                start_line: chunk.start_line,
                end_line: chunk.end_line,
                score,
                bm25_score: bm25_map.get(&doc_id).copied().unwrap_or(0.0),
                vector_score: vec_map.get(&doc_id).copied().unwrap_or(0.0),
                snippet: make_snippet(&chunk.text, &q_tokens, 5),
            }
        })
        .collect()
}

fn make_snippet(text: &str, q_tokens: &[String], max_lines: usize) -> String {
    let lines: Vec<&str> = text.lines().collect();
    if lines.len() <= max_lines {
        return lines.join("\n");
    }

    let q_set: HashSet<&str> = q_tokens.iter().map(String::as_str).collect();
    let mut best_idx = 0usize;
    let mut best_hits = 0usize;
    for (i, line) in lines.iter().enumerate() {
        let line_tokens: HashSet<String> = tokenize(line).into_iter().collect();
        let hits = q_set.iter().filter(|&&t| line_tokens.contains(t)).count();
        if hits > best_hits {
            best_hits = hits;
            best_idx = i;
        }
    }

    let start = best_idx.saturating_sub(1);
    let end = (start + max_lines).min(lines.len());
    lines[start..end].join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::index::{ChunkEntry, FileEntry};

    #[test]
    fn hybrid_search_finds_exact_and_fuzzy_matches() {
        let files = vec![
            FileEntry { path: "src/inject.rs".into(), mtime_secs: 1, mtime_nanos: 0, file_size: 10 },
            FileEntry { path: "src/proxy.rs".into(), mtime_secs: 1, mtime_nanos: 0, file_size: 10 },
            FileEntry { path: "README.md".into(), mtime_secs: 1, mtime_nanos: 0, file_size: 10 },
        ];
        let texts = [
            "pub fn detect_homoglyph_spoofing(text: &str) -> bool { true }",
            "pub fn redact_sse_stream(line: &str) -> String { line.into() }",
            "Türkçe token fertility ve BPE sıkıştırma analizi rehberi",
        ];
        let chunks: Vec<ChunkEntry> = texts
            .iter()
            .enumerate()
            .map(|(i, t)| ChunkEntry {
                file_id: i as u32,
                start_line: 1,
                end_line: 1,
                text: (*t).to_string(),
                embedding: embed_text(t),
            })
            .collect();
        let mut idx = RagIndex {
            chunk_lines: 36,
            overlap: 6,
            files,
            chunks,
            bm25: Default::default(),
        };
        idx.rebuild_bm25();

        let exact = search_index(&idx, "homoglyph spoofing", 2, SearchMode::Hybrid);
        assert_eq!(exact[0].path, "src/inject.rs");

        // Typo/accent-folded semantic query
        let fuzzy = search_index(&idx, "turkce tokne fertlity sikistirma", 2, SearchMode::Hybrid);
        assert_eq!(fuzzy[0].path, "README.md");
    }

    #[test]
    fn snippet_centers_on_turkish_dotted_i_and_folded_tokens() {
        let mut lines = Vec::new();
        for i in 1..=14 {
            lines.push(format!("filler line {i}"));
        }
        lines.push("İSTANBUL bellek sızıntısı raporu burada".to_string());
        lines.push("ikinci satır".to_string());
        for i in 17..=29 {
            lines.push(format!("tail line {i}"));
        }
        let doc = lines.join("\n");
        let q_tokens = tokenize("istanbul sizintisi");
        let snip = make_snippet(&doc, &q_tokens, 5);
        assert!(snip.contains("İSTANBUL bellek sızıntısı"), "got snippet: {snip:?}");
    }
}
