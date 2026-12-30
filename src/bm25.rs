use std::collections::HashMap;

use crate::text::tokenize;

pub const BM25_K1: f32 = 1.5;
pub const BM25_B: f32 = 0.75;

#[derive(Debug, Clone, Default)]
pub struct Bm25Index {
    pub doc_count: usize,
    pub avg_doc_len: f32,
    pub doc_lens: Vec<u32>,
    pub postings: HashMap<String, Vec<(usize, u32)>>,
}

impl Bm25Index {
    pub fn build(chunk_texts: &[&str]) -> Self {
        let doc_count = chunk_texts.len();
        let mut doc_lens = Vec::with_capacity(doc_count);
        let mut postings: HashMap<String, Vec<(usize, u32)>> = HashMap::new();
        let mut total_len = 0u64;

        for (doc_id, text) in chunk_texts.iter().enumerate() {
            let toks = tokenize(text);
            doc_lens.push(toks.len() as u32);
            total_len += toks.len() as u64;

            let mut tf_map: HashMap<String, u32> = HashMap::new();
            for t in toks {
                *tf_map.entry(t).or_insert(0) += 1;
            }
            for (term, tf) in tf_map {
                postings.entry(term).or_default().push((doc_id, tf));
            }
        }

        let avg_doc_len = if doc_count == 0 {
            0.0
        } else {
            total_len as f32 / doc_count as f32
        };

        Self {
            doc_count,
            avg_doc_len,
            doc_lens,
            postings,
        }
    }

    pub fn score_all(&self, query: &str) -> Vec<(usize, f32)> {
        if self.doc_count == 0 || self.avg_doc_len == 0.0 {
            return Vec::new();
        }
        let n = self.doc_count as f32;
        let mut scores: HashMap<usize, f32> = HashMap::new();

        for term in tokenize(query) {
            let Some(list) = self.postings.get(&term) else {
                continue;
            };
            let df = list.len() as f32;
            let idf = ((n - df + 0.5) / (df + 0.5) + 1.0).ln();
            for &(doc_id, tf) in list {
                let tf_f = tf as f32;
                let dl = self.doc_lens[doc_id] as f32;
                let denom = tf_f + BM25_K1 * (1.0 - BM25_B + BM25_B * (dl / self.avg_doc_len));
                *scores.entry(doc_id).or_insert(0.0) += idf * (tf_f * (BM25_K1 + 1.0)) / denom;
            }
        }

        let mut ranked: Vec<(usize, f32)> = scores.into_iter().collect();
        ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal).then_with(|| a.0.cmp(&b.0)));
        ranked
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ranks_most_relevant_document_first() {
        let docs = [
            "general notes about lunch recipes and coffee beans",
            "SSE line buffering and chunked response redaction in proxy.rs",
            "unrelated networking socket configuration notes",
        ];
        let idx = Bm25Index::build(&docs);
        let hits = idx.score_all("SSE redaction");
        assert!(!hits.is_empty());
        assert_eq!(hits[0].0, 1);
    }
}
