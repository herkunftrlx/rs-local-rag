#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Chunk {
    pub start_line: usize,
    pub end_line: usize,
    pub text: String,
}

fn is_logical_boundary(line: &str) -> bool {
    let t = line.trim_start();
    t.is_empty()
        || t.starts_with('#')
        || t.starts_with("fn ")
        || t.starts_with("pub fn ")
        || t.starts_with("pub(crate) fn ")
        || t.starts_with("struct ")
        || t.starts_with("pub struct ")
        || t.starts_with("enum ")
        || t.starts_with("pub enum ")
        || t.starts_with("impl ")
        || t.starts_with("impl<")
        || t.starts_with("def ")
        || t.starts_with("class ")
}

/// Splits document content into overlapping line-range chunks, preferring logical boundaries.
pub fn chunk_document(content: &str, max_lines: usize, overlap: usize) -> Vec<Chunk> {
    let max_lines = max_lines.max(4);
    let overlap = overlap.min(max_lines / 2);
    let lines: Vec<&str> = content.lines().collect();
    if lines.is_empty() {
        return Vec::new();
    }

    let mut chunks = Vec::new();
    let mut start = 0usize;
    while start < lines.len() {
        let hard_end = (start + max_lines).min(lines.len());
        let mut end = hard_end;

        if hard_end < lines.len() {
            let search_floor = start + (max_lines / 2);
            for i in (search_floor..hard_end).rev() {
                if is_logical_boundary(lines[i]) && i > start {
                    end = i;
                    break;
                }
            }
        }

        let text = lines[start..end].join("\n");
        if !text.trim().is_empty() {
            chunks.push(Chunk {
                start_line: start + 1,
                end_line: end,
                text,
            });
        }

        if end >= lines.len() {
            break;
        }
        let next_start = end.saturating_sub(overlap);
        start = if next_start <= start { end } else { next_start };
    }

    chunks
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preserves_1indexed_line_ranges_and_prefers_boundaries() {
        let mut doc = String::new();
        for i in 1..=20 {
            doc.push_str(&format!("line {i}\n"));
        }
        doc.push_str("pub fn second_block() {\n");
        for i in 22..=45 {
            doc.push_str(&format!("body {i}\n"));
        }
        let chunks = chunk_document(&doc, 30, 5);
        assert!(chunks.len() >= 2);
        assert_eq!(chunks[0].start_line, 1);
        assert_eq!(chunks[0].end_line, 20);
        assert!(chunks[1].text.contains("pub fn second_block()"));
        assert_eq!(chunks.last().unwrap().end_line, 45);
    }
}
