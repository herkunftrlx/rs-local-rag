use crate::text::{ascii_fold_str, fnv1a_64, tokenize};

pub const EMBED_DIM: usize = 512;

fn add_feature(vec: &mut [f32; EMBED_DIM], namespace: u8, feature: &[u8], weight: f32) {
    let mut buf = Vec::with_capacity(feature.len() + 1);
    buf.push(namespace);
    buf.extend_from_slice(feature);
    let h = fnv1a_64(&buf);
    let idx = (h as usize) % EMBED_DIM;
    let sign = if (h >> 63) == 0 { 1.0 } else { -1.0 };
    vec[idx] += sign * weight;
}

/// Computes a deterministic L2-normalized signed feature-hashed dense vector.
/// Combines word 1-grams, word 2-grams, ASCII-folded tokens, and char 3/4/5-grams
/// so exact identifiers, morphological variants (TR/RU), and minor typos stay close.
pub fn embed_text(text: &str) -> [f32; EMBED_DIM] {
    let mut vec = [0.0f32; EMBED_DIM];
    let tokens = tokenize(text);

    for tok in &tokens {
        add_feature(&mut vec, b'w', tok.as_bytes(), 1.0);
        let folded = ascii_fold_str(tok);
        if folded != *tok {
            add_feature(&mut vec, b'f', folded.as_bytes(), 0.6);
        }
        let chars: Vec<char> = folded.chars().collect();
        for n in [3usize, 4, 5] {
            if chars.len() >= n {
                let mut gram = String::new();
                for window in chars.windows(n) {
                    gram.clear();
                    for &c in window {
                        gram.push(c);
                    }
                    add_feature(&mut vec, b'c', gram.as_bytes(), 0.45);
                }
            }
        }
    }

    for pair in tokens.windows(2) {
        let mut bi = String::with_capacity(pair[0].len() + pair[1].len() + 1);
        bi.push_str(&pair[0]);
        bi.push(' ');
        bi.push_str(&pair[1]);
        add_feature(&mut vec, b'b', bi.as_bytes(), 1.25);
    }

    let mut norm_sq = 0.0f32;
    for &v in &vec {
        norm_sq += v * v;
    }
    if norm_sq > 0.0 {
        let inv = 1.0 / norm_sq.sqrt();
        for v in &mut vec {
            *v *= inv;
        }
    }
    vec
}

pub fn cosine_similarity(a: &[f32; EMBED_DIM], b: &[f32; EMBED_DIM]) -> f32 {
    let mut dot = 0.0f32;
    for i in 0..EMBED_DIM {
        dot += a[i] * b[i];
    }
    dot
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn self_similarity_is_one_and_morphological_variants_align() {
        let a = embed_text("bellek sızıntıları için VRAM denetleyici");
        let b = embed_text("bellek sizintisi VRAM denetleme");
        let c = embed_text("pasta tarifi çikolata şeker fırın");

        assert!((cosine_similarity(&a, &a) - 1.0).abs() < 1e-4);
        assert!(cosine_similarity(&a, &b) > cosine_similarity(&a, &c) + 0.25);

        let typo_a = embed_text("guardrail homoglyph spoofing");
        let typo_b = embed_text("guardral homogliph spofing");
        assert!(cosine_similarity(&typo_a, &typo_b) > 0.35);
    }
}
