const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0100_0000_01b3;

pub fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut hash = FNV_OFFSET_BASIS;
    for &b in bytes {
        hash ^= b as u64;
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    hash
}

pub fn fold_char_lower(c: char) -> char {
    match c {
        'İ' | 'I' => 'i',
        'Ё' | 'ё' => 'е',
        _ => c.to_lowercase().next().unwrap_or(c),
    }
}

pub fn ascii_fold_char(c: char) -> char {
    match c {
        'ç' | 'Ç' => 'c',
        'ğ' | 'Ğ' => 'g',
        'ı' | 'İ' | 'I' => 'i',
        'ö' | 'Ö' => 'o',
        'ş' | 'Ş' => 's',
        'ü' | 'Ü' => 'u',
        'é' | 'è' | 'ê' | 'ë' => 'e',
        'á' | 'à' | 'â' | 'ä' => 'a',
        'ó' | 'ò' | 'ô' => 'o',
        'ú' | 'ù' | 'û' => 'u',
        other => other,
    }
}

pub fn ascii_fold_str(s: &str) -> String {
    s.chars().map(ascii_fold_char).collect()
}

pub fn split_identifier_parts(ident: &str) -> Vec<String> {
    let mut parts = Vec::new();
    let chars: Vec<char> = ident.chars().collect();
    let mut start = 0usize;

    for i in 1..chars.len() {
        let prev = chars[i - 1];
        let curr = chars[i];
        let next = chars.get(i + 1).copied();
        let boundary = (prev.is_lowercase() && curr.is_uppercase())
            || (prev.is_uppercase()
                && curr.is_uppercase()
                && next.is_some_and(char::is_lowercase))
            || (prev.is_alphabetic() && curr.is_ascii_digit())
            || (prev.is_ascii_digit() && curr.is_alphabetic());
        if boundary {
            let seg: String = chars[start..i].iter().collect();
            if !seg.is_empty() {
                parts.push(seg);
            }
            start = i;
        }
    }
    let tail: String = chars[start..].iter().collect();
    if !tail.is_empty() {
        parts.push(tail);
    }
    parts
}

/// Tokenizes text into primary lowercase tokens (with camelCase splitting) plus
/// ASCII diacritic-folded shadow tokens for Turkish/accent-insensitive matching.
pub fn tokenize(text: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut current = String::new();

    let flush = |raw: &str, out: &mut Vec<String>| {
        if raw.is_empty() {
            return;
        }
        let lower: String = raw.chars().flat_map(|c| {
            match c {
                'İ' | 'I' => vec!['i'],
                'Ё' | 'ё' => vec!['е'],
                _ => c.to_lowercase().collect::<Vec<_>>(),
            }
        }).collect();
        if lower.chars().count() >= 2 || lower.chars().all(|c| c.is_ascii_digit()) {
            let folded = ascii_fold_str(&lower);
            out.push(lower.clone());
            if folded != lower {
                out.push(folded);
            }
        }

        let parts = split_identifier_parts(raw);
        if parts.len() > 1 {
            for p in parts {
                let pl: String = p.chars().map(fold_char_lower).collect();
                if pl.chars().count() >= 2 {
                    let pf = ascii_fold_str(&pl);
                    out.push(pl.clone());
                    if pf != pl {
                        out.push(pf);
                    }
                }
            }
        }
    };

    for ch in text.chars() {
        if ch.is_alphanumeric() {
            current.push(ch);
        } else {
            flush(&current, &mut tokens);
            current.clear();
        }
    }
    flush(&current, &mut tokens);
    tokens
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn folds_turkish_and_cyrillic_and_splits_camelcase() {
        let toks = tokenize("nvmlDeviceGetMemory İstanbul sızıntısı Ёлка");
        assert!(toks.contains(&"nvmldevicegetmemory".to_string()));
        assert!(toks.contains(&"nvml".to_string()));
        assert!(toks.contains(&"device".to_string()));
        assert!(toks.contains(&"memory".to_string()));
        assert!(toks.contains(&"istanbul".to_string()));
        assert!(toks.contains(&"sızıntısı".to_string()));
        assert!(toks.contains(&"sizintisi".to_string()));
        assert!(toks.contains(&"елка".to_string()));
    }
}
