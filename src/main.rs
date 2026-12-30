#![forbid(unsafe_code)]

use std::collections::HashSet;
use std::env;
use std::io::{self, BufRead, Write};
use std::path::PathBuf;
use std::time::Instant;

use rs_local_rag::index::RagIndex;
use rs_local_rag::search::{SearchHit, SearchMode, search_index};
use rs_local_rag::walker::{DEFAULT_EXTENSIONS, collect_files};

const DEFAULT_INDEX_FILE: &str = ".rs-local-rag.idx";

fn escape_json(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

fn print_help() {
    println!(
        "rs-local-rag {} — zero-dependency pure-Rust local hybrid code & notes search\n\
         \n\
         USAGE:\n\
           rs-local-rag index <dir...> [--index <file>] [--ext rs,py,md] [--chunk-lines 36] [--overlap 6]\n\
           rs-local-rag query \"<text>\" [--index <file>] [--top-k 5] [--mode hybrid|bm25|vector] [--json]\n\
           rs-local-rag repl [--index <file>] [--top-k 5] [--mode hybrid|bm25|vector]\n\
           rs-local-rag stats [--index <file>] [--json]\n\
           rs-local-rag bench [--index <file>] [--iters 200]",
        env!("CARGO_PKG_VERSION")
    );
}

fn default_exts() -> HashSet<String> {
    DEFAULT_EXTENSIONS.iter().map(|s| (*s).to_string()).collect()
}

fn print_hits(hits: &[SearchHit], elapsed_ms: f64, json: bool) {
    if json {
        print!("{{\"elapsed_ms\":{elapsed_ms:.3},\"hits\":[");
        for (i, h) in hits.iter().enumerate() {
            if i > 0 {
                print!(",");
            }
            print!(
                "{{\"path\":\"{}\",\"start_line\":{},\"end_line\":{},\"score\":{:.5},\"bm25\":{:.4},\"vector\":{:.4},\"snippet\":\"{}\"}}",
                escape_json(&h.path),
                h.start_line,
                h.end_line,
                h.score,
                h.bm25_score,
                h.vector_score,
                escape_json(&h.snippet)
            );
        }
        println!("]}}");
        return;
    }

    println!("{} hit(s) in {elapsed_ms:.2} ms", hits.len());
    for (i, h) in hits.iter().enumerate() {
        println!(
            "\n[{}] {}:{}-{}  (score={:.4} | bm25={:.2} | vec={:.3})",
            i + 1,
            h.path,
            h.start_line,
            h.end_line,
            h.score,
            h.bm25_score,
            h.vector_score
        );
        for line in h.snippet.lines() {
            println!("    {line}");
        }
    }
}

fn cmd_index(args: &[String]) -> Result<(), String> {
    let mut roots = Vec::new();
    let mut index_path = PathBuf::from(DEFAULT_INDEX_FILE);
    let mut exts = default_exts();
    let mut chunk_lines = 36usize;
    let mut overlap = 6usize;
    let mut after_sep = false;

    let mut i = 0;
    while i < args.len() {
        let arg = args[i].as_str();
        if after_sep {
            roots.push(PathBuf::from(arg));
            i += 1;
            continue;
        }
        match arg {
            "--" => after_sep = true,
            "--index" => {
                i += 1;
                index_path = PathBuf::from(args.get(i).ok_or("--index requires path")?);
            }
            "--ext" => {
                i += 1;
                let list = args.get(i).ok_or("--ext requires comma-separated list")?;
                exts = list
                    .split(',')
                    .map(|e| e.trim().trim_start_matches('.').to_ascii_lowercase())
                    .filter(|e| !e.is_empty())
                    .collect();
            }
            "--chunk-lines" => {
                i += 1;
                chunk_lines = args
                    .get(i)
                    .ok_or("--chunk-lines requires integer")?
                    .parse()
                    .map_err(|_| "invalid --chunk-lines")?;
                if chunk_lines < 4 {
                    return Err(format!("--chunk-lines must be >= 4 (got {chunk_lines})"));
                }
            }
            "--overlap" => {
                i += 1;
                overlap = args
                    .get(i)
                    .ok_or("--overlap requires integer")?
                    .parse()
                    .map_err(|_| "invalid --overlap")?;
            }
            other if other.starts_with('-') => {
                return Err(format!("unknown index flag: {other}"));
            }
            other => roots.push(PathBuf::from(other)),
        }
        i += 1;
    }

    if roots.is_empty() {
        roots.push(PathBuf::from("."));
    }

    for r in &roots {
        if !r.exists() {
            return Err(format!("path does not exist: {}", r.display()));
        }
    }

    let files = collect_files(&roots, &exts, 2 * 1024 * 1024);
    let mut idx = if index_path.exists() {
        RagIndex::load_from_path(&index_path)?
    } else {
        RagIndex::new(chunk_lines, overlap)
    };
    idx.chunk_lines = chunk_lines;
    idx.overlap = overlap;

    let stats = idx.update_from_paths(&files);
    idx.save_to_path(&index_path)?;
    let size_kb = std::fs::metadata(&index_path)
        .map(|m| m.len() as f64 / 1024.0)
        .unwrap_or(0.0);

    let skipped_note = if stats.skipped_non_utf8 > 0 {
        format!(", skipped_non_utf8={}", stats.skipped_non_utf8)
    } else {
        String::new()
    };
    println!(
        "indexed {} files ({} chunks) -> {} ({size_kb:.1} KiB) in {:.1} ms [added={}, updated={}, unchanged={}, removed={}{skipped_note}]",
        stats.total_files,
        stats.total_chunks,
        index_path.display(),
        stats.elapsed_ms,
        stats.added,
        stats.updated,
        stats.unchanged,
        stats.removed
    );
    Ok(())
}

fn cmd_query(args: &[String]) -> Result<(), String> {
    let mut query_parts = Vec::new();
    let mut index_path = PathBuf::from(DEFAULT_INDEX_FILE);
    let mut top_k = 5usize;
    let mut mode = SearchMode::Hybrid;
    let mut json = false;
    let mut after_sep = false;

    let mut i = 0;
    while i < args.len() {
        let arg = args[i].as_str();
        if after_sep {
            query_parts.push(arg);
            i += 1;
            continue;
        }
        match arg {
            "--" => after_sep = true,
            "--index" => {
                i += 1;
                index_path = PathBuf::from(args.get(i).ok_or("--index requires path")?);
            }
            "--top-k" => {
                i += 1;
                top_k = args
                    .get(i)
                    .ok_or("--top-k requires integer")?
                    .parse()
                    .map_err(|_| "invalid --top-k")?;
            }
            "--mode" => {
                i += 1;
                mode = SearchMode::parse(args.get(i).ok_or("--mode requires value")?)?;
            }
            "--json" => json = true,
            other if other.starts_with('-') => {
                return Err(format!("unknown query flag: {other}"));
            }
            other => query_parts.push(other),
        }
        i += 1;
    }

    let query = query_parts.join(" ");
    if query.trim().is_empty() {
        return Err("query requires search text".to_string());
    }
    let idx = RagIndex::load_from_path(&index_path)?;
    let t0 = Instant::now();
    let hits = search_index(&idx, &query, top_k, mode);
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    print_hits(&hits, elapsed_ms, json);
    Ok(())
}

fn cmd_repl(args: &[String]) -> Result<(), String> {
    let mut index_path = PathBuf::from(DEFAULT_INDEX_FILE);
    let mut top_k = 5usize;
    let mut mode = SearchMode::Hybrid;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--index" => {
                i += 1;
                index_path = PathBuf::from(args.get(i).ok_or("--index requires path")?);
            }
            "--top-k" => {
                i += 1;
                top_k = args
                    .get(i)
                    .ok_or("--top-k requires integer")?
                    .parse()
                    .map_err(|_| "invalid --top-k")?;
            }
            "--mode" => {
                i += 1;
                mode = SearchMode::parse(args.get(i).ok_or("--mode requires value")?)?;
            }
            other => return Err(format!("unknown repl flag: {other}")),
        }
        i += 1;
    }

    let idx = RagIndex::load_from_path(&index_path)?;
    println!(
        "rs-local-rag REPL | {} files, {} chunks | mode={} top_k={} (/mode, /top, /stats, /quit)",
        idx.files.len(),
        idx.chunks.len(),
        mode.as_str(),
        top_k
    );

    let stdin = io::stdin();
    loop {
        print!("rag> ");
        io::stdout().flush().map_err(|e| e.to_string())?;
        let mut line = String::new();
        if stdin.lock().read_line(&mut line).map_err(|e| e.to_string())? == 0 {
            break;
        }
        let q = line.trim();
        if q.is_empty() {
            continue;
        }
        if q == "/quit" || q == "/exit" {
            break;
        }
        if q == "/stats" {
            println!(
                "files={} chunks={} terms={} mode={} top_k={}",
                idx.files.len(),
                idx.chunks.len(),
                idx.bm25.postings.len(),
                mode.as_str(),
                top_k
            );
            continue;
        }
        if let Some(m) = q.strip_prefix("/mode ") {
            match SearchMode::parse(m.trim()) {
                Ok(new_mode) => {
                    mode = new_mode;
                    println!("mode set to {}", mode.as_str());
                }
                Err(e) => eprintln!("error: {e}"),
            }
            continue;
        }
        if let Some(k) = q.strip_prefix("/top ") {
            match k.trim().parse::<usize>() {
                Ok(n) if n > 0 => {
                    top_k = n;
                    println!("top_k set to {top_k}");
                }
                _ => eprintln!("error: invalid /top value"),
            }
            continue;
        }

        let t0 = Instant::now();
        let hits = search_index(&idx, q, top_k, mode);
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        print_hits(&hits, elapsed_ms, false);
    }
    Ok(())
}

fn cmd_stats(args: &[String]) -> Result<(), String> {
    let mut index_path = PathBuf::from(DEFAULT_INDEX_FILE);
    let mut json = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--index" => {
                i += 1;
                index_path = PathBuf::from(args.get(i).ok_or("--index requires path")?);
            }
            "--json" => json = true,
            other => return Err(format!("unknown stats flag: {other}")),
        }
        i += 1;
    }
    let idx = RagIndex::load_from_path(&index_path)?;
    let size_bytes = std::fs::metadata(&index_path).map(|m| m.len()).unwrap_or(0);
    if json {
        println!(
            "{{\"files\":{},\"chunks\":{},\"unique_terms\":{},\"index_bytes\":{},\"chunk_lines\":{},\"overlap\":{}}}",
            idx.files.len(),
            idx.chunks.len(),
            idx.bm25.postings.len(),
            size_bytes,
            idx.chunk_lines,
            idx.overlap
        );
    } else {
        println!(
            "Index: {} ({:.1} KiB)\nFiles: {}\nChunks: {}\nUnique terms: {}\nChunking: {} lines (overlap {})",
            index_path.display(),
            size_bytes as f64 / 1024.0,
            idx.files.len(),
            idx.chunks.len(),
            idx.bm25.postings.len(),
            idx.chunk_lines,
            idx.overlap
        );
    }
    Ok(())
}

fn cmd_bench(args: &[String]) -> Result<(), String> {
    let mut index_path = PathBuf::from(DEFAULT_INDEX_FILE);
    let mut iters = 200usize;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--index" => {
                i += 1;
                index_path = PathBuf::from(args.get(i).ok_or("--index requires path")?);
            }
            "--iters" => {
                i += 1;
                iters = args
                    .get(i)
                    .ok_or("--iters requires integer")?
                    .parse()
                    .map_err(|_| "invalid --iters")?;
            }
            other => return Err(format!("unknown bench flag: {other}")),
        }
        i += 1;
    }

    let idx = RagIndex::load_from_path(&index_path)?;
    let queries = [
        "homoglyph spoofing",
        "türkçe token fertility",
        "FNV-1a checksum",
        "SSE redaction",
    ];
    let t0 = Instant::now();
    let mut total_hits = 0usize;
    for k in 0..iters {
        let q = queries[k % queries.len()];
        total_hits += search_index(&idx, q, 5, SearchMode::Hybrid).len();
    }
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let avg_ms = elapsed_ms / iters.max(1) as f64;
    let qps = iters as f64 / (elapsed_ms / 1000.0).max(1e-9);
    println!(
        "bench: chunks={} iters={iters} total_hits={total_hits} elapsed_ms={elapsed_ms:.2} avg_ms={avg_ms:.3} qps={qps:.0}",
        idx.chunks.len()
    );
    Ok(())
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    let Some(cmd) = args.first() else {
        print_help();
        return;
    };
    let rest = &args[1..];
    let res = match cmd.as_str() {
        "index" => cmd_index(rest),
        "query" => cmd_query(rest),
        "repl" => cmd_repl(rest),
        "stats" => cmd_stats(rest),
        "bench" => cmd_bench(rest),
        "-h" | "--help" | "help" => {
            print_help();
            Ok(())
        }
        "-V" | "--version" => {
            println!("rs-local-rag {}", env!("CARGO_PKG_VERSION"));
            Ok(())
        }
        other => Err(format!("unknown subcommand: {other} (try --help)")),
    };
    if let Err(e) = res {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}
