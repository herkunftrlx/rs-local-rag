use std::collections::HashSet;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};

pub const DEFAULT_EXTENSIONS: &[&str] = &[
    "rs", "py", "md", "txt", "toml", "json", "yaml", "yml", "ts", "tsx", "js", "jsx", "html",
    "css", "sql", "sh", "ps1", "c", "h", "go",
];

const SKIP_DIRS: &[&str] = &[
    ".git",
    "target",
    "node_modules",
    ".venv",
    "venv",
    "__pycache__",
    "dist",
    "build",
    ".idea",
    ".vscode",
];

pub fn collect_files(
    roots: &[PathBuf],
    allowed_exts: &HashSet<String>,
    max_file_bytes: u64,
) -> Vec<PathBuf> {
    let mut files = Vec::new();
    for root in roots {
        if root.is_file() {
            if should_include_file(root, allowed_exts, max_file_bytes) {
                files.push(root.clone());
            }
        } else if root.is_dir() {
            walk_dir(root, allowed_exts, max_file_bytes, &mut files);
        }
    }
    files.sort();
    files.dedup();
    files
}

fn walk_dir(
    dir: &Path,
    allowed_exts: &HashSet<String>,
    max_file_bytes: u64,
    out: &mut Vec<PathBuf>,
) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let Ok(ft) = entry.file_type() else {
            continue;
        };
        if ft.is_symlink() {
            continue;
        }
        if ft.is_dir() {
            let name = entry.file_name();
            let lower = name.to_string_lossy().to_ascii_lowercase();
            if SKIP_DIRS.contains(&lower.as_str()) {
                continue;
            }
            walk_dir(&path, allowed_exts, max_file_bytes, out);
        } else if ft.is_file() && should_include_file(&path, allowed_exts, max_file_bytes) {
            out.push(path);
        }
    }
}

fn should_include_file(path: &Path, allowed_exts: &HashSet<String>, max_file_bytes: u64) -> bool {
    let Some(ext) = path.extension().and_then(|e| e.to_str()) else {
        return false;
    };
    if !allowed_exts.contains(&ext.to_ascii_lowercase()) {
        return false;
    }
    let Ok(meta) = fs::metadata(path) else {
        return false;
    };
    if meta.len() == 0 || meta.len() > max_file_bytes {
        return false;
    }
    !looks_binary(path)
}

fn looks_binary(path: &Path) -> bool {
    let Ok(mut file) = fs::File::open(path) else {
        return true;
    };
    let mut buf = [0u8; 4096];
    let Ok(n) = file.read(&mut buf) else {
        return true;
    };
    buf[..n].contains(&0)
}
