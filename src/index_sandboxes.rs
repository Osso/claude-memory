//! Index sandbox session trees `<root>/.pi-move-*/` under their registry project id.
//!
//! These trees are writable by the sandbox user: the walk never follows
//! symlinks, and each file is opened without trusting its path (see
//! [`read_sandbox_file`]).

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::io::Read;
use std::os::fd::AsRawFd;
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::time::Instant;
use walkdir::WalkDir;

use super::{
    IndexState, connect_history_collection, index_file_chunks, is_jsonl_zst, read_pi_session_header,
};
use crate::embed::Embedder;
use crate::extract::{IndexedChunk, detect_jsonl_format, extract_history_bytes};
use crate::project::{RegistryEntry, load_registry};

const SANDBOX_DIR_PREFIX: &str = ".pi-move-";
const STATE_SAVE_INTERVAL: usize = 100;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
struct FileStamp {
    size: u64,
    mtime_ns: i64,
}

#[derive(Debug)]
struct SandboxFile {
    project: String,
    root: PathBuf,
    path: PathBuf,
    stamp: FileStamp,
}

#[derive(Debug, Default, PartialEq, Eq)]
pub struct SandboxSummary {
    pub seen: usize,
    pub indexed: usize,
    pub skipped: usize,
    pub failed: usize,
    pub chunks: usize,
}

/// Index every registry sandbox into the configured collection.
pub async fn index_sandboxes(batch_size: usize) -> Result<SandboxSummary> {
    let config = crate::config::projects_config()?;
    let registry = config
        .registry
        .context("index-sandboxes requires [projects] registry in config.toml")?;
    let entries = load_registry(&registry)?;
    let state_path = dirs::state_dir()
        .context("no state directory")?
        .join("claude-memory/sandbox-index.json");
    let (client, collection) = connect_history_collection().await?;
    let state = IndexState::new(client, collection, Embedder::new()?, batch_size);
    index_sandboxes_with(&state, &entries, &state_path).await
}

async fn index_sandboxes_with(
    state: &IndexState,
    entries: &[RegistryEntry],
    state_path: &Path,
) -> Result<SandboxSummary> {
    let started = Instant::now();
    let mut stamps = load_stamps(state_path)?;
    let files = discover_sandbox_files(entries);
    let mut summary = SandboxSummary {
        seen: files.len(),
        ..SandboxSummary::default()
    };
    let mut unsaved = 0;
    for file in &files {
        let key = file.path.to_string_lossy().into_owned();
        if stamps.get(&key) == Some(&file.stamp) {
            summary.skipped += 1;
            continue;
        }
        match index_sandbox_file(state, file).await {
            Ok(chunks) => {
                summary.indexed += 1;
                summary.chunks += chunks;
                stamps.insert(key, file.stamp);
                unsaved += 1;
            }
            Err(error) => {
                summary.failed += 1;
                tracing::warn!("Failed to index {}: {error:#}", file.path.display());
            }
        }
        if unsaved >= STATE_SAVE_INTERVAL {
            save_stamps(state_path, &stamps)?;
            unsaved = 0;
        }
        eprint!(
            "\r  Sandboxes: indexed {} skipped {} failed {} / {}",
            summary.indexed, summary.skipped, summary.failed, summary.seen
        );
    }
    save_stamps(state_path, &stamps)?;
    eprintln!(
        "\nSandbox files seen {} indexed {} skipped {} failed {}; chunks {}; elapsed {:.1}s",
        summary.seen,
        summary.indexed,
        summary.skipped,
        summary.failed,
        summary.chunks,
        started.elapsed().as_secs_f64()
    );
    Ok(summary)
}

async fn index_sandbox_file(state: &IndexState, file: &SandboxFile) -> Result<usize> {
    let content = read_sandbox_file(&file.path, &file.root)?;
    let chunks = sandbox_chunks(file, &content)?;
    if chunks.is_empty() {
        return Ok(0);
    }
    index_file_chunks(state, &chunks).await
}

/// Read a sandbox file without trusting its path: the sandbox user can swap
/// the file or a parent directory for a symlink between discovery and open.
/// The last component is opened with `O_NOFOLLOW`, the handle must be a
/// regular file, and its resolved path (`/proc/self/fd`) must lie under the
/// canonical `root`, which catches swapped parent directories. Content (zstd
/// too) is read only from that handle. `O_NONBLOCK` keeps a swapped-in FIFO
/// from blocking the open; it does not affect regular-file reads.
fn read_sandbox_file(path: &Path, root: &Path) -> Result<Vec<u8>> {
    let file = std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
        .open(path)
        .with_context(|| format!("failed to open {}", path.display()))?;
    if !file.metadata()?.file_type().is_file() {
        bail!("{} is not a regular file", path.display());
    }
    let opened = std::fs::read_link(format!("/proc/self/fd/{}", file.as_raw_fd()))
        .with_context(|| format!("failed to resolve open handle of {}", path.display()))?;
    if !opened.starts_with(root) {
        bail!(
            "{} resolves outside {} to {}",
            path.display(),
            root.display(),
            opened.display()
        );
    }
    let mut content = Vec::new();
    if is_jsonl_zst(path) {
        zstd::Decoder::new(file)?.read_to_end(&mut content)?;
    } else {
        (&file).read_to_end(&mut content)?;
    }
    Ok(content)
}

/// Chunks tagged with the registry project and the root-relative path.
fn sandbox_chunks(file: &SandboxFile, content: &[u8]) -> Result<Vec<IndexedChunk>> {
    let relative = file
        .path
        .strip_prefix(&file.root)
        .context("sandbox file outside its root")?
        .to_string_lossy()
        .into_owned();
    let format = detect_jsonl_format(content)?
        .with_context(|| format!("Unsupported JSONL session format: {}", file.path.display()))?;
    let source = if is_jsonl_zst(&file.path) && !read_pi_session_header(content) {
        "archive"
    } else {
        "session"
    };
    let mut chunks =
        extract_history_bytes(content, format, &relative, session_id(&file.path), source)?;
    for chunk in &mut chunks {
        chunk.project = Some(file.project.clone());
    }
    Ok(chunks)
}

/// File name without its `.jsonl` / `.jsonl.zst` suffix.
fn session_id(path: &Path) -> Option<String> {
    let name = path.file_name()?.to_string_lossy();
    let name = name.strip_suffix(".zst").unwrap_or(&name);
    Some(name.strip_suffix(".jsonl").unwrap_or(name).to_string())
}

fn discover_sandbox_files(entries: &[RegistryEntry]) -> Vec<SandboxFile> {
    let mut files = Vec::new();
    for entry in entries {
        match std::fs::canonicalize(&entry.root) {
            Ok(root) => files.extend(discover_root(&entry.id, &root)),
            Err(error) => tracing::warn!("Skipping sandbox {}: {error}", entry.root.display()),
        }
    }
    files
}

fn discover_root(project: &str, root: &Path) -> Vec<SandboxFile> {
    WalkDir::new(root)
        .follow_links(false)
        .min_depth(1)
        .into_iter()
        .filter_entry(|entry| entry.depth() != 1 || is_sandbox_dir(entry))
        .filter_map(|entry| match entry {
            Ok(entry) => Some(entry),
            Err(error) => {
                tracing::warn!("Sandbox walk error: {error}");
                None
            }
        })
        .filter(|entry| entry.file_type().is_file() && is_session_file(entry.path()))
        .filter_map(|entry| {
            let metadata = entry.metadata().ok()?;
            Some(SandboxFile {
                project: project.to_string(),
                root: root.to_path_buf(),
                path: entry.into_path(),
                stamp: FileStamp {
                    size: metadata.size(),
                    mtime_ns: metadata.mtime() * 1_000_000_000 + metadata.mtime_nsec(),
                },
            })
        })
        .collect()
}

fn is_sandbox_dir(entry: &walkdir::DirEntry) -> bool {
    entry.file_type().is_dir()
        && entry
            .file_name()
            .to_string_lossy()
            .starts_with(SANDBOX_DIR_PREFIX)
}

fn is_session_file(path: &Path) -> bool {
    let name = path.to_string_lossy();
    name.ends_with(".jsonl") || name.ends_with(".jsonl.zst")
}

fn load_stamps(path: &Path) -> Result<HashMap<String, FileStamp>> {
    match std::fs::read_to_string(path) {
        Ok(raw) => serde_json::from_str(&raw)
            .with_context(|| format!("invalid sandbox index state {}", path.display())),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(HashMap::new()),
        Err(error) => Err(error).with_context(|| format!("failed to read {}", path.display())),
    }
}

fn save_stamps(path: &Path, stamps: &HashMap<String, FileStamp>) -> Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("failed to create {}", parent.display()))?;
    }
    let temporary = path.with_extension("json.tmp");
    std::fs::write(&temporary, serde_json::to_vec(stamps)?)
        .with_context(|| format!("failed to write {}", temporary.display()))?;
    std::fs::rename(&temporary, path)
        .with_context(|| format!("failed to replace {}", path.display()))
}

#[cfg(test)]
#[path = "index_sandboxes_tests.rs"]
mod tests;
