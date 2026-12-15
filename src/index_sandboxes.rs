//! Index sandbox session trees `<root>/.pi-move-*/` under their registry project id.
//!
//! These trees are writable by the sandbox user: symlinks are never followed,
//! only regular files are read, and a file whose canonical path differs from
//! its walked path is skipped.

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::time::Instant;
use walkdir::WalkDir;

use super::{IndexState, connect_history_collection, extract_file_chunks, index_file_chunks};
use crate::embed::Embedder;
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
    let mut chunks = extract_file_chunks(&file.path)?;
    let relative = file
        .path
        .strip_prefix(&file.root)
        .context("sandbox file outside its root")?
        .to_string_lossy()
        .into_owned();
    for chunk in &mut chunks {
        chunk.path = relative.clone();
        chunk.project = Some(file.project.clone());
    }
    if chunks.is_empty() {
        return Ok(0);
    }
    index_file_chunks(state, &chunks).await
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
        .filter(|entry| is_canonical(entry.path()))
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

fn is_canonical(path: &Path) -> bool {
    std::fs::canonicalize(path).is_ok_and(|canonical| canonical == path)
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
