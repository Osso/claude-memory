//! Qdrant indexing and search.

use anyhow::{Context, Result};
use qdrant_client::Qdrant;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::ffi::OsStr;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use tokio::sync::Mutex;
use walkdir::WalkDir;

use crate::config::embedding_config;
use crate::embed::Embedder;
use crate::extract::{
    HistoryType, IndexedChunk, JsonlFormat, detect_jsonl_format, extract_codex_jsonl,
    extract_codex_jsonl_answers, extract_jsonl, extract_jsonl_answers, extract_zst,
    extract_zst_answers,
};
use crate::project::{ProjectResolver, load_project_resolver};
use crate::qdrant_hybrid::{ensure_hybrid_collection_with_vector_size, ensure_keyword_index};

#[path = "index_project.rs"]
mod index_project;
pub(crate) use index_project::file_project;
#[path = "index_sandboxes.rs"]
mod index_sandboxes;
pub use index_sandboxes::{SandboxSummary, index_sandboxes};

/// Keyword payload field holding the resolved project id.
pub const PROJECT_FIELD: &str = "project";

#[path = "index_search.rs"]
mod index_search;
#[path = "index_writer.rs"]
mod index_writer;
mod search_results;
pub use index_search::{HistoryQuery, global_history_filter, history_filter, search_history_with};
pub(crate) use index_search::{
    PromptAnswerSearchResults, connect_configured_history_collection,
    search_prompt_and_answer_sources, search_prompt_and_answer_sources_with,
};
#[cfg(test)]
pub(crate) use index_search::{history_filter_for_sessions, query_matching_session_ids};
pub use index_search::{
    search_all, search_answer_sources, search_answers, search_prompt_sources, search_prompts,
};
pub(crate) use index_writer::filter_new;
#[cfg(test)]
pub(crate) use index_writer::history_hash;
use index_writer::{get_existing_hashes, index_chunks};
#[cfg(test)]
pub(crate) use search_results::{build_search_results, get_string};

pub const QDRANT_URL: &str = "http://localhost:6334";

/// Build a Qdrant client, sending the configured API key. Every client
/// (production and live-Qdrant tests) must be built here.
pub fn connect_qdrant() -> Result<Qdrant> {
    let mut builder = Qdrant::from_url(QDRANT_URL);
    if let Some(key) = crate::config::qdrant_api_key()? {
        builder = builder.api_key(key);
    }
    builder.build().context("failed to connect to Qdrant")
}

#[derive(Serialize, Deserialize)]
pub struct SearchResult {
    #[serde(rename = "type")]
    pub record_type: String,
    pub text: String,
    pub source: String,
    pub path: String,
    pub session_id: String,
    pub score: f32,
}

#[derive(Debug, Clone, Copy, Eq, PartialEq, Hash)]
pub enum IndexFileFormat {
    ClaudePi,
    ClaudeZst,
    Codex,
}

#[derive(Debug, Clone, Copy, Eq, PartialEq, Hash)]
pub enum IndexFileSource {
    Session,
    Archive,
}

#[derive(Debug, Clone, Eq, PartialEq)]
pub struct IndexFile {
    pub path: PathBuf,
    pub format: IndexFileFormat,
    pub source: IndexFileSource,
}

pub struct IndexSources<'a> {
    pub claude_projects_dir: &'a Path,
    pub claude_archive_dir: &'a Path,
    pub codex_sessions_dir: &'a Path,
    pub codex_archive_dir: &'a Path,
    pub pi_sessions_dir: &'a Path,
}

/// Shared state for indexing operations.
struct IndexState {
    client: Qdrant,
    embedder: Embedder,
    hashes: Mutex<HashSet<String>>,
    batch_size: usize,
    delay_ms: u64,
    collection: String,
    projects: ProjectResolver,
}

/// Index all configured Claude, Codex, and Pi session sources.
pub async fn run_index_sources(
    sources: &IndexSources<'_>,
    batch_size: usize,
    fresh: bool,
    delay_ms: u64,
) -> Result<()> {
    let state = init_index_state(batch_size, fresh, delay_ms).await?;
    let files = collect_index_files(sources);

    eprintln!("\n=== Indexing session prompts (user messages) ===");
    let prompts_indexed =
        index_discovered_files(&state, sources, &files, HistoryType::Prompt).await?;

    eprintln!("\n=== Indexing answers (assistant responses) ===");
    let answers_indexed =
        index_discovered_files(&state, sources, &files, HistoryType::Answer).await?;

    eprintln!(
        "\nDone! Prompts indexed: {}, Answers indexed: {}",
        prompts_indexed, answers_indexed
    );
    Ok(())
}

/// Recursively discover supported files from every configured source root.
pub fn collect_index_files(sources: &IndexSources<'_>) -> Vec<IndexFile> {
    let mut files: Vec<_> = discovery_roots(sources)
        .into_iter()
        .flat_map(|(root, format, source, matches)| {
            collect_index_files_from(root, format, source, matches)
        })
        .collect();
    files.sort_by(|left, right| left.path.cmp(&right.path));
    files
}

type DiscoveryRoot<'a> = (
    &'a Path,
    IndexFileFormat,
    IndexFileSource,
    fn(&Path) -> bool,
);

fn discovery_roots<'a>(sources: &IndexSources<'a>) -> [DiscoveryRoot<'a>; 7] {
    use IndexFileFormat::{ClaudePi, ClaudeZst, Codex};
    use IndexFileSource::{Archive, Session};
    [
        (sources.claude_projects_dir, ClaudePi, Session, is_jsonl),
        (sources.claude_archive_dir, ClaudeZst, Archive, is_jsonl_zst),
        (sources.claude_archive_dir, ClaudePi, Archive, is_jsonl),
        (sources.codex_sessions_dir, Codex, Session, is_jsonl),
        (sources.codex_archive_dir, Codex, Archive, is_jsonl),
        (
            sources.pi_sessions_dir,
            ClaudePi,
            Session,
            is_pi_session_jsonl,
        ),
        (
            sources.pi_sessions_dir,
            ClaudeZst,
            Session,
            is_pi_session_zst,
        ),
    ]
}

fn collect_index_files_from(
    root: &Path,
    format: IndexFileFormat,
    source: IndexFileSource,
    matches: fn(&Path) -> bool,
) -> Vec<IndexFile> {
    if !root.exists() {
        return vec![];
    }

    WalkDir::new(root)
        .into_iter()
        .filter_map(Result::ok)
        .filter(|entry| entry.file_type().is_file() && matches(entry.path()))
        .map(|entry| IndexFile {
            path: entry.path().to_path_buf(),
            format,
            source,
        })
        .collect()
}

fn is_jsonl(path: &Path) -> bool {
    path.extension()
        .is_some_and(|extension| extension == "jsonl")
}

fn is_jsonl_zst(path: &Path) -> bool {
    path.to_string_lossy().ends_with(".jsonl.zst")
}

fn is_pi_session_jsonl(path: &Path) -> bool {
    if !is_jsonl(path) {
        return false;
    }
    let Ok(file) = std::fs::File::open(path) else {
        return false;
    };
    read_pi_session_header(BufReader::new(file))
}

fn is_pi_session_zst(path: &Path) -> bool {
    if !is_jsonl_zst(path) {
        return false;
    }
    let decoded = std::fs::File::open(path).and_then(zstd::Decoder::new);
    match decoded {
        Ok(reader) => read_pi_session_header(BufReader::new(reader)),
        Err(error) => {
            tracing::warn!(
                "Failed to open compressed Pi session {}: {error}",
                path.display()
            );
            false
        }
    }
}

fn read_pi_session_header(reader: impl BufRead) -> bool {
    reader
        .lines()
        .map_while(Result::ok)
        .filter_map(|line| serde_json::from_str::<serde_json::Value>(&line).ok())
        .next()
        .is_some_and(|value| {
            value.get("type").and_then(serde_json::Value::as_str) == Some("session")
        })
}

async fn init_index_state(batch_size: usize, fresh: bool, delay_ms: u64) -> Result<IndexState> {
    let projects = load_project_resolver()?;
    let (client, collection) = connect_history_collection().await?;
    let hashes = load_hashes(&client, &collection, fresh).await?;
    let embedder = Embedder::new()?;
    eprintln!("Found {} chunks in {}", hashes.len(), collection);
    Ok(IndexState {
        hashes: Mutex::new(hashes),
        delay_ms,
        projects,
        ..IndexState::new(client, collection, embedder, batch_size)
    })
}

/// Connect to the configured collection for writing, creating it and the
/// `project` keyword index when missing.
pub(crate) async fn connect_history_collection() -> Result<(Qdrant, String)> {
    let client = connect_qdrant()?;
    let embedding = embedding_config()?;

    ensure_hybrid_collection_with_vector_size(
        &client,
        &embedding.collection,
        embedding.vector_size,
    )
    .await?;
    ensure_keyword_index(&client, &embedding.collection, PROJECT_FIELD).await?;
    Ok((client, embedding.collection))
}

async fn load_hashes(client: &Qdrant, collection: &str, fresh: bool) -> Result<HashSet<String>> {
    if fresh {
        eprintln!("Fresh index requested, ignoring existing data");
        return Ok(HashSet::new());
    }
    eprintln!("Loading existing hashes for resume...");
    get_existing_hashes(client, collection).await
}

impl IndexState {
    fn new(client: Qdrant, collection: String, embedder: Embedder, batch_size: usize) -> Self {
        IndexState {
            client,
            embedder,
            hashes: Mutex::new(HashSet::new()),
            batch_size,
            delay_ms: 0,
            collection,
            projects: ProjectResolver::default(),
        }
    }
}

async fn index_discovered_files(
    state: &IndexState,
    sources: &IndexSources<'_>,
    files: &[IndexFile],
    history_type: HistoryType,
) -> Result<usize> {
    let kind = history_type.as_str();
    let mut indexed = 0;
    eprintln!("Processing {} discovered files ({kind})...", files.len());

    for (position, file) in files.iter().enumerate() {
        match extract_index_file(file, sources, history_type) {
            Ok(mut chunks) => {
                let project =
                    file_project(&file.path, sources.claude_projects_dir, &state.projects);
                set_project(&mut chunks, project.as_deref());
                indexed += index_new_chunks(state, &chunks).await?
            }
            Err(error) => tracing::warn!("Failed to extract {}: {}", file.path.display(), error),
        }
        report_index_progress("Sources", position, files.len(), indexed);
    }
    eprintln!();
    Ok(indexed)
}

fn extract_index_file(
    file: &IndexFile,
    sources: &IndexSources<'_>,
    history_type: HistoryType,
) -> Result<Vec<IndexedChunk>> {
    let mut chunks = match file.format {
        IndexFileFormat::ClaudePi => {
            let base_path = if file.path.starts_with(sources.pi_sessions_dir) {
                sources.pi_sessions_dir
            } else if file.source == IndexFileSource::Archive {
                sources.claude_archive_dir
            } else {
                sources.claude_projects_dir
            };
            extract_claude_jsonl(&file.path, base_path, history_type)?
        }
        IndexFileFormat::ClaudeZst if file.source == IndexFileSource::Session => {
            extract_pi_zst(&file.path, sources.pi_sessions_dir, history_type)?
        }
        IndexFileFormat::ClaudeZst => extract_claude_zst(&file.path, history_type)?,
        IndexFileFormat::Codex => {
            let base_path = match file.source {
                IndexFileSource::Session => sources.codex_sessions_dir,
                IndexFileSource::Archive => sources.codex_archive_dir,
            };
            extract_codex_jsonl_history(&file.path, base_path, history_type)?
        }
    };

    if file.source == IndexFileSource::Archive {
        for chunk in &mut chunks {
            chunk.source = "archive".to_string();
        }
    }
    Ok(chunks)
}

fn set_project(chunks: &mut [IndexedChunk], project: Option<&str>) {
    for chunk in chunks {
        chunk.project = project.map(str::to_string);
    }
}

fn extract_claude_jsonl(
    path: &Path,
    base_path: &Path,
    history_type: HistoryType,
) -> Result<Vec<IndexedChunk>> {
    match history_type {
        HistoryType::Prompt => extract_jsonl(path, base_path),
        HistoryType::Answer => extract_jsonl_answers(path, base_path),
    }
}

fn extract_claude_zst(path: &Path, history_type: HistoryType) -> Result<Vec<IndexedChunk>> {
    match history_type {
        HistoryType::Prompt => extract_zst(path),
        HistoryType::Answer => extract_zst_answers(path),
    }
}

fn extract_pi_zst(
    path: &Path,
    base_path: &Path,
    history_type: HistoryType,
) -> Result<Vec<IndexedChunk>> {
    let mut chunks = extract_claude_zst(path, history_type)?;
    let relative_path = path.strip_prefix(base_path).unwrap_or(path);
    for chunk in &mut chunks {
        chunk.source = "session".to_string();
        chunk.path = relative_path.to_string_lossy().to_string();
    }
    Ok(chunks)
}

fn extract_codex_jsonl_history(
    path: &Path,
    base_path: &Path,
    history_type: HistoryType,
) -> Result<Vec<IndexedChunk>> {
    match history_type {
        HistoryType::Prompt => extract_codex_jsonl(path, base_path),
        HistoryType::Answer => extract_codex_jsonl_answers(path, base_path),
    }
}

fn report_index_progress(label: &str, position: usize, total: usize, indexed: usize) {
    eprint!("\r  {label}: {}/{total} (indexed: {indexed})", position + 1);
}

/// Filter and index new chunks, returning the count indexed.
async fn index_new_chunks(state: &IndexState, chunks: &[IndexedChunk]) -> Result<usize> {
    let new_chunks = {
        let hashes = state.hashes.lock().await;
        filter_new(chunks, &hashes)
    };
    if new_chunks.is_empty() {
        return Ok(0);
    }

    let indexed = index_chunks(
        &state.client,
        &state.embedder,
        &new_chunks,
        state.batch_size,
        &state.collection,
        state.delay_ms,
    )
    .await?;

    let mut hashes = state.hashes.lock().await;
    hashes.extend(new_chunks.iter().map(index_writer::history_hash));
    Ok(indexed)
}

fn read_index_file_format(path: &Path) -> Result<IndexFileFormat> {
    if is_jsonl_zst(path) {
        return Ok(IndexFileFormat::ClaudeZst);
    }
    if !is_jsonl(path) {
        anyhow::bail!("Unsupported file type: {}", path.display());
    }

    let file =
        std::fs::File::open(path).with_context(|| format!("failed to open {}", path.display()))?;
    match detect_jsonl_format(BufReader::new(file))
        .with_context(|| format!("failed to read {}", path.display()))?
    {
        Some(JsonlFormat::Codex) => Ok(IndexFileFormat::Codex),
        Some(JsonlFormat::ClaudePi) => Ok(IndexFileFormat::ClaudePi),
        None => anyhow::bail!("Unsupported JSONL session format: {}", path.display()),
    }
}

pub(crate) fn extract_single_file_history(
    path: &Path,
    history_type: HistoryType,
) -> Result<Vec<IndexedChunk>> {
    let base_path = path.parent().unwrap_or(path);
    let mut chunks = match read_index_file_format(path)? {
        IndexFileFormat::ClaudePi => extract_claude_jsonl(path, base_path, history_type)?,
        IndexFileFormat::ClaudeZst if is_pi_session_zst(path) => {
            extract_pi_zst(path, base_path, history_type)?
        }
        IndexFileFormat::ClaudeZst => extract_claude_zst(path, history_type)?,
        IndexFileFormat::Codex => extract_codex_jsonl_history(path, base_path, history_type)?,
    };
    if is_archive_session_path(path) {
        for chunk in &mut chunks {
            chunk.source = "archive".to_string();
        }
    }
    Ok(chunks)
}

fn is_archive_session_path(path: &Path) -> bool {
    let is_codex_archive = path
        .components()
        .any(|component| component.as_os_str() == "archived_sessions");
    let is_claude_archive = path.ancestors().any(|ancestor| {
        ancestor.file_name() == Some(OsStr::new("archive"))
            && ancestor.parent().and_then(Path::file_name) == Some(OsStr::new(".claude"))
    });
    is_codex_archive || is_claude_archive
}

/// Index a single conversation file (both prompts and answers).
pub async fn index_file(path: &Path, batch_size: usize) -> Result<usize> {
    let mut chunks = extract_file_chunks(path)?;
    if chunks.is_empty() {
        return Ok(0);
    }
    let claude_projects = dirs::home_dir()
        .context("no home directory")?
        .join(".claude/projects");
    let project = file_project(path, &claude_projects, &load_project_resolver()?);
    set_project(&mut chunks, project.as_deref());
    let (client, collection) = connect_history_collection().await?;
    let state = IndexState::new(client, collection, Embedder::new()?, batch_size);
    index_file_chunks(&state, &chunks).await
}

/// Prompt and answer chunks of one session file.
fn extract_file_chunks(path: &Path) -> Result<Vec<IndexedChunk>> {
    let mut chunks = extract_single_file_history(path, HistoryType::Prompt)?;
    chunks.extend(extract_single_file_history(path, HistoryType::Answer)?);
    Ok(chunks)
}

/// Index one file's chunks, looking up only the point IDs this file can write.
async fn index_file_chunks(state: &IndexState, chunks: &[IndexedChunk]) -> Result<usize> {
    let hashes = index_writer::fetch_file_hashes(&state.client, &state.collection, chunks).await?;
    *state.hashes.lock().await = hashes;
    index_new_chunks(state, chunks).await
}

/// Show collection statistics.
pub async fn show_stats() -> Result<()> {
    let client = connect_qdrant()?;
    let embedding = embedding_config()?;
    println!("{}", stats_line(&client, &embedding.collection).await?);
    Ok(())
}

/// One stats line; connection and auth errors are errors, not "not found".
async fn stats_line(client: &Qdrant, collection: &str) -> Result<String> {
    let exists = client
        .collection_exists(collection)
        .await
        .with_context(|| format!("failed to check collection {collection}"))?;
    if !exists {
        return Ok(format!("Session history ({collection}): not found"));
    }
    let info = client
        .collection_info(collection)
        .await
        .with_context(|| format!("failed to read collection {collection}"))?;
    let points = info
        .result
        .and_then(|result| result.points_count)
        .unwrap_or(0);
    Ok(format!("Session history ({collection}): {points} points"))
}

#[cfg(test)]
#[path = "index_pi_tests.rs"]
mod index_pi_tests;
#[cfg(test)]
#[path = "index_profile_tests.rs"]
mod index_profile_tests;
#[cfg(test)]
#[path = "index_tests.rs"]
pub(crate) mod index_tests;
