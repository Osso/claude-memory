use anyhow::{Context, Result};
use claude_memory::{index, kb_search, page_index};
use std::path::{Path, PathBuf};

#[derive(Debug, Eq, PartialEq)]
pub(crate) struct IndexSourcePaths {
    pub claude_projects: PathBuf,
    pub claude_archive: PathBuf,
    pub codex_sessions: PathBuf,
    pub codex_archive: PathBuf,
    pub pi_sessions: PathBuf,
}

pub(crate) fn default_index_source_paths(home: &Path, config: &Path) -> IndexSourcePaths {
    IndexSourcePaths {
        claude_projects: home.join(".claude/projects"),
        claude_archive: home.join(".claude/archive"),
        codex_sessions: home.join(".codex/sessions"),
        codex_archive: home.join(".codex/archived_sessions"),
        pi_sessions: config.join("pi/agent/sessions"),
    }
}

pub struct IndexCommandOptions {
    pub archive: Option<PathBuf>,
    pub projects: Option<PathBuf>,
    pub codex_sessions: Option<PathBuf>,
    pub codex_archive: Option<PathBuf>,
    pub pi_sessions: Option<PathBuf>,
    pub batch_size: usize,
    pub fresh: bool,
    pub delay_ms: u64,
}

pub async fn run_index_cmd(options: IndexCommandOptions) -> Result<()> {
    let IndexCommandOptions {
        archive,
        projects,
        codex_sessions,
        codex_archive,
        pi_sessions,
        batch_size,
        fresh,
        delay_ms,
    } = options;
    let home = dirs::home_dir().context("no home directory")?;
    let config = dirs::config_dir().context("no config directory")?;
    let defaults = default_index_source_paths(&home, &config);
    let claude_projects = projects.unwrap_or(defaults.claude_projects);
    let claude_archive = archive.unwrap_or(defaults.claude_archive);
    let codex_sessions = codex_sessions.unwrap_or(defaults.codex_sessions);
    let codex_archive = codex_archive.unwrap_or(defaults.codex_archive);
    let pi_sessions = pi_sessions.unwrap_or(defaults.pi_sessions);
    let sources = index::IndexSources {
        claude_projects_dir: &claude_projects,
        claude_archive_dir: &claude_archive,
        codex_sessions_dir: &codex_sessions,
        codex_archive_dir: &codex_archive,
        pi_sessions_dir: &pi_sessions,
    };
    index::run_index_sources(&sources, batch_size, fresh, delay_ms).await
}

pub async fn run_backfill_projects_cmd(dry_run: bool) -> Result<()> {
    let home = dirs::home_dir().context("no home directory")?;
    let config = dirs::config_dir().context("no config directory")?;
    let paths = default_index_source_paths(&home, &config);
    let sources = index::IndexSources {
        claude_projects_dir: &paths.claude_projects,
        claude_archive_dir: &paths.claude_archive,
        codex_sessions_dir: &paths.codex_sessions,
        codex_archive_dir: &paths.codex_archive,
        pi_sessions_dir: &paths.pi_sessions,
    };
    claude_memory::backfill_projects::run_backfill_projects(&sources, dry_run).await
}

pub async fn run_index_file_cmd(path: &Path, batch_size: usize) -> Result<()> {
    let count = index::index_file(path, batch_size).await?;
    eprintln!("Indexed {} chunks from {}", count, path.display());
    Ok(())
}

pub fn run_kb_page_index_build(kb: Option<PathBuf>, output: Option<PathBuf>) -> Result<()> {
    let kb_dir = kb.unwrap_or_else(|| PathBuf::from(kb_search::DEFAULT_KB_DIR));
    let output_dir = output.unwrap_or_else(kb_search::default_index_dir);
    let summary = kb_search::build_text_index(&kb_dir, &output_dir)?;
    println!(
        "KB PageIndex: files={} nodes={} output={}",
        summary.files,
        summary.nodes,
        summary.index_path.display()
    );
    Ok(())
}

pub fn run_kb_page_index_query(
    query: &str,
    limit: usize,
    kb: Option<PathBuf>,
    index: Option<PathBuf>,
) -> Result<()> {
    let kb_dir = kb.unwrap_or_else(|| PathBuf::from(kb_search::DEFAULT_KB_DIR));
    let index_dir = index.unwrap_or_else(kb_search::default_index_dir);
    let results = kb_search::search_kb(&kb_dir, &index_dir, query, limit)?;
    print_kb_query_results(&results);
    Ok(())
}

fn print_kb_query_results(results: &[kb_search::KbSearchResult]) {
    if results.is_empty() {
        println!("(no KB notes found)");
        return;
    }
    for (index, result) in results.iter().enumerate() {
        println!(
            "{}. [kb] {}#{} > {} (score: {})",
            index + 1,
            result.path,
            result.node_id,
            result.heading,
            result.score
        );
        println!("   reason: {}", result.reason);
        println!("   text: {}\n", result.text);
    }
}

pub async fn run_page_index(
    projects: Option<PathBuf>,
    archive: Option<PathBuf>,
    codex_sessions: Option<PathBuf>,
    codex_archive: Option<PathBuf>,
    output: Option<PathBuf>,
    max_sessions: Option<usize>,
) -> Result<()> {
    let home = dirs::home_dir().context("no home directory")?;
    let projects_dir = projects.unwrap_or_else(|| home.join(".claude/projects"));
    let archive_dir = archive.unwrap_or_else(|| home.join(".claude/archive"));
    let codex_sessions_dir = codex_sessions.unwrap_or_else(|| home.join(".codex/sessions"));
    let codex_archive_dir = codex_archive.unwrap_or_else(|| home.join(".codex/archived_sessions"));
    let output_dir = output.unwrap_or_else(page_index::default_output_dir);
    let sources = page_index::PageIndexSources {
        claude_projects_dir: &projects_dir,
        claude_archive_dir: &archive_dir,
        codex_sessions_dir: &codex_sessions_dir,
        codex_archive_dir: &codex_archive_dir,
    };
    let summary = page_index::build_page_index(&sources, &output_dir, max_sessions)?;
    println!(
        "Transcript PageIndex: sessions={} nodes={} output={}",
        summary.sessions,
        summary.nodes,
        summary.output_dir.display()
    );
    Ok(())
}

pub fn run_transcript_page_index_document(doc: &str, index: Option<PathBuf>) -> Result<()> {
    let index_dir = index.unwrap_or_else(page_index::default_output_dir);
    let metadata = page_index::document_metadata(&index_dir, Path::new(doc))?;
    println!("{}", serde_json::to_string_pretty(&metadata)?);
    Ok(())
}

pub fn run_transcript_page_index_structure(doc: &str, index: Option<PathBuf>) -> Result<()> {
    let index_dir = index.unwrap_or_else(page_index::default_output_dir);
    let structure = page_index::document_structure(&index_dir, Path::new(doc))?;
    println!("{}", serde_json::to_string_pretty(&structure)?);
    Ok(())
}

pub fn run_transcript_page_index_content(
    doc: &str,
    locator: &str,
    index: Option<PathBuf>,
) -> Result<()> {
    let index_dir = index.unwrap_or_else(page_index::default_output_dir);
    let content = page_index::document_content(&index_dir, Path::new(doc), locator)?;
    print!("{}", content.text);
    Ok(())
}

pub fn run_transcript_page_index_query(
    query: &str,
    limit: usize,
    index: Option<PathBuf>,
) -> Result<()> {
    let index_dir = index.unwrap_or_else(page_index::default_output_dir);
    let results = page_index::query_index(&index_dir, query, limit)?;
    print_transcript_query_results(&results);
    Ok(())
}

fn print_transcript_query_results(results: &[page_index::PageIndexQueryResult]) {
    if results.is_empty() {
        println!("(no transcript notes found)");
        return;
    }
    for (index, result) in results.iter().enumerate() {
        println!(
            "{}. [transcript] {}#{} > {} (score: {})",
            index + 1,
            result.doc_id,
            result.node_id,
            result.title,
            result.score
        );
        println!("   source: {}", result.source_path);
        println!("   reason: {}", result.reason);
        println!("   next: {}\n", result.next_content_command);
    }
}
