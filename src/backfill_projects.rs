//! Backfill the `project` payload of existing session-history points.
//!
//! Each distinct `(source, path)` is located once and resolved like indexing
//! does; points are updated by ID only when their project is missing or differs.

use anyhow::{Context, Result};
use qdrant_client::Qdrant;
use qdrant_client::qdrant::{
    PayloadIncludeSelector, PointId, RetrievedPoint, ScrollPointsBuilder, SetPayloadPointsBuilder,
    Value,
};
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::time::Instant;
use walkdir::WalkDir;

use crate::config::embedding_config;
use crate::index::{IndexSources, PROJECT_FIELD, connect_qdrant, file_project};
use crate::project::{ProjectResolver, load_project_resolver};
use crate::qdrant_hybrid::{ensure_keyword_index, require_collection};

const SCROLL_PAGE_SIZE: u32 = 10_000;
const SET_PAYLOAD_BATCH: usize = 1000;

#[derive(Debug, Default, PartialEq, Eq)]
pub struct BackfillCoverage {
    pub total: usize,
    pub with_project: usize,
    pub updated: usize,
    pub files: usize,
    pub unresolved_files: usize,
    pub per_project: BTreeMap<String, usize>,
}

struct PointRecord {
    id: PointId,
    key: usize,
    project: Option<String>,
}

/// Session file names under the Pi and Claude roots, from one walk each.
/// Compressed files are also indexed under their uncompressed name because
/// compression keeps the indexed path.
struct FileNameIndex {
    pi: HashMap<String, PathBuf>,
    claude: HashMap<String, PathBuf>,
}

impl FileNameIndex {
    fn build(sources: &IndexSources<'_>) -> Self {
        Self {
            pi: index_file_names(sources.pi_sessions_dir),
            claude: index_file_names(sources.claude_projects_dir),
        }
    }
}

fn index_file_names(root: &Path) -> HashMap<String, PathBuf> {
    let mut names = HashMap::new();
    for entry in WalkDir::new(root).into_iter().filter_map(Result::ok) {
        if !entry.file_type().is_file() {
            continue;
        }
        let name = entry.file_name().to_string_lossy().into_owned();
        if let Some(plain) = name.strip_suffix(".zst") {
            names
                .entry(plain.to_string())
                .or_insert_with(|| entry.path().to_path_buf());
        }
        names.insert(name, entry.path().to_path_buf());
    }
    names
}

pub async fn run_backfill_projects(sources: &IndexSources<'_>, dry_run: bool) -> Result<()> {
    let started = Instant::now();
    let resolver = load_project_resolver()?;
    let client = connect_qdrant()?;
    let collection = embedding_config()?.collection;
    let coverage = backfill_collection(&client, &collection, sources, &resolver, dry_run).await?;
    print_coverage(&collection, &coverage, dry_run, started);
    Ok(())
}

async fn backfill_collection(
    client: &Qdrant,
    collection: &str,
    sources: &IndexSources<'_>,
    resolver: &ProjectResolver,
    dry_run: bool,
) -> Result<BackfillCoverage> {
    require_collection(client, collection).await?;
    let (keys, points) = scroll_points(client, collection).await?;
    let names = FileNameIndex::build(sources);
    let resolved: Vec<Option<String>> = keys
        .iter()
        .map(|(source, path)| resolve_point_project(source, path, sources, &names, resolver))
        .collect();
    let updates = plan_updates(&points, &resolved);
    let coverage = coverage_after(&points, &resolved, &updates);
    if !dry_run {
        ensure_keyword_index(client, collection, PROJECT_FIELD).await?;
        apply_updates(client, collection, updates).await?;
    }
    Ok(coverage)
}

type SourceKey = (String, String);

async fn scroll_points(
    client: &Qdrant,
    collection: &str,
) -> Result<(Vec<SourceKey>, Vec<PointRecord>)> {
    let mut keys = Vec::new();
    let mut key_ids: HashMap<SourceKey, usize> = HashMap::new();
    let mut points = Vec::new();
    let mut offset: Option<PointId> = None;
    loop {
        let mut request = ScrollPointsBuilder::new(collection)
            .limit(SCROLL_PAGE_SIZE)
            .with_payload(PayloadIncludeSelector::new(
                ["path", "source", "session_id", PROJECT_FIELD]
                    .map(str::to_string)
                    .to_vec(),
            ))
            .with_vectors(false);
        if let Some(offset) = offset.take() {
            request = request.offset(offset);
        }
        let page = client
            .scroll(request)
            .await
            .context("failed to scroll points")?;
        for point in page.result {
            let key = (
                payload_string(&point, "source"),
                payload_string(&point, "path"),
            );
            let next = keys.len();
            let key = *key_ids.entry(key.clone()).or_insert_with(|| {
                keys.push(key);
                next
            });
            points.push(PointRecord {
                project: point
                    .payload
                    .get(PROJECT_FIELD)
                    .and_then(|value| value.as_str().cloned()),
                id: point.id.context("scrolled point without id")?,
                key,
            });
        }
        offset = page.next_page_offset;
        if offset.is_none() {
            return Ok((keys, points));
        }
    }
}

fn payload_string(point: &RetrievedPoint, key: &str) -> String {
    point
        .payload
        .get(key)
        .and_then(|value| value.as_str().cloned())
        .unwrap_or_default()
}

/// Project of the file a point was indexed from.
fn resolve_point_project(
    source: &str,
    path: &str,
    sources: &IndexSources<'_>,
    names: &FileNameIndex,
    resolver: &ProjectResolver,
) -> Option<String> {
    let file = locate_session_file(source, path, sources, names)?;
    file_project(&file, sources.claude_projects_dir, resolver)
}

/// Map an indexed `(source, path)` to the file (or, for Claude, the logical
/// path) it came from. Paths are relative to their source root, or bare file
/// names when indexed by `index-file`.
fn locate_session_file(
    source: &str,
    path: &str,
    sources: &IndexSources<'_>,
    names: &FileNameIndex,
) -> Option<PathBuf> {
    let relative = Path::new(path);
    let name = relative.file_name()?.to_string_lossy();
    if name.starts_with("rollout-") {
        return [
            sources.codex_sessions_dir.join(relative),
            sources.codex_archive_dir.join(relative),
            sources.codex_archive_dir.join(name.as_ref()),
        ]
        .into_iter()
        .find(|candidate| candidate.is_file());
    }
    if source == "archive" {
        return Some(sources.claude_archive_dir.join(relative));
    }
    if relative.components().count() == 1 {
        return names
            .pi
            .get(name.as_ref())
            .or_else(|| names.claude.get(name.as_ref()))
            .cloned();
    }
    if path.starts_with("--") {
        return locate_pi_path(sources.pi_sessions_dir, relative);
    }
    Some(sources.claude_projects_dir.join(relative))
}

fn locate_pi_path(pi_sessions_dir: &Path, relative: &Path) -> Option<PathBuf> {
    let plain = pi_sessions_dir.join(relative);
    if plain.is_file() {
        return Some(plain);
    }
    let mut compressed = plain.into_os_string();
    compressed.push(".zst");
    Some(PathBuf::from(compressed)).filter(|path| path.is_file())
}

fn plan_updates(
    points: &[PointRecord],
    resolved: &[Option<String>],
) -> BTreeMap<String, Vec<PointId>> {
    let mut updates: BTreeMap<String, Vec<PointId>> = BTreeMap::new();
    for point in points {
        if let Some(project) = &resolved[point.key]
            && point.project.as_ref() != Some(project)
        {
            updates
                .entry(project.clone())
                .or_default()
                .push(point.id.clone());
        }
    }
    updates
}

fn coverage_after(
    points: &[PointRecord],
    resolved: &[Option<String>],
    updates: &BTreeMap<String, Vec<PointId>>,
) -> BackfillCoverage {
    let mut coverage = BackfillCoverage {
        total: points.len(),
        files: resolved.len(),
        unresolved_files: resolved.iter().filter(|project| project.is_none()).count(),
        updated: updates.values().map(Vec::len).sum(),
        ..BackfillCoverage::default()
    };
    for point in points {
        if let Some(project) = resolved[point.key].as_ref().or(point.project.as_ref()) {
            coverage.with_project += 1;
            *coverage.per_project.entry(project.clone()).or_default() += 1;
        }
    }
    coverage
}

async fn apply_updates(
    client: &Qdrant,
    collection: &str,
    updates: BTreeMap<String, Vec<PointId>>,
) -> Result<()> {
    for (project, ids) in updates {
        for batch in ids.chunks(SET_PAYLOAD_BATCH) {
            let payload =
                HashMap::from([(PROJECT_FIELD.to_string(), Value::from(project.clone()))]);
            client
                .set_payload(
                    SetPayloadPointsBuilder::new(collection, payload)
                        .points_selector(batch.to_vec())
                        .wait(true),
                )
                .await
                .with_context(|| format!("failed to set project `{project}`"))?;
        }
    }
    Ok(())
}

fn print_coverage(collection: &str, coverage: &BackfillCoverage, dry_run: bool, started: Instant) {
    let mode = if dry_run { " (dry run)" } else { "" };
    println!(
        "Backfill{mode} {collection}: points {} with project {} without {} updated {}; files {} unresolved {}; elapsed {:.1}s",
        coverage.total,
        coverage.with_project,
        coverage.total - coverage.with_project,
        coverage.updated,
        coverage.files,
        coverage.unresolved_files,
        started.elapsed().as_secs_f64()
    );
    for (project, count) in &coverage.per_project {
        println!("  {project}: {count}");
    }
}

#[cfg(test)]
#[path = "backfill_projects_tests.rs"]
mod tests;
