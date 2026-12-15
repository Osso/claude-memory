use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};

use qdrant_client::qdrant::{GetPointsBuilder, PointStruct, UpsertPointsBuilder, Value};

use super::*;
use crate::qdrant_hybrid::{VECTOR_SIZE, build_named_vectors, ensure_hybrid_collection};

const ARCHIVE_UUID: &str = "96f4a0d2-0d50-42a0-988f-b54fe9d42962";

struct Roots {
    base: PathBuf,
    claude_projects: PathBuf,
    claude_archive: PathBuf,
    codex_sessions: PathBuf,
    codex_archive: PathBuf,
    pi_sessions: PathBuf,
}

impl Roots {
    fn new() -> Self {
        let base = std::env::temp_dir().join(format!("cm-backfill-{}", uuid::Uuid::new_v4()));
        let roots = Self {
            claude_projects: base.join("claude/projects"),
            claude_archive: base.join("claude/archive"),
            codex_sessions: base.join("codex/sessions"),
            codex_archive: base.join("codex/archived_sessions"),
            pi_sessions: base.join("pi/sessions"),
            base,
        };
        for dir in [
            &roots.claude_projects,
            &roots.claude_archive,
            &roots.codex_sessions,
            &roots.codex_archive,
            &roots.pi_sessions,
        ] {
            std::fs::create_dir_all(dir).unwrap();
        }
        roots
    }

    fn sources(&self) -> IndexSources<'_> {
        IndexSources {
            claude_projects_dir: &self.claude_projects,
            claude_archive_dir: &self.claude_archive,
            codex_sessions_dir: &self.codex_sessions,
            codex_archive_dir: &self.codex_archive,
            pi_sessions_dir: &self.pi_sessions,
        }
    }
}

impl Drop for Roots {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.base);
    }
}

fn write(path: &Path, content: &str) {
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(path, content).unwrap();
}

fn pi_header(cwd: &str) -> String {
    format!("{{\"type\":\"session\",\"id\":\"x\",\"cwd\":\"{cwd}\"}}\n")
}

fn codex_header(cwd: &str) -> String {
    format!("{{\"type\":\"session_meta\",\"payload\":{{\"cwd\":\"{cwd}\"}}}}\n")
}

fn resolver() -> ProjectResolver {
    let prefixes = BTreeMap::from([
        ("alpha".to_string(), vec!["/work/alpha".to_string()]),
        ("beta".to_string(), vec!["/work/beta".to_string()]),
    ]);
    ProjectResolver::new(&prefixes, &[])
}

#[test]
fn indexed_paths_resolve_to_source_file_projects() {
    let roots = Roots::new();
    write(
        &roots
            .pi_sessions
            .join("--work-alpha--/2026-01-01T00-00-00-000Z_a.jsonl"),
        &pi_header("/work/alpha"),
    );
    let compressed = zstd::encode_all(pi_header("/work/beta").as_bytes(), 1).unwrap();
    let compressed_path = roots
        .pi_sessions
        .join("--work-beta--/2026-01-01T00-00-00-000Z_b.jsonl.zst");
    std::fs::create_dir_all(compressed_path.parent().unwrap()).unwrap();
    std::fs::write(&compressed_path, compressed).unwrap();
    write(
        &roots
            .pi_sessions
            .join("--elsewhere--/2026-01-01T00-00-00-000Z_c.jsonl"),
        &pi_header("/work/beta/sub"),
    );
    write(
        &roots
            .pi_sessions
            .join("----/2026-01-01T00-00-00-000Z_d.jsonl"),
        &pi_header("/tmp"),
    );
    write(
        &roots.claude_projects.join("-work-beta/uuid2.jsonl"),
        "{\"type\":\"user\"}\n",
    );
    write(
        &roots
            .codex_sessions
            .join("2026/01/01/rollout-2026-01-01T00-00-00-x.jsonl"),
        &codex_header("/work/beta"),
    );
    write(
        &roots
            .codex_archive
            .join("rollout-2026-01-02T00-00-00-y.jsonl"),
        &codex_header("/work/alpha"),
    );
    let sources = roots.sources();
    let names = FileNameIndex::build(&sources);
    let resolve = |source: &str, path: &str| {
        resolve_point_project(source, path, &sources, &names, &resolver())
    };
    let archive_name = format!("-work-alpha_{ARCHIVE_UUID}.jsonl.zst");

    let cases = [
        (
            "session",
            "--work-alpha--/2026-01-01T00-00-00-000Z_a.jsonl",
            Some("alpha"),
        ),
        (
            "session",
            "--work-beta--/2026-01-01T00-00-00-000Z_b.jsonl",
            Some("beta"),
        ),
        ("session", "2026-01-01T00-00-00-000Z_c.jsonl", Some("beta")),
        ("session", "2026-01-01T00-00-00-000Z_b.jsonl", Some("beta")),
        ("session", "2026-01-01T00-00-00-000Z_d.jsonl", None),
        ("session", "2026-01-01T00-00-00-000Z_missing.jsonl", None),
        ("session", "--work-alpha--/missing.jsonl", None),
        ("session", "-work-alpha/uuid1.jsonl", Some("alpha")),
        (
            "session",
            "-work-alpha/uuid1/subagents/agent-1.jsonl",
            Some("alpha"),
        ),
        ("session", "uuid2.jsonl", Some("beta")),
        ("archive", archive_name.as_str(), Some("alpha")),
        (
            "session",
            "2026/01/01/rollout-2026-01-01T00-00-00-x.jsonl",
            Some("beta"),
        ),
        (
            "archive",
            "rollout-2026-01-02T00-00-00-y.jsonl",
            Some("alpha"),
        ),
        (
            "session",
            "2026/01/02/rollout-2026-01-02T00-00-00-y.jsonl",
            Some("alpha"),
        ),
        ("session", "2026/01/03/rollout-missing.jsonl", None),
    ];
    for (source, path, expected) in cases {
        assert_eq!(
            resolve(source, path).as_deref(),
            expected,
            "{source} {path}"
        );
    }
}

fn point(id: u64, path: &str, project: Option<&str>) -> PointStruct {
    let mut payload: HashMap<String, Value> = [
        ("type", "prompt"),
        ("source", "session"),
        ("path", path),
        ("session_id", "s"),
    ]
    .into_iter()
    .map(|(key, value)| (key.to_string(), Value::from(value)))
    .collect();
    if let Some(project) = project {
        payload.insert(PROJECT_FIELD.to_string(), Value::from(project));
    }
    let embedding = vec![1.0; VECTOR_SIZE as usize];
    PointStruct::new(id, build_named_vectors(embedding, path), payload)
}

async fn stored_projects(client: &Qdrant, collection: &str) -> Vec<Option<String>> {
    let ids: Vec<PointId> = (1..=5).map(PointId::from).collect();
    let mut points = client
        .get_points(GetPointsBuilder::new(collection, ids).with_payload(true))
        .await
        .unwrap()
        .result;
    points.sort_by_key(|point| format!("{:?}", point.id));
    points
        .iter()
        .map(|point| {
            point
                .payload
                .get(PROJECT_FIELD)
                .and_then(|value| value.as_str().cloned())
        })
        .collect()
}

#[tokio::test]
async fn backfill_sets_missing_or_different_projects_and_dry_run_writes_nothing() {
    let roots = Roots::new();
    let collection = format!("test-backfill-{}", uuid::Uuid::new_v4());
    let client = connect_qdrant().unwrap();
    ensure_hybrid_collection(&client, &collection)
        .await
        .unwrap();
    let points = vec![
        point(1, "-work-alpha/uuid1.jsonl", None),
        point(2, "-work-alpha/uuid1.jsonl", Some("beta")),
        point(3, "-work-alpha/uuid1.jsonl", Some("alpha")),
        point(4, "-unknown/uuid9.jsonl", Some("keep")),
        point(5, "-unknown/uuid9.jsonl", None),
    ];
    client
        .upsert_points(UpsertPointsBuilder::new(&collection, points).wait(true))
        .await
        .unwrap();
    let sources = roots.sources();

    let dry = backfill_collection(&client, &collection, &sources, &resolver(), true)
        .await
        .unwrap();
    let after_dry = stored_projects(&client, &collection).await;
    let applied = backfill_collection(&client, &collection, &sources, &resolver(), false)
        .await
        .unwrap();
    let after_apply = stored_projects(&client, &collection).await;
    let indexed = client
        .collection_info(&collection)
        .await
        .unwrap()
        .result
        .unwrap()
        .payload_schema
        .contains_key(PROJECT_FIELD);
    let repeat = backfill_collection(&client, &collection, &sources, &resolver(), false)
        .await
        .unwrap();
    client.delete_collection(&collection).await.unwrap();

    let expected = BackfillCoverage {
        total: 5,
        with_project: 4,
        updated: 2,
        files: 2,
        unresolved_files: 1,
        per_project: BTreeMap::from([("alpha".to_string(), 3), ("keep".to_string(), 1)]),
    };
    let project = |value: &str| Some(value.to_string());
    assert_eq!(dry, expected);
    assert_eq!(
        after_dry,
        vec![
            None,
            project("beta"),
            project("alpha"),
            project("keep"),
            None
        ]
    );
    assert_eq!(applied, expected);
    assert_eq!(
        after_apply,
        vec![
            project("alpha"),
            project("alpha"),
            project("alpha"),
            project("keep"),
            None
        ]
    );
    assert!(indexed, "backfill creates the project keyword index");
    assert_eq!(repeat.updated, 0, "a second run changes nothing");
}
