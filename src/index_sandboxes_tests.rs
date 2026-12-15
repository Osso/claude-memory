use std::path::{Path, PathBuf};

use qdrant_client::qdrant::ScrollPointsBuilder;

use super::super::index_tests::start_embedding_server;
use super::super::{IndexState, connect_qdrant};
use super::*;
use crate::embed::Embedder;
use crate::qdrant_hybrid::ensure_hybrid_collection;

fn transcript(id: &str, prompt: &str) -> String {
    format!(
        concat!(
            "{{\"type\":\"session\",\"version\":3,\"id\":\"{id}\",\"cwd\":\"/elsewhere\"}}\n",
            "{{\"type\":\"message\",\"message\":{{\"role\":\"user\",\"content\":[{{\"type\":\"text\",\"text\":\"{prompt}\"}}]}}}}\n",
        ),
        id = id,
        prompt = prompt,
    )
}

/// Sandbox root with one real session, plus files that must be ignored:
/// a symlinked file, a symlinked directory, a session outside `.pi-move-*`,
/// and an unsupported file that fails extraction.
fn sandbox_fixture() -> (PathBuf, PathBuf) {
    let base = std::env::temp_dir().join(format!("cm-sandbox-{}", uuid::Uuid::new_v4()));
    let root = base.join("root");
    let moved = root.join(".pi-move-abc");
    std::fs::create_dir_all(moved.join("nested")).unwrap();
    std::fs::create_dir_all(root.join("other")).unwrap();
    let outside = base.join("outside");
    std::fs::create_dir_all(&outside).unwrap();

    std::fs::write(
        moved.join("nested/s1.jsonl"),
        transcript("s1", "sandbox prompt one"),
    )
    .unwrap();
    std::fs::write(moved.join("bad.jsonl"), "{\"type\":\"runtime\"}\n").unwrap();
    std::fs::write(
        root.join("other/s2.jsonl"),
        transcript("s2", "not in a move dir"),
    )
    .unwrap();
    std::fs::write(outside.join("secret.jsonl"), transcript("s3", "secret")).unwrap();
    std::os::unix::fs::symlink(outside.join("secret.jsonl"), moved.join("link.jsonl")).unwrap();
    std::os::unix::fs::symlink(&outside, moved.join("linkdir")).unwrap();
    (base, root)
}

async fn indexed_payloads(state: &IndexState) -> Vec<(String, String)> {
    let page = state
        .client
        .scroll(
            ScrollPointsBuilder::new(&state.collection)
                .with_payload(true)
                .limit(100),
        )
        .await
        .unwrap();
    let mut payloads: Vec<_> = page
        .result
        .iter()
        .map(|point| {
            let get = |key: &str| {
                point
                    .payload
                    .get(key)
                    .and_then(|value| value.as_str().cloned())
                    .unwrap_or_default()
            };
            (get("path"), get("project"))
        })
        .collect();
    payloads.sort();
    payloads
}

#[tokio::test]
async fn sandbox_indexing_forces_project_skips_links_and_is_incremental() {
    let (base, root) = sandbox_fixture();
    let state_path = base.join("state/sandbox-index.json");
    let entries = vec![RegistryEntry {
        id: "sandbox-project".into(),
        root: root.clone(),
    }];
    let collection = format!("test-sandbox-{}", uuid::Uuid::new_v4());
    let client = connect_qdrant().unwrap();
    ensure_hybrid_collection(&client, &collection)
        .await
        .unwrap();
    let (url, _, shutdown, server) = start_embedding_server().await;
    let state = IndexState::new(client, collection, Embedder::with_url(url), 4);

    let first = index_sandboxes_with(&state, &entries, &state_path)
        .await
        .unwrap();
    let payloads = indexed_payloads(&state).await;
    let second = index_sandboxes_with(&state, &entries, &state_path)
        .await
        .unwrap();
    std::fs::write(
        root.join(".pi-move-abc/nested/s1.jsonl"),
        transcript("s1", "sandbox prompt changed"),
    )
    .unwrap();
    let third = index_sandboxes_with(&state, &entries, &state_path)
        .await
        .unwrap();
    let recorded: Vec<String> = load_stamps(&state_path).unwrap().into_keys().collect();

    shutdown.send(()).unwrap();
    server.await.unwrap();
    state
        .client
        .delete_collection(&state.collection)
        .await
        .unwrap();
    std::fs::remove_dir_all(&base).unwrap();

    let expected_path = Path::new(".pi-move-abc/nested/s1.jsonl");
    assert_eq!(
        first,
        SandboxSummary {
            seen: 2,
            indexed: 1,
            skipped: 0,
            failed: 1,
            chunks: 1,
        },
        "only the real session and the unsupported file are walked"
    );
    assert_eq!(
        payloads,
        vec![(
            expected_path.to_string_lossy().into_owned(),
            "sandbox-project".to_string()
        )]
    );
    assert_eq!(
        second,
        SandboxSummary {
            seen: 2,
            indexed: 0,
            skipped: 1,
            failed: 1,
            chunks: 0,
        },
        "unchanged files are skipped; failures are retried"
    );
    assert_eq!((third.indexed, third.chunks), (1, 1));
    assert_eq!(
        recorded,
        vec![root.join(expected_path).to_string_lossy().into_owned()]
    );
}

/// The sandbox user swaps a discovered file, or its parent directory, for a
/// symlink to an osso-private file before the indexer opens it.
#[tokio::test]
async fn symlink_swaps_after_discovery_are_not_indexed() {
    let base = std::env::temp_dir().join(format!("cm-sandbox-swap-{}", uuid::Uuid::new_v4()));
    let moved = base.join("root/.pi-move-x");
    let private = base.join("private");
    std::fs::create_dir_all(moved.join("dir")).unwrap();
    std::fs::create_dir_all(&private).unwrap();
    std::fs::write(moved.join("kept.jsonl"), transcript("kept", "kept prompt")).unwrap();
    std::fs::write(moved.join("file.jsonl"), transcript("file", "decoy")).unwrap();
    std::fs::write(
        moved.join("dir/nested.jsonl"),
        transcript("nested", "decoy"),
    )
    .unwrap();
    std::fs::write(private.join("file.jsonl"), transcript("file", "private")).unwrap();
    std::fs::write(
        private.join("nested.jsonl"),
        transcript("nested", "private"),
    )
    .unwrap();
    let entries = vec![RegistryEntry {
        id: "swap-project".into(),
        root: base.join("root"),
    }];
    let mut files = discover_sandbox_files(&entries);
    files.sort_by(|a, b| a.path.cmp(&b.path));
    std::fs::remove_file(moved.join("file.jsonl")).unwrap();
    std::os::unix::fs::symlink(private.join("file.jsonl"), moved.join("file.jsonl")).unwrap();
    std::fs::rename(moved.join("dir"), moved.join("dir-old")).unwrap();
    std::os::unix::fs::symlink(&private, moved.join("dir")).unwrap();

    let collection = format!("test-sandbox-swap-{}", uuid::Uuid::new_v4());
    let client = connect_qdrant().unwrap();
    ensure_hybrid_collection(&client, &collection)
        .await
        .unwrap();
    let (url, _, shutdown, server) = start_embedding_server().await;
    let state = IndexState::new(client, collection, Embedder::with_url(url), 4);
    let mut outcomes = Vec::new();
    for file in &files {
        let name = file
            .path
            .file_name()
            .unwrap()
            .to_string_lossy()
            .into_owned();
        outcomes.push((name, index_sandbox_file(&state, file).await.is_ok()));
    }
    let payloads = indexed_payloads(&state).await;

    shutdown.send(()).unwrap();
    server.await.unwrap();
    state
        .client
        .delete_collection(&state.collection)
        .await
        .unwrap();
    std::fs::remove_dir_all(&base).unwrap();

    assert_eq!(
        outcomes,
        vec![
            ("nested.jsonl".to_string(), false),
            ("file.jsonl".to_string(), false),
            ("kept.jsonl".to_string(), true),
        ]
    );
    assert_eq!(
        payloads,
        vec![(
            ".pi-move-x/kept.jsonl".to_string(),
            "swap-project".to_string()
        )]
    );
}

#[test]
fn unreadable_state_is_an_error_not_an_empty_state() {
    let base = std::env::temp_dir().join(format!("cm-sandbox-state-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&base).unwrap();
    let path = base.join("sandbox-index.json");
    std::fs::write(&path, "not json").unwrap();

    let result = load_stamps(&path);
    std::fs::remove_dir_all(&base).unwrap();

    assert!(result.is_err());
}
