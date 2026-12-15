use std::collections::HashSet;
use std::path::{Path, PathBuf};

use tokio::sync::Mutex;

use super::index_tests::start_embedding_server;
use super::{
    IndexFile, IndexFileSource, IndexSources, IndexState, PROJECT_FIELD, collect_index_files,
    connect_qdrant, extract_single_file_history, get_existing_hashes, index_discovered_files,
    search_prompt_and_answer_sources_with,
};
use crate::embed::Embedder;
use crate::extract::HistoryType;
use crate::project::ProjectResolver;
use crate::qdrant_hybrid::{ensure_hybrid_collection, ensure_keyword_index};
use qdrant_client::qdrant::ScrollPointsBuilder;
use std::collections::BTreeMap;

const SESSION_ID: &str = "019f-pi-compression-fixture";
const TRANSCRIPT: &str = concat!(
    "{\"type\":\"session\",\"version\":3,\"id\":\"019f-pi-compression-fixture\",\"cwd\":\"/tmp\"}\n",
    "{\"type\":\"message\",\"id\":\"user0001\",\"parentId\":null,\"message\":{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"Pi compressed prompt\"}]}}\n",
    "{\"type\":\"message\",\"id\":\"asst0001\",\"parentId\":\"user0001\",\"message\":{\"role\":\"assistant\",\"content\":[{\"type\":\"text\",\"text\":\"Pi compressed answer\"}]}}\n",
);

fn create_pi_directory() -> PathBuf {
    let root = std::env::temp_dir().join(format!("pi-compressed-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&root).unwrap();
    root
}

fn sources<'a>(pi: &'a Path, unused: &'a Path) -> IndexSources<'a> {
    IndexSources {
        claude_projects_dir: unused,
        claude_archive_dir: unused,
        codex_sessions_dir: unused,
        codex_archive_dir: unused,
        pi_sessions_dir: pi,
    }
}

fn write_compressed(path: &Path, transcript: &str) {
    let compressed = zstd::encode_all(transcript.as_bytes(), 1).unwrap();
    std::fs::write(path, compressed).unwrap();
}

async fn index_both(state: &IndexState, sources: &IndexSources<'_>, files: &[IndexFile]) -> usize {
    let prompts = index_discovered_files(state, sources, files, HistoryType::Prompt)
        .await
        .unwrap();
    let answers = index_discovered_files(state, sources, files, HistoryType::Answer)
        .await
        .unwrap();
    prompts + answers
}

async fn search_records(state: &IndexState) -> Vec<(String, String, String, String)> {
    let results = search_prompt_and_answer_sources_with(
        &state.client,
        &state.embedder,
        &state.collection,
        "Pi compressed",
        10,
        &["session", "archive"],
        None,
    )
    .await
    .unwrap();
    let mut records: Vec<_> = results
        .prompts
        .unwrap()
        .into_iter()
        .chain(results.answers.unwrap())
        .map(|result| {
            (
                result.record_type,
                result.text,
                result.source,
                result.session_id,
            )
        })
        .collect();
    records.sort();
    records
}

fn expected_records() -> Vec<(String, String, String, String)> {
    vec![
        (
            "answer".into(),
            "Assistant: Pi compressed answer".into(),
            "session".into(),
            SESSION_ID.into(),
        ),
        (
            "prompt".into(),
            "User: Pi compressed prompt".into(),
            "session".into(),
            SESSION_ID.into(),
        ),
    ]
}

#[test]
fn compressed_pi_discovery_validates_decoded_session_header() {
    let root = create_pi_directory();
    let unused = root.join("unused");
    let valid = root.join(format!("{SESSION_ID}.jsonl.zst"));
    write_compressed(&valid, TRANSCRIPT);
    // A later session record must not validate a non-session first record.
    write_compressed(
        &root.join("runtime-events.jsonl.zst"),
        &format!("{{\"type\":\"runtime\"}}\n{TRANSCRIPT}"),
    );
    let files = collect_index_files(&sources(&root, &unused));
    std::fs::remove_dir_all(&root).unwrap();

    let paths: Vec<_> = files.iter().map(|file| file.path.clone()).collect();
    assert_eq!(
        paths,
        vec![valid],
        "discover only decoded type=session headers"
    );
    assert_eq!(files[0].source, IndexFileSource::Session);
}

#[test]
fn compressed_pi_single_file_preserves_session_metadata() {
    let root = create_pi_directory();
    let path = root.join(format!("{SESSION_ID}.jsonl.zst"));
    write_compressed(&path, TRANSCRIPT);
    let chunks: Vec<_> = [HistoryType::Prompt, HistoryType::Answer]
        .into_iter()
        .flat_map(|kind| extract_single_file_history(&path, kind).unwrap())
        .collect();
    std::fs::remove_dir_all(root).unwrap();

    assert_eq!(chunks.len(), 2);
    for chunk in chunks {
        assert_eq!(chunk.source, "session");
        assert_eq!(chunk.session_id.as_deref(), Some(SESSION_ID));
        assert_eq!(chunk.path, format!("{SESSION_ID}.jsonl.zst"));
    }
}

#[tokio::test]
async fn compressed_pi_fixture_is_searchable_as_session() {
    let root = create_pi_directory();
    let unused = root.join("unused");
    let path = root.join(format!("{SESSION_ID}.jsonl.zst"));
    write_compressed(&path, TRANSCRIPT);
    let collection = format!("test-pi-compressed-{}", uuid::Uuid::new_v4());
    let client = connect_qdrant().unwrap();
    ensure_hybrid_collection(&client, &collection)
        .await
        .unwrap();
    let (url, _, shutdown, server) = start_embedding_server().await;
    let state = IndexState {
        client,
        embedder: Embedder::with_url(url),
        hashes: Mutex::new(HashSet::new()),
        batch_size: 1,
        delay_ms: 0,
        collection,
        projects: Default::default(),
    };
    let files = collect_index_files(&sources(&root, &unused));
    let indexed = index_both(&state, &sources(&root, &unused), &files).await;
    let records = search_records(&state).await;
    shutdown.send(()).unwrap();
    server.await.unwrap();
    state
        .client
        .delete_collection(&state.collection)
        .await
        .unwrap();
    std::fs::remove_dir_all(root).unwrap();

    assert_eq!(indexed, 2);
    assert_eq!(records, expected_records());
}

#[tokio::test]
async fn indexed_pi_points_carry_project_resolved_from_header_cwd() {
    let root = create_pi_directory();
    let unused = root.join("unused");
    write_compressed(&root.join(format!("{SESSION_ID}.jsonl.zst")), TRANSCRIPT);
    let collection = format!("test-pi-project-{}", uuid::Uuid::new_v4());
    let client = connect_qdrant().unwrap();
    ensure_hybrid_collection(&client, &collection)
        .await
        .unwrap();
    ensure_keyword_index(&client, &collection, PROJECT_FIELD)
        .await
        .unwrap();
    ensure_keyword_index(&client, &collection, PROJECT_FIELD)
        .await
        .unwrap();
    let (url, _, shutdown, server) = start_embedding_server().await;
    let prefixes = BTreeMap::from([("tmp-project".to_string(), vec!["/tmp".to_string()])]);
    let state = IndexState {
        client,
        embedder: Embedder::with_url(url),
        hashes: Mutex::new(HashSet::new()),
        batch_size: 1,
        delay_ms: 0,
        collection,
        projects: ProjectResolver::new(&prefixes, &[]),
    };
    let sources = sources(&root, &unused);
    index_both(&state, &sources, &collect_index_files(&sources)).await;
    let page = state
        .client
        .scroll(ScrollPointsBuilder::new(&state.collection).with_payload(true))
        .await
        .unwrap();
    let info = state
        .client
        .collection_info(&state.collection)
        .await
        .unwrap();
    shutdown.send(()).unwrap();
    server.await.unwrap();
    state
        .client
        .delete_collection(&state.collection)
        .await
        .unwrap();
    std::fs::remove_dir_all(root).unwrap();

    let projects: Vec<_> = page
        .result
        .iter()
        .map(|point| point.payload.get("project").cloned())
        .collect();
    assert_eq!(projects, vec![Some("tmp-project".into()); 2]);
    assert!(
        info.result
            .unwrap()
            .payload_schema
            .contains_key(PROJECT_FIELD),
        "project keyword index exists"
    );
}

#[tokio::test]
async fn compressed_pi_rename_retains_search_results_without_duplicates_after_restart() {
    let root = create_pi_directory();
    let unused = root.join("unused");
    let plain = root.join(format!("{SESSION_ID}.jsonl"));
    std::fs::write(&plain, TRANSCRIPT).unwrap();
    let collection = format!("test-pi-rename-{}", uuid::Uuid::new_v4());
    let client = connect_qdrant().unwrap();
    ensure_hybrid_collection(&client, &collection)
        .await
        .unwrap();
    let (url, _, shutdown, server) = start_embedding_server().await;
    let state = IndexState {
        client,
        embedder: Embedder::with_url(url.clone()),
        hashes: Mutex::new(HashSet::new()),
        batch_size: 1,
        delay_ms: 0,
        collection: collection.clone(),
        projects: Default::default(),
    };
    let sources = sources(&root, &unused);
    let first = index_both(&state, &sources, &collect_index_files(&sources)).await;
    let before = search_records(&state).await;
    drop(state);
    std::fs::remove_file(&plain).unwrap();
    write_compressed(&root.join(format!("{SESSION_ID}.jsonl.zst")), TRANSCRIPT);

    let client = connect_qdrant().unwrap();
    let persisted_hashes = get_existing_hashes(&client, &collection).await.unwrap();
    let hash_count = persisted_hashes.len();
    let restarted = IndexState {
        client,
        embedder: Embedder::with_url(url),
        hashes: Mutex::new(persisted_hashes),
        batch_size: 1,
        delay_ms: 0,
        collection,
        projects: Default::default(),
    };
    let compressed_files = collect_index_files(&sources);
    let second = index_both(&restarted, &sources, &compressed_files).await;
    let after = search_records(&restarted).await;
    let points = restarted
        .client
        .collection_info(&restarted.collection)
        .await
        .unwrap()
        .result
        .unwrap()
        .points_count
        .unwrap();
    shutdown.send(()).unwrap();
    server.await.unwrap();
    restarted
        .client
        .delete_collection(&restarted.collection)
        .await
        .unwrap();
    std::fs::remove_dir_all(root).unwrap();

    assert_eq!(first, 2);
    assert_eq!(before, expected_records());
    assert_eq!(
        hash_count, 2,
        "reload both persisted prompt and answer hashes"
    );
    assert_eq!(
        compressed_files.len(),
        1,
        "compressed replacement must be discovered"
    );
    assert_eq!(
        second, 0,
        "compression must not create new history identities"
    );
    assert_eq!(after, before);
    assert_eq!(points, 2, "retain exactly one prompt and one answer");
}
