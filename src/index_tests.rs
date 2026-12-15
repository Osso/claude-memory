use std::collections::{HashMap, HashSet};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

use qdrant_client::Qdrant;
use qdrant_client::qdrant::{
    PointStruct, ScoredPoint, SearchPointsBuilder, UpsertPointsBuilder, Value,
};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::oneshot;
use tokio::task::JoinHandle;

use crate::chunk::Chunk;
use crate::embed::Embedder;
use crate::extract::{HistoryType, IndexedChunk};
use crate::index::{
    IndexFileFormat, IndexFileSource, IndexSources, build_search_results, collect_index_files,
    connect_qdrant, extract_single_file_history, filter_new, get_string, global_history_filter,
    history_filter, history_filter_for_sessions, history_hash, query_matching_session_ids,
    search_prompt_and_answer_sources_with,
};
use crate::qdrant_hybrid::{VECTOR_SIZE, build_named_vectors, ensure_hybrid_collection};

fn make_chunk(hash: &str) -> IndexedChunk {
    IndexedChunk {
        chunk: Chunk {
            text: format!("text for {}", hash),
            hash: hash.to_string(),
        },
        history_type: HistoryType::Prompt,
        source: "session".to_string(),
        path: "/some/path".to_string(),
        session_id: None,
        project: None,
    }
}

fn str_value(s: &str) -> Value {
    Value {
        kind: Some(qdrant_client::qdrant::value::Kind::StringValue(
            s.to_string(),
        )),
    }
}

fn make_scored_point(
    history_type: HistoryType,
    text: &str,
    source: &str,
    path: &str,
    session_id: &str,
    score: f32,
) -> ScoredPoint {
    let payload = [
        ("type".to_string(), str_value(history_type.as_str())),
        ("text".to_string(), str_value(text)),
        ("source".to_string(), str_value(source)),
        ("path".to_string(), str_value(path)),
        ("session_id".to_string(), str_value(session_id)),
    ]
    .into();
    ScoredPoint {
        id: None,
        payload,
        score,
        version: 0,
        vectors: None,
        shard_key: None,
        order_value: None,
    }
}

#[test]
fn index_sources_discover_claude_codex_and_pi_sessions() {
    let root = std::env::temp_dir().join(format!("index-sources-{}", uuid::Uuid::new_v4()));
    let claude_projects = root.join("claude/projects/project");
    let claude_archive = root.join("claude/archive");
    let codex_sessions = root.join("codex/sessions/2026/07/18");
    let codex_archive = root.join("codex/archived_sessions");
    let pi_sessions = root.join("pi/sessions/project");
    for directory in [
        &claude_projects,
        &claude_archive,
        &codex_sessions,
        &codex_archive,
        &pi_sessions,
    ] {
        std::fs::create_dir_all(directory).unwrap();
    }
    std::fs::write(claude_projects.join("claude.jsonl"), "").unwrap();
    std::fs::write(claude_archive.join("claude.jsonl.zst"), "").unwrap();
    std::fs::write(
        claude_archive.join("claude-uncompressed.jsonl"),
        r#"{"type":"user","message":{"content":"Archived Claude prompt"}}
"#,
    )
    .unwrap();
    std::fs::write(codex_sessions.join("codex.jsonl"), "").unwrap();
    std::fs::write(codex_archive.join("codex-archive.jsonl"), "").unwrap();
    let pi_header = r#"{"type":"session","version":3,"id":"fixture","timestamp":"2026-07-18T00:00:00Z","cwd":"/tmp"}
"#;
    std::fs::write(pi_sessions.join("pi-active.jsonl"), pi_header).unwrap();
    let archived_pi_dir = pi_sessions.join("archived-project");
    std::fs::create_dir_all(&archived_pi_dir).unwrap();
    std::fs::write(archived_pi_dir.join("pi-archived.jsonl"), pi_header).unwrap();
    let detached_jobs = pi_sessions.join("detached-jobs/job");
    std::fs::create_dir_all(&detached_jobs).unwrap();
    std::fs::write(
        detached_jobs.join("runtime-events.jsonl"),
        r#"{"kind":"progress","update":{"type":"console"}}
"#,
    )
    .unwrap();

    let sources = IndexSources {
        claude_projects_dir: &root.join("claude/projects"),
        claude_archive_dir: &claude_archive,
        codex_sessions_dir: &root.join("codex/sessions"),
        codex_archive_dir: &codex_archive,
        pi_sessions_dir: &root.join("pi/sessions"),
    };
    let files = collect_index_files(&sources);
    let observed: HashSet<_> = files
        .iter()
        .map(|file| (file.format, file.source))
        .collect();

    let pi_paths: HashSet<_> = files
        .iter()
        .filter(|file| file.path.starts_with(root.join("pi/sessions")))
        .map(|file| file.path.file_name().unwrap().to_string_lossy().to_string())
        .collect();

    assert_eq!(files.len(), 7);
    assert_eq!(
        pi_paths,
        HashSet::from([
            "pi-active.jsonl".to_string(),
            "pi-archived.jsonl".to_string(),
        ])
    );
    assert_eq!(
        observed,
        HashSet::from([
            (IndexFileFormat::ClaudePi, IndexFileSource::Session),
            (IndexFileFormat::ClaudePi, IndexFileSource::Archive),
            (IndexFileFormat::ClaudeZst, IndexFileSource::Archive),
            (IndexFileFormat::Codex, IndexFileSource::Session),
            (IndexFileFormat::Codex, IndexFileSource::Archive),
        ])
    );
    let _ = std::fs::remove_dir_all(root);
}

#[test]
fn index_file_extracts_claude_codex_and_pi_prompt_answer_records() {
    let root = std::env::temp_dir().join(format!("index-file-formats-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&root).unwrap();
    let claude = root.join("claude.jsonl");
    let codex = root.join("codex.jsonl");
    let pi = root.join("pi.jsonl");
    std::fs::write(
        &claude,
        r#"{"type":"user","message":{"content":"Claude prompt"}}
{"type":"assistant","message":{"content":[{"type":"text","text":"Claude answer"}]}}
"#,
    )
    .unwrap();
    std::fs::write(
        &codex,
        r#"{"timestamp":"2026-07-18T00:00:00Z","type":"response_item","payload":{"type":"message","role":"user","content":[{"type":"input_text","text":"Codex prompt"}]}}
{"timestamp":"2026-07-18T00:00:01Z","type":"response_item","payload":{"type":"message","role":"assistant","content":[{"type":"output_text","text":"Codex answer"}]}}
"#,
    )
    .unwrap();
    std::fs::write(
        &pi,
        r#"{"type":"session","version":3,"id":"pi-fixture","timestamp":"2026-07-18T00:00:00Z","cwd":"/tmp"}
{"type":"message","id":"user0001","parentId":null,"timestamp":"2026-07-18T00:00:01Z","message":{"role":"user","content":[{"type":"text","text":"Pi prompt"}]}}
{"type":"message","id":"asst0001","parentId":"user0001","timestamp":"2026-07-18T00:00:02Z","message":{"role":"assistant","content":[{"type":"thinking","thinking":"skip"},{"type":"text","text":"Pi answer"},{"type":"toolCall","id":"call-1","name":"read","arguments":{}}]}}
"#,
    )
    .unwrap();

    for (path, prompt, answer) in [
        (&claude, "User: Claude prompt", "Assistant: Claude answer"),
        (&codex, "User: Codex prompt", "Assistant: Codex answer"),
        (&pi, "User: Pi prompt", "Assistant: Pi answer"),
    ] {
        let prompts = extract_single_file_history(path, HistoryType::Prompt).unwrap();
        let answers = extract_single_file_history(path, HistoryType::Answer).unwrap();
        assert_eq!(prompts.len(), 1, "prompt count for {}", path.display());
        assert_eq!(answers.len(), 1, "answer count for {}", path.display());
        assert_eq!(prompts[0].history_type, HistoryType::Prompt);
        assert_eq!(answers[0].history_type, HistoryType::Answer);
        assert_eq!(prompts[0].chunk.text, prompt);
        assert_eq!(answers[0].chunk.text, answer);
    }
    let _ = std::fs::remove_dir_all(root);
}

#[test]
fn index_file_marks_uncompressed_claude_archive_as_archive_source() {
    let root = std::env::temp_dir().join(format!(
        "index-file-claude-archive-{}",
        uuid::Uuid::new_v4()
    ));
    let archive = root.join(".claude/archive");
    std::fs::create_dir_all(&archive).unwrap();
    let path = archive.join("claude-archive.jsonl");
    std::fs::write(
        &path,
        r#"{"type":"user","message":{"content":"Archived Claude prompt"}}
"#,
    )
    .unwrap();

    let prompts = extract_single_file_history(&path, HistoryType::Prompt).unwrap();

    assert_eq!(prompts.len(), 1);
    assert_eq!(prompts[0].source, "archive");
    let _ = std::fs::remove_dir_all(root);
}

#[test]
fn index_file_marks_codex_archived_sessions_as_archive_source() {
    let root =
        std::env::temp_dir().join(format!("index-file-codex-archive-{}", uuid::Uuid::new_v4()));
    let archive = root.join(".codex/archived_sessions");
    std::fs::create_dir_all(&archive).unwrap();
    let path = archive.join("codex-archive.jsonl");
    std::fs::write(
        &path,
        r#"{"type":"response_item","payload":{"type":"message","role":"user","content":[{"type":"input_text","text":"Archived Codex prompt"}]}}
"#,
    )
    .unwrap();

    let prompts = extract_single_file_history(&path, HistoryType::Prompt).unwrap();

    assert_eq!(prompts.len(), 1);
    assert_eq!(prompts[0].source, "archive");
    let _ = std::fs::remove_dir_all(root);
}

#[test]
fn index_file_rejects_headerless_pi_runtime_message_jsonl() {
    let root = std::env::temp_dir().join(format!("index-file-pi-runtime-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&root).unwrap();
    let path = root.join("runtime-message.jsonl");
    std::fs::write(
        &path,
        r#"{"type":"message","id":"runtime","parentId":null,"message":{"role":"user","content":[{"type":"text","text":"not a session"}]}}
"#,
    )
    .unwrap();

    let error = extract_single_file_history(&path, HistoryType::Prompt).unwrap_err();

    assert!(
        error
            .to_string()
            .contains("Unsupported JSONL session format")
    );
    let _ = std::fs::remove_dir_all(root);
}

// --- filter_new ---

#[test]
fn filter_new_keeps_new_items() {
    let chunks = vec![make_chunk("aaa"), make_chunk("bbb")];
    let result = filter_new(&chunks, &HashSet::new());
    assert_eq!(result.len(), 2);
    assert_eq!(result[0].chunk.hash, "aaa");
    assert_eq!(result[1].chunk.hash, "bbb");
}

#[test]
fn filter_new_removes_existing_hashes() {
    let chunks = vec![make_chunk("aaa"), make_chunk("bbb")];
    let existing: HashSet<String> = [history_hash(&chunks[0])].into();
    let result = filter_new(&chunks, &existing);
    assert_eq!(result.len(), 1);
    assert_eq!(result[0].chunk.hash, "bbb");
}

#[test]
fn filter_new_empty_input_returns_empty() {
    let existing: HashSet<String> = ["aaa".to_string()].into();
    assert!(filter_new(&[], &existing).is_empty());
}

#[test]
fn filter_new_all_duplicates_returns_empty() {
    let chunks = vec![make_chunk("aaa"), make_chunk("bbb")];
    let existing: HashSet<String> = chunks.iter().map(history_hash).collect();
    assert!(filter_new(&chunks, &existing).is_empty());
}

#[test]
fn filter_new_deduplicates_within_input() {
    let chunks = vec![make_chunk("aaa"), make_chunk("aaa"), make_chunk("bbb")];
    let result = filter_new(&chunks, &HashSet::new());
    assert_eq!(result.len(), 2);
    assert_eq!(result[0].chunk.hash, "aaa");
    assert_eq!(result[1].chunk.hash, "bbb");
}

#[test]
fn identical_prompt_and_answer_text_have_distinct_history_hashes() {
    let prompt = make_chunk("same-content");
    let mut answer = prompt.clone();
    answer.history_type = HistoryType::Answer;

    assert_ne!(history_hash(&prompt), history_hash(&answer));
}

#[test]
fn identical_prompt_text_from_session_and_archive_has_distinct_history_hashes() {
    let session = make_chunk("same-content");
    let mut archive = session.clone();
    archive.source = "archive".to_string();

    assert_ne!(history_hash(&session), history_hash(&archive));
}

pub(crate) async fn start_embedding_server() -> (
    String,
    Arc<AtomicUsize>,
    oneshot::Sender<()>,
    JoinHandle<()>,
) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let request_count = Arc::new(AtomicUsize::new(0));
    let server_request_count = Arc::clone(&request_count);
    let (shutdown_tx, shutdown_rx) = oneshot::channel();
    let server = tokio::spawn(run_embedding_server(
        listener,
        server_request_count,
        shutdown_rx,
    ));
    (url, request_count, shutdown_tx, server)
}

async fn run_embedding_server(
    listener: TcpListener,
    request_count: Arc<AtomicUsize>,
    mut shutdown: oneshot::Receiver<()>,
) {
    loop {
        tokio::select! {
            accepted = listener.accept() => {
                let (stream, _) = accepted.unwrap();
                request_count.fetch_add(1, Ordering::SeqCst);
                respond_to_embedding_request(stream).await;
            }
            _ = &mut shutdown => break,
        }
    }
}

async fn respond_to_embedding_request(mut stream: TcpStream) {
    let mut request = Vec::new();
    let mut chunk = [0_u8; 4096];
    loop {
        let read = stream.read(&mut chunk).await.unwrap();
        if read == 0 {
            break;
        }
        request.extend_from_slice(&chunk[..read]);
        if request.windows(4).any(|window| window == b"\r\n\r\n") {
            break;
        }
    }
    let body = serde_json::json!({
        "embedding": vec![1.0_f32; VECTOR_SIZE as usize],
    })
    .to_string();
    let response = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        body.len(),
        body,
    );
    stream.write_all(response.as_bytes()).await.unwrap();
    stream.shutdown().await.unwrap();
}

#[tokio::test]
async fn prompt_and_answer_searches_share_one_query_embedding() {
    let collection = format!("test-paired-history-search-{}", uuid::Uuid::new_v4());
    let client = connect_qdrant().unwrap();
    ensure_hybrid_collection(&client, &collection)
        .await
        .unwrap();
    client
        .upsert_points(UpsertPointsBuilder::new(
            &collection,
            vec![
                history_point(1, HistoryType::Prompt, "session"),
                history_point(2, HistoryType::Answer, "session"),
            ],
        ))
        .await
        .unwrap();
    let (url, request_count, shutdown, server) = start_embedding_server().await;
    let embedder = Embedder::with_url(url);

    let searches = search_prompt_and_answer_sources_with(
        &client,
        &embedder,
        &collection,
        "shared query",
        3,
        &["session"],
        None,
    )
    .await;

    shutdown.send(()).unwrap();
    server.await.unwrap();
    client.delete_collection(&collection).await.unwrap();
    let searches = searches.unwrap();
    let prompts = searches.prompts.unwrap();
    let answers = searches.answers.unwrap();
    assert_eq!(request_count.load(Ordering::SeqCst), 1);
    assert_eq!(prompts.len(), 1);
    assert_eq!(prompts[0].record_type, "prompt");
    assert_eq!(answers.len(), 1);
    assert_eq!(answers[0].record_type, "answer");
}

#[tokio::test]
async fn qdrant_history_filters_isolate_type_and_source() {
    let collection = format!("test-session-history-{}", uuid::Uuid::new_v4());
    let client = connect_qdrant().unwrap();
    ensure_hybrid_collection(&client, &collection)
        .await
        .unwrap();

    let points = vec![
        history_point(1, HistoryType::Prompt, "session"),
        history_point(2, HistoryType::Prompt, "archive"),
        history_point(3, HistoryType::Answer, "session"),
        history_point(4, HistoryType::Answer, "archive"),
    ];
    client
        .upsert_points(UpsertPointsBuilder::new(&collection, points))
        .await
        .unwrap();

    let prompt_sources =
        query_history_sources(&client, &collection, HistoryType::Prompt, &[]).await;
    let archived_answers =
        query_history_sources(&client, &collection, HistoryType::Answer, &["archive"]).await;
    let all_history = query_all_history(&client, &collection).await;
    client.delete_collection(&collection).await.unwrap();

    assert_eq!(prompt_sources, vec!["archive", "session"]);
    assert_eq!(archived_answers, vec!["archive"]);
    assert_eq!(
        all_history,
        vec![
            "answer:archive",
            "answer:session",
            "prompt:archive",
            "prompt:session",
        ]
    );
}

fn history_point(id: u64, history_type: HistoryType, source: &str) -> PointStruct {
    let text = format!("{} {source}", history_type.as_str());
    let payload: HashMap<String, Value> = [
        ("text".to_string(), str_value(&text)),
        ("type".to_string(), str_value(history_type.as_str())),
        ("source".to_string(), str_value(source)),
        ("path".to_string(), str_value("fixture.jsonl")),
        ("session_id".to_string(), str_value("fixture")),
        (
            "hash".to_string(),
            str_value(&format!("{}:{id}", history_type.as_str())),
        ),
    ]
    .into();
    PointStruct::new(id, build_named_vectors(vec![1.0; 1024], &text), payload)
}

async fn query_all_history(client: &Qdrant, collection: &str) -> Vec<String> {
    let search = SearchPointsBuilder::new(collection, vec![1.0; 1024], 10)
        .vector_name("dense")
        .with_payload(true)
        .filter(global_history_filter(&[]));
    let mut matches: Vec<String> = client
        .search_points(search)
        .await
        .unwrap()
        .result
        .iter()
        .map(|point| {
            format!(
                "{}:{}",
                get_string(&point.payload, "type"),
                get_string(&point.payload, "source")
            )
        })
        .collect();
    matches.sort();
    matches
}

async fn query_history_sources(
    client: &Qdrant,
    collection: &str,
    history_type: HistoryType,
    sources: &[&str],
) -> Vec<String> {
    let search = SearchPointsBuilder::new(collection, vec![1.0; 1024], 10)
        .vector_name("dense")
        .with_payload(true)
        .filter(history_filter(history_type, sources));
    let mut matches: Vec<String> = client
        .search_points(search)
        .await
        .unwrap()
        .result
        .iter()
        .map(|point| get_string(&point.payload, "source"))
        .collect();
    matches.sort();
    matches
}

// --- get_string ---

#[tokio::test]
async fn qdrant_session_substring_filter_applies_before_global_limit() {
    let collection = format!("test-session-filter-{}", uuid::Uuid::new_v4());
    let client = connect_qdrant().unwrap();
    ensure_hybrid_collection(&client, &collection)
        .await
        .unwrap();

    let points = vec![
        history_point_with_session(
            1,
            HistoryType::Prompt,
            "session",
            "unrelated-session",
            "alpha",
            dense_vector(1.0, 0.0),
        ),
        history_point_with_session(
            2,
            HistoryType::Prompt,
            "session",
            "prefix-019fe2f2-suffix",
            "alpha",
            dense_vector(0.8, 0.6),
        ),
        history_point_with_session(
            3,
            HistoryType::Answer,
            "archive",
            "other-e2f2-tail",
            "beta",
            dense_vector(0.6, 0.8),
        ),
    ];
    client
        .upsert_points(UpsertPointsBuilder::new(&collection, points))
        .await
        .unwrap();

    let sessions = query_matching_session_ids(&client, &collection, None, &[], None, "e2f2")
        .await
        .unwrap();
    let results = query_session_filtered_history(&client, &collection, &sessions, None, 1).await;
    let alpha_sessions =
        query_matching_session_ids(&client, &collection, None, &[], Some("alpha"), "e2f2")
            .await
            .unwrap();
    let beta_results =
        query_session_filtered_history(&client, &collection, &[], Some("beta"), 3).await;
    client.delete_collection(&collection).await.unwrap();

    assert_eq!(alpha_sessions, vec!["prefix-019fe2f2-suffix".to_string()]);
    assert_eq!(beta_results, vec!["other-e2f2-tail"]);

    assert_eq!(
        sessions,
        vec![
            "other-e2f2-tail".to_string(),
            "prefix-019fe2f2-suffix".to_string(),
        ]
    );
    assert_eq!(results, vec!["prefix-019fe2f2-suffix"]);
}

fn history_point_with_session(
    id: u64,
    history_type: HistoryType,
    source: &str,
    session_id: &str,
    project: &str,
    embedding: Vec<f32>,
) -> PointStruct {
    let text = format!("{} {source} {session_id}", history_type.as_str());
    let payload: HashMap<String, Value> = [
        ("text".to_string(), str_value(&text)),
        ("type".to_string(), str_value(history_type.as_str())),
        ("source".to_string(), str_value(source)),
        ("path".to_string(), str_value("fixture.jsonl")),
        ("session_id".to_string(), str_value(session_id)),
        ("project".to_string(), str_value(project)),
        (
            "hash".to_string(),
            str_value(&format!("{}:{id}", history_type.as_str())),
        ),
    ]
    .into();
    PointStruct::new(id, build_named_vectors(embedding, &text), payload)
}

fn dense_vector(first: f32, second: f32) -> Vec<f32> {
    let mut vector = vec![0.0; VECTOR_SIZE as usize];
    vector[0] = first;
    vector[1] = second;
    vector
}

async fn query_session_filtered_history(
    client: &Qdrant,
    collection: &str,
    session_ids: &[String],
    project: Option<&str>,
    limit: u64,
) -> Vec<String> {
    let search = SearchPointsBuilder::new(collection, dense_vector(1.0, 0.0), limit)
        .vector_name("dense")
        .with_payload(true)
        .filter(history_filter_for_sessions(None, &[], session_ids, project));
    client
        .search_points(search)
        .await
        .unwrap()
        .result
        .iter()
        .map(|point| get_string(&point.payload, "session_id"))
        .collect()
}

#[test]
fn get_string_returns_value_for_known_key() {
    let payload: HashMap<String, Value> = [("text".to_string(), str_value("hello"))].into();
    assert_eq!(get_string(&payload, "text"), "hello");
}

#[test]
fn get_string_returns_empty_for_missing_key() {
    assert_eq!(get_string(&HashMap::new(), "text"), "");
}

#[test]
fn get_string_returns_empty_for_non_string_value() {
    let payload: HashMap<String, Value> = [(
        "score".to_string(),
        Value {
            kind: Some(qdrant_client::qdrant::value::Kind::DoubleValue(1.5)),
        },
    )]
    .into();
    assert_eq!(get_string(&payload, "score"), "");
}

#[test]
fn get_string_returns_empty_for_null_kind() {
    let payload: HashMap<String, Value> = [("empty".to_string(), Value { kind: None })].into();
    assert_eq!(get_string(&payload, "empty"), "");
}

// --- build_search_results ---

#[test]
fn build_search_results_extracts_fields() {
    let point = make_scored_point(
        HistoryType::Answer,
        "some text",
        "session",
        "/some/path",
        "session-1",
        0.95,
    );
    let results = build_search_results(vec![point]);
    assert_eq!(results.len(), 1);
    assert_eq!(results[0].record_type, "answer");
    assert_eq!(results[0].text, "some text");
    assert_eq!(results[0].source, "session");
    assert_eq!(results[0].path, "/some/path");
    assert_eq!(results[0].session_id, "session-1");
    assert!((results[0].score - 0.95).abs() < 1e-6);
}

#[test]
fn build_search_results_empty_payload_graceful() {
    let point = ScoredPoint {
        id: None,
        payload: HashMap::new(),
        score: 0.5,
        version: 0,
        vectors: None,
        shard_key: None,
        order_value: None,
    };
    let results = build_search_results(vec![point]);
    assert_eq!(results.len(), 1);
    assert_eq!(results[0].record_type, "");
    assert_eq!(results[0].text, "");
    assert_eq!(results[0].source, "");
    assert_eq!(results[0].path, "");
    assert_eq!(results[0].session_id, "");
}

#[test]
fn build_search_results_empty_input() {
    assert!(build_search_results(vec![]).is_empty());
}

#[tokio::test]
async fn stats_reports_auth_errors_instead_of_not_found() {
    let rejected = Qdrant::from_url(super::QDRANT_URL)
        .api_key("wrong-key")
        .build()
        .unwrap();
    let missing = format!("test-stats-missing-{}", uuid::Uuid::new_v4());

    let auth_error = super::stats_line(&rejected, &missing).await.unwrap_err();
    let not_found = super::stats_line(&connect_qdrant().unwrap(), &missing)
        .await
        .unwrap();

    assert!(
        format!("{auth_error:#}").contains(&format!("failed to check collection {missing}")),
        "{auth_error:#}"
    );
    assert_eq!(not_found, format!("Session history ({missing}): not found"));
}
