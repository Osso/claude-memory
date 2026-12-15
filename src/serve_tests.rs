use std::collections::HashMap;
use std::os::unix::fs::{FileTypeExt, PermissionsExt};
use std::path::PathBuf;
use std::sync::Arc;

use qdrant_client::qdrant::{PointStruct, UpsertPointsBuilder, Value};
use serde_json::json;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::UnixStream;
use tokio::sync::oneshot;
use tokio::task::JoinHandle;

use super::*;
use crate::index::connect_qdrant;
use crate::index::index_tests::start_embedding_server;
use crate::qdrant_hybrid::{build_named_vectors, ensure_hybrid_collection};

const PROJECT: &str = "alpha";

/// Prompt+answer points for project `alpha`, project `beta`, and no project.
fn fixture_points() -> Vec<PointStruct> {
    let sessions = [
        ("sess-a1", Some("alpha")),
        ("sess-b1", Some("beta")),
        ("sess-n1", None),
    ];
    let mut points = Vec::new();
    for (index, (session, project)) in sessions.into_iter().enumerate() {
        for (offset, kind) in ["prompt", "answer"].into_iter().enumerate() {
            let text = format!("{kind} from {session}");
            let mut payload: HashMap<String, Value> = [
                ("text", text.as_str()),
                ("type", kind),
                ("source", "session"),
                ("path", "fixture.jsonl"),
                ("session_id", session),
            ]
            .into_iter()
            .map(|(key, value)| (key.to_string(), Value::from(value.to_string())))
            .collect();
            if let Some(project) = project {
                payload.insert("project".to_string(), Value::from(project.to_string()));
            }
            let id = (index * 2 + offset + 1) as u64;
            points.push(PointStruct::new(
                id,
                build_named_vectors(vec![1.0; 1024], &text),
                payload,
            ));
        }
    }
    points
}

struct Fixture {
    base: PathBuf,
    socket: PathBuf,
    collection: String,
    embed_shutdown: oneshot::Sender<()>,
    embed_server: JoinHandle<()>,
    serve_task: JoinHandle<Result<()>>,
}

impl Fixture {
    async fn start() -> Self {
        let base = std::env::temp_dir().join(format!("cm-serve-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(base.join("root")).unwrap();
        let root = std::fs::canonicalize(base.join("root")).unwrap();
        let collection = format!("test-serve-{}", uuid::Uuid::new_v4());
        let client = connect_qdrant().unwrap();
        ensure_hybrid_collection(&client, &collection)
            .await
            .unwrap();
        client
            .upsert_points(UpsertPointsBuilder::new(&collection, fixture_points()).wait(true))
            .await
            .unwrap();
        let (url, _, embed_shutdown, embed_server) = start_embedding_server().await;
        let server = Server::new(
            client,
            Embedder::with_url(url),
            collection.clone(),
            PROJECT.to_string(),
        );
        let listener = bind_project_socket(&root).unwrap();
        let serve_task = tokio::spawn(run_listener(listener, Arc::new(server)));
        Self {
            base,
            socket: root.join(SOCKET_DIR).join(SOCKET_NAME),
            collection,
            embed_shutdown,
            embed_server,
            serve_task,
        }
    }

    async fn finish(self) {
        self.serve_task.abort();
        self.embed_shutdown.send(()).unwrap();
        self.embed_server.await.unwrap();
        connect_qdrant()
            .unwrap()
            .delete_collection(&self.collection)
            .await
            .unwrap();
        std::fs::remove_dir_all(&self.base).unwrap();
    }

    /// Send raw bytes over the real socket and parse the response line.
    async fn raw(&self, request: &[u8]) -> serde_json::Value {
        let mut stream = UnixStream::connect(&self.socket).await.unwrap();
        // The server may answer an oversized request before reading it all.
        let _ = stream.write_all(request).await;
        let _ = stream.shutdown().await;
        let mut response = String::new();
        stream.read_to_string(&mut response).await.unwrap();
        serde_json::from_str(&response).unwrap()
    }

    async fn request(&self, request: serde_json::Value) -> serde_json::Value {
        self.raw(format!("{request}\n").as_bytes()).await
    }
}

fn session_ids(response: &serde_json::Value) -> Vec<String> {
    assert_eq!(response["ok"], true, "{response}");
    let mut ids: Vec<String> = response["results"]
        .as_array()
        .unwrap()
        .iter()
        .map(|result| {
            format!(
                "{}:{}",
                result["type"].as_str().unwrap(),
                result["session_id"].as_str().unwrap()
            )
        })
        .collect();
    ids.sort();
    ids
}

#[tokio::test]
async fn search_returns_only_the_served_project() {
    let fixture = Fixture::start().await;

    let all = fixture
        .request(json!({"op": "search", "query": "from", "limit": 50}))
        .await;
    let prompts = fixture
        .request(json!({"op": "search", "query": "from", "limit": 50, "type": "prompts"}))
        .await;
    let own_session = fixture
        .request(json!({"op": "search", "query": "from", "limit": 50, "session": "sess"}))
        .await;
    let other_session = fixture
        .request(json!({"op": "search", "query": "from", "limit": 50, "session": "sess-b1"}))
        .await;
    let unscoped_session = fixture
        .request(json!({"op": "search", "query": "from", "limit": 50, "session": "sess-n1"}))
        .await;
    fixture.finish().await;

    assert_eq!(session_ids(&all), ["answer:sess-a1", "prompt:sess-a1"]);
    assert_eq!(session_ids(&prompts), ["prompt:sess-a1"]);
    assert_eq!(
        session_ids(&own_session),
        ["answer:sess-a1", "prompt:sess-a1"]
    );
    assert!(session_ids(&other_session).is_empty());
    assert!(session_ids(&unscoped_session).is_empty());
}

#[tokio::test]
async fn enrich_returns_only_project_chunks_as_hook_json() {
    let fixture = Fixture::start().await;

    let response = fixture
        .request(json!({"op": "enrich", "prompt": "what came from sessions", "limit": 5}))
        .await;
    let skipped = fixture
        .request(json!({"op": "enrich", "prompt": "  ", "limit": 5}))
        .await;
    fixture.finish().await;

    assert_eq!(response["ok"], true, "{response}");
    let hook: serde_json::Value =
        serde_json::from_str(response["output"].as_str().unwrap()).unwrap();
    let context = hook["hookSpecificOutput"]["additionalContext"]
        .as_str()
        .unwrap();
    assert_eq!(
        hook["hookSpecificOutput"]["hookEventName"],
        "UserPromptSubmit"
    );
    assert!(context.contains("text: prompt from sess-a1"), "{context}");
    assert!(context.contains("text: answer from sess-a1"), "{context}");
    assert!(!context.contains("sess-b1") && !context.contains("sess-n1"));
    assert!(!context.contains("KB PageIndex"), "{context}");
    assert_eq!(skipped["output"], "{}");
}

#[tokio::test]
async fn write_like_ops_project_fields_and_bad_requests_are_refused() {
    let fixture = Fixture::start().await;
    let refused = [
        json!({"op": "search", "query": "from", "limit": 5, "project": "beta"}),
        json!({"op": "search", "query": "from", "limit": 5, "project": "alpha"}),
        json!({"op": "enrich", "prompt": "from", "limit": 5, "project": "beta"}),
        json!({"op": "search", "query": "from", "limit": 5, "filter": {}}),
        json!({"op": "index", "path": "/etc/passwd"}),
        json!({"op": "upsert", "points": []}),
        json!({"op": "delete", "collection": "x"}),
        json!({"op": "stats"}),
        json!({"op": "nope"}),
        json!({"query": "from", "limit": 5}),
        json!({"op": "search", "query": "from", "limit": 0}),
        json!({"op": "search", "query": "from", "limit": 51}),
        json!({"op": "search", "query": "from", "limit": 5, "session": " "}),
    ];
    let mut responses = Vec::new();
    for request in &refused {
        responses.push(fixture.request(request.clone()).await);
    }
    let oversized = format!(
        "{}\n",
        json!({"op": "search", "query": "x".repeat(MAX_REQUEST_BYTES), "limit": 5})
    );
    let oversized = fixture.raw(oversized.as_bytes()).await;
    let garbage = fixture.raw(b"not json\n").await;
    fixture.finish().await;

    for (request, response) in refused.iter().zip(&responses) {
        assert_eq!(response["ok"], false, "{request} -> {response}");
        assert!(response.get("results").is_none(), "{response}");
        assert!(
            response["error"]
                .as_str()
                .is_some_and(|error| !error.is_empty())
        );
    }
    assert!(
        responses[0]["error"]
            .as_str()
            .unwrap()
            .contains("unknown field `project`"),
        "{}",
        responses[0]
    );
    assert!(
        oversized["error"]
            .as_str()
            .unwrap()
            .contains("request exceeds 65536 bytes")
    );
    assert_eq!(garbage["ok"], false);
}

#[tokio::test]
async fn socket_replaces_stale_entries_without_following_links() {
    let base = std::env::temp_dir().join(format!("cm-serve-bind-{}", uuid::Uuid::new_v4()));
    let root = base.join("root");
    let dir = root.join(SOCKET_DIR);
    std::fs::create_dir_all(&dir).unwrap();
    let root = std::fs::canonicalize(&root).unwrap();
    let victim = base.join("victim");
    std::fs::write(&victim, "keep").unwrap();
    std::os::unix::fs::symlink(&victim, dir.join(SOCKET_NAME)).unwrap();

    let first = bind_project_socket(&root).unwrap();
    drop(first);
    let rebound = bind_project_socket(&root).unwrap();
    let metadata = std::fs::symlink_metadata(dir.join(SOCKET_NAME)).unwrap();
    let connected = UnixStream::connect(dir.join(SOCKET_NAME)).await.is_ok();
    drop(rebound);
    let victim_content = std::fs::read_to_string(&victim).unwrap();

    let other = base.join("other-project");
    std::fs::create_dir_all(other.join("claude-memory")).unwrap();
    std::fs::remove_dir_all(root.join(".cache")).unwrap();
    std::os::unix::fs::symlink(&other, root.join(".cache")).unwrap();
    let swapped = bind_project_socket(&root).map(|_| ()).unwrap_err();
    let other_entries = std::fs::read_dir(other.join("claude-memory"))
        .unwrap()
        .count();
    std::fs::remove_dir_all(&base).unwrap();

    assert_eq!(victim_content, "keep");
    assert!(metadata.file_type().is_socket());
    assert_eq!(metadata.permissions().mode() & 0o777, 0o660);
    assert!(connected);
    assert!(
        format!("{swapped:#}").contains("resolves to"),
        "{swapped:#}"
    );
    assert_eq!(other_entries, 0);
}
