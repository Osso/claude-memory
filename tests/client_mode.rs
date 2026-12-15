//! `CLAUDE_MEMORY_SOCKET` client mode against a scripted socket server.
//! The config is deliberately broken: client mode must not read it.

use std::path::{Path, PathBuf};

use serde_json::json;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::net::UnixListener;
use tokio::process::Command;

fn temp_dir() -> PathBuf {
    let path = std::env::temp_dir().join(format!("cm-client-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(path.join("config/claude-memory")).unwrap();
    std::fs::write(
        path.join("config/claude-memory/config.toml"),
        "[embedding]\nbackend = \"bogus\"\n\n[qdrant]\napi_key_file = \"/nonexistent\"\n",
    )
    .unwrap();
    path
}

/// Answer each connection with the next scripted response; return the requests.
fn scripted_server(
    socket: &Path,
    responses: Vec<serde_json::Value>,
) -> tokio::task::JoinHandle<Vec<serde_json::Value>> {
    let listener = UnixListener::bind(socket).unwrap();
    tokio::spawn(async move {
        let mut requests = Vec::new();
        for response in responses {
            let (stream, _) = listener.accept().await.unwrap();
            let (read, mut write) = stream.into_split();
            let mut line = String::new();
            BufReader::new(read).read_line(&mut line).await.unwrap();
            requests.push(serde_json::from_str(&line).unwrap());
            write
                .write_all(format!("{response}\n").as_bytes())
                .await
                .unwrap();
        }
        requests
    })
}

async fn client(base: &Path, args: &[&str], stdin: &str) -> std::process::Output {
    let mut child = Command::new(env!("CARGO_BIN_EXE_claude-memory"))
        .args(args)
        .env("CLAUDE_MEMORY_SOCKET", base.join("serve.sock"))
        .env("HOME", base)
        .env("XDG_CONFIG_HOME", base.join("config"))
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(stdin.as_bytes())
        .await
        .unwrap();
    child.wait_with_output().await.unwrap()
}

fn stdout(output: &std::process::Output) -> String {
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8(output.stdout.clone()).unwrap()
}

#[tokio::test]
async fn search_and_enrich_round_trip_through_the_socket() {
    let base = temp_dir();
    let result = json!({
        "type": "prompt",
        "text": "User: hello\nworld",
        "source": "session",
        "path": "p.jsonl",
        "session_id": "s1",
        "score": 0.5
    });
    let hook =
        r#"{"hookSpecificOutput":{"hookEventName":"UserPromptSubmit","additionalContext":"ctx"}}"#;
    let server = scripted_server(
        &base.join("serve.sock"),
        vec![
            json!({"ok": true, "results": [result.clone()]}),
            json!({"ok": true, "results": [result.clone()]}),
            json!({"ok": true, "output": hook}),
            json!({"ok": true, "output": "{}"}),
            json!({"ok": false, "error": "limit must be between 1 and 50"}),
        ],
    );

    let plain = client(&base, &["search", "hello"], "").await;
    let ndjson = client(
        &base,
        &[
            "search",
            "--json",
            "--type",
            "answers",
            "--session",
            "s1",
            "-l",
            "3",
            "hello",
        ],
        "",
    )
    .await;
    let enrich = client(
        &base,
        &["enrich", "--limit", "4"],
        r#"{"prompt":"from hook"}"#,
    )
    .await;
    let enrich_arg = client(&base, &["enrich", "typed"], "").await;
    let refused = client(&base, &["search", "-l", "99", "hello"], "").await;
    let requests = server.await.unwrap();
    std::fs::remove_dir_all(&base).unwrap();

    assert_eq!(
        stdout(&plain),
        "1. [session] p.jsonl (score: 0.500)\n   User: hello world\n\n"
    );
    let ndjson = stdout(&ndjson);
    assert_eq!(ndjson.lines().count(), 1);
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(&ndjson).unwrap(),
        result
    );
    assert_eq!(stdout(&enrich), format!("{hook}\n"));
    assert_eq!(stdout(&enrich_arg), "{}\n");
    assert!(!refused.status.success());
    assert!(String::from_utf8_lossy(&refused.stderr).contains("limit must be between 1 and 50"));
    assert_eq!(
        requests,
        vec![
            json!({"op": "search", "query": "hello", "limit": 5, "type": null, "session": null}),
            json!({"op": "search", "query": "hello", "limit": 3, "type": "answers", "session": "s1"}),
            json!({"op": "enrich", "prompt": "from hook", "limit": 4}),
            json!({"op": "enrich", "prompt": "typed", "limit": 5}),
            json!({"op": "search", "query": "hello", "limit": 99, "type": null, "session": null}),
        ]
    );
}

#[tokio::test]
async fn index_file_is_a_successful_no_op_and_enrich_survives_a_dead_socket() {
    let base = temp_dir();

    let index_file = client(&base, &["index-file", "/nonexistent/session.jsonl"], "").await;
    let enrich = client(&base, &["enrich", "anything"], "").await;
    std::fs::remove_dir_all(&base).unwrap();

    assert!(index_file.status.success());
    assert!(index_file.stdout.is_empty());
    assert_eq!(stdout(&enrich), "{}\n");
    assert!(String::from_utf8_lossy(&enrich.stderr).contains("socket request failed"));
}
