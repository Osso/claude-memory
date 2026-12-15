//! `claude-memory serve --project <p>`: read-only session-history `search`
//! and `enrich` for one project over a Unix socket, plus the client side used
//! when `CLAUDE_MEMORY_SOCKET` is set. Protocol and enforcement are specified
//! in docs/specs/prompt-answer-history.md ("Project socket server").

use std::os::fd::AsRawFd;
use std::os::unix::fs::{FileTypeExt, OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context, Result, bail};
use clap::ValueEnum;
use qdrant_client::Qdrant;
use serde::{Deserialize, Serialize};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::{UnixListener, UnixStream};

use crate::embed::Embedder;
use crate::extract::HistoryType;
use crate::index::{self, HistoryQuery, SearchResult};

/// Client mode: `search`, `enrich`, and `index-file` talk to this socket.
pub const SOCKET_ENV: &str = "CLAUDE_MEMORY_SOCKET";
/// Socket directory relative to the project root.
pub const SOCKET_DIR: &str = ".cache/claude-memory";
pub const SOCKET_NAME: &str = "serve.sock";
pub const MAX_REQUEST_BYTES: usize = 64 * 1024;
pub const MAX_LIMIT: usize = 50;

/// One request per connection, one JSON line. Unknown fields (including
/// `project`) and unknown ops are rejected.
#[derive(Debug, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "lowercase", deny_unknown_fields)]
pub enum Request {
    Search {
        query: String,
        limit: usize,
        #[serde(rename = "type", default)]
        target: Option<SearchTarget>,
        #[serde(default)]
        session: Option<String>,
    },
    Enrich {
        prompt: String,
        limit: usize,
    },
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize, ValueEnum)]
#[serde(rename_all = "lowercase")]
pub enum SearchTarget {
    Prompts,
    Answers,
}

impl SearchTarget {
    pub fn history_type(self) -> HistoryType {
        match self {
            Self::Prompts => HistoryType::Prompt,
            Self::Answers => HistoryType::Answer,
        }
    }
}

/// `{"ok":true,"results":[...]}` for search, `{"ok":true,"output":"<hook JSON>"}`
/// for enrich, `{"ok":false,"error":"..."}` on failure.
#[derive(Default, Serialize, Deserialize)]
pub struct Response {
    pub ok: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub results: Option<Vec<SearchResult>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub output: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

impl Response {
    fn error(message: impl Into<String>) -> Self {
        Self {
            error: Some(message.into()),
            ..Self::default()
        }
    }
}

/// Serves one project; every query is restricted to `project`.
pub struct Server {
    client: Qdrant,
    embedder: Embedder,
    collection: String,
    project: String,
}

impl Server {
    pub fn new(client: Qdrant, embedder: Embedder, collection: String, project: String) -> Self {
        Self {
            client,
            embedder,
            collection,
            project,
        }
    }

    async fn respond(&self, request: Request) -> Result<Response> {
        match request {
            Request::Search {
                query,
                limit,
                target,
                session,
            } => {
                validate_limit(limit)?;
                if session
                    .as_deref()
                    .is_some_and(|session| session.trim().is_empty())
                {
                    bail!("session filter must not be empty");
                }
                let request = HistoryQuery {
                    query: &query,
                    limit,
                    sources: &[],
                    history_type: target.map(SearchTarget::history_type),
                    session: session.as_deref(),
                    project: Some(&self.project),
                };
                let results = index::search_history_with(
                    &self.client,
                    &self.embedder,
                    &self.collection,
                    &request,
                )
                .await?;
                Ok(Response {
                    ok: true,
                    results: Some(results),
                    ..Response::default()
                })
            }
            Request::Enrich { prompt, limit } => {
                validate_limit(limit)?;
                let output = crate::enrich_cmd::project_enrich_output(
                    &self.client,
                    &self.embedder,
                    &self.collection,
                    &prompt,
                    limit,
                    &self.project,
                )
                .await;
                Ok(Response {
                    ok: true,
                    output: Some(output),
                    ..Response::default()
                })
            }
        }
    }
}

fn validate_limit(limit: usize) -> Result<()> {
    if !(1..=MAX_LIMIT).contains(&limit) {
        bail!("limit must be between 1 and {MAX_LIMIT}");
    }
    Ok(())
}

/// Serve `project` from the `[projects] registry` on its root's socket.
pub async fn serve(project: &str) -> Result<()> {
    let config = crate::config::projects_config()?;
    let entries = crate::project::configured_registry(&config)?;
    let entry = entries
        .iter()
        .find(|entry| entry.id == project)
        .with_context(|| format!("project `{project}` is not in the [projects] registry"))?;
    let root = std::fs::canonicalize(&entry.root)
        .with_context(|| format!("failed to resolve project root {}", entry.root.display()))?;
    let (client, embedding) = index::connect_configured_history_collection().await?;
    let server = Server::new(
        client,
        Embedder::new()?,
        embedding.collection,
        project.to_string(),
    );
    let listener = bind_project_socket(&root)?;
    eprintln!(
        "claude-memory serve: project {project} on {}",
        root.join(SOCKET_DIR).join(SOCKET_NAME).display()
    );
    run_listener(listener, Arc::new(server)).await
}

/// Bind `<root>/.cache/claude-memory/serve.sock` (mode 0660). `root` must be
/// canonical. The root is writable by the sandbox user, who could swap
/// `.cache` or the socket for symlinks: the directory is pinned with an
/// `O_NOFOLLOW` handle whose resolved path must be the expected one, and every
/// later step (unlink, bind, chmod) goes through that handle.
pub fn bind_project_socket(root: &Path) -> Result<UnixListener> {
    let dir = root.join(SOCKET_DIR);
    std::fs::create_dir_all(&dir).with_context(|| format!("failed to create {}", dir.display()))?;
    let handle = std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_DIRECTORY | libc::O_NOFOLLOW)
        .open(&dir)
        .with_context(|| format!("failed to open {}", dir.display()))?;
    let pinned = PathBuf::from(format!("/proc/self/fd/{}", handle.as_raw_fd()));
    let resolved = std::fs::read_link(&pinned)?;
    if resolved != dir {
        bail!("{} resolves to {}", dir.display(), resolved.display());
    }
    let socket = pinned.join(SOCKET_NAME);
    match std::fs::remove_file(&socket) {
        Ok(()) => {}
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => return Err(error).context(format!("failed to remove stale {SOCKET_NAME}")),
    }
    let listener = UnixListener::bind(&socket)
        .with_context(|| format!("failed to bind {}", dir.join(SOCKET_NAME).display()))?;
    chmod_socket(&socket)?;
    Ok(listener)
}

/// chmod 0660 through an `O_PATH | O_NOFOLLOW` handle so a socket swapped
/// for a symlink cannot redirect the chmod.
fn chmod_socket(socket: &Path) -> Result<()> {
    let handle = std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_PATH | libc::O_NOFOLLOW)
        .open(socket)
        .context("failed to open bound socket")?;
    if !handle.metadata()?.file_type().is_socket() {
        bail!("{SOCKET_NAME} was replaced after bind");
    }
    let path = format!("/proc/self/fd/{}", handle.as_raw_fd());
    std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o660))
        .context("failed to chmod socket")
}

/// Accept connections until the listener fails; each runs concurrently.
pub async fn run_listener(listener: UnixListener, server: Arc<Server>) -> Result<()> {
    loop {
        let (stream, _) = listener.accept().await.context("accept failed")?;
        let server = Arc::clone(&server);
        tokio::spawn(async move {
            if let Err(error) = handle_connection(stream, &server).await {
                tracing::warn!("serve connection failed: {error:#}");
            }
        });
    }
}

async fn handle_connection(stream: UnixStream, server: &Server) -> Result<()> {
    let (read, mut write) = stream.into_split();
    let response = match read_request(read).await {
        Ok(request) => server
            .respond(request)
            .await
            .unwrap_or_else(|error| Response::error(format!("{error:#}"))),
        Err(error) => Response::error(format!("{error:#}")),
    };
    let mut line = serde_json::to_vec(&response)?;
    line.push(b'\n');
    write.write_all(&line).await?;
    write.shutdown().await?;
    Ok(())
}

/// Read one newline-terminated (or EOF-terminated) request of at most
/// [`MAX_REQUEST_BYTES`].
async fn read_request(read: impl tokio::io::AsyncRead + Unpin) -> Result<Request> {
    let mut line = Vec::new();
    BufReader::new(read)
        .take(MAX_REQUEST_BYTES as u64 + 1)
        .read_until(b'\n', &mut line)
        .await
        .context("failed to read request")?;
    if line.len() > MAX_REQUEST_BYTES {
        bail!("request exceeds {MAX_REQUEST_BYTES} bytes");
    }
    serde_json::from_slice(&line).context("invalid request")
}

/// Send one request to the socket and return the successful response.
pub async fn send_request(socket: &Path, request: &Request) -> Result<Response> {
    let mut stream = UnixStream::connect(socket)
        .await
        .with_context(|| format!("failed to connect to {}", socket.display()))?;
    let mut line = serde_json::to_vec(request)?;
    line.push(b'\n');
    stream.write_all(&line).await?;
    stream.shutdown().await?;
    let mut raw = Vec::new();
    stream.read_to_end(&mut raw).await?;
    let response: Response = serde_json::from_slice(&raw).context("invalid server response")?;
    if !response.ok {
        bail!(
            "server error: {}",
            response.error.as_deref().unwrap_or("unknown")
        );
    }
    Ok(response)
}

#[cfg(test)]
#[path = "serve_tests.rs"]
mod tests;
