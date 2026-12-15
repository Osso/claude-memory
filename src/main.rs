use anyhow::Result;
use clap::{Parser, Subcommand};
use claude_memory::index;
use claude_memory::serve::{self, SearchTarget};
use std::io::Write;
use std::path::{Path, PathBuf};
use tracing_subscriber::EnvFilter;

mod indexing_cmds;
mod kb_page_index_cli;
mod transcript_page_index_cli;
use indexing_cmds::{
    IndexCommandOptions, run_backfill_projects_cmd, run_index_cmd, run_index_file_cmd,
    run_kb_page_index_build, run_kb_page_index_query, run_page_index,
    run_transcript_page_index_content, run_transcript_page_index_document,
    run_transcript_page_index_query, run_transcript_page_index_structure,
};
use kb_page_index_cli::KbPageIndexCommand;
use transcript_page_index_cli::TranscriptPageIndexCommand;

#[cfg(test)]
#[path = "main_tests.rs"]
mod main_tests;

#[derive(Parser)]
#[command(name = "claude-memory", about = "Semantic memory for Claude Code")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Index conversations from archive and projects directories
    Index {
        /// Archive directory (default: ~/.claude/archive)
        #[arg(long)]
        archive: Option<PathBuf>,

        /// Projects directory (default: ~/.claude/projects)
        #[arg(long)]
        projects: Option<PathBuf>,

        /// Codex sessions directory (default: ~/.codex/sessions)
        #[arg(long)]
        codex_sessions: Option<PathBuf>,

        /// Codex archived sessions directory (default: ~/.codex/archived_sessions)
        #[arg(long)]
        codex_archive: Option<PathBuf>,

        /// Pi sessions directory (default: ~/.config/pi/agent/sessions)
        #[arg(long)]
        pi_sessions: Option<PathBuf>,

        /// Batch size for embedding
        #[arg(long, default_value = "10")]
        batch_size: usize,

        /// Ignore existing index and re-index everything
        #[arg(long)]
        fresh: bool,

        /// Delay in milliseconds between batches (throttle GPU usage)
        #[arg(long, default_value = "0")]
        delay_ms: u64,
    },

    /// Index a single conversation file
    IndexFile {
        /// Path to .jsonl or .jsonl.zst file
        path: PathBuf,

        /// Batch size for embedding
        #[arg(long, default_value = "10")]
        batch_size: usize,
    },

    /// Index sandbox sessions under each registry root's `.pi-move-*/` trees,
    /// tagging them with the registry project id
    IndexSandboxes {
        /// Batch size for embedding
        #[arg(long, default_value = "10")]
        batch_size: usize,
    },

    /// Set the `project` payload on existing points from their source files
    BackfillProjects {
        /// Print the resulting coverage without writing
        #[arg(long)]
        dry_run: bool,
    },

    /// Build local transcript outline PageIndex trees for Claude/Codex sessions
    #[command(name = "transcript-page-index")]
    TranscriptPageIndex {
        #[command(subcommand)]
        command: TranscriptPageIndexCommand,
    },

    /// Build or query the persistent KB PageIndex
    KbPageIndex {
        #[command(subcommand)]
        command: KbPageIndexCommand,
    },

    /// Search globally ranked prompts and answers
    Search {
        /// Query text
        query: String,

        /// Maximum results
        #[arg(short, long, default_value = "5")]
        limit: usize,

        /// Restrict search to prompts or answers
        #[arg(long = "type", value_enum)]
        target: Option<SearchTarget>,

        /// Restrict results to session IDs containing this substring
        #[arg(long, value_parser = parse_session_filter)]
        session: Option<String>,

        /// Output one JSON result object per line
        #[arg(long)]
        json: bool,
    },

    /// Enrich a prompt with memory context
    Enrich {
        /// Prompt text; reads UserPromptSubmit JSON from stdin when omitted
        prompt: Option<String>,

        /// Maximum memory results
        #[arg(short, long, default_value = "5")]
        limit: usize,
    },

    /// Show collection statistics
    Stats,

    /// Serve read-only search and enrich for one registry project on
    /// `<root>/.cache/claude-memory/serve.sock`
    Serve {
        /// Project id from the `[projects] registry`
        #[arg(long)]
        project: String,
    },
}

fn parse_session_filter(value: &str) -> std::result::Result<String, String> {
    if value.trim().is_empty() {
        return Err("session filter must not be empty".to_string());
    }
    Ok(value.to_string())
}

#[tokio::main]
async fn main() -> Result<()> {
    init_tracing();
    run_command(Cli::parse().command).await
}

fn init_tracing() {
    tracing_subscriber::fmt()
        .with_env_filter(EnvFilter::from_default_env())
        .init();
}

/// With `CLAUDE_MEMORY_SOCKET` set, `search` and `enrich` go to that socket
/// and `index-file` is a no-op; no Qdrant or embedding config is read.
async fn run_command(command: Command) -> Result<()> {
    let Some(socket) = std::env::var_os(serve::SOCKET_ENV) else {
        return run_local_command(command).await;
    };
    let socket = PathBuf::from(socket);
    match command {
        Command::Search {
            query,
            limit,
            target,
            session,
            json,
        } => {
            let request = serve::Request::Search {
                query,
                limit,
                target,
                session,
            };
            let response = serve::send_request(&socket, &request).await?;
            print_search_results(&response.results.unwrap_or_default(), json)
        }
        Command::Enrich { prompt, limit } => run_socket_enrich(&socket, prompt, limit).await,
        Command::IndexFile { .. } => {
            eprintln!(
                "claude-memory: {} is set; index-file skipped",
                serve::SOCKET_ENV
            );
            Ok(())
        }
        command => run_local_command(command).await,
    }
}

/// Like local `enrich`, a failed lookup is reported on stderr and the hook
/// still receives `{}`.
async fn run_socket_enrich(socket: &Path, prompt: Option<String>, limit: usize) -> Result<()> {
    let prompt = claude_memory::enrich_cmd::read_enrich_prompt(prompt)?;
    let request = serve::Request::Enrich { prompt, limit };
    match serve::send_request(socket, &request).await {
        Ok(response) => println!("{}", response.output.unwrap_or_else(|| "{}".to_string())),
        Err(error) => {
            eprintln!("enrich: socket request failed: {error:#}");
            println!("{{}}");
        }
    }
    Ok(())
}

async fn run_local_command(command: Command) -> Result<()> {
    match command {
        Command::Index { .. } | Command::IndexFile { .. } => run_indexing_command(command).await,
        Command::IndexSandboxes { batch_size } => {
            index::index_sandboxes(batch_size).await.map(|_| ())
        }
        Command::BackfillProjects { dry_run } => run_backfill_projects_cmd(dry_run).await,
        Command::TranscriptPageIndex { command } => {
            run_transcript_page_index_command(command).await
        }
        Command::KbPageIndex { command } => run_kb_page_index_command(command).await,
        Command::Search {
            query,
            limit,
            target,
            session,
            json,
        } => run_search(query, limit, target, session, json).await,
        Command::Enrich { prompt, limit } => {
            claude_memory::enrich_cmd::run_enrich(prompt, limit).await
        }
        Command::Stats => index::show_stats().await,
        Command::Serve { project } => serve::serve(&project).await,
    }
}

async fn run_transcript_page_index_command(command: TranscriptPageIndexCommand) -> Result<()> {
    match command {
        TranscriptPageIndexCommand::Build { .. } => run_transcript_page_index_build(command).await,
        command => run_transcript_page_index_lookup_command(command).await,
    }
}

async fn run_transcript_page_index_lookup_command(
    command: TranscriptPageIndexCommand,
) -> Result<()> {
    match command {
        TranscriptPageIndexCommand::Document { doc, index } => {
            run_transcript_page_index_document(&doc, index)
        }
        TranscriptPageIndexCommand::Structure { doc, index } => {
            run_transcript_page_index_structure(&doc, index)
        }
        TranscriptPageIndexCommand::Content {
            doc,
            locator,
            index,
        } => run_transcript_page_index_content(&doc, &locator, index),
        TranscriptPageIndexCommand::Query {
            query,
            limit,
            index,
        } => run_transcript_page_index_query(&query, limit, index),
        TranscriptPageIndexCommand::Build { .. } => {
            unreachable!("build command passed to run_transcript_page_index_lookup_command")
        }
    }
}

async fn run_transcript_page_index_build(command: TranscriptPageIndexCommand) -> Result<()> {
    let TranscriptPageIndexCommand::Build {
        projects,
        archive,
        codex_sessions,
        codex_archive,
        output,
        max_sessions,
    } = command
    else {
        unreachable!("non-build command passed to run_transcript_page_index_build");
    };

    run_page_index(
        projects,
        archive,
        codex_sessions,
        codex_archive,
        output,
        max_sessions,
    )
    .await
}

async fn run_kb_page_index_command(command: KbPageIndexCommand) -> Result<()> {
    match command {
        KbPageIndexCommand::Build { kb, output } => run_kb_page_index_build(kb, output),
        KbPageIndexCommand::Query {
            query,
            limit,
            kb,
            index,
        } => run_kb_page_index_query(&query, limit, kb, index),
    }
}

async fn run_indexing_command(command: Command) -> Result<()> {
    match command {
        Command::Index {
            archive,
            projects,
            codex_sessions,
            codex_archive,
            pi_sessions,
            batch_size,
            fresh,
            delay_ms,
        } => {
            run_index_cmd(IndexCommandOptions {
                archive,
                projects,
                codex_sessions,
                codex_archive,
                pi_sessions,
                batch_size,
                fresh,
                delay_ms,
            })
            .await
        }
        Command::IndexFile { path, batch_size } => run_index_file_cmd(&path, batch_size).await,
        _ => unreachable!("non-indexing command passed to run_indexing_command"),
    }
}

async fn run_search(
    query: String,
    limit: usize,
    target: Option<SearchTarget>,
    session: Option<String>,
    json: bool,
) -> Result<()> {
    let session = session.as_deref();
    let results = match target {
        Some(SearchTarget::Prompts) => {
            index::search_prompts(&query, limit, None, session, None).await?
        }
        Some(SearchTarget::Answers) => {
            index::search_answers(&query, limit, None, session, None).await?
        }
        None => index::search_all(&query, limit, None, session, None).await?,
    };
    print_search_results(&results, json)
}

fn print_search_results(results: &[index::SearchResult], json: bool) -> Result<()> {
    if json {
        let stdout = std::io::stdout();
        return write_results_json(results, &mut stdout.lock());
    }
    print_results(results)
}

fn write_results_json(results: &[index::SearchResult], output: &mut impl Write) -> Result<()> {
    for result in results {
        serde_json::to_writer(&mut *output, result)?;
        writeln!(output)?;
    }
    Ok(())
}

fn print_results(results: &[index::SearchResult]) -> Result<()> {
    for (i, result) in results.iter().enumerate() {
        println!(
            "{}. [{}] {} (score: {:.3})",
            i + 1,
            result.source,
            result.path,
            result.score
        );
        let text = result.text.replace('\n', " ");
        if text.len() > 200 {
            println!("   {}...", &text[..200]);
        } else {
            println!("   {}", text);
        }
        println!();
    }
    Ok(())
}
