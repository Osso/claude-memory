//! Prompt enrichment hook output.

use std::future::Future;
use std::io::Read;
use std::time::Duration;

use anyhow::{Context, Result};
use qdrant_client::Qdrant;

use crate::embed::Embedder;
use crate::{index, kb_search};

const MAX_KB_RESULTS: usize = 3;
const MAX_KB_RESULT_CHARS: usize = 500;
const MAX_SESSION_CHUNKS_PER_GROUP: usize = 3;
const RAW_SESSION_SOURCES: &[&str] = &["session", "archive"];
/// Session search budget inside the 15s UserPromptSubmit hook timeout; hosted
/// query embeddings have multi-second tails, and KB PageIndex still needs time.
const SESSION_SEARCH_DEADLINE: Duration = Duration::from_secs(12);
/// Pi's runtime-only end_turn nudge (`END_TURN_CONTINUATION_INSTRUCTION` in
/// pi's agent-loop.ts). Nobody typed it, so there is nothing to recall for it,
/// and context added to it is re-sent uncached whenever the bridge drops it.
const PI_END_TURN_NUDGE: &str = "Your previous response was already delivered. Do not continue, repeat, or infer a new user request. Call `end_turn` now with a concise reason.";
/// Pi's self-restart notice (`RESTART_NOTICE` in pi's self-restart extension),
/// sent with a trailing ` PID: <n>.` that changes every restart.
const PI_RESTART_NOTICE: &str =
    "The agent process was restarted by tool request. Continue from the current session.";

pub async fn run_enrich(prompt: Option<String>, limit: usize) -> Result<()> {
    let prompt = read_enrich_prompt(prompt)?;
    if !needs_enrichment(&prompt) {
        println!("{}", hook_output(""));
        return Ok(());
    }

    let mut sections = Vec::new();
    let search = index::search_prompt_and_answer_sources(
        &prompt,
        session_chunk_limit(limit),
        RAW_SESSION_SOURCES,
    );
    add_session_chunk_section(search, &mut sections).await;
    add_kb_section(&prompt, limit, &mut sections);
    println!("{}", hook_output(&sections.join("\n\n")));
    Ok(())
}

/// Hook JSON for `serve`: session chunks of `project` only, no KB section.
pub async fn project_enrich_output(
    client: &Qdrant,
    embedder: &Embedder,
    collection: &str,
    prompt: &str,
    limit: usize,
    project: &str,
) -> String {
    if !needs_enrichment(prompt) {
        return hook_output("");
    }
    let mut sections = Vec::new();
    let search = index::search_prompt_and_answer_sources_with(
        client,
        embedder,
        collection,
        prompt,
        session_chunk_limit(limit),
        RAW_SESSION_SOURCES,
        Some(project),
    );
    add_session_chunk_section(search, &mut sections).await;
    hook_output(&sections.join("\n\n"))
}

fn session_chunk_limit(limit: usize) -> usize {
    limit.min(MAX_SESSION_CHUNKS_PER_GROUP)
}

/// Read the enrich prompt: the argument, else UserPromptSubmit JSON from stdin.
pub fn read_enrich_prompt(prompt: Option<String>) -> Result<String> {
    read_prompt(prompt, std::io::stdin().lock())
}

fn needs_enrichment(prompt: &str) -> bool {
    let prompt = prompt.trim();
    !prompt.is_empty() && prompt != PI_END_TURN_NUDGE && !prompt.starts_with(PI_RESTART_NOTICE)
}

fn read_prompt(prompt: Option<String>, mut hook_input: impl Read) -> Result<String> {
    if let Some(prompt) = prompt {
        return Ok(prompt);
    }

    let mut buffer = String::new();
    hook_input.read_to_string(&mut buffer)?;
    let input: serde_json::Value =
        serde_json::from_str(&buffer).context("failed to parse hook input")?;
    Ok(input["prompt"].as_str().unwrap_or("").to_string())
}

async fn add_session_chunk_section(
    search: impl Future<Output = Result<index::PromptAnswerSearchResults>>,
    sections: &mut Vec<String>,
) {
    let searches = match within_deadline(search, SESSION_SEARCH_DEADLINE).await {
        Ok(searches) => searches,
        Err(error) => {
            eprintln!("enrich: session chunk search failed: {error:#}");
            return;
        }
    };
    let prompt_chunks = collect_session_chunks(searches.prompts, ChunkKind::Prompt);
    let answer_chunks = collect_session_chunks(searches.answers, ChunkKind::Answer);

    if prompt_chunks.is_empty() && answer_chunks.is_empty() {
        return;
    }

    sections.push(format_session_chunk_results(&prompt_chunks, &answer_chunks));
}

async fn within_deadline<T>(
    future: impl Future<Output = Result<T>>,
    deadline: Duration,
) -> Result<T> {
    tokio::time::timeout(deadline, future)
        .await
        .map_err(|_| anyhow::anyhow!("exceeded {}ms deadline", deadline.as_millis()))?
}

#[derive(Clone, Copy)]
enum ChunkKind {
    Prompt,
    Answer,
}

fn collect_session_chunks(
    results: Result<Vec<index::SearchResult>>,
    kind: ChunkKind,
) -> Vec<index::SearchResult> {
    match results {
        Ok(results) => results
            .into_iter()
            .filter(|result| !result.session_id.is_empty())
            .collect(),
        Err(error) => {
            let label = match kind {
                ChunkKind::Prompt => "prompt",
                ChunkKind::Answer => "answer",
            };
            eprintln!("enrich: {label} chunk search failed: {error:#}");
            Vec::new()
        }
    }
}

fn add_kb_section(prompt: &str, limit: usize, sections: &mut Vec<String>) {
    let kb_limit = limit.min(MAX_KB_RESULTS);
    let context = kb_search::search_default_kb_context_resilient(prompt, kb_limit);
    add_kb_context_sections(context, sections);
}

fn add_kb_context_sections(context: kb_search::KbContextSearch, sections: &mut Vec<String>) {
    if let Some(warning) = context.warning {
        sections.push(format!("## KB PageIndex warning\n{warning}"));
    }
    if !context.results.is_empty() {
        sections.push(format_kb_results(&context.results));
    }
}

/// The exact hook JSON line `enrich` prints (without the newline).
fn hook_output(context: &str) -> String {
    if context.is_empty() {
        return "{}".to_string();
    }

    serde_json::json!({
        "hookSpecificOutput": {
            "hookEventName": "UserPromptSubmit",
            "additionalContext": context
        }
    })
    .to_string()
}

fn format_session_chunk_results(
    prompt_results: &[index::SearchResult],
    answer_results: &[index::SearchResult],
) -> String {
    let mut out = String::from(
        "## Relevant past session chunks (raw prompt/answer history; use session_id to inspect source transcript)",
    );
    append_session_chunk_group(&mut out, "prompts", prompt_results);
    append_session_chunk_group(&mut out, "answers", answer_results);
    out
}

fn append_session_chunk_group(out: &mut String, label: &str, results: &[index::SearchResult]) {
    if results.is_empty() {
        return;
    }

    out.push_str(&format!("\n### {label}"));
    for result in results {
        let text = preview_text(&result.text, 300);
        let history_source = transcript_history_source(result);
        out.push_str(&format!(
            "\n- ({:.2}) source: {} source_type: {} session_id: {}\n  path: {}\n  text: {}",
            result.score, history_source, result.source, result.session_id, result.path, text
        ));
    }
}

fn transcript_history_source(result: &index::SearchResult) -> &'static str {
    if result.path.contains(".codex") {
        return "codex";
    }

    match result.source.as_str() {
        "session" | "archive" => "claude",
        _ => "unknown",
    }
}

fn format_kb_results(results: &[kb_search::KbSearchResult]) -> String {
    let mut out = String::from("## Relevant KB notes (KB PageIndex)");
    for result in results {
        let text = preview_text(&result.text, MAX_KB_RESULT_CHARS);
        out.push_str(&format!(
            "\n- ({}) {} > {} [{}]: {}",
            result.score, result.path, result.heading, result.node_id, text
        ));
    }
    out
}

fn preview_text(text: &str, max_chars: usize) -> String {
    let text = text.replace('\n', " ");
    let mut chars = text.chars();
    let truncated: String = chars.by_ref().take(max_chars).collect();
    if chars.next().is_some() {
        format!("{truncated}...")
    } else {
        truncated
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn supplied_prompt_bypasses_hook_input() {
        let prompt = read_prompt(Some("tauri".to_string()), Cursor::new("not json")).unwrap();

        assert_eq!(prompt, "tauri");
    }

    #[test]
    fn missing_prompt_reads_hook_json() {
        let prompt = read_prompt(None, Cursor::new(r#"{"prompt":"tauri"}"#)).unwrap();

        assert_eq!(prompt, "tauri");
    }

    #[tokio::test]
    async fn deadline_abandons_search_that_never_finishes() {
        let search = std::future::pending::<Result<()>>();

        let error = within_deadline(search, Duration::from_millis(20))
            .await
            .unwrap_err();

        assert_eq!(error.to_string(), "exceeded 20ms deadline");
    }

    #[tokio::test]
    async fn deadline_returns_search_result_that_finishes_in_time() {
        let result = within_deadline(async { Ok(7) }, Duration::from_secs(1)).await;

        assert_eq!(result.unwrap(), 7);
    }

    #[test]
    fn pi_end_turn_nudge_is_not_enriched() {
        assert!(!needs_enrichment(PI_END_TURN_NUDGE));
        assert!(!needs_enrichment(&format!("{PI_END_TURN_NUDGE}\n")));
        assert!(!needs_enrichment(""));
    }

    #[test]
    fn pi_restart_notice_is_not_enriched() {
        assert!(!needs_enrichment(&format!(
            "{PI_RESTART_NOTICE} PID: 2520097."
        )));
        assert!(!needs_enrichment(PI_RESTART_NOTICE));
    }

    #[test]
    fn prompt_mentioning_the_restart_notice_is_still_enriched() {
        assert!(needs_enrichment(&format!(
            "why do I see \"{PI_RESTART_NOTICE}\"?"
        )));
    }

    #[test]
    fn prompt_quoting_the_nudge_is_still_enriched() {
        assert!(needs_enrichment(&format!(
            "why does pi send \"{PI_END_TURN_NUDGE}\"?"
        )));
        assert!(needs_enrichment("tauri"));
    }

    #[test]
    fn missing_prompt_rejects_invalid_hook_json() {
        let error = read_prompt(None, Cursor::new("not json")).unwrap_err();

        assert!(error.to_string().contains("failed to parse hook input"));
    }

    #[test]
    fn fresh_text_index_result_formats_exact_excerpt_for_enrich() {
        let root = std::env::temp_dir().join(format!("enrich-kb-{}", uuid::Uuid::new_v4()));
        let kb_dir = root.join("knowledge base");
        let index_dir = root.join("text index");
        std::fs::create_dir_all(&kb_dir).unwrap();
        std::fs::write(
            kb_dir.join("rules.md"),
            "# Rules\n\n## Frontend\nLoad frontend design skill immediately.\n",
        )
        .unwrap();
        kb_search::build_text_index(&kb_dir, &index_dir).unwrap();

        let results = kb_search::search_kb_context(
            &kb_dir,
            &index_dir,
            "frontend design skill immediately",
            MAX_KB_RESULTS,
        )
        .unwrap();
        let formatted = format_kb_results(&results);

        assert!(formatted.contains("Relevant KB notes (KB PageIndex)"));
        assert!(formatted.contains("rules.md > Rules > Frontend"));
        assert!(formatted.contains("## Frontend Load frontend design skill immediately."));
        assert!(!formatted.contains("next:"));
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn kb_results_include_source_path_and_heading() {
        let results = vec![kb_search::KbSearchResult {
            doc_id: "memory/corrections.md".to_string(),
            path: "memory/corrections.md".to_string(),
            heading: "Corrections > Process".to_string(),
            text: "Load frontend design skill immediately.".to_string(),
            score: 44,
            node_id: "000002".to_string(),
            title: "Process".to_string(),
            reason: "matched 4 query terms".to_string(),
        }];

        let formatted = format_kb_results(&results);

        assert!(formatted.contains("Relevant KB notes"));
        assert!(formatted.contains("memory/corrections.md"));
        assert!(formatted.contains("Corrections > Process"));
    }

    #[test]
    fn kb_results_are_capped_for_hook_output() {
        let long_text = format!("{} tail marker", "a".repeat(700));
        let results = vec![kb_search::KbSearchResult {
            doc_id: "memory/corrections.md".to_string(),
            path: "memory/corrections.md".to_string(),
            heading: "Corrections > Process".to_string(),
            text: long_text,
            score: 44,
            node_id: "000002".to_string(),
            title: "Process".to_string(),
            reason: "matched query terms: corrections".to_string(),
        }];

        let formatted = format_kb_results(&results);

        assert!(formatted.contains("Relevant KB notes (KB PageIndex)"));
        assert!(!formatted.contains("tail marker"));
        assert!(formatted.contains("..."));
    }

    #[test]
    fn stale_kb_warning_is_added_to_agent_context() {
        let context = kb_search::KbContextSearch {
            results: vec![kb_search::KbSearchResult {
                doc_id: "rules.md".to_string(),
                path: "rules.md".to_string(),
                heading: "Rules".to_string(),
                text: "Use the stale indexed rule.".to_string(),
                score: 42,
                node_id: "1-2".to_string(),
                title: "Rules".to_string(),
                reason: "matched deterministic text index".to_string(),
            }],
            warning: Some(
                "KB PageIndex rebuild failed; using stale index: read-only filesystem".to_string(),
            ),
        };
        let mut sections = Vec::new();

        add_kb_context_sections(context, &mut sections);
        let output = sections.join("\n\n");

        assert!(output.contains("KB PageIndex warning"));
        assert!(output.contains("using stale index"));
        assert!(output.contains("Use the stale indexed rule."));
    }

    #[test]
    fn session_chunk_results_include_session_id() {
        let prompt_results = vec![index::SearchResult {
            record_type: "prompt".to_string(),
            text: "User asked about transcript page indexes.".to_string(),
            source: "session".to_string(),
            path: "project/session-1.jsonl".to_string(),
            session_id: "session-1".to_string(),
            score: 0.82,
        }];
        let answer_results = vec![index::SearchResult {
            record_type: "answer".to_string(),
            text: "Assistant explained how chunks are indexed.".to_string(),
            source: "session".to_string(),
            path: "project/session-2.jsonl".to_string(),
            session_id: "session-2".to_string(),
            score: 0.79,
        }];

        let formatted = format_session_chunk_results(&prompt_results, &answer_results);

        assert!(formatted.contains("Relevant past session chunks"));
        assert!(formatted.contains("prompts"));
        assert!(formatted.contains("answers"));
        assert!(formatted.contains("source: claude source_type: session session_id: session-1"));
        assert!(formatted.contains("source: claude source_type: session session_id: session-2"));
    }

    #[test]
    fn transcript_history_source_uses_codex_path_when_available() {
        let result = index::SearchResult {
            record_type: "answer".to_string(),
            text: "Codex answer".to_string(),
            source: "session".to_string(),
            path: ".codex/sessions/2026/06/session.jsonl".to_string(),
            session_id: "session".to_string(),
            score: 0.81,
        };

        assert_eq!(transcript_history_source(&result), "codex");
    }
}
