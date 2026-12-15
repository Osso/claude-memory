//! Extract text from Claude Code conversation files and markdown.

use anyhow::{Context, Result};
use serde::Deserialize;
use std::fs::File;
use std::io::{BufRead, BufReader, Read};
use std::path::Path;

use crate::chunk::{Chunk, chunk_text};

// ── Turn-level transcript reader ──────────────────────────────────────────────

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Role {
    User,
    Assistant,
}

#[derive(Debug, Clone)]
pub struct Turn {
    pub role: Role,
    pub text: String,
    pub turn_index: u32,
    pub has_tool_use: bool,
    pub tool_call_count: u32,
}

/// Parse a session JSONL into turns, preserving role and tool-use metadata.
/// Only user and assistant turns are included (system/other lines are skipped).
/// Tool-use blocks are stripped from text; only text content blocks are kept.
pub fn read_session_turns(path: &Path) -> Result<Vec<Turn>> {
    let is_zst = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e == "zst")
        .unwrap_or(false);
    let file = File::open(path).with_context(|| format!("cannot open {}", path.display()))?;
    if is_zst {
        let decoder = zstd::Decoder::new(file).context("failed to create zstd decoder")?;
        read_session_turns_from(BufReader::new(decoder))
    } else {
        read_session_turns_from(BufReader::new(file))
    }
}

fn read_session_turns_from<R: std::io::BufRead>(reader: R) -> Result<Vec<Turn>> {
    let mut turns = Vec::new();
    let mut turn_index: u32 = 0;

    for line in reader.lines() {
        let line = line.context("failed to read line")?;
        let Some((role, content)) = parse_turn_line(&line) else {
            continue;
        };

        let turn = build_turn(role, content, turn_index);
        // Skip turns with no text content (e.g. pure tool-result user turns)
        if !turn.text.is_empty() || turn.has_tool_use {
            turns.push(turn);
            turn_index += 1;
        }
    }

    Ok(turns)
}

fn parse_turn_line(line: &str) -> Option<(Role, serde_json::Value)> {
    let line = line.trim();
    if line.is_empty() {
        return None;
    }
    let message: Message = serde_json::from_str(line).ok()?;
    let role = message_role(&message)?;
    let content = message_content(message)?;
    Some((role, content))
}

fn build_turn(role: Role, content: serde_json::Value, turn_index: u32) -> Turn {
    match content {
        serde_json::Value::String(text) => text_turn(role, text, turn_index),
        serde_json::Value::Array(blocks) => block_turn(role, blocks, turn_index),
        _ => empty_turn(role, turn_index),
    }
}

fn empty_turn(role: Role, turn_index: u32) -> Turn {
    text_turn(role, String::new(), turn_index)
}

fn text_turn(role: Role, text: String, turn_index: u32) -> Turn {
    Turn {
        role,
        text,
        turn_index,
        has_tool_use: false,
        tool_call_count: 0,
    }
}

fn block_turn(role: Role, blocks: Vec<serde_json::Value>, turn_index: u32) -> Turn {
    let block_content = collect_turn_block_content(blocks);
    Turn {
        role,
        text: block_content.text_parts.join("\n"),
        turn_index,
        has_tool_use: block_content.tool_call_count > 0,
        tool_call_count: block_content.tool_call_count,
    }
}

struct TurnBlockContent {
    text_parts: Vec<String>,
    tool_call_count: u32,
}

impl TurnBlockContent {
    fn new() -> Self {
        Self {
            text_parts: Vec::new(),
            tool_call_count: 0,
        }
    }

    fn record_text(&mut self, text: &str) {
        self.text_parts.push(text.to_string());
    }

    fn record_tool_use(&mut self) {
        self.tool_call_count += 1;
    }
}

fn collect_turn_block_content(blocks: Vec<serde_json::Value>) -> TurnBlockContent {
    let mut content = TurnBlockContent::new();

    for block in blocks {
        collect_turn_block(block, &mut content);
    }

    content
}

fn collect_turn_block(block: serde_json::Value, content: &mut TurnBlockContent) {
    match block_type(&block) {
        "text" => collect_text_block(block, content),
        "tool_use" | "toolCall" => content.record_tool_use(),
        _ => {}
    }
}

fn block_type(block: &serde_json::Value) -> &str {
    block
        .get("type")
        .and_then(|value| value.as_str())
        .unwrap_or("")
}

fn collect_text_block(block: serde_json::Value, content: &mut TurnBlockContent) {
    if let Some(text) = trimmed_block_text(&block) {
        content.record_text(text);
    }
}

fn trimmed_block_text(block: &serde_json::Value) -> Option<&str> {
    let text = block.get("text")?.as_str()?.trim();
    if text.is_empty() { None } else { Some(text) }
}

#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub enum HistoryType {
    Prompt,
    Answer,
}

impl HistoryType {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Prompt => "prompt",
            Self::Answer => "answer",
        }
    }
}

#[derive(Debug, Clone)]
pub struct IndexedChunk {
    pub chunk: Chunk,
    pub history_type: HistoryType,
    pub source: String,
    pub path: String,
    pub session_id: Option<String>,
    /// Resolved project; the payload omits `project` when `None`.
    pub project: Option<String>,
}

#[derive(Deserialize)]
struct Message {
    #[serde(rename = "type")]
    msg_type: Option<String>,
    message: Option<MessageContent>,
}

#[derive(Deserialize)]
struct MessageContent {
    role: Option<String>,
    content: Option<serde_json::Value>,
    #[serde(rename = "inputSource")]
    input_source: Option<String>,
}

/// Content block in assistant messages.
#[derive(Deserialize)]
struct ContentBlock {
    #[serde(rename = "type")]
    block_type: Option<String>,
    text: Option<String>,
}

/// Extract user messages from an uncompressed JSONL file.
pub fn extract_jsonl(path: &Path, base_path: &Path) -> Result<Vec<IndexedChunk>> {
    let file = File::open(path).context("failed to open JSONL")?;
    let reader = BufReader::new(file);
    let metadata = session_metadata(path, base_path);
    extract_chunks_from_reader(
        reader,
        extract_user_message,
        metadata,
        HistoryType::Prompt,
        "session",
    )
}

/// Extract Codex user messages from an uncompressed JSONL file.
pub fn extract_codex_jsonl(path: &Path, base_path: &Path) -> Result<Vec<IndexedChunk>> {
    let file = File::open(path).context("failed to open Codex JSONL")?;
    let reader = BufReader::new(file);
    let metadata = session_metadata(path, base_path);
    extract_codex_chunks_from_reader(reader, Role::User, metadata, HistoryType::Prompt)
}

/// Extract user messages from a zstd-compressed JSONL file.
pub fn extract_zst(path: &Path) -> Result<Vec<IndexedChunk>> {
    let file = File::open(path).context("failed to open ZST")?;
    let decoder = zstd::Decoder::new(file).context("failed to create zstd decoder")?;
    let reader = BufReader::new(decoder);
    let metadata = archive_metadata(path);
    extract_chunks_from_reader(
        reader,
        extract_user_message,
        metadata,
        HistoryType::Prompt,
        "archive",
    )
}

/// Extract assistant responses from an uncompressed JSONL file.
pub fn extract_jsonl_answers(path: &Path, base_path: &Path) -> Result<Vec<IndexedChunk>> {
    let file = File::open(path).context("failed to open JSONL")?;
    let reader = BufReader::new(file);
    let metadata = session_metadata(path, base_path);
    extract_chunks_from_reader(
        reader,
        extract_assistant_message,
        metadata,
        HistoryType::Answer,
        "session",
    )
}

/// Extract Codex assistant responses from an uncompressed JSONL file.
pub fn extract_codex_jsonl_answers(path: &Path, base_path: &Path) -> Result<Vec<IndexedChunk>> {
    let file = File::open(path).context("failed to open Codex JSONL")?;
    let reader = BufReader::new(file);
    let metadata = session_metadata(path, base_path);
    extract_codex_chunks_from_reader(reader, Role::Assistant, metadata, HistoryType::Answer)
}

/// Extract assistant responses from a zstd-compressed JSONL file.
pub fn extract_zst_answers(path: &Path) -> Result<Vec<IndexedChunk>> {
    let file = File::open(path).context("failed to open ZST")?;
    let decoder = zstd::Decoder::new(file).context("failed to create zstd decoder")?;
    let reader = BufReader::new(decoder);
    let metadata = archive_metadata(path);
    extract_chunks_from_reader(
        reader,
        extract_assistant_message,
        metadata,
        HistoryType::Answer,
        "archive",
    )
}

/// Session JSONL layout, detected from the first recognized record type.
#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub enum JsonlFormat {
    ClaudePi,
    Codex,
}

/// Detect the session layout; `None` when no record identifies one.
pub fn detect_jsonl_format(reader: impl BufRead) -> std::io::Result<Option<JsonlFormat>> {
    for line in reader.lines() {
        let Ok(value) = serde_json::from_str::<serde_json::Value>(&line?) else {
            continue;
        };
        match value.get("type").and_then(serde_json::Value::as_str) {
            Some("response_item") => return Ok(Some(JsonlFormat::Codex)),
            Some("session" | "user" | "assistant") => return Ok(Some(JsonlFormat::ClaudePi)),
            _ => {}
        }
    }
    Ok(None)
}

/// Prompt and answer chunks from decoded session JSONL already read into memory.
pub fn extract_history_bytes(
    content: &[u8],
    format: JsonlFormat,
    path: &str,
    session_id: Option<String>,
    source: &str,
) -> Result<Vec<IndexedChunk>> {
    let metadata = || ChunkMetadata {
        path: path.to_string(),
        session_id: session_id.clone(),
    };
    let mut chunks = match format {
        JsonlFormat::ClaudePi => {
            let mut chunks = extract_chunks_from_reader(
                BufReader::new(content),
                extract_user_message,
                metadata(),
                HistoryType::Prompt,
                source,
            )?;
            chunks.extend(extract_chunks_from_reader(
                BufReader::new(content),
                extract_assistant_message,
                metadata(),
                HistoryType::Answer,
                source,
            )?);
            chunks
        }
        JsonlFormat::Codex => {
            let reader = || BufReader::new(content);
            let mut chunks = extract_codex_chunks_from_reader(
                reader(),
                Role::User,
                metadata(),
                HistoryType::Prompt,
            )?;
            chunks.extend(extract_codex_chunks_from_reader(
                reader(),
                Role::Assistant,
                metadata(),
                HistoryType::Answer,
            )?);
            chunks
        }
    };
    for chunk in &mut chunks {
        chunk.source = source.to_string();
    }
    Ok(chunks)
}

#[cfg(test)]
fn extract_user_messages<R: Read>(reader: BufReader<R>) -> Result<Vec<String>> {
    collect_messages(reader, extract_user_message)
}

#[cfg(test)]
fn extract_assistant_messages<R: Read>(reader: BufReader<R>) -> Result<Vec<String>> {
    collect_messages(reader, extract_assistant_message)
}

fn extract_codex_chunks_from_reader<R: Read>(
    reader: BufReader<R>,
    role: Role,
    metadata: ChunkMetadata,
    history_type: HistoryType,
) -> Result<Vec<IndexedChunk>> {
    let texts = extract_codex_messages(reader, role)?;
    Ok(build_indexed_chunks(
        texts,
        metadata,
        history_type,
        "session",
    ))
}

fn extract_codex_messages<R: Read>(reader: BufReader<R>, role: Role) -> Result<Vec<String>> {
    Ok(reader
        .lines()
        .map_while(Result::ok)
        .filter_map(|line| parse_codex_message(&line, &role))
        .collect())
}

fn parse_codex_message(line: &str, expected_role: &Role) -> Option<String> {
    let value: serde_json::Value = serde_json::from_str(line).ok()?;
    let payload = codex_message_payload(&value)?;
    let role = role_from_str(payload.get("role")?.as_str())?;
    if &role != expected_role {
        return None;
    }

    let text = codex_message_text(payload, &role)?;
    if role == Role::User && is_codex_context_prelude(&text) {
        return None;
    }

    let label = match role {
        Role::User => "User",
        Role::Assistant => "Assistant",
    };
    Some(format!("{label}: {text}"))
}

fn codex_message_payload(value: &serde_json::Value) -> Option<&serde_json::Value> {
    if value.get("type")?.as_str()? != "response_item" {
        return None;
    }

    let payload = value.get("payload")?;
    (payload.get("type")?.as_str()? == "message").then_some(payload)
}

fn codex_message_text(payload: &serde_json::Value, role: &Role) -> Option<String> {
    let text = payload
        .get("content")?
        .as_array()?
        .iter()
        .filter_map(|block| extract_codex_text_block(block, role))
        .collect::<Vec<_>>()
        .join("\n");
    (!text.trim().is_empty()).then_some(text)
}

fn extract_codex_text_block(block: &serde_json::Value, role: &Role) -> Option<String> {
    let expected_type = match role {
        Role::User => "input_text",
        Role::Assistant => "output_text",
    };
    if block.get("type")?.as_str()? != expected_type {
        return None;
    }

    let text = block.get("text")?.as_str()?.trim();
    (!text.is_empty()).then(|| text.to_string())
}

fn is_codex_context_prelude(text: &str) -> bool {
    let trimmed = text.trim_start();
    trimmed.starts_with("# AGENTS.md instructions")
        || trimmed.starts_with("<environment_context>")
        || trimmed.starts_with("<collaboration_mode>")
        || trimmed.starts_with("<skills_instructions>")
        || trimmed.starts_with("<permissions instructions>")
}

fn extract_chunks_from_reader<R, F>(
    reader: BufReader<R>,
    extractor: F,
    metadata: ChunkMetadata,
    history_type: HistoryType,
    source: &str,
) -> Result<Vec<IndexedChunk>>
where
    R: Read,
    F: Fn(Message) -> Vec<String>,
{
    let texts = collect_messages(reader, extractor)?;
    Ok(build_indexed_chunks(texts, metadata, history_type, source))
}

fn collect_messages<R, F>(reader: BufReader<R>, extractor: F) -> Result<Vec<String>>
where
    R: Read,
    F: Fn(Message) -> Vec<String>,
{
    let mut texts = Vec::new();
    for message in reader
        .lines()
        .map_while(Result::ok)
        .filter_map(parse_message)
    {
        texts.extend(extractor(message));
    }
    Ok(texts)
}

fn parse_message(line: String) -> Option<Message> {
    serde_json::from_str(&line).ok()
}

fn extract_user_message(message: Message) -> Vec<String> {
    if message_role(&message) != Some(Role::User) || is_extension_input(&message) {
        return vec![];
    }

    match message_content(message) {
        Some(serde_json::Value::String(text)) if !text.trim().is_empty() => {
            vec![format!("User: {text}")]
        }
        Some(serde_json::Value::Array(blocks)) => blocks
            .into_iter()
            .filter_map(parse_content_block)
            .filter_map(extract_user_block_text)
            .collect(),
        _ => vec![],
    }
}

fn extract_assistant_message(message: Message) -> Vec<String> {
    if message_role(&message) != Some(Role::Assistant) {
        return vec![];
    }

    let Some(serde_json::Value::Array(blocks)) = message_content(message) else {
        return vec![];
    };

    blocks
        .into_iter()
        .filter_map(parse_content_block)
        .filter_map(extract_assistant_block_text)
        .collect()
}

fn is_extension_input(message: &Message) -> bool {
    message
        .message
        .as_ref()
        .and_then(|content| content.input_source.as_deref())
        == Some("extension")
}

fn message_role(message: &Message) -> Option<Role> {
    if let Some(role) = role_from_str(message.msg_type.as_deref()) {
        return Some(role);
    }

    message
        .message
        .as_ref()
        .and_then(|content| role_from_str(content.role.as_deref()))
}

fn role_from_str(role: Option<&str>) -> Option<Role> {
    match role {
        Some("user") => Some(Role::User),
        Some("assistant") => Some(Role::Assistant),
        _ => None,
    }
}

fn message_content(message: Message) -> Option<serde_json::Value> {
    message.message.and_then(|message| message.content)
}

fn parse_content_block(block: serde_json::Value) -> Option<ContentBlock> {
    serde_json::from_value(block).ok()
}

fn extract_user_block_text(block: ContentBlock) -> Option<String> {
    extract_text_block(block).map(|text| format!("User: {text}"))
}

fn extract_assistant_block_text(block: ContentBlock) -> Option<String> {
    extract_text_block(block).map(|text| format!("Assistant: {text}"))
}

fn extract_text_block(block: ContentBlock) -> Option<String> {
    if block.block_type.as_deref() != Some("text") {
        return None;
    }

    let text = block.text?;
    if text.trim().is_empty() {
        return None;
    }

    Some(text)
}

fn build_indexed_chunks(
    texts: Vec<String>,
    metadata: ChunkMetadata,
    history_type: HistoryType,
    source: &str,
) -> Vec<IndexedChunk> {
    if texts.is_empty() {
        return vec![];
    }

    let combined = texts.join("\n");
    chunk_text(&combined)
        .into_iter()
        .map(|chunk| IndexedChunk {
            chunk,
            history_type,
            source: source.to_string(),
            path: metadata.path.clone(),
            session_id: metadata.session_id.clone(),
            project: None,
        })
        .collect()
}

struct ChunkMetadata {
    path: String,
    session_id: Option<String>,
}

fn session_metadata(path: &Path, base_path: &Path) -> ChunkMetadata {
    ChunkMetadata {
        path: path
            .strip_prefix(base_path)
            .map(|path| path.to_string_lossy().to_string())
            .unwrap_or_else(|_| path.to_string_lossy().to_string()),
        session_id: path
            .file_stem()
            .map(|stem| stem.to_string_lossy().to_string()),
    }
}

fn archive_metadata(path: &Path) -> ChunkMetadata {
    ChunkMetadata {
        path: path.file_name().unwrap().to_string_lossy().to_string(),
        session_id: path
            .file_stem()
            .and_then(|stem| stem.to_str())
            .map(|stem| stem.trim_end_matches(".jsonl").to_string()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{BufReader, Cursor};

    fn make_reader(data: &str) -> BufReader<Cursor<Vec<u8>>> {
        BufReader::new(Cursor::new(data.as_bytes().to_vec()))
    }

    // ── extract_user_messages ──────────────────────────────────────────────

    #[test]
    fn user_messages_extracts_valid_human_turns() {
        let data = r#"{"type":"user","message":{"content":"Hello world"}}
{"type":"user","message":{"content":"Second message"}}
"#;
        let result = extract_user_messages(make_reader(data)).unwrap();
        assert_eq!(result, vec!["User: Hello world", "User: Second message"]);
    }

    #[test]
    fn user_messages_skips_malformed_json() {
        let data = r#"{"type":"user","message":{"content":"Good line"}}
not json at all
{"type":"user","message":{"content":"Also good"}}
"#;
        let result = extract_user_messages(make_reader(data)).unwrap();
        assert_eq!(result, vec!["User: Good line", "User: Also good"]);
    }

    #[test]
    fn user_messages_empty_input_returns_empty() {
        let result = extract_user_messages(make_reader("")).unwrap();
        assert!(result.is_empty());
    }

    #[test]
    fn user_messages_skips_non_human_roles() {
        let data = r#"{"type":"assistant","message":{"content":"[{\"type\":\"text\",\"text\":\"Hi\"}]"}}
{"type":"system","message":{"content":"System prompt"}}
{"type":"user","message":{"content":"User only"}}
"#;
        let result = extract_user_messages(make_reader(data)).unwrap();
        assert_eq!(result, vec!["User: User only"]);
    }

    #[test]
    fn user_messages_skips_whitespace_only_content() {
        let data = "{\"type\":\"user\",\"message\":{\"content\":\"   \"}}\n\
                    {\"type\":\"user\",\"message\":{\"content\":\"real\"}}\n";
        let result = extract_user_messages(make_reader(data)).unwrap();
        assert_eq!(result, vec!["User: real"]);
    }

    #[test]
    fn user_messages_extracts_pi_text_blocks() {
        let data = r#"{"type":"message","message":{"role":"user","content":[{"type":"text","text":"Pi prompt"},{"type":"toolResult","content":"ignored"}]}}
"#;
        let result = extract_user_messages(make_reader(data)).unwrap();
        assert_eq!(result, vec!["User: Pi prompt"]);
    }

    #[test]
    fn user_messages_skips_pi_extension_input() {
        let data = r#"{"type":"message","message":{"role":"user","content":[{"type":"text","text":"From shared channel:\n\nMessage:\ncoordination only"}],"inputSource":"extension"}}
{"type":"message","message":{"role":"user","content":[{"type":"text","text":"Actual user prompt"}],"inputSource":"interactive"}}
"#;
        let result = extract_user_messages(make_reader(data)).unwrap();
        assert_eq!(result, vec!["User: Actual user prompt"]);
    }

    // ── extract_assistant_messages ─────────────────────────────────────────

    #[test]
    fn assistant_messages_extracts_text_blocks() {
        let data = r#"{"type":"assistant","message":{"content":[{"type":"text","text":"Here is my answer."}]}}
"#;
        let result = extract_assistant_messages(make_reader(data)).unwrap();
        assert_eq!(result, vec!["Assistant: Here is my answer."]);
    }

    #[test]
    fn assistant_messages_skips_tool_use_blocks() {
        let data = r#"{"type":"assistant","message":{"content":[{"type":"tool_use","id":"t1","name":"Bash","input":{}},{"type":"text","text":"Done."}]}}
"#;
        let result = extract_assistant_messages(make_reader(data)).unwrap();
        assert_eq!(result, vec!["Assistant: Done."]);
    }

    #[test]
    fn assistant_messages_mixed_valid_invalid_lines() {
        let data = r#"{"type":"assistant","message":{"content":[{"type":"text","text":"First."}]}}
{bad json
{"type":"assistant","message":{"content":[{"type":"text","text":"Third."}]}}
"#;
        let result = extract_assistant_messages(make_reader(data)).unwrap();
        assert_eq!(result, vec!["Assistant: First.", "Assistant: Third."]);
    }

    #[test]
    fn assistant_messages_skips_non_assistant_roles() {
        let data = r#"{"type":"user","message":{"content":"Human text"}}
{"type":"assistant","message":{"content":[{"type":"text","text":"Assistant text."}]}}
"#;
        let result = extract_assistant_messages(make_reader(data)).unwrap();
        assert_eq!(result, vec!["Assistant: Assistant text."]);
    }

    #[test]
    fn assistant_messages_skips_whitespace_only_text_blocks() {
        let data = "{\"type\":\"assistant\",\"message\":{\"content\":[{\"type\":\"text\",\"text\":\"  \"}]}}\n\
                    {\"type\":\"assistant\",\"message\":{\"content\":[{\"type\":\"text\",\"text\":\"Real answer.\"}]}}\n";
        let result = extract_assistant_messages(make_reader(data)).unwrap();
        assert_eq!(result, vec!["Assistant: Real answer."]);
    }

    #[test]
    fn assistant_messages_empty_input_returns_empty() {
        let result = extract_assistant_messages(make_reader("")).unwrap();
        assert!(result.is_empty());
    }

    #[test]
    fn assistant_messages_extracts_pi_text_blocks() {
        let data = r#"{"type":"message","message":{"role":"assistant","content":[{"type":"toolCall","name":"read","arguments":{}},{"type":"text","text":"Pi answer"}]}}
"#;
        let result = extract_assistant_messages(make_reader(data)).unwrap();
        assert_eq!(result, vec!["Assistant: Pi answer"]);
    }

    #[test]
    fn codex_messages_extract_prompt_and_skip_context_prelude() {
        let data = r#"{"type":"response_item","payload":{"type":"message","role":"user","content":[{"type":"input_text","text":"<environment_context>ignored</environment_context>"}]}}
{"type":"response_item","payload":{"type":"message","role":"user","content":[{"type":"input_text","text":"Codex prompt"}]}}
"#;
        let result = extract_codex_messages(make_reader(data), Role::User).unwrap();
        assert_eq!(result, vec!["User: Codex prompt"]);
    }

    #[test]
    fn codex_messages_extract_answer_and_skip_function_calls() {
        let data = r#"{"type":"response_item","payload":{"type":"message","role":"assistant","content":[{"type":"output_text","text":"Codex answer"}]}}
{"type":"response_item","payload":{"type":"function_call","name":"read","arguments":"{}"}}
"#;
        let result = extract_codex_messages(make_reader(data), Role::Assistant).unwrap();
        assert_eq!(result, vec!["Assistant: Codex answer"]);
    }
}
