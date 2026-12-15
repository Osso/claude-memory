Prompt and answer history indexing stores raw user prompts and assistant responses from Claude, Codex, and Pi transcript files in one searchable, configurable session-history index. Production uses OpenRouter `qwen/qwen3-embedding-8b`, 4096 dimensions, and `claude-session-history-qwen3-8b`; the intact `claude-session-history` Ollama collection remains rollback state. `claude-memory search <query>` runs one globally ranked prompt+answer query; `--type prompts|answers` and `--session <id-substring>` provide optional filtering. Implementation details belong in [docs/wiki/systems/prompt-answer-history.md](../wiki/systems/prompt-answer-history.md).

## What it must do

### Storage and filtering

- [x] Store prompt and answer chunks in the configured session-history collection; production uses `claude-session-history-qwen3-8b`, with `claude-session-history` retained for rollback.
- [x] Persist each chunk with its text, `type` (`prompt` or `answer`), `source` (`session` or `archive`), path, session id, and persisted hash.
- [x] Make `--type prompts` a `type=prompt` view and `--type answers` a `type=answer` view.
- [x] Allow typed searches to restrict results by `source`.
- [x] Restrict searches to indexed session IDs containing a nonempty `--session` substring across active and archived Claude, Codex, and Pi history.
- [x] Derive persisted identity from history type, source, and content hash: identical text remains distinct across prompt/answer and session/archive views, while identical chunks within the same type/source collapse to one point.
- [x] Do not add message, turn, or chunk ordinals solely to preserve repeated identical chunks; duplicate collapse is intentional.
- [x] Return type, text, source, path, session id, and score without panicking on missing payload fields.
- [x] Exclude Pi extension-origin user messages from prompt history while retaining interactive and RPC user prompts.

### Indexing lifecycle

- [x] Index user messages from active Claude session JSONL files.
- [x] Index assistant messages from active Claude session JSONL files.
- [x] Index user messages from archived Claude `.jsonl.zst` files.
- [x] Index assistant messages from archived Claude `.jsonl.zst` files.
- [x] Index user and assistant messages from active and archived Codex JSONL files.
- [x] Index user and assistant messages from Pi session JSONL files, including archived sessions that remain in the session tree.
- [x] Exclude Pi detached-job and runtime JSONL artifacts that lack a Pi session header.
- [x] Discover and index Pi `.jsonl.zst` transcripts under the Pi session tree, preserving searchable prompts and answers, `source=session`, and `session_id`.
- [x] Require the first JSON record on the decoded stream to have `type=session` for Pi discovery; reject runtime artifacts even if a session header appears later.
- [x] Preserve searchable content without duplication across an indexing restart when the same Pi session changes from `.jsonl` to `.jsonl.zst`.
- [x] Preserve Pi session metadata when indexing a compressed transcript with `index-file`.
- [x] Deduplicate existing chunks and repeated identical chunks within the same type/source.
- [x] Index a single supported conversation file into the same prompt and answer views. Check for duplicates using only that file's candidate point identities, without reading unrelated history.
- [x] Run `claude-memory index-file <transcript_path>` automatically from Claude Code, Codex, and Pi session shutdown integration.
- [x] Auto-detect Claude, Codex, and Pi JSONL formats for `index-file`.
- [x] Reserve manual `claude-memory index` for incremental backfill and recovery; skip existing hashes unless `--fresh` is supplied.
- [x] Keep UserPromptSubmit `enrich` retrieval-only; it does not index transcripts.
- [x] Abandon `enrich` session search after 12s so KB PageIndex output still returns inside the 15s hook timeout.
- [x] Accept optional prompt text for manual `enrich` testing; when omitted, read UserPromptSubmit JSON from stdin.
- [x] Resolve a persistent `[embedding]` profile from `~/.config/claude-memory/config.toml` with `backend`, `model`, `vector_size`, `collection`, optional `query_instruction`, and optional non-empty `providers` restricting OpenRouter routing via `provider.only`.
- [x] Let the named embedding environment variables override corresponding file values.
- [x] Use built-in local Ollama defaults only when neither a file profile nor embedding environment variables are configured: model `qwen3-embedding:0.6b-ctx2048`, 1024-dimensional vectors, and `claude-session-history`.
- [x] Keep the local Ollama collection available when a configured OpenRouter profile selects the separate 4096-dimensional collection.
- [x] Read the OpenRouter `api_key` only from `~/.config/openrouter/config.toml`.
- [x] Require zero-data-retention provider routing on every OpenRouter request.
- [x] Apply the optional query instruction only to query embeddings.
- [x] Batch OpenRouter document embeddings and retry transient failures.
- [x] Reject dense-vector dimension mismatches without replacing the existing collection.
- [x] Stop indexing when embedding fails.
- [x] Use one session-history query embedding per `enrich` invocation while returning separate prompt and answer result groups.
- [x] After shared embedding and setup succeed, keep prompt and answer Qdrant failures isolated so the successful group still reaches enrichment output.
- [x] Leave project summaries, KB Markdown, manual memories, and the `claude-memory`, `claude-session-prompts`, and `claude-answers` stores outside this index.

### Qdrant access and projects

- [x] Build every Qdrant client (production and live-Qdrant tests) through one function that sends the key from optional `[qdrant] api_key_file` (trimmed; unreadable or blank files fail; the value is never logged). Without the setting, no key is sent.
- [x] Resolve a `project` id from optional `[projects]`: `registry` lines `<id> <uid> <root>` (each root is a plain prefix for `<id>`) and `[projects.prefixes]` lists. A plain prefix matches the directory or its children; a trailing `*` is a raw string prefix; the longest match wins; no match means no project.
- [x] Match Claude project directory names and archive name prefixes against prefixes encoded like Claude Code (every non-alphanumeric character becomes `-`).
- [x] Store keyword payload `project` only when resolved: Pi from the session header `cwd`, Codex from `session_meta` `cwd`, Claude live sessions from their project directory, Claude archives from the file-name prefix. Writers create the `project` keyword index when missing.
- [x] Keep search and `enrich` read-only: fail when the configured collection is missing instead of creating it. History filters and the `--session` ID scan accept an optional project restriction; the CLI passes none.
- [x] `claude-memory index-sandboxes` indexes `*.jsonl`/`*.jsonl.zst` under each registry `<root>/.pi-move-*/` with the registry id as forced project and paths relative to the root. The walk never follows symlinks. Each file is opened with `O_NOFOLLOW | O_NONBLOCK`; the open handle must be a regular file whose `/proc/self/fd` path lies under the canonical root (so a file or parent directory swapped for a symlink after discovery is not indexed), and content (zstd too) is read only from that handle. It skips files whose size and mtime match `~/.local/state/claude-memory/sandbox-index.json`, logs and continues past failing files, and prints a summary.
- [x] `claude-memory stats` prints `not found` only when the collection does not exist; connection and authentication errors fail the command with the error.
- [x] `claude-memory backfill-projects [--dry-run]` resolves each indexed `(source, path)` once and sets `project` only on points where it is missing or different, then prints point and file coverage. `--dry-run` writes nothing.

### Project socket server

- [x] `claude-memory serve --project <p>` fails unless `<p>` is an id in the `[projects] registry`. It listens on `<root>/.cache/claude-memory/serve.sock`: it creates the directory, pins it with an `O_NOFOLLOW` directory handle whose resolved path must equal the canonical `<root>/.cache/claude-memory` (a `.cache` symlinked elsewhere fails), unlinks any existing entry at the socket path without following it, binds, and sets mode `0660` through an `O_PATH | O_NOFOLLOW` handle. Access comes from the directory's default ACL (`user:osso:rwx`, `user:pi-<p>:rwx`, mask `rwx`): the socket inherits the named-user entries and `0660` leaves them effective `rw-`, which `connect` needs. Verified manually with `getfacl` on a socket bound in a directory with that default ACL (named users `#effective:rw-`).
- [x] Protocol: one request per connection, one JSON line of at most 64 KiB, answered with one JSON line. Requests: `{"op":"search","query":..,"limit":..,"type":"prompts"|"answers"|null,"session":..|null}` and `{"op":"enrich","prompt":..,"limit":..}`; `type` and `session` may be omitted. `limit` must be 1..=50. Responses: search `{"ok":true,"results":[{type,text,source,path,session_id,score}...]}`; enrich `{"ok":true,"output":"<the exact hook JSON line local enrich prints>"}`; errors `{"ok":false,"error":"..."}`.
- [x] Read-only enforcement: only `search` and `enrich` exist; any other `op` (`index`, `upsert`, `delete`, `stats`, unknown) and any unknown field, including `project`, is refused. Every query is restricted to `project == <p>`; points without `project` are never returned. The `session` filter only narrows within `<p>`, so a session of another project returns nothing. Served `enrich` returns session chunks only (no KB section). The server embeds queries itself; connections are handled concurrently.
- [x] Client mode: when `CLAUDE_MEMORY_SOCKET` is set, `search` and `enrich` send their request to that socket and print exactly what local mode prints (plain or `--json` search; enrich hook JSON, prompt from the argument or stdin hook JSON). A failed enrich request prints `{}` and reports the error on stderr, like a failed local session search. `index-file` exits 0 with one stderr note. Client mode reads no Qdrant or embedding config or keys. Other commands are unchanged.
- [x] `systemd/claude-memory-serve@.service` runs `%h/.cargo/bin/claude-memory serve --project %i` with `Restart=on-failure`. `systemd/claude-memory-index-sandboxes.{service,timer}` run `index-sandboxes` at `Nice=19`, idle IO, 5 min after boot and 10 min after each run. `deploy.sh` installs these into `~/.config/systemd/user`, reloads, enables the timer, and enables and restarts one serve instance per id in `/etc/pi-projects/projects`.

### CLI search

- [x] Run `claude-memory search <query>` as one globally ranked prompt+answer Qdrant query.
- [x] Accept optional `claude-memory search --type prompts <query>` filtering.
- [x] Accept optional `claude-memory search --type answers <query>` filtering.
- [x] Apply `--limit` globally to the selected query, including combined prompt+answer search and searches restricted by `--session`.
- [x] Reject empty or whitespace-only `--session` values explicitly.
- [x] Emit stable NDJSON with fields `type`, `text`, `source`, `path`, `session_id`, and `score` when `--json` is set.
- [x] Keep prompt and answer search CLI-only.
- [x] Return no session-history results when semantic search is disabled.
- [x] Keep KB PageIndex and Transcript PageIndex as separate surfaces; legacy memory-unit data is compatibility-only and KB-to-memory-unit ingestion is retired.

## How it works

- [docs/wiki/systems/prompt-answer-history.md](../wiki/systems/prompt-answer-history.md) describes the shared collection, payload fields, extraction, hashing, deduplication, hybrid search, global search, and optional type/source filters.

## Implementation inventory

- `src/index.rs` — owns session-history collection setup, active/archive traversal, single-file indexing, and stats.
- `src/extract.rs` — extracts user and assistant transcript text and attaches history/source metadata.
- `src/index_writer.rs` — computes persisted identity, deduplicates chunks, builds payloads, and writes points.
- `src/index_search.rs` — applies optional history-type and source filters for CLI search.
- `src/main.rs` — declares and dispatches global or typed session-history search and NDJSON output.
- `src/indexing_cmds.rs` — dispatches index and single-file commands.
- `src/config.rs` — resolves persistent, environment-selected, and built-in embedding profiles.
- `src/embed.rs` — sends document and query embedding requests.
- `src/qdrant_hybrid.rs` — creates and validates the configured dense+sparse collection and query vectors.
- `src/serve.rs` — project socket server, request validation, socket binding, and the client request used in client mode.
- `src/index_sandboxes.rs` — sandbox discovery and handle-checked file reads.

## Tests asserting this spec

- `src/index_pi_tests.rs`
  - [x] `compressed_pi_discovery_validates_decoded_session_header`
  - [x] `compressed_pi_fixture_is_searchable_as_session`
  - [x] `compressed_pi_rename_retains_search_results_without_duplicates_after_restart`
  - [x] `compressed_pi_single_file_preserves_session_metadata`

- `src/index_profile_tests.rs`
  - [x] `indexing_writes_only_the_configured_collection`
  - [x] `indexing_stops_when_an_embedding_batch_fails`
  - [x] `qdrant_collection_uses_requested_dense_dimension`
  - [x] `qdrant_collection_rejects_dense_dimension_mismatch_without_recreating`
- `src/index_tests.rs`
  - [x] `index_sources_discover_claude_codex_and_pi_sessions`
  - [x] `index_file_extracts_claude_codex_and_pi_prompt_answer_records`
  - [x] `filter_new_keeps_new_items`
  - [x] `filter_new_removes_existing_hashes`
  - [x] `filter_new_empty_input_returns_empty`
  - [x] `filter_new_all_duplicates_returns_empty`
  - [x] `filter_new_deduplicates_within_input`
  - [x] `identical_prompt_and_answer_text_have_distinct_history_hashes`
  - [x] `identical_prompt_text_from_session_and_archive_has_distinct_history_hashes`
  - [x] `qdrant_history_filters_isolate_type_and_source`
  - [x] `prompt_and_answer_searches_share_one_query_embedding`
  - [x] `qdrant_session_substring_filter_applies_before_global_limit`
  - [x] `get_string_returns_value_for_known_key`
  - [x] `get_string_returns_empty_for_missing_key`
  - [x] `get_string_returns_empty_for_non_string_value`
  - [x] `get_string_returns_empty_for_null_kind`
  - [x] `build_search_results_extracts_fields`
  - [x] `build_search_results_empty_payload_graceful`
  - [x] `build_search_results_empty_input`
- `src/serve_tests.rs` (live, `test-serve-*` collections, real socket)
  - [x] `search_returns_only_the_served_project`
  - [x] `enrich_returns_only_project_chunks_as_hook_json`
  - [x] `write_like_ops_project_fields_and_bad_requests_are_refused`
  - [x] `socket_replaces_stale_entries_without_following_links`
- `tests/client_mode.rs`
  - [x] `search_and_enrich_round_trip_through_the_socket`
  - [x] `index_file_is_a_successful_no_op_and_enrich_survives_a_dead_socket`
- `src/index_sandboxes_tests.rs`
  - [x] `sandbox_indexing_forces_project_skips_links_and_is_incremental`
  - [x] `symlink_swaps_after_discovery_are_not_indexed`
- `src/index_tests.rs`: [x] `stats_reports_auth_errors_instead_of_not_found`
- `src/main_tests.rs`
  - [x] `enrich_accepts_optional_prompt_argument`
  - [x] `enrich_without_prompt_uses_hook_input`
  - [x] `search_defaults_to_combined_prompt_and_answer_history`
  - [x] `search_accepts_prompt_type`
  - [x] `search_accepts_answer_type`
  - [x] `search_accepts_json_output`
  - [x] `search_session_filter_accepts_nonempty_substring`
  - [x] `search_session_filter_rejects_empty_or_whitespace_only_value`
  - [x] `search_json_output_is_stable_ndjson_in_rank_order`
- `src/enrich_cmd.rs`
  - [x] supplied prompt and omitted-prompt hook-input tests.
- `src/config.rs`
  - [x] `embedding_config_uses_current_defaults`
  - [x] `embedding_config_uses_file_profile`
  - [x] `embedding_config_environment_overrides_file_profile`
  - [x] `embedding_config_rejects_invalid_file_backend`
  - [x] environment override and invalid-value tests.
- `src/embed.rs`
  - [x] standard OpenRouter credential path and config parsing tests.
  - [x] batched document request, response ordering, mandatory ZDR, and query-instruction tests.
  - [x] transient retry and `Retry-After` tests.
- `src/extract.rs`
  - [x] Claude/Pi user-message and assistant-message extraction tests.
  - [x] Codex prompt/answer extraction and context-prelude filtering tests.
  - [x] `user_messages_skips_pi_extension_input`
- `/syncthing/Sync/Provisioning/tests/pi-claude-memory-extension-qdrant.py`
  - [x] Pi `session_shutdown` exact-path, failure-propagation, and Qdrant integration proof.

## Known gaps (current cycle)

- `serve` needs osso to create `<root>/.cache/claude-memory`. On agent-server (checked 2026-12-15) the `.cache` ACL denies osso for `browser` (mask `---`) and `file-manager` (no `user:osso` entry), so those instances fail to start until the ACL is restored.

## Out of scope

- Legacy memory-unit runtime storage and retrieval; those paths are retired in [memory-units.md](memory-units.md).
- Friction-driven memory creation and notable-fact handling; see [friction-memory-creation.md](friction-memory-creation.md).
- KB Markdown retrieval through PageIndex; see [kb-page-index.md](kb-page-index.md). The former KB-to-memory-unit ingestion path is retired.
- Transcript outline PageIndex retrieval; it is a separate local navigation surface.
