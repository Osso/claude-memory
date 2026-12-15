# Project memory: Qdrant access, project field, sandbox sockets

Per-project session memory for Pi project sandboxes on agent-server. Qdrant is closed to everyone except osso. Each sandbox searches only its own project's history through a read-only socket. Session history storage and search are specified in [prompt-answer-history.md](prompt-answer-history.md).

## Qdrant access and projects

- [x] Build every Qdrant client (production and live-Qdrant tests) through one function that sends the key from optional `[qdrant] api_key_file`, an env file whose `QDRANT__SERVICE__API_KEY=` line holds the key (the same file is the Qdrant unit's `EnvironmentFile`; an unreadable file or a missing or blank line fails; the value is never logged). Without the setting, no key is sent.
- [x] Resolve a `project` id from optional `[projects]`: `registry` lines `<id> <uid> <root>` (each root is a plain prefix for `<id>`) and `[projects.prefixes]` lists. A plain prefix matches the directory or its children; a trailing `*` is a raw string prefix; the longest match wins; no match means no project.
- [x] Match Claude project directory names and archive name prefixes against prefixes encoded like Claude Code (every non-alphanumeric character becomes `-`).
- [x] Store keyword payload `project` only when resolved: Pi from the session header `cwd`, Codex from `session_meta` `cwd`, Claude live sessions from their project directory, Claude archives from the file-name prefix. Writers create the `project` keyword index when missing.
- [x] Keep search and `enrich` read-only: fail when the configured collection is missing instead of creating it. History filters and the `--session` ID scan accept an optional project restriction; the CLI passes none.
- [x] `claude-memory index-sandboxes` indexes `*.jsonl`/`*.jsonl.zst` under each registry `<root>/.pi-move-*/` with the registry id as forced project and paths relative to the root. The walk never follows symlinks. Each file is opened with `O_NOFOLLOW | O_NONBLOCK`; the open handle must be a regular file whose `/proc/self/fd` path lies under the canonical root (so a file or parent directory swapped for a symlink after discovery is not indexed), and content (zstd too) is read only from that handle. It skips files whose size and mtime match `~/.local/state/claude-memory/sandbox-index.json`, logs and continues past failing files, and prints a summary.
- [x] `claude-memory stats` prints `not found` only when the collection does not exist; connection and authentication errors fail the command with the error.
- [x] `claude-memory backfill-projects [--dry-run]` resolves each indexed `(source, path)` once and sets `project` only on points where it is missing or different, then prints point and file coverage. `--dry-run` writes nothing.

## Project socket server

- [x] `claude-memory serve --project <p>` fails unless `<p>` is an id in the `[projects] registry`. It listens on `<root>/.cache/claude-memory/serve.sock`: it creates the directory, pins it with an `O_NOFOLLOW` directory handle whose resolved path must equal the canonical `<root>/.cache/claude-memory` (a `.cache` symlinked elsewhere fails), unlinks any existing entry at the socket path without following it, binds, and sets mode `0660` through an `O_PATH | O_NOFOLLOW` handle. Access comes from the directory's default ACL (`user:osso:rwx`, `user:pi-<p>:rwx`, mask `rwx`): the socket inherits the named-user entries and `0660` leaves them effective `rw-`, which `connect` needs. Verified manually with `getfacl` on a socket bound in a directory with that default ACL (named users `#effective:rw-`).
- [x] Protocol: one request per connection, one JSON line of at most 64 KiB, answered with one JSON line. Requests: `{"op":"search","query":..,"limit":..,"type":"prompts"|"answers"|null,"session":..|null}` and `{"op":"enrich","prompt":..,"limit":..}`; `type` and `session` may be omitted. `limit` must be 1..=50. Responses: search `{"ok":true,"results":[{type,text,source,path,session_id,score}...]}`; enrich `{"ok":true,"output":"<the exact hook JSON line local enrich prints>"}`; errors `{"ok":false,"error":"..."}`.
- [x] Read-only enforcement: only `search` and `enrich` exist; any other `op` (`index`, `upsert`, `delete`, `stats`, unknown) and any unknown field, including `project`, is refused. Every query is restricted to `project == <p>`; points without `project` are never returned. The `session` filter only narrows within `<p>`, so a session of another project returns nothing. Served `enrich` returns session chunks only (no KB section). The server embeds queries itself; connections are handled concurrently.
- [x] Client mode: when `CLAUDE_MEMORY_SOCKET` is set, `search` and `enrich` send their request to that socket and print exactly what local mode prints (plain or `--json` search; enrich hook JSON, prompt from the argument or stdin hook JSON). A failed enrich request prints `{}` and reports the error on stderr, like a failed local session search. `index-file` exits 0 with one stderr note. Client mode reads no Qdrant or embedding config or keys. Other commands are unchanged.
- [x] `systemd/claude-memory-serve@.service` runs `%h/.cargo/bin/claude-memory serve --project %i` with `Restart=on-failure`. `systemd/claude-memory-index-sandboxes.{service,timer}` run `index-sandboxes` at `Nice=19`, idle IO, 5 min after boot and 10 min after each run. `deploy.sh` installs these into `~/.config/systemd/user`, reloads, enables the timer, and enables and restarts one serve instance per id in `/etc/pi-projects/projects`.

## Tests asserting this spec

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
- `src/config.rs`: [x] `api_key_is_read_from_env_line_and_blank_or_missing_files_fail_without_contents`, [x] `qdrant_and_projects_sections_parse`

## Known gaps (current cycle)

- The sandbox binary `/opt/pi-tools/bin/claude-memory` is a root-owned copy. Maintenance refreshes it (`./deploy.sh pi-tools`) after each claude-memory deploy.
- The first `index-sandboxes` run over about 71,000 files takes hours (about 120 files/min measured on 2026-12-15).
