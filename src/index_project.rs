//! Derive the `project` payload of a session file.

use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

use crate::project::{ProjectResolver, claude_archive_dir_name};

/// Project of a session file. Pi (`session` header) and Codex (`session_meta`)
/// files resolve their recorded cwd; Claude live sessions resolve their project
/// directory (first component under `claude_projects_dir`); Claude archives
/// resolve the directory encoded in the file name. The file only needs to exist
/// for the header case.
pub(crate) fn file_project(
    path: &Path,
    claude_projects_dir: &Path,
    resolver: &ProjectResolver,
) -> Option<String> {
    if let Some(cwd) = read_header_cwd(path) {
        return resolver.resolve_cwd(&cwd).map(str::to_string);
    }
    let dir_name = claude_dir_name(path, claude_projects_dir)?;
    resolver.resolve_encoded(&dir_name).map(str::to_string)
}

fn claude_dir_name(path: &Path, claude_projects_dir: &Path) -> Option<String> {
    if let Ok(relative) = path.strip_prefix(claude_projects_dir)
        && relative.components().count() > 1
    {
        let first = relative.components().next()?;
        return Some(first.as_os_str().to_string_lossy().into_owned());
    }
    let file_name = path.file_name()?.to_string_lossy();
    claude_archive_dir_name(&file_name).map(str::to_string)
}

/// cwd recorded in the first JSONL record (plain or zstd-compressed).
fn read_header_cwd(path: &Path) -> Option<String> {
    let file = File::open(path).ok()?;
    let line = if path.to_string_lossy().ends_with(".zst") {
        first_line(BufReader::new(zstd::Decoder::new(file).ok()?))
    } else {
        first_line(BufReader::new(file))
    }?;
    header_cwd(&serde_json::from_str(&line).ok()?)
}

fn first_line(reader: impl BufRead) -> Option<String> {
    reader.lines().next()?.ok()
}

fn header_cwd(value: &serde_json::Value) -> Option<String> {
    let record = match value.get("type")?.as_str()? {
        "session" => value,
        "session_meta" => value.get("payload")?,
        _ => return None,
    };
    record.get("cwd")?.as_str().map(str::to_string)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    fn resolver() -> ProjectResolver {
        let prefixes = BTreeMap::from([
            ("alpha".to_string(), vec!["/work/alpha".to_string()]),
            ("beta".to_string(), vec!["/work/beta".to_string()]),
        ]);
        ProjectResolver::new(&prefixes, &[])
    }

    #[test]
    fn session_files_resolve_by_source_layout() {
        let root = std::env::temp_dir().join(format!("cm-project-{}", uuid::Uuid::new_v4()));
        let claude = root.join("claude-projects");
        std::fs::create_dir_all(claude.join("-work-alpha-sub/uuid/subagents")).unwrap();
        let pi = root.join("2026-01-01T00-00-00-000Z_01aa.jsonl");
        std::fs::write(
            &pi,
            "{\"type\":\"session\",\"id\":\"01aa\",\"cwd\":\"/work/beta/x\"}\n",
        )
        .unwrap();
        let pi_zst = root.join("2026-01-01T00-00-00-000Z_01ab.jsonl.zst");
        let compressed =
            zstd::encode_all(&b"{\"type\":\"session\",\"cwd\":\"/work/alpha\"}\n"[..], 1).unwrap();
        std::fs::write(&pi_zst, compressed).unwrap();
        let codex = root.join("rollout-2026-01-01T00-00-00-01ac.jsonl");
        std::fs::write(
            &codex,
            "{\"type\":\"session_meta\",\"payload\":{\"cwd\":\"/work/alpha/y\"}}\n",
        )
        .unwrap();
        let unmatched_pi = root.join("2026-01-01T00-00-00-000Z_01ad.jsonl");
        std::fs::write(&unmatched_pi, "{\"type\":\"session\",\"cwd\":\"/tmp\"}\n").unwrap();
        let claude_live = claude.join("-work-alpha-sub/uuid/subagents/agent-1.jsonl");
        std::fs::write(&claude_live, "{\"type\":\"user\"}\n").unwrap();

        let resolve = |path: &Path| file_project(path, &claude, &resolver());
        let results = [
            resolve(&pi),
            resolve(&pi_zst),
            resolve(&codex),
            resolve(&unmatched_pi),
            resolve(&claude_live),
            resolve(&claude.join("-work-beta/missing.jsonl")),
            resolve(&root.join("-work-beta_96f4a0d2-0d50-42a0-988f-b54fe9d42962.jsonl.zst")),
            resolve(&root.join("missing-pi_01ae.jsonl")),
        ];
        std::fs::remove_dir_all(&root).unwrap();

        assert_eq!(
            results,
            [
                Some("beta".to_string()),
                Some("alpha".to_string()),
                Some("alpha".to_string()),
                None,
                Some("alpha".to_string()),
                Some("beta".to_string()),
                Some("beta".to_string()),
                None,
            ]
        );
    }
}
